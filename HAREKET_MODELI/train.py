"""Prepare -> train -> honest test -> ONNX. Run without arguments, or see --help.

The best checkpoint and the alarm threshold are chosen on the validation clips. The 8 test
cameras are used once, at the end, and never influence a choice.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import data as D
from model import FRAMES, SIZE, GhostMotionNet

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- metrics (bag level)

def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-p, kind="stable")
    hit = y[o]
    return float((np.cumsum(hit) / np.arange(1, len(y) + 1) * hit).sum() / hit.sum())


def auc(y: np.ndarray, p: np.ndarray) -> float:
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg).mean() + 0.5 * (pos[:, None] == neg).mean()))


def at_threshold(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    a = p >= t
    return dict(esik=round(float(t), 4), yakalanan=int((a & (y == 1)).sum()), hirsizlik=int((y == 1).sum()),
                yanlis=int((a & (y == 0)).sum()), normal=int((y == 0).sum()))


def threshold_for_recall(y: np.ndarray, p: np.ndarray, recall: float) -> float:
    pos = np.sort(p[y == 1])[::-1]
    return float(pos[min(len(pos), max(1, math.ceil(recall * len(pos)))) - 1]) if len(pos) else 0.5


def set_ap(rows: List[dict], p: np.ndarray) -> float:
    """Mean AP over sources, so that a large easy source cannot hide a weak one."""
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["set"]].append(i)
    y = np.array([r["label"] for r in rows])
    v = [average_precision(y[i], p[i]) for i in by.values() if 0 < y[i].sum() < len(i)]
    return float(np.mean(v)) if v else 0.0


# ---------------------------------------------------------------- scoring

def loader(ds, args, shuffle=False) -> DataLoader:
    return DataLoader(ds, batch_size=args.batch, shuffle=shuffle, num_workers=args.workers,
                      pin_memory=args.device == "cuda", drop_last=False)


@torch.no_grad()
def score(net, rows: List[dict], cache: Path, args) -> List[np.ndarray]:
    """Probability of every sample, grouped per bag."""
    net.eval()
    items = [(s["img"], r["label"], i) for i, r in enumerate(rows) for s in r["samples"]]
    out: List[List[float]] = [[] for _ in rows]
    for rgb, flow, _, bag in loader(D.Samples(cache, items, train=False), args):
        with torch.autocast(args.device, enabled=args.device == "cuda"):
            p = net(rgb.to(args.device), flow.to(args.device))
        for b, q in zip(bag.tolist(), p.float().sigmoid().cpu().tolist()):
            out[b].append(q)
    return [np.array(v) for v in out]


def bag_max(scores: List[np.ndarray]) -> np.ndarray:
    return np.array([s.max() for s in scores])


# ---------------------------------------------------------------- training

def choose_epoch_items(rows: List[dict], scores, n: int, rng: random.Random) -> list:
    """Equal weight to every (source, label) pair; within a theft bag prefer the sample the
    current model finds most suspicious, within a normal bag mix hard and random samples."""
    cells: Dict[tuple, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        cells[(r["label"], r["set"])].append(i)
    by_label = {y: [c for c in cells if c[0] == y] for y in (0, 1)}
    if not by_label[0] or not by_label[1]:
        raise SystemExit("Egitim icin hem hirsizlik hem normal klip gerekli.")
    items = []
    for k in range(n):
        y = k % 2
        i = rng.choice(cells[rng.choice(by_label[y])])
        s = rows[i]["samples"]
        top = scores is not None and rng.random() < (0.85 if y else 0.5)
        j = int(np.argmax(scores[i])) if top else rng.randrange(len(s))
        items.append((s[j]["img"], y, i))
    return items


def train(rows: List[dict], cache: Path, out: Path, args) -> None:
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    vy = np.array([r["label"] for r in va])
    net = GhostMotionNet(pretrained=True).to(args.device)
    slow = [p for n, p in net.named_parameters() if n.startswith("slow") and not n.startswith("slow_proj")]
    ids = {id(p) for p in slow}
    rest = [p for p in net.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([dict(params=slow, lr=args.lr * 0.2), dict(params=rest, lr=args.lr)], weight_decay=0.02)
    per_epoch = args.samples or max(2000, 2 * len(tr))
    steps = math.ceil(per_epoch / args.batch) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [args.lr * 0.2, args.lr], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=args.device == "cuda")
    rng, best, first, scores = random.Random(args.seed), -1.0, 0, None
    last = out / "last.pt"
    if last.exists() and not args.restart:
        c = torch.load(last, map_location=args.device, weights_only=True)
        if c["steps"] == steps:
            net.load_state_dict(c["net"]), opt.load_state_dict(c["opt"]), sched.load_state_dict(c["sched"])
            scaler.load_state_dict(c["scaler"])
            first, best = c["epoch"] + 1, c["best"]
            rng = random.Random(args.seed + first)
            print(f"kaldigi yerden devam: tur {first + 1}", flush=True)
    for ep in range(first, args.epochs):
        t0 = time.time()
        if ep >= args.warmup and (scores is None or ep % 2 == 0):
            scores = score(net, tr, cache, args)
        net.train()
        total = seen = 0.0
        ds = D.Samples(cache, choose_epoch_items(tr, scores, per_epoch, rng), train=True)
        for rgb, flow, y, _ in loader(ds, args, shuffle=True):
            y = y.float().to(args.device)
            with torch.autocast(args.device, enabled=args.device == "cuda"):
                z = net(rgb.to(args.device), flow.to(args.device))
                loss = F.binary_cross_entropy_with_logits(z, y * 0.9 + 0.05)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, seen = total + loss.item() * len(y), seen + len(y)
        vp = bag_max(score(net, va, cache, args))
        m = set_ap(va, vp)
        print(f"tur {ep + 1}/{args.epochs} kayip {total / seen:.4f} dogrulama-AP {m:.4f} "
              f"AUC {auc(vy, vp):.4f} {time.time() - t0:.0f}s{'  <- en iyi' if m > best else ''}", flush=True)
        if m > best:
            best = m
            torch.save(dict(net=net.state_dict(), epoch=ep, val_ap=m), out / "best.pt")
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=ep, best=best, steps=steps), last)


# ---------------------------------------------------------------- test and export

def evaluate(rows: List[dict], cache: Path, out: Path, args) -> None:
    net = GhostMotionNet(pretrained=False).to(args.device)
    net.load_state_dict(torch.load(out / "best.pt", map_location=args.device, weights_only=True)["net"])
    report: dict = {}
    thr: dict = {}
    for split in ("val", "test"):
        rs = [r for r in rows if r["split"] == split]
        if not rs:
            continue
        p, y = bag_max(score(net, rs, cache, args)), np.array([r["label"] for r in rs])
        if split == "val":
            thr = {f"duyarlilik_{int(q * 100)}": threshold_for_recall(y, p, q) for q in (0.95, 0.9, 0.8)}
        res = dict(klip=len(rs), AP=average_precision(y, p), rastgele_AP=float(y.mean()), AUC=auc(y, p),
                   esikler={k: at_threshold(y, p, t) for k, t in thr.items()})
        if split == "test":
            # Same normal-alarm budget as the installed models' documented result on these cameras.
            # The threshold is read off the test set here: this line compares, it does not configure.
            neg = np.sort(p[y == 0])[::-1]
            budget = max(1, round(len(neg) * 4 / 207))
            hit = int((p[y == 1] > (neg[budget] if len(neg) > budget else -1)).sum())
            res["eski_modelle_kiyas"] = dict(yeni=f"{hit}/{int(y.sum())} yakalama, {budget}/{len(neg)} yanlis",
                                             eski="8/49 yakalama, 4/207 yanlis")
            cams = defaultdict(list)
            for r, q in zip(rs, p):
                cams[r["group"]].append((r["label"], float(q)))
            res["kamera_AUC"] = {c: auc(*map(np.array, zip(*v))) for c, v in sorted(cams.items())}
        report[split] = res
    (out / "rapor.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def export(out: Path) -> None:
    import onnxruntime as ort

    net = GhostMotionNet(pretrained=False).eval()
    net.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True)["net"])
    x = (torch.randn(1, 3, FRAMES, SIZE, SIZE), torch.rand(1, 2, FRAMES, SIZE, SIZE) * 2 - 1)
    path = out / "ghost_motion.onnx"
    torch.onnx.export(net, x, str(path), input_names=["rgb", "flow"], output_names=["logit"],
                      opset_version=17, dynamo=False)
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feed = dict(rgb=x[0].numpy(), flow=x[1].numpy())
    with torch.no_grad():
        diff = abs(float(net(*x)[0]) - float(s.run(None, feed)[0].ravel()[0]))
    if diff > 1e-2:
        raise SystemExit(f"ONNX ciktisi farkli: {diff}")
    t = time.perf_counter()
    for _ in range(5):
        s.run(None, feed)
    print(f"ONNX hazir: {path} ({path.stat().st_size / 1e6:.1f} MB, fark {diff:.1e}, "
          f"islemcide {(time.perf_counter() - t) * 200:.0f} ms)", flush=True)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, default=HERE.parent / "test_videolar" / "paket_5000")
    a.add_argument("--cache", type=Path, default=HERE / "onbellek")
    a.add_argument("--out", type=Path, default=HERE / "cikti")
    a.add_argument("--steps", default="prepare,train,test,export")
    a.add_argument("--epochs", type=int, default=40)
    a.add_argument("--warmup", type=int, default=4, help="epochs before the most suspicious sample is chosen")
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--samples", type=int, default=0, help="samples per epoch, 0 = automatic")
    a.add_argument("--limit", type=int, default=0, help="smoke test: clips per split and label")
    a.add_argument("--restart", action="store_true")
    a.add_argument("--seed", type=int, default=7)
    args = a.parse_args()
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    steps = args.steps.split(",")
    print("aygit:", torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu", flush=True)
    if "prepare" in steps:
        bags = D.build_bags(args.data)
        if not bags:
            raise SystemExit(f"Video bulunamadi: {args.data}")
        if args.limit:
            random.shuffle(bags)
            n: Dict[tuple, int] = defaultdict(int)
            keep = []
            for b in bags:
                k = (b["split"], b["label"])
                if n[k] < args.limit:
                    n[k] += 1
                    keep.append(b)
            bags = keep
        c: Dict[str, int] = defaultdict(int)
        for b in bags:
            c[f"{b['split']:5} {b['set']:12} {'hirsizlik' if b['label'] else 'normal'}"] += 1
        print("\n".join(f"  {k:30} {v}" for k, v in sorted(c.items())), flush=True)
        D.extract(bags, args.data, args.cache, args.device)
    if {"train", "test"} & set(steps):
        rows = D.load_index(args.cache)
        groups = defaultdict(set)
        for r in rows:
            groups[r["group"]].add(r["split"])
        if any(len(s) > 1 for s in groups.values()):
            raise SystemExit("Ayni kaynak hem egitimde hem testte: onbellek klasorunu silip yeniden baslatin.")
        if "train" in steps:
            train(rows, args.cache, args.out, args)
        if "test" in steps:
            evaluate(rows, args.cache, args.out, args)
    if "export" in steps:
        export(args.out)


if __name__ == "__main__":
    main()
