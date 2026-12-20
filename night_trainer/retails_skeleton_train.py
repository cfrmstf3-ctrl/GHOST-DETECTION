#!/usr/bin/env python3
"""ST-GCN iskelet modelini RetailS (gerçek ABD mağazası, 6 tavan kamerası, yalnızca poz) ile eğitir.

Bölümler:
  * eğitim  : RetailS train (tamamı normal) alt kümesi + RetailS sahnelenmiş test (kare etiketli)
  * eşik    : eğitimde KULLANILMAYAN ayrı bir RetailS normal video alt kümesi (video bazında FPR <= --max-fpr)
  * ölçüm   : RetailS GERÇEK hırsızlık testi (authentic olaylar) — eğitime ve eşik seçimine hiç girmez
Diziler canlı motorla aynı yoldan üretilir (PersonBehaviorTrack -> 24x17x6, her 4 karede bir).

Kullanım (GPU venv):
  python retails_skeleton_train.py --build            # dizileri önbelleğe al
  python retails_skeleton_train.py --eval             # mevcut model vs yeni model, gerçek test
  python retails_skeleton_train.py --final OUT.onnx   # tüm eğitim verisiyle eğit ve dışa aktar
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

AI_ENGINE = Path(__file__).resolve().parent.parent / "GHOST DETECTION" / "ai_engine"
HAZIR = Path("/home/kpojk/Masaüstü/ghost_5060/HAZIR_YOLO_DATASET")
RS = Path("/home/kpojk/Masaüstü/ghost_5060/ek_veri/retails/RetailS")
CACHE = Path(__file__).resolve().parent / "cache" / "retails_seqs.npz"
sys.path.insert(0, str(AI_ENGINE))
sys.path.insert(0, str(HAZIR))

import eval_poselift as EP  # noqa: E402
import poselift_skeleton_train as PT  # noqa: E402
from behavior_analyzer import PersonBehaviorTrack  # noqa: E402
from skeleton_stgcn import SkeletonActionClassifier  # noqa: E402


def video_sequences(args):
    path, gt_path, tag = args
    gt = np.load(gt_path, allow_pickle=False).astype(np.int64) if gt_path else None
    tracks = EP._load_tracks(Path(path))
    analyzers = {pid: PersonBehaviorTrack() for pid in tracks}
    last_f = max((max(t) for t in tracks.values() if t), default=-1)
    xs, ys, fs = [], [], []
    for f in range(last_f + 1):
        for pid, t in tracks.items():
            kp = t.get(f)
            if kp is None:
                continue
            xy, cf = kp[:, :2], kp[:, 2]
            ok = cf > 0.1
            if ok.sum() < 5:
                continue
            x1, y1 = xy[ok].min(axis=0)
            x2, y2 = xy[ok].max(axis=0)
            ba = analyzers[pid]
            ba.update(f / EP.FPS, EP._BLANK, (int(x1), int(y1), int(x2) + 1, int(y2) + 1), xy, cf)
            if f % EP.SCORE_EVERY == 0 and len(ba.skeleton_frames) >= EP.MIN_SKEL_FRAMES:
                xs.append(ba.build_skeleton_tensor().astype(np.float32))
                ys.append(int(gt[f]) if gt is not None and f < len(gt) else 0)
                fs.append(f)
    vid = f"{tag}/{Path(path).stem}"
    return vid, (np.stack(xs) if xs else np.zeros((0, 24, 17, 6), np.float32)), np.asarray(ys, np.int64), np.asarray(fs, np.int64)


def build(n_train: int, n_thr: int, workers: int) -> None:
    train_files = sorted((RS / "RetailS_train" / "pose" / "train").glob("*.json"))
    random.Random(7).shuffle(train_files)
    jobs = [(str(p), None, "train") for p in train_files[:n_train]]
    jobs += [(str(p), None, "thr") for p in train_files[n_train : n_train + n_thr]]
    for split, tag in (("RetailS_test_staged", "staged"), ("RetailS_test_realworld", "real")):
        for p in sorted((RS / split / "pose" / "test").glob("*.json")):
            g = RS / split / "gt" / "test_frame_mask" / f"{p.stem}.npy"
            if g.is_file():
                jobs.append((str(p), str(g), tag))
    X, Y, V, F = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (vid, x, y, f) in enumerate(ex.map(video_sequences, jobs, chunksize=1)):
            X.append(x)
            Y.append(y)
            V.append(np.full(len(y), vid))
            F.append(f)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(jobs)} video", flush=True)
    np.savez_compressed(CACHE, x=np.concatenate(X), y=np.concatenate(Y), vid=np.concatenate(V), f=np.concatenate(F))
    print("yazıldı", CACHE, flush=True)


def load():
    z = np.load(CACHE, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["tag"] = np.asarray([v.split("/")[0] for v in d["vid"]])
    return d


def report(d, probs, mask_eval, mask_thr, max_fpr):
    from sklearn.metrics import roc_auc_score

    def per_video(mask):
        res = {}
        for v, p, y in zip(d["vid"][mask], probs[mask], d["y"][mask]):
            r = res.setdefault(v, {"in": 0.0, "out": 0.0, "theft": False})
            if y:
                r["in"] = max(r["in"], float(p))
                r["theft"] = True
            else:
                r["out"] = max(r["out"], float(p))
        return res

    tr = np.array([r["out"] for r in per_video(mask_thr).values()])
    thr = float(np.quantile(tr, 1.0 - max_fpr)) + 1e-6
    ev = per_video(mask_eval)
    theft = [r for r in ev.values() if r["theft"]]
    y, p = d["y"][mask_eval], probs[mask_eval]
    return {
        "seq_auc": round(float(roc_auc_score(y, p)), 4),
        "threshold": round(thr, 4),
        "thr_normal_video_fpr": round(float((tr >= thr).mean()), 4),
        "theft_video_recall": f"{sum(r['in'] >= thr for r in theft)}/{len(theft)}",
        "videos_with_false_alarm_outside_theft": f"{sum(r['out'] >= thr for r in ev.values())}/{len(ev)}",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--final", type=Path)
    ap.add_argument("--n-train", type=int, default=120)
    ap.add_argument("--n-thr", type=int, default=60)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-fpr", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=25)
    a = ap.parse_args()
    if a.build:
        build(a.n_train, a.n_thr, a.workers)
    if not (a.eval or a.final):
        return
    d = load()
    print("diziler", d["x"].shape, {t: int((d["tag"] == t).sum()) for t in np.unique(d["tag"])}, "pozitif", int(d["y"].sum()), flush=True)
    trn = np.isin(d["tag"], ["train", "staged"])
    thr_mask = d["tag"] == "thr"
    real = d["tag"] == "real"
    if a.eval:
        base = SkeletonActionClassifier(weights_path=AI_ENGINE / "skeleton_stgcn_action.onnx")
        base_p = np.array([base.predict_prob(s) or 0.0 for s in d["x"]], np.float32)
        res = {"baseline_current_onnx": report(d, base_p, real, thr_mask, a.max_fpr)}
        for seed in (0, 1, 2):
            m = PT.train_model(d["x"][trn], d["y"][trn], epochs=a.epochs, seed=seed)
            res[f"retails_trained_seed{seed}"] = report(d, PT.predict(m, d["x"]), real, thr_mask, a.max_fpr)
            print(seed, json.dumps(res[f"retails_trained_seed{seed}"]), flush=True)
        print("BASELINE", json.dumps(res["baseline_current_onnx"]), flush=True)
        (CACHE.parent.parent / "retails_skeleton_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    if a.final:
        import torch

        model = PT.train_model(d["x"][trn], d["y"][trn], epochs=a.epochs, seed=0).cpu()
        dummy = torch.zeros(1, *d["x"].shape[1:], dtype=torch.float32)
        torch.onnx.export(model, dummy, str(a.final), input_names=["skeleton_seq"], output_names=["logits"],
                          dynamic_axes={"skeleton_seq": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
        print("dışa aktarıldı", a.final, flush=True)


if __name__ == "__main__":
    main()
