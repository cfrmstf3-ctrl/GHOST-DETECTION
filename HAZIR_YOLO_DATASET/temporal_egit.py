"""Extract clean, action-localized 16-frame (4.0 FPS = 4s) ByteTrack person tubes
and train the 2nd-stage Temporal Action Classifier (r2plus1d_18 -> INT8 ONNX for CPU).

Key accuracy upgrades over v1:
  1. Action-Window Localization: in shoplifting clips, scores every person track and
     sliding 16-frame window with shoplifting_model.pt so ONLY the active suspect's
     concealment window is labeled `shoplifting` (eliminates bystander & normal-walking noise).
  2. Hard-Negative Mining: on `normal` and `see and let` clips, prioritizes tubes where
     shoplifting_model.pt falsely fires (>=0.35), teaching the 2nd-stage model to veto
     YOLO's false alarms cleanly.
  3. Uniform 4.0 FPS sampling across all datasets, matching detector.py live cadence 1:1.
  4. Cross-platform paths (auto-detects repo root; works on Windows & Linux).
  5. Auto-exports `temporal_action_model_int8.onnx` (~30 MB) for fast CPU store PCs.
  6. Never touches `dcsass_bolunmus/test_gorulmemis` (unseen-camera holdout benchmark).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

DATASET_ROOT = Path(__file__).resolve().parent
REPO_ROOT = DATASET_ROOT.parent
AI_ENGINE = REPO_ROOT / "GHOST DETECTION" / "ai_engine"
DEFAULT_VID_ROOT = REPO_ROOT / "test_videolar" / "dcsass_shoplifting"
DEFAULT_DCSASS_TRAIN = REPO_ROOT / "test_videolar" / "dcsass_bolunmus" / "train"
DEFAULT_TUBE_DIR = DATASET_ROOT / "temporal_tubes_v3"
sys.path.insert(0, str(AI_ENGINE))

from detector import PersonTracker
from pipeline_utils import FramePreprocessor
from temporal_verifier import TUBE_FRAMES, TUBE_SIZE, _MEAN, _STD, build_temporal_model


def _video_group_key(tag: str, vp: Path) -> str:
    if tag.startswith("dcsass"):
        return vp.stem.rsplit("_", 1)[0]
    return vp.stem


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    ub = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1.0, ua + ub - inter)


def _best_action_window(
    seq: List[np.ndarray],
    scores: List[float],
    win_len: int = TUBE_FRAMES,
) -> Tuple[List[np.ndarray], float]:
    """Pick the 16-frame window with the highest combined suspicion activity."""
    n = len(seq)
    if n <= win_len:
        avg = float(sum(scores)) / max(1, n)
        peak = max(scores) if scores else 0.0
        return seq, 0.55 * peak + 0.45 * avg
    best_i = 0
    best_s = -1.0
    for i in range(0, n - win_len + 1, 2):
        sub = scores[i:i + win_len]
        s = 0.55 * max(sub) + 0.45 * (sum(sub) / win_len)
        if s > best_s:
            best_s = s
            best_i = i
    return seq[best_i:best_i + win_len], best_s


def extract_tubes(
    vid_root: Path,
    dcsass_train: Path,
    tube_dir: Path,
    seed: int = 42,
) -> None:
    from ultralytics import YOLO

    if tube_dir.exists():
        for old in tube_dir.glob("*.npy"):
            old.unlink()
    tube_dir.mkdir(parents=True, exist_ok=True)

    person_model = YOLO(str(AI_ENGINE / "yolov8n.pt"))
    det_path = AI_ENGINE / "shoplifting_model.pt"
    det_model = YOLO(str(det_path)) if det_path.is_file() else None
    preprocessor = FramePreprocessor(max_width=960, enable_clahe=True, enable_denoise=True)

    # Uniform 4.0 FPS across all sources -> 16 frames = 4.0 seconds (matches detector.py!)
    sources = [
        ("sd2_norm", vid_root / "Shoplifting Dataset 2.0" / "normal", 0, 999, 6, 4.0),
        ("sd2_see", vid_root / "Shoplifting Dataset 2.0" / "see and let", 1, 999, 6, 4.0),
        ("sd2_shop", vid_root / "Shoplifting Dataset 2.0" / "shoplifting", 2, 999, 6, 4.0),
        ("mnnit_norm", vid_root / "Shoplifting - MNNIT" / "Normal", 0, 999, 6, 4.0),
        ("mnnit_shop", vid_root / "Shoplifting - MNNIT" / "Shoplifting", 2, 999, 6, 4.0),
        ("dcsass_shop", dcsass_train / "shoplifting", 2, 999, 5, 4.0),
        ("dcsass_norm", dcsass_train / "normal", 0, 280, 5, 4.0),
    ]

    rng = random.Random(seed)
    manifest: List[dict] = []

    for tag, folder, label, max_vids, min_f, fps_sample in sources:
        if not folder.is_dir():
            print(f"Klasor yok, atlaniyor: {folder}")
            continue
        vids = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".mp4", ".avi", ".mkv"))
        rng.shuffle(vids)
        vids = vids[:max_vids]

        groups: Dict[str, List[Path]] = {}
        for vp in vids:
            groups.setdefault(_video_group_key(tag, vp), []).append(vp)
        gkeys = sorted(groups.keys())
        rng.shuffle(gkeys)
        val_n = max(1, int(round(len(gkeys) * 0.15)))
        val_groups = set(gkeys[:val_n])
        print(f"[{tag}] {len(vids)} clips, {len(gkeys)} groups (cls={label}, val_groups={val_n})", flush=True)

        for gk, g_vids in groups.items():
            split = "val" if gk in val_groups else "train"
            for vp in g_vids:
                cap = cv2.VideoCapture(str(vp))
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                if fps <= 1.0 or fps > 120.0:
                    fps = 25.0
                step = max(1, int(round(fps / fps_sample)))
                tracker = PersonTracker()
                tracks_imgs: Dict[int, List[np.ndarray]] = {}
                tracks_act: Dict[int, List[float]] = {}
                idx = 0
                sampled = 0

                while sampled < 96:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if idx % step:
                        idx += 1
                        continue
                    idx += 1
                    sampled += 1
                    frame = preprocessor.process(frame)
                    fh, fw = frame.shape[:2]

                    res = person_model.predict(frame, imgsz=480, conf=0.28, iou=0.50, classes=[0], verbose=False)[0]
                    if res.boxes is None or len(res.boxes) == 0:
                        continue

                    # Optional action localization via shoplifting_model.pt
                    act_boxes: List[Tuple[np.ndarray, float]] = []
                    if det_model is not None:
                        dres = det_model.predict(frame, imgsz=480, conf=0.30, iou=0.50, agnostic_nms=True, verbose=False)[0]
                        if dres.boxes is not None and len(dres.boxes) > 0:
                            for db, dc, dcf in zip(
                                dres.boxes.xyxy.cpu().numpy(),
                                dres.boxes.cls.cpu().numpy().astype(int),
                                dres.boxes.conf.cpu().numpy(),
                            ):
                                if int(dc) == 2:
                                    act_boxes.append((db, float(dcf)))
                                elif int(dc) == 1:
                                    act_boxes.append((db, float(dcf) * 0.55))

                    xyxy = res.boxes.xyxy.cpu().numpy()
                    ids = tracker.assign(xyxy)
                    for box, tid in zip(xyxy, ids):
                        x1, y1, x2, y2 = [int(v) for v in box]
                        bw, bh = x2 - x1, y2 - y1
                        if bw < 16 or bh < 24:
                            continue
                        px, py = int(bw * 0.20), int(bh * 0.14)
                        crop = frame[max(0, y1 - py):min(fh, y2 + py), max(0, x1 - px):min(fw, x2 + px)]
                        if crop.size == 0:
                            continue
                        small = cv2.resize(crop, (TUBE_SIZE, TUBE_SIZE), interpolation=cv2.INTER_AREA)
                        small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

                        act_s = 0.0
                        for ab, acf in act_boxes:
                            if _box_iou(box, ab) >= 0.35:
                                act_s = max(act_s, acf)

                        tracks_imgs.setdefault(int(tid), []).append(small)
                        tracks_act.setdefault(int(tid), []).append(act_s)
                cap.release()

                candidates = []
                for tid, seq in tracks_imgs.items():
                    if len(seq) < min_f:
                        continue
                    win, score = _best_action_window(seq, tracks_act[tid], TUBE_FRAMES)
                    candidates.append((score, len(seq), tid, win))

                if not candidates:
                    continue

                if label == 2:
                    # Shoplifting: keep ONLY the highest-activity suspect track (no bystander noise!)
                    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
                    chosen = candidates[:1]
                else:
                    # Normal / Placing: keep highest hard-negative track + 1 longest baseline track
                    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
                    chosen = candidates[:1]
                    by_len = sorted(candidates, key=lambda x: x[1], reverse=True)
                    if len(by_len) > 1 and by_len[0][2] != chosen[0][2]:
                        chosen.append(by_len[0])

                for score, _tlen, tid, win in chosen:
                    idxs = np.linspace(0, len(win) - 1, TUBE_FRAMES).round().astype(int)
                    arr = np.stack([win[int(i)] for i in idxs], axis=0).astype(np.uint8)
                    out_file = tube_dir / f"{tag}_{vp.stem}_t{tid}.npy"
                    np.save(out_file, arr)
                    manifest.append(
                        {
                            "file": out_file.name,
                            "label": label,
                            "split": split,
                            "source": tag,
                            "hard_neg": bool(label != 2 and score >= 0.35),
                            "act_score": round(score, 3),
                        }
                    )

    (tube_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    counts = {c: sum(1 for m in manifest if m["label"] == c) for c in (0, 1, 2)}
    hard_n = sum(1 for m in manifest if m.get("hard_neg"))
    by_src: Dict[str, int] = {}
    for m in manifest:
        by_src[m["source"]] = by_src.get(m["source"], 0) + 1
    print(f"TEMPORAL_TUBES_V3 HAZIR: {len(manifest)} tube (hard_neg={hard_n}) -> {tube_dir}\n  siniflar={counts}\n  kaynaklar={by_src}")


def _augment_tube(arr: np.ndarray) -> np.ndarray:
    """CCTV-realistic augmentations on (T, H, W, 3) float32 [0..1] tube."""
    if random.random() < 0.5:
        arr = arr[:, :, ::-1, :].copy()
    if random.random() < 0.4:
        t = arr.shape[0]
        start = random.randint(0, 2)
        end = random.randint(t - 3, t - 1)
        idxs = np.linspace(start, max(start + 1, end), t).round().astype(int)
        arr = arr[idxs]
    if random.random() < 0.4:
        h, w = arr.shape[1], arr.shape[2]
        scale = random.uniform(0.84, 0.98)
        nh, nw = int(h * scale), int(w * scale)
        y0 = random.randint(0, max(0, h - nh))
        x0 = random.randint(0, max(0, w - nw))
        cropped = arr[:, y0:y0 + nh, x0:x0 + nw, :]
        arr = np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) for f in cropped], axis=0)
    if random.random() < 0.6:
        alpha = random.uniform(0.68, 1.32)
        beta = random.uniform(-0.12, 0.12)
        arr = np.clip(arr * alpha + beta, 0.0, 1.0)
    if random.random() < 0.25:
        gray = arr.mean(axis=-1, keepdims=True)
        arr = np.repeat(gray, 3, axis=-1)
    if random.random() < 0.25:
        h, w = arr.shape[1], arr.shape[2]
        arr = np.stack([cv2.resize(cv2.resize(f, (w // 2, h // 2)), (w, h)) for f in arr], axis=0)
    return arr


class TubeDataset:
    def __init__(self, tube_dir: Path, items: List[dict], aug: bool):
        self.tube_dir = tube_dir
        self.items = items
        self.aug = aug

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        import torch

        m = self.items[i]
        arr = np.load(self.tube_dir / m["file"]).astype(np.float32) / 255.0
        if self.aug:
            arr = _augment_tube(arr)
        arr = np.transpose(arr, (3, 0, 1, 2))
        arr = (arr - _MEAN) / _STD
        return torch.from_numpy(arr.astype(np.float32)), int(m["label"])


def train_temporal(
    tube_dir: Path,
    epochs: int = 18,
    batch_size: int = 16,
    lr: float = 1e-4,
    auto_export_int8: bool = True,
) -> None:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    mf_path = tube_dir / "manifest.json"
    if not mf_path.is_file():
        raise SystemExit(f"Once --extract-only ile tupleri cikar: {mf_path}")
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))

    # Prioritize hard negatives when balancing dcsass_norm to dcsass_shop (1:1)
    rng = random.Random(42)
    dcsass_shop_n = sum(1 for m in manifest if m["source"] == "dcsass_shop" and m["split"] == "train")
    dcsass_norm_tr = [m for m in manifest if m["source"] == "dcsass_norm" and m["split"] == "train"]
    hard_first = [m for m in dcsass_norm_tr if m.get("hard_neg")]
    easy_rest = [m for m in dcsass_norm_tr if not m.get("hard_neg")]
    rng.shuffle(hard_first)
    rng.shuffle(easy_rest)
    keep_dcsass_norm = {m["file"] for m in (hard_first + easy_rest)[: max(1, dcsass_shop_n)]}
    balanced = [
        m for m in manifest
        if not (m["source"] == "dcsass_norm" and m["split"] == "train" and m["file"] not in keep_dcsass_norm)
    ]
    train_items = [m for m in balanced if m["split"] == "train"]
    val_items = [m for m in balanced if m["split"] == "val"]
    by_src_tr: Dict[str, int] = {}
    for m in train_items:
        by_src_tr[m["source"]] = by_src_tr.get(m["source"], 0) + 1
    print(f"DENGELI_EGITIM (1:1, hard-neg oncelikli): train={len(train_items)}, val={len(val_items)} | {by_src_tr}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_temporal_model(num_classes=3, pretrained=True).to(device)

    counts = [max(1, sum(1 for m in train_items if m["label"] == c)) for c in (0, 1, 2)]
    total = sum(counts)
    weights = torch.tensor([total / (3.0 * c) for c in counts], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    tr_loader = DataLoader(TubeDataset(tube_dir, train_items, aug=True), batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(device == "cuda"))
    va_loader = DataLoader(TubeDataset(tube_dir, val_items, aug=False), batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=(device == "cuda"))

    best_score = 0.0
    out_path = AI_ENGINE / "temporal_action_model.pt"

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item()) * len(y)
        scheduler.step()

        model.eval()
        correct = 0
        shop_tp = shop_fn = shop_fp = shop_tn = 0
        with torch.no_grad():
            for x, y in va_loader:
                x, y = x.to(device), y.to(device)
                with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
                    pred = model(x).argmax(dim=-1)
                correct += int((pred == y).sum().item())
                shop_tp += int(((pred == 2) & (y == 2)).sum().item())
                shop_fn += int(((pred != 2) & (y == 2)).sum().item())
                shop_fp += int(((pred == 2) & (y != 2)).sum().item())
                shop_tn += int(((pred != 2) & (y != 2)).sum().item())
        acc = correct / max(1, len(val_items))
        rec = shop_tp / max(1, shop_tp + shop_fn)
        spec = shop_tn / max(1, shop_tn + shop_fp)
        bal = 0.5 * (rec + spec)
        prec = shop_tp / max(1, shop_tp + shop_fp)
        f1 = (2 * prec * rec) / max(1e-6, prec + rec)
        score = 0.5 * bal + 0.5 * f1
        print(
            f"Epoch {ep:02d}/{epochs} ({time.time()-t0:.1f}s) | loss={tr_loss/max(1,len(train_items)):.3f} | "
            f"val_acc={acc*100:.1f}% | bal={bal*100:.1f}% | shop_rec={rec*100:.1f}% | shop_prec={prec*100:.1f}% | F1={f1*100:.1f}%",
            flush=True,
        )
        if score >= best_score:
            best_score = score
            torch.save(
                {"model": model.state_dict(), "val_acc": acc, "bal_acc": bal, "shop_f1": f1, "epoch": ep},
                out_path,
            )
    print(f"TEMPORAL MODEL KAYDEDILDI: {out_path} (best_bal_f1={best_score*100:.1f}%)")

    if auto_export_int8:
        try:
            from export_cpu_models import export_temporal_int8
            export_temporal_int8()
        except Exception as exc:
            print(f"INT8 ONNX aktarimi atlandi (export_cpu_models.py ile elle yapilabilir): {exc}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--no-export", action="store_true", help="Egitim sonunda INT8 ONNX aktarma")
    parser.add_argument("--vid-root", default=str(DEFAULT_VID_ROOT))
    parser.add_argument("--dcsass-train", default=str(DEFAULT_DCSASS_TRAIN))
    parser.add_argument("--tube-dir", default=str(DEFAULT_TUBE_DIR))
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    tube_dir = Path(args.tube_dir)
    if not args.train_only:
        extract_tubes(Path(args.vid_root), Path(args.dcsass_train), tube_dir)
    if not args.extract_only:
        train_temporal(
            tube_dir,
            epochs=args.epochs,
            batch_size=args.batch,
            auto_export_int8=not args.no_export,
        )


if __name__ == "__main__":
    main()
