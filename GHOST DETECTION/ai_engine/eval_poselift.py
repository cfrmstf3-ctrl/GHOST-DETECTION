"""Independent benchmark of the live skeleton stage on PoseLift (real retail CCTV, never trained on).

PoseLift (Rashvand et al., WACV 2025 workshops, https://github.com/TeCSAR-UNCC/PoseLift) has
pose tracks from 6 ceiling cameras of a real US store, with per-frame shoplifting labels.
Only pose is released (no pixels), so this measures the skeleton path (BehaviorAnalyzer ->
ST-GCN + rule-based skeleton graph) exactly as the live engine builds it, not YOLO/temporal.

Data: the JSON variant only (pickles are never loaded, they can execute code):
  <root>/pose/{train,test}/<cam>_<vid>_alphapose_tracked_person.json  {person: {frame: {keypoints: [x,y,c]*17}}}
  <root>/gt/test_frame_mask/<cam>_<vid>.npy                           per-frame 0/1

Threshold is chosen on the TRAIN split (normal shopping only) so the test numbers are not tuned
on the test set: the lowest threshold keeping the video-level false alarm rate on train <= --max-fpr.

Usage:
  python eval_poselift.py --root ".../Json_files/data/PoseLift" [--out rapor_poselift.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from behavior_analyzer import PersonBehaviorTrack  # noqa: E402
from skeleton_stgcn import SkeletonActionClassifier  # noqa: E402
from skeleton_temporal import SkeletonGraphTemporalScorer  # noqa: E402

FPS = 15.0
SCORE_EVERY = 4          # frames between model evaluations (~3.75 Hz, similar to the live engine)
MIN_SKEL_FRAMES = 8
_BLANK = np.zeros((1080, 1920, 3), np.uint8)  # PoseLift has no pixels; appearance cues stay neutral


def _load_tracks(path: Path) -> Dict[int, Dict[int, np.ndarray]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    tracks: Dict[int, Dict[int, np.ndarray]] = {}
    for pid, frames in raw.items():
        t: Dict[int, np.ndarray] = {}
        for f, item in frames.items():
            kp = np.asarray(item.get("keypoints") or [], np.float32)
            if kp.size >= 51:
                t[int(f)] = kp[:51].reshape(17, 3)
        if t:
            tracks[int(pid)] = t
    return tracks


def score_video(path: Path, stgcn: SkeletonActionClassifier, graph: SkeletonGraphTemporalScorer, n_frames: int = 0) -> Dict[str, np.ndarray]:
    """Per-frame scores (max over people present): stgcn, graph rule score, and their max."""
    tracks = _load_tracks(path)
    last_f = max((max(t) for t in tracks.values()), default=-1)
    n = max(n_frames, last_f + 1)
    s_st = np.zeros(n, np.float32)
    s_gr = np.zeros(n, np.float32)
    analyzers = {pid: PersonBehaviorTrack() for pid in tracks}
    held_st: Dict[int, float] = {}
    held_gr: Dict[int, float] = {}
    for f in range(n):
        for pid, t in tracks.items():
            kp = t.get(f)
            if kp is None:
                continue  # scores are only read for people present in this frame
            xy, cf = kp[:, :2], kp[:, 2]
            ok = cf > 0.1
            if ok.sum() < 5:
                continue
            x1, y1 = xy[ok].min(axis=0)
            x2, y2 = xy[ok].max(axis=0)
            ba = analyzers[pid]
            ba.update(f / FPS, _BLANK, (int(x1), int(y1), int(x2) + 1, int(y2) + 1), xy, cf)
            if f % SCORE_EVERY == 0 and len(ba.skeleton_frames) >= MIN_SKEL_FRAMES:
                seq = ba.build_skeleton_tensor()
                p = stgcn.predict_prob(seq, use_flip_tta=True) if stgcn.available else None
                held_st[pid] = float(p) if p is not None else 0.0
                held_gr[pid] = float(graph.analyze_sequence(seq)["prob"])
        present = [pid for pid, t in tracks.items() if f in t]
        s_st[f] = max((held_st.get(pid, 0.0) for pid in present), default=0.0)
        s_gr[f] = max((held_gr.get(pid, 0.0) for pid in present), default=0.0)
    return {"stgcn": s_st, "graph": s_gr, "max": np.maximum(s_st, s_gr)}


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def evaluate(root: Path, max_fpr: float = 0.10, limit: int = 0) -> Dict[str, Any]:
    stgcn = SkeletonActionClassifier()
    graph = SkeletonGraphTemporalScorer()
    t0 = time.time()

    train_files = sorted((root / "pose" / "train").glob("*.json"))[: limit or None]
    train_max: Dict[str, List[float]] = {"stgcn": [], "graph": [], "max": []}
    for p in train_files:
        sc = score_video(p, stgcn, graph)
        for k in train_max:
            train_max[k].append(float(sc[k].max()) if len(sc[k]) else 0.0)

    test_files = sorted((root / "pose" / "test").glob("*.json"))[: limit or None]
    per_video: List[Dict[str, Any]] = []
    all_scores: Dict[str, List[np.ndarray]] = {"stgcn": [], "graph": [], "max": []}
    all_labels: List[np.ndarray] = []
    for p in test_files:
        stem = p.name.split("_alphapose")[0]
        gt_path = root / "gt" / "test_frame_mask" / f"{stem}.npy"
        if not gt_path.is_file():
            continue
        gt = np.load(gt_path, allow_pickle=False).astype(np.int64)
        sc = score_video(p, stgcn, graph, n_frames=len(gt))
        for k in all_scores:
            all_scores[k].append(sc[k][: len(gt)])
        all_labels.append(gt)
        per_video.append({
            "video": stem,
            "theft": bool(gt.max() > 0),
            "max_in_theft": {k: float(sc[k][: len(gt)][gt == 1].max()) if gt.max() > 0 else None for k in sc},
            "max_outside_theft": {k: float(sc[k][: len(gt)][gt == 0].max()) if (gt == 0).any() else 0.0 for k in sc},
        })

    labels = np.concatenate(all_labels) if all_labels else np.zeros(0, int)
    out: Dict[str, Any] = {
        "dataset": "PoseLift (real retail CCTV, 6 cameras) — independent of all training data",
        "train_videos": len(train_files),
        "test_videos": len(per_video),
        "test_theft_videos": sum(1 for v in per_video if v["theft"]),
        "test_normal_videos": sum(1 for v in per_video if not v["theft"]),
        "frame_positive_ratio": round(float(labels.mean()), 4) if len(labels) else 0.0,
        "published_baselines_frame_auc": {"STG-NF": 0.6746, "TSGAD": 0.6335, "GEPC": 0.6061},
        "signals": {},
        "seconds": 0.0,
    }
    for k in all_scores:
        scores = np.concatenate(all_scores[k]) if all_scores[k] else np.zeros(0)
        tr = np.asarray(train_max[k]) if train_max[k] else np.zeros(1)
        # Lowest threshold whose video-level false alarm rate on TRAIN (all-normal) stays <= max_fpr.
        thr = float(np.quantile(tr, 1.0 - max_fpr)) + 1e-6 if len(tr) else 0.5
        theft = [v for v in per_video if v["theft"]]
        caught = sum(1 for v in theft if (v["max_in_theft"][k] or 0.0) >= thr)
        false_alarm_videos = sum(1 for v in per_video if v["max_outside_theft"][k] >= thr)
        out["signals"][k] = {
            "frame_auc": round(_auc(scores, labels), 4) if len(scores) else None,
            "threshold_from_train": round(thr, 4),
            "train_video_fpr": round(float((tr >= thr).mean()), 4),
            "test_theft_recall": f"{caught}/{len(theft)}",
            "test_theft_recall_pct": round(100.0 * caught / max(1, len(theft)), 1),
            "test_videos_with_false_alarm": f"{false_alarm_videos}/{len(per_video)}",
        }
    out["per_video"] = per_video
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent PoseLift benchmark of the live skeleton stage.")
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("rapor_poselift.json"))
    ap.add_argument("--max-fpr", type=float, default=0.10)
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos per split (smoke test)")
    args = ap.parse_args()
    res = evaluate(args.root, max_fpr=args.max_fpr, limit=args.limit)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {k: v for k, v in res.items() if k != "per_video"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
