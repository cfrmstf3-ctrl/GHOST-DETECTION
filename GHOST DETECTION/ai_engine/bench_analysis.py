"""CPU benchmark of the shared per-frame analysis path (`ShopliftingDetector._analyze_frame`).

Feeds a video through an isolated detector exactly like the Admin video test does and reports
per-frame latency percentiles plus the raw network share, so speed changes can be compared
before/after on the same machine.

Usage:
  python bench_analysis.py VIDEO [VIDEO ...] [--frames 300] [--profile balanced] [--shelf x1,y1,x2,y2]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))


def run(videos, frames: int, profile: str, shelf) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="ghost_bench_"))
    os.environ["GHOST_DATA_DIR"] = str(tmp)
    if shelf:
        (tmp / "config").mkdir(parents=True, exist_ok=True)
        (tmp / "config" / "shelves.json").write_text(json.dumps({"Bench": list(shelf)}), encoding="utf-8")

    from detector import DetectorConfig, ShopliftingDetector
    from detector_models import PersonTracker
    import fast_backend

    cfg = DetectorConfig(source="bench", camera_name="Bench", mode="pose", performance_profile=profile,
                         motion_gate=False, alerts_dir=str(tmp / "alerts"))
    det = ShopliftingDetector(cfg, on_alert=lambda ev: None)
    det._load_models_async()
    t0 = time.time()
    while det.model is None and time.time() - t0 < 60:
        time.sleep(0.2)
    det._active_camera_name = "Bench"
    det._temporal_worker.start()

    net_ms = []
    orig_predict = fast_backend.predict

    def timed_predict(*a, **k):
        s = time.perf_counter()
        r = orig_predict(*a, **k)
        net_ms.append((time.perf_counter() - s) * 1000.0)
        return r

    fast_backend.predict = timed_predict
    per_frame = []
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        tracker = PersonTracker(max_missed=20)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        i = 0
        while i < frames:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            h, w = frame.shape[:2]
            work = cv2.resize(frame, (960, int(h * 960 / w))) if w > 960 else frame
            s = time.perf_counter()
            det._analyze_frame(work, tracker=tracker, frame_ts=i / fps, raw_frame=frame)
            per_frame.append((time.perf_counter() - s) * 1000.0)
        cap.release()
    det._temporal_worker.stop(timeout=2.0)
    fast_backend.predict = orig_predict
    per_frame.sort()
    q = lambda p: round(per_frame[min(len(per_frame) - 1, int(p * len(per_frame)))], 1)
    return {
        "frames": len(per_frame),
        "profile": profile,
        "ms_mean": round(statistics.mean(per_frame), 1),
        "ms_p50": q(0.50),
        "ms_p95": q(0.95),
        "analysis_fps": round(1000.0 / statistics.mean(per_frame), 1),
        "network_calls": len(net_ms),
        "network_ms_total_share_pct": round(100.0 * sum(net_ms) / max(1e-6, sum(per_frame)), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--profile", default="balanced")
    ap.add_argument("--shelf", default="", help="normalized x1,y1,x2,y2 shelf rect for the zoom pass")
    a = ap.parse_args()
    shelf = [float(x) for x in a.shelf.split(",")] if a.shelf else None
    print(json.dumps(run(a.videos, a.frames, a.profile, shelf), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
