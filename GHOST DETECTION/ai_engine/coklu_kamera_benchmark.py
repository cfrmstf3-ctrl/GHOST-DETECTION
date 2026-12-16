"""Multi-camera live benchmark: is every camera watched at the same rate?

Runs the real pipeline threads (camera feeders -> analysis loop -> render) with N in-memory cameras
fed from real store videos at 25 fps, waits for warm-up, then samples each camera's analysis rate.
Motion gate is off so an idle stretch of a clip never hides a scheduling difference.

    python coklu_kamera_benchmark.py --cams 1 3 4 --seconds 20 --profile balanced
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE))

from detector import CameraSlot, DetectorConfig, LegacyCameraAdapter, ShopliftingDetector  # noqa: E402
from pipeline_utils import FramePreprocessor  # noqa: E402

CLIPS = Path.home() / "Masaüstü/ghost_5060/test_videolar/dcsass_shoplifting/Shoplifting Dataset 2.0/shoplifting"
SOURCES = ["shop_lifter_10.mp4", "shop_lifter_100.mp4", "shop_lifter_12.mp4", "shop_lifter_101.mp4",
           "shop_lifter_102.mp4", "shop_lifter_104.mp4"]


class _MemCamera(LegacyCameraAdapter):
    """Feeds pre-decoded frames at a fixed fps; never opens hardware."""

    def __init__(self, frames: List[np.ndarray], fps: float = 25.0):
        super().__init__(source="0", pre_seconds=5, buffer_fps=8)
        self._seq, self._fps = frames, fps

    def start(self) -> None:
        self.running, self.connected, self.error = True, True, None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        i, dt = 0, 1.0 / self._fps
        while self.running:
            fr = self._seq[i % len(self._seq)]
            i += 1
            now = time.time()
            with self.lock:
                self.frame = fr
            self.latest_queue.put_latest(fr)
            if (now - self._last_buf_time) >= (1.0 / float(self.buffer_fps)):
                self._last_buf_time = now
                with self.lock:
                    self.ring_buffer.append((now, fr))
            time.sleep(dt)


def _frames(name: str, n: int = 250) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(CLIPS / name))
    out: List[np.ndarray] = []
    while len(out) < n:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


def run(n_cams: int, seconds: float, profile: str) -> Dict[str, object]:
    with tempfile.TemporaryDirectory() as td:
        cfg = DetectorConfig(source="0", camera_name="Kamera 1", mode="pose", performance_profile=profile,
                             motion_gate=False, alerts_dir=str(Path(td) / "alerts"))
        det = ShopliftingDetector(cfg)
        det._load_models_async()
        slots = []
        for i in range(n_cams):
            cam = _MemCamera(_frames(SOURCES[i % len(SOURCES)]))
            cam.start()
            slots.append(CameraSlot(source=str(i), name=f"Kamera {i + 1}", camera=cam, preprocessor=FramePreprocessor(max_width=960)))
        det.slots = slots
        det.camera = slots[0].camera
        det._start_pipeline_threads()
        time.sleep(6.0)  # warm-up: stage-2 preload, first crowd scans
        samples: Dict[str, List[float]] = {s.name: [] for s in slots}
        total: List[float] = []
        stage_samples: Dict[str, List[float]] = {}
        t_end = time.time() + seconds
        while time.time() < t_end:
            time.sleep(0.25)
            st = dict(det.stats.get("stage_ms") or {})
            for k in ("tek_ag", "kalabalik", "analiz", "jpeg"):
                if k in st:
                    stage_samples.setdefault(k, []).append(float(st[k]))
            if len(stage_samples.get("tek_ag", [])) % 4 == 0:
                for s in slots:
                    samples[s.name].append(float(s.analyze_fps))
                total.append(float(det.stats.get("analyze_fps") or 0.0))
        preview = float(det.stats.get("fps") or 0.0)
        stage = {k: round(statistics.mean(v), 1) for k, v in stage_samples.items()}
        det.stop()
        for s in slots:
            s.camera.running = False
    per_cam = {k: round(statistics.mean(v), 2) for k, v in samples.items()}
    vals = list(per_cam.values())
    return {
        "cams": n_cams,
        "profile": profile,
        "total_analyze_fps": round(statistics.mean(total), 2),
        "per_cam_analyze_fps": per_cam,
        "min_cam": round(min(vals), 2),
        "max_cam": round(max(vals), 2),
        "spread_pct": round(100.0 * (max(vals) - min(vals)) / max(1e-6, max(vals)), 1),
        "preview_fps": round(preview, 1),
        "stage_ms": stage,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", type=int, nargs="+", default=[1, 3, 4])
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--profile", default="balanced")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    results = []
    for n in args.cams:
        r = run(n, args.seconds, args.profile)
        results.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
