#!/usr/bin/env python3
"""Admin Video Lab'ın gördüğü işaretlenmiş görüntüyü (canlı motorla aynı yol: analiz kareleri + arada iskelet
kaydırma + el yakınlaştırma pencereleri + HUD) bir MP4 dosyasına yazar; uyarıları da listeler.

Kullanım (GPU venv):
  python render_lab_video.py GIRIS.mp4 CIKIS.mp4 [--profile balanced] [--sensitivity 0.65]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "GHOST DETECTION" / "ai_engine"))
os.environ.setdefault("GHOST_DATA_DIR", tempfile.mkdtemp(prefix="ghost_render_"))

from smart_analytics import resolve_performance_profile  # noqa: E402
from video_lab import VideoLabJob  # noqa: E402


class RecordingJob(VideoLabJob):
    """VideoLabJob, her gösterilen kareyi ayrıca bir video dosyasına yazar."""

    def __init__(self, *args, out_path: Path, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.out_path = out_path
        self.writer = None

    def _encode_frame(self, frame: np.ndarray, hud_text: str, alert_flash: bool) -> bytes:
        jpg = super()._encode_frame(frame, hud_text, alert_flash)
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if self.writer is None:
            h, w = img.shape[:2]
            self.writer = cv2.VideoWriter(str(self.out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(self.video_fps or 25.0), (w, h))
        self.writer.write(img)
        return jpg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--profile", default="balanced")
    ap.add_argument("--sensitivity", type=float, default=0.65)
    a = ap.parse_args()
    every_n = int(resolve_performance_profile(a.profile)[1]["process_every_n"])
    job = RecordingJob(
        "render", a.video, a.video.name, playback_speed=1000.0, sensitivity=a.sensitivity,
        live_settings={"performance_profile": a.profile, "process_every_n": every_n, "cooldown_seconds": 20.0},
        out_path=a.out,
    )
    job._run()
    if job.writer is not None:
        job.writer.release()
    print(json.dumps({
        "durum": job.status, "hata": job.error, "kare": job.processed_frames, "analiz_araligi": every_n,
        "uyarilar": [{k: al[k] for k in ("video_sec", "level", "confidence", "reason")} for al in job.alerts],
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
