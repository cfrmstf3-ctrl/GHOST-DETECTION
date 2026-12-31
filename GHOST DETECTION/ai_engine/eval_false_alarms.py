"""Clip-level alert audit: how many clips raise an alert, and which rule raised it.

Runs each video through ONE detector with live-like settings (same path as the Admin video
test: performance-profile cadence, live cooldown, no drawn zones) and records every alert's
`trigger` (pose_rule, bag_rule, visual_hit, visual_sustained, multimodal, exit_without_checkout).
Use normal-shopping folders to find false-alarm sources and theft folders to see what a change
costs in recall.

Memory: a single detector is reused across clips (per-clip person state is reset) and results
are appended to a JSONL file as soon as each clip finishes, so long runs stay at a flat ~2 GB.
Run one audit at a time; several in parallel can exhaust RAM on a desktop.

Usage:
  python eval_false_alarms.py --label normal DIR [--label theft DIR ...] [--offset 0] [--limit 30]
                              [--trace] --out results.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")
CAMERA = "Denetim"


class Auditor:
    def __init__(self, profile: str, sensitivity: float, **settings: object) -> None:
        from detector import DetectorConfig, ShopliftingDetector
        from smart_analytics import resolve_performance_profile

        self.alerts: list = []
        self.cur_sec = 0.0
        tmp = Path(tempfile.mkdtemp(prefix="ghost_fa_"))
        self.cfg = DetectorConfig(**{**dict(
            source="audit", camera_name=CAMERA, mode="pose", sensitivity=sensitivity,
            performance_profile=profile, cooldown_seconds=20.0, motion_gate=False,
            process_every_n=int(resolve_performance_profile(profile)[1]["process_every_n"]),
            alerts_dir=str(tmp / "alerts"),
        ), **settings})
        self.det = ShopliftingDetector(self.cfg, on_alert=lambda ev: self.alerts.append({**ev, "video_sec": self.cur_sec}))
        self.det._load_models_async()
        t0 = time.time()
        while self.det.model is None and time.time() - t0 < 60:
            time.sleep(0.1)
        self.det._active_camera_name = CAMERA
        self.det._async_temporal = False
        self.det._temporal_worker.start()
        if profile != "eco" and not self.det._aux_loaded_once:
            self.det._load_aux_brains()
            self.det._sync_aux_stats()
            self.det._aux_loaded_once = True

    def _reset_clip_state(self, trace: bool) -> None:
        d = self.det
        t_wait = time.time()
        while getattr(d, "_temporal_inflight", None) and time.time() - t_wait < 2.0:
            time.sleep(0.02)
        d.tracks.clear()
        d.exit_rule._j.clear()
        for attr in ("_focus_until", "_temporal_inflight", "_lost_tracks", "_camera_alert_times"):
            obj = getattr(d, attr, None)
            if hasattr(obj, "clear"):
                obj.clear()
        if hasattr(d, "fall_detector"):
            d.fall_detector.prune(set())
        d._pictures.clear()
        d.motion_zoomer.reset()
        d._signal_trace = [] if trace else None
        d._fall_trace = [] if trace else None
        self.alerts.clear()

    def audit(self, path: Path, trace: bool = False, max_seconds: float = 0.0) -> dict:
        from detector_models import PersonTracker

        self._reset_clip_state(trace)
        tracker = PersonTracker(max_missed=20)
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(self.cfg.process_every_n))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if max_seconds and i / fps > max_seconds:
                break
            if i % step:
                continue
            h, w = frame.shape[:2]
            self.cur_sec = i / fps
            work = cv2.resize(frame, (960, int(h * 960 / w))) if w > 960 else frame
            self.det._analyze_frame(work, tracker=tracker, frame_ts=i / fps, raw_frame=frame)
        cap.release()
        self.det.finish_recording(i / fps)
        if self.det._async_temporal:
            time.sleep(0.3)  # let in-flight temporal jobs land
        row = {
            "video": path.name,
            "alerts": len(self.alerts),
            "alarm_alerts": sum(1 for ev in self.alerts if str(ev.get("level", "alarm")) == "alarm"),
            "levels": [str(ev.get("level", "alarm")) for ev in self.alerts],
            "triggers": [str((ev.get("calib_features") or {}).get("trigger", "")) or "?" for ev in self.alerts],
            "reasons": [str(ev.get("reason", "")) for ev in self.alerts],
            "alert_secs": [round(float(ev.get("video_sec", 0.0)), 1) for ev in self.alerts],
            "duration_sec": round(i / fps, 1),
            "alert_features": [dict(ev.get("calib_features") or {}) for ev in self.alerts],
        }
        if trace:
            row["trace"] = self.det._signal_trace or []
            row["fall_trace"] = self.det._fall_trace or []
        self.det._signal_trace = None
        self.det._fall_trace = None
        return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", nargs=2, action="append", metavar=("NAME", "DIR"), required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0, help="skip the first N videos (held-out validation slices)")
    ap.add_argument("--profile", default="balanced")
    ap.add_argument("--sensitivity", type=float, default=0.65)
    ap.add_argument("--out", type=Path, required=True, help="JSONL file, one line per clip (appended)")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="analyse only the first N seconds of each video")
    ap.add_argument("--trace", action="store_true", help="store per-person decision inputs for offline rule tuning")
    a = ap.parse_args()
    os.environ.setdefault("GHOST_DATA_DIR", tempfile.mkdtemp(prefix="ghost_fa_data_"))

    auditor = Auditor(a.profile, a.sensitivity)
    for name, folder in a.label:
        vids = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in VIDEO_EXT)[a.offset:]
        if a.limit:
            vids = vids[: a.limit]
        summary = []
        for n, v in enumerate(vids, 1):
            row = auditor.audit(v, trace=a.trace, max_seconds=a.max_seconds)
            row["group"] = name
            with a.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            summary.append((row["alerts"], row["alarm_alerts"], row["triggers"]))
            print(f"{name} {n}/{len(vids)} {v.name} alerts={row['alerts']} alarm={row['alarm_alerts']}", flush=True)
            del row
        flagged = sum(1 for al, _, _ in summary if al)
        ringing = sum(1 for _, arm, _ in summary if arm)
        print(name, json.dumps({
            "clip_count": len(summary),
            "clips_with_alert": flagged,
            "clips_with_alert_pct": round(100.0 * flagged / max(1, len(summary)), 1),
            "clips_with_alarm": ringing,
            "clips_with_alarm_pct": round(100.0 * ringing / max(1, len(summary)), 1),
            "triggers": dict(Counter(t for _, _, ts in summary for t in ts)),
        }, ensure_ascii=False), flush=True)
    auditor.det._temporal_worker.stop(timeout=2.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
