"""Active Learning Loop + Camera Hardware Quality / Motion-Blur Monitor.

1) ActiveLearningRecorder:
   Automatically saves short clips + keyframes + telemetry whenever the model's
   calibrated confidence lands in the uncertain band [0.65, 0.85] during live store
   operation. Weekly operator review moves clips into labeled folders and retrains
   the multimodal + temperature-scaled models in one command (`--retrain`).

2) CameraQualityMonitor:
   Monitors incoming camera FPS (target >= 25 FPS to prevent hand motion blur) and
   sharpness / motion blur via Laplacian variance, surfacing warnings in `/stats`.
   Also offers `apply_shutter_tuning(cap)` to reduce auto-exposure motion blur on
   compatible USB / industrial cameras.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence

import cv2
import numpy as np


class ActiveLearningRecorder:
    """Captures uncertain [0.65, 0.85] live clips for weekly active-learning fine-tuning."""

    def __init__(
        self,
        base_dir: Path,
        low_band: float = 0.65,
        high_band: float = 0.85,
        cooldown_sec: float = 45.0,
        max_clips: int = 250,
    ) -> None:
        self.base_dir = Path(base_dir) / "active_learning"
        self.uncertain_dir = self.base_dir / "uncertain"
        self.labeled_dir = self.base_dir / "labeled"
        self.low_band = float(low_band)
        self.high_band = float(high_band)
        self.cooldown_sec = float(cooldown_sec)
        self.max_clips = int(max_clips)
        self._last_saved_ts: Dict[str, float] = {}
        self.saved_count = 0

    def should_capture(self, camera_name: str, prob: float, now: float) -> bool:
        if not (self.low_band <= float(prob) <= self.high_band):
            return False
        last = self._last_saved_ts.get(camera_name, -1e9)
        return (now - last) >= self.cooldown_sec

    def save_uncertain_sample(
        self,
        camera_name: str,
        prob: float,
        frame: np.ndarray,
        frames_clip: Sequence[np.ndarray],
        telemetry: Dict[str, Any],
        now: float,
        fps: float = 10.0,
    ) -> Optional[Path]:
        if not self.should_capture(camera_name, prob, now):
            return None
        self._last_saved_ts[camera_name] = now
        try:
            self.uncertain_dir.mkdir(parents=True, exist_ok=True)
            # Disk cap: prune oldest clips when exceeding max_clips
            existing = sorted(self.uncertain_dir.glob("uncertain_*.json"), key=lambda p: p.stat().st_mtime)
            while len(existing) >= self.max_clips:
                old = existing.pop(0)
                stem = old.stem
                for ext in (".json", ".jpg", ".mp4"):
                    (self.uncertain_dir / f"{stem}{ext}").unlink(missing_ok=True)

            uid = f"uncertain_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:6]}"
            jpg_p = self.uncertain_dir / f"{uid}.jpg"
            mp4_p = self.uncertain_dir / f"{uid}.mp4"
            meta_p = self.uncertain_dir / f"{uid}.json"

            cv2.imwrite(str(jpg_p), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            clip = list(frames_clip)[-int(max(12, fps * 4)):]
            if clip:
                fh, fw = clip[0].shape[:2]
                writer = cv2.VideoWriter(str(mp4_p), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (fw, fh))
                for fr in clip:
                    if fr.shape[1] != fw or fr.shape[0] != fh:
                        fr = cv2.resize(fr, (fw, fh))
                    writer.write(fr)
                writer.release()

            meta_p.write_text(
                json.dumps(
                    {
                        "id": uid,
                        "camera_name": camera_name,
                        "prob": round(float(prob), 4),
                        "band": [self.low_band, self.high_band],
                        "timestamp": datetime.now().isoformat(),
                        "telemetry": telemetry,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            self.saved_count += 1
            return mp4_p
        except Exception:
            return None

    def record_operator_label(
        self,
        alert_record: Optional[Dict[str, Any]],
        verdict: str,
        false_alarm_reason: str = "",
    ) -> Optional[Path]:
        """Archive operator-labeled ('confirmed' / 'false_alarm') pilot store samples for fine-tuning."""
        if not alert_record:
            return None
        v_low = str(verdict or "").strip().lower()
        if v_low in ("confirmed", "caught", "hirsizlik", "shoplifting"):
            cls_dir = self.labeled_dir / "shoplifting"
            label_int = 1
        elif v_low in ("false_alarm", "false", "yanlis_alarm", "normal"):
            cls_dir = self.labeled_dir / "normal"
            label_int = 0
        else:
            return None
        try:
            cls_dir.mkdir(parents=True, exist_ok=True)
            aid = str(alert_record.get("id") or uuid.uuid4().hex[:8])
            dst_meta = cls_dir / f"{aid}.json"
            copied_media: Dict[str, str] = {}
            for key, ext in (("video_path", ".mp4"), ("suspect_image_path", ".jpg")):
                src_s = str(alert_record.get(key) or "").strip()
                if src_s and Path(src_s).is_file():
                    dst_m = cls_dir / f"{aid}{ext}"
                    if not dst_m.exists():
                        shutil.copy2(src_s, dst_m)
                    copied_media[key] = str(dst_m)
            payload = {
                "id": aid,
                "label": label_int,
                "verdict": v_low,
                "false_alarm_reason": false_alarm_reason,
                "camera_name": alert_record.get("camera_name", ""),
                "confidence": alert_record.get("confidence", 0.0),
                "timestamp": alert_record.get("timestamp", ""),
                "recorded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "media": copied_media,
            }
            dst_meta.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            return dst_meta
        except Exception:
            return None


class CameraQualityMonitor:
    """Tracks live camera FPS and motion-blur sharpness (Laplacian variance)."""

    def __init__(self, target_fps: float = 25.0, min_sharpness: float = 55.0) -> None:
        self.target_fps = float(target_fps)
        self.min_sharpness = float(min_sharpness)
        self._ts: Deque[float] = collections.deque(maxlen=40)
        self._last_blur_check = 0.0
        self.camera_fps: float = 0.0
        self.blur_score: float = 100.0
        self.blur_warning: bool = False
        self.low_fps_warning: bool = False

    def observe(self, frame: np.ndarray, now: float) -> Dict[str, Any]:
        self._ts.append(now)
        if len(self._ts) >= 5:
            span = max(1e-3, self._ts[-1] - self._ts[0])
            self.camera_fps = round((len(self._ts) - 1) / span, 1)
            self.low_fps_warning = self.camera_fps < self.target_fps
        if now - self._last_blur_check >= 1.5:
            self._last_blur_check = now
            small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            self.blur_score = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)
            self.blur_warning = self.blur_score < self.min_sharpness
        return {
            "camera_fps": self.camera_fps,
            "blur_score": self.blur_score,
            "blur_warning": self.blur_warning,
            "low_fps_warning": self.low_fps_warning,
        }


def apply_shutter_tuning(cap: cv2.VideoCapture, target_fps: int = 30) -> None:
    """Request higher FPS and disable auto-exposure motion blur when hardware supports it."""
    if os.environ.get("GHOST_TUNE_SHUTTER", "0") != "1":
        return
    try:
        cap.set(cv2.CAP_PROP_FPS, float(target_fps))
        # OpenCV DSHOW/V4L2: disable auto-exposure (0.25 or 0) & shorten exposure to cut hand blur
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_EXPOSURE, -6.0)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Ghost Detection Active Learning manager")
    parser.add_argument("--alerts-dir", default=str(Path(__file__).resolve().parent / "alerts"))
    parser.add_argument("--status", action="store_true", help="Bekleyen belirsiz ve geri bildirim kliplerini raporla")
    parser.add_argument("--retrain", action="store_true", help="Onayli + geri bildirim verileriyle modeli guncelle")
    parser.add_argument("--retrain-pilot", action="store_true", help="Pilot magaza etiketleriyle yerel kalibratoru guncelle")
    args = parser.parse_args()

    alerts = Path(args.alerts_dir)
    uncertain = list((alerts / "active_learning" / "uncertain").glob("*.mp4")) if (alerts / "active_learning" / "uncertain").is_dir() else []
    fb_pos = list((alerts / "feedback" / "confirmed").rglob("*.mp4")) if (alerts / "feedback" / "confirmed").is_dir() else []
    fb_neg = list((alerts / "feedback" / "false_alarm").rglob("*.mp4")) if (alerts / "feedback" / "false_alarm").is_dir() else []
    lbl_pos = list((alerts / "active_learning" / "labeled" / "shoplifting").glob("*.json")) if (alerts / "active_learning" / "labeled" / "shoplifting").is_dir() else []
    lbl_neg = list((alerts / "active_learning" / "labeled" / "normal").glob("*.json")) if (alerts / "active_learning" / "labeled" / "normal").is_dir() else []

    info = {
        "bekleyen_belirsiz_klip": len(uncertain),
        "feedback_onayli_hirsizlik": len(fb_pos),
        "feedback_yanlis_alarm": len(fb_neg),
        "etiketlenmis_yeni_hirsizlik": len(lbl_pos),
        "etiketlenmis_yeni_normal": len(lbl_neg),
    }
    print("ACTIVE_LEARNING_DURUM:", json.dumps(info, ensure_ascii=False, indent=2))
    if args.retrain_pilot:
        from app_storage import ensure_data_dirs
        from store_calibrator import StoreAutoCalibrator

        cal = StoreAutoCalibrator(ensure_data_dirs()["config"], alerts)
        replayed = 0
        for cls_name, verd in (("shoplifting", "confirmed"), ("normal", "false_alarm")):
            cdir = alerts / "active_learning" / "labeled" / cls_name
            if not cdir.is_dir():
                continue
            for jp in sorted(cdir.glob("*.json")):
                try:
                    rec = json.loads(jp.read_text(encoding="utf-8"))
                    cal.record_verdict(str(rec.get("id", jp.stem)), verd, alert_record=rec)
                    replayed += 1
                except Exception:
                    continue
        print("PILOT_KALIBRASYON_GUNCELLENDI:", json.dumps({"ornek_sayisi": replayed, "ozet": cal.summary()}, ensure_ascii=False, indent=2))
    if args.retrain:
        from multimodal_trainer import run_training
        print("Haftalik aktif ogrenme guncellemesi baslatiliyor...")
        run_training()


if __name__ == "__main__":
    main()
