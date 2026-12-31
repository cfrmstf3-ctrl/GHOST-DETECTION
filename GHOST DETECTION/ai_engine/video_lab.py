"""Admin Live Visual Theft Video Test Lab for Ghost Detection Pro.

Allows an administrator to upload any test video (MP4/AVI/MOV/MKV) and watch the
real Ghost Detection AI engine inspect it LIVE frame-by-frame in the browser via
MJPEG stream + real-time signal timeline + detected alert snapshots — completely
isolated from live store cameras and production `alerts.db`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from detector import DetectorConfig, ShopliftingDetector
from detector_models import PersonTracker
from overlay_renderer import draw_crowd_person, draw_person_overlay
from pipeline_utils import LOOKS_PER_SEC, LightweightBoxPropagator
from smart_analytics import render_best_dual_hand_zooms


class VideoLabJob:
    """Single isolated video test run with live annotated MJPEG frames & timeline."""

    def __init__(
        self,
        job_id: str,
        video_path: Path,
        filename: str,
        playback_speed: float = 1.0,
        sensitivity: float = 0.65,
        logger: Any = None,
        live_settings: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.job_id = job_id
        # When set, the test runs with a live camera's exact settings (zones, calibration,
        # sensitivity, cooldown, performance profile and frame cadence) so results match live.
        self.live = dict(live_settings or {})
        self.video_path = Path(video_path)
        self.filename = filename
        self.playback_speed = max(0.25, min(4.0, float(playback_speed)))
        self.sensitivity = float(sensitivity)
        self._logger = logger

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.status: str = "starting"  # starting | running | completed | stopped | error
        self.error: str = ""
        self.created_utc: str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.total_frames: int = 0
        self.processed_frames: int = 0
        self.video_fps: float = 25.0
        self.duration_sec: float = 0.0
        self.current_sec: float = 0.0
        self.latest_jpeg: Optional[bytes] = None
        self.frame_seq: int = 0
        self.alerts: List[Dict[str, Any]] = []
        self.timeline: List[Dict[str, Any]] = []
        self.max_conf_seen: float = 0.0
        self.detected_theft: bool = False

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"ghost-videolab-{self.job_id}")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _encode_frame(self, frame: np.ndarray, hud_text: str, alert_flash: bool) -> bytes:
        h, w = frame.shape[:2]
        if w > 960:
            nh = max(2, int(h * (960.0 / float(w))))
            view = cv2.resize(frame, (960, nh), interpolation=cv2.INTER_AREA)
        else:
            view = frame.copy()
        vh, vw = view.shape[:2]
        # Top HUD banner so operator clearly sees frame progress & detection verdict
        bar_col = (24, 24, 180) if alert_flash else (16, 22, 36)
        cv2.rectangle(view, (0, 0), (vw, 34), bar_col, -1)
        cv2.putText(view, hud_text[:95], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 248, 255), 1, cv2.LINE_AA)
        if alert_flash:
            cv2.rectangle(view, (2, 2), (vw - 3, vh - 3), (40, 40, 255), 5)
        ok, buf = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        return buf.tobytes() if ok else b""

    def _run(self) -> None:
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"ghost_vlab_{self.job_id}_"))
        det: Optional[ShopliftingDetector] = None
        cap: Optional[cv2.VideoCapture] = None
        try:
            cap = cv2.VideoCapture(str(self.video_path))
            if not cap or not cap.isOpened():
                with self._lock:
                    self.status = "error"
                    self.error = "Video dosyası açılamadı (desteklenen biçimler: MP4, AVI, MOV, MKV)."
                return

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if fps < 5.0 or fps > 120.0:
                fps = 25.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            with self._lock:
                self.video_fps = round(fps, 1)
                self.total_frames = total
                self.duration_sec = round(total / fps, 1) if total > 0 else 0.0
                self.status = "running"

            # Isolated ShopliftingDetector instance (never touches live store cameras or live alerts.db)
            live = self.live
            cam_name = str(live.get("camera_name") or "Video Test Laboratuvari")
            cfg = DetectorConfig(
                source=str(self.video_path),
                camera_name=cam_name,
                mode="pose",
                sensitivity=float(live.get("sensitivity", self.sensitivity)),
                imgsz=int(live.get("imgsz", 320)),
                process_every_n=int(live.get("process_every_n", 1)),
                cooldown_seconds=float(live.get("cooldown_seconds", 8.0)),
                performance_profile=str(live.get("performance_profile", "balanced")),
                vlm_check_enabled=bool(live.get("vlm_check_enabled", False)),
                cloud_vlm_url=str(live.get("cloud_vlm_url", "") or ""),
                license_key=str(live.get("license_key", "") or ""),
                license_id=str(live.get("license_id", "") or ""),
                motion_gate=False,
                clip_pre_seconds=2,
                clip_post_seconds=2,
                alerts_dir=str(tmp_dir / "alerts"),
            )

            def _on_lab_alert(ev: Dict[str, Any]) -> None:
                with self._lock:
                    cur_s = self.current_sec
                    self.detected_theft = True
                    self.alerts.append({
                        "id": str(ev.get("id", "")),
                        "video_sec": round(cur_s, 1),
                        "confidence": float(ev.get("confidence", 0.0)),
                        "reason": str(ev.get("reason", "")),
                        "level": str(ev.get("level", "alarm")),
                        "signal_timeline": list(ev.get("signal_timeline", [])),
                        "snapshot_base64": str(ev.get("suspect_image_base64", "")),
                    })

            det = ShopliftingDetector(cfg, on_alert=_on_lab_alert)
            det._load_models_async()
            det._active_camera_name = cam_name
            det._async_temporal = False
            if det._profile_key != "eco" and not det._aux_loaded_once:
                det._load_aux_brains()
                det._sync_aux_stats()
                det._aux_loaded_once = True
            tracker = PersonTracker(max_missed=20)
            propagator = LightweightBoxPropagator(max_extrapolate_sec=0.75)
            det._active_propagator = propagator
            det._temporal_worker.start()

            frame_idx = 0
            alert_flash_until = -1.0
            target_dt = (1.0 / min(60.0, max(8.0, fps))) / self.playback_speed  # playback-speed paced up to 60 FPS
            analysis_stride = max(1, int(cfg.process_every_n), int(round(fps / LOOKS_PER_SEC)))  # like the live camera
            preview_stride = max(1, int(round(fps / 60.0)))

            while not self._stop.is_set():
                t0 = time.perf_counter()
                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    break
                frame_idx += 1
                cur_sec = frame_idx / fps

                h, w = frame.shape[:2]
                if w > 960:
                    work_frame = cv2.resize(
                        frame, (960, max(2, int(round(h * 960.0 / w)))), interpolation=cv2.INTER_AREA
                    )
                else:
                    work_frame = frame

                prev_alert_cnt = len(self.alerts)
                should_analyze = (frame_idx == 1) or (analysis_stride <= 1) or (frame_idx % analysis_stride == 0)
                propagator.note_frame(work_frame, cur_sec)
                if should_analyze:
                    annotated = det._analyze_frame(work_frame, tracker=tracker, frame_ts=cur_sec, raw_frame=frame)
                else:
                    annotated = work_frame.copy()
                    fh_p, fw_p = annotated.shape[:2]
                    draw_kps = bool(det.config.draw_skeleton)
                    carried = propagator.propagate(cur_sec, fw_p, fh_p, frame=work_frame)
                    for item in carried:
                        bx1, by1, bx2, by2 = item["bbox"]
                        if item.get("group") == "crowd":
                            draw_crowd_person(annotated, (bx1, by1, bx2, by2), str(item.get("label", "")))
                            continue
                        ov = item.get("overlay")
                        if ov is not None:
                            draw_person_overlay(
                                annotated,
                                bbox=(bx1, by1, bx2, by2),
                                track_id=int(item["track_id"]),
                                activity_label=str(ov.get("activity") or ""),
                                status_label=str(ov.get("status") or ""),
                                alert_state=str(ov.get("state") or "normal"),
                                mask=None,
                                kps=ov.get("kps") if draw_kps else None,
                                confs=ov.get("kcf") if draw_kps else None,
                                pocket_box=ov.get("pocket"),
                            )
                        else:
                            col = item["color"]
                            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), col, 3 if item["confirmed"] else 2)
                            cv2.putText(annotated, item["label"], (bx1, max(20, by1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
                    if det.config.focus_zoom_enabled and carried:
                        render_best_dual_hand_zooms(raw_frame=frame, annotated=annotated, items=carried, now=cur_sec)

                new_alert = len(self.alerts) > prev_alert_cnt
                if new_alert:
                    alert_flash_until = cur_sec + 2.5

                # Summarize true calibrated suspicion score across all live signals (matches Live View)
                max_p = 0.0
                top_state = "Normal"
                for tr in det.tracks.values():
                    p = max(
                        float(tr.last_person_score),
                        float(tr.suspicion_score),
                        float(tr.last_fused_prob),
                        float(tr.last_multimodal_prob),
                        float(tr.last_temporal_prob),
                        float(tr.signals.shop_ema),
                        float(max(tr.yolo_shop_hist)) if tr.yolo_shop_hist else 0.0,
                    )
                    if p > max_p:
                        max_p = p
                        top_state = str(tr.intake.last_zone_label or tr.stage or "Normal")
                if self.alerts:
                    max_p = max(max_p, max(float(a.get("confidence", 0.0)) / 100.0 for a in self.alerts))

                flash = cur_sec <= alert_flash_until
                hud = (
                    f"TEST | {cur_sec:05.1f}s/{self.duration_sec:05.1f}s | Kare {frame_idx}/{total or '?'} | "
                    f"Durum: {'UYARI' if flash else top_state} | Skor: %{round(max_p * 100)} | Alarm: {len(self.alerts)}"
                )
                jpg = self._encode_frame(annotated, hud, flash) if (
                    frame_idx == 1 or frame_idx % preview_stride == 0 or new_alert
                ) else None

                with self._lock:
                    self.processed_frames = frame_idx
                    self.current_sec = round(cur_sec, 2)
                    self.max_conf_seen = max(self.max_conf_seen, round(max_p * 100.0, 1))
                    if jpg:
                        self.latest_jpeg = jpg
                        self.frame_seq += 1
                    if frame_idx % max(1, int(fps // 3)) == 0 or new_alert:
                        self.timeline.append({
                            "sec": round(cur_sec, 1),
                            "score_pct": round(max_p * 100.0, 1),
                            "state": "UYARI" if new_alert else top_state,
                            "persons": len(det.tracks),
                            "alert": new_alert,
                        })
                        if len(self.timeline) > 300:
                            self.timeline = self.timeline[-300:]

                # Real-time pacing only when processing is faster than source FPS.
                # Never slow down intentionally; if CPU is busy we run as fast as possible.
                elapsed = time.perf_counter() - t0
                remain = target_dt - elapsed
                if remain > 0.001:
                    time.sleep(min(0.05, remain))

            if not self._stop.is_set():
                det.finish_recording(frame_idx / fps)
            with self._lock:
                self.status = "stopped" if self._stop.is_set() else "completed"
        except (OSError, cv2.error, RuntimeError, ValueError) as exc:
            if self._logger is not None:
                self._logger.error("Video Lab calisma hatasi (%s): %s", self.job_id, exc)
            with self._lock:
                self.status = "error"
                self.error = str(exc)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except (cv2.error, OSError):
                    pass
            if det is not None:
                try:
                    det._temporal_worker.stop(timeout=1.5)
                    det.clip_queue.stop()
                    det._io_worker.stop(timeout=1.5)
                    det.event_bus.close()
                except (OSError, RuntimeError):
                    pass
            try:
                import shutil

                shutil.rmtree(tmp_dir, ignore_errors=True)
            except OSError:
                pass

    def snapshot_status(self) -> Dict[str, Any]:
        with self._lock:
            pct = round((self.processed_frames / max(1, self.total_frames)) * 100.0, 1) if self.total_frames > 0 else 0.0
            return {
                "job_id": self.job_id,
                "filename": self.filename,
                "status": self.status,
                "error": self.error,
                "created_utc": self.created_utc,
                "processed_frames": self.processed_frames,
                "total_frames": self.total_frames,
                "progress_pct": min(100.0, pct),
                "current_sec": self.current_sec,
                "duration_sec": self.duration_sec,
                "video_fps": self.video_fps,
                "max_conf_seen": self.max_conf_seen,
                "detected_theft": self.detected_theft,
                "alert_count": len(self.alerts),
                "alerts": list(self.alerts),
                "timeline": list(self.timeline),
            }

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self.latest_jpeg


MULTI_CAM_MAX = 8
UPLOAD_HOURS = 24.0


class MultiCameraLab:
    """Up to 8 videos played as 8 live cameras through ONE engine, exactly like a multi-camera store.

    Each video is a camera source: it plays at its own frame rate and loops at the end like a camera
    that never stops; the engine shares its network across the cameras round-robin, so the load is
    the real load of that many cameras on this PC. Alerts go to a temporary folder, never to the
    store's alert history.
    """

    def __init__(self, videos: List[Tuple[Path, str]], sensitivity: float = 0.65, logger: Any = None, vlm_check_enabled: bool = False) -> None:
        if not videos:
            raise ValueError("En az bir video gerekli.")
        if len(videos) > MULTI_CAM_MAX:
            raise ValueError(f"En fazla {MULTI_CAM_MAX} kamera.")
        self.session_id = uuid.uuid4().hex[:10]
        self.videos = [(Path(p), str(name)) for p, name in videos]
        self.cam_names = [f"Test Kamera {i + 1}" for i in range(len(self.videos))]
        self.sensitivity = float(sensitivity)
        self.vlm_check_enabled = bool(vlm_check_enabled)
        self._logger = logger
        self._lock = threading.Lock()
        self.status = "starting"  # starting | running | stopped | error
        self.error = ""
        self.started_ts = time.time()
        self.alerts: List[Dict[str, Any]] = []
        self._tmp_dir = Path(tempfile.mkdtemp(prefix=f"ghost_mcam_{self.session_id}_"))
        self._totals: List[int] = []
        for p, _ in self.videos:
            cap = cv2.VideoCapture(str(p))
            self._totals.append(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if cap.isOpened() else 0)
            cap.release()
        self._last_cams: List[Dict[str, Any]] = []
        self.det: Optional[ShopliftingDetector] = None

    def start(self) -> None:
        first_path, _ = self.videos[0]
        extra = "\n".join(f"{name}|{p}" for (p, _), name in zip(self.videos[1:], self.cam_names[1:], strict=False))
        cfg = DetectorConfig(
            source=str(first_path),
            camera_name=self.cam_names[0],
            extra_cameras=extra,
            mode="pose",
            sensitivity=self.sensitivity,
            cooldown_seconds=8.0,
            vlm_check_enabled=self.vlm_check_enabled,
            motion_gate=True,
            clip_pre_seconds=2,
            clip_post_seconds=2,
            alerts_dir=str(self._tmp_dir / "alerts"),
        )

        def _on_alert(ev: Dict[str, Any]) -> None:
            with self._lock:
                self.alerts.append({
                    "id": str(ev.get("id", "")),
                    "camera": str(ev.get("camera_name", "")),
                    "elapsed_sec": round(time.time() - self.started_ts, 1),
                    "confidence": float(ev.get("confidence", 0.0)),
                    "reason": str(ev.get("reason", "")),
                    "snapshot_base64": str(ev.get("suspect_image_base64", "")),
                })
                if len(self.alerts) > 200:
                    self.alerts = self.alerts[-200:]

        try:
            self.det = ShopliftingDetector(cfg, on_alert=_on_alert)
            self.det.start()
            with self._lock:
                self.status = "running"
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            with self._lock:
                self.status = "error"
                self.error = str(exc)
            if self._logger is not None:
                self._logger.error("Coklu kamera testi baslatilamadi: %s", exc)

    def stop(self) -> None:
        det = self.det
        if det is not None:
            self._last_cams = self._camera_rows()
            try:
                det.stop()
            except (OSError, RuntimeError) as exc:
                if self._logger is not None:
                    self._logger.warning("Coklu kamera testi durdurma hatasi: %s", exc)
        with self._lock:
            if self.status in ("starting", "running"):
                self.status = "stopped"
        import shutil

        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _camera_rows(self) -> List[Dict[str, Any]]:
        det = self.det
        slots = list(det.slots) if det is not None else []
        with self._lock:
            alert_counts: Dict[str, int] = {}
            for a in self.alerts:
                alert_counts[a["camera"]] = alert_counts.get(a["camera"], 0) + 1
        rows = []
        for i, ((_, fname), cname) in enumerate(zip(self.videos, self.cam_names, strict=False)):
            slot = slots[i] if i < len(slots) else None
            frames = int(slot.camera.frames_read) if slot is not None else 0
            total = self._totals[i] if i < len(self._totals) else 0
            rows.append({
                "index": i,
                "camera": cname,
                "filename": fname,
                "connected": bool(slot.camera.connected) if slot is not None else False,
                "persons": int(slot.person_count) if slot is not None else 0,
                "alerts": alert_counts.get(cname, 0),
                "loop": (frames // total + 1) if total > 0 else 1,
                "progress_pct": round(100.0 * (frames % total) / total, 1) if total > 0 else 0.0,
            })
        return rows

    def snapshot_status(self) -> Dict[str, Any]:
        det = self.det
        running = self.status == "running" and det is not None and det.running
        cams = self._camera_rows() if running else (self._last_cams or self._camera_rows())
        stats = det.stats if det is not None else {}
        with self._lock:
            return {
                "session_id": self.session_id,
                "status": self.status,
                "error": self.error or (stats.get("error") or ""),
                "model_loaded": bool(stats.get("model_loaded")),
                "elapsed_sec": round(time.time() - self.started_ts, 1),
                "camera_count": len(self.videos),
                "display_fps": float(stats.get("fps") or 0.0),
                "analyze_fps": float(stats.get("analyze_fps") or 0.0),
                "cameras": cams,
                "alert_count": len(self.alerts),
                "alerts": list(self.alerts[-24:]),
            }

    def get_camera_jpeg(self, index: int) -> Tuple[Optional[bytes], int]:
        det = self.det
        if det is None or not det.running:
            return None, -1
        return det.get_camera_view_jpeg(index, max_width=640)


class VideoLabManager:
    """Manages admin test-video jobs (bounded to keep RAM clean)."""

    def __init__(self, uploads_dir: Path, logger: Any = None) -> None:
        self.uploads_dir = Path(uploads_dir) / "video_lab"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self._logger = logger
        self._lock = threading.Lock()
        self._jobs: Dict[str, VideoLabJob] = {}
        self._multi: Optional[MultiCameraLab] = None

    def clean(self, now: Optional[float] = None) -> int:
        """Uploaded test videos show people too: they go after a day, unless a test is using them."""
        now = time.time() if now is None else float(now)
        with self._lock:
            jobs = [j for j in self._jobs.values() if j.status in ("starting", "running")]
            multi = self._multi if self._multi is not None and self._multi.status in ("starting", "running") else None
        used = {j.video_path.resolve() for j in jobs} | ({p.resolve() for p, _ in multi.videos} if multi else set())
        removed = 0
        old_folder = self.uploads_dir.parent / "uploads" / "video_lab"  # versions before 2.5 had a second one
        for p in (p for folder in (self.uploads_dir, old_folder) if folder.is_dir() for p in folder.iterdir()):
            try:
                if p.is_file() and p.resolve() not in used and now - p.stat().st_mtime > UPLOAD_HOURS * 3600.0:
                    p.unlink()
                    removed += 1
            except OSError:
                continue
        return removed

    def save_upload(self, video_bytes: bytes, filename: str) -> Path:
        safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in Path(filename).name)
        if not safe.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")):
            safe += ".mp4"
        target = self.uploads_dir / f"{uuid.uuid4().hex[:8]}_{safe}"
        target.write_bytes(video_bytes or b"")
        return target

    def start_multi(self, videos: List[Tuple[Path, str]], sensitivity: float = 0.65, vlm_check_enabled: bool = False) -> MultiCameraLab:
        """One multi-camera test at a time; single-video tests are stopped so the CPU load is honest."""
        session = MultiCameraLab(videos, sensitivity=sensitivity, logger=self._logger, vlm_check_enabled=vlm_check_enabled)
        with self._lock:
            old = self._multi
            running_jobs = [j for j in self._jobs.values() if j.status == "running"]
            self._multi = session
        if old is not None:
            old.stop()
        for j in running_jobs:
            j.stop()
        session.start()
        return session

    def get_multi(self) -> Optional[MultiCameraLab]:
        with self._lock:
            return self._multi

    def stop_multi(self) -> bool:
        session = self.get_multi()
        if session is None:
            return False
        session.stop()
        return True

    def start_job(
        self,
        video_bytes: Optional[bytes] = None,
        filename: str = "test_video.mp4",
        existing_path: Optional[Path] = None,
        playback_speed: float = 1.0,
        sensitivity: float = 0.65,
        live_settings: Optional[Dict[str, Any]] = None,
    ) -> VideoLabJob:
        job_id = uuid.uuid4().hex[:10]
        if existing_path is not None and existing_path.is_file():
            target = existing_path
            display_name = existing_path.name
        else:
            safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in Path(filename).name)
            if not safe.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")):
                safe += ".mp4"
            target = self.uploads_dir / f"{job_id}_{safe}"
            target.write_bytes(video_bytes or b"")
            display_name = Path(filename).name

        job = VideoLabJob(
            job_id=job_id,
            video_path=target,
            filename=display_name,
            playback_speed=playback_speed,
            sensitivity=sensitivity,
            logger=self._logger,
            live_settings=live_settings,
        )
        with self._lock:
            # Stop older running jobs so CPU stays fast & responsive for the active visual test
            for old in list(self._jobs.values()):
                if old.status == "running":
                    old.stop()
            self._jobs[job_id] = job
            if len(self._jobs) > 12:
                oldest_id = next(iter(self._jobs))
                self._jobs.pop(oldest_id, None)
        multi = self.get_multi()
        if multi is not None and multi.status == "running":
            multi.stop()
        job.start()
        return job

    def get_job(self, job_id: str) -> Optional[VideoLabJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def stop_job(self, job_id: str) -> bool:
        job = self.get_job(job_id)
        if job is None:
            return False
        job.stop()
        return True

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [j.snapshot_status() for j in reversed(list(self._jobs.values()))]
