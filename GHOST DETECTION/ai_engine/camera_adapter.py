"""Camera Stream Producer & Health Telemetry Adapter for Ghost Detection Pro.

Dedicated camera I/O layer extracted from `detector.py`:
  - Supports USB/HD webcams (DirectShow -> MSMF -> ANY), analog BNC cards,
    RTSP/HTTP MJPEG streams (3s open/read timeout), and local video files.
  - Maintains a thread-safe timestamped ring buffer (written ONLY by the reader
    thread) and a single-slot LatestFrameQueue so live latency stays bounded.
  - Tracks per-camera operational health: last frame timestamp, measured FPS,
    reconnect count, and cumulative downtime seconds for the Health & Reports UI.
"""

from __future__ import annotations

import collections
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from active_learning import apply_shutter_tuning
from app_storage import redact_secrets
from pipeline_utils import LatestFrameQueue


class LegacyCameraAdapter:
    """Universal camera reader (Producer stage) with health telemetry."""

    def __init__(self, source: str, pre_seconds: int = 15, buffer_fps: int = 8, logger: Any = None,
                 frame_filter: Optional[Callable[[np.ndarray], np.ndarray]] = None):
        # Applied to every frame before anything else sees it (privacy masks).
        self._frame_filter = frame_filter
        self.source = source.strip()
        self.cap: Optional[cv2.VideoCapture] = None
        self.frame: Optional[np.ndarray] = None
        self.latest_queue: LatestFrameQueue[np.ndarray] = LatestFrameQueue()
        self.lock = threading.Lock()
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.connected = False
        self.backend_name = "NONE"
        self.error: Optional[str] = None
        self._logger = logger

        # Operational health telemetry
        self.started_ts: float = time.time()
        self.last_frame_ts: float = 0.0
        self.frames_read: int = 0
        self.reconnect_count: int = 0
        self.disconnect_since: Optional[float] = None
        self.total_downtime_sec: float = 0.0
        self._fps_ts_window: Deque[float] = collections.deque(maxlen=30)

        self.buffer_fps = max(4, int(buffer_fps))
        self.pre_seconds = max(1, int(pre_seconds))
        self.ring_buffer: Deque[Tuple[float, np.ndarray]] = collections.deque(
            maxlen=max(16, (self.pre_seconds + 2) * self.buffer_fps)
        )
        self._last_buf_time = 0.0
        self._file_period = 0.0
        self._file_next_due = 0.0

    def _is_file_source(self) -> bool:
        s = self.source.lower()
        return not self.source.isdigit() and not s.startswith(("rtsp://", "rtmp://", "http://", "https://", "udp://", "tcp://"))

    def _pace_file(self) -> None:
        """Sleep so a video file advances in real time; resync after a stall instead of racing to catch up."""
        if self._file_period <= 0.0:
            return
        now = time.perf_counter()
        if self._file_next_due <= 0.0 or (now - self._file_next_due) > 0.5:
            self._file_next_due = now
        self._file_next_due += self._file_period
        wait = self._file_next_due - now
        if wait > 0.0:
            time.sleep(wait)

    def _mark_disconnected(self, err_msg: str, now_ts: Optional[float] = None) -> None:
        now = float(now_ts if now_ts is not None else time.time())
        if self.disconnect_since is None:
            self.disconnect_since = now
        self.connected = False
        self.error = err_msg

    def _mark_connected(self, now_ts: Optional[float] = None) -> None:
        now = float(now_ts if now_ts is not None else time.time())
        if self.disconnect_since is not None:
            self.total_downtime_sec += max(0.0, now - self.disconnect_since)
            self.disconnect_since = None
        self.connected = True
        self.error = None

    def _open_capture(self) -> bool:
        if self.cap is not None:
            try:
                self.cap.release()
            except (cv2.error, OSError) as exc:
                if self._logger is not None:
                    self._logger.warning("Kamera serbest birakma hatasi: %s", exc)
            self.cap = None

        if self.source.isdigit():
            idx = int(self.source)
            backends = [
                ("DSHOW", getattr(cv2, "CAP_DSHOW", 700)),
                ("MSMF", getattr(cv2, "CAP_MSMF", 1400)),
                ("ANY", getattr(cv2, "CAP_ANY", 0)),
            ]
            for name, api in backends:
                cap = cv2.VideoCapture(idx, api)
                if cap and cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    # USB cameras often sit at 1 fps until MJPG and 30 fps are requested. A 1 fps
                    # picture looks frozen and the theft rule never sees the hand move.
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    apply_shutter_tuning(cap)
                    ret, test_frame = cap.read()
                    if ret and test_frame is not None and test_frame.size > 0:
                        self.cap = cap
                        self.backend_name = name
                        norm_f = self._prepare_frame(test_frame)
                        now = time.time()
                        with self.lock:
                            self.frame = norm_f
                            self.last_frame_ts = now
                            self.frames_read += 1
                            self._fps_ts_window.append(now)
                        self.latest_queue.put_latest(norm_f)
                        self._mark_connected(now)
                        return True
                    cap.release()
            self._mark_disconnected(f"Kamera acilamadi (ID: {idx}). Baska uygulama kullaniyor olabilir.")
            return False

        params: List[int] = []
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            params += [int(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC), 3000]
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params += [int(cv2.CAP_PROP_READ_TIMEOUT_MSEC), 3000]
        try:
            ffmpeg_api = getattr(cv2, "CAP_FFMPEG", 1900)
            cap = cv2.VideoCapture(self.source, ffmpeg_api, params) if params else cv2.VideoCapture(self.source, ffmpeg_api)
        except (cv2.error, TypeError) as exc:
            if self._logger is not None:
                self._logger.debug("FFmpeg parametreli acilis desteklenmedi, standart acilisa geciliyor: %s", exc)
            cap = cv2.VideoCapture(self.source, getattr(cv2, "CAP_FFMPEG", 1900))
        if (not cap or not cap.isOpened()) and not self.source.lower().startswith(("rtsp://", "http://", "https://")):
            cap = cv2.VideoCapture(self.source)
        if cap and cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap = cap
            self.backend_name = "FFMPEG"
            # A video file is played at its own frame rate (a live stream paces itself).
            self._file_period = 0.0
            self._file_next_due = 0.0
            if self._is_file_source():
                fps_f = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                self._file_period = 1.0 / (fps_f if 1.0 <= fps_f <= 120.0 else 25.0)
            self._mark_connected()
            return True
        self._mark_disconnected(f"Akis/Video acilamadi: {redact_secrets(self.source)}")
        return False

    @staticmethod
    def _normalize_frame(frame: np.ndarray) -> np.ndarray:
        """Handle 1-channel monochrome and 4-channel BGRA frames."""
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return frame

    def _prepare_frame(self, frame: np.ndarray) -> np.ndarray:
        frame = self._normalize_frame(frame)
        return frame if self._frame_filter is None else self._frame_filter(frame)

    def start(self) -> None:
        self.running = True
        self.started_ts = time.time()
        self.thread = threading.Thread(target=self._reader_loop, daemon=True, name="ghost-cam-reader")
        self.thread.start()

    def _reader_loop(self) -> None:
        min_interval = 1.0 / float(self.buffer_fps)
        backoff_sec = 0.5
        last_ok_ts = time.time()

        while self.running:
            if not self.connected or self.cap is None:
                if not self._open_capture():
                    time.sleep(backoff_sec)
                    backoff_sec = min(10.0, backoff_sec * 2.0)
                    continue
                backoff_sec = 0.5
                last_ok_ts = time.time()

            ret, raw = self.cap.read()
            now_r = time.time()
            if not ret or raw is None or raw.size == 0:
                if not self.source.isdigit() and not self.source.lower().startswith(("rtsp://", "http://", "https://")):
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.03)
                    continue
                if (now_r - last_ok_ts) >= 2.0:
                    self.reconnect_count += 1
                    if self._logger is not None:
                        self._logger.warning("Kamera akisi 2sn dondu, yeniden baglaniyor: %s", redact_secrets(self.source))
                    self._mark_disconnected("Kamera akisi 2sn dondu, yeniden baglaniyor.", now_r)
                    if self.cap is not None:
                        try:
                            self.cap.release()
                        except (cv2.error, OSError) as rel_exc:
                            if self._logger is not None:
                                self._logger.warning("Kamera kapatma hatasi: %s", rel_exc)
                        self.cap = None
                    last_ok_ts = now_r
                time.sleep(0.04)
                continue

            backoff_sec = 0.5
            self._pace_file()
            now_r = time.time()
            last_ok_ts = now_r
            frame = self._prepare_frame(raw)

            with self.lock:
                self.frame = frame
                self.last_frame_ts = now_r
                self.frames_read += 1
                self._fps_ts_window.append(now_r)
                if now_r - self._last_buf_time >= min_interval:
                    self._last_buf_time = now_r
                    h, w = frame.shape[:2]
                    if w > 640:
                        small = cv2.resize(frame, (640, max(2, int(h * (640.0 / w)))), interpolation=cv2.INTER_AREA)
                    else:
                        small = frame.copy()
                    self.ring_buffer.append((now_r, small))
            self.latest_queue.put_latest(frame)

    def read(self) -> Optional[np.ndarray]:
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def read_latest(self, timeout: float = 0.02) -> Optional[np.ndarray]:
        fresh = self.latest_queue.get_latest(timeout=timeout)
        if fresh is not None:
            return fresh
        with self.lock:
            return self.frame

    @property
    def dropped_frames(self) -> int:
        return self.latest_queue.dropped

    def measured_fps(self) -> float:
        with self.lock:
            if len(self._fps_ts_window) < 2:
                return 0.0
            span = self._fps_ts_window[-1] - self._fps_ts_window[0]
            if span <= 1e-4:
                return 0.0
            return round((len(self._fps_ts_window) - 1) / span, 1)

    def health_snapshot(self) -> Dict[str, Any]:
        now = time.time()
        downtime = self.total_downtime_sec
        if self.disconnect_since is not None:
            downtime += max(0.0, now - self.disconnect_since)
        last_age = round(now - self.last_frame_ts, 2) if self.last_frame_ts > 0 else None
        return {
            "source_safe": redact_secrets(self.source),
            "connected": bool(self.connected),
            "backend": self.backend_name,
            "error": self.error,
            "frames_read": int(self.frames_read),
            "dropped_frames": int(self.dropped_frames),
            "measured_fps": self.measured_fps(),
            "last_frame_ts": self.last_frame_ts,
            "last_frame_age_sec": last_age,
            "reconnect_count": int(self.reconnect_count),
            "downtime_sec": round(downtime, 1),
        }

    def snapshot_ring_buffer(self) -> List[np.ndarray]:
        with self.lock:
            return [f.copy() for _, f in self.ring_buffer]

    def snapshot_ring_buffer_before(self, alert_ts: float, pre_seconds: float = 15.0) -> List[Tuple[float, np.ndarray]]:
        cutoff = float(alert_ts) - max(1.0, float(pre_seconds))
        with self.lock:
            return [(ts, f.copy()) for ts, f in self.ring_buffer if cutoff <= ts <= float(alert_ts)]

    def snapshot_ring_buffer_after(self, alert_ts: float) -> List[Tuple[float, np.ndarray]]:
        with self.lock:
            return [(ts, f.copy()) for ts, f in self.ring_buffer if ts > float(alert_ts)]

    def stop(self) -> None:
        self.running = False
        self.latest_queue.close()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.5)
        if self.cap is not None:
            try:
                self.cap.release()
            except (cv2.error, OSError) as exc:
                if self._logger is not None:
                    self._logger.warning("Kamera durdurma hatasi: %s", exc)
            self.cap = None
        self.connected = False
