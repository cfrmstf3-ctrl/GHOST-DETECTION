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
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from active_learning import apply_shutter_tuning
from app_storage import ensure_data_dirs, redact_secrets
from pipeline_utils import LatestFrameQueue


def _running_as_windows_service() -> bool:
    """True when the engine runs under the LocalSystem account (installed Windows service)."""
    import os

    if os.name != "nt":
        return False
    user = os.environ.get("USERNAME", "").upper()
    return user == "SYSTEM" or user.endswith("$")


DESKTOP_SESSION_FLAG = "needs_desktop_session.flag"


def _in_session_zero() -> bool:
    try:
        import ctypes

        sid = ctypes.c_ulong(0)
        ok = ctypes.windll.kernel32.ProcessIdToSessionId(ctypes.windll.kernel32.GetCurrentProcessId(), ctypes.byref(sid))
        return bool(ok) and sid.value == 0
    except (AttributeError, OSError):
        return False


def request_desktop_session() -> None:
    """Ask core_engine.exe to run the engine in the signed-in user's session (webcams work there).

    The service polls for this flag and restarts the engine in the active console session,
    still as LocalSystem, so DPAPI secrets and file permissions are unchanged.
    """
    try:
        flag = ensure_data_dirs()["config"] / DESKTOP_SESSION_FLAG
        if not flag.is_file():
            flag.write_text("usb-camera\n", encoding="utf-8")
    except OSError:
        pass


class LegacyCameraAdapter:
    """Universal camera reader (Producer stage) with health telemetry."""

    def __init__(self, source: str, pre_seconds: int = 15, buffer_fps: int = 8, logger: Any = None, loop_file: bool = False, frame_filter: Any = None):
        self.source = source.strip()
        self._frame_filter = frame_filter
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
        # Local video files are test/forensic inputs by default: never loop into live view.
        self.loop_file = bool(loop_file)
        self._ended_file = False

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

    def _prepare_frame(self, frame: np.ndarray) -> np.ndarray:
        out = self._normalize_frame(frame)
        if self._frame_filter is not None:
            try:
                res = self._frame_filter(out)
                if res is not None:
                    out = res
            except Exception:
                pass
        return out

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
            from camera_discovery import local_camera_backends

            for api in local_camera_backends():
                cap = None
                try:
                    cap = cv2.VideoCapture(idx, api)
                    if not cap or not cap.isOpened():
                        continue
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    try:
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                        cap.set(cv2.CAP_PROP_FPS, 60)
                    except (cv2.error, AttributeError):
                        pass
                    apply_shutter_tuning(cap)
                    deadline = time.monotonic() + 1.0
                    while time.monotonic() < deadline:
                        ret, test_frame = cap.read()
                        if ret and test_frame is not None and test_frame.size > 0:
                            self.cap = cap
                            self.backend_name = str(api)
                            try:
                                backend = cap.get(cv2.CAP_PROP_BACKEND)
                                registry = getattr(cv2, "videoio_registry", None)
                                if backend and registry is not None:
                                    self.backend_name = registry.getBackendName(int(backend))
                            except (AttributeError, cv2.error, TypeError, ValueError):
                                pass
                            norm_f = self._normalize_frame(test_frame)
                            now = time.time()
                            with self.lock:
                                self.frame = norm_f
                                self.last_frame_ts = now
                                self.frames_read += 1
                                self._fps_ts_window.append(now)
                            self.latest_queue.put_latest(norm_f)
                            self._mark_connected(now)
                            return True
                        time.sleep(0.05)
                except (cv2.error, OSError, ValueError) as exc:
                    if self._logger is not None:
                        self._logger.debug("Kamera backend acilamadi (id=%d, api=%d): %s", idx, api, exc)
                finally:
                    if cap is not None and cap is not self.cap:
                        cap.release()
            if _running_as_windows_service() and _in_session_zero():
                # Session 0 has no webcam access: the service moves the engine to the user's session.
                request_desktop_session()
                self._mark_disconnected(
                    f"USB kamera (ID: {idx}) icin Windows oturumu bekleniyor. Bilgisayarda bir kullanici oturum acmali."
                )
            elif _running_as_windows_service():
                self._mark_disconnected(
                    f"USB kamera (ID: {idx}) acilamadi. Kamera takili mi ve baska uygulama kullaniyor mu kontrol edin."
                )
            else:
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

    def start(self) -> None:
        self.running = True
        self.started_ts = time.time()
        self.thread = threading.Thread(target=self._reader_loop, daemon=True, name="ghost-cam-reader")
        self.thread.start()

    def _reader_loop(self) -> None:
        min_interval = 1.0 / float(self.buffer_fps)
        backoff_sec = 0.5
        last_ok_ts = time.time()
        is_network = self.source.lower().startswith(("rtsp://", "http://", "https://"))
        is_local_file = (not self.source.isdigit()) and (not is_network)

        while self.running:
            if self._ended_file:
                time.sleep(0.25)
                continue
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
                if is_local_file:
                    if self.loop_file:
                        try:
                            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        except (cv2.error, OSError):
                            pass
                        time.sleep(0.02)
                        continue
                    # End-of-file for test media must NOT loop into live monitoring.
                    self._ended_file = True
                    self._mark_disconnected("Video dosyası sona erdi.", now_r)
                    if self._logger is not None:
                        self._logger.info("Yerel video kaynağı tamamlandı: %s", redact_secrets(self.source))
                    if self.cap is not None:
                        try:
                            self.cap.release()
                        except (cv2.error, OSError):
                            pass
                        self.cap = None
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
            last_ok_ts = now_r
            frame = self._normalize_frame(raw)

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
