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
import logging
import math
import os
import re
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from active_learning import apply_shutter_tuning
from app_storage import ensure_data_dirs, redact_secrets
from camera_discovery import camera_started, camera_stopped, local_camera_backends, next_picture
from gpu_twin import graphics
from pipeline_utils import LatestFrameQueue, fast_imencode_jpeg


def _running_as_windows_service() -> bool:
    """True when the engine runs under the LocalSystem account (installed Windows service)."""
    if os.name != "nt":
        return False
    user = os.environ.get("USERNAME", "").upper()
    return user == "SYSTEM" or user.endswith("$")


DESKTOP_SESSION_FLAG = "needs_desktop_session.flag"
_left_open: List[cv2.VideoCapture] = []  # see LegacyCameraAdapter._close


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


def restart_engine() -> None:
    """End this process; the Windows service starts a new one after five seconds."""
    if _running_as_windows_service():
        graphics.leaving()
        logging.shutdown()
        os._exit(1)


def derive_sub_stream_url(url: str) -> Optional[str]:
    """Derive a low-bandwidth NVR/IPC sub-stream URL (D1/640x360) from a 1080p/4K RTSP main-stream URL.

    Supports Hikvision, Dahua/Amcrest, Uniview/UNV, Reolink, Axis, and generic mainstream URLs.
    Returns None if not an RTSP main-stream or already a sub-stream.
    """
    src = str(url or "").strip()
    if not src.lower().startswith("rtsp://"):
        return None
    # Hikvision / HiLook: /Streaming/Channels/101 -> 102, 201 -> 202, 1201 -> 1202
    m = re.search(r"(/Streaming/Channels/\d+)01(\b|[/?#])", src, flags=re.IGNORECASE)
    if m:
        return src[: m.start()] + m.group(1) + "02" + m.group(2) + src[m.end() :]
    # Dahua / Amcrest / Lorex: subtype=0 -> subtype=1
    if re.search(r"([?&]subtype=)0(\b|&|$)", src, flags=re.IGNORECASE):
        return re.sub(r"([?&]subtype=)0(\b|&|$)", r"\g<1>1\2", src, count=1, flags=re.IGNORECASE)
    # Uniview / UNV: /media/video1 -> /media/video2
    if re.search(r"(/media/video)1(\b|[/?#]|$)", src, flags=re.IGNORECASE):
        return re.sub(r"(/media/video)1(\b|[/?#]|$)", r"\g<1>2\2", src, count=1, flags=re.IGNORECASE)
    # Reolink: h264Preview_01_main -> h264Preview_01_sub
    if re.search(r"(_\d+_)main(\b|[/?#]|$)", src, flags=re.IGNORECASE):
        return re.sub(r"(_\d+_)main(\b|[/?#]|$)", r"\g<1>sub\2", src, count=1, flags=re.IGNORECASE)
    # Axis: streamprofile=high -> streamprofile=low
    if re.search(r"([?&]streamprofile=)high(\b|&|$)", src, flags=re.IGNORECASE):
        return re.sub(r"([?&]streamprofile=)high(\b|&|$)", r"\g<1>low\2", src, count=1, flags=re.IGNORECASE)
    # Generic: /mainstream -> /substream or /stream1 -> /stream2
    if re.search(r"/mainstream(\b|[/?#]|$)", src, flags=re.IGNORECASE):
        return re.sub(r"/mainstream(\b|[/?#]|$)", r"/substream\1", src, count=1, flags=re.IGNORECASE)
    return None


def build_ffmpeg_rtsp_options() -> str:
    """Low-latency TCP RTSP options for OpenCV FFmpeg backend (avoids UDP packet loss & 3s buffer lag)."""
    return "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|stimeout;3000000"


class LegacyCameraAdapter:
    """Universal camera reader (Producer stage) with health telemetry."""

    # Longest time one call into the driver may take before its reader is given up (see `revive`). Healthy ones answer
    # within 3 s; opening a webcam through Media Foundation can take half a minute.
    OPEN_LIMIT_SEC, READ_LIMIT_SEC = 45.0, 5.0
    GRACE_SEC = 1.0  # a PC that just woke up is late everywhere: let the reader catch up first

    def __init__(
        self,
        source: str,
        pre_seconds: int = 15,
        buffer_fps: int = 8,
        logger: Any = None,
        loop_file: bool = False,
        frame_filter: Any = None,
        compressed_buffer: bool = True,
        buffer_jpeg_quality: int = 78,
        sub_stream_source: str = "",
        auto_sub_stream: Optional[bool] = None,
    ):
        self.source = source.strip()
        self.main_source = self.source
        explicit_sub = str(sub_stream_source or "").strip()
        want_auto_sub = (
            os.environ.get("GHOST_DUAL_STREAM", "0").strip() == "1"
            if auto_sub_stream is None
            else bool(auto_sub_stream)
        )
        derived_sub = explicit_sub or (derive_sub_stream_url(self.source) if want_auto_sub else None)
        self.sub_stream_source: Optional[str] = derived_sub if (derived_sub and derived_sub != self.source) else None
        self.analysis_source: str = self.sub_stream_source or self.source
        self.dual_stream_active: bool = bool(self.sub_stream_source)
        self._frame_filter = frame_filter
        self.mirror = False  # flip left-right right after reading, so view, analysis and clips all agree
        self.frame: Optional[np.ndarray] = None
        self.latest_queue: LatestFrameQueue[np.ndarray] = LatestFrameQueue()
        self.lock = threading.Lock()
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.connected = False
        self.backend_name = "NONE"
        self.backend_api = 0  # OpenCV backend a local camera was opened with
        self.error: Optional[str] = None
        self._logger = logger
        # Local video files are test/forensic inputs by default: never loop into live view.
        self.loop_file = bool(loop_file)
        self._ended_file = False
        self._call_until = math.inf  # when the reader must be back from the driver; none has asked it yet
        self._overdue_since: Optional[float] = None
        self._given_up = 0  # readers left hanging in the driver since the last picture

        # Operational health telemetry
        self.started_ts: float = time.time()
        self.last_frame_ts: float = 0.0
        self.frames_read: int = 0
        self.reconnect_count: int = 0
        self.disconnect_since: Optional[float] = None
        self.total_downtime_sec: float = 0.0
        self._fps_ts_window: Deque[float] = collections.deque(maxlen=30)

        self.buffer_fps = max(4, int(buffer_fps))
        self.idle_buffer_fps = 2.0
        self._active_until: float = time.time() + 10.0  # start active; smoothly drops to 2 FPS in empty aisles
        self.hw_decode_active: bool = False
        self.pre_seconds = max(1, int(pre_seconds))
        self.compressed_buffer = bool(compressed_buffer)
        self.buffer_jpeg_quality = max(45, min(95, int(buffer_jpeg_quality)))
        # Retain at least 24s (or pre_seconds + 18s) of compressed JPEGs (~6.5 MB/cam) so even after
        # LastLook/ClipAI/Cloud-VLM waits, the exact [theft - pre, theft + post] window is NEVER evicted.
        self._ring_retention_sec = max(24, self.pre_seconds + 18)
        self.ring_buffer: Deque[Tuple[float, Any]] = collections.deque(
            maxlen=max(32, self._ring_retention_sec * self.buffer_fps)
        )
        self._ring_bytes: int = 0
        self._last_buf_time = 0.0

    def clear_ring_buffer(self) -> None:
        """Flush buffered frames (e.g. after toggling camera mirror orientation so clips never mix orientations)."""
        with self.lock:
            self.ring_buffer.clear()
            self._ring_bytes = 0
            self._last_buf_time = 0.0

    def set_activity_hint(self, active: bool, hold_sec: float = 6.0, now: Optional[float] = None) -> None:
        """Keep ring buffer at full 8 FPS when people/motion are present; throttle to 2 FPS in empty aisles."""
        ts = float(time.time() if now is None else now)
        if active:
            self._active_until = max(self._active_until, ts + max(1.0, float(hold_sec)))
        elif ts > self._active_until:
            self._active_until = ts - 1.0

    def prepare_frame(self, frame: np.ndarray) -> np.ndarray:
        """The picture as the whole program sees it: mirrored if wanted, and black behind the privacy masks."""
        out = self._normalize_frame(frame)
        if self.mirror:
            out = cv2.flip(out, 1)
        return out if self._frame_filter is None else self._frame_filter(out)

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

    def _open_local(self, idx: int) -> Optional[Tuple[cv2.VideoCapture, np.ndarray]]:
        """The camera on the first backend that really delivers a picture, together with that picture."""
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
                deadline = time.monotonic() + 3.0  # some cameras need more than a second for the first picture
                while time.monotonic() < deadline:
                    ret, frame = next_picture(cap)
                    if ret and frame.size > 0:
                        name = str(api)
                        try:
                            backend = cap.get(cv2.CAP_PROP_BACKEND)
                            registry = getattr(cv2, "videoio_registry", None)
                            if backend and registry is not None:
                                name = registry.getBackendName(int(backend))
                        except (AttributeError, cv2.error, TypeError, ValueError):
                            pass
                        if self._mine():
                            self.backend_name, self.backend_api = name, api
                        opened, cap = cap, None  # stays open
                        return opened, frame
                    time.sleep(0.05)
            except (cv2.error, OSError, ValueError) as exc:
                if self._logger is not None:
                    self._logger.debug("Kamera backend acilamadi (id=%d, api=%d): %s", idx, api, exc)
            finally:
                self._close(cap)
        return None

    def _open_one_stream_url(self, target_url: str, params: List[int]) -> Tuple[Optional[cv2.VideoCapture], bool]:
        is_net = target_url.lower().startswith(("rtsp://", "http://", "https://"))
        if target_url.lower().startswith("rtsp://") and not os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS"):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = build_ffmpeg_rtsp_options()
        hw_ok = False
        ffmpeg_api = getattr(cv2, "CAP_FFMPEG", 1900)
        cap = None
        # Hardware-accelerated H.264/H.265 decode (Windows D3D11VA / ANY) cuts 1080p RTSP CPU load by ~70%
        if is_net and os.environ.get("GHOST_DISABLE_HW_DECODE", "0").strip() != "1" and hasattr(cv2, "CAP_PROP_HW_ACCELERATION"):
            hw_modes = []
            if os.name == "nt" and hasattr(cv2, "VIDEO_ACCELERATION_D3D11"):
                hw_modes.append(int(cv2.VIDEO_ACCELERATION_D3D11))
            if hasattr(cv2, "VIDEO_ACCELERATION_ANY"):
                hw_modes.append(int(cv2.VIDEO_ACCELERATION_ANY))
            for hw_mode in hw_modes:
                try:
                    hw_params = list(params) + [int(cv2.CAP_PROP_HW_ACCELERATION), hw_mode]
                    cand = cv2.VideoCapture(target_url, ffmpeg_api, hw_params)
                    if cand and cand.isOpened():
                        cap = cand
                        hw_ok = True
                        break
                    if cand is not None:
                        cand.release()
                except (cv2.error, TypeError):
                    cap = None
        if cap is None:
            try:
                cap = cv2.VideoCapture(target_url, ffmpeg_api, params) if params else cv2.VideoCapture(target_url, ffmpeg_api)
            except (cv2.error, TypeError) as exc:
                if self._logger is not None:
                    self._logger.debug("FFmpeg parametreli acilis desteklenmedi, standart acilisa geciliyor: %s", exc)
                cap = cv2.VideoCapture(target_url, ffmpeg_api)
        if (not cap or not cap.isOpened()) and not is_net:
            cap = cv2.VideoCapture(target_url)
        if not cap or not cap.isOpened():
            return None, False
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap, hw_ok

    def _open_stream(self) -> Optional[cv2.VideoCapture]:
        params: List[int] = []
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            params += [int(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC), 3000]
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params += [int(cv2.CAP_PROP_READ_TIMEOUT_MSEC), 3000]

        cap: Optional[cv2.VideoCapture] = None
        hw_ok = False
        used_sub = False
        if self.sub_stream_source:
            cap, hw_ok = self._open_one_stream_url(self.sub_stream_source, params)
            if cap is not None:
                used_sub = True
            elif self._logger is not None:
                self._logger.info("Alt akis (sub-stream) acilamadi, ana akisa geciliyor: %s", redact_secrets(self.main_source))
        if cap is None:
            cap, hw_ok = self._open_one_stream_url(self.main_source, params)
        if cap is None:
            return None
        if self._mine():
            self.hw_decode_active = bool(hw_ok)
            self.dual_stream_active = bool(used_sub)
            self.analysis_source = self.sub_stream_source if used_sub and self.sub_stream_source else self.main_source
            tag = "FFMPEG-HW" if hw_ok else "FFMPEG"
            self.backend_name = f"{tag}+SUB" if used_sub else tag
        return cap

    def grab_hd_evidence_frame(self, timeout_sec: float = 2.0) -> Optional[np.ndarray]:
        """On-demand 1080p/4K main-stream evidence snapshot when 24/7 AI runs on a lightweight sub-stream."""
        if not self.dual_stream_active or not self.main_source.lower().startswith("rtsp://"):
            with self.lock:
                return self.frame.copy() if self.frame is not None else None
        params: List[int] = []
        ms = max(800, int(timeout_sec * 1000))
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            params += [int(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC), ms]
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params += [int(cv2.CAP_PROP_READ_TIMEOUT_MSEC), ms]
        cap = None
        try:
            cap, _ = self._open_one_stream_url(self.main_source, params)
            if cap is not None:
                ok, raw = cap.read()
                if ok and raw is not None and raw.size > 0:
                    return self.prepare_frame(raw)
        except Exception:
            pass
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        """Open the source; None (with the reason in `error`) when it cannot be opened."""
        first = None
        if self.source.isdigit():
            opened = self._open_local(int(self.source))
            if opened is not None:
                cap, first = opened
            elif not self._mine():
                return None
            else:
                idx, cap = self.source, None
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
        else:
            cap = self._open_stream()
            if cap is None and self._mine():
                self._mark_disconnected(f"Akis/Video acilamadi: {redact_secrets(self.source)}")
        if cap is None:
            return None
        if not self._mine():  # given up while the driver was busy: the camera belongs to the next reader now
            self._close(cap)
            return None
        now = time.time()
        if first is not None:
            self._publish(first, now, ring=False)
        self._mark_connected(now)
        return cap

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
        camera_started(self)
        self._start_reader()

    def _expect_open(self) -> None:
        # Every reader that hangs stays in memory, so a dead driver is asked less and less often (at most every 48 min).
        self._call_until = time.monotonic() + self.OPEN_LIMIT_SEC * 2 ** min(6, self._given_up)

    def _start_reader(self) -> None:
        self._expect_open()
        self.thread = threading.Thread(target=self._reader_loop, daemon=True, name="ghost-cam-reader")
        self.thread.start()

    def _mine(self) -> bool:
        """False in a reader that was stopped, or given up while the driver kept it waiting."""
        return self.running and threading.current_thread() is self.thread

    def revive(self) -> bool:
        """Start another reader if the driver has kept the present one waiting for too long; True if it had to.

        `VideoCapture.read()` can hang for good (a USB camera whose driver object went away under it). The picture then
        stands still while `connected` stays True, and the reader itself is the last one to notice. It is left behind,
        with its camera: closing that from here could hang just the same.
        """
        now = time.monotonic()
        if not self.running or self._ended_file or now < self._call_until:
            self._overdue_since = None
            return False
        if self._overdue_since is None:
            self._overdue_since = now
        if now - self._overdue_since < self.GRACE_SEC:
            return False
        self._overdue_since = None
        self._given_up += 1
        self.reconnect_count += 1
        if self._logger is not None:
            self._logger.warning("Kamera surucusu yanit vermiyor, yeni okuyucu baslatiliyor: %s", redact_secrets(self.source))
        self._mark_disconnected("Kamera yanit vermiyor, yeniden baglaniyor.")
        self._start_reader()
        return True

    @property
    def needs_new_process(self) -> bool:
        """It worked, then hung, and new readers hang as well: only ending the process frees the driver."""
        return self._given_up >= 3 and self.frames_read > 0

    def _publish(self, raw: np.ndarray, now: float, ring: bool = True) -> None:
        frame = self.prepare_frame(raw)
        buf_item: Any = None
        eff_buf_fps = float(self.buffer_fps) if now <= self._active_until else float(self.idle_buffer_fps)
        want_buf = ring and (now - self._last_buf_time >= 1.0 / max(1.0, eff_buf_fps))
        if want_buf:
            h, w = frame.shape[:2]
            if w > 640:
                small = cv2.resize(frame, (640, max(2, int(h * (640.0 / w)))), interpolation=cv2.INTER_AREA)
            else:
                small = frame if self.compressed_buffer else frame.copy()
            if self.compressed_buffer:
                enc = fast_imencode_jpeg(small, self.buffer_jpeg_quality)
                buf_item = enc if enc is not None else small.copy()
            else:
                buf_item = small
        with self.lock:
            self.frame = frame
            self.last_frame_ts = now
            self.frames_read += 1
            self._fps_ts_window.append(now)
            if want_buf and buf_item is not None:
                self._last_buf_time = now
                if self.ring_buffer.maxlen is not None and len(self.ring_buffer) >= self.ring_buffer.maxlen:
                    self._ring_bytes = max(0, self._ring_bytes - self._buf_item_nbytes(self.ring_buffer[0][1]))
                self.ring_buffer.append((now, buf_item))
                self._ring_bytes += self._buf_item_nbytes(buf_item)
        self._given_up = 0
        self.latest_queue.put_latest(frame)

    def _close(self, cap: Optional[cv2.VideoCapture]) -> None:
        if cap is None:
            return
        try:
            if self.running and not self._mine() and cap.isOpened() and cap.getBackendName() == "DSHOW":
                _left_open.append(cap)  # the next reader is on the same DirectShow object: closing this would stop it
                return
            cap.release()
        except (cv2.error, OSError) as exc:
            if self._logger is not None:
                self._logger.warning("Kamera serbest birakma hatasi: %s", exc)

    def _reader_loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None  # only this thread ever touches it
        backoff_sec = 0.5
        last_ok_ts = time.time()
        is_network = self.source.lower().startswith(("rtsp://", "http://", "https://"))
        is_local_file = (not self.source.isdigit()) and (not is_network)

        while self._mine():
            if self._ended_file:
                time.sleep(0.25)
                continue
            if not self.connected or cap is None:
                self._expect_open()
                self._close(cap)
                cap = self._open_capture()
                if not self._mine():
                    break
                if cap is None:
                    self._expect_open()
                    time.sleep(backoff_sec)
                    backoff_sec = min(10.0, backoff_sec * 2.0)
                    continue
                backoff_sec = 0.5
                last_ok_ts = time.time()

            self._call_until = time.monotonic() + self.READ_LIMIT_SEC
            ret, raw = next_picture(cap)
            if not self._mine():
                break
            now_r = time.time()
            if not ret or raw is None or raw.size == 0:
                if is_local_file:
                    if self.loop_file:
                        try:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        except (cv2.error, OSError):
                            pass
                        time.sleep(0.02)
                        continue
                    # End-of-file for test media must NOT loop into live monitoring.
                    self._ended_file = True
                    self._mark_disconnected("Video dosyası sona erdi.", now_r)
                    if self._logger is not None:
                        self._logger.info("Yerel video kaynağı tamamlandı: %s", redact_secrets(self.source))
                    self._close(cap)
                    cap = None
                    continue
                if (now_r - last_ok_ts) >= 2.0:
                    self.reconnect_count += 1
                    if self._logger is not None:
                        self._logger.warning("Kamera akisi 2sn dondu, yeniden baglaniyor: %s", redact_secrets(self.source))
                    self._mark_disconnected("Kamera akisi 2sn dondu, yeniden baglaniyor.", now_r)
                    last_ok_ts = now_r
                time.sleep(0.04)
                continue

            backoff_sec = 0.5
            last_ok_ts = now_r
            self._publish(raw, now_r)
        self._close(cap)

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
            "analysis_source_safe": redact_secrets(self.analysis_source),
            "dual_stream_active": bool(self.dual_stream_active),
            "hw_decode_active": bool(self.hw_decode_active),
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

    @staticmethod
    def _decode_buf_item(item: Any, *, copy_array: bool = False) -> Optional[np.ndarray]:
        if isinstance(item, (bytes, bytearray, memoryview)):
            arr = np.frombuffer(item, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            return img if (img is not None and img.size > 0) else None
        if isinstance(item, np.ndarray):
            return item.copy() if copy_array else item
        return None

    @staticmethod
    def _buf_item_nbytes(item: Any) -> int:
        if isinstance(item, (bytes, bytearray, memoryview)):
            return len(item)
        if isinstance(item, np.ndarray):
            return int(item.nbytes)
        return 0

    def ring_buffer_bytes(self) -> int:
        """O(1) exact current RAM usage of this camera's ring buffer in bytes."""
        with self.lock:
            if self._ring_bytes > 0 or not self.ring_buffer:
                return int(self._ring_bytes)
            # Fallback if tests appended directly into `self.ring_buffer`
            total = sum(self._buf_item_nbytes(item) for _, item in self.ring_buffer)
            self._ring_bytes = total
            return total

    def snapshot_ring_buffer(self) -> List[np.ndarray]:
        with self.lock:
            raw_items = [f for _, f in self.ring_buffer]
        out: List[np.ndarray] = []
        for item in raw_items:
            img = self._decode_buf_item(item, copy_array=True)
            if img is not None:
                out.append(img)
        return out

    def snapshot_ring_buffer_before(self, alert_ts: float, pre_seconds: float = 15.0) -> List[Tuple[float, np.ndarray]]:
        """Pictures of the seconds before an alert (decodes compressed JPEG entries outside the lock)."""
        cutoff = float(alert_ts) - max(1.0, float(pre_seconds))
        with self.lock:
            raw_items = [(ts, f) for ts, f in self.ring_buffer if cutoff <= ts <= float(alert_ts)]
        out: List[Tuple[float, np.ndarray]] = []
        for ts, item in raw_items:
            img = self._decode_buf_item(item, copy_array=False)
            if img is not None:
                out.append((ts, img))
        return out

    def snapshot_ring_buffer_window(self, start_ts: float, end_ts: float) -> List[Tuple[float, np.ndarray]]:
        """Extract exact contiguous [start_ts, end_ts] ring-buffer frames for theft-centered clips."""
        lo, hi = float(start_ts), float(end_ts)
        with self.lock:
            raw_items = [(ts, f) for ts, f in self.ring_buffer if lo <= ts <= hi]
        out: List[Tuple[float, np.ndarray]] = []
        for ts, item in raw_items:
            img = self._decode_buf_item(item, copy_array=False)
            if img is not None:
                out.append((ts, img))
        return out

    def snapshot_ring_buffer_after(self, alert_ts: float, end_ts: Optional[float] = None) -> List[Tuple[float, np.ndarray]]:
        hi = float("inf") if end_ts is None else float(end_ts)
        with self.lock:
            raw_items = [(ts, f) for ts, f in self.ring_buffer if float(alert_ts) < ts <= hi]
        out: List[Tuple[float, np.ndarray]] = []
        for ts, item in raw_items:
            img = self._decode_buf_item(item, copy_array=False)
            if img is not None:
                out.append((ts, img))
        return out

    def stop(self) -> None:
        self.running = False
        self.latest_queue.close()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=3.0)  # it closes the camera itself, and the next start needs it closed
        camera_stopped(self)
        self.connected = False
