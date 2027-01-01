"""Operational Production Runtime for Ghost Detection v2:
  1) RAM Video Ring Buffer (`RamVideoRingBuffer`): holds last 10s in RAM with zero continuous disk I/O;
     on alert stitches 5s pre-event + 5s post-event asynchronously to MP4 (H.265/HEVC or H.264/mp4v).
  2) Event-Driven Messaging (`EventBusPublisher`): sub-millisecond ZeroMQ (`PUB`) + optional Redis Streams
     / MQTT event dispatch for alerts, FSM transitions, camera watchdog & telemetry.
  3) Self-Healing Stream Watchdog (`StreamWatchdog`): detects RTSP freeze/drop in <=2.0s and triggers
     reconnect with Exponential Backoff (`0.5s -> 1s -> 2s -> 4s -> 8s -> 15s`).
  4) Hardware Telemetry & Dynamic FPS Throttler (`HardwareLoadBalancer`): monitors CPU, RAM, GPU Temp & VRAM,
     automatically throttling low-priority cameras (30 -> 15 -> 8 FPS) under thermal/memory pressure.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import deque
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np


class RamVideoRingBuffer:
    """In-RAM 10-second circular frame buffer with async 5s-pre + 5s-post MP4/H.265 alert export."""

    def __init__(self, pre_seconds: float = 5.0, post_seconds: float = 5.0, fps: float = 12.0, max_width: int = 960) -> None:
        self.pre_seconds = max(1.0, float(pre_seconds))
        self.post_seconds = max(1.0, float(post_seconds))
        self.fps = max(4.0, float(fps))
        self.max_width = int(max_width)
        self._ring: Deque[Tuple[float, np.ndarray]] = deque(
            maxlen=max(20, int((self.pre_seconds + self.post_seconds) * self.fps))
        )
        self._lock = threading.Lock()
        self._last_push_ts = 0.0
        self._min_dt = 1.0 / self.fps

    def push(self, frame: np.ndarray, ts: Optional[float] = None) -> None:
        now = float(ts if ts is not None else time.time())
        if (now - self._last_push_ts) < self._min_dt:
            return
        self._last_push_ts = now
        h, w = frame.shape[:2]
        if w > self.max_width:
            nh = max(2, int(h * (self.max_width / float(w))))
            frame = cv2.resize(frame, (self.max_width, nh), interpolation=cv2.INTER_AREA)
        else:
            frame = frame.copy()
        with self._lock:
            self._ring.append((now, frame))

    def snapshot_pre(self, alert_ts: Optional[float] = None) -> List[np.ndarray]:
        t_ref = float(alert_ts if alert_ts is not None else time.time())
        cutoff = t_ref - self.pre_seconds
        with self._lock:
            frames = [f.copy() for ts, f in self._ring if ts >= cutoff]
            if not frames and self._ring:
                frames = [self._ring[-1][1].copy()]
            return frames

    @staticmethod
    def _open_writer(out_path: Path, width: int, height: int, fps: float) -> Tuple[Optional[cv2.VideoWriter], str]:
        """Use H.265/HEVC when requested/available, falling back cleanly to mp4v/avc1."""
        pref = os.environ.get("GHOST_VIDEO_CODEC", "mp4v").strip().lower()
        codecs = ("hevc", "avc1", "mp4v") if pref in ("hevc", "h265") else ("mp4v", "avc1", "hevc")
        for codec in codecs:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
            if writer.isOpened():
                return writer, codec
            writer.release()
        return None, "none"

    def save_alert_clip_async(
        self,
        out_path: Path,
        alert_ts: float,
        get_latest_frame: Optional[Callable[[], Optional[np.ndarray]]] = None,
        on_done: Optional[Callable[[str, str], None]] = None,
    ) -> threading.Thread:
        """Asynchronously stitch 5s pre-event + 5s post-event into an MP4/H.265 file."""
        pre_frames = self.snapshot_pre(alert_ts)

        def _worker() -> None:
            post_frames: List[np.ndarray] = []
            if get_latest_frame is not None:
                deadline = time.time() + self.post_seconds
                while time.time() < deadline:
                    fr = get_latest_frame()
                    if fr is not None and fr.size > 0:
                        h, w = fr.shape[:2]
                        if w > self.max_width:
                            nh = max(2, int(h * (self.max_width / float(w))))
                            fr = cv2.resize(fr, (self.max_width, nh), interpolation=cv2.INTER_AREA)
                        post_frames.append(fr.copy())
                    time.sleep(self._min_dt)

            all_frames = pre_frames + post_frames
            if not all_frames:
                return
            out_path.parent.mkdir(parents=True, exist_ok=True)
            h0, w0 = all_frames[0].shape[:2]
            writer, codec = self._open_writer(out_path, w0, h0, self.fps)
            if writer is None:
                return
            try:
                for fr in all_frames:
                    if fr.shape[0] != h0 or fr.shape[1] != w0:
                        fr = cv2.resize(fr, (w0, h0), interpolation=cv2.INTER_AREA)
                    writer.write(fr)
            finally:
                writer.release()
            if on_done is not None:
                try:
                    on_done(str(out_path), codec)
                except Exception:
                    pass

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        return th


class EventBusPublisher:
    """Sub-millisecond event-driven publisher (ZeroMQ PUB + optional Redis Streams / MQTT).

    Decouples the AI inference loop from dashboards, alert services, and databases.
    Non-blocking: failed or disconnected subscribers never stall inference.
    """

    def __init__(
        self,
        zmq_endpoint: str = "tcp://127.0.0.1:5556",
        redis_url: str = "",
        redis_stream: str = "ghost:events",
    ) -> None:
        self.zmq_endpoint = os.environ.get("GHOST_ZMQ_ENDPOINT", zmq_endpoint)
        self.redis_url = os.environ.get("GHOST_REDIS_URL", redis_url).strip()
        self.redis_stream = redis_stream
        self._zmq_ctx = None
        self._zmq_pub = None
        self._redis = None
        self.published_count = 0
        self.backend = "in-memory"
        self._lock = threading.Lock()
        self._recent: Deque[Dict[str, Any]] = deque(maxlen=64)
        self._init_transports()

    def _init_transports(self) -> None:
        transports: List[str] = []
        try:
            import zmq

            ctx = zmq.Context.instance()
            pub = ctx.socket(zmq.PUB)
            pub.setsockopt(zmq.SNDHWM, 512)
            pub.setsockopt(zmq.LINGER, 0)
            pub.bind(self.zmq_endpoint)
            self._zmq_ctx = ctx
            self._zmq_pub = pub
            transports.append(f"zmq({self.zmq_endpoint})")
        except Exception:
            self._zmq_pub = None

        if self.redis_url:
            try:
                import redis  # type: ignore

                client = redis.Redis.from_url(self.redis_url, socket_connect_timeout=0.5, socket_timeout=0.5)
                client.ping()
                self._redis = client
                transports.append(f"redis({self.redis_stream})")
            except Exception:
                self._redis = None

        self.backend = "+".join(transports) if transports else "in-memory"

    def publish(self, topic: str, payload: Dict[str, Any]) -> None:
        msg = {
            "topic": str(topic),
            "ts": round(time.time(), 4),
            "data": payload,
        }
        raw = json.dumps(msg, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self.published_count += 1
            self._recent.append(msg)
            if self._zmq_pub is not None:
                try:
                    import zmq

                    self._zmq_pub.send_multipart([topic.encode("utf-8"), raw.encode("utf-8")], flags=zmq.NOBLOCK)
                except Exception:
                    pass
            if self._redis is not None:
                try:
                    self._redis.xadd(self.redis_stream, {"topic": topic, "payload": raw}, maxlen=2000, approximate=True)
                except Exception:
                    pass

    def recent_events(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._recent)[-limit:]

    def info(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "published_count": self.published_count,
            "zmq_active": self._zmq_pub is not None,
            "redis_active": self._redis is not None,
        }

    def close(self) -> None:
        with self._lock:
            if self._zmq_pub is not None:
                try:
                    self._zmq_pub.close(linger=0)
                except Exception:
                    pass
                self._zmq_pub = None


class StreamWatchdog:
    """Self-healing RTSP/camera stream watchdog with <=2.0s stall detection & Exponential Backoff."""

    def __init__(
        self,
        stall_timeout_sec: float = 2.0,
        initial_backoff_sec: float = 0.5,
        max_backoff_sec: float = 15.0,
    ) -> None:
        self.stall_timeout_sec = max(0.8, float(stall_timeout_sec))
        self.initial_backoff_sec = max(0.2, float(initial_backoff_sec))
        self.max_backoff_sec = max(2.0, float(max_backoff_sec))
        self._streams: Dict[str, Dict[str, Any]] = {}

    def register(self, cam_name: str, now: Optional[float] = None) -> None:
        t = float(now if now is not None else time.time())
        self._streams[cam_name] = {
            "last_frame_ts": t,
            "next_retry_ts": 0.0,
            "backoff": self.initial_backoff_sec,
            "reconnects": 0,
            "stalled": False,
        }

    def heartbeat(self, cam_name: str, now: Optional[float] = None) -> None:
        t = float(now if now is not None else time.time())
        st = self._streams.get(cam_name)
        if st is None:
            self.register(cam_name, t)
            return
        st["last_frame_ts"] = t
        st["backoff"] = self.initial_backoff_sec
        st["stalled"] = False

    def check_needs_reconnect(self, cam_name: str, now: Optional[float] = None) -> bool:
        """Returns True if stream stalled >= `stall_timeout_sec` and backoff timer elapsed."""
        t = float(now if now is not None else time.time())
        st = self._streams.get(cam_name)
        if st is None:
            self.register(cam_name, t)
            return False
        if (t - float(st["last_frame_ts"])) < self.stall_timeout_sec:
            return False
        st["stalled"] = True
        if t < float(st["next_retry_ts"]):
            return False
        st["reconnects"] += 1
        st["next_retry_ts"] = t + float(st["backoff"])
        st["backoff"] = min(self.max_backoff_sec, float(st["backoff"]) * 2.0)
        return True

    def summary(self) -> Dict[str, Any]:
        return {
            "stall_timeout_sec": self.stall_timeout_sec,
            "total_reconnects": sum(int(v["reconnects"]) for v in self._streams.values()),
            "streams": {
                k: {
                    "stalled": bool(v["stalled"]),
                    "reconnects": int(v["reconnects"]),
                    "backoff_sec": round(float(v["backoff"]), 2),
                }
                for k, v in self._streams.items()
            },
        }


class HardwareLoadBalancer:
    """Real-time hardware telemetry (CPU, RAM, GPU Temp, VRAM) & dynamic FPS load balancer.

    Prevents thermal throttling or OOM crashes by stepping down lower-priority camera FPS
    (e.g. 30 -> 15 -> 8 FPS) when CPU/RAM/GPU temp/VRAM cross critical thresholds.
    """

    def __init__(
        self,
        base_fps: float = 30.0,
        high_temp_c: float = 80.0,
        high_vram_pct: float = 88.0,
        high_cpu_pct: float = 88.0,
        high_ram_pct: float = 88.0,
        poll_interval_sec: float = 3.0,
    ) -> None:
        self.base_fps = float(base_fps)
        self.high_temp_c = float(high_temp_c)
        self.high_vram_pct = float(high_vram_pct)
        self.high_cpu_pct = float(high_cpu_pct)
        self.high_ram_pct = float(high_ram_pct)
        self.poll_interval_sec = max(0.5, float(poll_interval_sec))
        self._last_poll = 0.0
        self._measuring = False
        self._last_snapshot: Dict[str, Any] = {
            "cpu_pct": 0.0,
            "ram_pct": 0.0,
            "gpu_temp_c": None,
            "gpu_vram_pct": None,
            "load_level": "normal",
            "throttled": False,
        }

    def _query_nvidia_smi(self) -> Tuple[Optional[float], Optional[float]]:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                timeout=0.5,
                text=True,
            ).strip()
            if not out:
                return None, None
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            temp = float(parts[0])
            used = float(parts[1])
            tot = max(1.0, float(parts[2]))
            return temp, round((used / tot) * 100.0, 1)
        except Exception:
            return None, None

    def sample(self, force: bool = False) -> Dict[str, Any]:
        """Latest values. They are renewed in the background: the live view calls this, and `nvidia-smi` takes up to 0.5 s."""
        now = time.time()
        if force:
            self._last_poll = now
            self._measure()
        elif not self._measuring and not 0.0 <= now - self._last_poll < self.poll_interval_sec:
            self._last_poll = now
            self._measuring = True
            threading.Thread(target=self._measure, daemon=True, name="ghost-hardware").start()
        return dict(self._last_snapshot)

    def _measure(self) -> None:
        try:
            self._last_snapshot = self._read_hardware()
        finally:
            self._measuring = False

    def _read_hardware(self) -> Dict[str, Any]:
        cpu_pct = 0.0
        ram_pct = 0.0
        try:
            import psutil

            cpu_pct = float(psutil.cpu_percent(interval=None))
            ram_pct = float(psutil.virtual_memory().percent)
        except Exception:
            pass

        gpu_temp, gpu_vram = self._query_nvidia_smi()
        critical = (
            (gpu_temp is not None and gpu_temp >= self.high_temp_c + 5.0)
            or (gpu_vram is not None and gpu_vram >= self.high_vram_pct + 6.0)
            or cpu_pct >= 95.0
            or ram_pct >= 94.0
        )
        elevated = (
            (gpu_temp is not None and gpu_temp >= self.high_temp_c)
            or (gpu_vram is not None and gpu_vram >= self.high_vram_pct)
            or cpu_pct >= self.high_cpu_pct
            or ram_pct >= self.high_ram_pct
        )
        level = "critical" if critical else ("elevated" if elevated else "normal")
        return {
            "cpu_pct": round(cpu_pct, 1),
            "ram_pct": round(ram_pct, 1),
            "gpu_temp_c": gpu_temp,
            "gpu_vram_pct": gpu_vram,
            "load_level": level,
            "throttled": level != "normal",
        }

    def target_fps_for_camera(self, priority: int = 0, observed_ms: Optional[float] = None) -> float:
        """Priority 0 = primary camera; uses measured real cycle duration instead of assuming 30 FPS."""
        base = self.base_fps
        if observed_ms is not None and observed_ms > 5.0:
            base = min(self.base_fps, 1000.0 / float(observed_ms))
        snap = self.sample()
        lvl = snap["load_level"]
        if lvl == "normal":
            return base
        if lvl == "elevated":
            return base * 0.85 if priority == 0 else max(6.0, base * 0.60)
        return max(8.0, base * 0.65) if priority == 0 else max(4.0, base * 0.40)


_CONVERT_LOCK = threading.Lock()
_HW_ENC_LOCK = threading.Lock()
_BEST_H264_ENCODER: Optional[Tuple[str, List[str]]] = None

_CPU_H264_ARGS = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "24", "-pix_fmt", "yuv420p", "-threads", "1"]


def select_best_h264_encoder(ffmpeg_exe: Optional[str] = None) -> Tuple[str, List[str]]:
    """Auto-benchmark available H.264 encoders (NVENC/AMF/QSV/MF vs libx264) once and cache the fastest.

    Hardware encoders win when available and within 1.4x of CPU wall-clock time (keeping CPU free for AI);
    otherwise `libx264 -preset ultrafast -threads 1` wins cleanly with zero init overhead.
    """
    global _BEST_H264_ENCODER
    with _HW_ENC_LOCK:
        if _BEST_H264_ENCODER is not None:
            return _BEST_H264_ENCODER
        exe = ffmpeg_exe or find_ffmpeg()
        if not exe or os.environ.get("GHOST_DISABLE_HW_ENCODE", "0").strip() == "1":
            _BEST_H264_ENCODER = ("libx264", list(_CPU_H264_ARGS))
            return _BEST_H264_ENCODER

        import tempfile

        candidates = [
            ("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "25", "-pix_fmt", "yuv420p"], True),
            ("h264_amf", ["-c:v", "h264_amf", "-quality", "speed", "-pix_fmt", "yuv420p"], True),
            ("h264_qsv", ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "25", "-pix_fmt", "yuv420p"], True),
            ("h264_mf", ["-c:v", "h264_mf", "-rate_control", "quality", "-quality", "75", "-pix_fmt", "yuv420p"], True),
            ("libx264", list(_CPU_H264_ARGS), False),
        ]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        timings: List[Tuple[float, str, List[str], bool]] = []
        cpu_ms = 1e9
        try:
            with tempfile.TemporaryDirectory(prefix="ghost_enc_") as td:
                td_p = Path(td)
                for name, args, is_hw in candidates:
                    out = td_p / f"{name}.mp4"
                    t0 = time.perf_counter()
                    try:
                        done = subprocess.run(
                            [
                                exe, "-y", "-loglevel", "error",
                                "-f", "lavfi", "-i", "color=c=black:s=320x240:r=8:d=2",
                                *args, "-movflags", "+faststart", str(out),
                            ],
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            timeout=4.0,
                            creationflags=flags,
                        )
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        if done.returncode == 0 and out.is_file() and out.stat().st_size > 256:
                            timings.append((dt_ms, name, args, is_hw))
                            if not is_hw:
                                cpu_ms = dt_ms
                    except (OSError, subprocess.SubprocessError):
                        continue
        except OSError:
            pass

        chosen: Tuple[str, List[str]] = ("libx264", list(_CPU_H264_ARGS))
        if timings:
            # Prefer a hardware encoder if it's fast (<= 1.4x CPU wall-clock) so live AI keeps full CPU!
            hw_ok = [t for t in timings if t[3] and t[0] <= max(180.0, cpu_ms * 1.4)]
            best = min(hw_ok, key=lambda x: x[0]) if hw_ok else min(timings, key=lambda x: x[0])
            chosen = (best[1], list(best[2]))
        _BEST_H264_ENCODER = chosen
        return _BEST_H264_ENCODER


def find_ffmpeg() -> str:
    """ffmpeg.exe shipped in the runtime folder, else one on PATH, else ''."""
    here = Path(__file__).resolve().parent
    for cand in (Path(sys.executable).parent / "ffmpeg.exe", here.parent / "runtime" / "ffmpeg.exe"):
        if cand.is_file():
            return str(cand)
    return shutil.which("ffmpeg") or ""


def plays_in_browser(path: Path) -> bool:
    cap = cv2.VideoCapture(str(path))
    try:
        code = int(cap.get(cv2.CAP_PROP_FOURCC)) if cap.isOpened() else 0
    finally:
        cap.release()
    return "".join(chr((code >> 8 * i) & 0xFF) for i in range(4)).lower() in ("avc1", "h264")


def ensure_browser_mp4(path: Path) -> bool:
    """Rewrite an MP4 as H.264 in place using the fastest verified HW/SW encoder (fallback: libx264)."""
    path = Path(path)
    with _CONVERT_LOCK:  # one at a time: a burst of alerts must not take the CPU from the live analysis
        if not path.is_file():
            return False
        if plays_in_browser(path):
            return True
        exe = find_ffmpeg()
        if not exe:
            return False
        tmp = path.with_name(f"{path.stem}.h264.tmp.mp4")
        enc_name, enc_args = select_best_h264_encoder(exe)
        attempts: List[List[str]] = [enc_args]
        if enc_name != "libx264":
            attempts.append(list(_CPU_H264_ARGS))
        # Run below normal priority so clip export never starves the live camera view!
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        for v_args in attempts:
            cmd = [
                exe, "-y", "-loglevel", "error", "-i", str(path), "-an", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                *v_args, "-movflags", "+faststart", str(tmp),
            ]
            try:
                done = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, creationflags=flags)
                if done.returncode == 0 and tmp.is_file() and tmp.stat().st_size >= 512:
                    tmp.replace(path)
                    return True
            except (OSError, subprocess.SubprocessError):
                pass
            finally:
                tmp.unlink(missing_ok=True)
        return False


class ClipRecorderQueue:
    """Bounded async MP4 evidence recorder queue (max 2 concurrent writers, max 8 pending).

    A job mostly waits for the seconds after its alert, so there may be more workers than writers: with two workers the
    third of several quick alerts waited for the first clip to end, and its video reached the phone that much later.

    - NEVER touches VideoCapture.read() — collects post-event 15s frames solely from the
      camera thread's ring buffer timestamps (`snapshot_ring_buffer_after`).
    - If more than 8 jobs are pending, drops the oldest pending job (`video_status = "queued_drop"`)
      so analysis never stalls even under simultaneous multi-person events.
    """

    def __init__(self, max_workers: int = 2, max_pending: int = 8, max_writers: int = 2) -> None:
        self.max_workers = max(1, int(max_workers))
        self._writers = threading.Semaphore(max(1, int(max_writers)))
        self.max_pending = max(1, int(max_pending))
        self._cond = threading.Condition()
        self._pending: Deque[Dict[str, Any]] = deque()
        self._active = 0
        self._running = True
        self._workers: List[threading.Thread] = []
        for i in range(self.max_workers):
            th = threading.Thread(target=self._worker_loop, name=f"ghost-clip-w{i}", daemon=True)
            th.start()
            self._workers.append(th)

    @property
    def active_count(self) -> int:
        with self._cond:
            return self._active

    @property
    def pending_count(self) -> int:
        with self._cond:
            return len(self._pending)

    def submit(
        self,
        event: Dict[str, Any],
        pre_frames: List[Tuple[float, np.ndarray]],
        out_path: Path,
        alert_ts: float,
        post_seconds: float,
        clip_fps: float,
        get_post_frames: Optional[Callable[[float], List[Tuple[float, np.ndarray]]]] = None,
        on_finish: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_drop: Optional[Callable[[Dict[str, Any]], None]] = None,
        logger: Any = None,
        focus_norm: Optional[Tuple[float, float, float]] = None,
        quick_path: Optional[Path] = None,
        quick_post_seconds: float = 2.0,
        on_quick: Optional[Callable[[Optional[Path]], None]] = None,
        kvkk_blur: bool = False,
        head_norm: Optional[Tuple[float, float, float, float]] = None,
        person_paths: Optional[Callable[[], List[List[Tuple[float, Tuple[float, float, float, float]]]]]] = None,
        pre_seconds: Optional[float] = None,
    ) -> None:
        """`on_quick` receives a shorter clip (written to `quick_path`) soon after the alert, or None if it failed.
        `person_paths`: asked when the clip is written, since people also walk about after the alert."""
        dropped_job = None
        with self._cond:
            if len(self._pending) >= self.max_pending:
                dropped_job = self._pending.popleft()
            self._pending.append(
                {
                    "event": event,
                    "pre_frames": pre_frames,
                    "out_path": Path(out_path),
                    "alert_ts": float(alert_ts),
                    "post_seconds": float(post_seconds),
                    "pre_seconds": None if pre_seconds is None else max(1.0, float(pre_seconds)),
                    "clip_fps": max(4.0, float(clip_fps)),
                    "get_post_frames": get_post_frames,
                    "on_finish": on_finish,
                    "logger": logger,
                    "focus_norm": focus_norm,
                    "quick_path": quick_path,
                    "quick_post": min(float(quick_post_seconds), float(post_seconds)),
                    "on_quick": on_quick,
                    "kvkk_blur": bool(kvkk_blur),
                    "head_norm": head_norm,
                    "person_paths": person_paths,
                }
            )
            self._cond.notify()

        if dropped_job is not None:
            ev_d = dropped_job["event"]
            ev_d["video_status"] = "queued_drop"
            ev_d["video_duration_sec"] = 0.0
            if logger is not None:
                logger.warning("kayit kuyrugu dolu (>%d): eski is dusuruldu (id=%s)", self.max_pending, ev_d.get("id", ""))
            if on_drop is not None:
                try:
                    on_drop(ev_d)
                except Exception:
                    pass
            self._report_quick(dropped_job, None)

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while self._running and not self._pending:
                    self._cond.wait(timeout=0.5)
                if not self._running and not self._pending:
                    return
                if not self._pending:
                    continue
                job = self._pending.popleft()
                self._active += 1
            try:
                self._run_job(job)
            finally:
                with self._cond:
                    self._active = max(0, self._active - 1)

    @staticmethod
    def _report_quick(job: Dict[str, Any], path: Optional[Path]) -> None:
        done, job["on_quick"] = job.get("on_quick"), None  # exactly once per alert
        if done is not None:
            try:
                done(path)
            except Exception as exc:
                if job.get("logger") is not None:
                    job["logger"].warning("Hizli klip bildirimi basarisiz: %s", exc)

    def _wait_until(self, deadline: float) -> None:
        while self._running and time.time() < deadline:
            time.sleep(min(0.25, max(0.02, deadline - time.time())))

    def _post_pairs(self, job: Dict[str, Any]) -> List[Tuple[float, np.ndarray]]:
        try:
            return job["get_post_frames"](job["alert_ts"]) if job["get_post_frames"] is not None else []
        except Exception as exc:
            if job["logger"] is not None:
                job["logger"].warning("kayit kuyrugu halka okuma hatasi: %s", exc)
            return []

    @staticmethod
    def _write_clip(
        job: Dict[str, Any], out_path: Path, post_pairs: List[Tuple[float, np.ndarray]], post_sec: float
    ) -> Tuple[int, str]:
        """Write pre + post frames as an H.264 MP4 with dynamic head-tracking KVKK blur when enabled."""
        event, fps = job["event"], job["clip_fps"]
        pre_pairs = list(job["pre_frames"])
        pre_cfg = job.get("pre_seconds")
        pre_sec = float(pre_cfg) if pre_cfg is not None else float(job["post_seconds"])
        if len(pre_pairs) >= 2:
            span_pre = max(1.0, float(job["alert_ts"]) - float(pre_pairs[0][0]))
            pre_sec = min(float(pre_cfg), span_pre) if pre_cfg is not None else span_pre
        ref_pair = pre_pairs[-1] if pre_pairs else (post_pairs[0] if post_pairs else None)
        if ref_pair is None:
            return 0, "none"

        def fit_pairs_by_time(
            pairs: List[Tuple[float, np.ndarray]],
            n: int,
            t_start: float,
            t_end: float,
        ) -> List[Tuple[float, np.ndarray]]:
            """Resample frames uniformly by WALL-CLOCK TIMESTAMP (never raw array index) so 2->8 FPS
            buffer transitions or busy-CPU jitter never shift the theft moment off-center."""
            src = pairs or [ref_pair]
            if len(src) == 1 or n <= 1:
                return [src[-1]] * max(1, n)
            ts_arr = [float(t) for t, _ in src]
            span = ts_arr[-1] - ts_arr[0]
            if span < 0.25 or t_end <= t_start + 1e-4:
                return [src[int(k)] for k in np.linspace(0, len(src) - 1, n, dtype=int)]
            # Clamp target range to available recorded window so we never freeze the start/end excessively
            lo = max(ts_arr[0], float(t_start))
            hi = min(ts_arr[-1], float(t_end))
            if hi <= lo + 0.15:
                lo, hi = ts_arr[0], ts_arr[-1]
            out_p: List[Tuple[float, np.ndarray]] = []
            for target_t in np.linspace(lo, hi, n):
                pos = bisect_left(ts_arr, float(target_t))
                if pos <= 0:
                    out_p.append(src[0])
                elif pos >= len(src):
                    out_p.append(src[-1])
                else:
                    before_d = abs(target_t - ts_arr[pos - 1])
                    after_d = abs(ts_arr[pos] - target_t)
                    out_p.append(src[pos - 1] if before_d <= after_d else src[pos])
            return out_p

        alert_ts_f = float(job["alert_ts"])
        n_pre = max(1, int(round(pre_sec * fps)))
        n_post = max(1, int(round(post_sec * fps)))
        picked_pairs = (
            fit_pairs_by_time(pre_pairs, n_pre, alert_ts_f - pre_sec, alert_ts_f)
            + fit_pairs_by_time(post_pairs, n_post, alert_ts_f, alert_ts_f + post_sec)
        )
        all_ts = [float(t) for t, _ in picked_pairs]
        fh, fw = picked_pairs[0][1].shape[:2]
        all_frames = [
            cv2.resize(f, (fw, fh)) if (f.shape[1] != fw or f.shape[0] != fh) else f.copy()
            for _, f in picked_pairs
        ]

        # The heads of everybody are hidden in EVERY frame (saved panel clip + Telegram clip). If that is not possible
        # there is no clip: one in which people can be recognised must not be written by accident.
        tracked_heads: Optional[List[List[Tuple[int, int, int, int]]]] = None
        tracked_lms: Optional[List[List[Optional[np.ndarray]]]] = None
        if job.get("kvkk_blur"):
            try:
                from evidence_pipeline import blur_faces_for_kvkk, compute_dynamic_kvkk_head_boxes

                people = job.get("person_paths")
                res_track = compute_dynamic_kvkk_head_boxes(
                    all_frames,
                    timestamps=all_ts,
                    head_norm=job.get("head_norm"),
                    alert_frame_idx=max(0, min(len(all_frames) - 1, n_pre - 1)),
                    person_paths=people() if people is not None else None,
                    return_landmarks=True,
                )
                if isinstance(res_track, tuple) and len(res_track) == 2:
                    tracked_heads, tracked_lms = res_track
                else:
                    tracked_heads = res_track
            except Exception as exc:
                if job.get("logger") is not None:
                    job["logger"].error("Yuzler kapatilamadi, video kaydedilmedi (id=%s): %s", event.get("id", ""), exc)
                return 0, "none"

        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer, codec = RamVideoRingBuffer._open_writer(out_path, fw, fh, float(fps))
        if writer is None:
            return 0, "none"
        try:
            from smart_analytics import draw_focus_circle
        except Exception:
            draw_focus_circle = None
        focus_norm = job.get("focus_norm")
        stamp = f"GHOST DETECTION | {event.get('timestamp', '')} | {event.get('camera_name', '')}"
        focus_start, focus_end = max(0, n_pre - int(fps * 1.5)), min(len(all_frames), n_pre + int(fps * 3.0))
        try:
            for idx, fr in enumerate(all_frames):
                if tracked_heads is not None and idx < len(tracked_heads) and tracked_heads[idx]:
                    lm_i = tracked_lms[idx] if (tracked_lms is not None and idx < len(tracked_lms)) else None
                    fr = blur_faces_for_kvkk(fr, head_boxes=tracked_heads[idx], landmarks_list=lm_i)
                # Green focus circle in the evidence clip around the alert moment
                if focus_norm is not None and draw_focus_circle is not None and focus_start <= idx <= focus_end:
                    nx, ny, nr = focus_norm
                    fx, fy, frad = int(nx * fw), int(ny * fh), max(18, int(nr * min(fw, fh)))
                    draw_focus_circle(fr, fx, fy, frad, pulse_phase=idx * 0.45)
                    cv2.putText(fr, "ODAK", (max(6, fx - 22), max(18, fy - frad - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (75, 235, 95), 2, cv2.LINE_AA)
                cv2.putText(fr, stamp, (10, fh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
                writer.write(fr)
        finally:
            writer.release()
        return len(all_frames), "avc1" if ensure_browser_mp4(out_path) else codec

    def _run_job(self, job: Dict[str, Any]) -> None:
        event, logger, on_finish = job["event"], job["logger"], job["on_finish"]
        alert_ts, post_sec, fps = job["alert_ts"], job["post_seconds"], job["clip_fps"]
        seen: List[Tuple[float, np.ndarray]] = []
        try:
            # The camera thread fills the ring buffer meanwhile (never calls cap.read here)
            # When Telegram quick clip has the same duration as the full panel clip (e.g. full 15s clip),
            # write + KVKK-blur + H.264 encode ONCE and share a copy to Telegram (2x faster, half CPU!).
            if (
                job["on_quick"] is not None
                and job["quick_path"] is not None
                and float(job["quick_post"]) >= float(post_sec) - 0.05
            ):
                self._wait_until(alert_ts + post_sec)
                post_pairs = self._post_pairs(job)
                post_pairs = [p for p in post_pairs if p[0] <= alert_ts + post_sec + 0.2] or post_pairs
                with self._writers:
                    count, codec = self._write_clip(job, job["out_path"], post_pairs, post_sec)
                    if count and Path(job["out_path"]).is_file():
                        qpath = Path(job["quick_path"])
                        qpath.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(job["out_path"], qpath)
                        self._report_quick(job, qpath)
                    else:
                        self._report_quick(job, None)
            else:
                if job["on_quick"] is not None and job["quick_path"] is not None:
                    self._wait_until(alert_ts + job["quick_post"])
                    seen = self._post_pairs(job)
                    quick = [p for p in seen if p[0] <= alert_ts + job["quick_post"] + 0.2]
                    with self._writers:  # blurring faces for the phone (in `on_quick`) is as heavy as writing
                        wrote, _ = self._write_clip(job, Path(job["quick_path"]), quick, job["quick_post"])
                        self._report_quick(job, Path(job["quick_path"]) if wrote else None)
                self._wait_until(alert_ts + post_sec)
                post_pairs = self._post_pairs(job)
                # Written late (busy computer, or the alert waited): the camera has forgotten the first of these seconds by now
                # and also holds some from after the end.
                post_pairs = [p for p in seen if not post_pairs or p[0] < post_pairs[0][0]] + post_pairs
                post_pairs = [p for p in post_pairs if p[0] <= alert_ts + post_sec + 0.2] or post_pairs
                with self._writers:
                    count, codec = self._write_clip(job, job["out_path"], post_pairs, post_sec)
            if not count:
                event["video_status"] = "failed"
                return
            dur = round(count / float(fps), 1)
            event["video_status"] = "ready"
            event["video_codec"] = codec
            event["video_duration_sec"] = dur
            if logger is not None:
                logger.info(
                    "kayit kuyrugu tamamlandi: id=%s sure=%.1fsn (pre=%d post=%d) aktif=%d bekleyen=%d",
                    event.get("id", ""), dur, len(job["pre_frames"]), len(post_pairs), self.active_count, self.pending_count,
                )
        except Exception as exc:
            event["video_status"] = "failed"
            if logger is not None:
                logger.error("kayit kuyrugu hatasi (id=%s): %s", event.get("id", ""), exc)
        finally:
            self._report_quick(job, None)
            if on_finish is not None:
                try:
                    on_finish(event)
                except Exception:
                    pass

    def stop(self) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
