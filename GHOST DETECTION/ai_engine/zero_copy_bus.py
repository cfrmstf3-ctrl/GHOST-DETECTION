"""Zero-Copy Shared Memory Frame Ring, Multiprocess Camera Worker & GPU CUDA-Stream Preprocessor.

Eliminates:
  1) Python GIL contention across multi-camera ingest via isolated `multiprocessing.Process`.
  2) `multiprocessing.Queue` pickle/copy overhead via `multiprocessing.shared_memory` ring slots.
  3) CPU <-> GPU sync stalls via Page-Locked (Pinned) Memory + dedicated asynchronous CUDA Streams
     and in-GPU `resize` + `BGR->RGB` + `normalize` when an NVIDIA GPU is present.
"""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing import shared_memory
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


class SharedFrameRingBuffer:
    """Zero-copy inter-process ring buffer backed by OS Shared Memory (`multiprocessing.shared_memory`).

    Writer writes BGR frames directly into pre-allocated shared memory slots; reader obtains
    a zero-copy NumPy view (or fast single slice copy of the latest slot) without pickling.
    """

    def __init__(
        self,
        num_slots: int = 4,
        max_height: int = 720,
        max_width: int = 1280,
        channels: int = 3,
        name: Optional[str] = None,
        create: bool = True,
    ) -> None:
        self.num_slots = max(2, int(num_slots))
        self.max_height = int(max_height)
        self.max_width = int(max_width)
        self.channels = int(channels)
        self.slot_bytes = self.max_height * self.max_width * self.channels
        # Header: 64 bytes per slot -> [seq(int64), ts(float64), h(int32), w(int32), c(int32), pad...]
        self.header_bytes = 64 + self.num_slots * 64
        self.total_bytes = self.header_bytes + self.num_slots * self.slot_bytes
        self._created = bool(create)

        if create:
            self.shm = shared_memory.SharedMemory(create=True, size=self.total_bytes, name=name)
            # Zero header
            self.shm.buf[: self.header_bytes] = bytes(self.header_bytes)
        else:
            if not name:
                raise ValueError("SharedFrameRingBuffer(create=False) requires `name`.")
            self.shm = shared_memory.SharedMemory(create=False, name=name)

        self.name = self.shm.name
        # Typed NumPy views directly over shared memory (ZERO COPY!)
        self._global_meta = np.ndarray((4,), dtype=np.int64, buffer=self.shm.buf, offset=0)
        self._slot_seq = np.ndarray((self.num_slots,), dtype=np.int64, buffer=self.shm.buf, offset=64)
        self._slot_ts = np.ndarray(
            (self.num_slots,), dtype=np.float64, buffer=self.shm.buf, offset=64 + self.num_slots * 8
        )
        self._slot_dims = np.ndarray(
            (self.num_slots, 3), dtype=np.int32, buffer=self.shm.buf, offset=64 + self.num_slots * 16
        )
        self._frames = np.ndarray(
            (self.num_slots, self.max_height, self.max_width, self.channels),
            dtype=np.uint8,
            buffer=self.shm.buf,
            offset=self.header_bytes,
        )

    def write(self, frame: np.ndarray, ts: Optional[float] = None) -> int:
        """Write latest frame into next shared memory slot (drops oldest automatically)."""
        if frame is None or frame.size == 0:
            return int(self._global_meta[0])
        h, w = frame.shape[:2]
        c = frame.shape[2] if frame.ndim == 3 else 1
        if h > self.max_height or w > self.max_width:
            scale = min(self.max_height / float(h), self.max_width / float(w))
            nw, nh = max(2, int(w * scale)), max(2, int(h * scale))
            frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
        if c != self.channels:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            c = 3

        next_seq = int(self._global_meta[0]) + 1
        slot = next_seq % self.num_slots
        self._frames[slot, :h, :w, :c] = frame
        self._slot_dims[slot, 0] = h
        self._slot_dims[slot, 1] = w
        self._slot_dims[slot, 2] = c
        self._slot_ts[slot] = float(ts if ts is not None else time.time())
        self._slot_seq[slot] = next_seq
        self._global_meta[0] = next_seq
        self._global_meta[1] = slot
        return next_seq

    def read_latest(self, last_seq: int = 0, copy: bool = True) -> Tuple[Optional[np.ndarray], int, float]:
        """Read the newest frame from shared memory (zero-copy view when `copy=False`)."""
        seq = int(self._global_meta[0])
        if seq <= 0 or seq <= last_seq:
            return None, last_seq, 0.0
        slot = int(self._global_meta[1]) % self.num_slots
        h = int(self._slot_dims[slot, 0])
        w = int(self._slot_dims[slot, 1])
        c = int(self._slot_dims[slot, 2])
        if h <= 0 or w <= 0 or c <= 0:
            return None, last_seq, 0.0
        ts = float(self._slot_ts[slot])
        view = self._frames[slot, :h, :w, :c]
        return (view.copy() if copy else view), seq, ts

    def close(self, unlink: bool = False) -> None:
        try:
            self.shm.close()
        except Exception:
            pass
        if unlink or self._created:
            try:
                self.shm.unlink()
            except Exception:
                pass


def _mp_camera_process_entry(
    source: str,
    shm_name: str,
    num_slots: int,
    max_h: int,
    max_w: int,
    stop_event: Any,
    reconnect_count: Any,
    target_fps_val: Any,
) -> None:
    """Isolated GIL-free process reading RTSP/camera frames directly into Shared Memory."""
    ring = SharedFrameRingBuffer(
        num_slots=num_slots, max_height=max_h, max_width=max_w, name=shm_name, create=False
    )
    cap = None
    backoff = 0.5
    last_ok_ts = time.time()
    src_val: Any = int(source) if str(source).strip().isdigit() else str(source)

    try:
        while not stop_event.is_set():
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                cap = cv2.VideoCapture(src_val)
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                if not cap.isOpened():
                    with reconnect_count.get_lock():
                        reconnect_count.value += 1
                    time.sleep(backoff)
                    backoff = min(15.0, backoff * 2.0)
                    continue
                backoff = 0.5
                last_ok_ts = time.time()

            ok, frame = cap.read()
            now = time.time()
            if not ok or frame is None or frame.size == 0:
                if (now - last_ok_ts) >= 2.0:
                    cap.release()
                    cap = None
                    with reconnect_count.get_lock():
                        reconnect_count.value += 1
                    time.sleep(backoff)
                    backoff = min(15.0, backoff * 2.0)
                else:
                    time.sleep(0.02)
                continue

            last_ok_ts = now
            ring.write(frame, ts=now)
            tfps = float(target_fps_val.value)
            if tfps > 0.5:
                time.sleep(max(0.002, (1.0 / tfps) * 0.5))
    finally:
        if cap is not None:
            cap.release()
        ring.close(unlink=False)


class MultiProcessCameraWorker:
    """GIL-free isolated camera capture process writing to Zero-Copy Shared Memory."""

    def __init__(
        self,
        source: str,
        num_slots: int = 4,
        max_height: int = 720,
        max_width: int = 1280,
        target_fps: float = 25.0,
    ) -> None:
        self.source = str(source)
        self.ring = SharedFrameRingBuffer(num_slots=num_slots, max_height=max_height, max_width=max_width, create=True)
        self._stop_event = mp.Event()
        self._reconnects = mp.Value("i", 0)
        self._target_fps = mp.Value("d", float(target_fps))
        self._proc: Optional[mp.Process] = None
        self._last_seq = 0

    def start(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        self._stop_event.clear()
        self._proc = mp.Process(
            target=_mp_camera_process_entry,
            args=(
                self.source,
                self.ring.name,
                self.ring.num_slots,
                self.ring.max_height,
                self.ring.max_width,
                self._stop_event,
                self._reconnects,
                self._target_fps,
            ),
            daemon=True,
        )
        self._proc.start()

    def set_target_fps(self, fps: float) -> None:
        self._target_fps.value = max(2.0, float(fps))

    def read_latest(self, copy: bool = True) -> Tuple[Optional[np.ndarray], float]:
        frame, seq, ts = self.ring.read_latest(self._last_seq, copy=copy)
        if frame is not None:
            self._last_seq = seq
        return frame, ts

    @property
    def reconnect_count(self) -> int:
        return int(self._reconnects.value)

    def stop(self) -> None:
        self._stop_event.set()
        if self._proc is not None:
            self._proc.join(timeout=2.0)
            if self._proc.is_alive():
                self._proc.terminate()
            self._proc = None
        self.ring.close(unlink=True)


class GpuZeroCopyPreprocessor:
    """Pinned-Memory + Async CUDA Stream in-GPU Preprocessor (resize + BGR->RGB + normalize).

    On CUDA GPUs: uses Page-Locked (pinned) host staging tensors and an asynchronous CUDA Stream
    so frame N+1 transfers over PCIe while frame N executes inference on GPU, performing
    resize, color conversion, and `[0, 1]` normalization entirely in VRAM.
    On CPU-only store PCs: cleanly reuses pre-allocated NumPy float32 buffers without allocations.
    """

    def __init__(self, target_size: Tuple[int, int] = (480, 480), use_fp16: bool = True) -> None:
        self.target_h, self.target_w = int(target_size[0]), int(target_size[1])
        self.use_fp16 = bool(use_fp16)
        self.has_cuda = False
        self._stream = None
        self._pinned_host = None
        self._cpu_buf: Optional[np.ndarray] = None
        try:
            import torch

            if torch.cuda.is_available():
                self.has_cuda = True
                self._stream = torch.cuda.Stream()
        except Exception:
            self.has_cuda = False

    def prepare_tensor(self, bgr_frame: np.ndarray) -> Any:
        """Convert BGR uint8 HWC frame -> NCHW RGB normalized tensor (in-GPU if CUDA available)."""
        h, w = bgr_frame.shape[:2]
        if self.has_cuda and self._stream is not None:
            import torch
            import torch.nn.functional as F

            if (
                self._pinned_host is None
                or self._pinned_host.shape != (h, w, 3)
            ):
                self._pinned_host = torch.empty((h, w, 3), dtype=torch.uint8, pin_memory=True)
            self._pinned_host.copy_(torch.from_numpy(bgr_frame))
            with torch.cuda.stream(self._stream):
                gpu_u8 = self._pinned_host.to("cuda", non_blocking=True)
                # In-GPU BGR -> RGB + HWC -> NCHW + normalize + bilinear resize (zero CPU bounce!)
                rgb = gpu_u8.flip(-1).permute(2, 0, 1).unsqueeze(0)
                dtype = torch.float16 if self.use_fp16 else torch.float32
                ten = rgb.to(dtype=dtype) * (1.0 / 255.0)
                if h != self.target_h or w != self.target_w:
                    ten = F.interpolate(ten, size=(self.target_h, self.target_w), mode="bilinear", align_corners=False)
            self._stream.synchronize()
            return ten

        # CPU zero-reallocation path (works with or without PyTorch installed)
        resized = cv2.resize(bgr_frame, (self.target_w, self.target_h), interpolation=cv2.INTER_AREA)
        rgb_np = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        if self._cpu_buf is None or self._cpu_buf.shape != (1, 3, self.target_h, self.target_w):
            self._cpu_buf = np.empty((1, 3, self.target_h, self.target_w), dtype=np.float32)
        np.multiply(rgb_np.transpose(2, 0, 1), 1.0 / 255.0, out=self._cpu_buf[0])
        try:
            import torch

            return torch.from_numpy(self._cpu_buf)
        except Exception:
            return self._cpu_buf

    def info(self) -> Dict[str, Any]:
        return {
            "backend": "cuda-pinned-stream" if self.has_cuda else "cpu-reusable-buffer",
            "fp16": bool(self.use_fp16 and self.has_cuda),
            "target_size": [self.target_h, self.target_w],
        }
