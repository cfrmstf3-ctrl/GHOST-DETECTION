"""Enterprise Multi-Camera Scaling Engine (50-100+ Cameras).

Provides:
  1. PriorityCameraScheduler:
     Motion-gated 3-tier dynamic camera scheduler (<0.15 ms/camera) that focuses AI compute
     on alert/active cameras while skipping empty aisles (0 AI load on empty cameras except
     a 2.0s safety heartbeat).
  2. Multi-camera batch sizing helper (`recommended_batch_size`):
     Auto-selects optimal batch size (1 for single-cam, 2-4 OpenVINO parallel async on CPU,
     8-16 batched tensor on GPU/CUDA/TensorRT).
  3. Sharding planner (`plan_camera_shards`):
     Balances 16-100+ cameras evenly across crash-isolated OS worker processes (zero Python GIL
     contention) with RAM budget estimation for compressed JPEG vs raw ring buffers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, TypeVar

import cv2
import numpy as np

from pipeline_utils import LOOKS_PER_SEC, look_due, looked

T = TypeVar("T")

TIER_ALERT = "alert"
TIER_ACTIVE = "active"
TIER_IDLE = "idle"

# tier -> (priority_weight, min_interval_sec). Wherever somebody is in view, as often as a single camera is looked at: the
# rules were measured that way. Cameras with shoppers got 3.3 looks a second at best, also from a computer that was idle.
_TIER_CONFIG: Dict[str, Tuple[float, float]] = {
    TIER_ALERT: (100.0, 1.0 / LOOKS_PER_SEC),
    TIER_ACTIVE: (45.0, 1.0 / LOOKS_PER_SEC),
    TIER_IDLE: (5.0, 2.00),      # 0.5 FPS safety heartbeat on empty aisle
}


@dataclass
class _CamSchedState:
    prev_thumb: Optional[np.ndarray] = None
    motion_score: float = 0.0
    last_motion_ts: float = -1e9
    alert_boost_until: float = -1e9
    person_count: int = 0
    tier: str = TIER_ACTIVE
    last_scheduled_ts: float = -1e9


class PriorityCameraScheduler:
    """Motion-gated 3-tier dynamic scheduler for multi-camera retail deployments."""

    def __init__(
        self,
        *,
        thumb_w: int = 160,
        thumb_h: int = 90,
        motion_thr: float = 3.0,
        active_hold_sec: float = 3.5,
        alert_boost_sec: float = 12.0,
        idle_interval_sec: float = 2.0,
    ) -> None:
        self.thumb_w = max(64, int(thumb_w))
        self.thumb_h = max(36, int(thumb_h))
        self.motion_thr = float(motion_thr)
        self.active_hold_sec = float(active_hold_sec)
        self.alert_boost_sec = float(alert_boost_sec)
        self.idle_interval_sec = max(0.5, float(idle_interval_sec))
        self._cams: Dict[str, _CamSchedState] = {}
        self._batches_dispatched = 0
        self._total_batched_items = 0
        self._idle_skips = 0

    def _state(self, cam_name: str) -> _CamSchedState:
        key = str(cam_name or "Kamera 1")
        st = self._cams.get(key)
        if st is None:
            st = _CamSchedState()
            self._cams[key] = st
        return st

    def boost_camera(self, cam_name: str, now: float, duration_sec: Optional[float] = None) -> None:
        """Promote a camera to TIER_ALERT immediately upon suspect/alarm."""
        st = self._state(cam_name)
        dur = self.alert_boost_sec if duration_sec is None else max(1.0, float(duration_sec))
        st.alert_boost_until = max(st.alert_boost_until, float(now) + dur)
        st.tier = TIER_ALERT

    def observe_frame(
        self,
        cam_name: str,
        frame: np.ndarray,
        now: float,
        *,
        person_count: int = 0,
        has_alert: bool = False,
    ) -> str:
        """Measure <0.15 ms motion score on a 160x90 thumbnail and classify camera tier."""
        st = self._state(cam_name)
        st.person_count = max(0, int(person_count))
        if has_alert:
            st.alert_boost_until = max(st.alert_boost_until, float(now) + self.alert_boost_sec)

        if frame is not None and getattr(frame, "size", 0) > 0:
            small = cv2.resize(frame, (self.thumb_w, self.thumb_h), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
            if st.prev_thumb is not None and st.prev_thumb.shape == gray.shape:
                diff = cv2.absdiff(gray, st.prev_thumb)
                mean_diff = float(np.mean(diff))
                changed_frac = float(np.mean(diff >= 16))
                st.motion_score = round(mean_diff, 2)
                if mean_diff >= self.motion_thr or changed_frac >= 0.008:
                    st.last_motion_ts = float(now)
            else:
                # First frame on a camera always gets analyzed once
                st.last_motion_ts = float(now)
            st.prev_thumb = gray

        if now < st.alert_boost_until:
            st.tier = TIER_ALERT
        elif st.person_count > 0 or (now - st.last_motion_ts) <= self.active_hold_sec:
            st.tier = TIER_ACTIVE
        else:
            st.tier = TIER_IDLE
        return st.tier

    def _tier_params(self, tier: str) -> Tuple[float, float]:
        if tier == TIER_IDLE:
            return (5.0, self.idle_interval_sec)
        return _TIER_CONFIG.get(tier, _TIER_CONFIG[TIER_ACTIVE])

    def select_batch(
        self,
        ready_items: Sequence[Tuple[str, T]],
        now: float,
        *,
        max_batch: int = 4,
    ) -> List[Tuple[str, T]]:
        """Select up to `max_batch` highest-urgency due cameras for a single batched AI pass."""
        if not ready_items:
            return []
        cap = max(1, int(max_batch))
        scored: List[Tuple[float, str, T]] = []
        for cam_name, payload in ready_items:
            st = self._state(cam_name)
            weight, min_int = self._tier_params(st.tier)
            elapsed = float(now) - st.last_scheduled_ts
            if not look_due(st.last_scheduled_ts, float(now), min_int):
                if st.tier == TIER_IDLE:
                    self._idle_skips += 1
                continue
            # Urgency rises with tier weight and how overdue the camera is
            overdue = 10.0 if st.last_scheduled_ts <= 0.0 else min(10.0, elapsed / max(0.05, min_int))
            urgency = weight * overdue
            scored.append((urgency, cam_name, payload))

        if not scored:
            return []

        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = scored[:cap]
        chosen_names = {c for _, c, _ in chosen}
        for _, cname, _ in scored[cap:]:
            if self._state(cname).tier == TIER_IDLE:
                self._idle_skips += 1
        out: List[Tuple[str, T]] = []
        for _, cam_name, payload in chosen:
            st = self._state(cam_name)
            st.last_scheduled_ts = looked(st.last_scheduled_ts, float(now), self._tier_params(st.tier)[1])
            out.append((cam_name, payload))

        self._batches_dispatched += 1
        self._total_batched_items += len(out)
        return out

    def camera_tier(self, cam_name: str) -> str:
        return self._state(cam_name).tier

    def summary(self) -> Dict[str, Any]:
        counts = {TIER_ALERT: 0, TIER_ACTIVE: 0, TIER_IDLE: 0}
        for st in self._cams.values():
            counts[st.tier] = counts.get(st.tier, 0) + 1
        avg_b = round(self._total_batched_items / float(max(1, self._batches_dispatched)), 2)
        return {
            "tracked_cameras": len(self._cams),
            "alert_cameras": counts[TIER_ALERT],
            "active_cameras": counts[TIER_ACTIVE],
            "idle_cameras": counts[TIER_IDLE],
            "batches_dispatched": self._batches_dispatched,
            "avg_batch_size": avg_b,
            "idle_skips": self._idle_skips,
        }


def recommended_batch_size(num_cameras: int, backend_name: str = "") -> int:
    """Choose optimal multi-camera batch size for the active hardware backend."""
    n = max(1, int(num_cameras))
    if n <= 1:
        return 1
    low = str(backend_name or "").lower()
    if any(tok in low for tok in ("cuda", "tensorrt", "trt", "gpu", "dml")):
        return min(16, max(2, n))
    return min(4, max(2, n))


@dataclass
class CameraShardPlan:
    shard_index: int
    port: int
    cameras: List[Tuple[str, str]]  # (source, name)
    est_ram_mb: float


def plan_camera_shards(
    cameras: Sequence[Tuple[str, str]],
    *,
    shard_size: int = 20,
    base_port: int = 8081,
    compressed_ring_buffer: bool = True,
) -> Dict[str, Any]:
    """Split 1-200+ cameras evenly across crash-isolated OS worker processes."""
    clean = [(str(src).strip(), str(name).strip() or f"Kamera {i + 1}") for i, (src, name) in enumerate(cameras) if str(src).strip()]
    total = len(clean)
    if total == 0:
        return {"total_cameras": 0, "worker_count": 0, "shards": [], "est_total_ram_gb": 0.0, "hardware_tier": "none"}

    sz = max(1, min(32, int(shard_size)))
    n_workers = max(1, math.ceil(total / float(sz)))
    # Distribute evenly (e.g. 50 cams / 3 workers -> 17, 17, 16 instead of 20, 20, 10)
    base_per = total // n_workers
    extra = total % n_workers

    # RAM model: ~320 MB base Python+AI model per worker + ~4.8 MB/cam (compressed JPEG) vs ~94 MB/cam (raw BGR)
    mb_per_cam = 5.5 if compressed_ring_buffer else 96.0
    shards: List[CameraShardPlan] = []
    pos = 0
    for idx in range(n_workers):
        take = base_per + (1 if idx < extra else 0)
        chunk = clean[pos : pos + take]
        pos += take
        est_mb = round(340.0 + len(chunk) * mb_per_cam, 1)
        shards.append(CameraShardPlan(shard_index=idx, port=int(base_port) + idx, cameras=chunk, est_ram_mb=est_mb))

    total_ram_gb = round(sum(s.est_ram_mb for s in shards) / 1024.0, 2)
    if total <= 8:
        hw_tier = "standard_cpu_pc (i5+, 8-16GB RAM)"
    elif total <= 32:
        hw_tier = "pro_gpu_workstation (i5/i7 + RTX 3060/4060, 16-32GB RAM)"
    else:
        hw_tier = "enterprise_server (i7/Xeon + RTX 4070 Ti/L4 16-24GB VRAM, 32-64GB RAM or Edge Nodes)"

    return {
        "total_cameras": total,
        "worker_count": n_workers,
        "compressed_ring_buffer": bool(compressed_ring_buffer),
        "est_total_ram_gb": total_ram_gb,
        "est_raw_ram_gb": round((n_workers * 340.0 + total * 96.0) / 1024.0, 2),
        "hardware_tier": hw_tier,
        "shards": [
            {
                "shard_index": s.shard_index,
                "port": s.port,
                "camera_count": len(s.cameras),
                "cameras": s.cameras,
                "est_ram_mb": s.est_ram_mb,
            }
            for s in shards
        ],
    }
