"""Advanced Retail Loss-Prevention Detectors (`retail_advanced.py`).

Pure NumPy/OpenCV/stdlib micro-engines (< 0.5 ms total CPU/frame, zero extra neural
network RAM) closing the hardest real-world shoplifting and sabotage blindspots:

  1. `OpenBagDropDetector`:
     Detects dropping unpaid merchandise directly downward into an open tote bag,
     backpack, or stroller mouth without ever touching a pocket or coat.
  2. `PackageTamperAndConsumptionDetector`:
     - In-store consumption: repeated/sustained hand-to-mouth after shelf grab
       (with explicit ear/phone geometry veto).
     - Package ripping / security-tag detagging: two wrists pinched tightly in front
       of chest/abdomen with opposing tearing micro-motion after shelf grab.
  3. `GrabAndRunDetector`:
     Fast-track snatch-and-dash sprint acceleration detector (catches bold runners
     who grab an item and bolt toward the exit in < 2.5 seconds).
  4. `CameraAngleShiftGuard`:
     Detects physical camera redirection/nudging (tilting lens toward ceiling/wall
     to create a blind spot without blacking out the lens).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import threading
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

BBox = Tuple[int, int, int, int]

KP_NOSE = 0
KP_L_EAR = 3
KP_R_EAR = 4
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_ELBOW = 7
KP_R_ELBOW = 8
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP = 11
KP_R_HIP = 12


def _kp_xy(kps: Optional[np.ndarray], confs: Optional[np.ndarray], idx: int, min_c: float = 0.28) -> Optional[Tuple[float, float]]:
    if kps is None or confs is None or len(kps) <= idx or len(confs) <= idx:
        return None
    if float(confs[idx]) < min_c:
        return None
    x, y = float(kps[idx][0]), float(kps[idx][1])
    return (x, y) if (x > 1.0 and y > 1.0) else None


# ---------------------------------------------------------------------------
# 1. Open Bag / Backpack / Stroller Mouth Drop-In Detector
# ---------------------------------------------------------------------------

@dataclass
class OpenBagDropEvent:
    track_id: int
    side: str
    bag_box: BBox
    confidence: float


@dataclass
class _BagDropMem:
    above_bag_ts: float = -1e9
    above_y: float = 0.0
    last_fired: float = -1e9


class OpenBagDropDetector:
    """Detects a shopper holding/grabbing an item and dropping it into an open bag mouth."""

    def __init__(self, *, cooldown_sec: float = 6.0) -> None:
        self.cooldown_sec = float(cooldown_sec)
        self._lock = threading.Lock()
        self._mem: Dict[Tuple[str, int, str], _BagDropMem] = {}

    def update(
        self,
        camera_name: str,
        track_id: int,
        now: float,
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        *,
        bag_box: Optional[BBox],
        had_shelf_or_item: bool,
        eligible: bool = True,
    ) -> Optional[OpenBagDropEvent]:
        if not eligible or not had_shelf_or_item or bag_box is None or kps is None or confs is None:
            return None
        bx1, by1, bx2, by2 = bag_box
        bw_b = max(12.0, float(bx2 - bx1))
        bh_b = max(12.0, float(by2 - by1))

        # Open mouth hover zone right ABOVE the top rim of the bag
        mouth_x1 = bx1 - 0.18 * bw_b
        mouth_x2 = bx2 + 0.18 * bw_b
        hover_y1 = by1 - 0.48 * bh_b
        hover_y2 = by1 + 0.12 * bh_b

        # Inside-bag plunge zone (top half/interior of the bag)
        inside_y1 = by1 + 0.08 * bh_b
        inside_y2 = by2 + 0.05 * bh_b

        cam = str(camera_name or "Kamera 1")
        tid = int(track_id)
        fired: Optional[OpenBagDropEvent] = None

        with self._lock:
            for side, w_idx in (("L", KP_L_WRIST), ("R", KP_R_WRIST)):
                wpt = _kp_xy(kps, confs, w_idx)
                if wpt is None:
                    continue
                wx, wy = wpt
                key = (cam, tid, side)
                m = self._mem.setdefault(key, _BagDropMem())
                if now < m.above_bag_ts or now < m.last_fired:
                    m = _BagDropMem()
                    self._mem[key] = m

                in_x = mouth_x1 <= wx <= mouth_x2
                if in_x and hover_y1 <= wy <= hover_y2:
                    m.above_bag_ts = now
                    m.above_y = wy
                elif in_x and inside_y1 <= wy <= inside_y2:
                    dt = now - m.above_bag_ts
                    dy = wy - m.above_y
                    if 0.08 <= dt <= 2.2 and dy >= max(10.0, 0.16 * bh_b):
                        if (now - m.last_fired) >= self.cooldown_sec:
                            m.last_fired = now
                            m.above_bag_ts = -1e9
                            conf = min(0.95, 0.72 + min(0.20, dy / max(20.0, bh_b) * 0.35))
                            fired = OpenBagDropEvent(track_id=tid, side=side, bag_box=bag_box, confidence=round(conf, 3))
            if len(self._mem) > 200:
                self._mem.pop(next(iter(self._mem)), None)
        return fired

    def reset_track(self, camera_name: str, tid: int) -> None:
        cam = str(camera_name or "Kamera 1")
        with self._lock:
            self._mem.pop((cam, int(tid), "L"), None)
            self._mem.pop((cam, int(tid), "R"), None)


# ---------------------------------------------------------------------------
# 2. In-Store Consumption & Two-Hand Package Ripping / Detagging Detector
# ---------------------------------------------------------------------------

@dataclass
class TamperOrConsumeEvent:
    track_id: int
    kind: str  # "in_store_consumption" or "package_tamper_detag"
    duration_sec: float
    confidence: float


@dataclass
class _ConsumeTamperMem:
    mouth_start_ts: float = -1e9
    mouth_last_ts: float = -1e9
    mouth_cycles: int = 0
    in_mouth_now: bool = False
    rip_samples: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=16))
    last_consume_fired: float = -1e9
    last_rip_fired: float = -1e9


class PackageTamperAndConsumptionDetector:
    """Detects in-store eating/drinking AND two-hand package tearing / security-tag removal."""

    def __init__(self, *, consume_dwell_sec: float = 0.95, rip_duration_sec: float = 1.1, cooldown_sec: float = 12.0) -> None:
        self.consume_dwell_sec = float(consume_dwell_sec)
        self.rip_duration_sec = float(rip_duration_sec)
        self.cooldown_sec = float(cooldown_sec)
        self._lock = threading.Lock()
        self._mem: Dict[Tuple[str, int], _ConsumeTamperMem] = {}

    def update(
        self,
        camera_name: str,
        track_id: int,
        now: float,
        bbox: BBox,
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        *,
        had_shelf_or_item: bool,
        on_phone: bool = False,
        eligible: bool = True,
    ) -> Optional[TamperOrConsumeEvent]:
        if not eligible or not had_shelf_or_item or on_phone or kps is None or confs is None:
            return None

        x1, y1, x2, y2 = bbox
        bw = max(18.0, float(x2 - x1))
        bh = max(32.0, float(y2 - y1))
        nose = _kp_xy(kps, confs, KP_NOSE, 0.30)
        l_ear = _kp_xy(kps, confs, KP_L_EAR, 0.28)
        r_ear = _kp_xy(kps, confs, KP_R_EAR, 0.28)
        lw = _kp_xy(kps, confs, KP_L_WRIST, 0.30)
        rw = _kp_xy(kps, confs, KP_R_WRIST, 0.30)

        key = (str(camera_name or "Kamera 1"), int(track_id))
        with self._lock:
            m = self._mem.setdefault(key, _ConsumeTamperMem())
            if now < m.mouth_last_ts or (m.rip_samples and now < m.rip_samples[-1][0]):
                m = _ConsumeTamperMem()
                self._mem[key] = m

            # --- A) In-store consumption (hand to mouth below nose, clearly NOT at ear on phone!) ---
            if nose is not None and (lw is not None or rw is not None):
                mouth_x, mouth_y = nose[0], nose[1] + 0.055 * bh
                mouth_r = max(14.0, 0.115 * bh)
                hand_at_mouth = False
                for wpt in (lw, rw):
                    if wpt is None:
                        continue
                    d_mouth = math.hypot(wpt[0] - mouth_x, wpt[1] - mouth_y)
                    if d_mouth <= mouth_r:
                        # Phone-to-ear veto: reject if wrist is significantly closer to an ear than to mouth!
                        ear_dists = [math.hypot(wpt[0] - e[0], wpt[1] - e[1]) for e in (l_ear, r_ear) if e is not None]
                        if ear_dists and min(ear_dists) < d_mouth * 0.72:
                            continue
                        hand_at_mouth = True
                        break

                if hand_at_mouth:
                    if not m.in_mouth_now:
                        m.in_mouth_now = True
                        m.mouth_start_ts = now
                        if (now - m.mouth_last_ts) <= 5.5:
                            m.mouth_cycles += 1
                        else:
                            m.mouth_cycles = 1
                    m.mouth_last_ts = now
                    dwell = now - m.mouth_start_ts
                    if (dwell >= self.consume_dwell_sec or m.mouth_cycles >= 2) and (now - m.last_consume_fired) >= self.cooldown_sec:
                        m.last_consume_fired = now
                        m.mouth_cycles = 0
                        m.in_mouth_now = False
                        conf = min(0.94, 0.74 + min(0.18, dwell * 0.12))
                        return TamperOrConsumeEvent(
                            track_id=int(track_id),
                            kind="in_store_consumption",
                            duration_sec=round(dwell, 2),
                            confidence=round(conf, 3),
                        )
                else:
                    m.in_mouth_now = False

            # --- B) Two-hand package ripping / security-tag detagging in front of chest/waist ---
            if lw is not None and rw is not None:
                w_dist = math.hypot(lw[0] - rw[0], lw[1] - rw[1])
                mid_x = 0.5 * (lw[0] + rw[0])
                mid_y = 0.5 * (lw[1] + rw[1])
                in_chest_zone = (
                    (x1 + 0.08 * bw) <= mid_x <= (x2 - 0.08 * bw)
                    and (y1 + 0.22 * bh) <= mid_y <= (y1 + 0.68 * bh)
                )
                if in_chest_zone and w_dist <= 0.34 * bw:
                    m.rip_samples.append((now, w_dist / bw))
                else:
                    if m.rip_samples and (now - m.rip_samples[-1][0]) > 0.8:
                        m.rip_samples.clear()

                while m.rip_samples and (now - m.rip_samples[0][0]) > 3.5:
                    m.rip_samples.popleft()

                if len(m.rip_samples) >= 5:
                    span = m.rip_samples[-1][0] - m.rip_samples[0][0]
                    dists = [d for _, d in m.rip_samples]
                    # Characteristic tearing/prying oscillation: wrists stay close while distance oscillates
                    osc = sum(abs(dists[i] - dists[i - 1]) for i in range(1, len(dists)))
                    if (
                        span >= self.rip_duration_sec
                        and osc >= 0.14
                        and (max(dists) - min(dists)) >= 0.04
                        and (now - m.last_rip_fired) >= self.cooldown_sec
                    ):
                        m.last_rip_fired = now
                        m.rip_samples.clear()
                        return TamperOrConsumeEvent(
                            track_id=int(track_id),
                            kind="package_tamper_detag",
                            duration_sec=round(span, 2),
                            confidence=round(min(0.92, 0.72 + min(0.18, osc * 0.6)), 3),
                        )

            if len(self._mem) > 200:
                self._mem.pop(next(iter(self._mem)), None)
        return None

    def reset_track(self, camera_name: str, tid: int) -> None:
        with self._lock:
            self._mem.pop((str(camera_name or "Kamera 1"), int(tid)), None)


# ---------------------------------------------------------------------------
# 3. Grab-and-Run / Snatch-and-Dash Sprint Detector
# ---------------------------------------------------------------------------

@dataclass
class GrabAndRunEvent:
    track_id: int
    speed_bh_per_sec: float
    accel_ratio: float


@dataclass
class _RunMem:
    samples: Deque[Tuple[float, float, float, float]] = field(default_factory=lambda: deque(maxlen=16))  # ts, cx, cy, bh
    calm_speeds: List[float] = field(default_factory=list)
    fast_since: float = -1e9
    last_fired: float = -1e9


class GrabAndRunDetector:
    """Detects sudden sprint escapes right after grabbing merchandise from a shelf."""

    def __init__(
        self,
        *,
        min_sprint_bh_per_sec: float = 1.05,
        min_accel_ratio: float = 2.0,
        sustain_sec: float = 0.38,
        cooldown_sec: float = 12.0,
    ) -> None:
        self.min_sprint_bh_per_sec = float(min_sprint_bh_per_sec)
        self.min_accel_ratio = float(min_accel_ratio)
        self.sustain_sec = float(sustain_sec)
        self.cooldown_sec = float(cooldown_sec)
        self._lock = threading.Lock()
        self._mem: Dict[Tuple[str, int], _RunMem] = {}

    def update(
        self,
        camera_name: str,
        track_id: int,
        now: float,
        bbox: BBox,
        *,
        had_shelf_or_item: bool,
        checkout_cleared: bool = False,
        in_cashier: bool = False,
    ) -> Optional[GrabAndRunEvent]:
        if checkout_cleared or in_cashier:
            return None
        x1, y1, x2, y2 = bbox
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        bh = max(24.0, float(y2 - y1))
        key = (str(camera_name or "Kamera 1"), int(track_id))

        with self._lock:
            m = self._mem.setdefault(key, _RunMem())
            if m.samples and now < m.samples[-1][0]:
                m = _RunMem()
                self._mem[key] = m

            speed = 0.0
            if m.samples:
                pt, px, py, pbh = m.samples[-1]
                dt = now - pt
                if 0.04 <= dt <= 1.2:
                    dist = math.hypot(cx - px, cy - py)
                    norm_bh = 0.5 * (bh + pbh)
                    speed = (dist / max(24.0, norm_bh)) / dt
            m.samples.append((now, cx, cy, bh))

            # Build calm walking baseline BEFORE sprint
            if speed > 0.0 and speed < 0.75 and len(m.calm_speeds) < 12:
                m.calm_speeds.append(speed)

            if not had_shelf_or_item:
                m.fast_since = -1e9
                return None

            base_spd = float(np.median(m.calm_speeds)) if len(m.calm_speeds) >= 2 else 0.35
            ratio = speed / max(0.22, base_spd)
            if speed >= self.min_sprint_bh_per_sec and ratio >= self.min_accel_ratio:
                if m.fast_since < 0.0:
                    m.fast_since = now
                if (now - m.fast_since) >= self.sustain_sec and (now - m.last_fired) >= self.cooldown_sec:
                    m.last_fired = now
                    m.fast_since = -1e9
                    return GrabAndRunEvent(
                        track_id=int(track_id),
                        speed_bh_per_sec=round(speed, 2),
                        accel_ratio=round(ratio, 2),
                    )
            else:
                m.fast_since = -1e9

            if len(self._mem) > 200:
                self._mem.pop(next(iter(self._mem)), None)
        return None

    def reset_track(self, camera_name: str, tid: int) -> None:
        with self._lock:
            self._mem.pop((str(camera_name or "Kamera 1"), int(tid)), None)


# ---------------------------------------------------------------------------
# 4. Camera Angle-Shift / Redirection Sabotage Guard
# ---------------------------------------------------------------------------

@dataclass
class _AngleSlot:
    ref_edges: Optional[np.ndarray] = None
    ref_samples: int = 0
    last_check_ts: float = -1e9
    shift_since: float = -1e9
    told: bool = False
    last_alert_ts: float = -1e9


class CameraAngleShiftGuard:
    """Detects when someone physically twists or nudges a CCTV camera away from its aisle.

    Uses normalized edge-map correlation (illumination-invariant so lights dimming or
    clouds passing do NOT trigger) and only checks/updates when frame is reasonably lit.
    """

    def __init__(
        self,
        *,
        corr_threshold: float = 0.34,
        sustain_sec: float = 8.0,
        check_interval_sec: float = 1.5,
        cooldown_sec: float = 300.0,
    ) -> None:
        self.corr_threshold = float(corr_threshold)
        self.sustain_sec = float(sustain_sec)
        self.check_interval_sec = float(check_interval_sec)
        self.cooldown_sec = float(cooldown_sec)
        self._lock = threading.Lock()
        self._slots: Dict[str, _AngleSlot] = {}

    @staticmethod
    def _edge_signature(frame: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        small = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        mean_luma = float(np.mean(gray))
        if mean_luma < 22.0:
            return None  # Dark/night frame is handled by blackout guard, not angle-shift!
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        # Zero-mean unit-norm edge map -> strictly illumination-invariant!
        m = mag - float(np.mean(mag))
        norm = float(np.linalg.norm(m))
        if norm < 20.0:
            return None
        return (m / norm).astype(np.float32), mean_luma

    def update(
        self,
        camera_name: str,
        frame: np.ndarray,
        now: float,
        *,
        person_count: int = 0,
    ) -> Optional[Dict[str, object]]:
        cam = str(camera_name or "Kamera 1")
        with self._lock:
            slot = self._slots.setdefault(cam, _AngleSlot())
            if now < slot.last_check_ts:
                slot = _AngleSlot()
                self._slots[cam] = slot
            if (now - slot.last_check_ts) < self.check_interval_sec:
                return None
            slot.last_check_ts = float(now)

            sig = self._edge_signature(frame)
            if sig is None:
                slot.shift_since = -1e9
                return None
            edges, _ = sig

            # Build clean static aisle reference over first 3 calm frames
            if slot.ref_edges is None or slot.ref_samples < 3:
                if person_count == 0 or slot.ref_edges is None:
                    if slot.ref_edges is None:
                        slot.ref_edges = edges
                    else:
                        blended = 0.7 * slot.ref_edges + 0.3 * edges
                        n = float(np.linalg.norm(blended))
                        if n > 1e-6:
                            slot.ref_edges = (blended / n).astype(np.float32)
                    slot.ref_samples += 1
                return None

            corr = float(np.sum(slot.ref_edges * edges))
            if corr >= self.corr_threshold:
                slot.shift_since = -1e9
                if corr >= self.corr_threshold + 0.18:
                    slot.told = False
                    # Very gentle adaptation when empty so rearranged shelf stock doesn't drift
                    if person_count == 0:
                        blended = 0.985 * slot.ref_edges + 0.015 * edges
                        n = float(np.linalg.norm(blended))
                        if n > 1e-6:
                            slot.ref_edges = (blended / n).astype(np.float32)
                return None

            # Significant structural mismatch! Do not trigger if large crowd blocks the whole camera temporarily
            if person_count >= 3:
                return None
            if slot.shift_since < 0.0:
                slot.shift_since = float(now)
                return None
            if (
                (now - slot.shift_since) >= self.sustain_sec
                and not slot.told
                and (now - slot.last_alert_ts) >= self.cooldown_sec
            ):
                slot.told = True
                slot.last_alert_ts = float(now)
                return {
                    "camera_name": cam,
                    "kind": "angle_shifted",
                    "corr": round(corr, 3),
                    "reason": "Kamera açısı değiştirilmiş veya kaydırılmış olabilir (görüntü arka planı tamamen değişti).",
                }
            return None

    def view_is_back(self, camera_name: str) -> bool:
        cam = str(camera_name or "Kamera 1")
        with self._lock:
            slot = self._slots.get(cam)
            return True if slot is None else (not bool(slot.told))


# ---------------------------------------------------------------------------
# 5. Back-Turned / Body-Shielding Concealment Detector
# ---------------------------------------------------------------------------

@dataclass
class BackTurnConcealEvent:
    track_id: int
    duration_sec: float
    confidence: float
    baseline_frame: Optional[object] = None


@dataclass
class _BackTurnMem:
    facing_shoulder_w: List[float] = field(default_factory=list)
    before_vlm_frame: Optional[object] = None
    tuck_start_ts: float = -1e9
    last_ts: float = -1e9
    last_fired: float = -1e9


class BackTurnConcealmentDetector:
    """Catches experienced shoplifters who grab an item, turn their back/side to the
    camera to hide their wrists, tuck elbows inward to stuff merchandise into their
    front coat/waistband/bag, and then turn away empty-handed.
    """

    def __init__(self, *, min_tuck_sec: float = 0.85, cooldown_sec: float = 12.0) -> None:
        self.min_tuck_sec = float(min_tuck_sec)
        self.cooldown_sec = float(cooldown_sec)
        self._lock = threading.Lock()
        self._mem: Dict[Tuple[str, int], _BackTurnMem] = {}

    def update(
        self,
        camera_name: str,
        track_id: int,
        now: float,
        bbox: BBox,
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        *,
        had_shelf_or_item: bool,
        latest_vlm_frame: Optional[object] = None,
        eligible: bool = True,
    ) -> Optional[BackTurnConcealEvent]:
        if not eligible or kps is None or confs is None or len(confs) <= KP_R_WRIST:
            return None

        x1, y1, x2, y2 = bbox
        bw = max(18.0, float(x2 - x1))
        ls = _kp_xy(kps, confs, KP_L_SHOULDER, 0.30)
        rs = _kp_xy(kps, confs, KP_R_SHOULDER, 0.30)
        le = _kp_xy(kps, confs, KP_L_ELBOW, 0.25)
        re = _kp_xy(kps, confs, KP_R_ELBOW, 0.25)
        nose_c = float(confs[KP_NOSE]) if len(confs) > KP_NOSE else 0.0
        lw_c = float(confs[KP_L_WRIST])
        rw_c = float(confs[KP_R_WRIST])

        key = (str(camera_name or "Kamera 1"), int(track_id))
        with self._lock:
            m = self._mem.setdefault(key, _BackTurnMem())
            if now < m.last_ts:
                m = _BackTurnMem()
                self._mem[key] = m
            m.last_ts = float(now)

            sh_w = math.hypot(ls[0] - rs[0], ls[1] - rs[1]) if (ls is not None and rs is not None) else 0.0
            sh_ratio = sh_w / bw if sh_w > 0.0 else 0.0

            # Record clean facing baseline + BEFORE frame when facing/picking
            facing_now = nose_c >= 0.40 and (lw_c >= 0.32 or rw_c >= 0.32)
            if facing_now:
                if sh_ratio >= 0.22 and len(m.facing_shoulder_w) < 12:
                    m.facing_shoulder_w.append(sh_ratio)
                if had_shelf_or_item and latest_vlm_frame is not None:
                    m.before_vlm_frame = latest_vlm_frame
                m.tuck_start_ts = -1e9
                return None

            if not had_shelf_or_item:
                m.tuck_start_ts = -1e9
                return None

            # Back-turn or side-shielding detection:
            # 1) Nose disappeared (< 0.24) while shoulders are present, OR
            # 2) Sharp shoulder-width twist/collapse (< 0.72 of facing baseline)
            base_sh = float(np.median(m.facing_shoulder_w)) if len(m.facing_shoulder_w) >= 2 else 0.38
            turned_away = (
                (nose_c < 0.24 and (ls is not None or rs is not None))
                or (sh_ratio > 0.0 and sh_ratio <= base_sh * 0.72 and nose_c < 0.35)
            )
            wrists_hidden = (lw_c < 0.28 and rw_c < 0.28) or (min(lw_c, rw_c) < 0.20 and max(lw_c, rw_c) < 0.35)

            # Elbows pulled inward / tucked near torso midline (active front stuffing posture)
            elbows_tucked = False
            if le is not None and re is not None:
                e_dist = math.hypot(le[0] - re[0], le[1] - re[1])
                mid_x = 0.5 * (le[0] + re[0])
                if e_dist <= max(sh_w * 1.18, 0.52 * bw) and (x1 + 0.12 * bw) <= mid_x <= (x2 - 0.12 * bw):
                    elbows_tucked = True
            elif le is not None or re is not None:
                ep = le if le is not None else re
                if ep is not None and (x1 + 0.15 * bw) <= ep[0] <= (x2 - 0.15 * bw):
                    elbows_tucked = True

            if turned_away and wrists_hidden and elbows_tucked:
                if m.tuck_start_ts < 0.0:
                    m.tuck_start_ts = float(now)
                dur = float(now) - m.tuck_start_ts
                if dur >= self.min_tuck_sec and (now - m.last_fired) >= self.cooldown_sec:
                    m.last_fired = float(now)
                    m.tuck_start_ts = -1e9
                    conf = min(0.92, 0.72 + min(0.18, dur * 0.10))
                    return BackTurnConcealEvent(
                        track_id=int(track_id),
                        duration_sec=round(dur, 2),
                        confidence=round(conf, 3),
                        baseline_frame=m.before_vlm_frame,
                    )
            else:
                if m.tuck_start_ts > 0.0 and (now - m.tuck_start_ts) > 0.4 and not turned_away:
                    m.tuck_start_ts = -1e9

            if len(self._mem) > 200:
                self._mem.pop(next(iter(self._mem)), None)
        return None

    def reset_track(self, camera_name: str, tid: int) -> None:
        with self._lock:
            self._mem.pop((str(camera_name or "Kamera 1"), int(tid)), None)


# ---------------------------------------------------------------------------
# 6. Waistband / Inner-Jacket Two-Hand Tuck & Bottom-Shelf Crouch Concealment
# ---------------------------------------------------------------------------

@dataclass
class WaistbandOrCrouchEvent:
    track_id: int
    kind: str  # "waistband_tuck" or "crouch_conceal"
    duration_sec: float
    confidence: float


@dataclass
class _WaistCrouchMem:
    stand_bh: Deque[float] = field(default_factory=lambda: deque(maxlen=5))
    stand_y2: Deque[float] = field(default_factory=lambda: deque(maxlen=5))
    crouch_start_ts: float = -1e9
    waist_start_ts: float = -1e9
    last_ts: float = -1e9
    last_waist_fired: float = -1e9
    last_crouch_fired: float = -1e9


class WaistbandAndCrouchDetector:
    """Detects two major shoplifting blindspots:
      1. `waistband_tuck`: Classic two-hand jacket/shirt lift + waistband/inner-chest stow
         (both wrists converge inside the central torso midline after shelf interaction).
      2. `crouch_conceal`: Floor-anchored bottom-shelf crouching (`bh` drops >= 25% while
         feet `y2` stay anchored on floor so walking deeper into the aisle never triggers!)
         sustained >= 0.90s near a shelf / with item.
    """

    def __init__(
        self,
        *,
        waist_dwell_sec: float = 0.42,
        crouch_dwell_sec: float = 0.90,
        cooldown_sec: float = 12.0,
    ) -> None:
        self.waist_dwell_sec = float(waist_dwell_sec)
        self.crouch_dwell_sec = float(crouch_dwell_sec)
        self.cooldown_sec = float(cooldown_sec)
        self._lock = threading.Lock()
        self._mem: Dict[Tuple[str, int], _WaistCrouchMem] = {}

    def update(
        self,
        camera_name: str,
        track_id: int,
        now: float,
        bbox: BBox,
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        *,
        had_shelf_or_item: bool,
        near_shelf: bool = True,
        eligible: bool = True,
    ) -> Optional[WaistbandOrCrouchEvent]:
        if not eligible:
            return None

        x1, y1, x2, y2 = bbox
        bw = max(18.0, float(x2 - x1))
        bh = max(32.0, float(y2 - y1))
        key = (str(camera_name or "Kamera 1"), int(track_id))

        with self._lock:
            m = self._mem.setdefault(key, _WaistCrouchMem())
            if now < m.last_ts:
                m = _WaistCrouchMem()
                self._mem[key] = m
            m.last_ts = float(now)

            # --- A) Two-hand jacket/shirt lift & waistband/inner-chest tuck ---
            if had_shelf_or_item and kps is not None and confs is not None:
                lw = _kp_xy(kps, confs, KP_L_WRIST, 0.28)
                rw = _kp_xy(kps, confs, KP_R_WRIST, 0.28)
                if lw is not None and rw is not None:
                    mx1, mx2 = x1 + 0.16 * bw, x2 - 0.16 * bw
                    my1, my2 = y1 + 0.26 * bh, y1 + 0.72 * bh
                    both_midline = (
                        mx1 <= lw[0] <= mx2 and my1 <= lw[1] <= my2
                        and mx1 <= rw[0] <= mx2 and my1 <= rw[1] <= my2
                    )
                    # Distinct from tearing: one wrist holds jacket/belt while other tucks vertically/inward
                    w_dist = math.hypot(lw[0] - rw[0], lw[1] - rw[1])
                    if both_midline and 0.14 * bw <= w_dist <= 0.62 * bw:
                        if m.waist_start_ts < 0.0:
                            m.waist_start_ts = float(now)
                        dur_w = float(now) - m.waist_start_ts
                        if dur_w >= self.waist_dwell_sec and (now - m.last_waist_fired) >= self.cooldown_sec:
                            m.last_waist_fired = float(now)
                            m.waist_start_ts = -1e9
                            return WaistbandOrCrouchEvent(
                                track_id=int(track_id),
                                kind="waistband_tuck",
                                duration_sec=round(dur_w, 2),
                                confidence=round(min(0.93, 0.75 + min(0.16, dur_w * 0.20)), 3),
                            )
                    else:
                        m.waist_start_ts = -1e9
                else:
                    m.waist_start_ts = -1e9

            # --- B) Floor-anchored bottom-shelf crouch-and-stow ---
            aspect = bh / bw
            is_crouched_now = False
            if len(m.stand_bh) >= 3 and (had_shelf_or_item or near_shelf):
                base_bh = float(np.median(list(m.stand_bh)))
                base_y2 = float(np.median(list(m.stand_y2)))
                bh_ratio = bh / max(24.0, base_bh)
                # Feet stay near same ground level (filters out walking away into distance!)
                feet_anchored = abs(float(y2) - base_y2) <= max(18.0, 0.16 * base_bh)
                if bh_ratio <= 0.75 and feet_anchored:
                    is_crouched_now = True
                    if m.crouch_start_ts < 0.0:
                        m.crouch_start_ts = float(now)
                    dur_c = float(now) - m.crouch_start_ts
                    if dur_c >= self.crouch_dwell_sec and had_shelf_or_item and (now - m.last_crouch_fired) >= self.cooldown_sec:
                        m.last_crouch_fired = float(now)
                        m.crouch_start_ts = -1e9
                        return WaistbandOrCrouchEvent(
                            track_id=int(track_id),
                            kind="crouch_conceal",
                            duration_sec=round(dur_c, 2),
                            confidence=round(min(0.90, 0.72 + min(0.16, (0.75 - bh_ratio) * 0.8)), 3),
                        )
                else:
                    # Standing back up after a brief >= 0.7s crouch near shelf -> also fire on rise!
                    if m.crouch_start_ts > 0.0:
                        dur_c = float(now) - m.crouch_start_ts
                        m.crouch_start_ts = -1e9
                        if (
                            dur_c >= max(0.70, self.crouch_dwell_sec * 0.78)
                            and bh_ratio >= 0.86
                            and had_shelf_or_item
                            and (now - m.last_crouch_fired) >= self.cooldown_sec
                        ):
                            m.last_crouch_fired = float(now)
                            return WaistbandOrCrouchEvent(
                                track_id=int(track_id),
                                kind="crouch_conceal",
                                duration_sec=round(dur_c, 2),
                                confidence=0.78,
                            )

            # Update rolling standing baseline ONLY when upright and not crouched
            if not is_crouched_now and aspect >= 1.55 and m.crouch_start_ts < 0.0:
                m.stand_bh.append(bh)
                m.stand_y2.append(float(y2))

            if len(self._mem) > 200:
                self._mem.pop(next(iter(self._mem)), None)
        return None

    def reset_track(self, camera_name: str, tid: int) -> None:
        with self._lock:
            self._mem.pop((str(camera_name or "Kamera 1"), int(tid)), None)
