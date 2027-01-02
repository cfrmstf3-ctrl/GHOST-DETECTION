"""Perspective-Normalized Body Geometry & Multi-Signal Own-Item Immunity Shield.

Extracted from `body_intake_rule.py` for clean modular architecture (<0.12 ms/frame, zero extra model).

Provides:
  1. Perspective-normalized pose geometry (`BodyGeometry`, `compute_body_geometry`,
     `perspective_torso_height`, `norm_torso_dist`, `norm_torso_speed`, `elbow_angle_deg`, `hand_point`).
  2. `OwnItemShield`: 4-signal personal-item immunity (bidirectional pocket/belly/coat/bag cycle,
     skeleton head-tilt/phone gaze & ear-call posture, 16-bin HSV hand patch continuity, and
     strict external shelf-grasp anti-bypass disarm).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

KP_NOSE = 0
KP_L_EYE = 1
KP_R_EYE = 2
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

KP_MIN_CONF = 0.22


def _pt_in_rect(x: float, y: float, r: Tuple[float, float, float, float]) -> bool:
    return r[0] <= x <= r[2] and r[1] <= y <= r[3]


def _dist_to_rect(x: float, y: float, r: Tuple[float, float, float, float]) -> float:
    dx = max(r[0] - x, 0.0, x - r[2])
    dy = max(r[1] - y, 0.0, y - r[3])
    return math.hypot(dx, dy)


def _pt_in_polys(x: float, y: float, polys: Sequence[np.ndarray]) -> bool:
    for poly in polys:
        if len(poly) >= 3 and cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0:
            return True
    return False


def _kp_valid(
    kps: Optional[np.ndarray], confs: Optional[np.ndarray], idx: int, thr: float = KP_MIN_CONF
) -> Optional[Tuple[float, float]]:
    if kps is None or confs is None or len(kps) <= idx or len(confs) <= idx:
        return None
    if float(confs[idx]) < thr:
        return None
    x, y = float(kps[idx][0]), float(kps[idx][1])
    if x <= 0.0 and y <= 0.0:
        return None
    return (x, y)


def elbow_angle_deg(
    shoulder: Optional[Tuple[float, float]],
    elbow: Optional[Tuple[float, float]],
    wrist: Tuple[float, float],
) -> Optional[float]:
    """Interior angle at elbow (degrees). Straight arm ~170-180 deg; bent/concealing < 110 deg."""
    if shoulder is None or elbow is None:
        return None
    v1x, v1y = shoulder[0] - elbow[0], shoulder[1] - elbow[1]
    v2x, v2y = wrist[0] - elbow[0], wrist[1] - elbow[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-3 or n2 < 1e-3:
        return None
    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_a))


def hand_point(wrist: Tuple[float, float], elbow: Optional[Tuple[float, float]]) -> Tuple[float, float]:
    """Middle of the hand: the wrist joint pushed on along the forearm."""
    if elbow is None:
        return wrist
    return (wrist[0] + 0.30 * (wrist[0] - elbow[0]), wrist[1] + 0.30 * (wrist[1] - elbow[1]))


@dataclass
class BodyGeometry:
    torso_rect: Tuple[float, float, float, float]
    coat_rect: Tuple[float, float, float, float]
    pocket_rect: Tuple[float, float, float, float]
    torso_w: float
    torso_h: float
    top_y: float
    bot_y: float
    center_xy: Tuple[float, float]


def compute_body_geometry(
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    bbox: Tuple[int, int, int, int],
    kp_thr: float = KP_MIN_CONF,
) -> BodyGeometry:
    """Compute torso, coat interior, and hip/waist pocket band (+25% torso_w outward) from pose.

    Perspective-resilient for pilot store cameras at diverse angles & distances:
      - Side-profile (90 deg aisle): expands narrow overlapping shoulder/hip X-span symmetrically to torso_w.
      - High-angle ceiling (45-75 deg): prevents vertical torso_h foreshortening collapse.
      - Distant shoppers (36-80 px tall): scales minimums proportionally instead of inflated pixel constants.
    """
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(8.0, x2 - x1)
    bh = max(14.0, y2 - y1)
    min_tw = max(6.0, min(16.0, bw * 0.36))
    min_th = max(8.0, min(20.0, bh * 0.26))

    sx_vals: List[float] = []
    sy_vals: List[float] = []
    hx_vals: List[float] = []
    hy_vals: List[float] = []

    for idx in (KP_L_SHOULDER, KP_R_SHOULDER):
        pt = _kp_valid(kps, confs, idx, kp_thr)
        if pt is not None:
            sx_vals.append(pt[0])
            sy_vals.append(pt[1])
    for idx in (KP_L_HIP, KP_R_HIP):
        pt = _kp_valid(kps, confs, idx, kp_thr)
        if pt is not None:
            hx_vals.append(pt[0])
            hy_vals.append(pt[1])

    if sx_vals and hx_vals:
        s_span = (max(sx_vals) - min(sx_vals)) if len(sx_vals) >= 2 else 0.0
        h_span = (max(hx_vals) - min(hx_vals)) if len(hx_vals) >= 2 else 0.0
        torso_w = max(min_tw, s_span, h_span, bw * 0.36)
        top_y = min(sy_vals)
        bot_y = max(hy_vals)
        raw_th = bot_y - top_y
        torso_h = max(min_th, raw_th, 0.26 * bh if bh >= 36.0 else min_th)
        if raw_th < torso_h:
            mid_y = 0.5 * (top_y + bot_y)
            top_y = max(y1, mid_y - 0.45 * torso_h)
            bot_y = min(y2, top_y + torso_h)
        raw_cx_min = min(sx_vals + hx_vals)
        raw_cx_max = max(sx_vals + hx_vals)
        if (raw_cx_max - raw_cx_min) < torso_w:
            cx_mid = 0.5 * (raw_cx_min + raw_cx_max)
            cx_min = cx_mid - 0.5 * torso_w
            cx_max = cx_mid + 0.5 * torso_w
        else:
            cx_min = raw_cx_min
            cx_max = raw_cx_max
    else:
        torso_w = max(min_tw, bw * 0.48)
        top_y = y1 + 0.18 * bh
        bot_y = y1 + 0.56 * bh
        torso_h = max(min_th, bot_y - top_y)
        cx_mid = 0.5 * (x1 + x2)
        cx_min = cx_mid - 0.5 * torso_w
        cx_max = cx_mid + 0.5 * torso_w

    torso_rect = (cx_min, top_y, cx_max, bot_y + 0.15 * torso_h)
    coat_rect = (cx_min, top_y + 0.15 * torso_h, cx_max, bot_y + 0.10 * torso_h)
    # Seated / wheelchair / child / crouched adaptation: keep pocket band anchored inside person bounds
    # instead of hanging off the bottom edge into empty floor when aspect ratio is compact (`bh / bw < 1.38`).
    seated_or_compact = (bh / max(1.0, bw)) < 1.38
    pocket_bot_pad = 0.22 * torso_h if seated_or_compact else 0.35 * torso_h
    pocket_bot = min(y2 + 0.04 * bh, bot_y + pocket_bot_pad) if seated_or_compact else (bot_y + pocket_bot_pad)
    pocket_rect = (
        cx_min - 0.25 * torso_w,
        bot_y - 0.35 * torso_h,
        cx_max + 0.25 * torso_w,
        pocket_bot,
    )
    center_xy = (0.5 * (cx_min + cx_max), 0.5 * (top_y + bot_y))
    return BodyGeometry(
        torso_rect=torso_rect,
        coat_rect=coat_rect,
        pocket_rect=pocket_rect,
        torso_w=torso_w,
        torso_h=torso_h,
        top_y=top_y,
        bot_y=bot_y,
        center_xy=center_xy,
    )


def perspective_torso_height(
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    bbox: Optional[Tuple[int, int, int, int]] = None,
    kp_thr: float = KP_MIN_CONF,
) -> float:
    """Dynamic body-scale ruler (shoulder-midpoint to hip-midpoint distance in pixels).

    All hand-pocket, hand-bag, and wrist-speed rules divide pixel measurements by this
    per-person `torso_height` (`distance / torso_height`) so near shoppers (220 px torso)
    and distant aisle shoppers (26 px torso) behave identically across camera perspectives.
    """
    bh = max(14.0, float(bbox[3] - bbox[1])) if bbox is not None else 0.0
    sh_pts = [p for p in (_kp_valid(kps, confs, i, kp_thr) for i in (KP_L_SHOULDER, KP_R_SHOULDER)) if p is not None]
    hip_pts = [p for p in (_kp_valid(kps, confs, i, kp_thr) for i in (KP_L_HIP, KP_R_HIP)) if p is not None]
    if sh_pts and hip_pts:
        sx = sum(p[0] for p in sh_pts) / len(sh_pts)
        sy = sum(p[1] for p in sh_pts) / len(sh_pts)
        hx = sum(p[0] for p in hip_pts) / len(hip_pts)
        hy = sum(p[1] for p in hip_pts) / len(hip_pts)
        raw_th = math.hypot(hx - sx, hy - sy)
        if bh >= 36.0:
            return max(6.0, raw_th, 0.26 * bh)
        return max(6.0, raw_th)
    if bh > 0.0:
        return max(6.0, 0.36 * bh)
    return 60.0


def norm_torso_dist(p1: Tuple[float, float], p2: Tuple[float, float], torso_h: float) -> float:
    """Scale-invariant Euclidean distance normalized by `torso_height`."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1]) / max(6.0, float(torso_h))


def norm_torso_speed(p1: Tuple[float, float], p2: Tuple[float, float], dt: float, torso_h: float) -> float:
    """Scale-invariant speed in `torso_heights / second`."""
    return norm_torso_dist(p1, p2, torso_h) / max(1e-4, float(dt))


def _is_hanging_idle_arm(
    wrist: Tuple[float, float],
    elbow: Optional[Tuple[float, float]],
    shoulder: Optional[Tuple[float, float]],
    geom: BodyGeometry,
) -> bool:
    """True when an arm hangs straight down alongside the hips/thighs (resting, NOT reaching to a shelf)."""
    wx, wy = wrist
    if wy < geom.bot_y + 0.12 * geom.torso_h:
        return False
    if _dist_to_rect(wx, geom.bot_y, geom.torso_rect) > 0.35 * geom.torso_w:
        return False
    ang = elbow_angle_deg(shoulder, elbow, wrist)
    if ang is not None and ang < 142.0:
        return False
    if elbow is not None and wy <= elbow[1] + 0.15 * geom.torso_h:
        return False
    return True


OWN_SHIELD_WINDOW_SEC = 18.0
OWN_SHIELD_RETURN_COOLOFF_SEC = 2.5
OWN_SHIELD_MAX_HOLD_AFTER_RETURN_SEC = 4.2
OWN_SHIELD_VISUAL_COS_THR = 0.78


def _wrist_hsv_hist(
    frame: Optional[np.ndarray],
    hand_xy: Tuple[float, float],
    torso_w: float,
) -> Optional[np.ndarray]:
    """Compute a compact 16-bin normalized HSV signature around the hand (<0.03 ms)."""
    if frame is None or frame.ndim != 3 or frame.size == 0:
        return None
    fh, fw = frame.shape[:2]
    half = max(8, min(28, int(round(0.28 * max(20.0, torso_w)))))
    cx, cy = int(round(hand_xy[0])), int(round(hand_xy[1]))
    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(fw, cx + half), min(fh, cy + half)
    if (x2 - x1) < 8 or (y2 - y1) < 8:
        return None
    patch = cv2.resize(frame[y1:y2, x1:x2], (16, 16), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    if float(np.std(hsv[:, :, 2])) < 8.0 and float(np.std(hsv[:, :, 1])) < 8.0:
        return None
    h_hist = cv2.calcHist([hsv], [0], None, [8], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [4], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [4], [0, 256]).flatten()
    vec = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    return vec / norm


def _hist_cosine(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    return float(np.clip(np.dot(a, b), 0.0, 1.0))


def _classify_personal_zone(
    wrist: Tuple[float, float],
    elbow: Optional[Tuple[float, float]],
    shoulder: Optional[Tuple[float, float]],
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    geom: BodyGeometry,
    bag_r: Optional[Tuple[float, float, float, float]],
) -> str:
    """Return specific personal storage zone name or '' if outside storage zones."""
    wx, wy = wrist
    if bag_r is not None and _pt_in_rect(wx, wy, bag_r):
        return "own_bag"
    ang = elbow_angle_deg(shoulder, elbow, wrist)
    if ang is not None and ang >= 162.0:
        return ""
    cx_min, _, cx_max, _ = geom.torso_rect
    cx_mid = geom.center_xy[0]

    in_pocket_band = _pt_in_rect(wx, wy, geom.pocket_rect)
    belly_rect = (
        cx_min - 0.12 * geom.torso_w,
        geom.top_y + 0.36 * geom.torso_h,
        cx_max + 0.12 * geom.torso_w,
        geom.bot_y + 0.28 * geom.torso_h,
    )
    in_belly = _pt_in_rect(wx, wy, belly_rect) and (ang is None or ang < 152.0)

    if in_pocket_band:
        side_offset = abs(wx - cx_mid)
        if side_offset >= 0.28 * geom.torso_w or wy >= geom.bot_y + 0.08 * geom.torso_h:
            return "pocket_L" if wx < cx_mid else "pocket_R"
        if in_belly:
            return "belly_waist"
        return "pocket_L" if wx < cx_mid else "pocket_R"

    if in_belly:
        return "belly_waist"

    if _pt_in_rect(wx, wy, geom.coat_rect) and (ang is None or ang < 130.0):
        return "coat_chest"

    return ""


def _in_chest_viewing_zone(
    wrist: Tuple[float, float],
    geom: BodyGeometry,
) -> bool:
    """True when the hand is held comfortably in front of upper torso / chest / face viewing area."""
    wx, wy = wrist
    cx = geom.center_xy[0]
    return (
        abs(wx - cx) <= 0.68 * geom.torso_w
        and (geom.top_y - 0.42 * geom.torso_h) <= wy <= (geom.bot_y + 0.08 * geom.torso_h)
    )


@dataclass
class _ShieldHandMem:
    prev_xy: Optional[Tuple[float, float]] = None
    prev_ts: float = -1.0
    prev_zone: str = ""
    zone_entry_xy: Optional[Tuple[float, float]] = None
    zone_dwell: float = 0.0
    outside_grasp_dwell: float = 0.0
    was_far_outside_ts: float = -1e9


@dataclass
class OwnItemShield:
    """Per-person bidirectional own-item cycle, skeleton posture/gaze, and visual continuity shield."""

    cycle_state: str = "IDLE"  # "IDLE" | "CEPTEN_CIKTI" | "ELDE_BAKMA" | "VUCUDA_DONDU"
    exit_ts: float = -1e9
    exit_zone: str = ""
    exit_side: str = ""
    return_ts: float = -1e9
    left_body_after_return: bool = False
    armed_until: float = -1e9
    suppress_until: float = -1e9
    reason: str = ""

    viewing_sec: float = 0.0
    ear_call_sec: float = 0.0
    gaze_down_now: bool = False
    theft_kinematics_flag: bool = False

    own_item_hist: Optional[np.ndarray] = None
    visual_match_score: float = 0.0

    left: _ShieldHandMem = field(default_factory=_ShieldHandMem)
    right: _ShieldHandMem = field(default_factory=_ShieldHandMem)

    def reset(self) -> None:
        self.cycle_state = "IDLE"
        self.exit_ts = -1e9
        self.exit_zone = ""
        self.exit_side = ""
        self.return_ts = -1e9
        self.left_body_after_return = False
        self.armed_until = -1e9
        self.suppress_until = -1e9
        self.reason = ""
        self.viewing_sec = 0.0
        self.ear_call_sec = 0.0
        self.gaze_down_now = False
        self.own_item_hist = None
        self.visual_match_score = 0.0

    def arm_from_vlm(self, now: float, duration_sec: float = 5.0) -> None:
        """Arm short own-item veto directly from a Cloud Gemini VLM `own_item` verdict."""
        end_ts = float(now) + max(2.0, float(duration_sec))
        self.cycle_state = "VUCUDA_DONDU"
        self.return_ts = float(now)
        self.left_body_after_return = False
        self.armed_until = max(self.armed_until, end_ts)
        self.suppress_until = max(self.suppress_until, end_ts)
        self.reason = "gemini_vlm_own_item"

    def is_vlm_own_vetoed(self, now: float) -> bool:
        """True while a Gemini-confirmed `own_item` veto is still active (disarms on shelf grasp)."""
        return self.reason == "gemini_vlm_own_item" and now <= self.suppress_until

    def is_vetoed(self, now: float) -> bool:
        """True while own-item cycle/posture/return cool-off actively vetoes theft alarms."""
        return (
            now <= self.suppress_until
            or (self.cycle_state in ("CEPTEN_CIKTI", "ELDE_BAKMA") and now <= self.armed_until)
        )

    def _head_gaze_signals(
        self,
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        geom: BodyGeometry,
        target_xy: Optional[Tuple[float, float]],
    ) -> Tuple[bool, bool, bool]:
        """Return (gaze_down_to_hand, sharp_head_yaw, near_ear_phone_possible)."""
        nose = _kp_valid(kps, confs, KP_NOSE, 0.25)
        l_eye = _kp_valid(kps, confs, KP_L_EYE, 0.25)
        r_eye = _kp_valid(kps, confs, KP_R_EYE, 0.25)
        l_ear = _kp_valid(kps, confs, KP_L_EAR, 0.22)
        r_ear = _kp_valid(kps, confs, KP_R_EAR, 0.22)

        sharp_yaw = False
        if nose is not None and l_ear is not None and r_ear is not None:
            ear_span = abs(r_ear[0] - l_ear[0])
            if ear_span >= 0.14 * geom.torso_w:
                ear_mid_x = 0.5 * (l_ear[0] + r_ear[0])
                yaw_ratio = abs(nose[0] - ear_mid_x) / max(1.0, ear_span)
                if yaw_ratio >= 0.48:
                    sharp_yaw = True

        gaze_down = False
        if nose is not None and not sharp_yaw:
            ears_y = [p[1] for p in (l_ear, r_ear) if p is not None]
            eyes_y = [p[1] for p in (l_eye, r_eye) if p is not None]
            pitched_down = False
            if ears_y and nose[1] >= (sum(ears_y) / len(ears_y)) + 0.022 * geom.torso_h:
                pitched_down = True
            elif eyes_y and nose[1] >= (sum(eyes_y) / len(eyes_y)) + 0.018 * geom.torso_h:
                pitched_down = True
            if not pitched_down and (geom.top_y - nose[1]) <= 0.26 * geom.torso_h and (geom.top_y - nose[1]) >= -0.10 * geom.torso_h:
                if eyes_y and nose[1] > (sum(eyes_y) / len(eyes_y)):
                    pitched_down = True
            if pitched_down:
                if target_xy is None or abs(nose[0] - target_xy[0]) <= 0.90 * geom.torso_w:
                    gaze_down = True

        has_head = any(p is not None for p in (nose, l_ear, r_ear))
        return gaze_down, sharp_yaw, has_head

    def update(
        self,
        now: float,
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        bbox: Tuple[int, int, int, int],
        *,
        frame: Optional[np.ndarray] = None,
        bag_box: Optional[Tuple[int, int, int, int]] = None,
        shelf_polys: Sequence[np.ndarray] = (),
        intake_state: str = "BOS",
        intake_own_returned: bool = False,
        reported_lately: bool = False,
        head_scanning: bool = False,
    ) -> Dict[str, Any]:
        """Update per-person own-item shield and return veto telemetry."""
        self.theft_kinematics_flag = False
        self.gaze_down_now = False
        self.visual_match_score = 0.0

        was_vetoed = self.is_vetoed(now)
        if reported_lately:
            self.reset()
            return self._status(now, active=False, returned=False, disarmed=was_vetoed)

        if self.cycle_state in ("CEPTEN_CIKTI", "ELDE_BAKMA") and now > self.armed_until:
            self.cycle_state = "IDLE"
            self.exit_zone = ""
            self.exit_side = ""
            self.own_item_hist = None
        if self.cycle_state == "VUCUDA_DONDU" and now > self.suppress_until:
            self.cycle_state = "IDLE"
            self.exit_zone = ""
            self.exit_side = ""
            self.return_ts = -1e9
            self.left_body_after_return = False
            if self.reason == "gemini_vlm_own_item":
                self.reason = ""

        # If own-item return already finished (VUCUDA_DONDU) and body_intake_rule detected a brand-new external grasp
        # (DISARDAN), immediately disarm so a theft right after putting away one's own item is NEVER missed!
        if intake_state == "DISARDAN" and self.cycle_state == "VUCUDA_DONDU":
            self.reset()
            return self._status(now, active=False, returned=False, disarmed=was_vetoed)

        # Do NOT let local body_intake_rule's DISARDAN/GIZLI wipe out an already-armed active own-item cycle
        # (phone-gaze / pocket-exit) — genuine shelf/outward reaches still disarm via `external_shelf_disarm` below!
        # Only immediately reject raw GIZLI when the shield is NOT yet active (never arm on an unshielded tuck).
        if intake_state == "GIZLI" and not self.is_vetoed(now):
            self.reset()
            return self._status(now, active=False, returned=False)

        lw = _kp_valid(kps, confs, KP_L_WRIST, KP_MIN_CONF)
        rw = _kp_valid(kps, confs, KP_R_WRIST, KP_MIN_CONF)
        if lw is None and rw is None:
            return self._status(now, active=self.is_vetoed(now), returned=False)

        geom = compute_body_geometry(kps, confs, bbox)
        bag_r = None if bag_box is None else tuple(float(v) for v in bag_box)
        shelf_polys = shelf_polys or ()
        has_shelf = len(shelf_polys) > 0

        if intake_state == "KENDINDEN" and self.cycle_state == "IDLE":
            self.cycle_state = "CEPTEN_CIKTI"
            self.exit_ts = now
            self.armed_until = max(self.armed_until, now + OWN_SHIELD_WINDOW_SEC)
            self.reason = "pocket_exit_cycle"

        returned_now = False
        if intake_own_returned:
            self.cycle_state = "VUCUDA_DONDU"
            self.return_ts = now
            self.left_body_after_return = False
            self.suppress_until = max(self.suppress_until, now + OWN_SHIELD_RETURN_COOLOFF_SEC)
            self.reason = "bidirectional_pocket_return"
            returned_now = True

        bw_b = max(1.0, float(bbox[2] - bbox[0]))
        bh_b = max(1.0, float(bbox[3] - bbox[1]))
        upright_torso = (bh_b / bw_b) >= 1.05

        hand_specs = (
            ("L", self.left, lw, _kp_valid(kps, confs, KP_L_ELBOW, KP_MIN_CONF), _kp_valid(kps, confs, KP_L_SHOULDER, KP_MIN_CONF)),
            ("R", self.right, rw, _kp_valid(kps, confs, KP_R_ELBOW, KP_MIN_CONF), _kp_valid(kps, confs, KP_R_SHOULDER, KP_MIN_CONF)),
        )

        chest_hands: List[Tuple[str, Tuple[float, float], float]] = []
        ear_pts = [p for p in (_kp_valid(kps, confs, KP_L_EAR, 0.22), _kp_valid(kps, confs, KP_R_EAR, 0.22), _kp_valid(kps, confs, KP_NOSE, 0.25)) if p is not None]
        any_ear_call = False
        any_rapid_plunge = False
        external_shelf_disarm = False
        dt_step = 0.0

        any_outward_non_chest = False
        for side, hm, wpt, ept, spt in hand_specs:
            if wpt is None:
                continue
            wx, wy = wpt
            hpt = hand_point(wpt, ept)
            torso_h = max(6.0, float(geom.torso_h))
            dt = 0.0
            speed_th = 0.0
            vy_down_th = 0.0
            if hm.prev_xy is not None and hm.prev_ts > 0.0:
                dt = now - hm.prev_ts
                if 1e-4 < dt <= 2.0:
                    speed_th = norm_torso_speed(hm.prev_xy, wpt, dt, torso_h)
                    vy_down_th = (wy - hm.prev_xy[1]) / (dt * torso_h)
                    dt_step = max(dt_step, min(dt, 0.35))
            hm.prev_xy = wpt
            hm.prev_ts = now

            zone = _classify_personal_zone(wpt, ept, spt, kps, confs, geom, bag_r)
            hanging_idle = _is_hanging_idle_arm(wpt, ept, spt, geom)
            in_shelf = has_shelf and _pt_in_polys(wx, wy, shelf_polys)
            d_torso = _dist_to_rect(wx, wy, geom.torso_rect)
            d_bag = _dist_to_rect(wx, wy, bag_r) if bag_r is not None else 1e9
            d_min_th = min(d_torso, d_bag) / torso_h

            is_far_outside = (not zone) and (not hanging_idle) and (d_min_th >= 0.24)
            if is_far_outside or in_shelf:
                hm.was_far_outside_ts = now

            if (0.0 <= (now - hm.was_far_outside_ts) <= 1.2) and vy_down_th >= 0.65 and self.cycle_state not in ("CEPTEN_CIKTI",):
                any_rapid_plunge = True
                self.theft_kinematics_flag = True

            shelf_grasp = in_shelf and speed_th < 1.25
            outward_outside_chest = (
                (not has_shelf)
                and (not zone)
                and (not hanging_idle)
                and (not _in_chest_viewing_zone(wpt, geom))
                and d_min_th >= (0.22 if self.cycle_state == "VUCUDA_DONDU" else 0.28)
            )
            if (not zone) and (not hanging_idle) and (not _in_chest_viewing_zone(wpt, geom)) and d_min_th >= 0.22:
                any_outward_non_chest = True
            if shelf_grasp or outward_outside_chest:
                hm.outside_grasp_dwell += min(dt if dt > 0.0 else 0.12, 0.35)
                if self.cycle_state == "VUCUDA_DONDU" and outward_outside_chest:
                    # Own item is already put away: ANY immediate outward reach to grab a new object disarms at once!
                    external_shelf_disarm = True
                elif hm.outside_grasp_dwell >= (0.20 if shelf_grasp else 0.22):
                    external_shelf_disarm = True
            else:
                hm.outside_grasp_dwell = 0.0

            if zone:
                if hm.prev_zone == zone:
                    hm.zone_dwell += min(dt if dt > 0.0 else 0.12, 0.35)
                else:
                    if (
                        hm.prev_zone
                        and hm.prev_zone != zone
                        and (now - hm.was_far_outside_ts) > 2.5
                    ):
                        self.cycle_state = "VUCUDA_DONDU"
                        self.return_ts = now
                        self.left_body_after_return = False
                        self.exit_ts = now if self.exit_ts < 0.0 else self.exit_ts
                        self.exit_zone = hm.prev_zone
                        self.exit_side = side
                        self.armed_until = max(self.armed_until, now + OWN_SHIELD_WINDOW_SEC)
                        self.suppress_until = max(self.suppress_until, now + OWN_SHIELD_RETURN_COOLOFF_SEC)
                        self.reason = f"direct_personal_transfer:{hm.prev_zone}->{zone}"
                        returned_now = True
                    elif self.cycle_state in ("CEPTEN_CIKTI", "ELDE_BAKMA") and now <= self.armed_until:
                        cur_hist = _wrist_hsv_hist(frame, hpt, geom.torso_w)
                        vis_sim = _hist_cosine(self.own_item_hist, cur_hist)
                        self.visual_match_score = max(self.visual_match_score, vis_sim)
                        self.cycle_state = "VUCUDA_DONDU"
                        self.return_ts = now
                        self.left_body_after_return = False
                        self.suppress_until = max(self.suppress_until, now + OWN_SHIELD_RETURN_COOLOFF_SEC)
                        self.reason = (
                            f"visual_match_return:{self.exit_zone or 'chest'}->{zone}"
                            if vis_sim >= OWN_SHIELD_VISUAL_COS_THR
                            else f"bidirectional_return:{self.exit_zone or 'chest'}->{zone}"
                        )
                        returned_now = True
                    hm.zone_entry_xy = wpt
                    hm.zone_dwell = min(dt if dt > 0.0 else 0.12, 0.35)
            else:
                if hm.prev_zone and not in_shelf and (now - hm.was_far_outside_ts) > 1.5:
                    moved_from_origin = (
                        hm.zone_entry_xy is None
                        or math.hypot(wx - hm.zone_entry_xy[0], wy - hm.zone_entry_xy[1]) >= 0.15 * geom.torso_w
                    )
                    if moved_from_origin:
                        self.cycle_state = "CEPTEN_CIKTI"
                        self.exit_ts = now
                        self.exit_zone = hm.prev_zone
                        self.exit_side = side
                        self.armed_until = now + OWN_SHIELD_WINDOW_SEC
                        self.reason = f"exited_own:{hm.prev_zone}"
                        h_sig = _wrist_hsv_hist(frame, hpt, geom.torso_w)
                        if h_sig is not None:
                            self.own_item_hist = h_sig
                hm.zone_entry_xy = None
                hm.zone_dwell = 0.0

            hm.prev_zone = zone

            if (not zone or zone in ("coat_chest", "belly_waist")) and _in_chest_viewing_zone(wpt, geom) and speed_th < 0.52 and vy_down_th < 0.62:
                chest_hands.append((side, wpt, speed_th))

            if ear_pts and min(norm_torso_dist(wpt, ep, torso_h) for ep in ear_pts) <= 0.26 and speed_th < 0.55:
                any_ear_call = True

            if (
                zone
                and self.own_item_hist is not None
                and self.cycle_state in ("CEPTEN_CIKTI", "ELDE_BAKMA")
                and now <= self.armed_until
            ):
                cur_hist = _wrist_hsv_hist(frame, hpt, geom.torso_w)
                vis_sim = _hist_cosine(self.own_item_hist, cur_hist)
                if vis_sim >= OWN_SHIELD_VISUAL_COS_THR:
                    self.visual_match_score = max(self.visual_match_score, vis_sim)
                    self.suppress_until = max(self.suppress_until, now + OWN_SHIELD_RETURN_COOLOFF_SEC)

        if external_shelf_disarm:
            self.reset()
            return self._status(now, active=False, returned=False, disarmed=was_vetoed)

        primary_hand_xy = chest_hands[0][1] if chest_hands else None
        gaze_down, sharp_yaw, _ = self._head_gaze_signals(kps, confs, geom, primary_hand_xy)
        self.gaze_down_now = gaze_down
        scanning_now = bool(head_scanning or sharp_yaw)
        if scanning_now or any_rapid_plunge:
            self.theft_kinematics_flag = True

        step_inc = dt_step if dt_step > 0.0 else 0.12
        if any_ear_call and not any_rapid_plunge and not external_shelf_disarm:
            self.ear_call_sec = min(5.0, self.ear_call_sec + step_inc)
            if self.ear_call_sec >= 0.40:
                if self.cycle_state != "VUCUDA_DONDU":
                    self.cycle_state = "ELDE_BAKMA"
                self.armed_until = max(self.armed_until, now + OWN_SHIELD_WINDOW_SEC)
                self.reason = "ear_phone_call_posture"
        else:
            self.ear_call_sec = max(0.0, self.ear_call_sec - 0.5 * step_inc)

        two_hand_chest = (
            lw is not None
            and rw is not None
            and len(chest_hands) == 2
            and math.hypot(lw[0] - rw[0], lw[1] - rw[1]) <= 0.55 * geom.torso_w
        )

        recent_far_reach = any(
            0.0 <= (now - hm.was_far_outside_ts) <= 2.2 for hm in (self.left, self.right)
        )
        posture_ok = (
            bool(chest_hands)
            and upright_torso
            and not scanning_now
            and not any_rapid_plunge
            and (
                self.cycle_state == "CEPTEN_CIKTI"
                or (not recent_far_reach and (gaze_down or two_hand_chest))
            )
        )
        if posture_ok:
            self.viewing_sec = min(10.0, self.viewing_sec + step_inc)
            need_sec = 0.55 if (gaze_down or self.cycle_state == "CEPTEN_CIKTI") else 0.80
            if self.viewing_sec >= need_sec:
                if self.cycle_state != "VUCUDA_DONDU":
                    self.cycle_state = "ELDE_BAKMA"
                self.armed_until = max(self.armed_until, now + OWN_SHIELD_WINDOW_SEC)
                if not self.reason or self.reason.startswith("exited_own"):
                    self.reason = "phone_gaze_posture" if gaze_down else "two_hand_chest_viewing"
                if self.own_item_hist is None and primary_hand_xy is not None:
                    h_sig = _wrist_hsv_hist(frame, primary_hand_xy, geom.torso_w)
                    if h_sig is not None:
                        self.own_item_hist = h_sig
        else:
            decay = 2.0 * step_inc if (scanning_now or any_rapid_plunge) else 0.5 * step_inc
            self.viewing_sec = max(0.0, self.viewing_sec - decay)

        # Mark left_body_after_return ONLY once BOTH hands exited personal zones AND reached outside the chest viewing area!
        if self.cycle_state == "VUCUDA_DONDU" and not self.left.prev_zone and not self.right.prev_zone and any_outward_non_chest:
            self.left_body_after_return = True

        # Strictly bounded in-pocket hold cover for the SAME unbroken return touch (NEVER extends after leaving body or past 4.2s!)
        if (
            self.cycle_state == "VUCUDA_DONDU"
            and not self.left_body_after_return
            and (self.left.prev_zone or self.right.prev_zone)
            and self.return_ts > 0.0
            and now <= self.suppress_until
        ):
            cap_until = self.return_ts + OWN_SHIELD_MAX_HOLD_AFTER_RETURN_SEC
            if now + 1.3 <= cap_until:
                self.suppress_until = max(self.suppress_until, min(cap_until, now + 1.3))
            else:
                self.suppress_until = max(self.suppress_until, cap_until)

        return self._status(now, active=self.is_vetoed(now), returned=returned_now, disarmed=False)

    def _status(self, now: float, *, active: bool, returned: bool, disarmed: bool = False) -> Dict[str, Any]:
        return {
            "active": bool(active),
            "returned": bool(returned),
            "disarmed": bool(disarmed),
            "state": self.cycle_state,
            "reason": self.reason if active else "",
            "suppress_until": float(self.suppress_until),
            "armed_until": float(self.armed_until),
            "gaze_down": bool(self.gaze_down_now),
            "viewing_sec": float(self.viewing_sec),
            "visual_match": float(self.visual_match_score),
            "theft_kinematics": bool(self.theft_kinematics_flag),
        }
