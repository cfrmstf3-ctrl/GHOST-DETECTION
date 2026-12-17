"""Object-Trajectory Semi-Automatic Alarm Rule (Ghost Detection v2.4).

Core principle:
  The app NEVER accuses anyone of theft. It tracks the PATH OF THE OBJECT (with each
  wrist acting as proxy) independently for the left and right wrists, and only emits:
    "Urun bedene alindi. Cikista kontrol edin."
  when an item taken OUTSIDE the body (shelf, cabinet, fridge, display) enters a bag or a
  concealed body zone.

Per-wrist 4-state machine:
  - BOS:       Hand is not carrying a store item.
  - KENDINDEN: Hand came out of the person's own pocket / bag / coat and stays NEAR the body
               (looking at an own phone, wallet ...). Going back in is silent.
               A hand that merely rests on the hip or on its own bag is also "own origin", so
               KENDINDEN must never hide a real grasp: as soon as that hand reaches away from the
               body with an extended arm (or into a drawn shelf polygon) and slows there, it
               becomes DISARDAN. No object detector has to recognise the product first.
  - DISARDAN:  Hand grasped something outside the body (slow dwell inside a drawn shelf polygon,
               or at a far reach anywhere). Carrying openly is silent ("Elinde"). Handing the item
               to the other hand passes DISARDAN to that hand too. Leaving it in the user-drawn
               cashier polygon -> BOS.
  - GIZLI:     From DISARDAN, the wrist enters the bag box, the pocket / waistband / side-bag zone,
               the coat interior, meets the other hand at the waist (one hand holds a bag open),
               or disappears (occluded) right there -> advisory alert + 20 s track cooldown + BOS.
               A straight arm brushing the thigh or an open chest-level carry is NOT GIZLI.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
import math
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ALERT_MESSAGE = "Urun bedene alindi. Cikista kontrol edin."

KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_ELBOW = 7
KP_R_ELBOW = 8
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP = 11
KP_R_HIP = 12

KP_MIN_CONF = 0.22

# A wrist this many torso widths away from the torso / own bag is reaching out of the body.
REACH_FAR_TW = 0.75
# A hand that started at the body must reach with an extended arm to count as a store grasp
# (looking at an own phone keeps the elbow folded).
REACH_EXTENDED_DEG = 120.0
# A drawn shelf polygon is strong evidence of a store source: a shorter dwell is enough there.
SHELF_DWELL_FACTOR = 0.6
# Walking arm swing is faster than this (torso widths per second).
SLOW_TW_PER_SEC = 1.2
# A hand rummaging at a shelf or cabinet keeps moving a little.
REACH_SLOW_TW_PER_SEC = 1.8
# Concealment band at the waist / hips reaches this far past the hips (side bags, pockets).
CONCEAL_OUT_TW = 0.40
CONCEAL_ELBOW_MAX_DEG = 140.0
COAT_ELBOW_MAX_DEG = 120.0
# Two wrists closer than this share the item (handover, or one hand holds a bag open).
HANDOVER_TW = 0.55
# A hidden streak this long fires even at low analysis FPS (many cameras on one PC).
HIDDEN_MIN_SEC = 0.30
# A carrying wrist that vanishes next to the bag / pocket counts as hidden for this long.
OCCLUDED_HIDE_MAX_SEC = 1.2
# A carried item that is never concealed is forgotten after this long.
DISARDAN_MAX_SEC = 120.0
# Hidden-zone frames further apart than this belong to different moments: the window restarts.
HIDDEN_WINDOW_GAP_SEC = 1.0
# Torso centre moving faster than this (frontal torso widths per second) means walking. While walking,
# a reach outside a drawn shelf zone must be held at least WALKING_GRASP_MIN_SEC: the far point of an
# arm swing lasts ~0.2-0.3 s, a real grab while passing a shelf lasts longer.
BODY_MOVING_TW_PER_SEC = 0.6
WALKING_GRASP_MIN_SEC = 0.5
# A hand this close to the face with a bent elbow is a phone call / face touch, not a grasp.
FACE_TOUCH_TW = 0.6
FACE_TOUCH_ELBOW_MAX_DEG = 110.0
KP_HEAD = (0, 1, 2, 3, 4)  # nose, eyes, ears


def hidden_frames_needed(sensitivity: float) -> int:
    """Frames in the hidden zone needed to alert: Yuksek 2, Orta 3, Dusuk 4."""
    s = float(sensitivity)
    if s >= 0.75:
        return 2
    if s <= 0.55:
        return 4
    return 3


def reach_far_tw_for(sensitivity: float) -> float:
    """How far (torso widths) a hand must reach to count as a store grasp: Yuksek 0.55, Orta 0.75, Dusuk 0.90."""
    s = float(sensitivity)
    if s >= 0.75:
        return 0.55
    if s <= 0.55:
        return 0.90
    return REACH_FAR_TW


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


def _kp_valid(kps: Optional[np.ndarray], confs: Optional[np.ndarray], idx: int, thr: float = KP_MIN_CONF) -> Optional[Tuple[float, float]]:
    if idx < 0 or kps is None or confs is None or len(kps) <= idx or len(confs) <= idx:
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


@dataclass
class BodyGeometry:
    torso_rect: Tuple[float, float, float, float]
    coat_rect: Tuple[float, float, float, float]
    pocket_rect: Tuple[float, float, float, float]
    conceal_rect: Tuple[float, float, float, float]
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
    """Compute torso, coat interior, pocket band and the wider waist concealment band from pose."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(16.0, x2 - x1)
    bh = max(24.0, y2 - y1)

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
        torso_w = max(16.0, s_span, h_span, bw * 0.36)
        top_y = min(sy_vals)
        bot_y = max(hy_vals)
        torso_h = max(20.0, bot_y - top_y)
        cx_min = min(sx_vals + hx_vals)
        cx_max = max(sx_vals + hx_vals)
    else:
        torso_w = max(16.0, bw * 0.48)
        top_y = y1 + 0.18 * bh
        bot_y = y1 + 0.56 * bh
        torso_h = max(20.0, bot_y - top_y)
        cx_mid = 0.5 * (x1 + x2)
        cx_min = cx_mid - 0.5 * torso_w
        cx_max = cx_mid + 0.5 * torso_w

    # Core body bounding rect (shoulders to hips)
    torso_rect = (cx_min, top_y, cx_max, bot_y + 0.15 * torso_h)
    # Coat interior: below chest down to hip, front of torso
    coat_rect = (cx_min, top_y + 0.15 * torso_h, cx_max, bot_y + 0.10 * torso_h)
    # Pocket band: both sides of hips & waist level, extending 25% of torso_w outward.
    # Used to decide whether a hand STARTS at the body (own item origin).
    pocket_rect = (
        cx_min - 0.25 * torso_w,
        bot_y - 0.35 * torso_h,
        cx_max + 0.25 * torso_w,
        bot_y + 0.35 * torso_h,
    )
    # Concealment band: wider waist / hip zone that also covers a bag worn at the side.
    # Used only for a hand that is already carrying a store item.
    conceal_rect = (
        cx_min - CONCEAL_OUT_TW * torso_w,
        bot_y - 0.40 * torso_h,
        cx_max + CONCEAL_OUT_TW * torso_w,
        bot_y + 0.40 * torso_h,
    )
    center_xy = (0.5 * (cx_min + cx_max), 0.5 * (top_y + bot_y))
    return BodyGeometry(
        torso_rect=torso_rect,
        coat_rect=coat_rect,
        pocket_rect=pocket_rect,
        conceal_rect=conceal_rect,
        torso_w=torso_w,
        torso_h=torso_h,
        top_y=top_y,
        bot_y=bot_y,
        center_xy=center_xy,
    )


def compute_body_region(
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    bbox: Tuple[int, int, int, int],
    kp_thr: float = KP_MIN_CONF,
) -> Tuple[Tuple[float, float, float, float], float]:
    """Compatibility helper returning (combined_body_pocket_rect, torso_w)."""
    g = compute_body_geometry(kps, confs, bbox, kp_thr)
    rect = (
        min(g.torso_rect[0], g.pocket_rect[0]),
        g.coat_rect[1],
        max(g.torso_rect[2], g.pocket_rect[2]),
        g.pocket_rect[3],
    )
    return rect, g.torso_w


def _open_chest_carry(
    wrist: Tuple[float, float],
    elbow: Optional[Tuple[float, float]],
    geom: BodyGeometry,
) -> bool:
    """Wrist at chest level while the elbow is held away from the torso: item shown openly."""
    if elbow is None or wrist[1] >= geom.top_y + 0.32 * geom.torso_h:
        return False
    return _dist_to_rect(elbow[0], elbow[1], geom.torso_rect) > 0.30 * geom.torso_w


def _is_secret_body_entry(
    wrist: Tuple[float, float],
    elbow: Optional[Tuple[float, float]],
    shoulder: Optional[Tuple[float, float]],
    geom: BodyGeometry,
) -> bool:
    """True only for a hand inside the coat (elbow < 110 deg) or in the pocket band (elbow < 135 deg).

    Decides whether a hand STARTS at the body. Rejects a straight arm touching the thigh
    (elbow >= 140 deg) and an open chest-level wrist with the elbow held away from the body.
    """
    wx, wy = wrist
    ang = elbow_angle_deg(shoulder, elbow, wrist)

    if _open_chest_carry(wrist, elbow, geom):
        return False

    # Straight hanging arm brushing thigh is NOT concealed entry
    if ang is not None and ang >= 140.0:
        return False

    # 1) Inside coat: below chest to hip inside torso_rect AND elbow angle < 110 deg
    if _pt_in_rect(wx, wy, geom.coat_rect):
        if ang is None or ang < 110.0:
            return True

    # 2) Pocket / waist band: hip sides & waist level (+25% torso_w outward), elbow bent (< 135 deg)
    if _pt_in_rect(wx, wy, geom.pocket_rect):
        if ang is None or ang < 135.0:
            return True

    return False


def _is_conceal_entry(
    wrist: Tuple[float, float],
    elbow: Optional[Tuple[float, float]],
    shoulder: Optional[Tuple[float, float]],
    geom: BodyGeometry,
) -> bool:
    """Wider hiding test for a hand that already carries a store item.

    Coat interior with elbow < 120 deg, or the waist / hip / side-bag band (40% torso width past the
    hips) with elbow < 140 deg. Straight arms at the thigh and open chest-level carries never count.
    """
    wx, wy = wrist
    ang = elbow_angle_deg(shoulder, elbow, wrist)
    if _open_chest_carry(wrist, elbow, geom):
        return False
    if ang is not None and ang >= CONCEAL_ELBOW_MAX_DEG:
        return False
    if _pt_in_rect(wx, wy, geom.coat_rect) and (ang is None or ang < COAT_ELBOW_MAX_DEG):
        return True
    return _pt_in_rect(wx, wy, geom.conceal_rect)


def _is_resting_hang(
    wrist: Tuple[float, float],
    elbow: Optional[Tuple[float, float]],
    shoulder: Optional[Tuple[float, float]],
    geom: BodyGeometry,
) -> bool:
    """Straight arm hanging beside the thigh: a person standing still, never a grasp.

    The wrist sits below the hip line (and so below the torso rect), which would otherwise look like
    a hand held "outside the body".
    """
    ang = elbow_angle_deg(shoulder, elbow, wrist)
    if ang is None or ang < 150.0:
        return False
    wx, wy = wrist
    if wy <= geom.bot_y:
        return False
    dx = max(geom.torso_rect[0] - wx, 0.0, wx - geom.torso_rect[2])
    return dx <= 0.40 * geom.torso_w


def _near_conceal_zone(
    xy: Tuple[float, float],
    geom: BodyGeometry,
    bag_r: Optional[Tuple[float, float, float, float]],
) -> bool:
    """Last seen position of a vanished wrist was at the bag, waist band or coat."""
    x, y = xy
    margin = 0.25 * geom.torso_w
    if bag_r is not None and _dist_to_rect(x, y, bag_r) <= margin:
        return True
    if _dist_to_rect(x, y, geom.conceal_rect) <= margin:
        return True
    return _dist_to_rect(x, y, geom.coat_rect) <= margin


def _is_own_body_origin(
    wrist: Tuple[float, float],
    elbow: Optional[Tuple[float, float]],
    shoulder: Optional[Tuple[float, float]],
    geom: BodyGeometry,
    bag_r: Optional[Tuple[float, float, float, float]],
) -> bool:
    """True if wrist is currently inside own bag, pocket band, or coat/torso (excluding straight-arm swing)."""
    wx, wy = wrist
    if bag_r is not None and _pt_in_rect(wx, wy, bag_r):
        return True
    return _is_secret_body_entry(wrist, elbow, shoulder, geom)


def _step_out(
    state: str,
    needs_bag_check: bool = False,
    needs_item_check: bool = False,
    alert: bool = False,
    cashier_reset: bool = False,
    own_returned: bool = False,
) -> Dict[str, Any]:
    return {
        "state": state,
        "needs_bag_check": needs_bag_check,
        "needs_item_check": needs_item_check,
        "alert": alert,
        "cashier_reset": cashier_reset,
        "own_returned": own_returned,
    }


@dataclass
class _WristTrack:
    side: str = "L"  # "L" | "R"
    state: str = "BOS"  # "BOS" | "KENDINDEN" | "DISARDAN" | "GIZLI"
    prev_xy: Optional[Tuple[float, float]] = None
    prev_ts: float = -1.0

    # Own-item origin tracking (non-sticky: clears cleanly when episode ends!)
    in_own_ready: bool = False
    in_own_frames: int = 0
    just_returned_own: bool = False
    kendinden_start_ts: float = -1.0
    kendinden_drop_start_ts: float = -1.0
    kendinden_drop_xy: Optional[Tuple[float, float]] = None
    kendinden_shelf_start_ts: float = -1.0
    kendinden_shelf_item_checked: bool = False

    # Slow outside grasp tracking (BOS/KENDINDEN -> DISARDAN)
    grasp_start_ts: float = -1.0
    grasp_dwell: float = 0.0
    last_outside_wrist: Optional[Tuple[int, int]] = None

    # DISARDAN -> GIZLI tracking
    inside_window: Deque[int] = field(default_factory=lambda: collections.deque(maxlen=6))
    hidden_first_ts: float = -1.0
    hidden_streak: int = 0
    hidden_step_ts: float = -1.0
    bag_checked: bool = False
    touched_cashier: bool = False
    disardan_start_ts: float = -1.0
    origin_own: bool = False
    # True only after a shelf grasp or a seen store item. A hand that left its own pocket
    # and went back in, without this flag, is the person's own item.
    took_store_item: bool = False
    handover_frames: int = 0

    def reset_to_bos(self, just_returned_own: bool = False) -> None:
        self.state = "BOS"
        self.in_own_ready = False
        self.in_own_frames = 0
        self.just_returned_own = just_returned_own
        self.kendinden_start_ts = -1.0
        self.kendinden_drop_start_ts = -1.0
        self.kendinden_drop_xy = None
        self.kendinden_shelf_start_ts = -1.0
        self.kendinden_shelf_item_checked = False
        self.grasp_start_ts = -1.0
        self.grasp_dwell = 0.0
        self.inside_window.clear()
        self.hidden_first_ts = -1.0
        self.hidden_streak = 0
        self.hidden_step_ts = -1.0
        self.bag_checked = False
        self.touched_cashier = False
        self.disardan_start_ts = -1.0
        self.origin_own = False
        self.took_store_item = False
        self.handover_frames = 0


@dataclass
class BodyIntakeState:
    """Per-person state tracking left & right wrists independently along object trajectories."""

    left: _WristTrack = field(default_factory=lambda: _WristTrack(side="L"))
    right: _WristTrack = field(default_factory=lambda: _WristTrack(side="R"))

    # Episode-scoped bag box, searched at grasp and retried during a later hand-to-bag reach.
    candidate_bag_box: Optional[Tuple[int, int, int, int]] = None
    _bag_anchor_mode: str = "body"  # "body" | "L" | "R"
    _bag_anchor_ref: Optional[Tuple[float, float]] = None
    candidate_checked: bool = False
    candidate_check_attempts: int = 0
    last_candidate_check_ts: float = -1e9
    candidate_phone_found: bool = False
    phone_suppress_until: float = -1e9

    # Track-level alert cooldown (20s; KENDINDEN never touches this!)
    last_alert_ts: float = -1e9

    # Summary / telemetry fields
    source: str = ""  # "" | "KENDINDEN" | "DISARDAN"
    outside_duration: float = 0.0
    last_zone_label: str = "BOS"

    # Torso centre history (t, x, y) to tell walking from standing at a shelf
    _center_hist: Deque[Tuple[float, float, float]] = field(default_factory=lambda: collections.deque(maxlen=16))

    def _body_moving(
        self,
        now: float,
        geom: BodyGeometry,
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
    ) -> bool:
        """True while the torso moves faster than BODY_MOVING_TW_PER_SEC (walking).

        Uses the mean of the visible shoulders / hips and a turn-invariant scale (the shoulder span
        shrinks when a person turns sideways to face a shelf; the torso height does not).
        """
        pts = [p for p in (_kp_valid(kps, confs, i, 0.35) for i in (KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP, KP_R_HIP)) if p is not None]
        if len(pts) >= 3:
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
        else:
            cx, cy = geom.center_xy
        hist = self._center_hist
        if hist and now < hist[-1][0]:
            hist.clear()  # clock went backwards (new video / restart)
        hist.append((float(now), float(cx), float(cy)))
        ref = next(((t, x, y) for t, x, y in hist if now - t <= 0.5), None)
        if ref is None or (now - ref[0]) < 0.15:
            return False
        speed = math.hypot(cx - ref[1], cy - ref[2]) / (now - ref[0])
        scale = max(geom.torso_w, 0.5 * geom.torso_h)
        return speed > BODY_MOVING_TW_PER_SEC * scale

    def reset_episode(self, keep_source_beden: bool = False) -> None:
        self.left.reset_to_bos(just_returned_own=False)
        self.right.reset_to_bos(just_returned_own=False)
        self.candidate_bag_box = None
        self._bag_anchor_ref = None
        self.candidate_checked = False
        self.candidate_check_attempts = 0
        self.last_candidate_check_ts = -1e9
        self.candidate_phone_found = False
        self.source = ""
        self.outside_duration = 0.0
        self.last_zone_label = "BOS"

    def suppress_phone(self, now: float, duration: float = 4.0) -> None:
        """Silence the current episode when a candidate crop identifies the person's own phone."""
        self.candidate_phone_found = True
        self.phone_suppress_until = max(self.phone_suppress_until, float(now) + float(duration))
        self.reset_episode()

    def is_carrying(self) -> bool:
        return self.left.state == "DISARDAN" or self.right.state == "DISARDAN"

    def set_episode_bag_box(
        self,
        bag_box: Tuple[int, int, int, int],
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        bbox: Tuple[int, int, int, int],
        active_side: str = "",
    ) -> None:
        """Anchor detected bag box to either the bag-holding other wrist or torso center for shifting."""
        self.candidate_bag_box = tuple(int(v) for v in bag_box)
        geom = compute_body_geometry(kps, confs, bbox)
        bx = 0.5 * (bag_box[0] + bag_box[2])
        by = 0.5 * (bag_box[1] + bag_box[3])

        other_side = "R" if active_side == "L" else ("L" if active_side == "R" else "")
        other_idx = KP_R_WRIST if other_side == "R" else (KP_L_WRIST if other_side == "L" else -1)
        other_pt = _kp_valid(kps, confs, other_idx) if other_idx >= 0 else None

        if other_pt is not None and math.hypot(bx - other_pt[0], by - other_pt[1]) <= 0.9 * geom.torso_w:
            self._bag_anchor_mode = other_side
            self._bag_anchor_ref = other_pt
        else:
            self._bag_anchor_mode = "body"
            self._bag_anchor_ref = geom.center_xy

    def _current_shifted_bag(
        self,
        geom: BodyGeometry,
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        explicit_bag_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[Tuple[float, float, float, float]]:
        if explicit_bag_box is not None:
            return tuple(float(v) for v in explicit_bag_box)
        if self.candidate_bag_box is None:
            return None
        bx1, by1, bx2, by2 = [float(v) for v in self.candidate_bag_box]
        if self._bag_anchor_ref is None:
            return (bx1, by1, bx2, by2)
        cur_ref = geom.center_xy
        if self._bag_anchor_mode == "L":
            pt = _kp_valid(kps, confs, KP_L_WRIST)
            if pt is not None:
                cur_ref = pt
        elif self._bag_anchor_mode == "R":
            pt = _kp_valid(kps, confs, KP_R_WRIST)
            if pt is not None:
                cur_ref = pt
        dx = cur_ref[0] - self._bag_anchor_ref[0]
        dy = cur_ref[1] - self._bag_anchor_ref[1]
        return (bx1 + dx, by1 + dy, bx2 + dx, by2 + dy)

    @staticmethod
    def _enter_disardan(wt: _WristTrack, now: float, origin_own: bool) -> None:
        wt.state = "DISARDAN"
        wt.disardan_start_ts = float(now)
        wt.inside_window.clear()
        wt.hidden_first_ts = -1.0
        wt.hidden_streak = 0
        wt.hidden_step_ts = -1.0
        wt.touched_cashier = False
        wt.in_own_ready = False
        wt.in_own_frames = 0
        wt.just_returned_own = False
        wt.origin_own = bool(origin_own)
        wt.took_store_item = False
        wt.grasp_start_ts = -1.0
        wt.kendinden_start_ts = -1.0
        wt.kendinden_drop_start_ts = -1.0
        wt.kendinden_drop_xy = None
        wt.kendinden_shelf_start_ts = -1.0
        wt.kendinden_shelf_item_checked = False
        wt.handover_frames = 0

    @staticmethod
    def _hidden_step(wt: _WristTrack, now: float, hidden: bool, need: int) -> bool:
        """Record one hidden / not-hidden observation; True when the concealment is confirmed."""
        if wt.hidden_step_ts > 0.0 and (now - wt.hidden_step_ts) > HIDDEN_WINDOW_GAP_SEC:
            # Observations seconds apart are different moments (hand not seen in between): restart.
            wt.inside_window.clear()
            wt.hidden_first_ts = -1.0
            wt.hidden_streak = 0
        wt.hidden_step_ts = now
        wt.inside_window.append(1 if hidden else 0)
        if hidden:
            if wt.hidden_first_ts < 0.0:
                wt.hidden_first_ts = now
            wt.hidden_streak += 1
        else:
            wt.hidden_first_ts = -1.0
            wt.hidden_streak = 0
        need = max(2, int(need))
        recent = list(wt.inside_window)[-(need + 2):]
        if len(recent) >= need and sum(recent) >= need:
            return True
        return wt.hidden_streak >= 2 and (now - wt.hidden_first_ts) >= max(HIDDEN_MIN_SEC, 0.1 * need)

    def _fire_or_silence(self, wt: _WristTrack, now: float, cooldown_sec: float) -> Dict[str, Any]:
        """Concealment confirmed: alert unless it is the person's own item, or under cooldown."""
        if wt.origin_own and not wt.took_store_item:
            wt.reset_to_bos(just_returned_own=True)
            return _step_out("BOS", own_returned=True)
        cooldown_ok = (now - self.last_alert_ts) >= cooldown_sec
        phone_ok = now >= self.phone_suppress_until
        wt.reset_to_bos(just_returned_own=False)
        if cooldown_ok and phone_ok:
            self.last_alert_ts = now
            # Clear episode bag box once alert fires so next episode re-checks cleanly
            self.candidate_bag_box = None
            self._bag_anchor_ref = None
            self.candidate_checked = False
            return _step_out("GIZLI", alert=True)
        return _step_out("BOS")

    def _step_wrist(
        self,
        wt: _WristTrack,
        wrist: Tuple[float, float],
        elbow: Optional[Tuple[float, float]],
        shoulder: Optional[Tuple[float, float]],
        now: float,
        geom: BodyGeometry,
        bag_r: Optional[Tuple[float, float, float, float]],
        shelf_polys: Sequence[np.ndarray],
        cashier_polys: Sequence[np.ndarray],
        cooldown_sec: float,
        grasp_min_sec: float,
        other_wrist: Optional[Tuple[float, float]] = None,
        hidden_needed: int = 3,
        reach_far_tw: float = REACH_FAR_TW,
        head_pts: Sequence[Tuple[float, float]] = (),
        body_moving: bool = False,
    ) -> Dict[str, Any]:
        wx, wy = wrist
        has_shelf = len(shelf_polys) > 0
        has_cashier = len(cashier_polys) > 0
        tw = geom.torso_w

        # Wrist speed in px/s (walking swing >= 1.2 * torso_w / s is NOT a grasp)
        speed_px_s = 0.0
        if wt.prev_xy is not None and wt.prev_ts > 0.0:
            dt = now - wt.prev_ts
            if dt > 1e-4:
                speed_px_s = math.hypot(wx - wt.prev_xy[0], wy - wt.prev_xy[1]) / dt
        wt.prev_xy = wrist
        wt.prev_ts = now
        is_slow = speed_px_s < (SLOW_TW_PER_SEC * tw)
        is_slow_reach = speed_px_s < (REACH_SLOW_TW_PER_SEC * tw)

        in_bag = (bag_r is not None) and _pt_in_rect(wx, wy, bag_r)
        in_own = in_bag or _is_secret_body_entry(wrist, elbow, shoulder, geom)
        in_cashier = has_cashier and _pt_in_polys(wx, wy, cashier_polys)
        in_shelf = has_shelf and _pt_in_polys(wx, wy, shelf_polys)

        d_torso = _dist_to_rect(wx, wy, geom.torso_rect)
        d_bag = _dist_to_rect(wx, wy, bag_r) if bag_r is not None else 1e9
        d_min = min(d_torso, d_bag)
        resting = _is_resting_hang(wrist, elbow, shoulder, geom)
        outside_far = (not in_own) and (d_min >= 0.35 * tw)
        reach_far = (not in_own) and (not resting) and (d_min >= reach_far_tw * tw)
        ang = elbow_angle_deg(shoulder, elbow, wrist)
        arm_extended = ang is None or ang >= REACH_EXTENDED_DEG
        shelf_src = in_shelf and not in_own
        # Hand at the face with a bent elbow (phone call, eating, scratching): never a grasp source
        # outside a drawn shelf zone.
        face_touch = bool(head_pts) and (ang is None or ang < FACE_TOUCH_ELBOW_MAX_DEG) and any(
            math.hypot(wx - hx, wy - hy) <= FACE_TOUCH_TW * tw for hx, hy in head_pts
        )

        # ---- STATE 1: KENDINDEN (hand came out of own pocket / bag / coat) ----
        if wt.state == "KENDINDEN":
            if in_own:
                # "Senden cikti, sana girdi" -> own item episode finishes cleanly, back to BOS.
                wt.reset_to_bos(just_returned_own=True)
                return _step_out("BOS", own_returned=True)

            # The same hand reaches a shelf / cabinet / fridge with an extended arm and slows there:
            # that is a store grasp, whatever the hand started from.
            store_reach = (shelf_src or (reach_far and arm_extended)) and not in_cashier
            if store_reach and is_slow_reach:
                if wt.grasp_start_ts < 0.0:
                    wt.grasp_start_ts = now
                    wt.grasp_dwell = 0.0
                else:
                    wt.grasp_dwell = max(0.0, now - wt.grasp_start_ts)
                wt.last_outside_wrist = (int(round(wx)), int(round(wy)))
                need = grasp_min_sec * (SHELF_DWELL_FACTOR if shelf_src else 1.0)
                if body_moving and not shelf_src:
                    need = max(2.0 * need, WALKING_GRASP_MIN_SEC)
                if wt.grasp_dwell >= need:
                    self._enter_disardan(wt, now, origin_own=True)
                    # A reach to a shelf or out to a cabinet is a store item. A hand that only
                    # leaves the pocket and goes back in never gets here.
                    wt.took_store_item = True
                    needs_bag = not wt.bag_checked
                    wt.bag_checked = True
                    # needs_item_check lets the detector silence a person's OWN phone held at arm length.
                    return _step_out("DISARDAN", needs_bag_check=needs_bag, needs_item_check=True)
                return _step_out("KENDINDEN")
            wt.grasp_start_ts = -1.0
            wt.grasp_dwell = 0.0

            # Hand slows outside but near the body: ask the detector to look for a store item once.
            if outside_far and is_slow:
                if wt.kendinden_shelf_start_ts < 0.0:
                    wt.kendinden_shelf_start_ts = now
                if (now - wt.kendinden_shelf_start_ts) >= grasp_min_sec and not wt.kendinden_shelf_item_checked:
                    wt.kendinden_shelf_item_checked = True
                    return _step_out("KENDINDEN", needs_item_check=True)
            else:
                wt.kendinden_shelf_start_ts = -1.0

            # Own item placed down next to the body and the hand separates -> back to BOS.
            if outside_far and is_slow:
                if wt.kendinden_drop_start_ts < 0.0:
                    wt.kendinden_drop_start_ts = now
                    wt.kendinden_drop_xy = wrist
                elif (now - wt.kendinden_drop_start_ts) >= 0.35:
                    wt.kendinden_drop_xy = wrist
            elif wt.kendinden_drop_xy is not None and outside_far:
                if math.hypot(wx - wt.kendinden_drop_xy[0], wy - wt.kendinden_drop_xy[1]) >= 0.35 * tw:
                    wt.reset_to_bos(just_returned_own=False)
                    return _step_out("BOS")

            # Expire a stale KENDINDEN episode after 4 s
            if wt.kendinden_start_ts > 0.0 and (now - wt.kendinden_start_ts) >= 4.0:
                wt.reset_to_bos(just_returned_own=False)
                return _step_out("BOS")

            return _step_out("KENDINDEN")

        # ---- STATE 2: BOS (empty hand) ----
        if wt.state == "BOS":
            if in_own:
                wt.grasp_start_ts = -1.0
                wt.grasp_dwell = 0.0
                if not wt.just_returned_own:
                    wt.in_own_frames += 1
                    # Require >= 2 consecutive own-zone frames (or inside bag) so brief arm grazing never counts
                    if in_bag or wt.in_own_frames >= 2:
                        wt.in_own_ready = True
                return _step_out("BOS")
            wt.in_own_frames = 0

            if wt.just_returned_own and outside_far:
                # Empty hand exiting pocket/body after returning own item -> fresh BOS!
                wt.just_returned_own = False
                wt.in_own_ready = False

            if wt.in_own_ready and outside_far:
                # Hand started inside own body/pocket/bag and moved outside -> KENDINDEN.
                # KENDINDEN still promotes to DISARDAN on a real store reach (see above).
                wt.state = "KENDINDEN"
                wt.in_own_ready = False
                wt.kendinden_start_ts = now
                wt.kendinden_drop_start_ts = -1.0
                wt.kendinden_drop_xy = None
                wt.kendinden_shelf_start_ts = -1.0
                wt.kendinden_shelf_item_checked = False
                wt.grasp_start_ts = -1.0
                wt.grasp_dwell = 0.0
                return _step_out("KENDINDEN")

            # Slow outside grasp -> DISARDAN. A drawn shelf keeps a normal arm swing from counting.
            # A far reach still counts (a cabinet that was not drawn). With no shelf at all, any
            # slow hand outside the body counts, which is how an undrawn test clip is read.
            # Outside a drawn shelf zone the hand must not be at the face, and while walking the reach
            # must be held longer (see WALKING_GRASP_MIN_SEC).
            free_ok = not in_cashier and not face_touch
            far_src = reach_far and free_ok
            plain_src = (not has_shelf) and outside_far and not resting and free_ok
            source_ok = shelf_src or far_src or plain_src
            slow_ok = is_slow_reach if (shelf_src or far_src) else is_slow
            if source_ok and slow_ok and not wt.in_own_ready:
                if wt.grasp_start_ts < 0.0:
                    wt.grasp_start_ts = now
                    wt.grasp_dwell = 0.0
                else:
                    wt.grasp_dwell = max(0.0, now - wt.grasp_start_ts)
                wt.last_outside_wrist = (int(round(wx)), int(round(wy)))
                need = grasp_min_sec * (SHELF_DWELL_FACTOR if shelf_src else 1.0)
                if body_moving and not shelf_src:
                    need = max(2.0 * need, WALKING_GRASP_MIN_SEC)
                if wt.grasp_dwell >= need:
                    self._enter_disardan(wt, now, origin_own=False)
                    wt.took_store_item = True
                    needs_bag = not wt.bag_checked
                    wt.bag_checked = True
                    return _step_out("DISARDAN", needs_bag_check=needs_bag)
            else:
                # Fast walking swing or left the source before the dwell -> reset grasp timer!
                wt.grasp_start_ts = -1.0
                wt.grasp_dwell = 0.0

            return _step_out("BOS")

        # ---- STATE 3: DISARDAN (carrying a store item; label "Elinde") ----
        if wt.state == "DISARDAN":
            # 1) Cashier drop: wrist visits user-drawn cashier polygon, then leaves away from body -> BOS
            if in_cashier:
                wt.touched_cashier = True
                self._hidden_step(wt, now, False, hidden_needed)
                return _step_out("DISARDAN")

            in_conceal = in_bag or _is_conceal_entry(wrist, elbow, shoulder, geom)
            two_hand = False
            if not in_conceal and other_wrist is not None and wy >= geom.bot_y - 0.20 * geom.torso_h:
                # One hand holds a bag open at hip height, the other pushes the item in. (Both hands
                # holding a product higher up, in front of the belly or chest, is reading a label.)
                if math.hypot(wx - other_wrist[0], wy - other_wrist[1]) <= HANDOVER_TW * tw:
                    two_hand = ang is None or ang < CONCEAL_ELBOW_MAX_DEG
            in_hidden = in_conceal or two_hand

            if wt.touched_cashier and outside_far and not in_hidden:
                wt.reset_to_bos(just_returned_own=False)
                return _step_out("BOS", cashier_reset=True)

            # 2) Hidden entry check (bag box, waist / side-bag band, coat, two hands at the waist)
            if self._hidden_step(wt, now, in_hidden, hidden_needed):
                return self._fire_or_silence(wt, now, cooldown_sec)

            if not in_hidden and wt.disardan_start_ts > 0.0 and (now - wt.disardan_start_ts) >= DISARDAN_MAX_SEC:
                wt.reset_to_bos(just_returned_own=False)
                return _step_out("BOS")

            # Still openly carrying in hand ("Elinde") -> silent!
            return _step_out("DISARDAN")

        wt.reset_to_bos(just_returned_own=False)
        return _step_out("BOS")

    def mark_external_source(self, side: str, now: float) -> None:
        """Reclassify an own-origin hand as carrying once a store item is seen in it."""
        track = self.left if side == "L" else self.right
        if track.state != "KENDINDEN":
            return
        self._enter_disardan(track, now, origin_own=True)
        track.took_store_item = True
        track.bag_checked = True
        self.source = "DISARDAN"
        self.last_zone_label = "DISARDAN"

    def update(
        self,
        now: float,
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        bbox: Tuple[int, int, int, int],
        shelf_polys: Sequence[np.ndarray] = (),
        cashier_polys: Sequence[np.ndarray] = (),
        cooldown_sec: float = 20.0,
        outside_min_sec: float = 0.35,
        bag_box: Optional[Tuple[int, int, int, int]] = None,
        sensitivity: float = 0.65,
    ) -> Dict[str, Any]:
        """Step left & right wrists independently and return consolidated episode output."""
        geom = compute_body_geometry(kps, confs, bbox)
        bag_r = self._current_shifted_bag(geom, kps, confs, explicit_bag_box=bag_box)
        crop_center = (int(round(geom.center_xy[0])), int(round(geom.center_xy[1])))
        need = hidden_frames_needed(sensitivity)
        reach_tw = reach_far_tw_for(sensitivity)
        body_moving = self._body_moving(now, geom, kps, confs)
        head_pts = [p for p in (_kp_valid(kps, confs, i, 0.30) for i in KP_HEAD) if p is not None]
        # A vanished wrist only means "inside the bag" when the rest of the body is clearly seen.
        torso_vis = 0
        if confs is not None:
            torso_vis = sum(
                1 for i in (KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP, KP_R_HIP) if len(confs) > i and float(confs[i]) >= 0.5
            )

        wrist_specs = (
            ("L", self.left, KP_L_WRIST, KP_L_ELBOW, KP_L_SHOULDER),
            ("R", self.right, KP_R_WRIST, KP_R_ELBOW, KP_R_SHOULDER),
        )
        valid_pts = {side: _kp_valid(kps, confs, wi, KP_MIN_CONF) for side, _wt, wi, _ei, _si in wrist_specs}

        outputs: List[Tuple[str, Dict[str, Any]]] = []
        for side, wt, wi, ei, si in wrist_specs:
            wpt = valid_pts[side]
            if wpt is None:
                # Confidence < 0.22: never reset an episode. A carrying wrist that vanishes right at the
                # bag / waist / coat is most likely inside it (occluded), so it counts as hidden.
                if (
                    wt.state == "DISARDAN"
                    and torso_vis >= 3
                    and wt.prev_xy is not None
                    and 0.0 <= (now - wt.prev_ts) <= OCCLUDED_HIDE_MAX_SEC
                    and _near_conceal_zone(wt.prev_xy, geom, bag_r)
                ):
                    if self._hidden_step(wt, now, True, need):
                        outputs.append((side, self._fire_or_silence(wt, now, cooldown_sec)))
                continue
            other = valid_pts["R" if side == "L" else "L"]
            out_w = self._step_wrist(
                wt=wt,
                wrist=wpt,
                elbow=_kp_valid(kps, confs, ei, KP_MIN_CONF),
                shoulder=_kp_valid(kps, confs, si, KP_MIN_CONF),
                now=now,
                geom=geom,
                bag_r=bag_r,
                shelf_polys=shelf_polys,
                cashier_polys=cashier_polys,
                cooldown_sec=cooldown_sec,
                grasp_min_sec=outside_min_sec,
                other_wrist=other,
                hidden_needed=need,
                reach_far_tw=reach_tw,
                head_pts=head_pts,
                body_moving=body_moving,
            )
            outputs.append((side, out_w))

        # Item handover: a carrying hand meets the other hand for 2 frames -> both carry the item.
        lpt, rpt = valid_pts["L"], valid_pts["R"]
        if lpt is not None and rpt is not None:
            close = math.hypot(lpt[0] - rpt[0], lpt[1] - rpt[1]) <= HANDOVER_TW * geom.torso_w
            for src, dst in ((self.left, self.right), (self.right, self.left)):
                if src.state == "DISARDAN" and dst.state in ("BOS", "KENDINDEN"):
                    if close:
                        dst.handover_frames += 1
                        if dst.handover_frames >= 2:
                            self._enter_disardan(dst, now, origin_own=src.origin_own)
                            dst.took_store_item = src.took_store_item
                            dst.bag_checked = True
                    else:
                        dst.handover_frames = 0

        if not outputs:
            return {
                "state": self.last_zone_label,
                "zone": self.last_zone_label,
                "source": self.source,
                "display_label": self._label_for_state(self.last_zone_label),
                "needs_bag_check": False,
                "needs_candidate_check": False,
                "needs_item_check": False,
                "bag_crop_center": crop_center,
                "candidate_wrist_xy": crop_center,
                "item_crop_center": crop_center,
                "active_item_side": "",
                "active_bag_side": "",
                "active_origin_own": False,
                "external_carry": self.has_external_carry(),
                "alert": False,
                "cashier_reset": False,
                "own_returned": False,
                "reason": "",
            }

        any_alert = any(o["alert"] for _, o in outputs)
        any_cashier = any(o["cashier_reset"] for _, o in outputs)
        any_own_returned = any(o.get("own_returned", False) for _, o in outputs)
        bag_req = next(((s, o) for s, o in outputs if o["needs_bag_check"]), None)
        item_req = next(((s, o) for s, o in outputs if o.get("needs_item_check", False)), None)

        # Priority summary state for screen label: GIZLI > DISARDAN ("Elinde") > KENDINDEN ("Kendi esyasi") > BOS
        if any_alert:
            dom_state = "GIZLI"
        elif self.left.state == "DISARDAN" or self.right.state == "DISARDAN":
            dom_state = "DISARDAN"
        elif self.left.state == "KENDINDEN" or self.right.state == "KENDINDEN":
            dom_state = "KENDINDEN"
        else:
            dom_state = "BOS"

        self.last_zone_label = dom_state
        self.source = dom_state if dom_state in ("KENDINDEN", "DISARDAN") else ""
        self.outside_duration = max(self.left.grasp_dwell, self.right.grasp_dwell)

        # Release episode bag box once neither wrist is in DISARDAN
        if self.left.state != "DISARDAN" and self.right.state != "DISARDAN" and not any_alert:
            self.candidate_bag_box = None
            self._bag_anchor_ref = None
            self.candidate_checked = False
            self.candidate_check_attempts = 0
            self.last_candidate_check_ts = -1e9

        active_bag_side = bag_req[0] if bag_req is not None else ""
        retry_due = False
        if bag_req is None and self.candidate_bag_box is None and 0 < self.candidate_check_attempts < 3:
            retry_options = []
            for side, wrist_track in (("L", self.left), ("R", self.right)):
                if wrist_track.state != "DISARDAN" or wrist_track.prev_xy is None:
                    continue
                wx, wy = wrist_track.prev_xy
                distance = _dist_to_rect(wx, wy, geom.pocket_rect)
                if distance <= max(32.0, 0.9 * geom.torso_w):
                    retry_options.append((distance, side))
            if retry_options and (now - self.last_candidate_check_ts) >= 0.65:
                active_bag_side = min(retry_options)[1]
                retry_due = True

        needs_bag = ((bag_req is not None) and (not self.candidate_checked)) or retry_due
        active_wrist = self.left if active_bag_side == "L" else self.right
        candidate_wrist = active_wrist.prev_xy if active_bag_side else None
        item_side = item_req[0] if item_req is not None else ""
        item_wrist = self.left if item_side == "L" else self.right

        return {
            "state": dom_state,
            "zone": dom_state,
            "source": self.source,
            "display_label": self._label_for_state(dom_state),
            "needs_bag_check": needs_bag,
            "needs_candidate_check": needs_bag,
            "needs_item_check": item_req is not None,
            "bag_crop_center": candidate_wrist or crop_center,
            "candidate_wrist_xy": candidate_wrist or crop_center,
            "active_bag_side": active_bag_side,
            "active_item_side": item_side,
            "active_origin_own": bool(active_wrist.origin_own) if active_bag_side else False,
            "external_carry": self.has_external_carry(),
            "item_crop_center": item_wrist.prev_xy if item_side and item_wrist.prev_xy else crop_center,
            "alert": any_alert,
            "cashier_reset": any_cashier,
            "own_returned": any_own_returned,
            "reason": ALERT_MESSAGE if any_alert else "",
        }

    def own_item_episode(self) -> bool:
        """Hand left the person's own pocket and has not taken a store item."""
        wrists = (self.left, self.right)
        if any(w.took_store_item for w in wrists):
            return False
        return any(w.state == "KENDINDEN" or (w.state == "DISARDAN" and w.origin_own) for w in wrists)

    def has_external_carry(self) -> bool:
        """A wrist carries an item it grasped outside the body without starting at its own pocket/bag."""
        return any(t.state == "DISARDAN" and not t.origin_own for t in (self.left, self.right))

    @staticmethod
    def _label_for_state(st: str) -> str:
        if st == "GIZLI":
            return ALERT_MESSAGE
        if st == "DISARDAN":
            return "Elinde"
        if st == "KENDINDEN":
            return "Kendi esyasi"
        return "Normal"


def should_use_pose_rule(
    bbox: Tuple[int, int, int, int],
    fw: int,
    fh: int,
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    wrist_conf_thr: float = KP_MIN_CONF,
    min_box_area_ratio: float = 0.18,
) -> bool:
    """Rule 1 gate: run body_intake_rule ONLY if wrist conf > 0.22 AND person box > 18% of frame."""
    x1, y1, x2, y2 = bbox
    area_ratio = (max(0, x2 - x1) * max(0, y2 - y1)) / float(max(1, fw * fh))
    if area_ratio <= min_box_area_ratio:
        return False
    if kps is None or confs is None or len(confs) <= KP_R_WRIST:
        return False
    lw_ok = _kp_valid(kps, confs, KP_L_WRIST, wrist_conf_thr) is not None
    rw_ok = _kp_valid(kps, confs, KP_R_WRIST, wrist_conf_thr) is not None
    return lw_ok or rw_ok


def expand_box_2x(bbox: Tuple[int, int, int, int], fw: int, fh: int) -> Tuple[int, int, int, int]:
    """Rule 2 crop: expand person bounding box by 2x around its center, clamped to frame."""
    x1, y1, x2, y2 = bbox
    bw = max(8, x2 - x1)
    bh = max(8, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    ex1 = max(0, int(round(cx - bw)))
    ey1 = max(0, int(round(cy - bh)))
    ex2 = min(fw, int(round(cx + bw)))
    ey2 = min(fh, int(round(cy + bh)))
    return (ex1, ey1, ex2, ey2)


@dataclass
class ShopCropRuleState:
    """Rule 2 state: 2 consecutive recall-favoring shoplifting samples on 2x expanded crop.

    Single frame is not enough; normal class dominance suppresses the streak.
    """

    streak: int = 0
    last_score: float = 0.0
    alerted: bool = False

    def reset(self) -> None:
        self.streak = 0
        self.last_score = 0.0

    def update(
        self,
        shop_score: float,
        normal_score: float,
        threshold: float = 0.22,
        required_consecutive: int = 2,
    ) -> bool:
        self.last_score = float(shop_score)
        # Normal class suppresses if it dominates the shoplifting/suspicious score
        if shop_score >= threshold and normal_score <= shop_score:
            self.streak += 1
        else:
            self.streak = 0
        if self.streak >= required_consecutive:
            self.streak = 0
            return True
        return False
