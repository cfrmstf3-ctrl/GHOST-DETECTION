"""Object-Trajectory Semi-Automatic Alarm Rule (Ghost Detection v2.1.0).

Core principle:
  The app NEVER accuses anyone of theft. It tracks the PATH OF THE OBJECT (with each
  wrist acting as proxy) independently for the left and right wrists, and only emits:
    "Urun bedene alindi. Cikista kontrol edin."
  when an item acquired OUTSIDE the body enters a bag or concealed body zone.

Per-wrist 4-state machine:
  - BOS:       Hand is not carrying an item yet.
  - KENDINDEN: Episode started inside own body/pocket/own bag, then exited outside.
               Returning to own pocket/body/bag OR placing outside -> silent, back to BOS
               (never locks the track; does not consume the 20s alert cooldown).
  - DISARDAN:  Hand completed a slow outside grasp (>= 0.35s, speed < 1.2 * torso_w / s,
               distance >= 0.35 * torso_w outside body/bag, or inside drawn shelf polygon)
               and the episode is NOT KENDINDEN. Triggers ONE 160px shoulder-hip bag/phone check.
               Leaving in user-drawn cashier polygon -> silent, back to BOS.
               Carrying openly in hand -> silent ("Elinde").
  - GIZLI:     From DISARDAN, wrist enters bag box OR concealed body (pocket band at hips/waist
               out to +25% torso_w, or inside coat below chest to hip with elbow angle < 110 deg)
               in >= 4 of the last 6 frames -> advisory alert. A direct, detected-bag insertion
               can also alert when the wrist enters the bag in >= 2 of 3 frames after approach.
               Straight arm brushing thigh or open chest-level wrist with far elbow is NOT GIZLI.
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
    """Compute torso, coat interior, and hip/waist pocket band (+25% torso_w outward) from pose."""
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
    # Pocket band: both sides of hips & waist level, extending 25% of torso_w outward
    pocket_rect = (
        cx_min - 0.25 * torso_w,
        bot_y - 0.35 * torso_h,
        cx_max + 0.25 * torso_w,
        bot_y + 0.35 * torso_h,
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


def _is_secret_body_entry(
    wrist: Tuple[float, float],
    elbow: Optional[Tuple[float, float]],
    shoulder: Optional[Tuple[float, float]],
    geom: BodyGeometry,
) -> bool:
    """True only for concealed body insertion (inside coat with closed elbow < 110 deg, or pocket/waist band).

    Rejects:
      - Straight arm touching thigh (elbow >= 140 deg).
      - Open chest-level wrist with elbow held away from body.
    """
    wx, wy = wrist
    ang = elbow_angle_deg(shoulder, elbow, wrist)

    # Open chest-level carry veto: wrist near chest while elbow is held away from torso
    if wy < geom.top_y + 0.32 * geom.torso_h and elbow is not None:
        if _dist_to_rect(elbow[0], elbow[1], geom.torso_rect) > 0.30 * geom.torso_w:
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

    # Slow outside grasp tracking (BOS -> DISARDAN)
    grasp_start_ts: float = -1.0
    grasp_dwell: float = 0.0
    last_outside_wrist: Optional[Tuple[int, int]] = None

    # DISARDAN -> GIZLI tracking
    inside_window: Deque[int] = field(default_factory=lambda: collections.deque(maxlen=6))
    bag_checked: bool = False
    touched_cashier: bool = False
    disardan_start_ts: float = -1.0

    # Direct hand-to-bag insertion, independent of shelf/grasp classification.
    bag_approach_ts: float = -1.0
    bag_entry_window: Deque[int] = field(default_factory=lambda: collections.deque(maxlen=3))
    bag_prev_distance: Optional[float] = None
    was_in_body_zone: bool = False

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
        self.bag_checked = False
        self.touched_cashier = False
        self.disardan_start_ts = -1.0
        self.bag_approach_ts = -1.0
        self.bag_entry_window.clear()
        self.bag_prev_distance = None
        self.was_in_body_zone = False


@dataclass
class BodyIntakeState:
    """Per-person state tracking left & right wrists independently along object trajectories."""

    left: _WristTrack = field(default_factory=lambda: _WristTrack(side="L"))
    right: _WristTrack = field(default_factory=lambda: _WristTrack(side="R"))

    # Bag box, searched on body-zone entry or grasp and retained during direct insertion.
    candidate_bag_box: Optional[Tuple[int, int, int, int]] = None
    candidate_bag_hold_frames: int = 0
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

    def reset_episode(self, keep_source_beden: bool = False) -> None:
        self.left.reset_to_bos(just_returned_own=False)
        self.right.reset_to_bos(just_returned_own=False)
        self.candidate_bag_box = None
        self.candidate_bag_hold_frames = 0
        self._bag_anchor_ref = None
        self.candidate_checked = False
        self.candidate_check_attempts = 0
        self.last_candidate_check_ts = -1e9
        self.candidate_phone_found = False
        self.source = ""
        self.outside_duration = 0.0
        self.last_zone_label = "BOS"

    def suppress_phone(self, now: float, duration: float = 4.0) -> None:
        """Silence the current episode when a candidate crop identifies a phone."""
        self.candidate_phone_found = True
        self.phone_suppress_until = max(self.phone_suppress_until, float(now) + float(duration))
        self.reset_episode()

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
        self.candidate_bag_hold_frames = 24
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
    ) -> Dict[str, Any]:
        wx, wy = wrist
        has_shelf = len(shelf_polys) > 0
        has_cashier = len(cashier_polys) > 0

        # Wrist speed in px/s (walking swing >= 1.2 * torso_w / s is NOT a grasp)
        speed_px_s = 0.0
        if wt.prev_xy is not None and wt.prev_ts > 0.0:
            dt = now - wt.prev_ts
            if dt > 1e-4:
                speed_px_s = math.hypot(wx - wt.prev_xy[0], wy - wt.prev_xy[1]) / dt
        wt.prev_xy = wrist
        wt.prev_ts = now
        is_slow = speed_px_s < (1.2 * geom.torso_w)

        in_bag = (bag_r is not None) and _pt_in_rect(wx, wy, bag_r)
        in_secret_body = _is_secret_body_entry(wrist, elbow, shoulder, geom)
        in_own = _is_own_body_origin(wrist, elbow, shoulder, geom, bag_r)
        in_hidden = in_bag or in_secret_body
        in_cashier = has_cashier and _pt_in_polys(wx, wy, cashier_polys)
        in_shelf = has_shelf and _pt_in_polys(wx, wy, shelf_polys)

        d_torso = _dist_to_rect(wx, wy, geom.torso_rect)
        d_bag = _dist_to_rect(wx, wy, bag_r) if bag_r is not None else 1e9
        d_min = min(d_torso, d_bag)
        outside_far = (not in_own) and (not in_bag) and (d_min >= 0.35 * geom.torso_w)
        entered_body = in_own and not wt.was_in_body_zone
        wt.was_in_body_zone = in_own

        # ---- STATE 1: KENDINDEN ("senden cikti" -> silent return or drop -> BOS) ----
        if wt.state == "KENDINDEN":
            if in_own:
                # "Senden cikti, sana girdi" -> episode finishes cleanly, back to BOS!
                wt.reset_to_bos(just_returned_own=True)
                return {"state": "BOS", "needs_bag_check": False, "alert": False, "cashier_reset": False, "own_returned": True}

            # A hand that began at the body may then reach a shelf, fridge, or display and take a store item.
            # Trigger an item/object check once the hand slows outside body (even when no shelf polygon is drawn).
            if (in_shelf or not has_shelf) and outside_far and is_slow:
                if wt.kendinden_shelf_start_ts < 0.0:
                    wt.kendinden_shelf_start_ts = now
                needs_item_check = (
                    (now - wt.kendinden_shelf_start_ts) >= grasp_min_sec
                    and not wt.kendinden_shelf_item_checked
                )
                if needs_item_check:
                    wt.kendinden_shelf_item_checked = True
                    return {
                        "state": "KENDINDEN",
                        "needs_bag_check": False,
                        "needs_item_check": True,
                        "alert": False,
                        "cashier_reset": False,
                    }
            else:
                wt.kendinden_shelf_start_ts = -1.0
                wt.kendinden_shelf_item_checked = False

            # Placing own item outside and separating from drop spot -> back to BOS!
            if outside_far and is_slow:
                if wt.kendinden_drop_start_ts < 0.0:
                    wt.kendinden_drop_start_ts = now
                    wt.kendinden_drop_xy = wrist
                elif (now - wt.kendinden_drop_start_ts) >= 0.35:
                    wt.kendinden_drop_xy = wrist
            elif wt.kendinden_drop_xy is not None and outside_far:
                if math.hypot(wx - wt.kendinden_drop_xy[0], wy - wt.kendinden_drop_xy[1]) >= 0.35 * geom.torso_w:
                    wt.reset_to_bos(just_returned_own=False)
                    return {"state": "BOS", "needs_bag_check": False, "alert": False, "cashier_reset": False}

            # Expire very long stale KENDINDEN episode if hand stayed far away > 4s
            if wt.kendinden_start_ts > 0.0 and (now - wt.kendinden_start_ts) >= 4.0:
                wt.reset_to_bos(just_returned_own=False)
                return {"state": "BOS", "needs_bag_check": False, "alert": False, "cashier_reset": False}

            # While KENDINDEN is active, outside motion NEVER becomes DISARDAN
            return {"state": "KENDINDEN", "needs_bag_check": False, "alert": False, "cashier_reset": False}

        # ---- STATE 2: BOS (empty hand) ----
        if wt.state == "BOS":
            # A direct insertion can happen too quickly to satisfy the slow-grasp rule.
            # Start a short approach window from either a visible bag approach or a
            # hand entering the body zone; the detector may discover the bag on that frame.
            if bag_r is not None and not in_bag and not wt.in_own_ready:
                prev_distance = wt.bag_prev_distance
                approaching = (
                    d_bag <= max(32.0, 0.85 * geom.torso_w)
                    and (
                        (prev_distance is None and d_bag <= 0.50 * geom.torso_w)
                        or (prev_distance is not None and d_bag < prev_distance - 0.04 * geom.torso_w)
                    )
                )
                if approaching and wt.bag_approach_ts < 0.0:
                    wt.bag_approach_ts = now
            wt.bag_prev_distance = d_bag if bag_r is not None else None

            if wt.bag_approach_ts >= 0.0:
                if now - wt.bag_approach_ts > 1.5:
                    wt.bag_approach_ts = -1.0
                    wt.bag_entry_window.clear()
                elif bag_r is not None:
                    wt.bag_entry_window.append(1 if in_bag else 0)
                    if sum(wt.bag_entry_window) >= 2:
                        cooldown_ok = (now - self.last_alert_ts) >= cooldown_sec
                        phone_ok = now >= self.phone_suppress_until
                        if cooldown_ok and phone_ok:
                            self.last_alert_ts = now
                            wt.reset_to_bos(just_returned_own=False)
                            self.candidate_bag_box = None
                            self.candidate_bag_hold_frames = 0
                            self._bag_anchor_ref = None
                            self.candidate_checked = False
                            return {"state": "GIZLI", "needs_bag_check": False, "alert": True, "cashier_reset": False}
                        wt.reset_to_bos(just_returned_own=False)
                        return {"state": "BOS", "needs_bag_check": False, "alert": False, "cashier_reset": False}

            needs_bag_probe = entered_body and not in_bag and not wt.in_own_ready and not wt.just_returned_own
            if in_own:
                wt.grasp_start_ts = -1.0
                wt.grasp_dwell = 0.0
                if not wt.just_returned_own and wt.bag_approach_ts < 0.0:
                    wt.in_own_frames += 1
                    # Require >= 2 consecutive own-zone frames (or inside bag) so brief arm grazing before reaching a fridge never blocks detection
                    if in_bag or wt.in_own_frames >= 2:
                        wt.in_own_ready = True
                return {
                    "state": "BOS",
                    "needs_bag_check": False,
                    "needs_bag_probe": needs_bag_probe,
                    "alert": False,
                    "cashier_reset": False,
                }
            wt.in_own_frames = 0

            # Hand is NOT inside own zone now:
            if wt.just_returned_own and outside_far:
                # Empty hand exiting pocket/body after returning own item -> fresh BOS!
                wt.just_returned_own = False
                wt.in_own_ready = False

            if wt.in_own_ready and outside_far:
                # Hand started inside own body/pocket/bag and moved outside -> KENDINDEN!
                wt.state = "KENDINDEN"
                wt.in_own_ready = False
                wt.kendinden_start_ts = now
                wt.kendinden_drop_start_ts = -1.0
                wt.kendinden_drop_xy = None
                wt.grasp_start_ts = -1.0
                wt.grasp_dwell = 0.0
                return {"state": "KENDINDEN", "needs_bag_check": False, "alert": False, "cashier_reset": False}

            # Check slow outside grasp -> DISARDAN
            # If shelf polygon is drawn, slow wrist inside shelf polygon is sufficient & strong source;
            # otherwise any outside point >= 0.35 * torso_w away from body & own bag qualifies.
            source_ok = (in_shelf and not in_own and not in_bag) if has_shelf else outside_far
            if source_ok and is_slow and not wt.in_own_ready:
                if wt.grasp_start_ts < 0.0:
                    wt.grasp_start_ts = now
                    wt.grasp_dwell = 0.0
                else:
                    wt.grasp_dwell = max(0.0, now - wt.grasp_start_ts)
                wt.last_outside_wrist = (int(round(wx)), int(round(wy)))
                if wt.grasp_dwell >= grasp_min_sec:
                    wt.state = "DISARDAN"
                    wt.disardan_start_ts = now
                    wt.inside_window.clear()
                    wt.touched_cashier = False
                    needs_bag = not wt.bag_checked
                    wt.bag_checked = True
                    return {"state": "DISARDAN", "needs_bag_check": needs_bag, "alert": False, "cashier_reset": False}
            else:
                # Fast walking swing or left source before 0.35s -> reset grasp timer!
                wt.grasp_start_ts = -1.0
                wt.grasp_dwell = 0.0

            return {"state": "BOS", "needs_bag_check": False, "alert": False, "cashier_reset": False}

        # ---- STATE 3: DISARDAN (carrying external item; label "Elinde") ----
        if wt.state == "DISARDAN":
            # 1) Cashier drop: wrist visits user-drawn cashier polygon, then leaves cashier away from body -> BOS
            if in_cashier:
                wt.touched_cashier = True
                wt.inside_window.append(0)
                return {"state": "DISARDAN", "needs_bag_check": False, "alert": False, "cashier_reset": False}

            if wt.touched_cashier and outside_far and not in_hidden:
                wt.reset_to_bos(just_returned_own=False)
                return {"state": "BOS", "needs_bag_check": False, "alert": False, "cashier_reset": True}

            # 2) Hidden entry check (bag box OR secret body zone) -> 4 of last 6 frames
            wt.inside_window.append(1 if in_hidden else 0)
            if len(wt.inside_window) >= 4 and sum(wt.inside_window) >= 4:
                cooldown_ok = (now - self.last_alert_ts) >= cooldown_sec
                phone_ok = now >= self.phone_suppress_until
                if cooldown_ok and phone_ok:
                    self.last_alert_ts = now
                    wt.reset_to_bos(just_returned_own=False)
                    # Clear episode bag box once alert fires so next episode re-checks cleanly
                    self.candidate_bag_box = None
                    self.candidate_bag_hold_frames = 0
                    self._bag_anchor_ref = None
                    self.candidate_checked = False
                    return {"state": "GIZLI", "needs_bag_check": False, "alert": True, "cashier_reset": False}
                # Under 20s cooldown or phone suppression: silent reset to BOS
                wt.reset_to_bos(just_returned_own=False)
                return {"state": "BOS", "needs_bag_check": False, "alert": False, "cashier_reset": False}

            # Still openly carrying in hand ("Elinde") -> silent!
            return {"state": "DISARDAN", "needs_bag_check": False, "alert": False, "cashier_reset": False}

        wt.reset_to_bos(just_returned_own=False)
        return {"state": "BOS", "needs_bag_check": False, "alert": False, "cashier_reset": False}

    def mark_external_source(self, side: str, now: float) -> None:
        """Reclassify an own-origin hand as carrying only after an item is seen at a shelf."""
        track = self.left if side == "L" else self.right
        if track.state != "KENDINDEN":
            return
        track.state = "DISARDAN"
        track.disardan_start_ts = float(now)
        track.inside_window.clear()
        track.touched_cashier = False
        track.in_own_ready = False
        track.kendinden_shelf_start_ts = -1.0
        track.kendinden_shelf_item_checked = False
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
    ) -> Dict[str, Any]:
        """Step left & right wrists independently and return consolidated episode output."""
        geom = compute_body_geometry(kps, confs, bbox)
        bag_r = self._current_shifted_bag(geom, kps, confs, explicit_bag_box=bag_box)
        crop_center = (int(round(geom.center_xy[0])), int(round(geom.center_xy[1])))

        outputs: List[Tuple[str, Dict[str, Any]]] = []
        wrist_specs = (
            ("L", self.left, KP_L_WRIST, KP_L_ELBOW, KP_L_SHOULDER),
            ("R", self.right, KP_R_WRIST, KP_R_ELBOW, KP_R_SHOULDER),
        )
        for side, wt, wi, ei, si in wrist_specs:
            wpt = _kp_valid(kps, confs, wi, KP_MIN_CONF)
            if wpt is None:
                # Confidence < 0.22: ignore this frame for this wrist, DO NOT reset episode!
                continue
            ept = _kp_valid(kps, confs, ei, KP_MIN_CONF)
            spt = _kp_valid(kps, confs, si, KP_MIN_CONF)
            out_w = self._step_wrist(
                wt=wt,
                wrist=wpt,
                elbow=ept,
                shoulder=spt,
                now=now,
                geom=geom,
                bag_r=bag_r,
                shelf_polys=shelf_polys,
                cashier_polys=cashier_polys,
                cooldown_sec=cooldown_sec,
                grasp_min_sec=outside_min_sec,
            )
            outputs.append((side, out_w))

        if not outputs:
            return {
                "state": self.last_zone_label,
                "zone": self.last_zone_label,
                "source": self.source,
                "display_label": self._label_for_state(self.last_zone_label),
                "needs_bag_check": False,
                "needs_candidate_check": False,
                "needs_bag_probe": False,
                "bag_probe_side": "",
                "bag_probe_wrist_xy": None,
                "needs_item_check": False,
                "bag_crop_center": crop_center,
                "candidate_wrist_xy": crop_center,
                "active_item_side": "",
                "active_bag_side": "",
                "alert": False,
                "cashier_reset": False,
                "reason": "",
            }

        any_alert = any(o["alert"] for _, o in outputs)
        any_cashier = any(o["cashier_reset"] for _, o in outputs)
        any_own_returned = any(o.get("own_returned", False) for _, o in outputs)
        bag_req = next(((s, o) for s, o in outputs if o["needs_bag_check"]), None)
        probe_req = next(((s, o) for s, o in outputs if o.get("needs_bag_probe", False)), None)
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
        direct_bag_pending = any(w.bag_approach_ts >= 0.0 for w in (self.left, self.right))
        if (
            self.left.state != "DISARDAN"
            and self.right.state != "DISARDAN"
            and not any_alert
            and not direct_bag_pending
        ):
            if self.candidate_bag_box is not None and self.candidate_bag_hold_frames > 0:
                self.candidate_bag_hold_frames -= 1
            else:
                self.candidate_bag_box = None
                self.candidate_bag_hold_frames = 0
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
        probe_wrist = (self.left if probe_req[0] == "L" else self.right).prev_xy if probe_req else None
        item_side = item_req[0] if item_req is not None else ""
        item_wrist = self.left if item_side == "L" else self.right

        return {
            "state": dom_state,
            "zone": dom_state,
            "source": self.source,
            "display_label": self._label_for_state(dom_state),
            "needs_bag_check": needs_bag,
            "needs_candidate_check": needs_bag,
            "needs_bag_probe": probe_req is not None,
            "bag_probe_side": probe_req[0] if probe_req is not None else "",
            "bag_probe_wrist_xy": probe_wrist,
            "needs_item_check": item_req is not None,
            "bag_crop_center": candidate_wrist or crop_center,
            "candidate_wrist_xy": candidate_wrist or crop_center,
            "active_bag_side": active_bag_side,
            "active_item_side": item_side,
            "item_crop_center": item_wrist.prev_xy if item_side and item_wrist.prev_xy else crop_center,
            "alert": any_alert,
            "cashier_reset": any_cashier,
            "own_returned": any_own_returned,
            "reason": ALERT_MESSAGE if any_alert else "",
        }

    def mark_direct_bag_probe(self, side: str) -> None:
        """Remember that a just-entered body zone was confirmed to contain a bag."""
        track = self.left if side == "L" else self.right
        if track.state == "BOS":
            track.bag_approach_ts = track.prev_ts
            track.bag_entry_window.clear()
            track.in_own_ready = False
            track.in_own_frames = 0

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
