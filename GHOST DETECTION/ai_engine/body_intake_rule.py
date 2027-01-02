"""Object-Trajectory Semi-Automatic Alarm Rule (Ghost Detection v2.1.0).

Core principle:
  The app NEVER accuses anyone of theft. It tracks the PATH OF THE OBJECT (with each
  wrist acting as proxy) independently for the left and right wrists, and only emits:
    "Urun gizlenmis olabilir. Videoyu izleyin."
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

# A suspicion and what to do about it, no verdict: whether something was stolen is for people to decide.
ALERT_MESSAGE = "Urun gizlenmis olabilir. Videoyu izleyin."

from own_item_shield import (
    BodyGeometry,
    KP_L_EAR,
    KP_L_ELBOW,
    KP_L_EYE,
    KP_L_HIP,
    KP_L_SHOULDER,
    KP_L_WRIST,
    KP_MIN_CONF,
    KP_NOSE,
    KP_R_EAR,
    KP_R_ELBOW,
    KP_R_EYE,
    KP_R_HIP,
    KP_R_SHOULDER,
    KP_R_WRIST,
    OWN_SHIELD_RETURN_COOLOFF_SEC,
    OWN_SHIELD_VISUAL_COS_THR,
    OWN_SHIELD_WINDOW_SEC,
    OwnItemShield,
    _ShieldHandMem,
    _classify_personal_zone,
    _dist_to_rect,
    _hist_cosine,
    _in_chest_viewing_zone,
    _is_hanging_idle_arm,
    _kp_valid,
    _pt_in_polys,
    _pt_in_rect,
    _wrist_hsv_hist,
    compute_body_geometry,
    elbow_angle_deg,
    hand_point,
    norm_torso_dist,
    norm_torso_speed,
    perspective_torso_height,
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
    """True if wrist is currently inside own bag, pocket band, or coat/torso.

    Allows up to 162 deg elbow angle inside pocket_rect (reaching down into a pants/jeans
    pocket naturally holds the arm at 135-160 deg) while keeping straight walking arms (>= 162 deg)
    and _is_secret_body_entry (< 135 deg) unaffected.
    """
    wx, wy = wrist
    if bag_r is not None and _pt_in_rect(wx, wy, bag_r):
        return True
    if _is_secret_body_entry(wrist, elbow, shoulder, geom):
        return True
    ang = elbow_angle_deg(shoulder, elbow, wrist)
    if _pt_in_rect(wx, wy, geom.pocket_rect) and (ang is None or ang < 162.0):
        return True
    if _pt_in_rect(wx, wy, geom.coat_rect) and (ang is None or ang < 130.0):
        return True
    return False


@dataclass
class _WristTrack:
    side: str = "L"  # "L" | "R"
    state: str = "BOS"  # "BOS" | "KENDINDEN" | "DISARDAN" | "GIZLI"
    prev_xy: Optional[Tuple[float, float]] = None
    prev_ts: float = -1.0

    # Own-item origin tracking (non-sticky: clears cleanly when episode ends!)
    in_own_ready: bool = False
    in_own_frames: int = 0
    in_own_origin_xy: Optional[Tuple[float, float]] = None
    just_returned_own: bool = False
    kendinden_start_ts: float = -1.0
    kendinden_drop_start_ts: float = -1.0
    kendinden_drop_xy: Optional[Tuple[float, float]] = None
    kendinden_shelf_start_ts: float = -1.0
    kendinden_shelf_item_checked: bool = False

    # Slow/fast outside grasp tracking (BOS -> DISARDAN / fast snatch -> GIZLI)
    grasp_start_ts: float = -1.0
    grasp_dwell: float = 0.0
    last_outside_wrist: Optional[Tuple[int, int]] = None
    last_outside_source_ts: float = -1e9
    last_outside_source_xy: Optional[Tuple[float, float]] = None
    cashier_clear_until: float = -1e9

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
        self.in_own_origin_xy = None
        self.just_returned_own = just_returned_own
        self.kendinden_start_ts = -1.0
        self.kendinden_drop_start_ts = -1.0
        self.kendinden_drop_xy = None
        self.kendinden_shelf_start_ts = -1.0
        self.kendinden_shelf_item_checked = False
        self.grasp_start_ts = -1.0
        self.grasp_dwell = 0.0
        self.last_outside_source_ts = -1e9
        self.last_outside_source_xy = None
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
        head_pts: Sequence[Tuple[float, float]] = (),
    ) -> Dict[str, Any]:
        wx, wy = wrist
        shelf_polys = shelf_polys or ()
        cashier_polys = cashier_polys or ()
        has_shelf = len(shelf_polys) > 0
        has_cashier = len(cashier_polys) > 0

        # Perspective-normalized wrist speed (`torso_heights / second`): consistent for near AND far shoppers!
        speed_px_s = 0.0
        if wt.prev_xy is not None and wt.prev_ts > 0.0:
            dt = now - wt.prev_ts
            if dt > 1e-4:
                speed_px_s = math.hypot(wx - wt.prev_xy[0], wy - wt.prev_xy[1]) / dt
        wt.prev_xy = wrist
        wt.prev_ts = now
        torso_h = max(6.0, float(geom.torso_h))
        speed_th = speed_px_s / torso_h
        is_slow = speed_th < 1.15
        # Accept steady and brisk retail grabs (< 1.9 torso_h/s) while rejecting fast idle arm waves/swings.
        is_grasp_speed = speed_th < 1.90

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

            # A hand that began at the body may later reach a DRAWN shelf/fridge polygon and pick up a store item.
            # NEVER convert KENDINDEN -> DISARDAN just for holding one's own phone/wallet out in front when no shelf polygon is drawn!
            if in_shelf and outside_far and is_slow:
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
                elif (now - wt.kendinden_drop_start_ts) >= 0.45:
                    wt.kendinden_drop_xy = wrist
            elif wt.kendinden_drop_xy is not None and outside_far:
                if math.hypot(wx - wt.kendinden_drop_xy[0], wy - wt.kendinden_drop_xy[1]) >= 0.42 * geom.torso_w:
                    wt.reset_to_bos(just_returned_own=False)
                    return {"state": "BOS", "needs_bag_check": False, "alert": False, "cashier_reset": False}

            # Keep KENDINDEN alive up to 18s (checking own phone/wallet/keys T+3..15s and returning to pocket/belly)
            if wt.kendinden_start_ts > 0.0 and (now - wt.kendinden_start_ts) >= 18.0:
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
                d_bag_n = d_bag / torso_h
                prev_n = (prev_distance / torso_h) if prev_distance is not None else None
                approaching = (
                    d_bag_n <= 0.56
                    and (
                        (prev_n is None and d_bag_n <= 0.34)
                        or (prev_n is not None and d_bag_n < prev_n - 0.025)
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

            # Fast-snatch detection: ONLY when the hand genuinely reached FAR outside (shelf or >= 0.52 * torso_w)
            # within 1.4s and plunged RAPIDLY (speed_th >= 1.25) straight into a pocket (bent elbow < 125 deg) or bag
            # (never fires on casual chest/belly touch or empty arm resting beside the body!).
            ang_now = elbow_angle_deg(shoulder, elbow, wrist)
            in_pocket_strict = _pt_in_rect(wx, wy, geom.pocket_rect) and (ang_now is None or ang_now < 125.0)
            came_from_far_outside = (
                not wt.in_own_ready
                and not wt.just_returned_own
                and now >= wt.cashier_clear_until
                and (0.04 <= (now - wt.last_outside_source_ts) <= 1.40)
                and wt.last_outside_source_xy is not None
                and math.hypot(wx - wt.last_outside_source_xy[0], wy - wt.last_outside_source_xy[1]) >= 0.52 * geom.torso_w
            )
            if (in_bag or in_pocket_strict) and came_from_far_outside and (speed_th >= 1.25 or in_bag):
                cooldown_ok = (now - self.last_alert_ts) >= cooldown_sec
                phone_ok = now >= self.phone_suppress_until
                if cooldown_ok and phone_ok:
                    self.last_alert_ts = now
                    wt.reset_to_bos(just_returned_own=False)
                    self.candidate_bag_box = None
                    self.candidate_bag_hold_frames = 0
                    self._bag_anchor_ref = None
                    self.candidate_checked = False
                    return {"state": "GIZLI", "needs_bag_check": False, "alert": True, "fast_snatch": True, "cashier_reset": False}
                wt.reset_to_bos(just_returned_own=False)
                return {"state": "BOS", "needs_bag_check": False, "alert": False, "cashier_reset": False}

            needs_bag_probe = entered_body and not in_bag and not wt.in_own_ready and not wt.just_returned_own
            if in_own:
                wt.grasp_start_ts = -1.0
                wt.grasp_dwell = 0.0
                if not wt.just_returned_own and wt.bag_approach_ts < 0.0:
                    wt.in_own_frames += 1
                    # Mark own-body origin on the 1st frame inside own pocket/coat/bag so fast pulls at 5 FPS are NEVER missed!
                    wt.in_own_ready = True
                    if wt.in_own_origin_xy is None:
                        wt.in_own_origin_xy = wrist
                return {
                    "state": "BOS",
                    "needs_bag_check": False,
                    "needs_bag_probe": needs_bag_probe,
                    "alert": False,
                    "cashier_reset": False,
                }
            wt.in_own_frames = 0

            # Hand is NOT inside own zone now:
            if wt.just_returned_own and (
                outside_far
                or (
                    wt.in_own_origin_xy is not None
                    and math.hypot(wx - wt.in_own_origin_xy[0], wy - wt.in_own_origin_xy[1]) >= 0.22 * geom.torso_w
                )
            ):
                # Empty hand exiting pocket/body after returning own item -> fresh BOS!
                wt.just_returned_own = False
                wt.in_own_ready = False
                wt.in_own_origin_xy = None

            # Allow BOS -> KENDINDEN both when moving sideways away from torso AND when pulling straight UP
            # out of a pants pocket in front of the chest/belly facing the camera (e.g. phone/wallet check).
            exited_own = outside_far or (
                wt.in_own_origin_xy is not None
                and math.hypot(wx - wt.in_own_origin_xy[0], wy - wt.in_own_origin_xy[1]) >= 0.28 * geom.torso_w
            )
            if wt.in_own_ready and exited_own:
                # Hand started inside own body/pocket/bag and moved outside -> KENDINDEN!
                wt.state = "KENDINDEN"
                wt.in_own_ready = False
                wt.in_own_origin_xy = None
                wt.kendinden_start_ts = now
                wt.kendinden_drop_start_ts = -1.0
                wt.kendinden_drop_xy = None
                wt.grasp_start_ts = -1.0
                wt.grasp_dwell = 0.0
                return {"state": "KENDINDEN", "needs_bag_check": False, "alert": False, "cashier_reset": False}

            # Check outside grasp -> DISARDAN (supports both steady shelf grasps AND fast external snatches!)
            hanging_idle = _is_hanging_idle_arm(wrist, elbow, shoulder, geom)
            near_head_ear = bool(head_pts) and min(norm_torso_dist(wrist, hp, torso_h) for hp in head_pts) <= 0.28
            source_ok = (in_shelf and not in_own and not in_bag) if has_shelf else (outside_far and not hanging_idle and not near_head_ear)
            far_snatch_reach = (in_shelf and not in_own and not in_bag) if has_shelf else (outside_far and d_min >= 0.52 * geom.torso_w and not hanging_idle and not near_head_ear)
            if far_snatch_reach and not wt.in_own_ready and not wt.just_returned_own:
                # Record genuine far outward reach so a rapid plunge into pocket/bag is caught without empty-arm noise
                wt.last_outside_source_ts = now
                wt.last_outside_source_xy = wrist
            if source_ok and is_grasp_speed and not wt.in_own_ready:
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
                wt.cashier_clear_until = now + 2.0
                return {"state": "BOS", "needs_bag_check": False, "alert": False, "cashier_reset": True}

            # 2) Hidden entry check: 2 frames inside hidden zone, OR ultra-fast plunge (>= 1.45) directly into pocket/bag!
            wt.inside_window.append(1 if in_hidden else 0)
            ang_d = elbow_angle_deg(shoulder, elbow, wrist)
            in_pocket_d = _pt_in_rect(wx, wy, geom.pocket_rect) and (ang_d is None or ang_d < 125.0)
            fast_plunge_in = bool((in_bag or in_pocket_d) and speed_th >= 1.45)
            if fast_plunge_in or (len(wt.inside_window) >= 2 and sum(wt.inside_window) >= 2):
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
                    return {"state": "GIZLI", "needs_bag_check": False, "alert": True, "fast_snatch": fast_plunge_in, "cashier_reset": False}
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
        head_pts = [
            p for p in (
                _kp_valid(kps, confs, KP_L_EAR, 0.22),
                _kp_valid(kps, confs, KP_R_EAR, 0.22),
                _kp_valid(kps, confs, KP_NOSE, 0.25),
            ) if p is not None
        ]
        for side, wt, wi, ei, si in wrist_specs:
            wpt = _kp_valid(kps, confs, wi, KP_MIN_CONF)
            if wpt is None:
                # If a carrying hand (DISARDAN) was JUST inside pocket/coat/bag on the prior frame and now vanished
                # (deeply occluded inside pocket/jacket), treat that occlusion as confirmed concealment!
                if (
                    wt.state == "DISARDAN"
                    and len(wt.inside_window) >= 1
                    and wt.inside_window[-1] == 1
                    and wt.prev_ts > 0.0
                    and 0.0 <= (now - wt.prev_ts) <= 0.45
                ):
                    wt.inside_window.append(1)
                    if (now - self.last_alert_ts) >= cooldown_sec and now >= self.phone_suppress_until:
                        self.last_alert_ts = now
                        wt.reset_to_bos(just_returned_own=False)
                        self.candidate_bag_box = None
                        self.candidate_bag_hold_frames = 0
                        self._bag_anchor_ref = None
                        self.candidate_checked = False
                        outputs.append((side, {"state": "GIZLI", "needs_bag_check": False, "alert": True, "fast_snatch": True, "cashier_reset": False}))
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
                head_pts=head_pts,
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
        any_fast_snatch = any(o.get("fast_snatch", False) for _, o in outputs)
        any_cashier = any(o["cashier_reset"] for _, o in outputs)
        any_own_returned = any(o.get("own_returned", False) for _, o in outputs)
        bag_req = next(((s, o) for s, o in outputs if o["needs_bag_check"]), None)
        probe_req = next(((s, o) for s, o in outputs if o.get("needs_bag_probe", False)), None)
        item_req = next(((s, o) for s, o in outputs if o.get("needs_item_check", False)), None)

        # Cross-hand own-item propagation: if one hand actively pulled an own item (KENDINDEN)
        # and passes it to the other hand (not grasping a shelf), protect the receiving hand too.
        if (
            self.left.prev_xy is not None
            and self.right.prev_xy is not None
            and math.hypot(self.left.prev_xy[0] - self.right.prev_xy[0], self.left.prev_xy[1] - self.right.prev_xy[1])
            <= 0.52 * geom.torso_w
        ):
            for src_w, dst_w in ((self.left, self.right), (self.right, self.left)):
                if src_w.state == "KENDINDEN" and dst_w.state == "BOS" and dst_w.grasp_start_ts < 0.0:
                    dst_w.state = "KENDINDEN"
                    dst_w.kendinden_start_ts = src_w.kendinden_start_ts if src_w.kendinden_start_ts > 0.0 else now
                    dst_w.in_own_ready = False
                    dst_w.in_own_origin_xy = None
                    dst_w.grasp_start_ts = -1.0
                    dst_w.grasp_dwell = 0.0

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
                if (distance / max(6.0, float(geom.torso_h))) <= 0.58:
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
            "fast_snatch": any_fast_snatch,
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


# ---------------------------------------------------------------------------
# Insertion moment: the hand is IN the pocket / jacket / bag, not merely near it
# ---------------------------------------------------------------------------
INSERT_DWELL_SEC = 0.40  # the hand must rest inside the zone this long ...
INSERT_REST_RADIUS = 0.45  # ... and wander at most this far meanwhile (torso widths)
INSERT_LOOK_SEC = 0.25  # one look stands for at most this much time
INSERT_CARRY_TTL_SEC = 4.0  # the hand was out in the open at most this long before
INSERT_OUT_MIN_SEC = 0.25
INSERT_HOLD_SEC = 2.5  # how long the event stays open for the video models to agree
INSERT_WAIT_SEC = 8.0  # ... and at most, when their answers are late (3-5 s on a laptop that also runs a game)
INSERT_ANSWERS = 2  # answers that already saw the moment itself: one from each video model
INSERT_RECHECK_SEC = 0.35
# One act, one note and at most one alarm. A hand that goes in sooner than this after a reported one is the other hand or
# the same one settling in the pocket; taking the next item and pocketing it takes longer.
INSERT_GAP_SEC = 3.0
# A weaker cue often comes first, while the hand only approaches. The short video sent with that alert shows the next
# 2 seconds; a hand that goes in later gets its own alert, because that is the picture the owner wants to see.
INSERT_MERGE_SEC = 2.0
INSERT_SHOWN_SEC = 5.0  # ... and a hand that went in this long before an alert is in its video as well
INSERT_MIN_HIP_CONF = 0.35
# Something goes under a sweater or behind a belt with both hands at the belly, in clear view: one lifts the clothes.
TUCK_MAX_ANGLE = 100.0
TUCK_TOP_SHARE = 0.35  # below this part of the way from the shoulders to the hips
HANDS_FREE_SEC = 3.0  # both hands in view and none inside for this long: nothing was put away ...
HANDS_FREE_MIN_SPAN_SEC = 1.5  # ... but somebody has to be watched for a while before that can be said
HANDS_FREE_SHARE = 0.70  # share of the looks that showed both hands
HAND_THERE_SHARE = 0.20  # ... and the share with a hand inside from which on it was really there, not just passing
PHONE_MIN_CONF = 0.25
ITEM_KEEP_CONF = 0.18  # an item already seen in the hand counts as still there down to this score


def phone_in_use(
    box: Sequence[float], kps: Optional[np.ndarray], confs: Optional[np.ndarray], bbox: Tuple[int, int, int, int]
) -> bool:
    """Is this person looking at the phone or talking on it: in their hand, and the forearm does not hang down?

    Carried low, at the side or on its way to a pocket, a phone is an item like any other. Every phone used to silence
    its owner for 4 seconds, also one that merely lay nearby: somebody who pocketed a phone twice was caught or missed
    depending on whether the object model had recognised it."""
    geom = compute_body_geometry(kps, confs, bbox)
    for wi, ei in ((KP_L_WRIST, KP_L_ELBOW), (KP_R_WRIST, KP_R_ELBOW)):
        wrist = _kp_valid(kps, confs, wi, 0.30)
        if wrist is None:
            continue
        elbow = _kp_valid(kps, confs, ei)
        hand = hand_point(wrist, elbow)
        if min(_dist_to_rect(*hand, box), _dist_to_rect(*wrist, box)) > 0.30 * geom.torso_w:
            continue
        if elbow is None:
            held_up = hand[1] <= geom.top_y + 0.55 * geom.torso_h
        else:  # 1 = the forearm hangs straight down, 0 = level
            held_up = (wrist[1] - elbow[1]) / max(1e-6, math.dist(wrist, elbow)) <= 0.35
        if held_up:
            return True
    return False


def before_the_body(
    wrist: Tuple[float, float],
    elbow: Optional[Tuple[float, float]],
    shoulder: Optional[Tuple[float, float]],
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    max_angle: float = 95.0,
    top_share: float = 0.22,
) -> bool:
    """Hand on the chest or belly with the arm folded."""
    ang = elbow_angle_deg(shoulder, elbow, wrist)
    shoulders = [_kp_valid(kps, confs, i, INSERT_MIN_HIP_CONF) for i in (KP_L_SHOULDER, KP_R_SHOULDER)]
    if ang is None or ang >= max_angle or shoulders[0] is None or shoulders[1] is None:
        return False
    hx, hy = hand_point(wrist, elbow)
    x1, x2 = sorted((shoulders[0][0], shoulders[1][0]))
    top = 0.5 * (shoulders[0][1] + shoulders[1][1])
    hips = [h[1] for h in (_kp_valid(kps, confs, i, INSERT_MIN_HIP_CONF) for i in (KP_L_HIP, KP_R_HIP)) if h is not None]
    height = (max(hips) - top) if hips else 1.3 * (x2 - x1)
    pad = 0.08 * (x2 - x1)
    return x1 + pad <= hx <= x2 - pad and top + top_share * height <= hy <= top + 1.05 * height


def in_insert_zone(
    wrist: Tuple[float, float],
    elbow: Optional[Tuple[float, float]],
    shoulder: Optional[Tuple[float, float]],
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    geom: BodyGeometry,
    bag: Optional[Tuple[float, float, float, float]] = None,
) -> bool:
    """Tight version of the hidden zones: a hand passing by, or held up next to the pocket, is not inside."""
    hx, hy = hand_point(wrist, elbow)
    if bag is not None and _pt_in_rect(hx, hy, bag) and _pt_in_rect(wrist[0], wrist[1], bag):
        return True
    ang = elbow_angle_deg(shoulder, elbow, wrist)
    # A hanging arm beside the hip stays nearly straight. 155 let that count as a pocket; a hand in the pocket folds more.
    if ang is None or ang >= 145.0:
        return False
    hips = [_kp_valid(kps, confs, i, INSERT_MIN_HIP_CONF) for i in (KP_L_HIP, KP_R_HIP)]
    for hip in hips:
        if hip is not None and abs(hx - hip[0]) <= 0.32 * geom.torso_w and abs(hy - hip[1]) <= 0.28 * geom.torso_h:
            return True
    # Inside pocket of a jacket: hand on the chest or belly with the arm folded.
    # A wrist the camera still sees clearly is holding something in front of the chest, not pushed into the jacket.
    hips_seen = any(h is not None for h in hips)
    if hips_seen and kps is not None and confs is not None:
        wrist_i = min((KP_L_WRIST, KP_R_WRIST), key=lambda i: abs(float(kps[i][0]) - wrist[0]) + abs(float(kps[i][1]) - wrist[1]))
        if float(confs[wrist_i]) >= 0.55:
            return False
    return before_the_body(wrist, elbow, shoulder, kps, confs)


def cut_view_hand(
    hand: Tuple[float, float],
    wrist: Tuple[float, float],
    elbow: Optional[Tuple[float, float]],
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    bbox: Sequence[float],
) -> Optional[str]:
    """Somebody so close that head and shoulders are above the picture: hand "in" a pocket, "out" in the open or "" (unclear).

    None = not such a view, the normal rules apply. Without shoulders there is no elbow angle and the torso size is only a
    guess, so the hips give the scale. A forearm hanging upright next to the hip is neither in nor out."""
    if bbox[1] > 0.03 * (bbox[3] - bbox[1]):
        return None
    if any(_kp_valid(kps, confs, i) is not None for i in (KP_L_SHOULDER, KP_R_SHOULDER)):
        return None
    hips = [_kp_valid(kps, confs, i, INSERT_MIN_HIP_CONF) for i in (KP_L_HIP, KP_R_HIP)]
    if hips[0] is None or hips[1] is None:
        return None
    x1, x2 = sorted((hips[0][0], hips[1][0]))
    width = x2 - x1
    if width < 0.20 * (bbox[2] - bbox[0]):
        return None  # seen from the side: the hips lie on top of each other
    beside = max(x1 - hand[0], hand[0] - x2, 0.0) / width
    below = (hand[1] - 0.5 * (hips[0][1] + hips[1][1])) / width
    if beside > 0.80 or below < -1.4:
        return "out"
    if elbow is None:
        return ""
    lean = abs(math.degrees(math.atan2(wrist[0] - elbow[0], wrist[1] - elbow[1])))  # 0 = forearm points straight down
    if beside <= 0.70 and -1.2 <= below <= 0.3 and 18.0 <= lean <= 85.0:
        return "in"
    # Hoodie pocket: the forearm stays nearly upright, the hand sits above the hip line. A hanging arm is lower.
    if lean < 18.0 and beside <= 0.55 and -1.0 <= below <= -0.05:
        return "in"
    return ""


def _spot(frame: Optional[np.ndarray], box: Optional[Sequence[float]]) -> Optional[np.ndarray]:
    """Small grey picture of one place in the view. The camera is fixed: the same box always shows the same place."""
    if frame is None or box is None:
        return None
    x1, y1, x2, y2 = (max(0, int(v)) for v in box)
    cut = frame[y1:y2, x1:x2]
    if cut.size == 0 or min(cut.shape[:2]) < 4:
        return None
    if cut.ndim == 3:
        cut = cv2.cvtColor(cut, cv2.COLOR_BGR2GRAY)
    return cv2.resize(cut, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)


def _same_spot(a: np.ndarray, b: np.ndarray) -> bool:
    da, db = a - a.mean(), b - b.mean()
    na, nb = float(np.linalg.norm(da)), float(np.linalg.norm(db))
    if min(na, nb) < 48.0:  # nearly plain surface (2 grey levels of texture): correlation would only compare noise
        return float(np.abs(a - b).mean()) < 10.0
    return float((da * db).sum()) / (na * nb) >= 0.60


@dataclass
class _HandInsert:
    out_time: float = 0.0  # seconds out in the open / inside the zone: time there adds up, time elsewhere takes away
    zone_time: float = 0.0
    carry_ts: float = -1e9
    zone_since: float = -1.0
    zone_frames: int = 0
    rest_at: Tuple[float, float] = (0.0, 0.0)
    prev: Optional[Tuple[float, float, float]] = None
    own: bool = False
    sure: bool = False  # this stay is in a pocket or bag for sure, not only in front of the chest
    done: bool = False
    item_seen: bool = False
    item_moved: bool = False  # the place where the item was seen is empty since the hand went away
    item_box: Optional[Tuple[int, int, int, int]] = None
    item_spot: Optional[np.ndarray] = None
    item_front: bool = False  # seen in front of the torso, so the person cannot hide that place later
    zone_item: bool = False  # still visible while the hand was already in the zone
    zone_misses: int = 0
    hand: Tuple[float, float] = (0.0, 0.0)
    checks: int = 0
    last_check: float = -1e9
    last_cut: str = ""

    def forget_item(self) -> None:
        self.item_seen = self.item_moved = self.item_front = self.zone_item = False
        self.item_box = self.item_spot = None


@dataclass
class InsertionTracker:
    """Per person: reports the moment a hand that was out in the open comes to rest inside a pocket, jacket or bag.

    `update()` may ask for one object check of the hand (`check_xy`); answer it with `note_item()`. An item still seen
    in the hand means "only near the pocket", so the event waits until the item is gone.

    The object model also sees every bottle that merely stands near the hand. `watch_item()` tells them apart: what is
    still at its place after the hand has left was never in the hand. (On 46 staged clips all three "item gone" events
    came from a bottle or box standing on the table.)

    Nothing here is measured between two neighbouring looks. "Is the hand still moving" used to be its speed since the
    last look: at 15 looks a second a skeleton that trembles by a few pixels never came to rest, and the user's own
    theft video was caught at 3 looks a second but not at 15.
    """

    left: _HandInsert = field(default_factory=_HandInsert)
    right: _HandInsert = field(default_factory=_HandInsert)
    last_event_ts: float = -1e9
    answers: int = 0  # video model answers about this event so far
    item_gone: bool = False
    known: int = 0  # what the owner already knows about this event: 0 nothing, 1 a note, 2 an alarm
    event_ts: float = -1e9  # when the hand went in (`last_event_ts` is cleared once the event is used up)
    _known_ts: float = -1e9  # ... and the last one the owner knows about
    _alert: Tuple[float, int] = (-1e9, 0)  # last alert of this person: time and 1 note / 2 alarm
    last_inside_ts: float = -1e9
    clear_view: bool = False
    event_sure: bool = False  # `_HandInsert.sure` of the last event
    # Looks of the last HANDS_FREE_SEC: time, both hands and shoulders in view, a hand inside for sure
    _hands: Deque[Tuple[float, bool, bool]] = field(default_factory=collections.deque)
    check_xy: Optional[Tuple[int, int]] = None
    _check_side: str = ""
    _check_ready: bool = False
    _torso: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    last_frame_ts: float = -1e9

    def active(self, now: float) -> bool:
        return 0.0 <= now - self.last_event_ts <= (INSERT_HOLD_SEC if self.answers >= INSERT_ANSWERS else INSERT_WAIT_SEC)

    def hands_free(self, now: float) -> bool:
        """Nothing was put away lately: the hands could be watched and none of them was inside.

        With shoulders and hips in view one look is enough. Somebody sitting close to the camera has the hips below the
        picture; a hand that goes down there is out of view, so both hands must have been seen most of the time. On the
        owner's desk camera the crop model took waving empty hands and drinking from a bottle for thefts."""
        if now - self.last_inside_ts <= HANDS_FREE_SEC:
            return False
        if self.clear_view:
            return True
        looks = self._hands
        return bool(
            looks
            and looks[-1][0] - looks[0][0] >= HANDS_FREE_MIN_SPAN_SEC
            and sum(seen for _, seen, _ in looks) >= HANDS_FREE_SHARE * len(looks)
        )

    def hand_there(self) -> bool:
        """A hand spent part of the last seconds inside a pocket, jacket or bag."""
        inside = sum(there for _, _, there in self._hands)
        return inside >= 2 and inside >= HAND_THERE_SHARE * len(self._hands)

    def answered(self, newest_ts: float) -> None:
        """A video model has answered; `newest_ts` is its newest picture. Live this runs late, on a worker thread."""
        if newest_ts >= self.last_event_ts:
            self.answers += 1

    def reported(self, now: float, level: int) -> None:
        """An alert about this person went out, whatever raised it: 1 note, 2 alarm."""
        self._alert = (float(now), level)
        if 0.0 <= now - self.event_ts <= INSERT_SHOWN_SEC:
            self.known, self._known_ts = max(self.known, level), self.event_ts

    def _new_event(self, now: float) -> None:
        self.last_event_ts = self.event_ts = now
        self.answers = 0
        if 0.0 <= now - self._known_ts < INSERT_GAP_SEC:
            return  # still the reported act
        alert_ts, level = self._alert
        self.known = level if 0.0 <= now - alert_ts < INSERT_MERGE_SEC else 0
        if self.known:
            self._known_ts = now

    def consume(self) -> None:
        self.last_event_ts = -1e9
        self.item_gone = False

    def update(
        self,
        now: float,
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        bbox: Tuple[int, int, int, int],
        own_left: bool = False,
        own_right: bool = False,
        bag: Optional[Tuple[float, float, float, float]] = None,
        cashier_polys: Sequence[np.ndarray] = (),
    ) -> bool:
        """True on the frame a hand has come to rest inside; `note_item` can still hold it back."""
        self.check_xy = None
        self._check_side = ""
        geom = compute_body_geometry(kps, confs, bbox)
        self._torso, self.last_frame_ts = geom.torso_rect, now
        hip_seen = any(_kp_valid(kps, confs, i, INSERT_MIN_HIP_CONF) is not None for i in (KP_L_HIP, KP_R_HIP))
        seen, there = 0, False
        # Both hands together at the waist are holding or adjusting something, not one hand going into a pocket.
        together = tucking = 0
        for wi, ei, si in ((KP_L_WRIST, KP_L_ELBOW, KP_L_SHOULDER), (KP_R_WRIST, KP_R_ELBOW, KP_R_SHOULDER)):
            wrist = _kp_valid(kps, confs, wi, 0.30)
            if wrist is None:
                continue
            elbow, shoulder = _kp_valid(kps, confs, ei), _kp_valid(kps, confs, si)
            if in_insert_zone(wrist, elbow, shoulder, kps, confs, geom, bag):
                together += 1
            tucking += before_the_body(wrist, elbow, shoulder, kps, confs, TUCK_MAX_ANGLE, TUCK_TOP_SHARE)
        for side, h, wi, ei, si, own in (
            ("L", self.left, KP_L_WRIST, KP_L_ELBOW, KP_L_SHOULDER, own_left),
            ("R", self.right, KP_R_WRIST, KP_R_ELBOW, KP_R_SHOULDER, own_right),
        ):
            wrist = _kp_valid(kps, confs, wi, 0.30)
            if wrist is None:
                continue
            seen += 1
            elbow, shoulder = _kp_valid(kps, confs, ei), _kp_valid(kps, confs, si)
            rel = (wrist[0] - geom.center_xy[0], wrist[1] - geom.center_xy[1])
            gap = now - h.prev[2] if h.prev is not None else 0.0
            if not 0.0 <= gap <= 3.0:
                h.zone_since, h.zone_time, h.out_time, gap = -1.0, 0.0, 0.0, 0.0
                h.forget_item()
            h.prev = (rel[0], rel[1], now)
            look = min(gap, INSERT_LOOK_SEC)
            hand = h.hand = hand_point(wrist, elbow)
            cut = cut_view_hand(hand, wrist, elbow, kps, confs, bbox)
            # A pocket look that flickers to "unclear" for one frame is still the same stay.
            held_in = cut == "" and h.last_cut == "in"
            if cut is not None:
                h.last_cut = cut
            inside = in_insert_zone(wrist, elbow, shoulder, kps, confs, geom, bag) or cut == "in" or held_in
            if inside:
                self.last_inside_ts = now
                # A hand in front of the chest of somebody whose hips are below the picture may be in the jacket, but it
                # also eats, drinks and holds a phone there. The crop model takes that for a theft as well.
                sure = hip_seen or cut == "in" or (bag is not None and _pt_in_rect(hand[0], hand[1], bag))
                there = there or sure
                if h.zone_since < 0.0:
                    h.zone_since, h.zone_frames, h.zone_time, h.rest_at, h.own, h.sure = now, 0, 0.0, rel, own, False
                h.sure = h.sure or sure
                h.zone_frames += 1
                h.zone_time = min(1.0, h.zone_time + look)
                h.out_time = max(0.0, h.out_time - look)
                if math.hypot(rel[0] - h.rest_at[0], rel[1] - h.rest_at[1]) > INSERT_REST_RADIUS * geom.torso_w:
                    h.zone_since, h.zone_frames, h.zone_time, h.rest_at = now, 1, look, rel  # still moving through
                if h.zone_frames < 2 or h.zone_time < INSERT_DWELL_SEC - 1e-6:
                    continue
                h.out_time = 0.0  # it rests inside: being outside has to start all over
                carried = h.zone_since - h.carry_ts <= INSERT_CARRY_TTL_SEC and (h.item_seen or not h.own)
                if carried and not h.done and together < 2 and now - h.last_check >= INSERT_RECHECK_SEC:
                    h.last_check = now
                    self.check_xy, self._check_side, self._check_ready = (int(hand[0]), int(hand[1])), side, True
                continue
            far = cut == "out" if cut is not None else _dist_to_rect(hand[0], hand[1], geom.torso_rect) >= 0.20 * geom.torso_w
            h.zone_time -= look
            h.out_time = min(1.0, h.out_time + look) if far else max(0.0, h.out_time - look)
            out = far and h.out_time >= INSERT_OUT_MIN_SEC - 1e-6
            if out or h.zone_time <= 0.0:  # one stray look outside does not end the stay
                h.zone_since, h.zone_frames, h.zone_time, h.zone_item, h.zone_misses = -1.0, 0, 0.0, False, 0
            if _pt_in_polys(wrist[0], wrist[1], cashier_polys):
                h.carry_ts, h.checks, h.out_time = -1e9, 0, 0.0  # paid for
                h.forget_item()
            elif out:
                if h.done or now - h.carry_ts > INSERT_CARRY_TTL_SEC:
                    h.done, h.checks = False, 0  # a new reach
                    h.forget_item()
                h.carry_ts = now
                # An item in the hand is looked at again from time to time: it may have been put back.
                due = now - h.last_check >= (0.8 if h.checks < 3 else 1.6)
                if due and (h.checks < 3 or h.item_seen) and self.check_xy is None:
                    h.last_check, h.checks = now, h.checks + 1
                    self.check_xy, self._check_side, self._check_ready = (int(hand[0]), int(hand[1])), side, False
        if tucking == 2 and hip_seen:  # no moment of its own, but nobody can say either that the hands were only near a pocket
            self.last_inside_ts, there = now, True
        # "No hand is inside" can only be said when the whole arm is in view: with the shoulders out of the picture the
        # pocket zones are unknown, and a hand deep in a hoodie pocket would count as outside.
        self.clear_view = seen == 2 and all(
            _kp_valid(kps, confs, i, INSERT_MIN_HIP_CONF) is not None
            for i in (KP_L_HIP, KP_R_HIP, KP_L_SHOULDER, KP_R_SHOULDER, KP_L_ELBOW, KP_R_ELBOW)
        )
        looks = self._hands
        if looks and not 0.0 <= now - looks[-1][0] <= 1.0:
            looks.clear()  # out of view meanwhile, or another video
        shoulders = [_kp_valid(kps, confs, i, INSERT_MIN_HIP_CONF) for i in (KP_L_SHOULDER, KP_R_SHOULDER)]
        looks.append((now, seen == 2 and None not in shoulders, there))
        while now - looks[0][0] > HANDS_FREE_SEC:
            looks.popleft()
        return bool(self.check_xy is not None and self._check_ready)

    def watch_item(self, frame: np.ndarray, sx: float = 1.0, sy: float = 1.0) -> None:
        """Once per analysed frame, after `update()`: did the item leave its place together with the hand?"""
        for h in (self.left, self.right):
            if h.item_box is None or h.item_spot is None or h.prev is None or h.prev[2] != self.last_frame_ts:
                continue
            x1, y1, x2, y2 = h.item_box
            if _dist_to_rect(h.hand[0] * sx, h.hand[1] * sy, h.item_box) < 0.25 * max(x2 - x1, y2 - y1):
                continue  # the hand may still cover that place
            tx1, ty1, tx2, ty2 = self._torso
            iw = min(x2, tx2 * sx) - max(x1, tx1 * sx)
            ih = min(y2, ty2 * sy) - max(y1, ty1 * sy)
            if not h.item_front and iw > 0 and ih > 0 and iw * ih > 0.3 * (x2 - x1) * (y2 - y1):
                continue  # the person stands in front of it now
            spot = _spot(frame, h.item_box)
            if spot is None:
                continue
            if _same_spot(h.item_spot, spot):
                h.forget_item()
            else:
                h.item_moved = True

    def note_item(
        self,
        in_hand: bool,
        now: float,
        frame: Optional[np.ndarray] = None,
        box: Optional[Tuple[int, int, int, int]] = None,
        score: float = 0.0,
        scale: Tuple[float, float] = (1.0, 1.0),
    ) -> bool:
        """Answer to `check_xy`: is an item visible at the hand (`box`, `scale` in pixels of `frame`)?

        Returns True when the insertion is complete."""
        h = self.left if self._check_side == "L" else self.right
        self.check_xy = None
        if in_hand or (h.item_seen and score >= ITEM_KEEP_CONF):
            h.item_seen = True
            h.zone_item, h.zone_misses = self._check_ready, 0
            if box is not None:
                h.item_box, h.item_spot = tuple(int(v) for v in box), _spot(frame, box)
                h.item_front = _pt_in_rect(0.5 * (box[0] + box[2]) / scale[0], 0.5 * (box[1] + box[3]) / scale[1], self._torso)
            return False
        if not self._check_ready:
            h.forget_item()  # out in the open and nothing in the hand: put back
            return False
        if h.zone_item:
            # Seen at the pocket a moment ago: one missed detection is not yet an item pushed inside.
            h.zone_misses += 1
            if h.zone_misses < 2:
                return False
            spot = _spot(frame, h.item_box)
            if spot is not None and h.item_spot is not None and not _same_spot(h.item_spot, spot):
                h.item_moved = True
        h.done, self.event_sure = True, h.sure
        self._new_event(now)
        self.item_gone = h.item_seen and h.item_moved
        return True
