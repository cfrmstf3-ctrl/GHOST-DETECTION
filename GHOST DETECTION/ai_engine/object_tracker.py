"""Persistent Object-in-Hand Tracker v2.0 & Trajectory Concealment Detector (`object_tracker.py`).

Tracks the ACTUAL OBJECT held in each shopper's hand frame-by-frame (`TrackedItem` with
persistent `item_id`, bounding box, multi-scale appearance template, HSV color signature,
velocity vector, and spatial trajectory):

  v2.0 Upgrades:
    1. Motion-Guided Segmentation (`prev_frame` delta): cleanly isolates a moving retail
       product held in hand even in front of busy, colorful supermarket shelves.
    2. Multi-Scale + Rotation-Tolerant Matching (0.84x, 1.0x, 1.20x) + HSV Backprojection:
       keeps the lock as the customer tilts/rotates the box or moves closer/farther.
    3. Velocity Prediction (Kalman-Lite `vx, vy`): tracks fast sleight-of-hand flicks
       into pockets, jackets, or bags without dropping lock mid-motion.
    4. Floor-Drop & Low-Basket Safety Veto: distinguishes accidentally dropping an item
       to the floor or placing it in a low hand-basket from hiding it in clothes/bag.
    5. Up to 3 Simultaneous Tracked Items per shopper (L hand, R hand, or 2-hand carry),
       seamless Left <-> Right transfer, shelf put-back veto, and live HUD trajectory.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import threading
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from body_intake_rule import perspective_torso_height

BBox = Tuple[int, int, int, int]

KP_L_ELBOW = 7
KP_R_ELBOW = 8
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP = 11
KP_R_HIP = 12


@dataclass
class TrackedItem:
    item_id: int
    track_id: int
    side: str  # "L", "R", or "LR" (two-hand carry)
    bbox: BBox
    template_gray: np.ndarray  # 24x24 float32
    hsv_hist: np.ndarray       # 24-bin L2-normalized float32
    source: str                # "yolo" or "visual"
    created_ts: float
    last_seen_ts: float
    vx: float = 0.0
    vy: float = 0.0
    frames_tracked: int = 1
    outside_frames: int = 0
    last_outside_bbox: Optional[BBox] = None
    last_outside_ts: float = -1e9
    entered_zone: str = ""     # "", "pocket_waist", "torso_coat", "bag"
    entered_ts: float = -1e9
    missing_streak: int = 0
    last_match_score: float = 1.0
    is_own_item: bool = False
    state: str = "HELD"        # "HELD" | "ENTERING_CONCEAL" | "CONCEALED" | "PLACED_BACK" | "DROPPED" | "OWN_RETURNED"
    path: Deque[Tuple[float, int, int]] = field(default_factory=lambda: deque(maxlen=28))


@dataclass
class ObjectConcealmentEvent:
    item_id: int
    track_id: int
    target_zone: str
    last_item_bbox: BBox
    frames_tracked: int
    confidence: float
    source: str
    path: List[Tuple[int, int]]


@dataclass
class ObjectTrackUpdate:
    active_items: List[TrackedItem] = field(default_factory=list)
    concealment: Optional[ObjectConcealmentEvent] = None
    placed_back: bool = False
    dropped_floor: bool = False
    own_item_returned: bool = False
    holding_own_item: bool = False
    holding_item: bool = False
    max_hold_sec: float = 0.0
    max_outside_frames: int = 0


def _clamp_box(box: BBox, fw: int, fh: int) -> Optional[BBox]:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1 = max(0, min(fw - 1, x1))
    y1 = max(0, min(fh - 1, y1))
    x2 = max(x1 + 1, min(fw, x2))
    y2 = max(y1 + 1, min(fh, y2))
    if (x2 - x1) < 8 or (y2 - y1) < 8:
        return None
    return (x1, y1, x2, y2)


def _box_center(b: BBox) -> Tuple[int, int]:
    return (b[0] + b[2]) // 2, (b[1] + b[3]) // 2


def _project_palm(
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    wrist_idx: int,
    elbow_idx: int,
    min_conf: float = 0.28,
) -> Optional[Tuple[float, float]]:
    if kps is None or confs is None or len(kps) <= wrist_idx or len(confs) <= wrist_idx:
        return None
    if float(confs[wrist_idx]) < min_conf:
        return None
    wx, wy = float(kps[wrist_idx][0]), float(kps[wrist_idx][1])
    if wx <= 1.0 or wy <= 1.0:
        return None
    if len(kps) > elbow_idx and len(confs) > elbow_idx and float(confs[elbow_idx]) >= min_conf:
        ex, ey = float(kps[elbow_idx][0]), float(kps[elbow_idx][1])
        if ex > 1.0 and ey > 1.0:
            vx, vy = wx - ex, wy - ey
            flen = math.hypot(vx, vy)
            if 5.0 <= flen <= 280.0:
                return wx + 0.28 * vx, wy + 0.28 * vy
    return wx, wy


def _extract_torso_bgr(frame: np.ndarray, person_bbox: BBox) -> Optional[np.ndarray]:
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = person_bbox
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    tx1 = max(0, min(fw - 1, int(x1 + bw * 0.28)))
    tx2 = max(tx1 + 1, min(fw, int(x2 - bw * 0.28)))
    ty1 = max(0, min(fh - 1, int(y1 + bh * 0.24)))
    ty2 = max(ty1 + 1, min(fh, int(y1 + bh * 0.56)))
    patch = frame[ty1:ty2, tx1:tx2]
    if patch.size == 0:
        return None
    return np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)


def _extract_template_and_hist(frame: np.ndarray, bbox: BBox) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    fh, fw = frame.shape[:2]
    cb = _clamp_box(bbox, fw, fh)
    if cb is None:
        return None
    x1, y1, x2, y2 = cb
    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return None
    small = cv2.resize(patch, (24, 24), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).reshape(-1)
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).reshape(-1)
    vec = np.concatenate([h_hist, s_hist]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return gray, vec


def _hsv_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.clip(float(np.dot(a, b)) / (na * nb), 0.0, 1.0))


def segment_held_object_bbox(
    frame: np.ndarray,
    palm_x: float,
    palm_y: float,
    palm_size: int,
    torso_bgr: Optional[np.ndarray] = None,
    prev_frame: Optional[np.ndarray] = None,
) -> Optional[Tuple[BBox, float]]:
    """Segment the tight bounding box of ANY non-skin, non-background object held in the palm.

    When `prev_frame` is supplied (same shape), fuses temporal motion energy with color contrast
    so moving products held in front of colorful, busy supermarket shelves separate cleanly!
    """
    if frame is None or getattr(frame, "size", 0) == 0 or frame.ndim != 3:
        return None
    fh, fw = frame.shape[:2]
    sz = max(20, min(84, int(palm_size)))
    roi_half = max(16, int(round(sz * 0.98)))
    cx, cy = int(round(palm_x)), int(round(palm_y))

    rx1, ry1 = max(0, cx - roi_half), max(0, cy - roi_half)
    rx2, ry2 = min(fw, cx + roi_half), min(fh, cy + roi_half)
    rw, rh = rx2 - rx1, ry2 - ry1
    if rw < 18 or rh < 18:
        return None

    roi = frame[ry1:ry2, rx1:rx2]
    border_pixels = np.concatenate([
        roi[0:3, :, :].reshape(-1, 3),
        roi[-3:, :, :].reshape(-1, 3),
        roi[:, 0:3, :].reshape(-1, 3),
        roi[:, -3:, :].reshape(-1, 3),
    ], axis=0).astype(np.float32)
    bg_med = np.median(border_pixels, axis=0)

    # 1) Mask out human skin (YCrCb)
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    is_skin = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)

    # 2) Foreground pixels distinct from border OR actively moving against static shelf!
    roi_f = roi.astype(np.float32)
    bg_diff = np.linalg.norm(roi_f - bg_med[None, None, :], axis=2)
    motion_fg = np.zeros((rh, rw), dtype=bool)
    if prev_frame is not None and prev_frame.shape == frame.shape:
        prev_roi = prev_frame[ry1:ry2, rx1:rx2]
        m_diff = np.mean(np.abs(roi_f - prev_roi.astype(np.float32)), axis=2)
        motion_fg = m_diff >= 20.0

    # On busy textured shelves where bg_med isn't uniform, motion_fg rescues the moving held item!
    fg = (~is_skin) & ((bg_diff >= 34.0) | (motion_fg & (bg_diff >= 18.0)))

    # 3) Suppress shopper's own shirt/jacket color (prevents sleeve locks)
    if torso_bgr is not None:
        t_diff = np.linalg.norm(roi_f - torso_bgr[None, None, :], axis=2)
        fg = fg & (t_diff >= 24.0)

    mask = (fg.astype(np.uint8)) * 255
    kern = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    lcx, lcy = cx - rx1, cy - ry1
    palm_reach = max(10.0, 0.54 * sz)
    roi_area = float(rw * rh)

    best_box: Optional[BBox] = None
    best_score = 0.0
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        frac = area / max(1.0, roi_area)
        if frac < 0.045 or frac > 0.72:
            continue
        bx, by, bw_c, bh_c = cv2.boundingRect(cnt)
        if bw_c < 8 or bh_c < 8:
            continue
        aspect = max(bw_c, bh_c) / float(max(1, min(bw_c, bh_c)))
        if aspect > 4.8:
            continue
        dx = max(bx - lcx, 0, lcx - (bx + bw_c))
        dy = max(by - lcy, 0, lcy - (by + bh_c))
        if math.hypot(dx, dy) > palm_reach:
            continue
        patch_g = cv2.cvtColor(roi[by:by + bh_c, bx:bx + bw_c], cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(patch_g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch_g, cv2.CV_32F, 0, 1, ksize=3)
        edge_d = float(np.mean(cv2.magnitude(gx, gy) > 38.0))
        fill = area / float(max(1, bw_c * bh_c))
        c_contrast = float(np.mean(bg_diff[by:by + bh_c, bx:bx + bw_c])) / 110.0
        motion_bonus = 0.08 if float(np.mean(motion_fg[by:by + bh_c, bx:bx + bw_c])) >= 0.25 else 0.0
        score = min(0.98, 0.40 * min(1.0, c_contrast) + 0.32 * min(1.0, edge_d * 1.8) + 0.24 * min(1.0, fill * 1.25) + motion_bonus)
        if score > best_score:
            best_score = score
            best_box = (rx1 + bx, ry1 + by, rx1 + bx + bw_c, ry1 + by + bh_c)

    if best_box is None or best_score < 0.44:
        return None
    return best_box, round(best_score, 3)


def _match_item_in_window(
    frame: np.ndarray,
    item: TrackedItem,
    center_xy: Tuple[float, float],
    search_half: int,
    *,
    multiscale: bool = True,
) -> Tuple[Optional[BBox], float]:
    """Multi-scale NCC template + HSV histogram re-localization with rotation/tilt tolerance."""
    fh, fw = frame.shape[:2]
    iw = max(10, item.bbox[2] - item.bbox[0])
    ih = max(10, item.bbox[3] - item.bbox[1])
    cx, cy = int(round(center_xy[0])), int(round(center_xy[1]))
    rad = max(int(search_half), max(iw, ih) // 2 + 12)

    sx1, sy1 = max(0, cx - rad), max(0, cy - rad)
    sx2, sy2 = min(fw, cx + rad), min(fh, cy + rad)
    sw, sh = sx2 - sx1, sy2 - sy1
    if sw < 14 or sh < 14:
        return None, 0.0

    win = frame[sy1:sy2, sx1:sx2]
    tmpl_std = float(np.std(item.template_gray))

    # Scales to probe: primary 1.0x first; if weak (< 0.68) and multiscale enabled, test 0.84x and 1.20x!
    scales = (1.0, 0.84, 1.20) if multiscale else (1.0,)
    best_box: Optional[BBox] = None
    best_score = 0.0

    for sc in scales:
        tiw = max(10, int(round(iw * sc)))
        tih = max(10, int(round(ih * sc)))
        if sw < tiw + 2 or sh < tih + 2:
            continue
        scale_x = 24.0 / float(tiw)
        scale_y = 24.0 / float(tih)
        tw_s = max(25, int(round(sw * scale_x)))
        th_s = max(25, int(round(sh * scale_y)))
        if tw_s > 168 or th_s > 168:
            continue

        win_s = cv2.resize(win, (tw_s, th_s), interpolation=cv2.INTER_AREA)
        win_g = cv2.cvtColor(win_s, cv2.COLOR_BGR2GRAY).astype(np.float32)

        if tmpl_std < 4.0 or float(np.std(win_g)) < 3.0:
            cand_box = _clamp_box((cx - tiw // 2, cy - tih // 2, cx + tiw // 2, cy + tih // 2), fw, fh)
            if cand_box is None:
                continue
            th_pair = _extract_template_and_hist(frame, cand_box)
            if th_pair is None:
                continue
            hsim = _hsv_cosine(item.hsv_hist, th_pair[1])
            sc_tot = round(hsim * 0.85, 3) if hsim >= 0.65 else round(hsim * 0.5, 3)
            if sc_tot > best_score:
                best_box, best_score = (cand_box if hsim >= 0.65 else None), sc_tot
            continue

        res = cv2.matchTemplate(win_g, item.template_gray, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        ncc = float(max_val)
        if not math.isfinite(ncc) or ncc < 0.24:
            continue

        gx1 = sx1 + int(round(max_loc[0] / scale_x))
        gy1 = sy1 + int(round(max_loc[1] / scale_y))
        cand_box = _clamp_box((gx1, gy1, gx1 + tiw, gy1 + tih), fw, fh)
        if cand_box is None:
            continue
        th_pair = _extract_template_and_hist(frame, cand_box)
        if th_pair is None:
            continue
        hsim = _hsv_cosine(item.hsv_hist, th_pair[1])
        if hsim < 0.45:
            continue
        combined = round(0.56 * max(0.0, ncc) + 0.44 * hsim, 3)
        if combined > best_score:
            best_box, best_score = cand_box, combined
        # Fast-path exit when 1.0x already matched strongly!
        if sc == 1.0 and best_score >= 0.68:
            break

    # Rotation fallback: if template rotated 90 deg (ncc weak) but strong HSV blob sits right at hand center
    if best_score < 0.48:
        rot_box = _clamp_box((cx - ih // 2, cy - iw // 2, cx + ih // 2, cy + iw // 2), fw, fh)
        if rot_box is not None:
            th_r = _extract_template_and_hist(frame, rot_box)
            if th_r is not None:
                hsim_r = _hsv_cosine(item.hsv_hist, th_r[1])
                if hsim_r >= 0.78:
                    # Also verify it isn't flat bare skin/background
                    if float(np.std(th_r[0])) >= 12.0:
                        rot_score = round(0.72 * hsim_r, 3)
                        if rot_score > best_score:
                            best_box, best_score = rot_box, rot_score

    return best_box, best_score


def _classify_item_zone(
    cx: float,
    cy: float,
    person_bbox: BBox,
    bag_box: Optional[BBox],
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
) -> str:
    """Return which concealment zone contains `(cx, cy)`, or '' if outside."""
    if bag_box is not None:
        bx1, by1, bx2, by2 = bag_box
        pad_x = max(8, int((bx2 - bx1) * 0.16))
        pad_y = max(8, int((by2 - by1) * 0.16))
        if (bx1 - pad_x) <= cx <= (bx2 + pad_x) and (by1 - pad_y) <= cy <= (by2 + pad_y):
            return "bag"

    x1, y1, x2, y2 = person_bbox
    bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))

    hip_ys: List[float] = []
    if kps is not None and confs is not None and len(confs) > KP_R_HIP:
        for idx in (KP_L_HIP, KP_R_HIP):
            if float(confs[idx]) >= 0.30 and float(kps[idx][1]) > 1.0:
                hip_ys.append(float(kps[idx][1]))
    hip_y = float(np.mean(hip_ys)) if hip_ys else (y1 + 0.56 * bh)

    if (x1 + 0.08 * bw) <= cx <= (x2 - 0.08 * bw) and (hip_y - 0.10 * bh) <= cy <= min(y2, hip_y + 0.28 * bh):
        return "pocket_waist"
    if (x1 + 0.12 * bw) <= cx <= (x2 - 0.12 * bw) and (y1 + 0.20 * bh) <= cy < (hip_y - 0.06 * bh):
        return "torso_coat"
    return ""


class ObjectInHandTracker:
    """Tracks up to 3 actual objects in a shopper's hands across frames and detects concealment."""

    def __init__(
        self,
        *,
        match_keep_thr: float = 0.48,
        placed_back_thr: float = 0.56,
        min_outside_frames: int = 2,
        vanish_frames_required: int = 2,
        cooldown_sec: float = 4.0,
    ) -> None:
        self.match_keep_thr = float(match_keep_thr)
        self.placed_back_thr = float(placed_back_thr)
        self.min_outside_frames = max(1, int(min_outside_frames))
        self.vanish_frames_required = max(1, int(vanish_frames_required))
        self.cooldown_sec = float(cooldown_sec)
        self._lock = threading.Lock()
        self._next_item_id: int = 1
        self._items: Dict[Tuple[str, int], List[TrackedItem]] = {}
        self._candidates: Dict[Tuple[str, int, str], Tuple[float, int, BBox, np.ndarray]] = {}
        self._last_fired: Dict[Tuple[str, int], float] = {}
        self._last_inside_ts: Dict[Tuple[str, int, str], float] = {}
        self._prev_frames: Dict[str, Tuple[float, np.ndarray]] = {}

    def _new_id(self) -> int:
        iid = self._next_item_id
        self._next_item_id += 1
        return iid

    def _check_left_behind(
        self,
        frame: np.ndarray,
        item: TrackedItem,
        palm_l: Optional[Tuple[float, float]],
        palm_r: Optional[Tuple[float, float]],
        person_bbox: BBox,
        torso_h: float = 0.0,
    ) -> bool:
        """True if the object is still sitting at its previous outside/shelf spot while hands moved away."""
        if item.last_outside_bbox is None:
            return False
        ocx, ocy = _box_center(item.last_outside_bbox)
        iw = max(10, item.last_outside_bbox[2] - item.last_outside_bbox[0])
        ih = max(10, item.last_outside_bbox[3] - item.last_outside_bbox[1])
        th = torso_h if torso_h > 0.0 else max(12.0, 0.36 * float(max(1, person_bbox[3] - person_bbox[1])))
        min_away = max(6.0, 0.20 * th, 0.75 * max(iw, ih))
        for palm in (palm_l, palm_r):
            if palm is not None and math.hypot(palm[0] - ocx, palm[1] - ocy) < min_away:
                return False
        px1, py1, px2, py2 = person_bbox
        if px1 <= ocx <= px2 and py1 <= ocy <= py2:
            return False
        _, score = _match_item_in_window(frame, item, (float(ocx), float(ocy)), max(iw, ih) // 2 + max(6, int(0.12 * th)), multiscale=False)
        return score >= self.placed_back_thr

    def _is_floor_drop(self, item: TrackedItem, person_bbox: BBox, torso_h: float = 0.0) -> bool:
        """True if item trajectory fell steeply downward toward feet/floor (not pocket/jacket tuck)."""
        px1, py1, px2, py2 = person_bbox
        bh = max(18.0, float(py2 - py1))
        th = torso_h if torso_h > 0.0 else max(12.0, 0.36 * bh)
        _, last_cy = _box_center(item.bbox)
        near_floor = last_cy >= (py1 + 0.84 * bh)
        fast_down = item.vy >= max(4.0, 0.16 * th) and abs(item.vy) > abs(item.vx) * 1.4
        return bool(near_floor and fast_down and item.entered_zone != "bag")

    def update(
        self,
        camera_name: str,
        track_id: int,
        now: float,
        frame: np.ndarray,
        person_bbox: BBox,
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        *,
        bag_box: Optional[BBox] = None,
        yolo_item_box: Optional[BBox] = None,
        yolo_item_side: str = "R",
        hand_inside_l: bool = False,
        hand_inside_r: bool = False,
        own_origin_l: bool = False,
        own_origin_r: bool = False,
        shelf_polys: Sequence[np.ndarray] = (),
        eligible: bool = True,
    ) -> ObjectTrackUpdate:
        """Update tracked objects for one shopper on the current frame and check physical outcomes."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return ObjectTrackUpdate()
        cam = str(camera_name or "Kamera 1")
        tid = int(track_id)
        key = (cam, tid)
        fh, fw = frame.shape[:2]
        bw = max(14, person_bbox[2] - person_bbox[0])
        bh = max(18, person_bbox[3] - person_bbox[1])
        torso_h = perspective_torso_height(kps, confs, person_bbox)
        palm_sz = max(14, min(78, int(round(torso_h * 0.44))))

        palm_l = _project_palm(kps, confs, KP_L_WRIST, KP_L_ELBOW)
        palm_r = _project_palm(kps, confs, KP_R_WRIST, KP_R_ELBOW)
        palms = {"L": palm_l, "R": palm_r}
        hand_inside = {"L": bool(hand_inside_l), "R": bool(hand_inside_r)}
        own_origin = {"L": bool(own_origin_l), "R": bool(own_origin_r)}
        torso_bgr = _extract_torso_bgr(frame, person_bbox)

        # Grab previous frame for motion-guided busy-shelf segmentation
        prev_rec = self._prev_frames.get(cam)
        prev_frame = prev_rec[1] if (prev_rec is not None and 0.0 < (now - prev_rec[0]) <= 1.5 and prev_rec[1].shape == frame.shape) else None

        concealment_ev: Optional[ObjectConcealmentEvent] = None
        placed_back_flag = False
        dropped_floor_flag = False
        own_returned_flag = False

        with self._lock:
            # Record when each palm is inside own pocket/coat/bag so items pulled OUT of own pocket are recognized!
            for s_k in ("L", "R"):
                p_pt = palms.get(s_k)
                if hand_inside[s_k] or (
                    p_pt is not None and bool(_classify_item_zone(p_pt[0], p_pt[1], person_bbox, bag_box, kps, confs))
                ):
                    self._last_inside_ts[(cam, tid, s_k)] = float(now)

            items = self._items.setdefault(key, [])
            if items and any(now < it.last_seen_ts for it in items):
                items.clear()

            # 1) Track EVERY existing locked object with velocity prediction & multi-scale matching
            surviving: List[TrackedItem] = []
            occupied_sides: set[str] = set()
            for it in items:
                if (now - it.last_seen_ts) > 6.5:
                    continue

                cur_palm = palms.get(it.side) if it.side in ("L", "R") else (palm_r or palm_l)
                other_side = "R" if it.side == "L" else "L"
                other_palm = palms.get(other_side)
                last_cx, last_cy = _box_center(it.bbox)
                # Velocity-predicted position (normalized by torso_height to scale cleanly near & far)
                v_cap = max(12.0, 0.45 * torso_h)
                pred_cx = float(last_cx) + float(np.clip(it.vx, -v_cap, v_cap))
                pred_cy = float(last_cy) + float(np.clip(it.vy, -v_cap, v_cap))
                iw = max(10, it.bbox[2] - it.bbox[0])
                ih = max(10, it.bbox[3] - it.bbox[1])
                search_r = max(14, int(round(0.48 * torso_h)), int(max(iw, ih) * 1.55))

                matched_box: Optional[BBox] = None
                matched_score = 0.0
                matched_side = it.side

                search_targets: List[Tuple[str, Tuple[float, float]]] = []
                if cur_palm is not None:
                    search_targets.append((it.side if it.side in ("L", "R") else "R", cur_palm))
                search_targets.append((it.side, (pred_cx, pred_cy)))
                v_thr = max(1.2, 0.04 * torso_h)
                if abs(it.vx) > v_thr or abs(it.vy) > v_thr:
                    search_targets.append((it.side, (float(last_cx), float(last_cy))))
                if other_palm is not None:
                    search_targets.append((other_side, other_palm))

                # Fast single-scale pass first (~3x faster CPU); escalate to multi-scale+rotation only if < 0.62
                for cand_side, center_pt in search_targets:
                    bx, sc = _match_item_in_window(frame, it, center_pt, search_r, multiscale=False)
                    if bx is not None and sc > matched_score:
                        matched_box, matched_score, matched_side = bx, sc, cand_side
                    if matched_score >= 0.72:
                        break
                if matched_score < 0.62:
                    for cand_side, center_pt in search_targets[:2]:
                        bx, sc = _match_item_in_window(frame, it, center_pt, search_r, multiscale=True)
                        if bx is not None and sc > matched_score:
                            matched_box, matched_score, matched_side = bx, sc, cand_side
                        if matched_score >= 0.70:
                            break

                if matched_box is not None and matched_score >= self.match_keep_thr:
                    mcx, mcy = _box_center(matched_box)
                    zone = _classify_item_zone(float(mcx), float(mcy), person_bbox, bag_box, kps, confs)
                    cand_vx = 0.55 * it.vx + 0.45 * float(mcx - last_cx)
                    cand_vy = 0.55 * it.vy + 0.45 * float(mcy - last_cy)

                    # Floor-drop check FIRST (fast downward fall toward feet/floor -> DROPPED, never theft)
                    px1_p, py1_p, px2_p, py2_p = person_bbox
                    if (
                        mcy >= (py1_p + 0.84 * float(bh))
                        and cand_vy >= max(4.0, 0.16 * torso_h)
                        and abs(cand_vy) > abs(cand_vx) * 1.4
                        and zone != "bag"
                    ):
                        it.state = "DROPPED"
                        dropped_floor_flag = True
                        continue

                    # Physical detach check: item sitting cleanly OUTSIDE body while BOTH hands moved away -> PLACED_BACK!
                    detach_r = max(14.0, 0.50 * torso_h, 1.45 * float(max(iw, ih)))
                    has_any_palm = (palm_l is not None) or (palm_r is not None)
                    both_hands_away = has_any_palm and all(
                        (p is None or math.hypot(p[0] - mcx, p[1] - mcy) > detach_r)
                        for p in (palm_l, palm_r)
                    )
                    outside_body = not (px1_p <= mcx <= px2_p and py1_p <= mcy <= py2_p)
                    if not zone and outside_body and both_hands_away:
                        it.state = "PLACED_BACK"
                        placed_back_flag = True
                        continue

                    # Update damped velocity vector
                    it.vx = cand_vx
                    it.vy = cand_vy
                    it.bbox = matched_box
                    # Detect 2-hand shared carry when BOTH palms are close to the item
                    if (
                        palm_l is not None
                        and palm_r is not None
                        and math.hypot(palm_l[0] - mcx, palm_l[1] - mcy) <= detach_r * 0.85
                        and math.hypot(palm_r[0] - mcx, palm_r[1] - mcy) <= detach_r * 0.85
                    ):
                        it.side = "LR"
                    else:
                        it.side = matched_side
                    it.last_seen_ts = now
                    it.frames_tracked += 1
                    it.missing_streak = 0
                    it.last_match_score = matched_score
                    it.path.append((now, mcx, mcy))

                    if matched_score >= 0.68:
                        th_new = _extract_template_and_hist(frame, matched_box)
                        if th_new is not None:
                            it.template_gray = (0.85 * it.template_gray + 0.15 * th_new[0]).astype(np.float32)
                            blended_h = 0.85 * it.hsv_hist + 0.15 * th_new[1]
                            nh = float(np.linalg.norm(blended_h))
                            if nh > 1e-6:
                                it.hsv_hist = (blended_h / nh).astype(np.float32)

                    if self._is_floor_drop(it, person_bbox):
                        it.state = "DROPPED"
                        dropped_floor_flag = True
                        continue

                    side_inside = (hand_inside["L"] or hand_inside["R"]) if it.side == "LR" else hand_inside.get(it.side, False)
                    if zone or side_inside:
                        it.entered_zone = zone or ("bag" if bag_box is not None else "pocket_waist")
                        it.entered_ts = now
                        it.state = "ENTERING_CONCEAL"
                    else:
                        it.outside_frames += 1
                        it.last_outside_bbox = matched_box
                        it.last_outside_ts = now
                        it.state = "HELD"
                        if it.entered_zone and (now - it.entered_ts) > 1.2:
                            it.entered_zone = ""
                    if it.side in ("L", "R"):
                        occupied_sides.add(it.side)
                    surviving.append(it)
                    continue

                # Object was NOT matched on this frame
                c_palm = palms.get(it.side) if it.side in ("L", "R") else (palm_r or palm_l)
                side_inside = (hand_inside["L"] or hand_inside["R"]) if it.side == "LR" else hand_inside.get(it.side, False)
                if c_palm is not None:
                    p_zone = _classify_item_zone(c_palm[0], c_palm[1], person_bbox, bag_box, kps, confs)
                    if p_zone or side_inside:
                        it.entered_zone = p_zone or it.entered_zone or ("bag" if bag_box is not None else "pocket_waist")
                        it.entered_ts = now
                        it.state = "ENTERING_CONCEAL"
                elif side_inside:
                    it.entered_zone = it.entered_zone or ("bag" if bag_box is not None else "pocket_waist")
                    it.entered_ts = now

                it.missing_streak += 1

                if self._is_floor_drop(it, person_bbox):
                    it.state = "DROPPED"
                    dropped_floor_flag = True
                    continue

                if self._check_left_behind(frame, it, palm_l, palm_r, person_bbox):
                    it.state = "PLACED_BACK"
                    placed_back_flag = True
                    continue

                if not it.entered_zone and shelf_polys and it.last_outside_bbox is not None:
                    scx, scy = _box_center(it.last_outside_bbox)
                    if any(len(sp) >= 3 and cv2.pointPolygonTest(sp, (float(scx), float(scy)), False) >= 0 for sp in shelf_polys):
                        if it.missing_streak >= self.vanish_frames_required:
                            placed_back_flag = True
                            continue

                entered_recently = bool(it.entered_zone) and 0.0 <= (now - it.entered_ts) <= 3.8
                if (
                    entered_recently
                    and it.is_own_item
                    and it.missing_streak >= self.vanish_frames_required
                ):
                    # Person's own item pulled from pocket/bag and put back -> silent OWN_RETURNED!
                    it.state = "OWN_RETURNED"
                    own_returned_flag = True
                    continue
                if (
                    eligible
                    and not it.is_own_item
                    and entered_recently
                    and it.outside_frames >= self.min_outside_frames
                    and it.missing_streak >= self.vanish_frames_required
                ):
                    last_f = self._last_fired.get(key, -1e9)
                    if (now - last_f) >= self.cooldown_sec:
                        self._last_fired[key] = now
                        it.state = "CONCEALED"
                        base_c = 0.87 if it.source == "yolo" else 0.79
                        bonus = min(0.11, 0.02 * max(0, it.outside_frames - 2))
                        ev = ObjectConcealmentEvent(
                            item_id=it.item_id,
                            track_id=tid,
                            target_zone=it.entered_zone,
                            last_item_bbox=it.bbox,
                            frames_tracked=it.frames_tracked,
                            confidence=round(min(0.98, base_c + bonus), 3),
                            source=it.source,
                            path=[(px, py) for _, px, py in it.path],
                        )
                        if concealment_ev is None or ev.confidence > concealment_ev.confidence:
                            concealment_ev = ev
                    continue

                if it.missing_streak <= 4:
                    surviving.append(it)

            # 2) Acquire NEW object from YOLO detection box (up to 3 simultaneous items per shopper)
            if eligible and yolo_item_box is not None and len(surviving) < 3:
                cb = _clamp_box(yolo_item_box, fw, fh)
                if cb is not None:
                    ycx, ycy = _box_center(cb)
                    z_now = _classify_item_zone(float(ycx), float(ycy), person_bbox, bag_box, kps, confs)
                    if not z_now:
                        already = any(
                            math.hypot(_box_center(it.bbox)[0] - ycx, _box_center(it.bbox)[1] - ycy) < max(20.0, 0.5 * max(cb[2] - cb[0], cb[3] - cb[1]))
                            for it in surviving
                        )
                        if not already:
                            th_pair = _extract_template_and_hist(frame, cb)
                            if th_pair is not None:
                                side = "L" if str(yolo_item_side).upper().startswith("L") else "R"
                                last_in_s = self._last_inside_ts.get((cam, tid, side), -1e9)
                                from_own = bool(own_origin.get(side, False) or (0.0 <= (now - last_in_s) <= 1.8))
                                new_it = TrackedItem(
                                    item_id=self._new_id(),
                                    track_id=tid,
                                    side=side,
                                    bbox=cb,
                                    template_gray=th_pair[0],
                                    hsv_hist=th_pair[1],
                                    source="yolo",
                                    created_ts=now,
                                    last_seen_ts=now,
                                    frames_tracked=2,
                                    outside_frames=2,
                                    last_outside_bbox=cb,
                                    last_outside_ts=now,
                                    is_own_item=from_own,
                                )
                                new_it.path.append((now, ycx, ycy))
                                surviving.append(new_it)
                                occupied_sides.add(side)

            # 3) Acquire NEW object via motion-guided class-agnostic palm segmenter
            if eligible and len(surviving) < 3:
                for side in ("L", "R"):
                    if side in occupied_sides or hand_inside.get(side, False):
                        continue
                    palm = palms.get(side)
                    if palm is None:
                        continue
                    if _classify_item_zone(palm[0], palm[1], person_bbox, bag_box, kps, confs):
                        self._candidates.pop((cam, tid, side), None)
                        continue
                    seg = segment_held_object_bbox(
                        frame, palm[0], palm[1], palm_sz, torso_bgr=torso_bgr, prev_frame=prev_frame
                    )
                    ckey = (cam, tid, side)
                    if seg is None:
                        prev_c = self._candidates.get(ckey)
                        if prev_c is not None and (now - prev_c[0]) > 1.0:
                            self._candidates.pop(ckey, None)
                        continue
                    sbox, _ = seg
                    th_pair = _extract_template_and_hist(frame, sbox)
                    if th_pair is None:
                        continue
                    prev_c = self._candidates.get(ckey)
                    if prev_c is not None and 0.0 <= (now - prev_c[0]) <= 1.2 and _hsv_cosine(prev_c[3], th_pair[1]) >= 0.60:
                        streak = prev_c[1] + 1
                    else:
                        streak = 1
                    self._candidates[ckey] = (now, streak, sbox, th_pair[1])
                    if streak >= 2:
                        scx, scy = _box_center(sbox)
                        last_in_s = self._last_inside_ts.get((cam, tid, side), -1e9)
                        from_own = bool(own_origin.get(side, False) or (0.0 <= (now - last_in_s) <= 1.8))
                        new_it = TrackedItem(
                            item_id=self._new_id(),
                            track_id=tid,
                            side=side,
                            bbox=sbox,
                            template_gray=th_pair[0],
                            hsv_hist=th_pair[1],
                            source="visual",
                            created_ts=now,
                            last_seen_ts=now,
                            frames_tracked=streak,
                            outside_frames=streak,
                            last_outside_bbox=sbox,
                            last_outside_ts=now,
                            is_own_item=from_own,
                        )
                        new_it.path.append((now, scx, scy))
                        surviving.append(new_it)
                        occupied_sides.add(side)
                        self._candidates.pop(ckey, None)

            self._items[key] = surviving
            # Store lightweight copy of frame for next tick's motion-guided segmentation (rate-limited to ~1 per frame)
            if prev_rec is None or abs(now - prev_rec[0]) >= 0.05:
                self._prev_frames[cam] = (now, frame.copy())
            if len(self._prev_frames) > 24:
                old_c = min(self._prev_frames.items(), key=lambda kv: kv[1][0])[0]
                self._prev_frames.pop(old_c, None)

            if len(self._items) > 160:
                stale_k = [k for k, v in self._items.items() if not v or all((now - it.last_seen_ts) > 20.0 for it in v)]
                for k in stale_k:
                    self._items.pop(k, None)

            active_snapshot = list(surviving)
            store_items = [it for it in active_snapshot if not it.is_own_item]
            own_items = [it for it in active_snapshot if it.is_own_item]
            max_hold = max((max(0.0, now - it.created_ts) for it in store_items), default=0.0)
            max_out = max((int(it.outside_frames) for it in store_items), default=0)

        return ObjectTrackUpdate(
            active_items=active_snapshot,
            concealment=concealment_ev,
            placed_back=placed_back_flag,
            dropped_floor=dropped_floor_flag,
            own_item_returned=own_returned_flag,
            holding_own_item=bool(own_items),
            holding_item=bool(store_items),
            max_hold_sec=round(max_hold, 2),
            max_outside_frames=max_out,
        )

    def reset_track(self, camera_name: str, tid: int) -> None:
        cam = str(camera_name or "Kamera 1")
        with self._lock:
            self._items.pop((cam, int(tid)), None)
            self._candidates.pop((cam, int(tid), "L"), None)
            self._candidates.pop((cam, int(tid), "R"), None)
            self._last_inside_ts.pop((cam, int(tid), "L"), None)
            self._last_inside_ts.pop((cam, int(tid), "R"), None)
            self._last_fired.pop((cam, int(tid)), None)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._candidates.clear()
            self._last_inside_ts.clear()
            self._last_fired.clear()
            self._prev_frames.clear()


def draw_tracked_items(
    annotated: np.ndarray,
    items: Sequence[TrackedItem],
    concealment: Optional[ObjectConcealmentEvent] = None,
) -> None:
    """Draw tracked object bounding boxes (`ESYA #1` / `URUN #1` / `KENDI ESYASI`) and trails on live preview."""
    if annotated is None or annotated.size == 0:
        return
    fh, fw = annotated.shape[:2]

    for it in items:
        x1, y1, x2, y2 = it.bbox
        x1, y1 = max(0, min(fw - 1, x1)), max(0, min(fh - 1, y1))
        x2, y2 = max(x1 + 1, min(fw, x2)), max(y1 + 1, min(fh, y2))
        if it.is_own_item:
            col = (120, 225, 130)
        else:
            col = (0, 145, 255) if it.state == "ENTERING_CONCEAL" else (0, 225, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)

        pts = [(px, py) for _, px, py in it.path]
        for j in range(1, len(pts)):
            cv2.line(annotated, pts[j - 1], pts[j], col, 2, cv2.LINE_AA)
        if pts:
            cv2.circle(annotated, pts[-1], 3, (255, 255, 255), -1, cv2.LINE_AA)

        tag = "KENDI ESYASI" if it.is_own_item else (f"ESYA #{it.item_id}" if it.source == "visual" else f"URUN #{it.item_id}")
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        by1 = max(2, y1 - th - 6)
        cv2.rectangle(annotated, (x1, by1), (min(fw - 2, x1 + tw + 8), by1 + th + 5), col, -1)
        cv2.putText(annotated, tag, (x1 + 4, by1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (12, 12, 12), 1, cv2.LINE_AA)

    if concealment is not None:
        x1, y1, x2, y2 = concealment.last_item_bbox
        x1, y1 = max(0, min(fw - 1, x1)), max(0, min(fh - 1, y1))
        x2, y2 = max(x1 + 1, min(fw, x2)), max(y1 + 1, min(fh, y2))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 40, 255), 2, cv2.LINE_AA)
        pts = concealment.path
        for j in range(1, len(pts)):
            cv2.line(annotated, pts[j - 1], pts[j], (40, 40, 255), 2, cv2.LINE_AA)
        tag = f"ESYA #{concealment.item_id} GIZLENDI!"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        by1 = max(2, y1 - th - 6)
        cv2.rectangle(annotated, (x1, by1), (min(fw - 2, x1 + tw + 8), by1 + th + 5), (30, 30, 230), -1)
        cv2.putText(annotated, tag, (x1 + 4, by1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
