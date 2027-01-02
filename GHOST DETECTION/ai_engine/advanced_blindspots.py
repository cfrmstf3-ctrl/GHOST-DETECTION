"""Retail Detection Blindspot Guards (`advanced_blindspots.py`).

Pure OpenCV / NumPy / stdlib micro-engines (<0.25 ms total CPU/frame, zero extra model RAM)
closing the remaining real-world retail blindspots:

  1. `StrollerAndCartDropDetector`:
     Catches shoppers dropping unpaid merchandise downward into a baby stroller (`bebek arabasi`),
     personal shopping trolley (`pazar arabasi`), or low personal carry bag below hip level
     after shelf/item interaction (while excluding open store baskets).
  2. `GlassReflectionGuard`:
     Detects mirrored ghost-person tracks inside storefront / cooler glass reflections
     (same-frame vertical band + height match + high clothing similarity + lower specular contrast)
     so glass reflections never spawn duplicate false alarms or waste Gemini VLM quota.
  3. `wants_small_item_hd_grab`:
     Triggers on-demand 1080p/4K RTSP Main-Stream HD snapshot capture for small-item / palm
     concealment cues (cosmetics, razors, candy) even at mid-range heights (< 60% frame height).
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Dict, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from own_item_shield import (
    KP_L_WRIST,
    KP_R_WRIST,
    compute_body_geometry,
)

BBox = Tuple[int, int, int, int]


def _kp_valid_pt(
    kps: Optional[np.ndarray], confs: Optional[np.ndarray], idx: int, min_conf: float = 0.26
) -> Optional[Tuple[float, float]]:
    if kps is None or confs is None or len(kps) <= idx or len(confs) <= idx:
        return None
    if float(confs[idx]) < min_conf:
        return None
    x, y = float(kps[idx][0]), float(kps[idx][1])
    return (x, y) if (x > 1.0 and y > 1.0) else None


# ---------------------------------------------------------------------------
# 1. Stroller / Personal Trolley / Low Bag Drop-In Detector
# ---------------------------------------------------------------------------

@dataclass
class StrollerDropEvent:
    track_id: int
    side: str
    drop_depth_th: float
    confidence: float


@dataclass
class _StrollerHandMem:
    high_ts: float = -1e9
    high_xy: Tuple[float, float] = (0.0, 0.0)
    low_frames: int = 0
    last_fired: float = -1e9


class StrollerAndCartDropDetector:
    """Detects dropping unpaid store items downward into a stroller, personal trolley, or low bag.

    Pattern:
      - Shopper had recent shelf/item interaction (`had_shelf_or_item=True`) and is NOT at cashier
        and NOT dropping into an open store basket (`in_store_basket=False`).
      - Wrist starts at mid/upper torso or shelf level (`y <= bot_y + 0.05 * torso_h`),
        then plunges downward (`dy >= 0.34 * torso_h`) into the low stroller/trolley/bag zone
        (`y >= bot_y + 0.22 * torso_h`, horizontally beside or in front of torso within `1.25 * torso_w`)
        and pauses briefly (>= 2 frames or inside a detected low bag/luggage box) before rising back.
    NEVER fires a raw alarm — only nominates a silent Cloud VLM check (`stroller_cart_conceal`).
    """

    def __init__(self, *, cooldown_sec: float = 12.0) -> None:
        self.cooldown_sec = float(cooldown_sec)
        self._lock = threading.Lock()
        self._mem: Dict[Tuple[str, int, str], _StrollerHandMem] = {}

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
        in_store_basket: bool = False,
        low_container_box: Optional[BBox] = None,
        eligible: bool = True,
    ) -> Optional[StrollerDropEvent]:
        if not eligible or not had_shelf_or_item or in_store_basket or kps is None or confs is None:
            return None
        geom = compute_body_geometry(kps, confs, bbox)
        torso_h = max(12.0, float(geom.torso_h))
        torso_w = max(10.0, float(geom.torso_w))
        cx = float(geom.center_xy[0])
        cam = str(camera_name or "Kamera 1")
        tid = int(track_id)
        fired: Optional[StrollerDropEvent] = None

        with self._lock:
            for side, w_idx in (("L", KP_L_WRIST), ("R", KP_R_WRIST)):
                wpt = _kp_valid_pt(kps, confs, w_idx)
                if wpt is None:
                    continue
                wx, wy = wpt
                key = (cam, tid, side)
                m = self._mem.setdefault(key, _StrollerHandMem())
                if now < m.high_ts or now < m.last_fired:
                    m = _StrollerHandMem()
                    self._mem[key] = m

                # High/carry start point (chest/shelf/waist-above level)
                if wy <= geom.bot_y + 0.05 * torso_h:
                    m.high_ts = now
                    m.high_xy = wpt
                    m.low_frames = 0
                    continue

                # Low stroller/trolley/personal-bag drop zone (below hips, within reachable lateral span)
                in_low_box = (
                    low_container_box is not None
                    and low_container_box[0] - 0.15 * torso_w <= wx <= low_container_box[2] + 0.15 * torso_w
                    and low_container_box[1] - 0.10 * torso_h <= wy <= low_container_box[3] + 0.15 * torso_h
                )
                in_low_reach = (
                    wy >= geom.bot_y + 0.24 * torso_h
                    and abs(wx - cx) <= 1.35 * torso_w
                    and (abs(wx - cx) >= 0.28 * torso_w or in_low_box)
                )
                if in_low_reach and 0.08 <= (now - m.high_ts) <= 2.4:
                    dy_th = (wy - m.high_xy[1]) / torso_h
                    if dy_th >= (0.28 if in_low_box else 0.38):
                        m.low_frames += 1
                        need = 1 if in_low_box else 2
                        if m.low_frames >= need and (now - m.last_fired) >= self.cooldown_sec:
                            m.last_fired = now
                            m.high_ts = -1e9
                            m.low_frames = 0
                            conf = min(0.92, 0.68 + min(0.22, dy_th * 0.28) + (0.08 if in_low_box else 0.0))
                            fired = StrollerDropEvent(
                                track_id=tid,
                                side=side,
                                drop_depth_th=round(dy_th, 3),
                                confidence=round(conf, 3),
                            )
                else:
                    m.low_frames = 0

            if len(self._mem) > 200:
                self._mem.pop(next(iter(self._mem)), None)
        return fired

    def reset_track(self, camera_name: str, tid: int) -> None:
        cam = str(camera_name or "Kamera 1")
        with self._lock:
            self._mem.pop((cam, int(tid), "L"), None)
            self._mem.pop((cam, int(tid), "R"), None)


# ---------------------------------------------------------------------------
# 2. Glass / Cooler / Mirror Reflection Ghost-Track Guard
# ---------------------------------------------------------------------------

def _box_edge_contrast(frame: np.ndarray, bbox: BBox) -> float:
    """Fast edge sharpness/contrast proxy (<0.05 ms): glass reflections have markedly lower contrast."""
    fh, fw = frame.shape[:2]
    x1 = max(0, min(fw - 1, int(bbox[0])))
    y1 = max(0, min(fh - 1, int(bbox[1])))
    x2 = max(x1 + 1, min(fw, int(bbox[2])))
    y2 = max(y1 + 1, min(fh, int(bbox[3])))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return 0.0
    small = cv2.resize(crop, (24, 32), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


class GlassReflectionGuard:
    """Identifies probable glass/fridge mirror reflections in a multi-person frame (<0.15 ms).

    Flags track B as a reflection ghost of real track A ONLY when ALL hold:
      1) Same frame, distinct non-overlapping boxes (`IoU < 0.15`),
      2) Nearly identical height (within 18%) and vertical top/bottom alignment (within 12% height),
      3) Very high clothing HSV similarity (`dot >= 0.80`),
      4) Box B is clearly lower-contrast/fainter than A (`contrast_B <= 0.58 * contrast_A`),
         characteristic of glass/refrigerator-door specular reflection.
    """

    def find_reflection_tids(
        self,
        frame: np.ndarray,
        people: Sequence[Tuple[int, BBox, Optional[np.ndarray]]],
    ) -> Set[int]:
        if frame is None or frame.size == 0 or len(people) < 2:
            return set()
        # Cap pair comparisons in huge crowds (check up to 20 closest/largest pairs)
        cand = list(people[:20])
        contrasts: Dict[int, float] = {}
        ghosts: Set[int] = set()
        n = len(cand)
        for i in range(n):
            tid_a, ba, ha = cand[i]
            if ha is None or tid_a in ghosts:
                continue
            ha_h = max(1.0, float(ba[3] - ba[1]))
            ha_w = max(1.0, float(ba[2] - ba[0]))
            for j in range(i + 1, n):
                tid_b, bb, hb = cand[j]
                if hb is None or tid_b in ghosts:
                    continue
                hb_h = max(1.0, float(bb[3] - bb[1]))
                hb_w = max(1.0, float(bb[2] - bb[0]))
                # 1) Height and vertical Y-band alignment
                h_ratio = min(ha_h, hb_h) / max(ha_h, hb_h)
                if h_ratio < 0.82:
                    continue
                avg_h = 0.5 * (ha_h + hb_h)
                if abs(float(ba[1] - bb[1])) > 0.12 * avg_h or abs(float(ba[3] - bb[3])) > 0.14 * avg_h:
                    continue
                # 2) Separate boxes (not overlapping duplicate detection)
                ix1, iy1 = max(ba[0], bb[0]), max(ba[1], bb[1])
                ix2, iy2 = min(ba[2], bb[2]), min(ba[3], bb[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter > 0.15 * min(ha_h * ha_w, hb_h * hb_w):
                    continue
                # 3) Horizontal proximity (reflections sit beside the person across a nearby glass plane)
                cxa = 0.5 * (ba[0] + ba[2])
                cxb = 0.5 * (bb[0] + bb[2])
                if abs(cxa - cxb) > 3.8 * max(ha_w, hb_w):
                    continue
                # 4) High clothing HSV similarity
                sim = float(np.dot(ha, hb))
                if sim < 0.80:
                    continue
                # 5) Glass reflection contrast drop (fainter ghost vs crisp real shopper)
                ca = contrasts.setdefault(tid_a, _box_edge_contrast(frame, ba))
                cb = contrasts.setdefault(tid_b, _box_edge_contrast(frame, bb))
                if max(ca, cb) < 25.0:
                    continue
                if cb <= 0.58 * ca:
                    ghosts.add(int(tid_b))
                elif ca <= 0.58 * cb:
                    ghosts.add(int(tid_a))
                    break
        return ghosts


# ---------------------------------------------------------------------------
# 3. Small-Item / Palm Concealment On-Demand HD Main-Stream Decision Helper
# ---------------------------------------------------------------------------

SMALL_ITEM_HD_TRIGGERS = frozenset({
    "object_tracked_conceal",
    "item_vanish_conceal",
    "fast_snatch_conceal",
    "stroller_cart_conceal",
    "pocket_insert",
    "open_bag_drop",
    "package_tamper_detag",
})


def wants_small_item_hd_grab(
    trigger_kind: str,
    *,
    distant_cctv: bool,
    bbox_height_frac: float,
    cam_source: str,
    frame_width: int,
) -> bool:
    """True when grabbing 1 native 1080p/4K RTSP Main-Stream HD frame will sharpen tiny items/palms."""
    if not str(cam_source or "").lower().startswith("rtsp://"):
        return False
    if int(frame_width) > 720:
        return False
    if distant_cctv:
        return True
    return str(trigger_kind or "") in SMALL_ITEM_HD_TRIGGERS and float(bbox_height_frac) < 0.60
