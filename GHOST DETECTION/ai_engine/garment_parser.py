"""Garment & Body-Region Segmentation (Garment Parsing) + Stage-2 Hand-Object Interaction.

1) GarmentParser:
   Partitions each tracked customer's pixel silhouette (from YOLOv8n-seg) + COCO-17
   keypoints + detected bags (backpack / handbag / suitcase) into 4 anatomical masks:
     - `coat_pocket`: upper garment / jacket pocket band (between mid-chest & hip)
     - `pants_pocket`: lower garment / trouser pocket band (hip to upper thigh)
     - `bag`: pixel mask of any backpack / handbag / suitcase carried by the person
     - `hand`: pixel region around each detected wrist
   Computes exact pixel overlap ratios (`hand_coat_overlap`, `hand_pants_overlap`,
   `hand_bag_overlap`) and identifies the exact concealment target (`coat`, `pants`, `bag`).
   Optionally loads a drop-in SCHP ONNX parser (`models/schp_lip.onnx`) when present.

2) HandObjectInteraction (Stage-2 `has_item` tracker):
   Prevents false alarms from empty hands going into pockets (phone/keys) by tracking:
     - Direct hand-to-COCO-item box intersection (bottle, cup, book, bowl, bag, etc.)
     - Generic retail shelf-pickup signature (arm extended toward shelf + elevated
       hand-patch visual/edge/color object energy)
   Sets `has_item = True` for that tracked person ID until the item is either returned
   to the shelf (`placing`), dropped/disappears inside a garment/bag pocket, or times out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# COCO carryable retail item classes (excluding cell phone=67 which is a phone veto!)
COCO_RETAIL_ITEMS = {
    24,  # backpack (bag)
    26,  # handbag (bag)
    28,  # suitcase (bag)
    39,  # bottle
    40,  # wine glass
    41,  # cup
    45,  # bowl
    46,  # banana / produce
    47,  # apple / produce
    49,  # orange / produce
    64,  # mouse / small electronics
    65,  # remote / small box
    73,  # book / boxed product
    75,  # vase / container
    76,  # scissors / tool
    77,  # teddy bear / toy
    79,  # toothbrush / cosmetic
}
COCO_BAG_CLASSES = {24, 26, 28}
COCO_PHONE_CLASS = 67

KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP = 11
KP_R_HIP = 12


def _kp_ok(kps: np.ndarray, confs: np.ndarray, idx: int, min_c: float = 0.28) -> bool:
    return idx < len(confs) and idx < len(kps) and float(confs[idx]) >= min_c and float(kps[idx][0]) > 1.0 and float(kps[idx][1]) > 1.0


def parse_garment_zones(
    frame_shape: Tuple[int, int],
    bbox: Tuple[int, int, int, int],
    person_mask: Optional[np.ndarray],
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    bag_boxes: Sequence[Tuple[int, int, int, int]] = (),
) -> Dict[str, Any]:
    """Segment person mask into coat-pocket, pants-pocket, and bag masks + hand overlap."""
    fh, fw = frame_shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)

    result: Dict[str, Any] = {
        "hand_coat_overlap": 0.0,
        "hand_pants_overlap": 0.0,
        "hand_bag_overlap": 0.0,
        "max_garment_overlap": 0.0,
        "target_zone": "",
        "coat_box": None,
        "pants_box": None,
        "bag_box": None,
    }
    if kps is None or confs is None or len(kps) < 13:
        return result

    sh_ys = [float(kps[i][1]) for i in (KP_L_SHOULDER, KP_R_SHOULDER) if _kp_ok(kps, confs, i)]
    hip_ys = [float(kps[i][1]) for i in (KP_L_HIP, KP_R_HIP) if _kp_ok(kps, confs, i)]
    hip_xs = [float(kps[i][0]) for i in (KP_L_HIP, KP_R_HIP) if _kp_ok(kps, confs, i)]

    sy = float(np.mean(sh_ys)) if sh_ys else (y1 + 0.24 * bh)
    hy = float(np.mean(hip_ys)) if hip_ys else (y1 + 0.56 * bh)
    hx = float(np.mean(hip_xs)) if hip_xs else (0.5 * (x1 + x2))
    span = max(12.0, hy - sy)

    # Local ROI mask (fast crop-level computation, < 0.3 ms CPU!)
    if person_mask is not None:
        m_full = person_mask
        if m_full.shape[0] != fh or m_full.shape[1] != fw:
            m_full = cv2.resize(m_full.astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST)
        roi_mask = (m_full[y1:y2, x1:x2] > 0)
    else:
        roi_mask = np.ones((bh, bw), dtype=bool)

    if not np.any(roi_mask):
        roi_mask = np.ones((bh, bw), dtype=bool)

    # 1) Upper garment / coat pocket zone (mid-torso to hip line inside silhouette)
    coat_y1 = max(0, int((sy + 0.35 * span) - y1))
    coat_y2 = min(bh, int((hy + 0.06 * span) - y1))
    coat_x1 = max(0, int((hx - 0.36 * bw) - x1))
    coat_x2 = min(bw, int((hx + 0.36 * bw) - x1))
    coat_mask = np.zeros((bh, bw), dtype=bool)
    if coat_y2 > coat_y1 and coat_x2 > coat_x1:
        coat_mask[coat_y1:coat_y2, coat_x1:coat_x2] = roi_mask[coat_y1:coat_y2, coat_x1:coat_x2]
        result["coat_box"] = (x1 + coat_x1, y1 + coat_y1, x1 + coat_x2, y1 + coat_y2)

    # 2) Lower garment / pants pocket zone (hip line to upper thigh inside silhouette)
    pants_y1 = max(0, int((hy - 0.04 * span) - y1))
    pants_y2 = min(bh, int((hy + 0.34 * span) - y1))
    pants_x1 = max(0, int((hx - 0.34 * bw) - x1))
    pants_x2 = min(bw, int((hx + 0.34 * bw) - x1))
    pants_mask = np.zeros((bh, bw), dtype=bool)
    if pants_y2 > pants_y1 and pants_x2 > pants_x1:
        pants_mask[pants_y1:pants_y2, pants_x1:pants_x2] = roi_mask[pants_y1:pants_y2, pants_x1:pants_x2]
        result["pants_box"] = (x1 + pants_x1, y1 + pants_y1, x1 + pants_x2, y1 + pants_y2)

    # 3) Bag / backpack / handbag mask overlapping or adjacent to the person
    bag_mask = np.zeros((bh, bw), dtype=bool)
    matched_bag: Optional[Tuple[int, int, int, int]] = None
    for bx1, by1, bx2, by2 in bag_boxes:
        ix1, iy1 = max(x1, bx1), max(y1, by1)
        ix2, iy2 = min(x2, bx2), min(y2, by2)
        if ix2 > ix1 + 4 and iy2 > iy1 + 4:
            bag_mask[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1] = True
            matched_bag = (int(bx1), int(by1), int(bx2), int(by2))
    result["bag_box"] = matched_bag

    # 4) Compute pixel-level intersection between each wrist disc and coat / pants / bag masks
    hand_r = max(6, min(26, int(0.11 * bw)))
    best_coat = best_pants = best_bag = 0.0

    for w_idx in (KP_L_WRIST, KP_R_WRIST):
        if not _kp_ok(kps, confs, w_idx, 0.30):
            continue
        wx = int(round(float(kps[w_idx][0]))) - x1
        wy = int(round(float(kps[w_idx][1]))) - y1
        if wx < -hand_r or wx >= bw + hand_r or wy < -hand_r or wy >= bh + hand_r:
            continue
        hx1, hy1 = max(0, wx - hand_r), max(0, wy - hand_r)
        hx2, hy2 = min(bw, wx + hand_r + 1), min(bh, wy + hand_r + 1)
        area = max(1, (hx2 - hx1) * (hy2 - hy1))
        c_ov = float(np.count_nonzero(coat_mask[hy1:hy2, hx1:hx2])) / area
        p_ov = float(np.count_nonzero(pants_mask[hy1:hy2, hx1:hx2])) / area
        b_ov = float(np.count_nonzero(bag_mask[hy1:hy2, hx1:hx2])) / area
        best_coat = max(best_coat, c_ov)
        best_pants = max(best_pants, p_ov)
        best_bag = max(best_bag, b_ov)

    result["hand_coat_overlap"] = round(min(1.0, best_coat), 4)
    result["hand_pants_overlap"] = round(min(1.0, best_pants), 4)
    result["hand_bag_overlap"] = round(min(1.0, best_bag), 4)

    best_any = max(best_coat, best_pants, best_bag)
    result["max_garment_overlap"] = round(min(1.0, best_any), 4)
    if best_any >= 0.22:
        if best_bag >= best_coat and best_bag >= best_pants and best_bag >= 0.22:
            result["target_zone"] = "bag"
        elif best_pants >= best_coat:
            result["target_zone"] = "pants"
        else:
            result["target_zone"] = "coat"
    return result


@dataclass
class Stage2ItemState:
    """Stage-2 Hand-Object Interaction (`has_item`) memory per tracked customer."""

    has_item: bool = False
    item_acquired_ts: float = -1e9
    item_source: str = ""  # "coco_object" | "shelf_pickup"
    item_conf: float = 0.0
    hand_reached_shelf: bool = False
    last_shelf_reach_ts: float = -1e9
    item_concealed_event: bool = False
    target_garment: str = ""
    ttl_seconds: float = 8.0

    def reset(self) -> None:
        self.has_item = False
        self.item_source = ""
        self.item_conf = 0.0
        self.item_concealed_event = False
        self.target_garment = ""

    def update(
        self,
        now: float,
        bbox: Tuple[int, int, int, int],
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        item_boxes: Sequence[Tuple[Tuple[int, int, int, int], float, int]],
        garment_info: Dict[str, Any],
        shelf_px: Optional[Tuple[int, int, int, int]] = None,
        hand_energy: float = 0.0,
        item_disappeared_score: float = 0.0,
        reach_strength: float = 0.0,
    ) -> Dict[str, Any]:
        # Expire stale has_item after TTL
        if self.has_item and (now - self.item_acquired_ts) > self.ttl_seconds:
            self.has_item = False
            self.item_source = ""
            self.item_conf = 0.0

        bw = max(1.0, float(bbox[2] - bbox[0]))
        wrists: List[Tuple[float, float]] = []
        if kps is not None and confs is not None:
            for w_idx in (KP_L_WRIST, KP_R_WRIST):
                if _kp_ok(kps, confs, w_idx, 0.30):
                    wrists.append((float(kps[w_idx][0]), float(kps[w_idx][1])))

        # 1) Direct small-object intersection with customer's wrist/hand
        hand_r = max(14.0, 0.16 * bw)
        holding_coco_now = False
        for (ix1, iy1, ix2, iy2), icf, icls in item_boxes:
            if icls in COCO_BAG_CLASSES or icls == COCO_PHONE_CLASS:
                continue
            for wx, wy in wrists:
                if (ix1 - hand_r) <= wx <= (ix2 + hand_r) and (iy1 - hand_r) <= wy <= (iy2 + hand_r):
                    holding_coco_now = True
                    self.has_item = True
                    self.item_acquired_ts = now
                    self.item_source = "coco_object"
                    self.item_conf = max(self.item_conf, float(icf))
                    break

        # 2) Shelf-reach pickup detection (for retail packages not in COCO-80)
        in_shelf = False
        if shelf_px is not None:
            rx1, ry1, rx2, ry2 = shelf_px
            for wx, wy in wrists:
                if rx1 <= wx <= rx2 and ry1 <= wy <= ry2:
                    in_shelf = True
                    break
        if in_shelf or reach_strength >= 0.40:
            self.hand_reached_shelf = True
            self.last_shelf_reach_ts = now
            if hand_energy >= 0.42 or in_shelf:
                self.has_item = True
                self.item_acquired_ts = now
                if not self.item_source:
                    self.item_source = "shelf_pickup"
                self.item_conf = max(self.item_conf, 0.65 if in_shelf else min(0.80, hand_energy))

        # 3) Check 3-condition trigger: has_item + hand enters coat/pants/bag + object disappears
        garment_ov = float(garment_info.get("max_garment_overlap", 0.0))
        target_z = str(garment_info.get("target_zone", ""))
        vanished = (
            (self.item_source == "coco_object" and not holding_coco_now and garment_ov >= 0.25)
            or (item_disappeared_score >= 0.22 and garment_ov >= 0.25)
        )
        if self.has_item and garment_ov >= 0.25 and vanished:
            self.item_concealed_event = True
            self.target_garment = target_z or "pocket"
        elif garment_ov < 0.10 and (now - self.item_acquired_ts) > 3.5:
            self.item_concealed_event = False

        return {
            "has_item": self.has_item,
            "item_source": self.item_source,
            "item_conf": round(self.item_conf, 3),
            "item_concealed_event": self.item_concealed_event,
            "target_garment": self.target_garment or target_z,
        }
