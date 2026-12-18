"""Supervision-style real-time visual overlay renderer for Ghost Detection.

Draws the exact retail behavioral AI visual language on live CCTV frames:
  1. Pixel-level semi-transparent Instance Segmentation masks (green/blue/teal for
     Normal shoppers, amber for Suspicious/Reaching, vivid RED for Item in pocket).
  2. COCO-17 Human Pose skeleton lines & joint dots, highlighting wrist-to-pocket
     interaction links and pocket target zone when active.
  3. Crisp corner-bracketed bounding boxes + stacked top pill badges:
       - Top badge 1: Activity (`ID:3 | Walking`, `Standing`, `Reaching`)
       - Top badge 2: Behavioral status (`Normal` [green] -> `Item in pocket 96%` [RED])
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

# COCO-17 skeleton limb pairs
SKELETON_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),          # Head
    (5, 6), (5, 11), (6, 12), (11, 12),      # Torso
    (5, 7), (7, 9),                          # Left arm
    (6, 8), (8, 10),                         # Right arm
    (11, 13), (13, 15),                      # Left leg
    (12, 14), (14, 16),                      # Right leg
)
ARM_EDGES = {(5, 7), (7, 9), (6, 8), (8, 10)}

# Distinct calm normal mask colors per person ID (BGR)
NORMAL_MASK_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (115, 220, 85),   # Emerald green
    (230, 175, 60),   # Sky blue
    (180, 215, 70),   # Mint teal
    (215, 140, 85),   # Cool azure
)

COLOR_GREEN = (75, 220, 95)
COLOR_AMBER = (0, 180, 255)
COLOR_RED = (40, 40, 255)
COLOR_BLUE = (240, 175, 55)
COLOR_WHITE = (248, 250, 255)
COLOR_DARK = (18, 22, 32)


def draw_instance_mask(
    canvas: np.ndarray,
    mask: Optional[np.ndarray],
    color: Tuple[int, int, int],
    alpha: float = 0.34,
) -> None:
    """Blend a pixel-level boolean/uint8 segmentation mask onto `canvas` in-place with contour."""
    if mask is None:
        return
    h, w = canvas.shape[:2]
    m = mask
    if m.shape[0] != h or m.shape[1] != w:
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    binary = m > 0
    if not np.any(binary):
        return

    # Fast ROI-only blending (avoids full-frame memory copies on CPU)
    ys, xs = np.where(binary)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    roi = canvas[y1:y2, x1:x2]
    sub_mask = binary[y1:y2, x1:x2]
    col_arr = np.array(color, dtype=np.float32)
    roi[sub_mask] = (roi[sub_mask].astype(np.float32) * (1.0 - alpha) + col_arr * alpha).astype(np.uint8)

    # Crisp mask silhouette contour
    m_u8 = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    m_u8[sub_mask] = 255
    contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(roi, contours, -1, color, 1, cv2.LINE_AA)


def draw_skeleton(
    canvas: np.ndarray,
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    alert_state: str = "normal",
    pocket_box: Optional[Tuple[int, int, int, int]] = None,
    min_conf: float = 0.30,
) -> None:
    """Draw COCO-17 skeleton limbs, joints, and active hand-pocket interaction link."""
    if kps is None or len(kps) < 13:
        return
    cf = confs if confs is not None else np.ones(len(kps), dtype=np.float32)

    base_bone = COLOR_RED if alert_state == "alert" else (COLOR_AMBER if alert_state == "suspicious" else (210, 245, 220))
    arm_highlight = COLOR_RED if alert_state == "alert" else (COLOR_AMBER if alert_state == "suspicious" else (120, 255, 180))

    # Optional subtle pocket interaction band when hand is near/in pocket
    if pocket_box is not None and alert_state in ("alert", "suspicious"):
        px1, py1, px2, py2 = pocket_box
        cv2.rectangle(canvas, (px1, py1), (px2, py2), COLOR_RED if alert_state == "alert" else COLOR_AMBER, 1, cv2.LINE_AA)

    for a, b in SKELETON_EDGES:
        if a >= len(kps) or b >= len(kps):
            continue
        if float(cf[a]) < min_conf or float(cf[b]) < min_conf:
            continue
        xa, ya = int(round(float(kps[a][0]))), int(round(float(kps[a][1])))
        xb, yb = int(round(float(kps[b][0]))), int(round(float(kps[b][1])))
        if xa <= 1 or ya <= 1 or xb <= 1 or yb <= 1:
            continue
        col = arm_highlight if (a, b) in ARM_EDGES else base_bone
        thick = 2 if (a, b) in ARM_EDGES else 1
        cv2.line(canvas, (xa, ya), (xb, yb), col, thick, cv2.LINE_AA)

    for idx in range(min(17, len(kps))):
        if float(cf[idx]) < min_conf:
            continue
        x, y = int(round(float(kps[idx][0]))), int(round(float(kps[idx][1])))
        if x <= 1 or y <= 1:
            continue
        is_wrist = idx in (9, 10)
        r = 4 if is_wrist else 2
        jcol = COLOR_RED if (is_wrist and alert_state == "alert") else (COLOR_AMBER if is_wrist else COLOR_WHITE)
        cv2.circle(canvas, (x, y), r, jcol, -1, cv2.LINE_AA)


def _draw_pill(
    canvas: np.ndarray,
    text: str,
    x: int,
    y_bottom: int,
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = COLOR_WHITE,
    font_scale: float = 0.48,
    thickness: int = 1,
) -> int:
    """Draw a compact solid pill label ending at `y_bottom`; returns top y coordinate."""
    h, w = canvas.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    pad_x, pad_y = 7, 4
    box_w = tw + pad_x * 2
    box_h = th + baseline + pad_y * 2
    x1 = max(2, min(w - box_w - 2, x))
    y2 = max(box_h + 2, min(h - 2, y_bottom))
    y1 = y2 - box_h
    x2 = min(w - 2, x1 + box_w)

    cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_color, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        text,
        (x1 + pad_x, y2 - pad_y - baseline + 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )
    return y1


def draw_person_overlay(
    canvas: np.ndarray,
    bbox: Tuple[int, int, int, int],
    track_id: int,
    activity_label: str,
    status_label: str,
    alert_state: str = "normal",
    mask: Optional[np.ndarray] = None,
    kps: Optional[np.ndarray] = None,
    confs: Optional[np.ndarray] = None,
    pocket_box: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    """Render full Supervision-style person overlay: mask + skeleton + corner box + stacked pills."""
    x1, y1, x2, y2 = bbox
    if alert_state == "alert":
        box_color = COLOR_RED
        mask_color = COLOR_RED
        pill_bg = (30, 30, 225)
    elif alert_state == "suspicious":
        box_color = COLOR_AMBER
        mask_color = COLOR_AMBER
        pill_bg = (10, 140, 225)
    elif alert_state == "staff":
        box_color = COLOR_BLUE
        mask_color = COLOR_BLUE
        pill_bg = (190, 120, 30)
    else:
        box_color = COLOR_GREEN
        mask_color = NORMAL_MASK_PALETTE[int(track_id) % len(NORMAL_MASK_PALETTE)]
        pill_bg = (40, 155, 65)

    # 1) Pixel-level segmentation mask
    if mask is not None:
        draw_instance_mask(canvas, mask, mask_color, alpha=0.38 if alert_state == "alert" else 0.28)

    # 2) Skeleton lines & wrist-pocket highlight
    if kps is not None:
        draw_skeleton(canvas, kps, confs, alert_state=alert_state, pocket_box=pocket_box)

    # 3) Bounding box with crisp corner accents
    thick = 3 if alert_state == "alert" else 2
    cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, thick, cv2.LINE_AA)
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    clen = max(8, min(22, int(min(bw, bh) * 0.20)))
    ct = thick + 1
    for (cx, cy, dx, dy) in (
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ):
        cv2.line(canvas, (cx, cy), (cx + dx * clen, cy), COLOR_WHITE, ct, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy), (cx, cy + dy * clen), COLOR_WHITE, ct, cv2.LINE_AA)

    # 4) Stacked top badges: status pill directly above bbox, activity pill above that
    top_y = _draw_pill(canvas, status_label, x1, y1 - 3, pill_bg, COLOR_WHITE, font_scale=0.50, thickness=2 if alert_state == "alert" else 1)
    if activity_label:
        act_text = f"ID:{track_id} | {activity_label}"
        _draw_pill(canvas, act_text, x1, top_y - 3, COLOR_DARK, COLOR_WHITE, font_scale=0.44, thickness=1)
