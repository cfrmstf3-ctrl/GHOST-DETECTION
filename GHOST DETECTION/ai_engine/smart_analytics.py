"""Lightweight Oxania-style smart retail analytics for Ghost Detection Pro.

Designed to run smoothly even on older dual-core CPUs (< 0.35 ms/frame total):
  1. Oxania Green Focus Circle & Dynamic Auto-Crop Zoom (PiP inset + evidence highlight)
  2. Fall / Faint Detection (aspect-ratio shift + head/shoulder drop + stillness)
  3. Store Foot-Point Density Heatmap (compact 64x36 float32 grid, optional homography)
  4. Old-PC Performance Profiles ("eco" | "balanced" | "pro")
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

# COCO-17 keypoint indices
KP_NOSE = 0
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP = 11
KP_R_HIP = 12

FALL_ALERT_MESSAGE = "Dusme / Bayilma tespit edildi! Acil kontrol edin."

# ---------------------------------------------------------------------------
# 1. Performance Profiles (Old-PC / Eco, Balanced, Pro)
# ---------------------------------------------------------------------------
PERFORMANCE_PROFILES: Dict[str, Dict[str, Any]] = {
    "eco": {
        "label": "Eski PC (Dusuk CPU)",
        "imgsz": 256,
        "process_every_n": 3,
        "dynamic_frame_skip": True,
        "draw_masks": False,
        "dual_stream_hand_crop": False,
        "heatmap_stride": 4,
        "stgcn_enabled": False,
        # Crowd scan: person detector on the full-resolution frame (long side in px, 0 = off). Finds
        # people too small for the pose network (down to ~5% of frame height) for tracking/counting.
        "crowd_scan_px": 960,
    },
    "balanced": {
        "label": "Standart (Onerilen)",
        # 448 px: on wide-angle store cameras a person is found in ~2x more frames than at 320 px.
        "imgsz": 448,
        "process_every_n": 2,
        "dynamic_frame_skip": True,
        "draw_masks": False,
        "dual_stream_hand_crop": False,
        "heatmap_stride": 2,
        "stgcn_enabled": True,
        "crowd_scan_px": 1280,
    },
    "pro": {
        "label": "Yuksek Kalite (Guclu PC)",
        "imgsz": 512,
        "process_every_n": 1,
        "dynamic_frame_skip": False,
        "draw_masks": False,
        "dual_stream_hand_crop": True,
        "heatmap_stride": 1,
        "stgcn_enabled": True,
        "crowd_scan_px": 1280,
    },
}


def resolve_performance_profile(profile: Optional[str]) -> Tuple[str, Dict[str, Any]]:
    key = str(profile or "balanced").strip().lower()
    if key in ("low", "old", "old_pc", "eski", "eco"):
        return "eco", dict(PERFORMANCE_PROFILES["eco"])
    if key in ("high", "max", "ultra", "pro"):
        return "pro", dict(PERFORMANCE_PROFILES["pro"])
    return "balanced", dict(PERFORMANCE_PROFILES["balanced"])


# ---------------------------------------------------------------------------
# 2. Oxania Green Focus Circle & Dynamic Auto-Crop Zoom
# ---------------------------------------------------------------------------
def compute_focus_point(
    bbox: Tuple[int, int, int, int],
    kps: Optional[np.ndarray] = None,
    confs: Optional[np.ndarray] = None,
    bag_box: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[int, int, int]:
    """Compute (cx, cy, radius) for the Oxania green target focus circle.

    Prioritizes active bag/pocket box -> wrist/hip midpoint -> upper-mid torso.
    """
    x1, y1, x2, y2 = bbox
    bw = max(12, x2 - x1)
    bh = max(12, y2 - y1)

    if bag_box is not None:
        bx1, by1, bx2, by2 = bag_box
        cx = int((bx1 + bx2) * 0.5)
        cy = int((by1 + by2) * 0.5)
        rad = max(22, min(72, int(max(bx2 - bx1, by2 - by1) * 0.65)))
        return cx, cy, rad

    if kps is not None and len(kps) >= 13:
        cf = confs if confs is not None else np.ones(len(kps), dtype=np.float32)
        wrists = []
        for idx in (KP_L_WRIST, KP_R_WRIST):
            if float(cf[idx]) > 0.25 and kps[idx][0] > 1 and kps[idx][1] > 1:
                wrists.append((float(kps[idx][0]), float(kps[idx][1])))
        hips = []
        for idx in (KP_L_HIP, KP_R_HIP):
            if float(cf[idx]) > 0.25 and kps[idx][0] > 1 and kps[idx][1] > 1:
                hips.append((float(kps[idx][0]), float(kps[idx][1])))

        if wrists and hips:
            # Pick wrist closest to hip/pocket region
            hx = sum(p[0] for p in hips) / len(hips)
            hy = sum(p[1] for p in hips) / len(hips)
            best_w = min(wrists, key=lambda w: (w[0] - hx) ** 2 + (w[1] - hy) ** 2)
            cx = int(best_w[0] * 0.65 + hx * 0.35)
            cy = int(best_w[1] * 0.65 + hy * 0.35)
            rad = max(24, min(68, int(min(bw, bh) * 0.28)))
            return cx, cy, rad
        if wrists:
            cx = int(wrists[0][0])
            cy = int(wrists[0][1])
            rad = max(24, min(64, int(min(bw, bh) * 0.26)))
            return cx, cy, rad

    cx = int((x1 + x2) * 0.5)
    cy = int(y1 + bh * 0.48)
    rad = max(24, min(68, int(min(bw, bh) * 0.30)))
    return cx, cy, rad


def draw_oxania_focus_circle(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    color: Tuple[int, int, int] = (75, 235, 95),
    pulse_phase: float = 0.0,
) -> None:
    """Draw a crisp Oxania-style green tactical focus circle + crosshair ticks."""
    h, w = canvas.shape[:2]
    cx = max(4, min(w - 5, int(cx)))
    cy = max(4, min(h - 5, int(cy)))
    r = max(14, int(radius))
    r_outer = r + 5 + int(round(3.0 * np.sin(pulse_phase)))

    # Subtle outer glow ring
    cv2.circle(canvas, (cx, cy), r_outer, (35, 165, 55), 1, cv2.LINE_AA)
    # Main crisp green focus circle
    cv2.circle(canvas, (cx, cy), r, color, 2, cv2.LINE_AA)
    # 4 tactical crosshair ticks
    tick = max(6, int(r * 0.26))
    cv2.line(canvas, (cx - r - tick, cy), (cx - r + 2, cy), color, 2, cv2.LINE_AA)
    cv2.line(canvas, (cx + r - 2, cy), (cx + r + tick, cy), color, 2, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy - r - tick), (cx, cy - r + 2), color, 2, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy + r - 2), (cx, cy + r + tick), color, 2, cv2.LINE_AA)
    # Center dot
    cv2.circle(canvas, (cx, cy), 3, color, -1, cv2.LINE_AA)


def render_oxania_focus_zoom(
    raw_frame: np.ndarray,
    annotated: np.ndarray,
    bbox: Tuple[int, int, int, int],
    track_id: int,
    kps: Optional[np.ndarray] = None,
    confs: Optional[np.ndarray] = None,
    bag_box: Optional[Tuple[int, int, int, int]] = None,
    now: float = 0.0,
    tag: str = "ODAK",
) -> Tuple[int, int, int]:
    """Draw Oxania green focus circle on `annotated` AND a magnified PiP zoom inset.

    Uses `raw_frame` for the crisp magnified crop so overlays don't blur when zoomed.
    Returns (cx, cy, radius).
    """
    fh, fw = annotated.shape[:2]
    cx, cy, rad = compute_focus_point(bbox, kps=kps, confs=confs, bag_box=bag_box)
    draw_oxania_focus_circle(annotated, cx, cy, rad, pulse_phase=now * 6.0)

    # Magnified PiP inset (compact 176x176 on 960px frame, scales cleanly on small frames)
    pip_size = max(112, min(184, int(min(fw, fh) * 0.30)))
    margin = 14
    # Place PiP on opposite horizontal side from the suspect so it never blocks them
    if cx < fw // 2:
        px1 = max(margin, fw - pip_size - margin)
    else:
        px1 = margin
    py1 = max(margin + 36, min(fh - pip_size - margin - 28, margin + 40))
    px2 = min(fw - 2, px1 + pip_size)
    py2 = min(fh - 2, py1 + pip_size)
    pw, ph = px2 - px1, py2 - py1
    if pw < 64 or ph < 64:
        return cx, cy, rad

    # High-res crop around focus point from raw_frame
    crop_half = max(48, int(rad * 2.1))
    sx1 = max(0, cx - crop_half)
    sy1 = max(0, cy - crop_half)
    sx2 = min(raw_frame.shape[1], cx + crop_half)
    sy2 = min(raw_frame.shape[0], cy + crop_half)
    crop = raw_frame[sy1:sy2, sx1:sx2]
    if crop.size == 0:
        return cx, cy, rad

    zoomed = cv2.resize(crop, (pw, ph), interpolation=cv2.INTER_LINEAR)
    # Draw matching green focus circle inside the zoomed inset
    zx = int((cx - sx1) * (pw / max(1.0, float(sx2 - sx1))))
    zy = int((cy - sy1) * (ph / max(1.0, float(sy2 - sy1))))
    zr = max(14, int(rad * (pw / max(1.0, float(sx2 - sx1)))))
    draw_oxania_focus_circle(zoomed, zx, zy, zr, pulse_phase=now * 6.0)

    # Subtle leader line connecting focus circle to PiP border
    anchor_x = px1 if px1 > cx else px2
    anchor_y = py1 + ph // 2
    cv2.line(annotated, (cx, cy), (anchor_x, anchor_y), (75, 235, 95), 1, cv2.LINE_AA)

    # Composite PiP with crisp green frame + header strip
    annotated[py1:py2, px1:px2] = zoomed
    cv2.rectangle(annotated, (px1, py1), (px2, py2), (75, 235, 95), 2, cv2.LINE_AA)
    cv2.rectangle(annotated, (px1, py1), (px2, py1 + 22), (16, 24, 18), -1)
    cv2.putText(
        annotated,
        f"{tag} ID:{track_id}",
        (px1 + 7, py1 + 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (95, 255, 115),
        1,
        cv2.LINE_AA,
    )
    return cx, cy, rad


def render_dual_hand_zooms(
    raw_frame: np.ndarray,
    annotated: np.ndarray,
    bbox: Tuple[int, int, int, int],
    kps: Optional[np.ndarray] = None,
    confs: Optional[np.ndarray] = None,
    alert: bool = False,
) -> None:
    """Two bottom insets on the hands, green while watching and red while concealing.

    This is the store-alert picture: the person stays tracked, and both hand close-ups
    sit on the floor of the frame so the pocket or bag action is visible.
    """
    if raw_frame is None or raw_frame.size == 0 or annotated is None or annotated.size == 0:
        return
    fh, fw = annotated.shape[:2]
    rh, rw = raw_frame.shape[:2]
    if fw < 160 or fh < 120:
        return
    x1, y1, x2, y2 = bbox
    points: List[Tuple[int, int]] = []
    if kps is not None and confs is not None and len(kps) > 10 and len(confs) > 10:
        for idx in (9, 10):
            if float(confs[idx]) >= 0.22 and float(kps[idx][0]) > 1.0 and float(kps[idx][1]) > 1.0:
                points.append((int(kps[idx][0]), int(kps[idx][1])))
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    if len(points) < 2:
        points = [
            (int(x1 + 0.28 * bw), int(y1 + 0.42 * bh)),
            (int(x1 + 0.72 * bw), int(y1 + 0.42 * bh)),
        ]
    pip_w = max(96, min(168, int(fw * 0.17)))
    pip_h = max(72, min(126, int(fh * 0.23)))
    gap = 18
    left = max(8, (fw - (pip_w * 2 + gap)) // 2)
    top = max(8, fh - pip_h - 10)
    if top + pip_h > fh or left + pip_w * 2 + gap > fw:
        return
    color = (36, 36, 235) if alert else (70, 220, 80)
    half = max(40, int(min(bw, bh) * 0.34))
    sx = rw / float(max(1, fw))
    sy = rh / float(max(1, fh))
    for i, (cx, cy) in enumerate(points[:2]):
        px, py = left + i * (pip_w + gap), top
        rx, ry = int(cx * sx), int(cy * sy)
        rhalf = max(28, int(half * sx))
        sx1, sy1 = max(0, rx - rhalf), max(0, ry - rhalf)
        sx2, sy2 = min(rw, rx + rhalf), min(rh, ry + rhalf)
        crop = raw_frame[sy1:sy2, sx1:sx2]
        if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
            continue
        zoomed = cv2.resize(crop, (pip_w, pip_h), interpolation=cv2.INTER_LINEAR)
        annotated[py:py + pip_h, px:px + pip_w] = zoomed
        cv2.rectangle(annotated, (px, py), (px + pip_w - 1, py + pip_h - 1), color, 3, cv2.LINE_AA)


def highlight_body_evidence(
    body_crop: np.ndarray,
    bbox: Tuple[int, int, int, int],
    crop_origin: Tuple[int, int],
    kps: Optional[np.ndarray] = None,
    confs: Optional[np.ndarray] = None,
    bag_box: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """Return a copy of `body_crop` with an Oxania green focus circle at the action point."""
    out = body_crop.copy()
    if out.size == 0:
        return out
    cx, cy, rad = compute_focus_point(bbox, kps=kps, confs=confs, bag_box=bag_box)
    ox, oy = crop_origin
    draw_oxania_focus_circle(out, cx - ox, cy - oy, rad)
    return out


# ---------------------------------------------------------------------------
# 3. Fall / Faint Detection (O(1) per track, zero extra neural network)
# ---------------------------------------------------------------------------
@dataclass
class _FallTrackState:
    standing_h: float = 0.0
    standing_head_y: float = 0.0
    aspect_hist: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=20))
    head_hist: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=20))
    fall_started_at: float = 0.0
    still_anchor: Optional[Tuple[float, float]] = None
    still_since: float = 0.0
    last_alert_at: float = -1e9
    is_fallen: bool = False


class FallDetector:
    """Detects sudden person fall / fainting using 3 lightweight geometric cues:

      1) Sudden bounding-box aspect ratio shift (upright -> horizontal w/h > 1.15)
      2) Head / shoulder keypoint rapid downward velocity toward floor
      3) Stillness confirmation for `still_confirm_sec` seconds (avoids bending/tying shoes)
    """

    def __init__(
        self,
        still_confirm_sec: float = 2.4,
        cooldown_sec: float = 30.0,
    ) -> None:
        self.still_confirm_sec = float(still_confirm_sec)
        self.cooldown_sec = float(cooldown_sec)
        self._tracks: Dict[int, _FallTrackState] = {}

    def prune(self, active_ids: set) -> None:
        stale = [tid for tid in self._tracks if tid not in active_ids]
        for tid in stale:
            del self._tracks[tid]

    def update(
        self,
        track_id: int,
        bbox: Tuple[int, int, int, int],
        frame_shape: Tuple[int, int],
        now: float,
        kps: Optional[np.ndarray] = None,
        confs: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        fh, fw = frame_shape
        x1, y1, x2, y2 = bbox
        bw = max(1.0, float(x2 - x1))
        bh = max(1.0, float(y2 - y1))
        aspect = bw / bh
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        diag = max(1.0, float(np.hypot(fw, fh)))

        # Head / upper-shoulder vertical coordinate
        head_y = float(y1) + bh * 0.14
        if kps is not None and len(kps) >= 7:
            cf = confs if confs is not None else np.ones(len(kps), dtype=np.float32)
            pts_y = [float(kps[i][1]) for i in (KP_NOSE, KP_L_SHOULDER, KP_R_SHOULDER) if float(cf[i]) > 0.25 and kps[i][1] > 1]
            if pts_y:
                head_y = float(np.mean(pts_y))

        st = self._tracks.setdefault(track_id, _FallTrackState())
        st.aspect_hist.append((now, aspect))
        st.head_hist.append((now, head_y))

        # Shoulders above hips means the person is still upright. A wide box from
        # outstretched arms is not a fall.
        torso_upright = False
        if kps is not None and confs is not None and len(kps) > KP_R_HIP and len(confs) > KP_R_HIP:
            ok_j = [i for i in (KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP, KP_R_HIP) if float(confs[i]) >= 0.35]
            if len(ok_j) == 4:
                sy = 0.5 * (float(kps[KP_L_SHOULDER][1]) + float(kps[KP_R_SHOULDER][1]))
                hy = 0.5 * (float(kps[KP_L_HIP][1]) + float(kps[KP_R_HIP][1]))
                sx = 0.5 * (float(kps[KP_L_SHOULDER][0]) + float(kps[KP_R_SHOULDER][0]))
                hx = 0.5 * (float(kps[KP_L_HIP][0]) + float(kps[KP_R_HIP][0]))
                torso_upright = (hy - sy) > 16.0 and (hy - sy) > abs(hx - sx) * 1.2

        # Track upright baseline when person is clearly standing
        if (aspect < 0.78 and bh > fh * 0.16) or torso_upright:
            if aspect < 0.78 and bh > fh * 0.16:
                st.standing_h = max(st.standing_h * 0.92, bh) if st.standing_h > 0 else bh
                st.standing_head_y = head_y if st.standing_head_y <= 0 else (0.85 * st.standing_head_y + 0.15 * head_y)
            st.fall_started_at = 0.0
            st.still_anchor = None
            st.still_since = 0.0
            st.is_fallen = False
            return {"alert": False, "fallen": False, "still_sec": 0.0}

        # Never call a fall until this person was seen standing. A camera angle that
        # always draws a wide box must not become "düşme / bayılma".
        if st.standing_h < 20.0:
            return {"alert": False, "fallen": False, "still_sec": 0.0}

        # Check rapid aspect-ratio increase or head drop within last ~1.5s
        prev_aspect = aspect
        for ts, a in st.aspect_hist:
            if now - ts <= 1.6:
                prev_aspect = min(prev_aspect, a)
        prev_head_y = head_y
        for ts, hy in st.head_hist:
            if now - ts <= 1.6:
                prev_head_y = min(prev_head_y, hy)

        ref_h = st.standing_h
        aspect_jump = (aspect - prev_aspect) >= 0.55
        head_dropped = (head_y - prev_head_y) >= (0.34 * ref_h)
        height_collapse = bh < 0.55 * st.standing_h
        is_horizontal = aspect >= 1.45 and height_collapse

        if is_horizontal and (aspect_jump or head_dropped or st.fall_started_at > 0.0):
            if st.fall_started_at <= 0.0:
                st.fall_started_at = now
                st.still_anchor = (cx, cy)
                st.still_since = now
            else:
                ax, ay = st.still_anchor or (cx, cy)
                drift = float(np.hypot(cx - ax, cy - ay)) / diag
                if drift > 0.038:
                    # Moving around (crawling / getting up) -> reset stillness timer
                    st.still_anchor = (cx, cy)
                    st.still_since = now
            still_sec = max(0.0, now - st.still_since)
            if still_sec >= self.still_confirm_sec:
                st.is_fallen = True
                if (now - st.last_alert_at) >= self.cooldown_sec:
                    st.last_alert_at = now
                    return {"alert": True, "fallen": True, "still_sec": still_sec}
                return {"alert": False, "fallen": True, "still_sec": still_sec}
            return {"alert": False, "fallen": False, "still_sec": still_sec}

        # Not horizontal anymore -> reset
        if aspect < 0.95:
            st.fall_started_at = 0.0
            st.still_anchor = None
            st.still_since = 0.0
            st.is_fallen = False
        return {"alert": False, "fallen": st.is_fallen, "still_sec": 0.0}


# ---------------------------------------------------------------------------
# 4. Foot-Point Store Density Heatmap (64x36 float32 grid, < 0.15 ms/frame)
# ---------------------------------------------------------------------------
class StoreHeatmap:
    """Per-camera 2D foot-point density heatmap with graceful temporal decay."""

    def __init__(self, grid_w: int = 64, grid_h: int = 36, decay: float = 0.996) -> None:
        self.grid_w = int(grid_w)
        self.grid_h = int(grid_h)
        self.decay = float(decay)
        self._grids: Dict[str, np.ndarray] = {}
        self._homographies: Dict[str, np.ndarray] = {}
        # Precomputed 5x5 Gaussian foot-point stamp
        ax = np.linspace(-1.4, 1.4, 5, dtype=np.float32)
        xx, yy = np.meshgrid(ax, ax)
        self._stamp = np.exp(-(xx * xx + yy * yy)).astype(np.float32)

    def reset(self, camera_name: Optional[str] = None) -> None:
        if camera_name:
            self._grids.pop(camera_name, None)
        else:
            self._grids.clear()

    def set_homography(self, camera_name: str, matrix_3x3: Optional[np.ndarray]) -> None:
        if matrix_3x3 is None:
            self._homographies.pop(camera_name, None)
        else:
            self._homographies[camera_name] = np.asarray(matrix_3x3, dtype=np.float32).reshape(3, 3)

    def _get_grid(self, camera_name: str) -> np.ndarray:
        g = self._grids.get(camera_name)
        if g is None:
            g = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
            self._grids[camera_name] = g
        return g

    def update(
        self,
        camera_name: str,
        bboxes: List[Tuple[int, int, int, int]],
        frame_shape: Tuple[int, int],
        apply_decay: bool = True,
    ) -> None:
        fh, fw = frame_shape
        if fh <= 1 or fw <= 1:
            return
        grid = self._get_grid(camera_name)
        if apply_decay:
            grid *= self.decay
        H = self._homographies.get(camera_name)

        for x1, _y1, x2, y2 in bboxes:
            fx = 0.5 * (x1 + x2) / float(fw)
            fy = float(y2) / float(fh)
            if H is not None:
                vec = H @ np.array([fx, fy, 1.0], dtype=np.float32)
                if abs(float(vec[2])) > 1e-5:
                    fx = float(vec[0] / vec[2])
                    fy = float(vec[1] / vec[2])
            gx = int(round(fx * (self.grid_w - 1)))
            gy = int(round(fy * (self.grid_h - 1)))
            if gx < 0 or gx >= self.grid_w or gy < 0 or gy >= self.grid_h:
                continue
            # Stamp 5x5 Gaussian clipped to grid bounds
            x0, x1g = max(0, gx - 2), min(self.grid_w, gx + 3)
            y0, y1g = max(0, gy - 2), min(self.grid_h, gy + 3)
            sx0, sy0 = x0 - (gx - 2), y0 - (gy - 2)
            grid[y0:y1g, x0:x1g] += self._stamp[sy0 : sy0 + (y1g - y0), sx0 : sx0 + (x1g - x0)]

        # Cap peak so single stationary shopper never washes out the rest of the store
        np.minimum(grid, 45.0, out=grid)

    def render_overlay(self, canvas: np.ndarray, camera_name: str, alpha: float = 0.42) -> None:
        grid = self._grids.get(camera_name)
        if grid is None:
            return
        peak = float(np.max(grid))
        if peak < 0.35:
            return
        norm = np.clip((grid / max(3.5, peak)) * 255.0, 0, 255).astype(np.uint8)
        h, w = canvas.shape[:2]
        heat_u8 = cv2.resize(norm, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = heat_u8 > 28
        if not np.any(mask):
            return
        colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        # Blend only heated pixels to preserve crispness everywhere else
        blended = cv2.addWeighted(canvas, 1.0 - alpha, colored, alpha, 0)
        canvas[mask] = blended[mask]

        # Compact legend in bottom-left
        lx, ly = 14, max(44, h - 26)
        cv2.rectangle(canvas, (lx - 4, ly - 14), (lx + 152, ly + 8), (12, 16, 26), -1)
        cv2.putText(canvas, "ISI HARITASI", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 230, 245), 1, cv2.LINE_AA)
        for i in range(48):
            val = np.uint8(int(i * 255 / 47))
            col = cv2.applyColorMap(np.array([[val]], dtype=np.uint8), cv2.COLORMAP_JET)[0, 0]
            cv2.line(canvas, (lx + 96 + i, ly - 9), (lx + 96 + i, ly + 1), (int(col[0]), int(col[1]), int(col[2])), 1)
