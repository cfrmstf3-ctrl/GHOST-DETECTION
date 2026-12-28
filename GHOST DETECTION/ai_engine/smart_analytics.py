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
import math
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from overlay_renderer import overlay_style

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
    },
    "balanced": {
        "label": "Standart (Onerilen)",
        "imgsz": 320,
        "process_every_n": 1,
        "dynamic_frame_skip": True,
        "draw_masks": False,
        "dual_stream_hand_crop": False,
        "heatmap_stride": 2,
        "stgcn_enabled": True,
    },
    "pro": {
        "label": "Yuksek Kalite (Guclu PC)",
        "imgsz": 416,
        "process_every_n": 1,
        "dynamic_frame_skip": False,
        "draw_masks": False,
        "dual_stream_hand_crop": True,
        "heatmap_stride": 1,
        "stgcn_enabled": True,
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


def _one_euro_alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
    return 1.0 / (1.0 + tau / max(1e-4, dt))


class _OneEuroScalar:
    """Adaptive One-Euro filter: rock-steady when still (zero jitter), instant response when moving fast."""

    __slots__ = ("x", "dx", "ts", "min_cutoff", "beta", "d_cutoff")

    def __init__(self, min_cutoff: float = 1.8, beta: float = 0.09, d_cutoff: float = 1.2) -> None:
        self.x: Optional[float] = None
        self.dx: float = 0.0
        self.ts: float = 0.0
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

    def update(self, val: float, now: float) -> float:
        if self.x is None or (now - self.ts) > 1.2 or now <= self.ts:
            self.x = float(val)
            self.dx = 0.0
            self.ts = now
            return self.x
        dt = max(1e-3, min(0.25, now - self.ts))
        self.ts = now
        raw_dx = (val - self.x) / dt
        a_d = _one_euro_alpha(self.d_cutoff, dt)
        self.dx = a_d * raw_dx + (1.0 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        a_x = _one_euro_alpha(cutoff, dt)
        self.x = a_x * val + (1.0 - a_x) * self.x
        return self.x


class _ZoomTrackCache:
    """Sub-pixel gimbal stabilizer per (track_id, slot) for millimeter-accurate hand & focus zooms."""

    def __init__(self) -> None:
        self._entries: Dict[Tuple[int, str], Tuple[_OneEuroScalar, _OneEuroScalar, _OneEuroScalar, float]] = {}

    def smooth(self, key: Tuple[int, str], cx: float, cy: float, half: float, now: float) -> Tuple[float, float, float]:
        rec = self._entries.get(key)
        if rec is None:
            fx = _OneEuroScalar(min_cutoff=1.7, beta=0.085)
            fy = _OneEuroScalar(min_cutoff=1.7, beta=0.085)
            fh = _OneEuroScalar(min_cutoff=0.9, beta=0.015)
            rec = (fx, fy, fh, now)
            self._entries[key] = rec
        else:
            fx, fy, fh, _ = rec
            self._entries[key] = (fx, fy, fh, now)
        if len(self._entries) > 96:
            stale = [k for k, v in self._entries.items() if (now - v[3]) > 8.0]
            for k in stale:
                self._entries.pop(k, None)
        return fx.update(cx, now), fy.update(cy, now), fh.update(half, now)


_ZOOM_GIMBAL = _ZoomTrackCache()


def _project_palm_center(
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    wrist_idx: int,
    elbow_idx: int,
    min_conf: float = 0.14,
) -> Optional[Tuple[float, float, float]]:
    """Project from elbow->wrist forward by +0.32 forearm length to lock onto the exact palm/fingers!

    Returns (palm_x, palm_y, forearm_px) or None if wrist is unavailable.
    """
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
            if 6.0 <= flen <= 260.0:
                return wx + 0.32 * vx, wy + 0.32 * vy, flen
    return wx, wy, 0.0


def _subpixel_highres_zoom(
    raw_frame: np.ndarray,
    cx_raw: float,
    cy_raw: float,
    crop_w_raw: float,
    crop_h_raw: float,
    out_w: int,
    out_h: int,
    sharpen: bool = True,
) -> Optional[np.ndarray]:
    """Sub-pixel accurate high-res crop (zero 1px staircase jitter) + crisp INTER_CUBIC zoom + detail boost."""
    rh, rw = raw_frame.shape[:2]
    if rh < 8 or rw < 8 or out_w < 8 or out_h < 8:
        return None
    cw = max(16.0, min(float(rw), float(crop_w_raw)))
    ch = max(16.0, min(float(rh), float(crop_h_raw)))
    cx = max(cw * 0.5, min(float(rw) - cw * 0.5, float(cx_raw)))
    cy = max(ch * 0.5, min(float(rh) - ch * 0.5, float(cy_raw)))
    patch = cv2.getRectSubPix(raw_frame, (max(8, int(round(cw))), max(8, int(round(ch)))), (cx, cy))
    if patch is None or patch.size == 0:
        return None
    interp = cv2.INTER_CUBIC if (out_w > patch.shape[1] or out_h > patch.shape[0]) else cv2.INTER_AREA
    zoomed = cv2.resize(patch, (out_w, out_h), interpolation=interp)
    if sharpen:
        blur = cv2.GaussianBlur(zoomed, (0, 0), 1.0)
        zoomed = cv2.addWeighted(zoomed, 1.22, blur, -0.22, 0)
    return zoomed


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
    """Draw Oxania green focus circle on `annotated` AND a sub-pixel gimbal-stabilized high-res PiP zoom."""
    fh, fw = annotated.shape[:2]
    rh, rw = raw_frame.shape[:2]
    t_now = float(now if now > 0.0 else time.monotonic())
    cx0, cy0, rad0 = compute_focus_point(bbox, kps=kps, confs=confs, bag_box=bag_box)
    # Stabilize focus point with One-Euro gimbal filter so zoom never shakes
    scx, scy, srad = _ZOOM_GIMBAL.smooth((int(track_id), "focus"), float(cx0), float(cy0), float(rad0), t_now)
    cx, cy, rad = int(round(scx)), int(round(scy)), max(16, int(round(srad)))
    draw_oxania_focus_circle(annotated, cx, cy, rad, pulse_phase=t_now * 6.0)

    # Magnified PiP inset (scales cleanly on any resolution)
    pip_size = max(124, min(196, int(min(fw, fh) * 0.32)))
    margin = 14
    if cx < fw // 2:
        px1 = max(margin, fw - pip_size - margin)
    else:
        px1 = margin
    py1 = max(margin + 36, min(fh - pip_size - margin - 110, margin + 40))
    px2 = min(fw - 2, px1 + pip_size)
    py2 = min(fh - 2, py1 + pip_size)
    pw, ph = px2 - px1, py2 - py1
    if pw < 64 or ph < 64:
        return cx, cy, rad

    # Properly map annotated coordinates -> full-resolution raw_frame coordinates!
    sx = rw / float(max(1, fw))
    sy = rh / float(max(1, fh))
    crop_half = max(36.0, srad * 1.95)
    zoomed = _subpixel_highres_zoom(
        raw_frame,
        cx_raw=scx * sx,
        cy_raw=scy * sy,
        crop_w_raw=crop_half * 2.0 * sx,
        crop_h_raw=crop_half * 2.0 * sy,
        out_w=pw,
        out_h=ph,
        sharpen=True,
    )
    if zoomed is None:
        return cx, cy, rad

    # Draw matching crisp focus circle dead-center inside the stabilized zoom inset
    zr = max(14, int(round(pw * 0.25)))
    draw_oxania_focus_circle(zoomed, pw // 2, ph // 2, zr, pulse_phase=t_now * 6.0)

    # Subtle leader line connecting focus circle to PiP border
    anchor_x = px1 if px1 > cx else px2
    anchor_y = py1 + ph // 2
    cv2.line(annotated, (cx, cy), (anchor_x, anchor_y), (75, 235, 95), 1, cv2.LINE_AA)

    zoom_x = round(pw / max(1.0, crop_half * 2.0), 1)
    annotated[py1:py2, px1:px2] = zoomed
    cv2.rectangle(annotated, (px1, py1), (px2, py2), (75, 235, 95), 2, cv2.LINE_AA)
    cv2.rectangle(annotated, (px1, py1), (px2, py1 + 22), (14, 22, 18), -1)
    cv2.putText(
        annotated,
        f"{tag} ID:{track_id}  {zoom_x:.1f}x",
        (px1 + 7, py1 + 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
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
    track_id: int = 0,
    now: float = 0.0,
    suspicious: bool = False,
) -> None:
    """Two millimeter-accurate, One-Euro gimbal-stabilized bottom hand zoom insets (SOL EL & SAG EL).

    Sade style: plain crops with a green border that turns red while the person is suspicious or alerting.

    Locks onto projected palm/fingertip center (elbow->wrist + 0.32), adapts magnification to forearm length,
    uses sub-pixel high-res cropping from raw_frame, and draws a crisp tactical palm reticle.
    """
    if raw_frame is None or raw_frame.size == 0 or annotated is None or annotated.size == 0:
        return
    fh, fw = annotated.shape[:2]
    rh, rw = raw_frame.shape[:2]
    if fw < 160 or fh < 120:
        return
    t_now = float(now if now > 0.0 else time.monotonic())
    x1, y1, x2, y2 = bbox
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    default_half = max(30.0, min(96.0, min(bw, bh) * 0.28))

    # Build exact left & right hand targets using elbow->wrist palm projection
    hand_specs = (
        ("L", "SOL EL", 9, 7, x1 + 0.28 * bw, y1 + 0.44 * bh),
        ("R", "SAG EL", 10, 8, x1 + 0.72 * bw, y1 + 0.44 * bh),
    )
    pip_w = max(112, min(188, int(fw * 0.19)))
    pip_h = max(84, min(140, int(fh * 0.25)))
    gap = 18
    left = max(8, (fw - (pip_w * 2 + gap)) // 2)
    top = max(8, fh - pip_h - 10)
    if top + pip_h > fh or left + pip_w * 2 + gap > fw:
        return

    plain = overlay_style() == "sade"
    color = (36, 36, 235) if (alert or (plain and suspicious)) else (70, 225, 90)
    sx = rw / float(max(1, fw))
    sy = rh / float(max(1, fh))
    aspect = pip_w / float(max(1, pip_h))

    for i, (side_key, tag, w_idx, e_idx, fb_x, fb_y) in enumerate(hand_specs):
        proj = _project_palm_center(kps, confs, w_idx, e_idx, min_conf=0.14)
        locked = proj is not None
        key = (int(track_id), side_key)
        if locked:
            _HAND_SEEN[key] = t_now
        elif not 0.0 <= t_now - _HAND_SEEN.get(key, -1e9) <= HAND_HOLD_SEC:
            _HAND_SEEN.pop(key, None)
            continue  # hand not visible: no inset, instead of enlarging a guessed spot of the body
        if proj is not None:
            raw_cx, raw_cy, flen = proj
            # Tight magnification scaled directly to forearm length when available
            target_half = max(24.0, min(88.0, flen * 0.92)) if flen >= 8.0 else default_half
        else:
            raw_cx, raw_cy, target_half = fb_x, fb_y, default_half

        scx, scy, shalf = _ZOOM_GIMBAL.smooth((int(track_id), f"hand_{side_key}"), raw_cx, raw_cy, target_half, t_now)
        crop_h_ann = shalf * 2.0
        crop_w_ann = crop_h_ann * aspect
        zoomed = _subpixel_highres_zoom(
            raw_frame,
            cx_raw=scx * sx,
            cy_raw=scy * sy,
            crop_w_raw=crop_w_ann * sx,
            crop_h_raw=crop_h_ann * sy,
            out_w=pip_w,
            out_h=pip_h,
            sharpen=True,
        )
        if zoomed is None:
            continue

        px, py = left + i * (pip_w + gap), top
        if plain:
            annotated[py:py + pip_h, px:px + pip_w] = zoomed
            cv2.rectangle(annotated, (px, py), (px + pip_w - 1, py + pip_h - 1), color, 3, cv2.LINE_AA)
            continue

        # Subtle millimeter palm crosshair in the center of the zoom box
        mx, my = pip_w // 2, pip_h // 2
        cv2.circle(zoomed, (mx, my), 14, color, 1, cv2.LINE_AA)
        cv2.line(zoomed, (mx - 20, my), (mx - 7, my), color, 1, cv2.LINE_AA)
        cv2.line(zoomed, (mx + 7, my), (mx + 20, my), color, 1, cv2.LINE_AA)
        cv2.line(zoomed, (mx, my - 20), (mx, my - 7), color, 1, cv2.LINE_AA)
        cv2.line(zoomed, (mx, my + 7), (mx, my + 20), color, 1, cv2.LINE_AA)
        cv2.circle(zoomed, (mx, my), 2, color, -1, cv2.LINE_AA)

        annotated[py:py + pip_h, px:px + pip_w] = zoomed
        cv2.rectangle(annotated, (px, py), (px + pip_w - 1, py + pip_h - 1), color, 2, cv2.LINE_AA)
        cv2.rectangle(annotated, (px + 2, py + 2), (px + pip_w - 3, py + 20), (14, 18, 26), -1)
        zoom_x = round(pip_w / max(1.0, crop_w_ann), 1)
        badge = f"{tag} • {'UYARI' if alert else ('KILIT' if locked else 'TAKIP')} {zoom_x:.1f}x"
        cv2.putText(annotated, badge, (px + 6, py + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)


_HAND_SEEN: Dict[Tuple[int, str], float] = {}  # (track, side) -> last time that hand was located
HAND_HOLD_SEC = 1.0  # keep an inset this long when the hand is briefly lost, so it does not flicker
_ZOOM_TARGET = {"tid": None, "since": 0.0}
ZOOM_SWITCH_SEC = 1.5  # an equally ranked, larger person takes the hand insets only after this long


def _pick_zoom_target(items: Sequence[Dict[str, Any]], now: float) -> Optional[Tuple[int, Dict[str, Any]]]:
    """Highest-priority person (alert > suspicious > largest), sticky so the insets do not jump between people.

    The current target keeps the insets while it is tracked and no one outranks it; a clearly larger person
    (1.5x area) of the same rank takes over only after the current target has held them for ZOOM_SWITCH_SEC.
    """
    ranked = []
    for it in items:
        if it.get("group") == "crowd" or not it.get("bbox"):
            continue
        ovz = it.get("overlay") or {}
        stz = str(ovz.get("state") or "")
        rank = 2 if (stz == "alert" or it.get("confirmed")) else (1 if stz == "suspicious" else 0)
        bx = it["bbox"]
        ranked.append((rank, max(1, (bx[2] - bx[0]) * (bx[3] - bx[1])), it))
    if not ranked:
        return None
    best = max(ranked, key=lambda r: (r[0], r[1]))
    cur = next((r for r in ranked if r[2].get("track_id") == _ZOOM_TARGET["tid"]), None)
    keep = (
        cur is not None
        and cur[0] >= best[0]
        and (best[1] < 1.5 * cur[1] or (now - _ZOOM_TARGET["since"]) < ZOOM_SWITCH_SEC or now < _ZOOM_TARGET["since"])
    )
    if keep:
        return cur[0], cur[2]
    if best[2].get("track_id") != _ZOOM_TARGET["tid"]:
        _ZOOM_TARGET["tid"] = best[2].get("track_id")
        _ZOOM_TARGET["since"] = now
    return best[0], best[2]


def render_best_dual_hand_zooms(
    raw_frame: np.ndarray,
    annotated: np.ndarray,
    items: Sequence[Dict[str, Any]],
    now: float = 0.0,
) -> None:
    """Draw the 2-hand zooms of the person picked by `_pick_zoom_target`."""
    picked = _pick_zoom_target(items, float(now))
    if picked is None:
        return
    rank, it = picked
    oz = it.get("overlay") or {}
    render_dual_hand_zooms(
        raw_frame=raw_frame,
        annotated=annotated,
        bbox=it["bbox"],
        kps=oz.get("kps"),
        confs=oz.get("kcf"),
        alert=rank >= 2,
        track_id=int(it.get("track_id") or 0),
        now=now,
        suspicious=rank >= 1,
    )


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
    bottom_hist: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=20))
    fall_started_at: float = 0.0
    still_anchor: Optional[Tuple[float, float]] = None
    still_since: float = 0.0
    last_alert_at: float = -1e9
    is_fallen: bool = False
    lying_seen_at: float = -1e9  # last time shoulders AND hips were visible and the torso was lying


def torso_tilt_deg(kps: Optional[np.ndarray], confs: Optional[np.ndarray], min_conf: float = 0.30) -> Optional[float]:
    """Angle of the shoulder-mid -> hip-mid line from vertical (0 = upright, 90 = lying); None if not visible."""
    if kps is None or confs is None or len(kps) <= KP_R_HIP:
        return None
    sh = [kps[i] for i in (KP_L_SHOULDER, KP_R_SHOULDER) if float(confs[i]) >= min_conf]
    hp = [kps[i] for i in (KP_L_HIP, KP_R_HIP) if float(confs[i]) >= min_conf]
    if not sh or not hp:
        return None
    sx, sy = np.mean(np.asarray(sh, dtype=np.float32)[:, :2], axis=0)
    hx, hy = np.mean(np.asarray(hp, dtype=np.float32)[:, :2], axis=0)
    dx, dy = float(hx - sx), float(hy - sy)
    if math.hypot(dx, dy) < 4.0:
        return None
    return math.degrees(math.atan2(abs(dx), abs(dy)))


class FallDetector:
    """Detects sudden person fall / fainting using lightweight geometric cues:

      1) Sudden bounding-box aspect ratio shift (upright -> horizontal w/h > 1.15)
      2) Head / shoulder keypoint rapid downward velocity toward floor
      3) Stillness confirmation for `still_confirm_sec` seconds (avoids bending/tying shoes)

    Store-CCTV guards (off = the original behaviour, kept for replay comparisons):
      * `require_head_drop`: a wider box alone is not a fall; the head must also drop. A person walking
        behind a counter or shelf loses the legs from the box (box gets wide) while the head stays put.
      * `max_bottom_rise`: if the box bottom moved UP by more than this share of the standing height,
        the lower body got occluded; a fallen person's feet stay on (or move along) the floor.
      * `min_torso_tilt`: when shoulders and hips are visible, the torso must lean at least this many
        degrees from vertical (lying), otherwise it is a standing / sitting person.
      * `ignore_bottom_edge`: a box cut off by the bottom of the frame (person close to the camera) gets
        wide without falling; such boxes cannot start a fall.
      * `require_standing_baseline`: only a person seen upright before can fall.
      * `require_visible_torso`: hidden hips are no evidence of lying. Someone sitting at a desk or counter in
        front of the camera shows only head and shoulders: a wide box, and once "fallen" for the old rule.
      * `max_head_height`: the head must end up within this share of the standing height above the box bottom;
        a person crouching at a low shelf keeps the head well above the floor.
    """

    def __init__(
        self,
        still_confirm_sec: float = 2.4,
        cooldown_sec: float = 30.0,
        require_head_drop: bool = False,
        max_bottom_rise: Optional[float] = None,
        min_torso_tilt: Optional[float] = None,
        ignore_bottom_edge: bool = False,
        require_standing_baseline: bool = False,
        require_visible_torso: bool = False,
        max_head_height: Optional[float] = None,
    ) -> None:
        self.still_confirm_sec = float(still_confirm_sec)
        self.cooldown_sec = float(cooldown_sec)
        self.require_head_drop = bool(require_head_drop)
        self.max_bottom_rise = max_bottom_rise
        self.min_torso_tilt = min_torso_tilt
        self.ignore_bottom_edge = bool(ignore_bottom_edge)
        self.require_standing_baseline = bool(require_standing_baseline)
        self.require_visible_torso = bool(require_visible_torso)
        self.max_head_height = max_head_height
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
        st.bottom_hist.append((now, float(y2)))

        # Track upright baseline when person is clearly standing
        if aspect < 0.78 and bh > fh * 0.16:
            st.standing_h = max(st.standing_h * 0.92, bh) if st.standing_h > 0 else bh
            st.standing_head_y = head_y if st.standing_head_y <= 0 else (0.85 * st.standing_head_y + 0.15 * head_y)
            st.fall_started_at = 0.0
            st.still_anchor = None
            st.still_since = 0.0
            st.is_fallen = False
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

        ref_h = st.standing_h if st.standing_h > 20.0 else max(bh * 1.45, fh * 0.22)
        aspect_jump = (aspect - prev_aspect) >= 0.40
        head_dropped = (head_y - prev_head_y) >= (0.28 * ref_h)
        is_horizontal = aspect >= 1.15

        onset = (
            (head_dropped or (aspect_jump and not self.require_head_drop))
            and not self._lower_body_occluded(st, y2, now, ref_h)
            and not (self.ignore_bottom_edge and y2 >= fh * 0.98)
            and not (self.require_standing_baseline and st.standing_h <= 0.0)
        )
        if is_horizontal and (onset or st.fall_started_at > 0.0):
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
            head_low = self.max_head_height is None or (y2 - head_y) <= self.max_head_height * ref_h
            if still_sec >= self.still_confirm_sec and head_low and self._torso_lying(st, now, kps, confs):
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

    def _lower_body_occluded(self, st: _FallTrackState, y2: float, now: float, ref_h: float) -> bool:
        if self.max_bottom_rise is None:
            return False
        lowest = max((b for ts, b in st.bottom_hist if now - ts <= 1.6), default=y2)
        return (lowest - float(y2)) > self.max_bottom_rise * ref_h

    def _torso_lying(
        self, st: _FallTrackState, now: float, kps: Optional[np.ndarray], confs: Optional[np.ndarray]
    ) -> bool:
        if self.min_torso_tilt is None:
            return True
        tilt = torso_tilt_deg(kps, confs)
        if tilt is None:  # hidden this frame: rely on what was visible a moment ago
            return not self.require_visible_torso or (now - st.lying_seen_at) <= 2.0
        if tilt >= self.min_torso_tilt:
            st.lying_seen_at = now
            return True
        return False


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
    ) -> None:
        fh, fw = frame_shape
        if fh <= 1 or fw <= 1:
            return
        grid = self._get_grid(camera_name)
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


# ---------------------------------------------------------------------------
# 5. Camera Tamper / Sabotage Guard + Auto Low-Light Enhancement (< 0.4 ms)
# ---------------------------------------------------------------------------
_LOW_LIGHT_GAMMA_LUT: Optional[np.ndarray] = None
_LOW_LIGHT_CLAHE: Optional[Any] = None


def enhance_low_light_if_needed(
    frame: np.ndarray,
    enabled: bool = True,
    threshold_luma: float = 68.0,
) -> Tuple[np.ndarray, bool, float]:
    """Lift dark / backlit aisles via precomputed gamma LUT + gentle L-channel CLAHE.

    Zero overhead (< 0.15 ms) on normally lit stores because it short-circuits when
    downscaled mean luminance >= `threshold_luma`.
    Returns `(output_frame, was_enhanced, mean_luma)`.
    """
    global _LOW_LIGHT_GAMMA_LUT, _LOW_LIGHT_CLAHE
    if frame is None or frame.size == 0:
        return frame, False, 128.0
    small = cv2.resize(frame, (80, 45), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    mean_luma = float(np.mean(gray))
    if not enabled or mean_luma >= float(threshold_luma) or mean_luma < 8.0:
        # Note: mean_luma < 8.0 is lens-covered/blackout (don't amplify pure sensor noise)
        return frame, False, mean_luma

    if _LOW_LIGHT_GAMMA_LUT is None:
        # Gamma 0.62 brightens shadows cleanly without blowing out highlights
        x = np.arange(256, dtype=np.float32) / 255.0
        _LOW_LIGHT_GAMMA_LUT = np.clip(np.power(x, 0.62) * 255.0, 0, 255).astype(np.uint8)
    if _LOW_LIGHT_CLAHE is None:
        _LOW_LIGHT_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    lifted = cv2.LUT(frame, _LOW_LIGHT_GAMMA_LUT)
    if lifted.ndim == 3 and lifted.shape[2] == 3:
        lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        lab = cv2.merge((_LOW_LIGHT_CLAHE.apply(l_ch), a_ch, b_ch))
        lifted = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return lifted, True, mean_luma


def same_place(scene: np.ndarray, dark: np.ndarray) -> float:
    """How well the outlines in a dark picture go with those of the place in the light (both small and grey), -1 to 1.

    With the lamps off some light is always left, and the shelves still show. Behind a hand, a cloth or tape they do not."""
    text = cv2.dilate(dark, np.ones((5, 5), np.uint8)) >= 40.0  # what a camera writes into its picture shows through any cover
    if text.all():
        return 0.0

    def outlines(grey: np.ndarray) -> np.ndarray:
        grey = np.where(text, grey[~text].mean(), grey).astype(np.float32)
        edge = cv2.GaussianBlur(grey, (0, 0), 1.0) - cv2.GaussianBlur(grey, (0, 0), 5.0)
        return np.where(text, 0.0, edge / (np.sqrt(cv2.GaussianBlur(edge * edge, (0, 0), 8.0)) + 0.05))

    a, b = outlines(scene), outlines(dark)
    return float((a * b).sum() / math.sqrt(float((a * a).sum() * (b * b).sum()) + 1e-9))


class CameraHealthGuard:
    """Detects camera sabotage (lens blackout, spray/cloth cover) and prolonged signal loss. Lamps switched off are no
    sabotage, and whatever makes the picture dark is told once, not every few minutes until morning. A camera that comes on
    in the dark was not covered by anybody, and one that was away while the computer slept was not cut off."""

    LAMPS_OFF = 0.45  # `same_place` above this: the place is still there, only dark
    DIM = 45.0  # in a picture this dark a lack of contrast is no sign of a cover
    DRAWN = 0.9  # so much of a picture in one single tone: drawn ("no signal", camera switched off by its own key), no view
    SCENE_SEC = 8.0  # the place is remembered as an average over so long: a hand on its way to the lens leaves no trace
    OVER_SEC = 5.0  # good pictures for so long end a blackout
    RECOVER_LUMA = 24.0  # dim night flicker below this does not re-arm a blackout alarm

    def __init__(
        self,
        sustain_sec: float = 4.0,
        signal_loss_sec: float = 20.0,
        cooldown_sec: float = 300.0,
    ) -> None:
        self.sustain_sec = float(sustain_sec)
        self.signal_loss_sec = float(signal_loss_sec)
        self.cooldown_sec = float(cooldown_sec)
        self._state: Dict[str, Dict[str, Any]] = {}

    def _slot(self, camera_name: str, now: float) -> Dict[str, Any]:
        st = self._state.setdefault(
            camera_name,
            {
                "last_ok_ts": -1e9,  # last view of the place in good light
                "last_picture_ts": None,
                "asked_ts": -1e9,
                "awake_ts": now,
                "tamper_since": 0.0,
                "tamper_kind": "",
                "last_alert_ts": -1e9,
                "last_luma": 128.0,
                "last_std": 40.0,
                "last_lap": 100.0,
                "scene": None,  # the place in the light
                "scene_ts": 0.0,
                "dark": None,  # sum of the dark pictures ...
                "looks": 0,  # ... and how many they are
                "told": False,  # this blackout is reported, or known to be harmless
                "good_since": None,
            },
        )
        if now - st["asked_ts"] > self.signal_loss_sec:
            st["awake_ts"] = now  # nobody has asked for so long: the computer slept
        st["asked_ts"] = now
        return st

    def update(self, camera_name: str, frame: np.ndarray, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Inspect a frame (< 0.3 ms) and return a tamper alert dict if sabotage is sustained."""
        t = time.time() if now is None else float(now)
        st = self._slot(camera_name, t)
        if frame is None or frame.size == 0:
            return None
        st["last_picture_ts"] = t

        small = cv2.resize(frame, (128, 72), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        mean_luma = float(np.mean(gray))
        std_luma = float(np.std(gray))
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        st["last_luma"] = round(mean_luma, 1)
        st["last_std"] = round(std_luma, 1)
        st["last_lap"] = round(lap_var, 1)

        kind = ""
        reason = ""
        if mean_luma < 14.0 and std_luma < 10.0:
            kind = "blackout"
            reason = "Kamera görüntüsü tamamen karardı (lens kapatılmış veya ışık kesilmiş olabilir)."
        elif std_luma < 11.5 and lap_var < 12.0:
            kind = "covered"
            reason = "Kamera lensi kapatılmış / engellenmiş (sprey, bez veya bant şüphesi)."

        if not kind:
            st["tamper_since"] = 0.0
            st["tamper_kind"] = ""
            st["dark"], st["looks"] = None, 0
            if np.bincount(gray.ravel()).max() >= self.DRAWN * gray.size:
                st["last_ok_ts"], st["good_since"] = -1e9, None  # the view was gone before it got dark
                return None
            st["last_ok_ts"] = t
            if mean_luma >= self.RECOVER_LUMA:
                if st["good_since"] is None or t < st["good_since"]:
                    st["good_since"] = t
                if t - st["good_since"] >= self.OVER_SEC:
                    st["told"] = False
            else:
                st["good_since"] = None
            grey = gray.astype(np.float32)
            share = 1.0 - math.exp(-max(0.0, t - st["scene_ts"]) / self.SCENE_SEC)
            st["scene"] = grey if st["scene"] is None else st["scene"] + share * (grey - st["scene"])
            st["scene_ts"] = t
            return None

        st["good_since"] = None
        if not st["told"]:
            # Between black and nearly black every fraction counts: averaged before rounding, and over all looks.
            whole = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            grey = cv2.resize(whole.astype(np.float32), (128, 72), interpolation=cv2.INTER_AREA)
            st["dark"], st["looks"] = grey if st["dark"] is None else st["dark"] + grey, st["looks"] + 1
        if st["tamper_since"] <= 0.0:
            st["tamper_since"] = t
            st["tamper_kind"] = kind
            return None

        if (t - st["tamper_since"]) >= self.sustain_sec and not st["told"] and (t - st["last_alert_ts"]) >= self.cooldown_sec:
            st["told"] = True
            if st["tamper_since"] - st["last_ok_ts"] > self.signal_loss_sec:
                return None  # dark from the start: there was no view to cover
            dark = st["dark"] / st["looks"]
            if float(dark.mean()) < self.DIM and same_place(st["scene"], dark) >= self.LAMPS_OFF:
                return None
            st["last_alert_ts"] = t
            return {
                "camera_name": camera_name,
                "kind": kind,
                "reason": reason,
                "mean_luma": st["last_luma"],
                "std_luma": st["last_std"],
                "lap_var": st["last_lap"],
            }
        return None

    def check_signal_lost(self, camera_name: str, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Emit a signal-loss tamper alert if a previously live camera stays offline >= signal_loss_sec."""
        t = time.time() if now is None else float(now)
        st = self._slot(camera_name, t)
        if st["last_picture_ts"] is None:
            return None
        slept = st["awake_ts"] > st["last_picture_ts"]
        away = t - (st["awake_ts"] if slept else st["last_picture_ts"])
        patience = self.signal_loss_sec * (2.0 if slept else 1.0)  # after a sleep a camera takes up to 20 seconds to come back
        if away >= patience and (t - st["last_alert_ts"]) >= self.cooldown_sec:
            st["last_alert_ts"] = t
            st["good_since"] = None
            return {
                "camera_name": camera_name,
                "kind": "signal_lost",
                "reason": f"Kamera bağlantısı {int(away)} saniyedir kesik (kablo / NVR / güç kontrolü yapın).",
            }
        return None

    def view_is_back(self, camera_name: str) -> bool:
        """Whether the camera shows the place again, long enough to take a warning back."""
        st = self._state.get(camera_name)
        return st is not None and st["good_since"] is not None and st["asked_ts"] - st["good_since"] >= self.OVER_SEC
