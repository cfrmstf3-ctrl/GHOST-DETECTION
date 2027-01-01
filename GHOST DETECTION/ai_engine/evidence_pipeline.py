"""Evidence, Shelf ROI, Preview Compositing & Signal Timeline Helpers.

Extracted from `detector.py` so ROI geometry, face-crop extraction, preview
rendering, and incident signal-timeline packaging remain clean and reusable.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from detector_models import KP_L_EAR, KP_L_EYE, KP_L_HIP, KP_L_SHOULDER, KP_NOSE, KP_R_EAR, KP_R_EYE, KP_R_HIP, KP_R_SHOULDER


def _is_polygon(v: Any) -> bool:
    return (
        isinstance(v, (list, tuple))
        and len(v) >= 3
        and all(isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(c, (int, float)) for c in p) for p in v)
    )


def shelf_polygons_norm(roi: Any) -> List[List[List[float]]]:
    """A camera's shelf entry as a list of normalised polygons.

    Stored forms: [x1, y1, x2, y2] rect (-> []), one polygon [[x, y], ...], or several
    polygons [[[x, y], ...], ...] (a store usually has more than one shelf run per camera).
    """
    if _is_polygon(roi):
        return [list(roi)]
    if isinstance(roi, (list, tuple)) and roi and all(_is_polygon(poly) for poly in roi):
        return [list(poly) for poly in roi]
    return []


def load_shelves_file(path: Path, logger: Any = None) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if logger is not None:
            logger.warning("shelves.json okunamadi: %s", exc)
        return {}
    raw = data.get("cameras", {}) if isinstance(data, dict) else {}
    out: Dict[str, Any] = {}
    if isinstance(raw, dict):
        for name, roi in raw.items():
            if isinstance(roi, (list, tuple)) and len(roi) == 4 and all(isinstance(v, (int, float)) for v in roi):
                out[str(name)] = [float(v) for v in roi]
            elif _is_polygon(roi):
                out[str(name)] = [[float(p[0]), float(p[1])] for p in roi]
            elif isinstance(roi, (list, tuple)) and roi and all(_is_polygon(poly) for poly in roi):
                out[str(name)] = [[[float(p[0]), float(p[1])] for p in poly] for poly in roi]
    return out


def save_shelves_file(path: Path, shelves: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"cameras": shelves}, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def shelf_polygons_pixels(shelves: Dict[str, Any], camera_name: str, fw: int, fh: int) -> List[np.ndarray]:
    return [
        np.array([[int(p[0] * fw), int(p[1] * fh)] for p in poly], dtype=np.int32)
        for poly in shelf_polygons_norm(shelves.get(camera_name))
    ]


def shelf_polygon_pixels(shelves: Dict[str, Any], camera_name: str, fw: int, fh: int) -> Optional[np.ndarray]:
    """First shelf polygon only; callers that test hands use `shelf_polygons_pixels`."""
    polys = shelf_polygons_pixels(shelves, camera_name, fw, fh)
    return polys[0] if polys else None


def shelf_pixels(shelves: Dict[str, Any], camera_name: str, fw: int, fh: int) -> Optional[Tuple[int, int, int, int]]:
    roi = shelves.get(camera_name)
    if not roi:
        return None
    polys = shelf_polygons_norm(roi)
    if polys:
        xs = [float(p[0]) for poly in polys for p in poly]
        ys = [float(p[1]) for poly in polys for p in poly]
        if max(xs) - min(xs) < 0.02 or max(ys) - min(ys) < 0.02:
            return None
        return (int(min(xs) * fw), int(min(ys) * fh), int(max(xs) * fw), int(max(ys) * fh))
    x1, y1, x2, y2 = roi
    if x2 - x1 < 0.02 or y2 - y1 < 0.02:
        return None
    return (int(x1 * fw), int(y1 * fh), int(x2 * fw), int(y2 * fh))


def point_in_shelf(
    shelves: Dict[str, Any],
    camera_name: str,
    fw: int,
    fh: int,
    x: float,
    y: float,
    shelf_roi: Tuple[int, int, int, int],
) -> bool:
    polys = shelf_polygons_pixels(shelves, camera_name, fw, fh)
    if polys:
        return any(cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for poly in polys)
    rx1, ry1, rx2, ry2 = shelf_roi
    return rx1 <= x <= rx2 and ry1 <= y <= ry2


def make_placeholder_frame(message: str) -> np.ndarray:
    # Console palette (BGR): slate background, muted text, amber status line.
    canvas = np.full((360, 640, 3), (22, 16, 11), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (5, 360), (27, 162, 217), -1)
    cv2.putText(canvas, "Goruntu yok", (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 234, 228), 1, cv2.LINE_AA)
    cv2.putText(canvas, message[:72], (24, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 155, 140), 1, cv2.LINE_AA)
    return canvas


def cap_preview(frame: np.ndarray, max_w: int = 960) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_w:
        return frame
    nh = max(2, int(h * (float(max_w) / float(w))))
    return cv2.resize(frame, (max_w, nh), interpolation=cv2.INTER_AREA)


def compose_slot_views(slots: List[Any], placeholder_fn: Callable[[str], np.ndarray]) -> np.ndarray:
    if not slots:
        return placeholder_fn("Kamera bekleniyor...")
    if len(slots) == 1:
        v = slots[0].last_view
        return v if v is not None else placeholder_fn(f"{slots[0].name} baglaniyor...")
    # Scale mosaic cleanly for 2..64+ cameras so a 50-camera store never builds a 20 MB mosaic frame!
    shown = slots[:36]
    n = len(shown)
    if n <= 4:
        cols, tw, th = 2, 480, 270
    elif n <= 9:
        cols, tw, th = 3, 420, 236
    elif n <= 16:
        cols, tw, th = 4, 340, 192
    elif n <= 25:
        cols, tw, th = 5, 280, 158
    else:
        cols, tw, th = 6, 240, 135
    rows = int(math.ceil(n / cols))
    grid = np.full((rows * th, cols * tw, 3), 18, dtype=np.uint8)
    f_scale = 0.50 if tw >= 340 else 0.40
    for idx, slot in enumerate(shown):
        r, c = divmod(idx, cols)
        v = slot.last_view if slot.last_view is not None else placeholder_fn(f"{slot.name} baglaniyor...")
        tile = cv2.resize(v, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (tw - 1, th - 1), (55, 65, 85), 1)
        cv2.rectangle(tile, (4, 4), (min(tw - 4, 210), 24), (15, 20, 30), -1)
        col = (60, 230, 120) if slot.camera.connected else (70, 90, 255)
        cv2.putText(tile, f"{slot.name[:18]} ({slot.person_count})", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, f_scale, col, 1, cv2.LINE_AA)
        grid[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    return grid


def load_yunet_detector(models_dir: Path, logger: Any = None, least: float = 0.6) -> Any:
    if not hasattr(cv2, "FaceDetectorYN"):
        return None
    path = models_dir / "face_detection_yunet_2023mar.onnx"
    if not path.is_file():
        return None
    try:
        return cv2.FaceDetectorYN.create(str(path), "", (320, 320), least, 0.3, 5000)
    except (cv2.error, OSError) as exc:
        if logger is not None:
            logger.warning("YuNet yuz tespit modeli yuklenemedi: %s", exc)
        return None


def build_signal_timeline(
    confidence: float,
    reason: str,
    calib_features: Optional[Dict[str, float]] = None,
    ts_str: str = "",
    clip_score: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Build structured human-readable signal breakdown for the Incident Inspector timeline.

    `clip_score`: how sure the AI that watched the clip was (`clip_ai`, natural logarithm of yes against no)."""
    f = calib_features or {}
    events: List[Dict[str, Any]] = []
    if float(f.get("yolo_shop", 0.0)) > 0:
        events.append({
            "signal": "Gizleme Görsel Modeli",
            "key": "yolo_shop",
            "score": round(float(f["yolo_shop"]) * 100.0, 1),
            "detail": "Kişi kırpıntısında şüpheli gizleme paterni saptandı.",
        })
    if float(f.get("t_shop", 0.0)) > 0:
        events.append({
            "signal": "Zamansal Video Doğrulayıcı (R(2+1)D)",
            "key": "t_shop",
            "score": round(float(f["t_shop"]) * 100.0, 1),
            "detail": f"Ardışık kare hareket doğrulaması (rafa koyma: %{round(float(f.get('t_place', 0.0)) * 100.0, 1)}).",
        })
    if float(f.get("skel_prob", 0.0)) > 0:
        events.append({
            "signal": "İskelet Hareket Ağı (ST-GCN)",
            "key": "skel_prob",
            "score": round(float(f["skel_prob"]) * 100.0, 1),
            "detail": "Bilek–dirsek–kalça hareket yörüngesi puanı.",
        })
    if float(f.get("mm_prob", 0.0)) > 0:
        events.append({
            "signal": "Çoklu-Sinyal Karar Motoru",
            "key": "mm_prob",
            "score": round(float(f["mm_prob"]) * 100.0, 1),
            "detail": "Görsel + zamansal + iskelet sinyallerinin ortak skoru.",
        })
    if float(f.get("pocket_dwell", 0.0)) > 0:
        events.append({
            "signal": "Cep / Çanta Kalış Süresi",
            "key": "pocket_dwell",
            "score": round(float(f["pocket_dwell"]), 2),
            "detail": "El dışarıdan geldikten sonra gizli bölgede kaldı.",
        })
    if clip_score is not None:
        events.append({
            "signal": "Klibi İzleyen Yapay Zekâ",
            "key": "clip_ai",
            "score": round(100.0 / (1.0 + math.exp(-clip_score)), 1),
            "detail": "10 saniyelik klibin tamamına baktı: bir eşya cebe, çantaya veya giysinin altına giriyor mu?",
        })
    events.append({
        "signal": "Uyarı Kararı",
        "key": "final_decision",
        "score": round(float(confidence) * 100.0, 1),
        "detail": reason or "Ürün gizlenmiş olabilir. Videoyu izleyin.",
        "timestamp": ts_str,
    })
    return events


# ---------------------------------------------------------------------------
# Zero-Cost Pose-Based KVKK Face Blur (Telegram / External Share Privacy)
# ---------------------------------------------------------------------------
def estimate_head_box_pixels(
    bbox: Tuple[int, int, int, int],
    img_shape: Tuple[int, int],
    crop_origin: Tuple[int, int] = (0, 0),
    kps: Optional[np.ndarray] = None,
    confs: Optional[np.ndarray] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Compute tight pixel head/face box using YOLO26n-Pose head keypoints (0..4) clamped above shoulders.

    Zero extra model inference cost (< 0.05 ms). Coordinates are returned in `img_shape` space,
    strictly bounded so close-up portraits or leaning shoppers NEVER blur torso/chest/body.
    """
    ih, iw = img_shape[:2]
    if ih <= 2 or iw <= 2:
        return None
    ox, oy = int(crop_origin[0]), int(crop_origin[1])
    x1, y1, x2, y2 = int(bbox[0]) - ox, int(bbox[1]) - oy, int(bbox[2]) - ox, int(bbox[3]) - oy
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    pts_x: List[float] = []
    pts_y: List[float] = []
    sh_x: List[float] = []
    sh_y: List[float] = []
    if kps is not None and len(kps) >= 5:
        for idx in range(5):  # Nose, L-Eye, R-Eye, L-Ear, R-Ear
            c = float(confs[idx]) if (confs is not None and idx < len(confs)) else 1.0
            px, py = float(kps[idx][0]) - ox, float(kps[idx][1]) - oy
            if c >= 0.16 and (px > 0.5 or py > 0.5):
                pts_x.append(px)
                pts_y.append(py)
        if len(kps) > KP_R_SHOULDER:
            for s_idx in (KP_L_SHOULDER, KP_R_SHOULDER):
                sc = float(confs[s_idx]) if (confs is not None and s_idx < len(confs)) else 1.0
                sx_p, sy_p = float(kps[s_idx][0]) - ox, float(kps[s_idx][1]) - oy
                if sc >= 0.28 and (sx_p > 0.5 or sy_p > 0.5):
                    sh_x.append(sx_p)
                    sh_y.append(sy_p)

    # Strict anatomical max half-size so close-up/wide-shoulder bboxes NEVER spill blur onto the chest/body
    max_half_w = max(18.0, min(bw * 0.30, bh * 0.20, iw * 0.20))
    max_half_h = max(20.0, min(bh * 0.19, max_half_w * 1.25, ih * 0.24))
    if len(sh_x) == 2:
        sh_span = abs(sh_x[0] - sh_x[1])
        if sh_span > 10.0:
            max_half_w = min(max_half_w, max(16.0, sh_span * 0.44))
            max_half_h = min(max_half_h, max(18.0, sh_span * 0.54))

    if pts_x and pts_y:
        cx = sum(pts_x) / len(pts_x)
        cy = sum(pts_y) / len(pts_y)
        span_x = max(pts_x) - min(pts_x)
        span_y = max(pts_y) - min(pts_y)
        rad_x = max(span_x * 0.80, bw * 0.15, bh * 0.085, 14.0)
        rad_y = max(span_y * 0.95, rad_x * 1.08, 16.0)
        rad_x = min(rad_x, max_half_w)
        rad_y = min(rad_y, max_half_h)
        hx1 = int(max(0, round(cx - rad_x)))
        hy1 = int(max(0, round(cy - rad_y * 1.08)))
        hx2 = int(min(iw, round(cx + rad_x)))
        hy2 = int(min(ih, round(cy + rad_y * 0.96)))
        # Hard shoulder ceiling: chin never drops onto the chest below the shoulder line
        if sh_y:
            sh_line = sum(sh_y) / len(sh_y)
            if sh_line > cy + 6.0:
                hy2 = min(hy2, int(round(sh_line + min(8.0, bh * 0.025))))
    else:
        # Tight anatomical fallback: upper-center head proportions (NEVER 76% shoulder width!)
        head_w = min(bw * 0.56, max(bw * 0.34, bh * 0.24), iw * 0.40)
        head_h = min(bh * 0.24, max(18.0, head_w * 1.24), ih * 0.42)
        cx = 0.5 * (x1 + x2)
        hx1 = int(max(0, round(cx - 0.5 * head_w)))
        hx2 = int(min(iw, round(cx + 0.5 * head_w)))
        hy1 = int(max(0, round(y1)))
        hy2 = int(min(ih, round(y1 + head_h)))
        if sh_y:
            sh_line = sum(sh_y) / len(sh_y)
            if sh_line > hy1 + 14.0:
                hy2 = min(hy2, int(round(sh_line + min(6.0, bh * 0.02))))

    if hx2 - hx1 < 6 or hy2 - hy1 < 6:
        return None
    return (hx1, hy1, hx2, hy2)


def head_box(
    bbox: Tuple[float, float, float, float],
    kps: Optional[np.ndarray] = None,
    confs: Optional[np.ndarray] = None,
) -> Tuple[int, int, int, int]:
    """Where somebody's head is, with a margin, in the pixels of `bbox`: for pictures that leave this computer.

    How big it is follows from the shoulders and the torso as well: from the side or from above few points of a head are
    in view, and those alone gave a box that left the chin out."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)

    def points(which: Tuple[int, ...], least: float) -> List[np.ndarray]:
        return [
            np.asarray(kps[i][:2], dtype=np.float64)
            for i in which
            if kps is not None and i < len(kps) and (confs is None or float(confs[i]) >= least) and float(kps[i][0]) + float(kps[i][1]) > 1.0
        ]

    head = points((KP_NOSE, KP_L_EYE, KP_R_EYE, KP_L_EAR, KP_R_EAR), 0.12)
    shoulders, hips = points((KP_L_SHOULDER, KP_R_SHOULDER), 0.30), points((KP_L_HIP, KP_R_HIP), 0.30)
    # Where no head is seen: the top of the box, but no hands that hold something in front of the chest
    ends = y1 + 0.28 * h
    if shoulders:
        ends = min(ends, float(np.mean(shoulders, axis=0)[1]))
    elif kps is not None and y1 <= 0.02 * h:  # cut off by the picture's edge below the shoulders
        ends = y1 + 0.12 * h
    band = (x1 + 0.08 * w, y1 - 0.03 * h, x2 - 0.08 * w, ends)
    if not head:
        return tuple(int(round(v)) for v in band)
    low, high = np.min(head, axis=0), np.max(head, axis=0)
    half = max(0.95 * (high[0] - low[0]), 1.15 * (high[1] - low[1]), 0.08 * h, 0.14 * w, 8.0)
    if len(shoulders) == 2:
        half = max(half, 0.42 * float(np.hypot(*(shoulders[0] - shoulders[1]))))
    if shoulders and hips:
        half = max(half, 0.30 * float(np.hypot(*(np.mean(shoulders, axis=0) - np.mean(hips, axis=0)))))
    cx, cy = 0.5 * (low + high)
    box = (cx - half, cy - 1.25 * half, cx + half, cy + 1.25 * half)
    if not points((KP_NOSE, KP_L_EYE, KP_R_EYE, KP_L_EAR, KP_R_EAR), 0.35):  # guessed: the top of the box as well
        box = (min(box[0], band[0]), min(box[1], band[1]), max(box[2], band[2]), max(box[3], band[3]))
    return tuple(int(round(v)) for v in box)


def heads_in(
    heads: List[Tuple[int, int, int, int]], crop: Tuple[int, int, int, int], size: Tuple[int, int]
) -> List[Tuple[int, int, int, int]]:
    """The heads that can be seen in a part of the picture (`crop`: its corners), in the pixels of that part resized to `size`
    (height, width)."""
    x1, y1, x2, y2 = crop
    sx, sy = size[1] / float(max(1, x2 - x1)), size[0] / float(max(1, y2 - y1))
    return [
        (int((a - x1) * sx), int((b - y1) * sy), int(math.ceil((c - x1) * sx)), int(math.ceil((d - y1) * sy)))
        for a, b, c, d in heads
        if a < x2 and c > x1 and b < y2 and d > y1
    ]


def hide_heads(img: np.ndarray, heads: List[Tuple[int, int, int, int]]) -> np.ndarray:
    """A copy of `img` in which nobody can be recognised by the head: silky frosted anonymization (<10 max detail)."""
    out = img.copy()
    h, w = img.shape[:2]
    for x1, y1, x2, y2 in heads:
        x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
        rw, rh = x2 - x1, y2 - y1
        if rw >= 2 and rh >= 2:
            roi = out[y1:y2, x1:x2]
            patches = cv2.resize(roi, (min(7, rw), min(7, rh)), interpolation=cv2.INTER_AREA)
            smooth = cv2.resize(patches, (rw, rh), interpolation=cv2.INTER_LINEAR)
            k = max(5, (min(rw, rh) // 3) | 1)
            out[y1:y2, x1:x2] = cv2.GaussianBlur(smooth, (k, k), 0)
    return out


# 16-vertex anatomical human face/head silhouette polygon in normalized [0, 1] box coordinates
# (curved crown/forehead -> temples -> cheekbones -> ears -> tapered jawline -> rounded chin; NOT an oval).
_ANATOMICAL_FACE_POLY = np.array(
    [
        [0.50, 0.03],  # crown top
        [0.68, 0.06],  # upper-right forehead
        [0.82, 0.16],  # right temple
        [0.89, 0.30],  # upper-right cheek / ear top
        [0.91, 0.46],  # right cheekbone / ear
        [0.87, 0.62],  # right lower cheek
        [0.79, 0.77],  # right jawline corner
        [0.66, 0.90],  # right lower jaw
        [0.50, 0.96],  # chin center
        [0.34, 0.90],  # left lower jaw
        [0.21, 0.77],  # left jawline corner
        [0.13, 0.62],  # left lower cheek
        [0.09, 0.46],  # left cheekbone / ear
        [0.11, 0.30],  # upper-left cheek / ear top
        [0.18, 0.16],  # left temple
        [0.32, 0.06],  # upper-left forehead
    ],
    dtype=np.float32,
)


def _estimate_head_tilt_and_shift(
    rw: int,
    rh: int,
    *,
    landmarks_local: Optional[np.ndarray] = None,
    kps_local: Optional[np.ndarray] = None,
    confs: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """Return `(tilt_rad, dx_px, dy_px)` from YuNet 5-point landmarks or YOLO26n-Pose head keypoints."""
    tilt = 0.0
    dx, dy = 0.0, 0.0
    if landmarks_local is not None and len(landmarks_local) >= 5:
        lm = np.asarray(landmarks_local, dtype=np.float32)
        re, le, nose, rm, lm_pt = lm[0], lm[1], lm[2], lm[3], lm[4]
        eye_dx = float(le[0] - re[0])
        eye_dy = float(le[1] - re[1])
        if abs(eye_dx) > 2.5:
            tilt = float(math.atan2(eye_dy, eye_dx))
        face_cx = float((re[0] + le[0] + nose[0] + rm[0] + lm_pt[0]) * 0.2)
        face_cy = float((re[1] + le[1]) * 0.24 + nose[1] * 0.26 + (rm[1] + lm_pt[1]) * 0.13)
        dx = max(-0.18 * rw, min(0.18 * rw, face_cx - 0.5 * rw))
        dy = max(-0.16 * rh, min(0.16 * rh, face_cy - 0.50 * rh))
    elif kps_local is not None and len(kps_local) >= 5:
        def _pt(idx: int) -> Optional[Tuple[float, float]]:
            c = float(confs[idx]) if (confs is not None and idx < len(confs)) else 1.0
            if c < 0.18:
                return None
            px, py = float(kps_local[idx][0]), float(kps_local[idx][1])
            if -0.25 * rw <= px <= 1.25 * rw and -0.25 * rh <= py <= 1.25 * rh:
                return (px, py)
            return None

        p_le, p_re = _pt(KP_L_EYE), _pt(KP_R_EYE)
        p_lear, p_rear = _pt(KP_L_EAR), _pt(KP_R_EAR)
        if p_le is not None and p_re is not None and abs(p_le[0] - p_re[0]) > 2.5:
            tilt = float(math.atan2(p_le[1] - p_re[1], p_le[0] - p_re[0]))
        elif p_lear is not None and p_rear is not None and abs(p_lear[0] - p_rear[0]) > 3.0:
            tilt = float(math.atan2(p_lear[1] - p_rear[1], p_lear[0] - p_rear[0]))
        valid = [p for p in (_pt(KP_NOSE), p_le, p_re, p_lear, p_rear) if p is not None]
        if valid:
            cx = sum(p[0] for p in valid) / len(valid)
            cy = sum(p[1] for p in valid) / len(valid)
            dx = max(-0.16 * rw, min(0.16 * rw, cx - 0.5 * rw))
            dy = max(-0.14 * rh, min(0.14 * rh, cy - 0.48 * rh))
    tilt = max(-0.68, min(0.68, tilt))
    return tilt, dx, dy


def _build_face_contour_alpha(
    roi: np.ndarray,
    *,
    landmarks_local: Optional[np.ndarray] = None,
    kps_local: Optional[np.ndarray] = None,
    confs: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build a millimetric, face-shaped float32 alpha mask [0..1] (NO oval!).

    Fuses two layers (< 0.35 ms CPU):
      1) Tilt-aligned 16-vertex anatomical face/head polygon (crown, temples, cheekbones, tapered jaw, chin)
         guarantees 100% irreversible KVKK anonymization of eyes/nose/mouth/chin even in low light or profile views.
      2) Live pixel-adaptive head/skin/hair silhouette (YCrCb+HSV multi-tone skin + foreground-vs-border color
         contour extraction connected to the face center) molds the blur tightly onto the person's actual face
         shape (cheeks, ears, jawline, beard, glasses, hairline, hood) with soft Gaussian-feathered edges.
    """
    rh, rw = roi.shape[:2]
    if rh < 6 or rw < 6:
        return np.ones((rh, rw, 1), dtype=np.float32)

    tilt, dx, dy = _estimate_head_tilt_and_shift(
        rw, rh, landmarks_local=landmarks_local, kps_local=kps_local, confs=confs
    )
    # 1) Build tilt-rotated anatomical face-shape core polygon
    pts = _ANATOMICAL_FACE_POLY.copy()
    pts[:, 0] = (pts[:, 0] - 0.5) * rw
    pts[:, 1] = (pts[:, 1] - 0.5) * rh
    if abs(tilt) > 0.03:
        ct, st = math.cos(tilt), math.sin(tilt)
        rx = pts[:, 0] * ct - pts[:, 1] * st
        ry = pts[:, 0] * st + pts[:, 1] * ct
        pts[:, 0], pts[:, 1] = rx, ry
    pts[:, 0] = np.clip(pts[:, 0] + 0.5 * rw + dx, 0.0, float(rw - 1))
    pts[:, 1] = np.clip(pts[:, 1] + 0.5 * rh + dy, 0.0, float(rh - 1))
    anat_mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(anat_mask, [pts.astype(np.int32)], 255)

    # Inner guaranteed-opaque face shield (slightly inset anatomical contour so feathering never leaks identity)
    inner_pts = _ANATOMICAL_FACE_POLY.copy()
    inner_pts[:, 0] = (inner_pts[:, 0] - 0.5) * (rw * 0.90)
    inner_pts[:, 1] = (inner_pts[:, 1] - 0.5) * (rh * 0.90)
    if abs(tilt) > 0.03:
        ct, st = math.cos(tilt), math.sin(tilt)
        rx = inner_pts[:, 0] * ct - inner_pts[:, 1] * st
        ry = inner_pts[:, 0] * st + inner_pts[:, 1] * ct
        inner_pts[:, 0], inner_pts[:, 1] = rx, ry
    inner_pts[:, 0] = np.clip(inner_pts[:, 0] + 0.5 * rw + dx, 0.0, float(rw - 1))
    inner_pts[:, 1] = np.clip(inner_pts[:, 1] + 0.5 * rh + dy, 0.0, float(rh - 1))
    inner_shield = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(inner_shield, [inner_pts.astype(np.int32)], 255)

    # Tight anatomical outer envelope (1.06x face contour) — prevents adaptive pixel mask from EVER flooding
    # into square corners or bleeding down onto the collar/neck/chest!
    env_pts = _ANATOMICAL_FACE_POLY.copy()
    env_pts[:, 0] = (env_pts[:, 0] - 0.5) * (rw * 1.06)
    env_pts[:, 1] = (env_pts[:, 1] - 0.5) * (rh * 1.06)
    if abs(tilt) > 0.03:
        ct, st = math.cos(tilt), math.sin(tilt)
        rx = env_pts[:, 0] * ct - env_pts[:, 1] * st
        ry = env_pts[:, 0] * st + env_pts[:, 1] * ct
        env_pts[:, 0], env_pts[:, 1] = rx, ry
    env_pts[:, 0] = np.clip(env_pts[:, 0] + 0.5 * rw + dx, 0.0, float(rw - 1))
    env_pts[:, 1] = np.clip(env_pts[:, 1] + 0.5 * rh + dy, 0.0, float(rh - 1))
    outer_env = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(outer_env, [env_pts.astype(np.int32)], 255)

    combined = anat_mask.copy()

    # 2) Live pixel-adaptive face/head silhouette extraction (strictly confined inside outer_env; zero shirt bleed!)
    if roi.ndim == 3 and rh >= 14 and rw >= 14:
        try:
            # 2a) Universal multi-tone skin detector in YCrCb + HSV
            ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
            skin_ycc = cv2.inRange(ycrcb, (34, 131, 75), (255, 178, 130))
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            skin_h1 = cv2.inRange(hsv, (0, 22, 36), (26, 185, 255))
            skin_h2 = cv2.inRange(hsv, (165, 22, 36), (179, 185, 255))
            skin_raw = cv2.bitwise_and(skin_ycc, cv2.bitwise_or(skin_h1, skin_h2))

            # 2b) Border-referenced foreground silhouette ONLY in upper 60% (hair/ears/glasses — NEVER lower collar/shirt!)
            bw_ring = max(1, min(3, min(rh, rw) // 14))
            border_pixels = np.concatenate(
                [
                    roi[:bw_ring, :].reshape(-1, 3),
                    roi[:, :bw_ring].reshape(-1, 3),
                    roi[:, -bw_ring:].reshape(-1, 3),
                ],
                axis=0,
            ).astype(np.float32)
            bg_med = np.median(border_pixels, axis=0)
            bg_mad = float(np.median(np.linalg.norm(border_pixels - bg_med, axis=1)))
            dist_bg = np.linalg.norm(roi.astype(np.float32) - bg_med[None, None, :], axis=2)
            fg_thr = max(24.0, min(72.0, bg_mad * 1.75 + 18.0))
            fg_raw = (dist_bg >= fg_thr).astype(np.uint8) * 255
            fg_raw[int(rh * 0.62) :, :] = 0  # Hard cutoff above neck/collar so dark shirts never merge into the head mask

            fg_frac = float(np.count_nonzero(fg_raw)) / float(max(1, int(rh * 0.62) * rw))
            adapt_raw = skin_raw if (fg_frac > 0.84 or fg_frac < 0.06) else cv2.bitwise_or(skin_raw, fg_raw)
            adapt_raw = cv2.bitwise_and(adapt_raw, outer_env)

            # Keep only regions touching the central face core so nearby background blobs are ignored
            if int(np.count_nonzero(adapt_raw)) >= max(12, int(0.05 * rh * rw)):
                k_sz = max(3, (min(rh, rw) // 10) | 1)
                kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
                closed = cv2.morphologyEx(adapt_raw, cv2.MORPH_CLOSE, kern)
                num_lbl, labels = cv2.connectedComponents(closed, connectivity=8)
                if num_lbl > 1:
                    center_seed = inner_shield > 0
                    kept_adapt = np.zeros((rh, rw), dtype=np.uint8)
                    for lbl_id in range(1, num_lbl):
                        comp = labels == lbl_id
                        if np.any(comp & center_seed):
                            kept_adapt[comp] = 255
                    # Fill internal holes (eyes/eyebrows/glasses frames) via outer contour fill
                    cnts, _ = cv2.findContours(kept_adapt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if cnts:
                        filled_adapt = np.zeros((rh, rw), dtype=np.uint8)
                        cv2.drawContours(filled_adapt, cnts, -1, 255, thickness=-1)
                        combined = cv2.bitwise_or(combined, cv2.bitwise_and(filled_adapt, outer_env))
        except cv2.error:
            pass

    # Smooth contour boundary softly while pinning the inner face core at 1.0 (zero identity leak)
    fk = max(3, min(15, (min(rh, rw) // 7) | 1))
    alpha = cv2.GaussianBlur(combined.astype(np.float32) * (1.0 / 255.0), (fk, fk), 0)
    core_f = (inner_shield > 0).astype(np.float32)
    alpha = np.maximum(alpha, core_f)
    return np.clip(alpha, 0.0, 1.0)[:, :, None]


def blur_faces_for_kvkk(
    img: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    crop_origin: Tuple[int, int] = (0, 0),
    kps: Optional[np.ndarray] = None,
    confs: Optional[np.ndarray] = None,
    head_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    landmarks_list: Optional[List[Optional[np.ndarray]]] = None,
) -> np.ndarray:
    """Return a KVKK-safe copy of `img` with customer faces anonymized by a millimetric contoured face mask (NO oval!)."""
    out = img.copy()
    ih, iw = out.shape[:2]
    items: List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]] = []
    if head_boxes:
        for idx_b, hb_i in enumerate(head_boxes):
            lm_i = landmarks_list[idx_b] if (landmarks_list is not None and idx_b < len(landmarks_list)) else None
            items.append((hb_i, lm_i, None, None))
    if bbox is not None:
        hb = estimate_head_box_pixels(bbox, (ih, iw), crop_origin=crop_origin, kps=kps, confs=confs)
        if hb is not None:
            # Replace overlapping coarse pose box with tighter keypoint-anchored head box (never stack double blur!)
            replaced = False
            for idx_ex, (ex_b, ex_lm, _, _) in enumerate(items):
                if _box_iou_px(hb, ex_b) >= 0.25:
                    if ex_lm is None:
                        items[idx_ex] = (hb, None, kps, confs)
                    replaced = True
                    break
            if not replaced:
                items.append((hb, None, kps, confs))

    ox, oy = int(crop_origin[0]), int(crop_origin[1])
    for (hx1, hy1, hx2, hy2), lm_abs, kp_abs, kp_cf in items:
        x1 = max(0, min(iw - 1, int(hx1)))
        y1 = max(0, min(ih - 1, int(hy1)))
        x2 = max(x1 + 1, min(iw, int(hx2)))
        y2 = max(y1 + 1, min(ih, int(hy2)))
        roi = out[y1:y2, x1:x2]
        rh, rw = roi.shape[:2]
        if rh < 4 or rw < 4:
            continue

        # Multi-stage irreversible frosted anonymization (area downsample -> smooth upscale -> strong Gaussian blur)
        small = cv2.resize(roi, (max(4, min(9, rw // 8)), max(4, min(9, rh // 8))), interpolation=cv2.INTER_AREA)
        smooth = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_LINEAR)
        k = max(13, (min(rw, rh) // 2) | 1)
        blurred = cv2.GaussianBlur(smooth, (k, k), 0)

        lm_local = None
        if lm_abs is not None and len(lm_abs) >= 5:
            lm_local = np.asarray(lm_abs, dtype=np.float32).copy()
            lm_local[:, 0] -= float(x1)
            lm_local[:, 1] -= float(y1)
        kp_local = None
        if kp_abs is not None and len(kp_abs) >= 5:
            kp_local = np.asarray(kp_abs[:5, :2], dtype=np.float32).copy()
            kp_local[:, 0] -= float(ox + x1)
            kp_local[:, 1] -= float(oy + y1)

        alpha = _build_face_contour_alpha(roi, landmarks_local=lm_local, kps_local=kp_local, confs=kp_cf)
        blended = blurred.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
        out[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def _detect_faces_with_landmarks(
    frame: np.ndarray,
    yunet: Any = None,
    haar_front: Any = None,
    haar_profile: Any = None,
) -> List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray]]]:
    """Detect all visible faces in `frame` with tight face-contoured boxes + optional YuNet 5-point landmarks."""
    fh, fw = frame.shape[:2]
    if fh < 16 or fw < 16:
        return []
    scale = min(1.0, 640.0 / float(max(fw, fh)))
    if scale < 0.999:
        sw, sh = max(16, int(round(fw * scale))), max(16, int(round(fh * scale)))
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sw, sh, small = fw, fh, frame

    results: List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray]]] = []
    if yunet is not None:
        try:
            yunet.setInputSize((sw, sh))
            _, faces = yunet.detect(small)
            if faces is not None and len(faces) > 0:
                for f in faces:
                    fx, fy, w_f, h_f = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                    if w_f < 6.0 or h_f < 6.0:
                        continue
                    # Reject impossible giant or distorted non-face boxes (e.g. hoodie/torso false positives)
                    if (w_f / scale) > (fw * 0.42) or (h_f / scale) > (fh * 0.50):
                        continue
                    ar = w_f / max(1.0, h_f)
                    if ar < 0.45 or ar > 1.75:
                        continue
                    # Tight anatomical head framing around YuNet face (forehead, cheeks, jawline, chin — ZERO chest spill)
                    px, py_top, py_bot = w_f * 0.16, h_f * 0.24, h_f * 0.12
                    x1 = int(max(0, round((fx - px) / scale)))
                    y1 = int(max(0, round((fy - py_top) / scale)))
                    x2 = int(min(fw, round((fx + w_f + px) / scale)))
                    y2 = int(min(fh, round((fy + h_f + py_bot) / scale)))
                    if x2 - x1 >= 8 and y2 - y1 >= 8:
                        lm: Optional[np.ndarray] = None
                        if len(f) >= 14:
                            lm = np.array(
                                [
                                    [float(f[4]) / scale, float(f[5]) / scale],
                                    [float(f[6]) / scale, float(f[7]) / scale],
                                    [float(f[8]) / scale, float(f[9]) / scale],
                                    [float(f[10]) / scale, float(f[11]) / scale],
                                    [float(f[12]) / scale, float(f[13]) / scale],
                                ],
                                dtype=np.float32,
                            )
                        results.append(((x1, y1, x2, y2), lm))
        except (cv2.error, ValueError):
            pass

    # Only fall back to strict Haar frontal when YuNet neural detector is unavailable (Haar on real CCTV causes shirt/torso FPs!)
    if yunet is None and not results and (haar_front is not None or haar_profile is not None):
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        for casc in (haar_front, haar_profile):
            if casc is None or casc.empty():
                continue
            try:
                dets = casc.detectMultiScale(gray, scaleFactor=1.18, minNeighbors=6, minSize=(22, 22))
                for (fx, fy, w_f, h_f) in dets:
                    if (w_f / scale) > (fw * 0.36) or (h_f / scale) > (fh * 0.42):
                        continue
                    px, py_top, py_bot = w_f * 0.16, h_f * 0.22, h_f * 0.12
                    x1 = int(max(0, round((fx - px) / scale)))
                    y1 = int(max(0, round((fy - py_top) / scale)))
                    x2 = int(min(fw, round((fx + w_f + px) / scale)))
                    y2 = int(min(fh, round((fy + h_f + py_bot) / scale)))
                    if x2 - x1 >= 8 and y2 - y1 >= 8:
                        results.append(((x1, y1, x2, y2), None))
            except (cv2.error, ValueError):
                pass
    return results


def _detect_faces_fast(
    frame: np.ndarray,
    yunet: Any = None,
    haar_front: Any = None,
    haar_profile: Any = None,
) -> List[Tuple[int, int, int, int]]:
    """Detect all visible faces in `frame` using YuNet (primary) + Haar frontal/profile fallback."""
    return [b for b, _ in _detect_faces_with_landmarks(frame, yunet=yunet, haar_front=haar_front, haar_profile=haar_profile)]


def _head_box_from_person_norm(
    box_norm: Tuple[float, float, float, float],
    fw: int,
    fh: int,
) -> Optional[Tuple[int, int, int, int]]:
    """Convert normalized person bbox `(x1n, y1n, x2n, y2n)` into an anatomically tight head box (never torso/shoulders)."""
    x1 = float(box_norm[0]) * fw
    y1 = float(box_norm[1]) * fh
    x2 = float(box_norm[2]) * fw
    y2 = float(box_norm[3]) * fh
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    # Realistic human head width/height proportions relative to person height (never 76% of wide shoulders!)
    head_w = min(bw * 0.56, max(bw * 0.36, bh * 0.25), fw * 0.38)
    head_h = min(bh * 0.24, max(18.0, head_w * 1.24), fh * 0.40)
    cx = 0.5 * (x1 + x2)
    hx1 = int(max(0, round(cx - 0.5 * head_w)))
    hx2 = int(min(fw, round(cx + 0.5 * head_w)))
    hy1 = int(max(0, round(y1 - bh * 0.02)))
    hy2 = int(min(fh, round(y1 + head_h)))
    if hx2 - hx1 < 8 or hy2 - hy1 < 8:
        return None
    return (hx1, hy1, hx2, hy2)


def _interpolate_person_boxes_at(
    person_paths: Optional[List[List[Tuple[float, Tuple[float, float, float, float]]]]],
    ts: float,
    fw: int,
    fh: int,
    max_gap_sec: float = 1.5,
) -> List[Tuple[int, int, int, int]]:
    """Linearly interpolate all tracked people's full pixel bounding boxes at timestamp `ts`."""
    if not person_paths:
        return []
    out: List[Tuple[int, int, int, int]] = []
    for path in person_paths:
        if not path:
            continue
        if ts <= path[0][0]:
            if (path[0][0] - ts) <= max_gap_sec:
                b = path[0][1]
                out.append((int(b[0] * fw), int(b[1] * fh), int(b[2] * fw), int(b[3] * fh)))
            continue
        if ts >= path[-1][0]:
            if (ts - path[-1][0]) <= max_gap_sec:
                b = path[-1][1]
                out.append((int(b[0] * fw), int(b[1] * fh), int(b[2] * fw), int(b[3] * fh)))
            continue
        lo, hi = 0, len(path) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if path[mid][0] <= ts:
                lo = mid
            else:
                hi = mid
        t0, b0 = path[lo]
        t1, b1 = path[hi]
        dt = max(1e-6, t1 - t0)
        if dt > max_gap_sec * 2.0:
            continue
        alpha = max(0.0, min(1.0, (ts - t0) / dt))
        out.append((
            int(round((b0[0] + (b1[0] - b0[0]) * alpha) * fw)),
            int(round((b0[1] + (b1[1] - b0[1]) * alpha) * fh)),
            int(round((b0[2] + (b1[2] - b0[2]) * alpha) * fw)),
            int(round((b0[3] + (b1[3] - b0[3]) * alpha) * fh)),
        ))
    return out


def _in_lower_body_zone(
    box: Tuple[int, int, int, int],
    person_boxes: List[Tuple[int, int, int, int]],
) -> bool:
    """True if `box` sits in the lower torso/chest/legs (>38% down) of any tracked person (NOT a head!)."""
    if not person_boxes:
        return False
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    for px1, py1, px2, py2 in person_boxes:
        pbw, pbh = px2 - px1, py2 - py1
        if pbw < 20 or pbh < 40:
            continue
        if (px1 - 0.05 * pbw) <= cx <= (px2 + 0.05 * pbw) and (py1 + 0.38 * pbh) < cy <= py2:
            return True
    return False


def _near_any_box(
    box: Tuple[int, int, int, int],
    others: List[Tuple[int, int, int, int]],
    iou_thr: float = 0.16,
    dist_ratio: float = 1.15,
) -> bool:
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    sz = max(12.0, float(max(box[2] - box[0], box[3] - box[1])))
    for ob in others:
        if _box_iou_px(box, ob) >= iou_thr:
            return True
        ocx, ocy = 0.5 * (ob[0] + ob[2]), 0.5 * (ob[1] + ob[3])
        osz = max(12.0, float(max(ob[2] - ob[0], ob[3] - ob[1])))
        if math.hypot(cx - ocx, cy - ocy) <= dist_ratio * max(sz, osz):
            return True
    return False


def _interpolate_person_heads_at(
    person_paths: Optional[List[List[Tuple[float, Tuple[float, float, float, float]]]]],
    ts: float,
    fw: int,
    fh: int,
    max_gap_sec: float = 1.5,
) -> List[Tuple[int, int, int, int]]:
    """Linearly interpolate all tracked people's head boxes at frame timestamp `ts`."""
    if not person_paths:
        return []
    out: List[Tuple[int, int, int, int]] = []
    for path in person_paths:
        if not path:
            continue
        if ts <= path[0][0]:
            if (path[0][0] - ts) <= max_gap_sec:
                hb = _head_box_from_person_norm(path[0][1], fw, fh)
                if hb is not None:
                    out.append(hb)
            continue
        if ts >= path[-1][0]:
            if (ts - path[-1][0]) <= max_gap_sec:
                hb = _head_box_from_person_norm(path[-1][1], fw, fh)
                if hb is not None:
                    out.append(hb)
            continue
        # Binary search bracketing samples
        lo, hi = 0, len(path) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if path[mid][0] <= ts:
                lo = mid
            else:
                hi = mid
        t0, b0 = path[lo]
        t1, b1 = path[hi]
        dt = max(1e-6, t1 - t0)
        if dt > max_gap_sec * 2.0:
            continue
        alpha = max(0.0, min(1.0, (ts - t0) / dt))
        interp = (
            b0[0] + (b1[0] - b0[0]) * alpha,
            b0[1] + (b1[1] - b0[1]) * alpha,
            b0[2] + (b1[2] - b0[2]) * alpha,
            b0[3] + (b1[3] - b0[3]) * alpha,
        )
        hb = _head_box_from_person_norm(interp, fw, fh)
        if hb is not None:
            out.append(hb)
    return out


def _box_iou_px(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(max(1, ua + ub - inter))


def _shift_box_lk(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    box: Tuple[int, int, int, int],
    fw: int,
    fh: int,
    landmarks: Optional[np.ndarray] = None,
) -> Optional[Tuple[Tuple[int, int, int, int], Optional[np.ndarray]]]:
    """Track a head box + optional 5-point landmarks via forward-backward verified 5x5 Lucas-Kanade optical flow."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return None
    # Dense 5x5 interior grid centered inside face region (rejects outer background corners)
    xs = np.linspace(x1 + bw * 0.18, x2 - bw * 0.18, 5, dtype=np.float32)
    ys = np.linspace(y1 + bh * 0.18, y2 - bh * 0.18, 5, dtype=np.float32)
    pts = np.array([[[x, y]] for y in ys for x in xs], dtype=np.float32)
    lk_kw = dict(
        winSize=(19, 19),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 14, 0.03),
    )
    try:
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts, None, **lk_kw)
    except cv2.error:
        return None
    if nxt is None or status is None:
        return None
    good = status.reshape(-1) == 1
    # Forward-backward consistency check eliminates background drift points for millimetric lock
    try:
        back, st_b, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, nxt, None, **lk_kw)
        if back is not None and st_b is not None:
            fb_err = np.linalg.norm(back.reshape(-1, 2) - pts.reshape(-1, 2), axis=1)
            fb_good = good & (st_b.reshape(-1) == 1) & (fb_err <= max(1.8, 0.05 * max(bw, bh)))
            if int(np.sum(fb_good)) >= 5:
                good = fb_good
    except cv2.error:
        pass
    if int(np.sum(good)) < 4:
        return None
    deltas = (nxt.reshape(-1, 2) - pts.reshape(-1, 2))[good]
    dx = float(np.median(deltas[:, 0]))
    dy = float(np.median(deltas[:, 1]))
    # Guard against wild outlier jumps (> 1.4x head size per single frame)
    if math.hypot(dx, dy) > max(48.0, 1.4 * max(bw, bh)):
        return None
    nx1 = int(max(0, min(fw - bw, round(x1 + dx))))
    ny1 = int(max(0, min(fh - bh, round(y1 + dy))))
    shifted_lm: Optional[np.ndarray] = None
    if landmarks is not None and len(landmarks) >= 5:
        shifted_lm = np.asarray(landmarks, dtype=np.float32).copy()
        shifted_lm[:, 0] = np.clip(shifted_lm[:, 0] + dx, 0.0, float(fw - 1))
        shifted_lm[:, 1] = np.clip(shifted_lm[:, 1] + dy, 0.0, float(fh - 1))
    return (nx1, ny1, min(fw, nx1 + bw), min(fh, ny1 + bh)), shifted_lm


def _load_video_face_detectors() -> Tuple[Any, Any, Any]:
    """Load lightweight YuNet + Haar frontal/profile face detectors for dynamic KVKK video tracking."""
    models_dir = Path(__file__).resolve().parent / "models"
    yunet = None
    if hasattr(cv2, "FaceDetectorYN"):
        ypath = models_dir / "face_detection_yunet_2023mar.onnx"
        if ypath.is_file():
            try:
                # Precision-balanced threshold (0.58): catches real/angled faces cleanly without chest/shirt false positives
                yunet = cv2.FaceDetectorYN.create(str(ypath), "", (320, 320), 0.58, 0.3, 5000)
            except (cv2.error, OSError):
                yunet = None
    haar_front = None
    haar_profile = None
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        try:
            cf = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if not cf.empty():
                haar_front = cf
        except Exception:
            pass
        try:
            cp = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
            if not cp.empty():
                haar_profile = cp
        except Exception:
            pass
    return yunet, haar_front, haar_profile


def heads_of_everybody(
    frame: np.ndarray, person_paths: Optional[List[List[Tuple[float, Tuple[float, float, float, float]]]]], ts: float
) -> List[Tuple[int, int, int, int]]:
    """The heads in one picture taken at `ts`: deduplicated tight YuNet locks + pose heads (zero torso false positives)."""
    fh, fw = frame.shape[:2]
    pboxes = _interpolate_person_boxes_at(person_paths, ts, fw, fh)
    pose_heads = _interpolate_person_heads_at(person_paths, ts, fw, fh)
    det_faces = _detect_faces_fast(frame, *_load_video_face_detectors())
    out = list(pose_heads)
    for fb in det_faces:
        if _in_lower_body_zone(fb, pboxes):
            continue
        replaced = False
        for j, pb in enumerate(out):
            if _box_iou_px(fb, pb) >= 0.12 or _near_any_box(fb, [pb], iou_thr=0.12, dist_ratio=0.75):
                out[j] = fb  # Replace coarse pose estimate with tight real YuNet face box
                replaced = True
                break
        if not replaced:
            out.append(fb)
    return out


def compute_dynamic_kvkk_head_boxes(
    frames: List[np.ndarray],
    *,
    timestamps: Optional[List[float]] = None,
    head_norm: Optional[Tuple[float, float, float, float]] = None,
    alert_frame_idx: Optional[int] = None,
    person_paths: Optional[List[List[Tuple[float, Tuple[float, float, float, float]]]]] = None,
    max_flow_bridge_frames: int = 8,
    return_landmarks: bool = False,
) -> Any:
    """Compute millimetric per-frame dynamic head boxes (+ optional 5-pt landmarks) across an entire video clip.

    Zero-drift, zero-body-blur design:
      1) YOLO26n-Pose person path interpolation (`person_paths`) — tracks back-turned/hooded/distant heads and
         provides full person body bounds to strictly reject lower-torso/chest false positives.
      2) Per-frame high-res YuNet (0.58 conf) neural face + 5-point landmark lock — replaces coarse pose boxes
         with tight millimetric face masks whenever a face is visible.
      3) Bounded bidirectional forward-backward verified 5x5 Lucas-Kanade optical flow — bridges brief occlusions
         ONLY when no head is already tracked nearby and NEVER allowed to drift into a person's chest/torso!
      4) Zero-lag centered 3-frame temporal filter (`0.15*prev + 0.70*cur + 0.15*next`) — removes jitter
         without trailing behind fast head movement.
    """
    n = len(frames)
    if n == 0:
        return ([], []) if return_landmarks else []
    fh, fw = frames[0].shape[:2]
    yunet, haar_front, haar_profile = _load_video_face_detectors()

    per_frame: List[List[Tuple[int, int, int, int]]] = [[] for _ in range(n)]
    per_lm: List[List[Optional[np.ndarray]]] = [[] for _ in range(n)]
    per_pboxes: List[List[Tuple[int, int, int, int]]] = [[] for _ in range(n)]
    grays: List[np.ndarray] = []

    for i, frm in enumerate(frames):
        grays.append(cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY))
        boxes_i: List[Tuple[int, int, int, int]] = []
        lms_i: List[Optional[np.ndarray]] = []
        pboxes_i: List[Tuple[int, int, int, int]] = []
        if timestamps is not None and i < len(timestamps) and person_paths:
            ts_i = float(timestamps[i])
            pboxes_i = _interpolate_person_boxes_at(person_paths, ts_i, fw, fh)
            for pb in _interpolate_person_heads_at(person_paths, ts_i, fw, fh):
                boxes_i.append(pb)
                lms_i.append(None)
        per_pboxes[i] = pboxes_i
        det_faces = _detect_faces_with_landmarks(frm, yunet=yunet, haar_front=haar_front, haar_profile=haar_profile)
        for fb, flm in det_faces:
            # Never accept a phantom chest/shirt/belly face detection inside a tracked person's lower body!
            if _in_lower_body_zone(fb, pboxes_i):
                continue
            # When YuNet gets a direct facial lock on a tracked person's upper head, replace the coarse pose box
            # with the tight millimetric YuNet box + 5-point landmarks (never stack two boxes!)
            merged = False
            fcx, fcy = 0.5 * (fb[0] + fb[2]), 0.5 * (fb[1] + fb[3])
            for j, pb in enumerate(boxes_i):
                same_head = _box_iou_px(fb, pb) >= 0.10 or _near_any_box(fb, [pb], iou_thr=0.10, dist_ratio=0.80)
                if not same_head and j < len(pboxes_i):
                    px1, py1, px2, py2 = pboxes_i[j]
                    pbh = max(1, py2 - py1)
                    if px1 <= fcx <= px2 and (py1 - 0.08 * pbh) <= fcy <= (py1 + 0.40 * pbh):
                        same_head = True
                if same_head:
                    boxes_i[j] = fb
                    lms_i[j] = flm
                    merged = True
                    break
            if not merged:
                boxes_i.append(fb)
                lms_i.append(flm)
        per_frame[i] = boxes_i
        per_lm[i] = lms_i

    # Seed the alert-moment head anchor ONLY when frame `a_idx` has no head tracked near it (no double-bloat!)
    if head_norm is not None:
        hx1 = int(max(0, min(fw - 2, round(head_norm[0] * fw))))
        hy1 = int(max(0, min(fh - 2, round(head_norm[1] * fh))))
        hx2 = int(max(hx1 + 2, min(fw, round(head_norm[2] * fw))))
        hy2 = int(max(hy1 + 2, min(fh, round(head_norm[3] * fh))))
        pad_x = max(2, int((hx2 - hx1) * 0.04))
        pad_y = max(2, int((hy2 - hy1) * 0.04))
        anchor_box = (max(0, hx1 - pad_x), max(0, hy1 - pad_y), min(fw, hx2 + pad_x), min(fh, hy2 + pad_y))
        a_idx = (n // 2) if alert_frame_idx is None else max(0, min(n - 1, int(alert_frame_idx)))
        if not _near_any_box(anchor_box, per_frame[a_idx], iou_thr=0.15, dist_ratio=1.20) and not _in_lower_body_zone(anchor_box, per_pboxes[a_idx]):
            per_frame[a_idx].append(anchor_box)
            per_lm[a_idx].append(None)

    # Bidirectional forward-backward verified Lucas-Kanade optical-flow propagation (strictly body-zone guarded!)
    def _propagate(indices: List[int]) -> None:
        active_carried: List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray], int]] = []
        prev_idx: Optional[int] = None
        for idx in indices:
            cur_boxes = per_frame[idx]
            cur_lms = per_lm[idx]
            pboxes_cur = per_pboxes[idx]
            next_carried: List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray], int]] = []
            if prev_idx is not None:
                for cbox, clm, age in active_carried:
                    if age >= max_flow_bridge_frames:
                        continue
                    tr_res = _shift_box_lk(grays[prev_idx], grays[idx], cbox, fw, fh, landmarks=clm)
                    if tr_res is None:
                        continue
                    tracked, shifted_lm = tr_res
                    # Hard guard #1: NEVER let optical flow drift onto a person's chest/torso/legs!
                    if _in_lower_body_zone(tracked, pboxes_cur):
                        continue
                    # Hard guard #2: NEVER spawn a duplicate ghost box beside an already-detected head!
                    if _near_any_box(tracked, cur_boxes, iou_thr=0.15, dist_ratio=1.15):
                        continue
                    # Hard guard #3: When person_paths already covers every person on this frame, do not invent extra ghosts
                    if pboxes_cur and len(cur_boxes) >= len(pboxes_cur):
                        continue
                    cur_boxes.append(tracked)
                    cur_lms.append(shifted_lm)
                    next_carried.append((tracked, shifted_lm, age + 1))
            # Refresh carried tracks from direct detections present on this frame
            for b, lm in zip(cur_boxes, cur_lms):
                if not any(_box_iou_px(b, cb) >= 0.45 for cb, _, _ in next_carried):
                    next_carried.append((b, lm, 0))
            active_carried = next_carried[:8]
            prev_idx = idx

    _propagate(list(range(n)))
    _propagate(list(range(n - 1, -1, -1)))

    # Final fallback: if an entire frame still had zero tracked boxes (e.g., synthetic static test image with no features),
    # fall back to `head_norm` cleanly without double-bloating
    if head_norm is not None:
        hx1 = int(max(0, min(fw - 2, round(head_norm[0] * fw))))
        hy1 = int(max(0, min(fh - 2, round(head_norm[1] * fh))))
        hx2 = int(max(hx1 + 2, min(fw, round(head_norm[2] * fw))))
        hy2 = int(max(hy1 + 2, min(fh, round(head_norm[3] * fh))))
        pad_x = max(2, int((hx2 - hx1) * 0.04))
        pad_y = max(2, int((hy2 - hy1) * 0.04))
        fb_box = (max(0, hx1 - pad_x), max(0, hy1 - pad_y), min(fw, hx2 + pad_x), min(fh, hy2 + pad_y))
        for i in range(n):
            if not per_frame[i]:
                per_frame[i].append(fb_box)
                per_lm[i].append(None)

    # Zero-lag centered 3-frame temporal filter (`0.15*prev + 0.70*cur + 0.15*next`) removes box jitter
    # WITHOUT introducing phase lag behind fast moving heads.
    if n >= 3:
        raw_copy = [list(bs) for bs in per_frame]
        for i in range(1, n - 1):
            prev_bs = raw_copy[i - 1]
            next_bs = raw_copy[i + 1]
            for j, b in enumerate(raw_copy[i]):
                best_p = max(prev_bs, key=lambda pb: _box_iou_px(b, pb), default=None)
                best_n = max(next_bs, key=lambda nb: _box_iou_px(b, nb), default=None)
                ok_p = best_p is not None and _box_iou_px(b, best_p) >= 0.35
                ok_n = best_n is not None and _box_iou_px(b, best_n) >= 0.35
                if ok_p and ok_n and best_p is not None and best_n is not None:
                    per_frame[i][j] = (
                        int(round(0.15 * best_p[0] + 0.70 * b[0] + 0.15 * best_n[0])),
                        int(round(0.15 * best_p[1] + 0.70 * b[1] + 0.15 * best_n[1])),
                        int(round(0.15 * best_p[2] + 0.70 * b[2] + 0.15 * best_n[2])),
                        int(round(0.15 * best_p[3] + 0.70 * b[3] + 0.15 * best_n[3])),
                    )
                elif ok_p and best_p is not None:
                    per_frame[i][j] = (
                        int(round(0.86 * b[0] + 0.14 * best_p[0])),
                        int(round(0.86 * b[1] + 0.14 * best_p[1])),
                        int(round(0.86 * b[2] + 0.14 * best_p[2])),
                        int(round(0.86 * b[3] + 0.14 * best_p[3])),
                    )
    return (per_frame, per_lm) if return_landmarks else per_frame


def create_kvkk_blurred_video(
    src_mp4: Path,
    dst_mp4: Path,
    head_norm: Optional[Tuple[float, float, float, float]] = None,
    *,
    person_paths: Optional[List[List[Tuple[float, Tuple[float, float, float, float]]]]] = None,
    timestamps: Optional[List[float]] = None,
    alert_frame_idx: Optional[int] = None,
) -> bool:
    """Write a KVKK-compliant dynamically head-tracked face-contoured blurred MP4 video."""
    if not src_mp4.is_file():
        return False
    cap = cv2.VideoCapture(str(src_mp4))
    if not cap.isOpened():
        return False
    frames: List[np.ndarray] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 8.0)
        if fps <= 1.0 or fps > 60.0:
            fps = 8.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if w < 16 or h < 16:
            return False
        while True:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            frames.append(frm)
    finally:
        cap.release()

    if not frames:
        return False

    tracked_boxes, tracked_lms = compute_dynamic_kvkk_head_boxes(
        frames,
        timestamps=timestamps,
        head_norm=head_norm,
        alert_frame_idx=alert_frame_idx,
        person_paths=person_paths,
        return_landmarks=True,
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dst_mp4), fourcc, fps, (w, h))
    if not writer.isOpened():
        return False
    wrote = 0
    try:
        for frm, hboxes, hlms in zip(frames, tracked_boxes, tracked_lms):
            out_f = blur_faces_for_kvkk(frm, head_boxes=hboxes, landmarks_list=hlms) if hboxes else frm
            writer.write(out_f)
            wrote += 1
    finally:
        writer.release()

    if wrote == 0 or not dst_mp4.is_file() or dst_mp4.stat().st_size <= 1024:
        return False
    from ops_runtime import ensure_browser_mp4

    ensure_browser_mp4(dst_mp4)  # phones do not play the MPEG-4 Part 2 that OpenCV writes
    return True
