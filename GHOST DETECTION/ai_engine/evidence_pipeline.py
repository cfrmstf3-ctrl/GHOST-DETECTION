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

from detector_models import KP_L_EAR, KP_L_EYE, KP_NOSE, KP_R_EAR, KP_R_EYE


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
    cols = 2 if len(slots) <= 4 else 3
    rows = int(math.ceil(len(slots) / cols))
    tw, th = 480, 270
    grid = np.full((rows * th, cols * tw, 3), 18, dtype=np.uint8)
    for idx, slot in enumerate(slots):
        r, c = divmod(idx, cols)
        v = slot.last_view if slot.last_view is not None else placeholder_fn(f"{slot.name} baglaniyor...")
        tile = cv2.resize(v, (tw, th))
        cv2.rectangle(tile, (0, 0), (tw - 1, th - 1), (55, 65, 85), 1)
        cv2.rectangle(tile, (6, 6), (220, 28), (15, 20, 30), -1)
        col = (60, 230, 120) if slot.camera.connected else (70, 90, 255)
        cv2.putText(tile, f"{slot.name} ({slot.person_count})", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        grid[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    return grid


def load_yunet_detector(models_dir: Path, logger: Any = None) -> Any:
    if not hasattr(cv2, "FaceDetectorYN"):
        return None
    path = models_dir / "face_detection_yunet_2023mar.onnx"
    if not path.is_file():
        return None
    try:
        return cv2.FaceDetectorYN.create(str(path), "", (320, 320), 0.6, 0.3, 5000)
    except (cv2.error, OSError) as exc:
        if logger is not None:
            logger.warning("YuNet yuz tespit modeli yuklenemedi: %s", exc)
        return None


def extract_face_crop_safe(
    body_crop: np.ndarray,
    infer_pose_fn: Callable[[np.ndarray], Optional[Tuple[np.ndarray, np.ndarray]]],
    kp_ok_fn: Callable[[np.ndarray, np.ndarray, int, float], bool],
    yunet: Any = None,
    face_cascade: Any = None,
) -> np.ndarray:
    bh, bw = body_crop.shape[:2]
    got = infer_pose_fn(body_crop)
    if got is not None:
        kps, confs = got
        pts = []
        for idx in (KP_NOSE, KP_L_EYE, KP_R_EYE, KP_L_EAR, KP_R_EAR):
            if kp_ok_fn(kps, confs, idx, 0.35):
                pts.append((float(kps[idx][0]), float(kps[idx][1])))
        if len(pts) >= 2:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            span_x = max(24.0, max(xs) - min(xs))
            span_y = max(24.0, max(ys) - min(ys))
            pad_x = span_x * 0.55
            pad_y = span_y * 0.90
            x1 = int(max(0, min(xs) - pad_x))
            y1 = int(max(0, min(ys) - pad_y))
            x2 = int(min(bw, max(xs) + pad_x))
            y2 = int(min(bh, max(ys) + pad_y * 1.2))
            crop = body_crop[y1:y2, x1:x2]
            if crop.size > 0 and crop.shape[0] >= 20 and crop.shape[1] >= 20:
                return crop
    upper_h = max(32, int(bh * 0.45))
    upper = body_crop[0:upper_h, 0:bw]
    if yunet is not None and bw >= 20 and bh >= 20:
        try:
            yunet.setInputSize((bw, bh))
            _, faces = yunet.detect(body_crop)
            if faces is not None and len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda f: float(f[14]) if len(f) > 14 else float(f[2] * f[3]))[:4]
                pad_x, pad_y = int(fw * 0.25), int(fh * 0.25)
                x1, y1 = max(0, int(fx) - pad_x), max(0, int(fy) - pad_y)
                x2, y2 = min(bw, int(fx + fw) + pad_x), min(bh, int(fy + fh) + pad_y)
                crop = body_crop[y1:y2, x1:x2]
                if crop.size > 0 and crop.shape[0] >= 20 and crop.shape[1] >= 20:
                    return crop
        except (cv2.error, ValueError):
            pass
    try:
        if face_cascade is not None and not face_cascade.empty():
            gray = cv2.cvtColor(upper, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(28, 28))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                x1, y1 = max(0, fx - int(fw * 0.35)), max(0, fy - int(fh * 0.35))
                x2, y2 = min(bw, fx + fw + int(fw * 0.35)), min(upper_h, fy + fh + int(fh * 0.35))
                crop = upper[y1:y2, x1:x2]
                if crop.size > 0:
                    return crop
    except (cv2.error, ValueError):
        pass
    cx1, cx2 = int(bw * 0.15), int(bw * 0.85)
    head_h = max(32, int(bh * 0.38))
    fb = body_crop[0:head_h, cx1:cx2]
    return fb if fb.size > 0 else upper


def build_signal_timeline(
    confidence: float,
    reason: str,
    calib_features: Optional[Dict[str, float]] = None,
    ts_str: str = "",
) -> List[Dict[str, Any]]:
    """Build structured human-readable signal breakdown for the Incident Inspector timeline."""
    f = calib_features or {}
    events: List[Dict[str, Any]] = []
    if float(f.get("yolo_shop", 0.0)) > 0:
        events.append({
            "signal": "Hırsızlık Görsel Modeli",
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
    events.append({
        "signal": "Uyarı Kararı",
        "key": "final_decision",
        "score": round(float(confidence) * 100.0, 1),
        "detail": reason or "Ürün bedene alındı. Çıkışta kontrol edin.",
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
    """Compute pixel head/face box using YOLO26n-Pose head keypoints (0..4) with bbox fallback.

    Zero extra model inference cost (< 0.05 ms). Coordinates are returned in `img_shape` space.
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
    if kps is not None and len(kps) >= 5:
        for idx in range(5):  # Nose, L-Eye, R-Eye, L-Ear, R-Ear
            c = float(confs[idx]) if (confs is not None and idx < len(confs)) else 1.0
            px, py = float(kps[idx][0]) - ox, float(kps[idx][1]) - oy
            if c >= 0.12 and (px > 0.5 or py > 0.5):
                pts_x.append(px)
                pts_y.append(py)

    if pts_x and pts_y:
        cx = sum(pts_x) / len(pts_x)
        cy = sum(pts_y) / len(pts_y)
        span_x = max(pts_x) - min(pts_x)
        span_y = max(pts_y) - min(pts_y)
        rad = max(span_x * 0.95, span_y * 1.15, bw * 0.20, bh * 0.095, 16.0)
        hx1 = int(max(0, round(cx - rad)))
        hy1 = int(max(0, round(cy - rad * 1.15)))
        hx2 = int(min(iw, round(cx + rad)))
        hy2 = int(min(ih, round(cy + rad * 1.05)))
    else:
        # Fallback: upper-center 24% of the person bounding box
        pad_side = int(bw * 0.16)
        hx1 = int(max(0, x1 + pad_side))
        hx2 = int(min(iw, x2 - pad_side))
        hy1 = int(max(0, y1))
        hy2 = int(min(ih, y1 + max(18, int(bh * 0.24))))

    if hx2 - hx1 < 6 or hy2 - hy1 < 6:
        return None
    return (hx1, hy1, hx2, hy2)


def blur_faces_for_kvkk(
    img: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    crop_origin: Tuple[int, int] = (0, 0),
    kps: Optional[np.ndarray] = None,
    confs: Optional[np.ndarray] = None,
    head_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
) -> np.ndarray:
    """Return a KVKK-safe copy of `img` with customer face/head regions strongly blurred."""
    out = img.copy()
    ih, iw = out.shape[:2]
    boxes: List[Tuple[int, int, int, int]] = []
    if head_boxes:
        boxes.extend(head_boxes)
    if bbox is not None:
        hb = estimate_head_box_pixels(bbox, (ih, iw), crop_origin=crop_origin, kps=kps, confs=confs)
        if hb is not None:
            boxes.append(hb)

    for hx1, hy1, hx2, hy2 in boxes:
        x1 = max(0, min(iw - 1, int(hx1)))
        y1 = max(0, min(ih - 1, int(hy1)))
        x2 = max(x1 + 1, min(iw, int(hx2)))
        y2 = max(y1 + 1, min(ih, int(hy2)))
        roi = out[y1:y2, x1:x2]
        rh, rw = roi.shape[:2]
        if rh < 4 or rw < 4:
            continue
        # Pixelate + strong Gaussian blur so facial identity is irreversibly anonymized
        small = cv2.resize(roi, (max(4, rw // 9), max(4, rh // 9)), interpolation=cv2.INTER_LINEAR)
        mosaic = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
        k = max(15, (min(rw, rh) // 2) | 1)
        blurred = cv2.GaussianBlur(mosaic, (k, k), 0)
        # Soft oval mask for clean commercial aesthetics
        mask = np.zeros((rh, rw), dtype=np.uint8)
        cv2.ellipse(mask, (rw // 2, rh // 2), (max(2, rw // 2), max(2, rh // 2)), 0, 0, 360, 255, -1)
        out[y1:y2, x1:x2] = np.where(mask[:, :, None] > 0, blurred, roi)
    return out


def create_kvkk_blurred_video(
    src_mp4: Path,
    dst_mp4: Path,
    head_norm: Optional[Tuple[float, float, float, float]],
) -> bool:
    """Write a fast KVKK face-masked MP4 copy for Telegram sharing while keeping original local MP4 intact."""
    if not src_mp4.is_file() or head_norm is None:
        return False
    cap = cv2.VideoCapture(str(src_mp4))
    if not cap.isOpened():
        return False
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 8.0)
        if fps <= 1.0 or fps > 60.0:
            fps = 8.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if w < 16 or h < 16:
            return False
        hx1 = int(max(0, min(w - 2, round(head_norm[0] * w))))
        hy1 = int(max(0, min(h - 2, round(head_norm[1] * h))))
        hx2 = int(max(hx1 + 2, min(w, round(head_norm[2] * w))))
        hy2 = int(max(hy1 + 2, min(h, round(head_norm[3] * h))))
        # Expand slightly to cover natural head sway across the 10-second clip
        pad_x = max(12, int((hx2 - hx1) * 0.35))
        pad_y = max(10, int((hy2 - hy1) * 0.25))
        hbox = (max(0, hx1 - pad_x), max(0, hy1 - pad_y), min(w, hx2 + pad_x), min(h, hy2 + pad_y))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(dst_mp4), fourcc, fps, (w, h))
        if not writer.isOpened():
            return False
        wrote = 0
        try:
            while True:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                writer.write(blur_faces_for_kvkk(frm, head_boxes=[hbox]))
                wrote += 1
        finally:
            writer.release()
        if wrote == 0 or not dst_mp4.is_file() or dst_mp4.stat().st_size <= 1024:
            return False
    finally:
        cap.release()
    from ops_runtime import ensure_browser_mp4

    ensure_browser_mp4(dst_mp4)  # phones do not play the MPEG-4 Part 2 that OpenCV writes
    return True
