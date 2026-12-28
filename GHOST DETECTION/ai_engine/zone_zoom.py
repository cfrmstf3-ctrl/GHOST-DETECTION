"""Shelf-zone zoom pass: a second detection on the full-resolution crop around the shelf.

Why: the live network sees the whole frame at 320 px. On wide / distant CCTV a shopper at the
shelf is only a few pixels tall, so the person is never detected and none of the downstream
pose, skeleton or temporal stages ever run (the measured 1.8 % recall on long-range CCTV).
Theft happens at the shelf, so we crop the (padded) shelf region straight from the original
camera frame and run the same network on it: the shopper becomes 2-4x larger to the model.

The crop's detections are mapped back to work-frame coordinates and merged with the full-frame
result. A detection already found in the full frame keeps its box; if the zoomed copy has more
confident keypoints, those replace the coarse ones (crisper wrists for the concealment rules).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from fast_backend import NativeResult, _BoxesResult, _KeypointsResult

Rect = Tuple[int, int, int, int]

# Only worth an extra inference if the crop is clearly smaller than the frame.
MAX_CROP_AREA_FRACTION = 0.68
MIN_CROP_SIDE_PX = 96

# Rotating perspective-aware distant-aisle tiles used automatically on wide/angled ceiling CCTV
# when no shelf ROI is drawn: 3 overlapping aisle bands + 1 deep far-center optical zoom tile (8-14 m).
AUTO_DISTANT_TILES: Tuple[Tuple[float, float, float, float], ...] = (
    (0.00, 0.04, 0.46, 0.78),
    (0.27, 0.04, 0.73, 0.78),
    (0.54, 0.04, 1.00, 0.78),
    (0.22, 0.02, 0.78, 0.54),
)


def zoom_rect_for_zone(
    zone_norm: Any, raw_w: int, raw_h: int, pad: float = 0.25, min_side_frac: float = 0.22
) -> Optional[Rect]:
    """Padded pixel rect (in the raw frame) around a shelf zone stored as a normalized rect or polygon."""
    if not zone_norm:
        return None
    if isinstance(zone_norm[0], (list, tuple)):
        xs = [float(p[0]) for p in zone_norm]
        ys = [float(p[1]) for p in zone_norm]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    else:
        x1, y1, x2, y2 = (float(v) for v in zone_norm[:4])
    if x2 - x1 < 0.02 or y2 - y1 < 0.02:
        return None
    # Pad (shoppers stand in front of the shelf, partly outside the drawn zone) and keep a sane minimum size.
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w = max(w * (1.0 + 2.0 * pad), min_side_frac)
    h = max(h * (1.0 + 2.0 * pad), min_side_frac)
    nx1, ny1 = max(0.0, cx - w / 2.0), max(0.0, cy - h / 2.0)
    nx2, ny2 = min(1.0, cx + w / 2.0), min(1.0, cy + h / 2.0)
    if (nx2 - nx1) * (ny2 - ny1) > MAX_CROP_AREA_FRACTION:
        return None
    r = (int(nx1 * raw_w), int(ny1 * raw_h), int(nx2 * raw_w), int(ny2 * raw_h))
    if r[2] - r[0] < MIN_CROP_SIDE_PX or r[3] - r[1] < MIN_CROP_SIDE_PX:
        return None
    return r


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / max(ua, 1e-6))


def _arrays(res: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    if res is None or getattr(res, "boxes", None) is None or len(res.boxes) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.float32), None, None
    xyxy = np.asarray(res.boxes.xyxy.cpu().numpy(), dtype=np.float32).reshape(-1, 4)
    conf = np.asarray(res.boxes.conf.cpu().numpy(), dtype=np.float32).reshape(-1)
    cls = np.asarray(res.boxes.cls.cpu().numpy(), dtype=np.float32).reshape(-1)
    kxy = kcf = None
    kp = getattr(res, "keypoints", None)
    if kp is not None and getattr(kp, "xy", None) is not None and len(kp.xy) == len(xyxy):
        kxy = np.asarray(kp.xy.cpu().numpy(), dtype=np.float32)
        kcf = (
            np.asarray(kp.conf.cpu().numpy(), dtype=np.float32)
            if getattr(kp, "conf", None) is not None
            else np.ones(kxy.shape[:2], np.float32)
        )
    return xyxy, conf, cls, kxy, kcf


def merge_zoom_result(
    main: Any,
    zoom: Any,
    crop_rect_raw: Rect,
    raw_shape: Tuple[int, int],
    work_shape: Tuple[int, int],
    iou_thr: float = 0.45,
) -> Any:
    """Merge detections from a raw-frame crop into the work-frame result. Returns a NativeResult.

    `raw_shape` / `work_shape` are (h, w). The crop result is in crop pixel coordinates.
    """
    if getattr(main, "masks", None) is not None:
        return main  # segmentation masks cannot be merged cheaply; keep the full-frame result
    zx, zc, zk, zkxy, zkcf = _arrays(zoom)
    if len(zx) == 0:
        return main
    mx, mc, mk, mkxy, mkcf = _arrays(main)

    rh, rw = raw_shape
    wh, ww = work_shape
    sx, sy = ww / float(rw), wh / float(rh)
    ox, oy = float(crop_rect_raw[0]), float(crop_rect_raw[1])

    zx = zx.copy()
    zx[:, [0, 2]] = (zx[:, [0, 2]] + ox) * sx
    zx[:, [1, 3]] = (zx[:, [1, 3]] + oy) * sy
    if zkxy is not None:
        zkxy = zkxy.copy()
        zkxy[..., 0] = (zkxy[..., 0] + ox) * sx
        zkxy[..., 1] = (zkxy[..., 1] + oy) * sy

    has_kp = zkxy is not None or mkxy is not None
    n_kp = (zkxy.shape[1] if zkxy is not None else mkxy.shape[1]) if has_kp else 0
    if has_kp and mkxy is None and len(mx):
        mkxy = np.zeros((len(mx), n_kp, 2), np.float32)
        mkcf = np.zeros((len(mx), n_kp), np.float32)
    if has_kp and mkxy is None:
        mkxy = np.zeros((0, n_kp, 2), np.float32)
        mkcf = np.zeros((0, n_kp), np.float32)

    out_x, out_c, out_k = list(mx), list(mc), list(mk)
    out_kxy = list(mkxy) if has_kp else []
    out_kcf = list(mkcf) if has_kp else []
    for j in range(len(zx)):
        best_i, best_iou = -1, 0.0
        for i in range(len(mx)):
            if int(mk[i]) != int(zk[j]):
                continue
            v = _iou(mx[i], zx[j])
            if v > best_iou:
                best_i, best_iou = i, v
        if best_i >= 0 and best_iou >= iou_thr:
            # Same person: keep the box, upgrade keypoints when the zoomed view sees them better.
            if has_kp and zkxy is not None and float(np.mean(zkcf[j])) > float(np.mean(out_kcf[best_i])) + 0.05:
                out_kxy[best_i] = zkxy[j]
                out_kcf[best_i] = zkcf[j]
            out_c[best_i] = max(out_c[best_i], zc[j])
            continue
        out_x.append(zx[j])
        out_c.append(zc[j])
        out_k.append(zk[j])
        if has_kp:
            out_kxy.append(zkxy[j] if zkxy is not None else np.zeros((n_kp, 2), np.float32))
            out_kcf.append(zkcf[j] if zkcf is not None else np.zeros((n_kp,), np.float32))

    boxes = _BoxesResult(np.asarray(out_x, np.float32).reshape(-1, 4), np.asarray(out_c, np.float32), np.asarray(out_k, np.float32))
    kps = (
        _KeypointsResult(np.asarray(out_kxy, np.float32).reshape(-1, n_kp, 2), np.asarray(out_kcf, np.float32).reshape(-1, n_kp))
        if has_kp
        else None
    )
    names: Dict[int, str] = dict(getattr(main, "names", None) or getattr(zoom, "names", None) or {})
    return NativeResult(boxes, names, (wh, ww), masks=None, keypoints=kps)


def should_auto_distant_zoom(main_result: Any, work_shape: Tuple[int, int]) -> bool:
    """True on wide/distant scenes where either nobody was seen yet or detected people are small (<34% height)."""
    wh = max(1, int(work_shape[0]))
    mx, _, _, _, _ = _arrays(main_result)
    if len(mx) == 0:
        return True
    heights = (mx[:, 3] - mx[:, 1]) / float(wh)
    return bool(float(np.median(heights)) < 0.34)


def has_distant_people(main_result: Any, work_shape: Tuple[int, int], max_height_frac: float = 0.34) -> bool:
    """True if nobody is detected yet OR at least one shopper in the frame is small/distant (<28% height).

    Unlike median-only checks, this still catches a thief at the far end of an aisle even when
    another customer is walking close to the camera in the foreground.
    """
    wh = max(1, int(work_shape[0]))
    mx, _, _, _, _ = _arrays(main_result)
    if len(mx) == 0:
        return True
    heights = (mx[:, 3] - mx[:, 1]) / float(wh)
    return bool(float(np.min(heights)) < float(max_height_frac))


def zone_zoom_pass(
    predict_fn: Any,
    raw_frame: np.ndarray,
    work_shape: Tuple[int, int],
    main_result: Any,
    zones: Sequence[Any],
    predict_batch_fn: Optional[Any] = None,
) -> Tuple[Any, int]:
    """Run `predict_fn(crop)` (or batched `predict_batch_fn(crops)`) on each shelf zone crop and merge."""
    if raw_frame is None or raw_frame.size == 0 or not zones:
        return main_result, 0
    rh, rw = raw_frame.shape[:2]
    valid: List[Tuple[Rect, np.ndarray]] = []
    for zone in zones:
        rect = zoom_rect_for_zone(zone, rw, rh)
        if rect is None:
            continue
        crop = raw_frame[rect[1]:rect[3], rect[0]:rect[2]]
        if crop.size == 0:
            continue
        valid.append((rect, crop))
    if not valid:
        return main_result, 0
    merged = main_result
    if predict_batch_fn is not None and len(valid) >= 2:
        batch_res = predict_batch_fn([c for _, c in valid]) or []
        for idx, (rect, _) in enumerate(valid):
            res_i = batch_res[idx] if idx < len(batch_res) else None
            if res_i is not None:
                merged = merge_zoom_result(merged, res_i, rect, (rh, rw), work_shape)
        return merged, len(valid)
    ran = 0
    for rect, crop in valid:
        res = predict_fn(crop)
        ran += 1
        if res:
            merged = merge_zoom_result(merged, res[0] if isinstance(res, (list, tuple)) else res, rect, (rh, rw), work_shape)
    return merged, ran
