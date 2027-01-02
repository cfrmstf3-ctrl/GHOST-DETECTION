"""On-demand Cloud / Local VLM Verifier (2-Stage Gemini 3.5 Flash-Lite -> Flash via Vercel proxy, or GPU VLM).

Runs ONLY when the local AI engine flags a candidate alert or shelf-reach concealment sequence.
Before leaving the store PC:
  1. The heads of everybody in view are made unrecognisable locally (KVKK privacy protection, `hide_heads`).
  2. Each sampled chronological frame is stamped with elapsed time (#1 t=0.0s .. #8 t=+3.8s).
  3. A 2x close-up of the hands/waist/pocket/bag region ('EL/CEP ZOOM') is placed side-by-side
     with the 512px person frame so fast sleight-of-hand disappearances are clearly visible.
Offline-first guarantee: any network error, timeout, or unconfigured backend returns
`available=False` and leaves the local engine's decision completely intact.
"""

from __future__ import annotations

import base64
import gzip
import http.client
import json
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from evidence_pipeline import hide_heads
from hub_link import HUB

_TL_STATE = threading.local()


def _get_thread_clahe() -> Any:
    clahe = getattr(_TL_STATE, "clahe", None)
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
        _TL_STATE.clahe = clahe
    return clahe


class _KeepAliveHTTPPool:
    """Thread-safe HTTP/HTTPS keep-alive pool for low-latency Cloud VLM verification."""

    def __init__(self, max_idle_per_host: int = 6, idle_ttl: float = 45.0) -> None:
        self.max_idle_per_host = max(2, int(max_idle_per_host))
        self.idle_ttl = float(idle_ttl)
        self._lock = threading.Lock()
        self._idle: Dict[Tuple[str, str, int], List[Tuple[float, http.client.HTTPConnection]]] = {}
        self._ssl_ctx = ssl.create_default_context()

    def _acquire(
        self, scheme: str, host: str, port: int, timeout_sec: float, context: Optional[ssl.SSLContext]
    ) -> Tuple[http.client.HTTPConnection, bool]:
        key = (scheme, host, port)
        now = time.monotonic()
        with self._lock:
            bucket = self._idle.get(key)
            while bucket:
                ts, conn = bucket.pop()
                if (now - ts) <= self.idle_ttl and conn.sock is not None:
                    conn.timeout = float(timeout_sec)
                    try:
                        conn.sock.settimeout(float(timeout_sec))
                    except Exception:
                        pass
                    return conn, True
                try:
                    conn.close()
                except Exception:
                    pass
        if scheme == "https":
            return http.client.HTTPSConnection(host, port, timeout=float(timeout_sec), context=context or self._ssl_ctx), False
        return http.client.HTTPConnection(host, port, timeout=float(timeout_sec)), False

    def _release(self, key: Tuple[str, str, int], conn: http.client.HTTPConnection) -> None:
        with self._lock:
            bucket = self._idle.setdefault(key, [])
            if len(bucket) < self.max_idle_per_host and conn.sock is not None:
                bucket.append((time.monotonic(), conn))
                return
        try:
            conn.close()
        except Exception:
            pass

    def post(
        self, url: str, body: bytes, headers: Dict[str, str], timeout_sec: float, context: Optional[ssl.SSLContext] = None
    ) -> Tuple[int, str, bytes]:
        """`context`: the certificate to expect from `url`, if it is not one of the usual ones."""
        parsed = urllib.parse.urlsplit(url)
        scheme = (parsed.scheme or "http").lower()
        host = parsed.hostname or ""
        port = int(parsed.port or (443 if scheme == "https" else 80))
        path_q = parsed.path or "/"
        if parsed.query:
            path_q = f"{path_q}?{parsed.query}"
        key = (scheme, host, port)
        req_headers = {**headers, "Connection": "keep-alive", "Accept-Encoding": "gzip"}

        last_exc: Optional[BaseException] = None
        for attempt in range(2):
            conn, reused = self._acquire(scheme, host, port, timeout_sec, context)
            try:
                conn.request("POST", path_q, body=body, headers=req_headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = int(resp.status)
                reason = str(resp.reason or "")
                enc = str(resp.getheader("Content-Encoding") or "").lower()
                if resp.will_close:
                    conn.close()
                else:
                    self._release(key, conn)
                if "gzip" in enc and raw:
                    raw = gzip.decompress(raw)
                return status, reason, raw
            except (http.client.HTTPException, OSError, BrokenPipeError, ConnectionResetError) as exc:
                last_exc = exc
                try:
                    conn.close()
                except Exception:
                    pass
                if reused and attempt == 0:
                    continue
                raise
        assert last_exc is not None
        raise last_exc


_VLM_HTTP_POOL = _KeepAliveHTTPPool()

DEFAULT_CLOUD_VLM_URL = "http://93.177.102.28/api/vlm/verify"
FALLBACK_CLOUD_VLM_URL = "https://ghost-detection-pro.vercel.app/api/vlm/verify"
FocusRect = Tuple[float, float, float, float]  # normalized (x1, y1, x2, y2) inside person crop
Heads = Sequence[Tuple[int, int, int, int]]  # where they are in a picture, in its pixels
TrailData = Any  # dict {"L": [(x,y)...], "R": [(x,y)...]} or list[(x,y)]
FrameItem = Union[
    np.ndarray,
    Tuple[float, np.ndarray],
    Tuple[float, np.ndarray, Optional[FocusRect]],
    Tuple[float, np.ndarray, Optional[FocusRect], Optional[np.ndarray]],
    Tuple[float, np.ndarray, Optional[FocusRect], Optional[np.ndarray], Optional[TrailData]],
    Tuple[float, np.ndarray, Optional[FocusRect], Optional[np.ndarray], Optional[TrailData], Heads],
]


def _unpack_item(
    item: FrameItem,
) -> Tuple[Optional[float], Optional[np.ndarray], Optional[FocusRect], Optional[np.ndarray], Optional[TrailData]]:
    if isinstance(item, tuple):
        if len(item) >= 5:
            ctx = item[3] if (item[3] is not None and getattr(item[3], "size", 0) > 0) else None
            return float(item[0]), item[1], item[2], ctx, item[4]
        if len(item) == 4:
            ctx = item[3] if (item[3] is not None and getattr(item[3], "size", 0) > 0) else None
            return float(item[0]), item[1], item[2], ctx, None
        if len(item) == 3:
            return float(item[0]), item[1], item[2], None, None
        if len(item) == 2:
            return float(item[0]), item[1], None, None, None
        return None, None, None, None, None
    return None, item, None, None, None


def _sharpness_score(img: np.ndarray) -> float:
    """Fast Laplacian variance sharpness metric (<0.15 ms) to avoid motion-blurred VLM keyframes."""
    if img is None or getattr(img, "size", 0) == 0:
        return 0.0
    h, w = img.shape[:2]
    if max(h, w) > 256:
        sc = 256.0 / float(max(h, w))
        small = cv2.resize(img, (max(16, int(w * sc)), max(16, int(h * sc))), interpolation=cv2.INTER_AREA)
    else:
        small = img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _enhance_distant_crop(img: np.ndarray) -> np.ndarray:
    """Gentle LAB CLAHE (low-light/backlight rescue) + subtle unsharp mask for distant CCTV crops."""
    if img is None or img.size == 0 or img.ndim != 3:
        return img
    out = img.copy()
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    mean_l = float(np.mean(l_ch))
    std_l = float(np.std(l_ch))
    if mean_l < 112.0 or std_l < 46.0:
        l_ch = _get_thread_clahe().apply(l_ch)
        out = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(out, (0, 0), 1.0)
    return cv2.addWeighted(out, 1.35, blur, -0.35, 0)


def _upscale_detail_sr_2x(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Upgrade #4: Detail-preserving 2x upscaler for small distant CCTV crops (<1.2 ms CPU).

    1) Pre-denoise CCTV MPEG block artifacts via edge-preserving bilateral filter,
    2) Lanczos4 crisp upsampling (sharper small-item edges than bicubic),
    3) LAB CLAHE + edge-guided unsharp detail fusion.
    """
    if img is None or img.size == 0:
        return img
    h, w = img.shape[:2]
    src = img
    if target_w > w * 1.05 or target_h > h * 1.05:
        if src.ndim == 3 and min(h, w) >= 16:
            src = cv2.bilateralFilter(src, d=5, sigmaColor=22, sigmaSpace=22)
        up = cv2.resize(src, (max(16, int(target_w)), max(16, int(target_h))), interpolation=cv2.INTER_LANCZOS4)
        return _enhance_distant_crop(up)
    down = cv2.resize(src, (max(16, int(target_w)), max(16, int(target_h))), interpolation=cv2.INTER_AREA)
    return _enhance_distant_crop(down)


def _draw_trajectory_overlay(
    img: np.ndarray,
    trail_data: Optional[TrailData],
    *,
    allow_top_band: bool = False,
) -> np.ndarray:
    """Upgrade #1: Set-of-Mark hand/wrist motion trajectory arrow on distant HD YAKIN & EL/CEP ZOOM panels.

    Draws strictly below the KVKK blurred head band (`y >= 0.28 * h`) on full-person crops
    (or anywhere on pre-cropped below-head zoom panels when `allow_top_band=True`) with a
    cyan->yellow gradient trail so Gemini clearly reads shelf-to-pocket/bag hand motion.
    """
    if img is None or img.size == 0 or not trail_data:
        return img
    h, w = img.shape[:2]
    min_y = 2 if allow_top_band else int(h * 0.28)
    tracks: List[List[Tuple[float, float]]] = []
    if isinstance(trail_data, dict):
        for k in ("L", "R"):
            pts = trail_data.get(k)
            if isinstance(pts, (list, tuple)) and len(pts) >= 2:
                tracks.append([(float(p[0]), float(p[1])) for p in pts])
    elif isinstance(trail_data, (list, tuple)) and len(trail_data) >= 2:
        tracks.append([(float(p[0]), float(p[1])) for p in trail_data])
    if not tracks:
        return img

    out = img.copy()
    for pts in tracks:
        px_pts = [
            (max(2, min(w - 3, int(round(rx * w)))), max(min_y, min(h - 3, int(round(ry * h)))))
            for rx, ry in pts
        ]
        # Skip tiny static jitter (< 6 px total movement) so calm shoppers stay visually clean
        span = sum(
            float(np.hypot(px_pts[i][0] - px_pts[i - 1][0], px_pts[i][1] - px_pts[i - 1][1]))
            for i in range(1, len(px_pts))
        )
        if span < max(8.0, 0.04 * min(h, w)):
            continue
        n_seg = len(px_pts) - 1
        cv2.circle(out, px_pts[0], 3, (255, 220, 40), -1, cv2.LINE_AA)
        for i in range(n_seg):
            frac = float(i + 1) / float(max(1, n_seg))
            # Gradient: cyan (255, 220, 40) -> bright yellow (0, 235, 255)
            col = (int(255 * (1.0 - frac)), int(220 + 15 * frac), int(40 + 215 * frac))
            if i == n_seg - 1:
                cv2.arrowedLine(out, px_pts[i], px_pts[i + 1], col, 2, cv2.LINE_AA, tipLength=0.35)
            else:
                cv2.line(out, px_pts[i], px_pts[i + 1], col, 2, cv2.LINE_AA)
    return out


def _sample_chronological(
    frames: Sequence[Any],
    max_frames: int = 7,
    pick_sharpest: bool = True,
    action_dense: bool = True,
) -> List[Any]:
    """Action-weighted chronological sampling tuned for BOTH normal AND ultra-fast (<0.4s) thefts.

    Key design:
      1) Focuses on the recent 4.8s action window (plus 1 pinned earliest shelf-grab frame if older)
         so frames are NEVER diluted across 15 seconds of standing around.
      2) Allocates ~30% of frames to BEFORE/grasp and ~70% densely across the final ~2.2 seconds.
      3) NEVER uses Laplacian sharpness to discard frames in the late action bins — fast moving
         hands naturally have slight motion blur, so picking purely by sharpness used to throw away
         the exact concealment moment and send Gemini static still frames!
    """
    seq = []
    for f in frames:
        _, img, _, _, _ = _unpack_item(f)
        if img is not None and getattr(img, "size", 0) > 0:
            seq.append(f)
    if not seq:
        return []
    # Trim stale idle prefix (>5.2s before latest frame) while preserving 1 earliest pinned shelf-grab anchor
    ts_list = [_unpack_item(f)[0] for f in seq]
    if ts_list and ts_list[-1] is not None:
        t_end = float(ts_list[-1])
        recent = [f for f, ts in zip(seq, ts_list) if ts is None or (t_end - float(ts)) <= 4.8]
        if len(recent) >= max(4, min(max_frames, len(seq))):
            t_first = ts_list[0]
            if t_first is not None and (t_end - float(t_first)) > 4.8 and (t_end - float(t_first)) <= 14.0:
                seq = [seq[0]] + recent
            else:
                seq = recent
    n = len(seq)
    if n <= max_frames:
        return seq
    if not pick_sharpest:
        idxs = np.linspace(0, n - 1, max_frames, dtype=int)
        return [seq[int(i)] for i in idxs]

    preserve_fast_motion = bool(action_dense and max_frames >= 5)
    if preserve_fast_motion and n >= max_frames + 2:
        n_early = max(2, int(round(max_frames * 0.28)))
        n_late = max_frames - n_early
        split = max(n_early, min(n - n_late, int(round(n * 0.42))))
        early_bins = list(np.array_split(np.arange(0, split), n_early))
        late_bins = list(np.array_split(np.arange(split, n), n_late))
        bins = early_bins + late_bins
    else:
        bins = list(np.array_split(np.arange(n), max_frames))

    picked: List[Any] = []
    for b_idx, idx_arr in enumerate(bins):
        cand_idxs = [int(i) for i in idx_arr]
        if not cand_idxs:
            continue
        if len(cand_idxs) == 1:
            picked.append(seq[cand_idxs[0]])
            continue
        if not preserve_fast_motion:
            if b_idx == 0 and len(cand_idxs) > 2:
                cand_idxs = cand_idxs[: max(2, len(cand_idxs) // 2 + 1)]
            elif b_idx == len(bins) - 1 and len(cand_idxs) > 2:
                cand_idxs = cand_idxs[-(max(2, len(cand_idxs) // 2 + 1)) :]
            best_i = max(cand_idxs, key=lambda idx: _sharpness_score(_unpack_item(seq[idx])[1]))
            picked.append(seq[best_i])
        elif b_idx == 0:
            # First baseline bin: pick sharp frame near the start so Gemini sees clean BEFORE state
            head_cands = cand_idxs[: max(2, len(cand_idxs) // 2 + 1)]
            best_i = max(head_cands, key=lambda idx: _sharpness_score(_unpack_item(seq[idx])[1]))
            picked.append(seq[best_i])
        elif b_idx == len(bins) - 1:
            # Final bin: ALWAYS include the exact latest/concealment frame (never discard due to fast hand motion blur!)
            picked.append(seq[cand_idxs[-1]])
        else:
            # Middle/late action bins: keep exact chronological mid-point so fast 0.25s hand movements are NEVER skipped!
            picked.append(seq[cand_idxs[len(cand_idxs) // 2]])
    return picked


def _stamp_badge(img: np.ndarray, text: str, bg: Tuple[int, int, int] = (18, 18, 18), fg: Tuple[int, int, int] = (255, 255, 255)) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.44 if img.shape[1] >= 220 else 0.36
    (tw, th), bl = cv2.getTextSize(text, font, scale, 1)
    pad = 4
    cv2.rectangle(img, (2, 2), (min(img.shape[1] - 1, tw + 2 * pad + 2), min(img.shape[0] - 1, th + bl + 2 * pad)), bg, -1)
    cv2.putText(img, text, (2 + pad, 2 + th + pad - 1), font, scale, fg, 1, cv2.LINE_AA)


def _extract_target_box(trail_data: Optional[TrailData]) -> Optional[Tuple[float, float, float, float]]:
    """Extract normalized `(x1, y1, x2, y2)` target suspect bounds from `trail_data` metadata dict."""
    if not isinstance(trail_data, dict):
        return None
    tb = trail_data.get("target_box")
    if isinstance(tb, (list, tuple)) and len(tb) == 4:
        try:
            x1, y1, x2, y2 = (float(v) for v in tb)
            if x2 > x1 + 0.02 and y2 > y1 + 0.02:
                return (
                    max(0.0, min(0.98, x1)),
                    max(0.0, min(0.98, y1)),
                    max(0.02, min(1.0, x2)),
                    max(0.02, min(1.0, y2)),
                )
        except (TypeError, ValueError):
            return None
    return None


def _has_wrist_trails(trail_data: Optional[TrailData]) -> bool:
    if isinstance(trail_data, dict):
        return bool(
            (isinstance(trail_data.get("L"), (list, tuple)) and len(trail_data["L"]) >= 2)
            or (isinstance(trail_data.get("R"), (list, tuple)) and len(trail_data["R"]) >= 2)
        )
    return isinstance(trail_data, (list, tuple)) and len(trail_data) >= 2


def _draw_target_corner_box(
    img: np.ndarray,
    target_box: Optional[Tuple[float, float, float, float]],
    *,
    label: str = "HEDEF",
) -> None:
    """Draw non-obstructive outer bright-green corner brackets + small outer 'HEDEF' tag around ONLY the suspect.

    Leaves interior face (KVKK blurred), hands, pockets, waist, and held products 100% unobstructed so Gemini
    instantly locks onto the right shopper in crowded aisles without skeleton clutter.
    """
    if img is None or img.size == 0 or target_box is None:
        return
    h, w = img.shape[:2]
    if h < 24 or w < 24:
        return
    tx1 = max(1, min(w - 4, int(round(target_box[0] * w))))
    ty1 = max(1, min(h - 4, int(round(target_box[1] * h))))
    tx2 = max(tx1 + 8, min(w - 2, int(round(target_box[2] * w))))
    ty2 = max(ty1 + 8, min(h - 2, int(round(target_box[3] * h))))
    bw, bh = tx2 - tx1, ty2 - ty1
    if bw < 10 or bh < 10:
        return

    col = (55, 245, 110)  # Crisp bright green (BGR)
    # Ultra-subtle 1px dashed perimeter guides + solid crisp L-corners (never blocks body interior)
    overlay = img.copy()
    cv2.rectangle(overlay, (tx1, ty1), (tx2, ty2), col, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.34, img, 0.66, 0, img)

    arm_x = max(8, min(26, int(round(bw * 0.18))))
    arm_y = max(8, min(26, int(round(bh * 0.14))))
    thick = 2
    # Top-left
    cv2.line(img, (tx1, ty1), (tx1 + arm_x, ty1), col, thick, cv2.LINE_AA)
    cv2.line(img, (tx1, ty1), (tx1, ty1 + arm_y), col, thick, cv2.LINE_AA)
    # Top-right
    cv2.line(img, (tx2, ty1), (tx2 - arm_x, ty1), col, thick, cv2.LINE_AA)
    cv2.line(img, (tx2, ty1), (tx2, ty1 + arm_y), col, thick, cv2.LINE_AA)
    # Bottom-left
    cv2.line(img, (tx1, ty2), (tx1 + arm_x, ty2), col, thick, cv2.LINE_AA)
    cv2.line(img, (tx1, ty2), (tx1, ty2 - arm_y), col, thick, cv2.LINE_AA)
    # Bottom-right
    cv2.line(img, (tx2, ty2), (tx2 - arm_x, ty2), col, thick, cv2.LINE_AA)
    cv2.line(img, (tx2, ty2), (tx2, ty2 - arm_y), col, thick, cv2.LINE_AA)

    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.38 if w >= 180 else 0.32
        (tw, th), bl = cv2.getTextSize(label, font, scale, 1)
        pad_x, pad_y = 4, 2
        box_w, box_h = tw + 2 * pad_x, th + bl + 2 * pad_y
        # Place 'HEDEF' pill cleanly OUTSIDE above the top-right corner when room exists (never covering face/badge)
        lx = max(2, min(w - box_w - 2, tx2 - box_w))
        ly = ty1 - box_h - 1 if ty1 >= box_h + 3 else min(h - box_h - 2, ty1 + 1)
        cv2.rectangle(img, (lx, ly), (lx + box_w, ly + box_h), (12, 95, 42), -1)
        cv2.rectangle(img, (lx, ly), (lx + box_w, ly + box_h), col, 1)
        cv2.putText(img, label, (lx + pad_x, ly + th + pad_y - 1), font, scale, (240, 255, 245), 1, cv2.LINE_AA)


def _compose_vlm_frame(
    crop: np.ndarray,
    *,
    idx: int,
    rel_sec: Optional[float] = None,
    focus_rel: Optional[FocusRect] = None,
    ctx_crop: Optional[np.ndarray] = None,
    trail_data: Optional[TrailData] = None,
    distant_mode: bool = False,
    blur_faces: bool = True,
    heads: Optional[Heads] = None,
    hand_zoom: bool = True,
    max_side: int = 512,
) -> np.ndarray:
    """Build a KVKK-safe, clean skeleton-free timestamped frame:
    - Close-up shoppers: 512px person view (with non-obstructive green 'HEDEF' corner brackets
      identifying ONLY the suspect in crowded stores) + side-by-side 2x 'EL/CEP ZOOM'.
    - Distant ceiling CCTV (`distant_mode=True`): side-by-side 'GENIS RAF' aisle context
      + Detail-SR 2x enhanced 'HD YAKIN' shopper zoom with green 'HEDEF' corner brackets.
    """
    h, w = crop.shape[:2]
    if heads is None:  # unknown. The crop is twice as big as the person, so that their head may be well below its top
        heads = [(0, 0, w, int(0.42 * h))]
    safe = hide_heads(crop, heads if blur_faces else ())  # `ctx_crop` has been treated when it was cut out
    target_box = _extract_target_box(trail_data)
    show_trails = _has_wrist_trails(trail_data)
    ts_lbl = f"#{idx + 1} t=+{rel_sec:.1f}s" if (rel_sec is not None and rel_sec > 0.04) else (f"#{idx + 1} t=0.0s" if rel_sec is not None else f"#{idx + 1}")

    # Upgrade #1 + #3 + #4: Distant CCTV dual-panel ('RAF' context + Detail-SR 2x 'HD YAKIN')
    if distant_mode and ctx_crop is not None and getattr(ctx_crop, "size", 0) > 0:
        ch_c, cw_c = ctx_crop.shape[:2]
        ctx_max_h = 380
        ctx_max_w = 400
        c_scale = min(1.0, float(ctx_max_h) / float(max(1, ch_c)), float(ctx_max_w) / float(max(1, cw_c)))
        mw = max(80, int(round(cw_c * c_scale)))
        mh = max(80, int(round(ch_c * c_scale)))
        left_panel = cv2.resize(ctx_crop, (mw, mh), interpolation=cv2.INTER_AREA) if c_scale < 0.999 else ctx_crop.copy()
        _stamp_badge(left_panel, f"{ts_lbl} RAF")

        z_scale = float(mh) / float(max(1, h))
        zw = max(64, min(int(round(w * z_scale)), max(140, 696 - mw)))
        right_panel = _upscale_detail_sr_2x(safe, zw, mh)
        if show_trails:
            right_panel = _draw_trajectory_overlay(right_panel, trail_data)
        if target_box is not None:
            _draw_target_corner_box(right_panel, target_box, label="HEDEF")
        _stamp_badge(right_panel, "HD YAKIN", bg=(15, 95, 70), fg=(255, 255, 255))

        divider = np.full((mh, 2, 3), (40, 185, 255), dtype=np.uint8)
        return cv2.hconcat([left_panel, divider, right_panel])

    if distant_mode and (h < 200 or w < 120):
        target_h = min(320, max(h, 256))
        sc_d = float(target_h) / float(max(1, h))
        dw, dh = max(64, int(round(w * sc_d))), max(64, int(round(h * sc_d)))
        out_d = _upscale_detail_sr_2x(safe, dw, dh)
        if show_trails:
            out_d = _draw_trajectory_overlay(out_d, trail_data)
        if target_box is not None:
            _draw_target_corner_box(out_d, target_box, label="HEDEF")
        _stamp_badge(out_d, f"{ts_lbl} HD")
        return out_d

    # Scale main panel cleanly (cap height at 420 and max_side at 512)
    main_h = min(420, max_side)
    scale = min(1.0, float(max_side) / float(max(h, w)), float(main_h) / float(max(1, h)))
    mw, mh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    main = cv2.resize(safe, (mw, mh), interpolation=cv2.INTER_AREA) if scale < 0.999 else safe.copy()
    if target_box is not None:
        _draw_target_corner_box(main, target_box, label="HEDEF")
    _stamp_badge(main, ts_lbl)

    if not hand_zoom or h < 200 or w < 120:
        return main

    # Determine hands/waist/pocket/bag crop region (never exposing blurred top head band)
    if focus_rel is not None:
        rx1, ry1, rx2, ry2 = focus_rel
        rx1 = max(0.0, min(0.70, float(rx1)))
        ry1 = max(0.24, min(0.70, float(ry1)))
        rx2 = max(rx1 + 0.28, min(1.0, float(rx2)))
        ry2 = max(ry1 + 0.28, min(1.0, float(ry2)))
    else:
        rx1, ry1, rx2, ry2 = 0.08, 0.28, 0.92, 0.88

    zx1, zy1 = max(0, int(rx1 * w)), max(0, int(ry1 * h))
    zx2, zy2 = min(w, int(rx2 * w)), min(h, int(ry2 * h))
    if (zx2 - zx1) < 28 or (zy2 - zy1) < 28:
        return main

    zoom_src = safe[zy1:zy2, zx1:zx2]
    zh_s, zw_s = zoom_src.shape[:2]
    # Fit zoom panel to exact same height `mh`, keeping aspect ratio (capped width so total <= 680)
    z_scale = float(mh) / float(max(1, zh_s))
    zw = max(48, min(int(round(zw_s * z_scale)), max(120, 676 - mw)))
    interp = cv2.INTER_CUBIC if z_scale > 1.05 else cv2.INTER_AREA
    zoom_panel = cv2.resize(zoom_src, (zw, mh), interpolation=interp)
    # Apply subtle Detail-SR sharpening on close-up EL/CEP ZOOM so small packets & fingers pop clearly for Gemini
    if z_scale > 1.15 and zw >= 64 and mh >= 64:
        g_blur = cv2.GaussianBlur(zoom_panel, (0, 0), 0.9)
        zoom_panel = cv2.addWeighted(zoom_panel, 1.28, g_blur, -0.28, 0)
    if show_trails:
        dx_r = max(1e-4, rx2 - rx1)
        dy_r = max(1e-4, ry2 - ry1)

        def _remap_pts(pts: Any) -> List[Tuple[float, float]]:
            out_pts: List[Tuple[float, float]] = []
            if not isinstance(pts, (list, tuple)):
                return out_pts
            for p in pts:
                if not isinstance(p, (list, tuple)) or len(p) < 2:
                    continue
                lx = (float(p[0]) - rx1) / dx_r
                ly = (float(p[1]) - ry1) / dy_r
                if -0.15 <= lx <= 1.15 and -0.15 <= ly <= 1.15:
                    out_pts.append((max(0.0, min(1.0, lx)), max(0.0, min(1.0, ly))))
            return out_pts

        if isinstance(trail_data, dict):
            local_trail: TrailData = {k: _remap_pts(trail_data.get(k)) for k in ("L", "R")}
        else:
            local_trail = _remap_pts(trail_data)
        zoom_panel = _draw_trajectory_overlay(zoom_panel, local_trail, allow_top_band=True)
    _stamp_badge(zoom_panel, "EL/CEP ZOOM", bg=(15, 65, 130), fg=(255, 255, 255))

    divider = np.full((mh, 2, 3), (40, 185, 255), dtype=np.uint8)
    return cv2.hconcat([main, divider, zoom_panel])


def _encode_jpeg_b64(img: np.ndarray, max_side: int = 680, quality: int = 82) -> Optional[str]:
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(img, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


_PLAIN_LETTERS = str.maketrans("çğıöşüâîÇĞİÖŞÜ", "cgiosuaicgiosu")
_TO_THE_MOUTH = re.compile(r"\b(tuket|agz|yiyor|yiyip|yedi|yemekte|iciyor|icip|icti|icmekte|yudum|isir)")
_HIDDEN = re.compile(r"\b(sakla|gizle|cebine|cebe|cantasina|cantaya|koynuna|soktu|sokuyor|sokmakta|sokarak)")
_OWN_ITEM_WORDS = re.compile(
    r"\b(kendi esya|kendi telefon|kendi cuzdan|kendi anahtar|kendi canta|kisisel esya|"
    r"telefonunu|cuzdanini|anahtarini|kulakligini|gozlugunu|cep telefonu|akilli telefon)"
)


def is_own_item_verdict(answer: Optional[Dict[str, Any]]) -> bool:
    """True when Gemini explicitly identified the object as the shopper's own personal item."""
    if not answer or not answer.get("available"):
        return False
    verdict = str(answer.get("verdict") or "").strip().lower()
    conf = float(answer.get("confidence") or 0.0)
    if verdict == "own_item" and conf >= 0.50:
        return True
    if verdict == "normal" and conf >= 0.72:
        words = str(answer.get("reason_tr") or "").translate(_PLAIN_LETTERS).lower()
        if _OWN_ITEM_WORDS.search(words) is not None:
            return True
    return False


def eats_or_drinks(answer: Dict[str, Any], trigger: str = "") -> bool:
    """The "theft" the cloud AI saw is somebody eating or drinking.

    Its question counts that as theft, too, but whose bottle it is no picture shows: half of the phone alarms of two days
    were people with a drink of their own. All of those answers said so in words, none that spoke of hiding did."""
    if str(answer.get("verdict") or "").lower() != "theft":
        return False
    words = str(answer.get("reason_tr") or "").translate(_PLAIN_LETTERS).lower()
    return not _HIDDEN.search(words) and (trigger == "in_store_consumption" or _TO_THE_MOUTH.search(words) is not None)


def apply_vlm_verdict(
    vlm_result: Optional[Dict[str, Any]],
    current_level: str,
    trigger: str,
    current_reason: str,
    from_shelf: bool = False,
) -> Tuple[Optional[str], str]:
    """Combine VLM referee result with local engine decision. `from_shelf`: they reached into a drawn shelf before.

    Returns (new_level_or_None_to_drop, new_reason).
    Never drops `exit_without_checkout` and always fails open if VLM is unavailable/uncertain: an unsure answer used to
    delete the notes of the video models, three of the twelve thefts recorded at the desk among them.
    When Gemini identifies a personal item (`own_item`), ALWAYS drop both `suspect` and `alarm` (no red light, no alert).
    What the engine is sure of does not vanish because the cloud AI sees generic "normal" (its answer to nearly everything it
    cannot make out, always with 95 % and more): it stays as a note. So does a hand that went to the mouth
    (`eats_or_drinks`)."""
    if trigger == "exit_without_checkout" or not vlm_result or not vlm_result.get("available"):
        return current_level, current_reason

    verdict = str(vlm_result.get("verdict") or "uncertain").lower()
    conf = float(vlm_result.get("confidence") or 0.0)
    reason_tr = str(vlm_result.get("reason_tr") or "").strip()
    item_seen = str(vlm_result.get("item_seen") or "").strip().lower()
    hand_after = str(vlm_result.get("hand_after") or "").strip().lower()

    # CoT forensic consistency guard: never let hallucinated 'theft' pass if Gemini itself observed no item or put-back
    if hand_after == "put_back":
        verdict = "placing_back"
        conf = max(conf, 0.78)
    elif verdict == "theft" and item_seen == "no" and trigger not in ("grab_and_run", "bulge_conceal"):
        verdict = "uncertain"

    if is_own_item_verdict(vlm_result):
        return None, reason_tr or "own_item"

    if verdict == "theft" and conf >= 0.62:
        reason = f"{current_reason} [AI Dogrulama: {reason_tr}]" if reason_tr else current_reason
        if eats_or_drinks(vlm_result, trigger) and not from_shelf:
            return "suspect" if conf >= 0.92 else current_level, reason
        return "alarm", reason

    if verdict == "placing_back":
        if (current_level != "alarm" and conf >= 0.65) or (current_level == "alarm" and conf >= 0.75):
            return None, reason_tr or verdict
    if verdict == "normal":
        if current_level != "alarm" and conf >= 0.82:
            return None, reason_tr or verdict
        if current_level == "alarm" and conf >= 0.92:
            return "suspect", current_reason

    return current_level, current_reason


class QuestionBudget:
    """Spreads the daily quota of a store over its opening hours; the important questions come first.

    A crowded camera raised 20 to 30 questions a minute, so 250 a day were gone after a quarter of an hour and nothing was
    checked for the rest of the day. The bucket holds a fifth of the quota and fills up again at the rate that lasts for
    `OPEN_HOURS`. The emptier it is, the more important a question has to be."""

    ALARM, NOTE, STRONG, MEDIUM, WEAK = range(5)
    KEEP = (0.0, 0.20, 0.25, 0.40, 0.60)  # share of the bucket each kind of question leaves for the more important ones
    OPEN_HOURS = 12.0

    def __init__(self, daily_limit: int = 250) -> None:
        self.lock = threading.Lock()
        self.limit = max(10, int(daily_limit))
        self.left = self.size
        self.clock = time.monotonic  # not the time of the pictures: cameras and video files each have their own
        self.since = self.clock()
        self.refused = 0

    @property
    def size(self) -> float:
        return max(5.0, 0.2 * self.limit)

    def set_limit(self, daily_limit: Any) -> None:
        """The server names the quota of this licence with every answer."""
        try:
            limit = max(10, int(daily_limit))
        except (TypeError, ValueError):
            return
        with self.lock:
            if limit != self.limit:
                share = self.left / self.size
                self.limit = limit
                self.left = share * self.size

    def take(self, kind: int) -> bool:
        with self.lock:
            now = self.clock()
            if now > self.since:
                self.left = min(self.size, self.left + (now - self.since) * (self.limit - self.size) / (self.OPEN_HOURS * 3600.0))
            self.since = now
            if self.left - 1.0 < self.KEEP[kind] * self.size:
                self.refused += 1
                return False
            self.left -= 1.0
            return True


People = Sequence[Tuple[int, Sequence[float]]]  # track id and box of everybody a question is about


@dataclass(eq=False)
class Question:
    """A question to the cloud AI about one or two people. Whoever wants to know the same goes by the same answer."""

    ALERT = -1  # `prio` of an alert the rules have raised; a mere cue has 0 (the strongest) to 3

    people: People
    at: float  # the moment it is about, by the time of the pictures
    prio: int
    answer: Dict[str, Any] = field(default_factory=dict)
    done: threading.Event = field(default_factory=threading.Event)
    taken: bool = False  # an alert goes by the answer: the cue that asked sends nothing of its own
    rang: bool = False  # the answer was "theft" and the staff has been alarmed

    BEFORE_SEC, AFTER_SEC = 4.0, 1.5  # its pictures show that much around the moment

    @property
    def theft(self) -> bool:
        return bool(self.answer.get("available")) and apply_vlm_verdict(self.answer, "suspect", "", "")[0] == "alarm"

    def answer_for(self, moment: float) -> Optional[Dict[str, Any]]:
        """The answer, if it says something about this moment: its pictures show it, or they show a theft anyway."""
        shown = -self.BEFORE_SEC <= moment - self.at <= self.AFTER_SEC
        return self.answer if self.answer.get("available") and (shown or self.theft) else None


class IncidentQuestions:
    """One incident, one question.

    A hand on its way from a shelf to a pocket was asked about as a cue, as the alert of the rules and as the "team" of
    whoever stood there: about four questions within seconds, and the quota of a day was used up before the evening."""

    QUIET_SEC = 12.0  # after a question about somebody no other cue of theirs is asked about, unless it is a stronger one
    KNOWN_SEC = 30.0  # whom the AI has called a thief it is not asked about again for this long
    SAME_PLACE_SEC = 4.0  # somebody who stands where the other stood so lately is the same person under a new number

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.asked: Dict[str, Deque[Question]] = {}  # by camera

    @classmethod
    def _same(cls, a: People, b: People, apart: float) -> bool:
        for tid, box in a:
            for other, place in b:
                if int(tid) == int(other):
                    return True
                if abs(apart) <= cls.SAME_PLACE_SEC:
                    wide = min(box[2], place[2]) - max(box[0], place[0])
                    high = min(box[3], place[3]) - max(box[1], place[1])
                    small = min((q[2] - q[0]) * (q[3] - q[1]) for q in (box, place))
                    if wide > 0 and high > 0 and wide * high >= 0.7 * small:
                        return True
        return False

    def about(self, camera: str, people: People, now: float, within: float) -> Optional[Question]:
        """The latest question about one of these people."""
        with self.lock:
            for q in reversed(self.asked.get(camera, ())):
                if abs(now - q.at) <= within and self._same(people, q.people, now - q.at):
                    return q
        return None

    def quiet(self, camera: str, people: People, now: float, prio: int) -> bool:
        """Has something at least as strong as this cue been asked about them just now?"""
        latest = self.about(camera, people, now, self.QUIET_SEC)
        return latest is not None and latest.prio <= prio

    def ask(self, camera: str, people: People, at: float, prio: int) -> Question:
        question = Question(people, at, prio)
        with self.lock:
            self.asked.setdefault(camera, deque(maxlen=24)).append(question)
        return question

    def take(self, question: Question) -> bool:
        """An alert will go by this answer. False: it is there already, and whoever asked has acted on it."""
        with self.lock:
            question.taken = question.taken or not question.done.is_set()
            return question.taken

    def answered(self, question: Question, answer: Optional[Dict[str, Any]]) -> bool:
        """True: an alert goes by it."""
        with self.lock:
            question.answer = dict(answer or {})
            question.done.set()
            return question.taken

    def rings(self, question: Question) -> bool:
        """True once: the alarm this answer raises. Whatever else goes by it is about the same incident."""
        with self.lock:
            first, question.rang = not question.rang, True
            return first

    def clear_person(self, camera: str, track_id: int) -> None:
        """Drop prior non-theft/own_item questions for a track when a brand-new external reach begins."""
        tid = int(track_id)
        with self.lock:
            q_deq = self.asked.get(camera)
            if not q_deq:
                return
            kept = deque(
                (q for q in q_deq if q.theft or q.rang or not any(int(p[0]) == tid for p in q.people)),
                maxlen=q_deq.maxlen,
            )
            self.asked[camera] = kept


class CloudVLMVerifier:
    """Verifies candidate alerts against the 2-stage Vercel Gemini proxy (or custom GPU VLM)."""

    # Nobody answers: every event would only wait for the refusal. So the engine decides alone for a while, then one
    # question tries again.
    QUOTA_REST_SEC, BUSY_REST_SEC = 900.0, 60.0
    FAILED_REST_SEC, FAILURES = 120.0, 3  # after so many failures in a row, twice as long each time up to QUOTA_REST_SEC

    def __init__(
        self,
        url: str = "",
        timeout_sec: float = 11.0,
        license_key: str = "",
        license_id: str = "",
        hwid: str = "",
    ) -> None:
        self.url = (url or os.environ.get("GHOST_VLM_URL") or DEFAULT_CLOUD_VLM_URL).strip()
        self.timeout_sec = float(timeout_sec)
        self.license_key = str(license_key or os.environ.get("GHOST_LICENSE_KEY") or "").strip()
        self.license_id = str(license_id or "").strip().upper()
        self.hwid = str(hwid or "").strip().upper()
        if not self.hwid:
            try:
                from system_setup import get_hardware_id
                self.hwid = str(get_hardware_id() or "").strip().upper()
            except Exception:
                self.hwid = ""
        self._day_key: str = ""
        self.calls_today: int = 0
        self.last_quota: Dict[str, Any] = {}
        self.budget = QuestionBudget()
        self.clock = time.monotonic
        self._rest_until = 0.0
        self._failures = 0  # in a row
        self.no_answer = ""  # why nobody is asked right now

    def _bump_day_counter(self) -> None:
        import time as _t
        dk = _t.strftime("%Y-%m-%d")
        if dk != self._day_key:
            self._day_key = dk
            self.calls_today = 0
        self.calls_today += 1

    @property
    def resting(self) -> bool:
        """An answer is not to be expected (`_outcome`)."""
        return self.clock() < self._rest_until

    def _outcome(self, res: Dict[str, Any]) -> None:
        reason = str(res.get("reason") or res.get("error") or "")
        if res.get("available"):
            self._failures, self._rest_until, self.no_answer = 0, 0.0, ""
            return
        if reason in ("no_frames_or_url", "encode_failed"):
            return
        if "daily_quota_exceeded" in reason or reason.startswith(("HTTP 401", "HTTP 403")):
            rest = self.QUOTA_REST_SEC
        elif reason.startswith("HTTP 429"):
            rest = self.BUSY_REST_SEC
        else:
            self._failures += 1
            if self._failures < self.FAILURES:
                return
            rest = min(self.QUOTA_REST_SEC, self.FAILED_REST_SEC * 2.0 ** (self._failures - self.FAILURES))
        self._rest_until, self.no_answer = self.clock() + rest, reason

    def verify(self, tube_frames: Sequence[Any], **how: Any) -> Dict[str, Any]:
        """The answer of the cloud AI about these pictures; `how`: see `_verify`."""
        res = self._verify(tube_frames, **how)
        self._outcome(res)
        return res

    def _verify(
        self,
        tube_frames: Sequence[Any],
        *,
        trigger: str = "",
        camera_name: str = "",
        license_key: str = "",
        license_id: str = "",
        hwid: str = "",
        blur_faces: bool = True,
        max_frames: int = 6,
        hand_zoom: bool = True,
        escalate_borderline: bool = False,
        distant_cctv: bool = False,
        store_context: str = "",
        has_post_trigger: bool = False,
    ) -> Dict[str, Any]:
        picks = _sample_chronological(
            tube_frames,
            max_frames=max(4, min(10, int(max_frames))),
            pick_sharpest=True,
            action_dense=True,
        )
        if not picks or not self.url:
            return {"available": False, "verdict": "uncertain", "reason": "no_frames_or_url"}

        unpacked = [_unpack_item(p) for p in picks]
        ts_vals = [t for t, _, _, _, _ in unpacked if t is not None]
        t0 = ts_vals[0] if ts_vals else None
        eff_distant = bool(
            distant_cctv
            or trigger in ("overhead_conceal", "shelf_delta_conceal", "departure_final_check")
            or any(ctx is not None for _, _, _, ctx, _ in unpacked)
        )
        has_trails = any(_has_wrist_trails(tr) for _, _, _, _, tr in unpacked)
        has_target_box = any(_extract_target_box(tr) is not None for _, _, _, _, tr in unpacked)
        crowded_scene = any(isinstance(tr, dict) and bool(tr.get("crowded")) for _, _, _, _, tr in unpacked)

        encoded: List[str] = []
        for idx, (ts, img, focus_rel, ctx_crop, trail_data) in enumerate(unpacked):
            if img is None:
                continue
            rel_s = max(0.0, ts - t0) if (ts is not None and t0 is not None) else None
            composed = _compose_vlm_frame(
                img,
                idx=idx,
                rel_sec=rel_s,
                focus_rel=focus_rel,
                ctx_crop=ctx_crop,
                trail_data=trail_data,
                distant_mode=eff_distant,
                blur_faces=blur_faces,
                heads=picks[idx][5] if isinstance(picks[idx], tuple) and len(picks[idx]) > 5 else None,
                hand_zoom=hand_zoom,
                max_side=440,
            )
            b64 = _encode_jpeg_b64(composed, max_side=560, quality=76)
            if b64:
                encoded.append(b64)
        if not encoded:
            return {"available": False, "verdict": "uncertain", "reason": "encode_failed"}

        eff_key = str(license_key or self.license_key or "").strip()
        eff_id = str(license_id or self.license_id or "").strip().upper()
        eff_hwid = str(hwid or self.hwid or "").strip().upper()

        payload = json.dumps({
            "frames_b64": encoded,
            "trigger": trigger,
            "camera_name": camera_name,
            "license_key": eff_key,
            "license_id": eff_id,
            "hwid": eff_hwid,
            "escalate_borderline": bool(escalate_borderline),
            "distant_cctv": eff_distant,
            "has_trajectory": has_trails,
            "has_target_box": has_target_box,
            "crowded_scene": crowded_scene,
            "has_post_trigger": bool(has_post_trigger),
            "store_context": str(store_context or "").strip()[:280],
        }).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "User-Agent": "GhostDetectionPro-VLM/2.4",
        }
        if eff_key:
            headers["X-Ghost-License-Key"] = eff_key
        if eff_id:
            headers["X-Ghost-License"] = eff_id
        if eff_hwid:
            headers["X-Ghost-HWID"] = eff_hwid

        urls_to_try = [self.url]
        if self.url == DEFAULT_CLOUD_VLM_URL and FALLBACK_CLOUD_VLM_URL != self.url:
            urls_to_try.append(FALLBACK_CLOUD_VLM_URL)

        use_proxy = bool(os.environ.get("HTTP_PROXY") or os.environ.get("HTTPS_PROXY") or os.environ.get("http_proxy") or os.environ.get("https_proxy"))

        def send(url: str, context: Optional[ssl.SSLContext]) -> Tuple[int, str, bytes]:
            if not use_proxy:
                return _VLM_HTTP_POOL.post(url, payload, headers, self.timeout_sec, context)
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout_sec, context=context) as resp:
                return int(resp.status), "", resp.read()

        last_err = "vlm_unreachable"
        for target_url in urls_to_try:
            try:
                status, reason_str, raw_bytes = HUB.call(target_url, send, private=True)
                if status in (401, 403, 429):
                    err_body = raw_bytes.decode("utf-8", "ignore")[:180]
                    return {"available": False, "verdict": "uncertain", "reason": f"HTTP {status}: {err_body or reason_str}"[:120]}
                if status < 200 or status >= 300:
                    err_body = raw_bytes.decode("utf-8", "ignore")[:180]
                    last_err = f"HTTP {status}: {err_body or reason_str}"[:120]
                    continue

                data = json.loads(raw_bytes.decode("utf-8", "ignore"))
                if not isinstance(data, dict):
                    last_err = "bad_response"
                    continue
                if data.get("available"):
                    self._bump_day_counter()
                if isinstance(data.get("quota"), dict):
                    self.last_quota = dict(data["quota"])
                    self.budget.set_limit(self.last_quota.get("limit"))
                return data
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", "ignore")[:180]
                except Exception:
                    pass
                # NEVER bypass explicit remote license revocation (403), auth denial (401), or quota cap (429)
                if exc.code in (401, 403, 429):
                    return {"available": False, "verdict": "uncertain", "reason": f"HTTP {exc.code}: {err_body or exc.reason}"[:120]}
                last_err = f"HTTP {exc.code}: {err_body or exc.reason}"[:120]
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, ValueError) as exc:
                last_err = str(exc)[:100]
        return {"available": False, "verdict": "uncertain", "reason": last_err}
