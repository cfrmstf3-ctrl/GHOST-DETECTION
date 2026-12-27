"""On-demand Cloud / Local VLM Verifier (2-Stage Gemini 3.5 Flash-Lite -> Flash via Vercel proxy, or GPU VLM).

Runs ONLY when the local AI engine flags a candidate alert or shelf-reach concealment sequence.
Before leaving the store PC:
  1. Faces/heads are blurred locally (KVKK privacy protection).
  2. Each sampled chronological frame is stamped with elapsed time (#1 t=0.0s .. #8 t=+3.8s).
  3. A 2x close-up of the hands/waist/pocket/bag region ('EL/CEP ZOOM') is placed side-by-side
     with the 512px person frame so fast sleight-of-hand disappearances are clearly visible.
Offline-first guarantee: any network error, timeout, or unconfigured backend returns
`available=False` and leaves the local engine's decision completely intact.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

DEFAULT_CLOUD_VLM_URL = "https://ghost-detection-pro.vercel.app/api/vlm/verify"
FocusRect = Tuple[float, float, float, float]  # normalized (x1, y1, x2, y2) inside person crop
FrameItem = Union[np.ndarray, Tuple[float, np.ndarray], Tuple[float, np.ndarray, Optional[FocusRect]]]


def _blur_head_band(crop: np.ndarray) -> np.ndarray:
    """KVKK local privacy blur over the upper head band of a person crop before cloud upload."""
    if crop is None or crop.size == 0:
        return crop
    out = crop.copy()
    h, w = out.shape[:2]
    head_h = max(8, int(h * 0.28))
    roi = out[:head_h, :]
    k = max(11, (min(head_h, w) // 3) | 1)
    out[:head_h, :] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def _unpack_item(item: FrameItem) -> Tuple[Optional[float], Optional[np.ndarray], Optional[FocusRect]]:
    if isinstance(item, tuple):
        if len(item) >= 3:
            return float(item[0]), item[1], item[2]
        if len(item) == 2:
            return float(item[0]), item[1], None
        return None, None, None
    return None, item, None


def _sample_chronological(frames: Sequence[Any], max_frames: int = 8) -> List[Any]:
    seq = []
    for f in frames:
        _, img, _ = _unpack_item(f)
        if img is not None and getattr(img, "size", 0) > 0:
            seq.append(f)
    if not seq:
        return []
    if len(seq) <= max_frames:
        return seq
    idxs = np.linspace(0, len(seq) - 1, max_frames, dtype=int)
    return [seq[int(i)] for i in idxs]


def _stamp_badge(img: np.ndarray, text: str, bg: Tuple[int, int, int] = (18, 18, 18), fg: Tuple[int, int, int] = (255, 255, 255)) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.44 if img.shape[1] >= 220 else 0.36
    (tw, th), bl = cv2.getTextSize(text, font, scale, 1)
    pad = 4
    cv2.rectangle(img, (2, 2), (min(img.shape[1] - 1, tw + 2 * pad + 2), min(img.shape[0] - 1, th + bl + 2 * pad)), bg, -1)
    cv2.putText(img, text, (2 + pad, 2 + th + pad - 1), font, scale, fg, 1, cv2.LINE_AA)


def _compose_vlm_frame(
    crop: np.ndarray,
    *,
    idx: int,
    rel_sec: Optional[float] = None,
    focus_rel: Optional[FocusRect] = None,
    blur_faces: bool = True,
    hand_zoom: bool = True,
    max_side: int = 512,
) -> np.ndarray:
    """Build a KVKK-safe 512px timestamped frame with optional side-by-side 2x hand/waist zoom."""
    safe = _blur_head_band(crop) if blur_faces else crop.copy()
    h, w = safe.shape[:2]
    # Scale main panel cleanly (cap height at 420 and max_side at 512)
    main_h = min(420, max_side)
    scale = min(1.0, float(max_side) / float(max(h, w)), float(main_h) / float(max(1, h)))
    mw, mh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    main = cv2.resize(safe, (mw, mh), interpolation=cv2.INTER_AREA) if scale < 0.999 else safe.copy()

    ts_lbl = f"#{idx + 1} t=+{rel_sec:.1f}s" if (rel_sec is not None and rel_sec > 0.04) else (f"#{idx + 1} t=0.0s" if rel_sec is not None else f"#{idx + 1}")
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


def apply_vlm_verdict(
    vlm_result: Optional[Dict[str, Any]],
    current_level: str,
    trigger: str,
    current_reason: str,
) -> Tuple[Optional[str], str]:
    """Combine VLM referee result with local engine decision.

    Returns (new_level_or_None_to_drop, new_reason).
    Never drops `exit_without_checkout` and always fails open if VLM is unavailable/uncertain.
    """
    if trigger == "exit_without_checkout" or not vlm_result or not vlm_result.get("available"):
        return current_level, current_reason

    verdict = str(vlm_result.get("verdict") or "uncertain").lower()
    conf = float(vlm_result.get("confidence") or 0.0)
    reason_tr = str(vlm_result.get("reason_tr") or "").strip()

    if verdict == "theft" and conf >= 0.70:
        reason = f"{current_reason} [AI Dogrulama: {reason_tr}]" if reason_tr else current_reason
        return "alarm", reason

    if verdict in ("own_item", "placing_back"):
        if (current_level != "alarm" and conf >= 0.80) or (current_level == "alarm" and conf >= 0.92):
            return None, reason_tr or verdict
    if verdict == "normal":
        if (current_level != "alarm" and conf >= 0.84) or (current_level == "alarm" and conf >= 0.95):
            return None, reason_tr or verdict

    return current_level, current_reason


class CloudVLMVerifier:
    """Verifies candidate alerts against the 2-stage Vercel Gemini proxy (or custom GPU VLM)."""

    def __init__(
        self,
        url: str = "",
        timeout_sec: float = 9.5,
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

    def _bump_day_counter(self) -> None:
        import time as _t
        dk = _t.strftime("%Y-%m-%d")
        if dk != self._day_key:
            self._day_key = dk
            self.calls_today = 0
        self.calls_today += 1

    def verify(
        self,
        tube_frames: Sequence[Any],
        *,
        trigger: str = "",
        camera_name: str = "",
        license_key: str = "",
        license_id: str = "",
        hwid: str = "",
        blur_faces: bool = True,
        max_frames: int = 8,
        hand_zoom: bool = True,
        escalate_borderline: bool = False,
    ) -> Dict[str, Any]:
        picks = _sample_chronological(tube_frames, max_frames=max(4, min(8, int(max_frames))))
        if not picks or not self.url:
            return {"available": False, "verdict": "uncertain", "reason": "no_frames_or_url"}

        unpacked = [_unpack_item(p) for p in picks]
        ts_vals = [t for t, _, _ in unpacked if t is not None]
        t0 = ts_vals[0] if ts_vals else None

        encoded: List[str] = []
        for idx, (ts, img, focus_rel) in enumerate(unpacked):
            if img is None:
                continue
            rel_s = max(0.0, ts - t0) if (ts is not None and t0 is not None) else None
            composed = _compose_vlm_frame(
                img,
                idx=idx,
                rel_sec=rel_s,
                focus_rel=focus_rel,
                blur_faces=blur_faces,
                hand_zoom=hand_zoom,
                max_side=512,
            )
            b64 = _encode_jpeg_b64(composed, max_side=680, quality=82)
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

        try:
            req = urllib.request.Request(
                self.url,
                data=payload,
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8", "ignore"))
            if not isinstance(data, dict):
                return {"available": False, "verdict": "uncertain", "reason": "bad_response"}
            if data.get("available"):
                self._bump_day_counter()
            if isinstance(data.get("quota"), dict):
                self.last_quota = dict(data["quota"])
            return data
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", "ignore")[:180]
            except Exception:
                pass
            return {"available": False, "verdict": "uncertain", "reason": f"HTTP {exc.code}: {err_body or exc.reason}"[:120]}
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            return {"available": False, "verdict": "uncertain", "reason": str(exc)[:100]}
