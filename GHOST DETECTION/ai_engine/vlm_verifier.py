"""On-demand Cloud / Local VLM Verifier (Gemini 2.5 Flash via Vercel proxy, Hetzner GPU, or Local Ollama).

Runs ONLY when the local AI engine already flagged a candidate alert (never per-frame).
Before leaving the store PC, faces/heads are blurred locally (KVKK privacy protection).
Offline-first guarantee: any network error, timeout, or unconfigured backend returns
`available=False` and leaves the local engine's decision completely intact.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

DEFAULT_CLOUD_VLM_URL = "https://ghost-detection-pro.vercel.app/api/vlm/verify"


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


def _sample_chronological(frames: Sequence[np.ndarray], max_frames: int = 6) -> List[np.ndarray]:
    seq = [f for f in frames if f is not None and getattr(f, "size", 0) > 0]
    if not seq:
        return []
    if len(seq) <= max_frames:
        return seq
    idxs = np.linspace(0, len(seq) - 1, max_frames, dtype=int)
    return [seq[int(i)] for i in idxs]


def _encode_jpeg_b64(img: np.ndarray, max_side: int = 256, quality: int = 76) -> Optional[str]:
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
    """Verifies candidate alerts against the Vercel Gemini 2.5 Flash proxy (or custom GPU VLM)."""

    def __init__(self, url: str = "", timeout_sec: float = 5.5) -> None:
        self.url = (url or os.environ.get("GHOST_VLM_URL") or DEFAULT_CLOUD_VLM_URL).strip()
        self.timeout_sec = float(timeout_sec)

    def verify(
        self,
        tube_frames: Sequence[np.ndarray],
        *,
        trigger: str = "",
        camera_name: str = "",
        license_id: str = "",
        hwid: str = "",
        blur_faces: bool = True,
        max_frames: int = 8,
    ) -> Dict[str, Any]:
        picks = _sample_chronological(tube_frames, max_frames=max(4, min(8, int(max_frames))))
        if not picks or not self.url:
            return {"available": False, "verdict": "uncertain", "reason": "no_frames_or_url"}

        encoded: List[str] = []
        for fr in picks:
            safe_fr = _blur_head_band(fr) if blur_faces else fr
            b64 = _encode_jpeg_b64(safe_fr, max_side=384, quality=80)
            if b64:
                encoded.append(b64)
        if not encoded:
            return {"available": False, "verdict": "uncertain", "reason": "encode_failed"}

        payload = json.dumps({
            "frames_b64": encoded,
            "trigger": trigger,
            "camera_name": camera_name,
            "license_id": license_id,
            "hwid": hwid,
        }).encode("utf-8")

        try:
            req = urllib.request.Request(
                self.url,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "GhostDetectionPro-VLM/2.3"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8", "ignore"))
            if not isinstance(data, dict):
                return {"available": False, "verdict": "uncertain", "reason": "bad_response"}
            return data
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            return {"available": False, "verdict": "uncertain", "reason": str(exc)[:100]}
