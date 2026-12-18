"""On-demand local VLM verifier (e.g. Qwen2.5-VL-3B via Ollama) for candidate alerts.

Runs ONLY when YOLOv8 + ByteTrack already raised a candidate alert (never per-frame).
Gracefully returns 'unavailable' if Ollama/VLM is not running so live detection never blocks.

`confirm()` is the second opinion used for alert levels (setting "vlm_check_enabled"):
measured with qwen2.5vl:7b on held-out clips (HAZIR_YOLO_DATASET/eval_vlm.py), it said YES to
16/30 thefts and 1/30 normal clips, so it only moves an alert between "alarm" and "suspect",
never deletes one.

Env vars:
  GHOST_VLM_ENABLE=1
  GHOST_VLM_URL=http://127.0.0.1:11434/api/generate
  GHOST_VLM_MODEL=qwen2.5vl:7b
"""

from __future__ import annotations

import base64
import json
import os
import urllib.request
from typing import Dict, Sequence

import cv2
import numpy as np


def _make_collage(frames: Sequence[np.ndarray], cols: int = 2, tile_w: int = 320, tile_h: int = 240) -> np.ndarray:
    picks = list(frames)[-4:]  # chronological; the last 4 when more are given
    if not picks:
        return np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    tiles = [cv2.resize(f, (tile_w, tile_h), interpolation=cv2.INTER_AREA) for f in picks]
    while len(tiles) < cols * 2:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    top = np.hstack(tiles[:cols])
    bot = np.hstack(tiles[cols:cols * 2])
    return np.vstack([top, bot])


CONFIRM_PROMPT = (
    "These are 4 frames in time order (left-to-right, top-to-bottom) from a store security camera. "
    "Is any person concealing merchandise (putting an unpaid item into a pocket, bag, or clothing)? "
    "Answer with exactly one word: YES or NO."
)


class LocalVLMVerifier:
    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled or os.environ.get("GHOST_VLM_ENABLE", "0") == "1"
        self.url = os.environ.get("GHOST_VLM_URL", "http://127.0.0.1:11434/api/generate")
        self.model = os.environ.get("GHOST_VLM_MODEL", "qwen2.5vl:7b")

    def confirm(self, frames: Sequence[np.ndarray], timeout: float = 6.0) -> str:
        """'yes' | 'no' | 'unavailable' for 4 chronological full frames around an alert."""
        if not self.enabled or not frames:
            return "unavailable"
        picks = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, min(4, len(frames))).round()]
        try:
            ok, buf = cv2.imencode(".jpg", _make_collage(picks, tile_w=448, tile_h=336), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                return "unavailable"
            payload = json.dumps({
                "model": self.model, "prompt": CONFIRM_PROMPT, "images": [base64.b64encode(buf.tobytes()).decode("ascii")],
                "stream": False, "options": {"temperature": 0, "num_predict": 4},
            }).encode("utf-8")
            req = urllib.request.Request(self.url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                text = str(json.loads(resp.read().decode("utf-8", "ignore")).get("response", "")).strip().upper()
        except (OSError, ValueError):
            return "unavailable"
        if text.startswith("YES"):
            return "yes"
        if text.startswith("NO"):
            return "no"
        return "unavailable"

    def verify(self, annotated_frames: Sequence[np.ndarray], timeout: float = 3.5) -> Dict[str, str]:
        if not self.enabled or not annotated_frames:
            return {"verdict": "unavailable", "reason": "disabled"}
        try:
            collage = _make_collage(annotated_frames)
            ok, buf = cv2.imencode(".jpg", collage, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                return {"verdict": "unavailable", "reason": "encode_failed"}
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            prompt = (
                "This is a 4-frame chronological retail CCTV sequence (left-to-right, top-to-bottom). "
                "Classify the highlighted person's action into exactly one word: "
                "SHOPLIFTING (hiding a store item into pocket/jacket/bag), "
                "PLACING (putting an item back on the shelf), or "
                "NORMAL (browsing/walking/phone). Reply with one word only."
            )
            payload = json.dumps(
                {"model": self.model, "prompt": prompt, "images": [b64], "stream": False}
            ).encode("utf-8")
            req = urllib.request.Request(self.url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", "ignore"))
            text = str(data.get("response", "")).strip().upper()
            if "SHOPLIFT" in text:
                return {"verdict": "shoplifting", "reason": text[:80]}
            if "PLAC" in text:
                return {"verdict": "placing", "reason": text[:80]}
            if "NORMAL" in text:
                return {"verdict": "normal", "reason": text[:80]}
            return {"verdict": "unavailable", "reason": text[:80]}
        except Exception as exc:
            return {"verdict": "unavailable", "reason": str(exc)[:80]}
