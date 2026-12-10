"""On-demand local VLM verifier (e.g. Qwen2.5-VL-3B via Ollama) for candidate alerts.

Runs ONLY when YOLOv8 + ByteTrack already raised a candidate alert (never per-frame).
Gracefully returns 'unavailable' if Ollama/VLM is not running so live detection never blocks.

Env vars:
  GHOST_VLM_ENABLE=1
  GHOST_VLM_URL=http://127.0.0.1:11434/api/generate
  GHOST_VLM_MODEL=qwen2.5vl:3b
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
    picks = list(frames)[-4:]
    if not picks:
        return np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    tiles = [cv2.resize(f, (tile_w, tile_h), interpolation=cv2.INTER_AREA) for f in picks]
    while len(tiles) < cols * 2:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    top = np.hstack(tiles[:cols])
    bot = np.hstack(tiles[cols:cols * 2])
    return np.vstack([top, bot])


class LocalVLMVerifier:
    def __init__(self) -> None:
        self.enabled = os.environ.get("GHOST_VLM_ENABLE", "0") == "1"
        self.url = os.environ.get("GHOST_VLM_URL", "http://127.0.0.1:11434/api/generate")
        self.model = os.environ.get("GHOST_VLM_MODEL", "qwen2.5vl:3b")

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
