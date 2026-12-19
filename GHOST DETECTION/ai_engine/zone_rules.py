"""Restricted-area, loitering and privacy-mask zones.

Adapted from TheftGuard `detection_rules.py`
(https://github.com/vahapogut/Theft-Detection, commit 0a51511), used under the MIT License:
Copyright (c) 2026 Abdulvahap Öğüt. Full licence text: THIRD_PARTY_NOTICES.txt.

Changed for Ghost Detection: normalized (0..1) polygons from ZoneMaskManager, the person's foot
point instead of the box centre, a grace period so that one missed detection does not restart the
dwell clock, and a per-zone cooldown so that a changed track id does not repeat an alert.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

RESTRICTED_MESSAGE = "Yasak bolgeye giris. Kontrol edin."
LOITERING_MESSAGE = "Bolgede uzun sure bekleme. Kontrol edin."
ZONE_EVENT_TYPES = ("restricted_area", "loitering")

INERTIA_FRAMES = 3          # analysed frames inside before anything counts
MISS_GRACE_SEC = 2.0        # a person may go undetected this long without leaving the zone
TRACK_COOLDOWN_SEC = 120.0  # same person, same zone
ZONE_COOLDOWN_SEC = 20.0    # same zone, any person
STATE_TTL_SEC = 300.0
WRIST_MIN_CONF = 0.35
LEFT_WRIST, RIGHT_WRIST = 9, 10

Polygon = Sequence[Sequence[float]]


def to_pixels(poly: Polygon, fw: int, fh: int) -> Optional[np.ndarray]:
    """Normalized polygon -> int32 pixels, or None when it cannot enclose anything."""
    try:
        pts = np.asarray(poly, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2 or not np.isfinite(pts).all():
        return None
    return np.rint(np.clip(pts, 0.0, 1.0) * (fw - 1, fh - 1)).astype(np.int32)


def apply_privacy_masks(frame: np.ndarray, polygons: Sequence[Polygon]) -> np.ndarray:
    """Black out every polygon in place and return the frame."""
    h, w = frame.shape[:2]
    for poly in polygons:
        pts = to_pixels(poly, w, h)
        if pts is not None:
            # One call per polygon: a joint call would re-expose overlaps (even/odd rule).
            cv2.fillPoly(frame, [pts], (0, 0, 0))
    return frame


@dataclass
class _State:
    inside_since: Optional[float] = None
    last_inside: float = 0.0
    frames: int = 0
    last_trigger: float = float("-inf")
    last_seen: float = 0.0


class ZoneRuleTracker:
    """Dwell and entry rules per (camera, person, zone). Safe to share between threads."""

    def __init__(self) -> None:
        self._states: Dict[Tuple[str, int, str], _State] = {}
        self._zone_last: Dict[Tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._states.clear()
            self._zone_last.clear()

    @staticmethod
    def _inside(poly: np.ndarray, x: float, y: float) -> bool:
        return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0

    @classmethod
    def _wrist_inside(cls, poly: np.ndarray, kps: Any, confs: Any) -> bool:
        if kps is None or len(kps) <= RIGHT_WRIST:
            return False
        for i in (LEFT_WRIST, RIGHT_WRIST):
            x, y = float(kps[i][0]), float(kps[i][1])
            if (x <= 0 and y <= 0) or (confs is not None and float(confs[i]) < WRIST_MIN_CONF):
                continue
            if cls._inside(poly, x, y):
                return True
        return False

    def update(
        self,
        camera: str,
        zones: Dict[str, List[Polygon]],
        people: Sequence[Tuple[int, Sequence[float], Any, Any]],
        size: Tuple[int, int],
        now: float,
        loiter_seconds: float,
    ) -> List[Dict[str, Any]]:
        """One analysed frame. `people` holds (track_id, xyxy, keypoints, confidences); `size` is (w, h)."""
        fw, fh = size
        events: List[Dict[str, Any]] = []
        with self._lock:
            if len(self._states) > 200:
                self._states = {k: s for k, s in self._states.items() if now - s.last_seen < STATE_TTL_SEC}
            for kind, etype, msg in (
                ("restricted", "restricted_area", RESTRICTED_MESSAGE),
                ("loitering", "loitering", LOITERING_MESSAGE),
            ):
                for n, raw in enumerate(zones.get(kind) or []):
                    poly = to_pixels(raw, fw, fh)
                    if poly is None:
                        continue
                    zone_id = f"{kind}:{n}"
                    for tid, box, kps, confs in people:
                        st = self._states.setdefault((camera, int(tid), zone_id), _State())
                        st.last_seen = now
                        # Feet, kept just inside the picture when the person is cut off below.
                        fx, fy = 0.5 * (box[0] + box[2]), min(float(box[3]), fh - 1.0)
                        inside = self._inside(poly, fx, fy)
                        if not inside and kind == "restricted":
                            inside = self._wrist_inside(poly, kps, confs)
                        if st.inside_since is not None and now - st.last_inside > MISS_GRACE_SEC:
                            st.inside_since, st.frames = None, 0
                        if not inside:
                            continue
                        if st.inside_since is None:
                            st.inside_since = now
                        st.last_inside = now
                        st.frames += 1
                        if st.frames < INERTIA_FRAMES:
                            continue
                        if kind == "loitering" and now - st.inside_since < loiter_seconds:
                            continue
                        if now - st.last_trigger < TRACK_COOLDOWN_SEC:
                            continue
                        if now - self._zone_last.get((camera, zone_id), float("-inf")) < ZONE_COOLDOWN_SEC:
                            continue
                        st.last_trigger = self._zone_last[(camera, zone_id)] = now
                        events.append({
                            "event_type": etype, "reason": msg, "track_id": int(tid),
                            "bbox": tuple(int(v) for v in box[:4]), "dwell_sec": round(now - st.inside_since, 1),
                        })
        return events
