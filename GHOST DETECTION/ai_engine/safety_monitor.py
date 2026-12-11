"""Lightweight per-camera fire-candidate and after-hours motion monitoring."""

from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def valid_clock_time(value: str) -> bool:
    try:
        datetime.strptime(str(value), "%H:%M")
        return len(str(value)) == 5
    except ValueError:
        return False


def is_store_closed(now: datetime, opening_time: str, closing_time: str) -> bool:
    if not valid_clock_time(opening_time) or not valid_clock_time(closing_time):
        return False
    current = now.hour * 60 + now.minute
    opening = int(opening_time[:2]) * 60 + int(opening_time[3:])
    closing = int(closing_time[:2]) * 60 + int(closing_time[3:])
    if opening == closing:
        return False
    if opening < closing:
        return current < opening or current >= closing
    return current >= opening or current < closing


class SafetyEventMonitor:
    """Uses small-frame color/flicker and scene-difference heuristics, not an ML fire classifier."""

    def __init__(self) -> None:
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_fire_mask: Optional[np.ndarray] = None
        self._fire_history: Deque[bool] = deque(maxlen=6)
        self._last_fire_alert = 0.0
        self._last_motion_alert = 0.0

    @staticmethod
    def _scaled(frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        scale = min(1.0, 320.0 / max(1, h, w))
        if scale >= 1.0:
            return frame
        return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _excluded_mask(shape: Tuple[int, int], polygons: Sequence[Sequence[Sequence[float]]]) -> np.ndarray:
        mask = np.full(shape, 255, dtype=np.uint8)
        h, w = shape
        for polygon in polygons:
            if len(polygon) < 3:
                continue
            points = np.array([[int(float(p[0]) * w), int(float(p[1]) * h)] for p in polygon], dtype=np.int32)
            cv2.fillPoly(mask, [points], 0)
        return mask

    def update(
        self,
        frame: np.ndarray,
        *,
        timestamp: float,
        opening_time: str,
        closing_time: str,
        after_hours_enabled: bool,
        fire_detection_enabled: bool,
        excluded_polygons: Sequence[Sequence[Sequence[float]]] = (),
    ) -> List[str]:
        image = self._scaled(frame)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        active = self._excluded_mask(gray.shape, excluded_polygons)
        events: List[str] = []

        if self._prev_gray is not None:
            difference = cv2.absdiff(self._prev_gray, gray)
            moving_pixels = int(np.count_nonzero((difference > 18) & (active > 0)))
            if (
                after_hours_enabled
                and is_store_closed(datetime.fromtimestamp(timestamp), opening_time, closing_time)
                and moving_pixels > max(120, int(np.count_nonzero(active) * 0.006))
                and timestamp - self._last_motion_alert >= 180.0
            ):
                self._last_motion_alert = timestamp
                events.append("after_hours_motion")

        if fire_detection_enabled:
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            hue, saturation, value = cv2.split(hsv)
            fire_mask = (
                ((hue <= 35) | (hue >= 170))
                & (saturation >= 110)
                & (value >= 170)
                & (active > 0)
            ).astype(np.uint8)
        else:
            fire_mask = np.zeros(gray.shape, dtype=np.uint8)
        fire_pixels = int(np.count_nonzero(fire_mask))
        dynamic = False
        if self._prev_fire_mask is not None and fire_pixels >= max(18, int(fire_mask.size * 0.0004)):
            changed_mask = cv2.bitwise_xor(fire_mask, self._prev_fire_mask)
            fire_region = cv2.bitwise_or(fire_mask, self._prev_fire_mask)
            changed = cv2.countNonZero(cv2.bitwise_and(changed_mask, fire_region))
            dynamic = changed >= max(5, int(fire_pixels * 0.025))
        self._fire_history.append(bool(fire_detection_enabled and dynamic))
        if (
            fire_detection_enabled
            and fire_pixels >= max(18, int(fire_mask.size * 0.0004))
            and sum(self._fire_history) >= 4
            and timestamp - self._last_fire_alert >= 300.0
        ):
            self._last_fire_alert = timestamp
            events.append("possible_fire")

        self._prev_gray = gray
        self._prev_fire_mask = fire_mask
        return events
