"""The camera trial at installation: somebody hides ten products in front of a camera, and the panel counts for how many of
them the staff has been told. Where a hand or a pocket cannot be seen no setting helps, only another place for the camera."""

from __future__ import annotations

import collections
import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Tuple

TRIES = 10
ENOUGH = 9
ANSWER_SEC = 35.0  # by then an alert is out: the hands have been looked at and the cloud AI has been asked


class CameraTrials:
    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()
        self._noticed: Dict[str, Deque[Tuple[float, str]]] = {}

    def noticed(self, camera: str, at: float, level: str) -> None:
        """The staff has been told about something that happened at `at` (clock time)."""
        with self._lock:
            self._noticed.setdefault(camera, collections.deque(maxlen=100)).append((at, level))

    def since(self, camera: str, start: float) -> List[Tuple[float, str]]:
        with self._lock:
            return [(at, level) for at, level in self._noticed.get(camera, ()) if at >= start]

    def results(self) -> Dict[str, Dict[str, Any]]:
        """The last trial of each camera."""
        try:
            saved = json.loads(self._path.read_text(encoding="utf-8"))
            return {str(cam): {"caught": int(r["caught"]), "day": str(r["day"]), "enough": r["caught"] >= ENOUGH} for cam, r in saved.items()}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return {}

    def save(self, camera: str, caught: int) -> None:
        with self._lock:
            results = self.results()
            results[camera] = {"caught": caught, "day": datetime.now().strftime("%d.%m.%Y")}
            new = self._path.with_suffix(".new")
            new.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
            os.replace(new, self._path)
