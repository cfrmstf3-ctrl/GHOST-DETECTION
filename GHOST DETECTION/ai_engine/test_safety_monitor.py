from __future__ import annotations

from datetime import datetime

import numpy as np

from alert_store import AlertStore
from safety_monitor import SafetyEventMonitor, is_store_closed, valid_clock_time


def test_store_closed_schedule_handles_overnight() -> None:
    assert valid_clock_time("09:00")
    assert not valid_clock_time("24:00")
    assert is_store_closed(datetime(2026, 1, 1, 22, 0), "09:00", "22:00")
    assert is_store_closed(datetime(2026, 1, 2, 8, 59), "09:00", "22:00")
    assert not is_store_closed(datetime(2026, 1, 2, 9, 0), "09:00", "22:00")
    assert is_store_closed(datetime(2026, 1, 2, 5, 59), "18:00", "06:00")
    assert not is_store_closed(datetime(2026, 1, 2, 6, 1), "18:00", "06:00")
    assert not is_store_closed(datetime(2026, 1, 2, 12, 0), "18:00", "06:00")
    assert is_store_closed(datetime(2026, 1, 2, 19, 0), "18:00", "06:00")


def test_after_hours_motion_only_alerts_during_closed_interval() -> None:
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    moved = frame.copy()
    moved[30:100, 40:130] = 255
    monitor = SafetyEventMonitor()
    now = datetime(2026, 1, 1, 22, 30).timestamp()
    monitor.update(
        frame,
        timestamp=now,
        opening_time="09:00",
        closing_time="22:00",
        after_hours_enabled=True,
        fire_detection_enabled=False,
    )
    events = monitor.update(
        moved,
        timestamp=now + 1,
        opening_time="09:00",
        closing_time="22:00",
        after_hours_enabled=True,
        fire_detection_enabled=False,
    )
    assert events == ["after_hours_motion"]

    daytime_monitor = SafetyEventMonitor()
    daytime = datetime(2026, 1, 1, 12, 0).timestamp()
    daytime_monitor.update(
        frame,
        timestamp=daytime,
        opening_time="09:00",
        closing_time="22:00",
        after_hours_enabled=True,
        fire_detection_enabled=False,
    )
    assert daytime_monitor.update(
        moved,
        timestamp=daytime + 1,
        opening_time="09:00",
        closing_time="22:00",
        after_hours_enabled=True,
        fire_detection_enabled=False,
    ) == []


def test_fire_candidate_needs_temporal_color_flicker() -> None:
    monitor = SafetyEventMonitor()
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    now = datetime(2026, 1, 1, 12, 0).timestamp()
    events = []
    for index in range(7):
        frame[:] = 0
        height = 28 if index % 2 else 42
        frame[70 : 70 + height, 130:160] = (0, 130, 255)
        events.extend(
            monitor.update(
                frame,
                timestamp=now + index,
                opening_time="09:00",
                closing_time="22:00",
                after_hours_enabled=False,
                fire_detection_enabled=True,
            )
        )
    assert events == ["possible_fire"]


def test_safety_alert_type_survives_database_reload() -> None:
    from pathlib import Path
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        store = AlertStore(Path(td))
        store.save_alert({
            "id": "fire001",
            "timestamp": "11.12.2026 12:00:00",
            "camera_name": "Kamera 1",
            "track_id": -1,
            "confidence": 0.0,
            "reason": "Olası yangın belirtisi",
            "alert_type": "possible_fire",
        })
        assert store.load_recent()[0]["alert_type"] == "possible_fire"
