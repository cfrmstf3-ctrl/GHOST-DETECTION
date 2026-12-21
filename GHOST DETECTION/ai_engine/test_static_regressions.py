"""Regressions for bugs found by static analysis (missing imports on rarely taken paths)."""

from __future__ import annotations

from pathlib import Path
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import app_storage
import pipeline_utils


def test_tamper_telegram_alert_does_not_crash_camera_loop(monkeypatch) -> None:
    """A camera sabotage alert with Telegram configured used to raise NameError (time) in the camera loop."""
    started = []
    monkeypatch.setattr(threading.Thread, "start", lambda self: started.append(self))
    app_storage.send_telegram_tamper_async("123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabc", "42", "Kasa", "Goruntu kesildi")
    assert len(started) == 1


def test_agnostic_nms_uses_numpy_path() -> None:
    """Agnostic NMS hit NameError (np) and silently fell back to the slow pure-Python loop."""
    boxes = [(0, 0, 10, 10), (1, 1, 11, 11), (50, 50, 60, 60)]
    kept = pipeline_utils.nms_boxes(boxes, [0.9, 0.8, 0.7], [0, 1, 0], iou_thr=0.5, agnostic=True)
    assert sorted(int(k) for k in kept) == [0, 2]
    assert pipeline_utils.np is np


def test_torso_signature_survives_opencv_errors() -> None:
    """cv2.error was not caught (the handler looked cv2 up in globals while it was imported locally)."""
    import incident_manager

    two_channel = np.zeros((80, 40, 2), dtype=np.uint8)  # cvtColor(BGR2HSV) raises cv2.error
    assert incident_manager.compute_torso_signature(two_channel) is None
    assert len(incident_manager.compute_torso_signature(np.full((80, 40, 3), 120, np.uint8)) or []) == 48


def test_active_learning_retrain_pilot_runs(tmp_path, monkeypatch, capsys) -> None:
    """`active_learning.py --retrain-pilot` imported a class that does not exist (StoreCalibrator)."""
    import json

    import active_learning

    monkeypatch.setenv("GHOST_DATA_DIR", str(tmp_path / "data"))
    labeled = tmp_path / "alerts" / "active_learning" / "labeled" / "normal"
    labeled.mkdir(parents=True)
    (labeled / "a1.json").write_text(json.dumps({"id": "a1", "camera_name": "Kasa"}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["active_learning.py", "--alerts-dir", str(tmp_path / "alerts"), "--retrain-pilot"])
    active_learning.main()
    assert "PILOT_KALIBRASYON_GUNCELLENDI" in capsys.readouterr().out
