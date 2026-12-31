"""The camera trial: ten products are hidden in front of a camera, and the panel counts for how many the staff has been told."""

from __future__ import annotations

import asyncio
import os
import tempfile
import types
from pathlib import Path
from unittest import mock

os.environ.setdefault("GHOST_DATA_DIR", tempfile.mkdtemp(prefix="ghost_test_"))

from fastapi.responses import JSONResponse

from camera_trial import CameraTrials
from pilot_store_features import run_pilot_preflight_diagnostics
from routers import health_router
from test_v26_every_theft import BOX, CAM, PICTURE, _detector


def _trials():
    return CameraTrials(Path(tempfile.mkdtemp(prefix="ghost_test_")) / "camera_trials.json")


def test_every_theft_alert_is_kept_with_the_moment_it_is_about():
    det = _detector()
    det.camera_trials = _trials()
    for at, level, kind in ((100.0, "suspect", "theft"), (104.0, "alarm", "theft"), (110.0, "alarm", "fall")):
        det._emit_alert(
            frame=PICTURE, bbox=BOX, confidence=0.9, reason="Deneme", track_id=1, camera_name=CAM, at=at, level=level, event_type=kind,
        )
    since = det.camera_trials.since
    assert since(CAM, 99.0) == [(100.0, "suspect"), (104.0, "alarm")] and since(CAM, 101.0) == [(104.0, "alarm")]
    assert not since(CAM, 105.0) and not since("Kamera 2", 0.0)


def test_the_result_is_kept_and_the_pre_check_asks_for_it():
    slot = types.SimpleNamespace(name=CAM, source="0", camera=types.SimpleNamespace(connected=True), last_view=None)
    det = types.SimpleNamespace(
        slots=[slot], stats={}, camera_trials=_trials(), get_camera_names=lambda: [CAM], clip_checks=types.SimpleNamespace(open=False),
    )
    config = {"telegram_bot_token": "123456:ABCDEF", "telegram_chat_id": "123456789"}

    def save(caught, camera=CAM):
        payload = health_router.CameraTrialPayload(camera_name=camera, caught=caught)
        return asyncio.run(health_router.api_camera_trial_save(payload, None))

    def checked():
        report = run_pilot_preflight_diagnostics(detector=det, config=config, check_network=False)
        check = next(c for c in report["checks"] if c["id"] == "camera_trial")
        return check["status"], check["detail"], report["ready"]

    with mock.patch.object(health_router.state, "detector", det), mock.patch.object(health_router.state, "audit", lambda *a, **k: None):
        assert checked() == ("warn", f"{CAM}: denenmedi", True)
        assert save(8) == {"ok": True, "enough": False} and checked() == ("fail", f"{CAM}: 8/10", False)
        assert save(9) == {"ok": True, "enough": True} and checked() == ("ok", f"{CAM}: 9/10", True)
        unknown = save(9, "Yok")
        assert isinstance(unknown, JSONResponse) and unknown.status_code == 400
        shown = asyncio.run(health_router.api_camera_trials())
        assert list(shown["results"]) == [CAM] and shown["results"][CAM]["caught"] == 9 and shown["wait"] == 35.0
        det.clip_checks.open = True  # the AI that watches the clips takes its time
        assert asyncio.run(health_router.api_camera_trials())["wait"] == 95.0
        det.camera_trials.noticed(CAM, 50.0, "alarm")
        assert asyncio.run(health_router.api_camera_trial_noticed(CAM, 40.0))["noticed"] == [(50.0, "alarm")]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print("PASS:", name)
