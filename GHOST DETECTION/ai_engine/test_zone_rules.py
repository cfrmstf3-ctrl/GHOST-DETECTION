"""Zone rules, privacy masks and the e-mail notifier. Run: python test_zone_rules.py"""

from __future__ import annotations

import json
import os
import smtplib
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("GHOST_DATA_DIR", tempfile.mkdtemp(prefix="ghost_zone_test_"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import app_storage
from app_storage import ConfigStore, send_email_alert_async, send_test_email
from camera_adapter import LegacyCameraAdapter
from decision_engine import ZoneMaskManager
from zone_rules import ZoneRuleTracker, apply_privacy_masks

LEFT = [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]
SIZE = (640, 480)
IN, OUT = (100, 100, 200, 400), (400, 100, 500, 400)


def run(kind, steps, tid=1, loiter=10.0, tracker=None, kps=None, confs=None):
    tr = tracker or ZoneRuleTracker()
    ev = []
    for t, box in steps:
        people = [] if box is None else [(tid, box, kps, confs)]
        ev += tr.update("K1", {kind: [LEFT]}, people, SIZE, t, loiter)
    return ev


def test_restricted():
    assert run("restricted", [(0.0, IN), (0.2, IN)]) == [], "two frames are not enough"
    ev = run("restricted", [(i * 0.2, IN) for i in range(200)])
    assert len(ev) == 1 and ev[0]["event_type"] == "restricted_area", "one alert per stay"
    assert run("restricted", [(i * 0.2, OUT) for i in range(20)]) == []
    kps = np.zeros((17, 2))
    kps[9] = (100, 200)
    reach = [(i * 0.2, OUT) for i in range(5)]
    assert len(run("restricted", reach, kps=kps, confs=np.full(17, 0.9))) == 1, "a hand inside counts"
    assert run("restricted", reach, kps=kps, confs=np.full(17, 0.1)) == [], "an unsure hand does not"
    tr = ZoneRuleTracker()
    first = run("restricted", [(i * 0.2, IN) for i in range(5)], tid=1, tracker=tr)
    again = run("restricted", [(1 + i * 0.2, IN) for i in range(5)], tid=2, tracker=tr)
    assert len(first) == 1 and again == [], "a new track id must not repeat the alert"


def test_loitering():
    assert run("loitering", [(i * 0.5, IN) for i in range(19)]) == []
    assert len(run("loitering", [(i * 0.5, IN) for i in range(40)])) == 1
    gap = [(i * 0.5, None if 10 <= i < 13 else IN) for i in range(22)]
    assert len(run("loitering", gap)) == 1, "a short detection gap must not restart the clock"
    left = [(i * 0.5, OUT if 10 <= i < 18 else IN) for i in range(30)]
    assert run("loitering", left) == [], "walking out restarts the clock"


def test_privacy_and_storage():
    f = np.full((480, 640, 3), 200, np.uint8)
    overlap = [[0.25, 0.0], [0.75, 0.0], [0.75, 1.0], [0.25, 1.0]]
    apply_privacy_masks(f, [LEFT, overlap, [[0.1, 0.1]]])
    assert f[:, :470].max() == 0 and f[:, 490:].min() == 200
    zm = ZoneMaskManager(Path(tempfile.mkdtemp()) / "zones.json")
    zm.set_zone("K1", "privacy", [LEFT], append=True)
    zm.set_zone("K1", "privacy", [overlap], append=True)
    assert len(ZoneMaskManager(zm.path).privacy_polygons("K1")) == 2
    cam = LegacyCameraAdapter("0", frame_filter=lambda x: apply_privacy_masks(x, zm.privacy_polygons("K1")))
    assert cam._prepare_frame(np.full((480, 640), 200, np.uint8))[:, :470].max() == 0
    zm.set_zone("K1", "privacy", [])
    assert zm.privacy_polygons("K1") == [] and zm.privacy_polygons("yok") == []


def test_engine_wiring():
    import detector as D

    hits = []
    det = D.ShopliftingDetector(D.DetectorConfig(alerts_dir=tempfile.mkdtemp(), loiter_seconds=5.0), on_alert=hits.append)
    det._active_camera_name = "K1"
    det.zone_manager.set_zone("K1", "restricted", [LEFT])
    det._frame_people = (np.array([7]), np.array([IN], float), None, None)
    for i in range(6):
        det._check_zone_rules(np.zeros((480, 640, 3), np.uint8), 100 + i * 0.2)
    assert [h["event_type"] for h in hits] == ["restricted_area"], hits
    labelled = []
    det.active_learner.record_operator_label = lambda *a, **k: labelled.append(a)
    det.record_alert_feedback(hits[0]["id"], "confirmed")
    assert labelled == [], "zone alerts must stay out of the theft training data"
    det.stop()


def test_email():
    store = ConfigStore(Path(tempfile.mkdtemp()))
    store.merge_partial({"email_sender": "a@gmail.com", "email_password": "abcd efgh", "email_receiver": "b@x.com, c@x.com"})
    raw = store.path.read_text("utf-8")
    assert "abcd efgh" not in raw and "email_password_dpapi" in json.loads(raw)
    cfg = store.load()
    pub = ConfigStore.public_view(cfg)
    assert cfg["email_password"] == "abcd efgh" and "email_password" not in pub and pub["email_configured"]

    sent = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=0):
            sent.append((host, port))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def starttls(self, context):
            sent.append("tls")

        def login(self, user, pw):
            if pw == "wrong":
                raise smtplib.SMTPAuthenticationError(535, b"no")
            sent.append((user, pw))

        def send_message(self, m):
            sent.append(m)

    real, smtplib.SMTP = smtplib.SMTP, FakeSMTP
    try:
        assert send_test_email(cfg) == ""
        assert sent[:3] == [("smtp.gmail.com", 587), "tls", ("a@gmail.com", "abcdefgh")]
        assert sent[3]["To"] == "b@x.com, c@x.com"
        assert "uygulama sifresi" in send_test_email({**cfg, "email_password": "wrong"})
        assert "SMTP sunucusu" in send_test_email({**cfg, "email_sender": "a@magaza.example"})
        assert send_test_email({}) != ""
        sent.clear()
        send_email_alert_async("a@gmail.com", "p", "b@x.com", "", 587, {"camera_name": "K1\nBcc: z@z.com", "reason": "r"})
        for _ in range(50):
            if len(sent) == 4:
                break
            time.sleep(0.05)
        assert len(sent) == 4 and sent[3]["Bcc"] is None
    finally:
        smtplib.SMTP = real
    assert app_storage._SMTP_BY_DOMAIN["gmail.com"] == "smtp.gmail.com"


def test_live_settings_migration():
    store = ConfigStore(Path(tempfile.mkdtemp()))
    old = {"config_schema_version": 3, "mode": "custom", "model_path": "shoplifting_model.pt", "imgsz": 320, "tta_mode": "candidate",
           "denoise": True, "adaptive_threshold": True, "sensitivity": 0.78, "camera_name": "Kasa", "source": "1"}
    store.path.write_text(json.dumps(old), encoding="utf-8")
    c = store.load()
    assert (c["mode"], c["model_path"], c["imgsz"], c["tta_mode"], c["denoise"]) == ("pose", "yolo26n-pose.pt", 448, "off", False)
    assert (c["sensitivity"], c["camera_name"], c["source"]) == (0.78, "Kasa", "1"), "the user's own choices stay"
    store.merge_partial({"mode": "custom", "model_path": "shoplifting_model.pt"})
    assert store.load()["mode"] == "custom", "a deliberate choice after the migration is kept"
    store.path.write_text(json.dumps({"mode": "pose", "imgsz": 256, "config_schema_version": 3}), encoding="utf-8")
    assert store.load()["imgsz"] == 256, "settings already on the pose path are untouched"


def test_crowd_scan_leaves_time_for_analysis():
    from types import SimpleNamespace as NS

    from detector import CameraSlot, ShopliftingDetector

    class SlowModel:
        input_h = input_w = 64
        calls = 0

    class Boxes(list):
        xyxy = NS(cpu=lambda: NS(numpy=lambda: np.array([[5.0, 5, 20, 40]])))

    SlowModel.predict = lambda self, *a, **k: (setattr(SlowModel, "calls", SlowModel.calls + 1), time.sleep(0.1), [NS(boxes=Boxes([1]))])[2]
    slot = CameraSlot(source="0", name="K", camera=None, preprocessor=None)
    fake = NS(slots=[slot], _crowd_model_for=lambda h, w: SlowModel(), _logger=None)
    img = np.zeros((64, 64, 3), np.uint8)
    t0 = time.time()
    while time.time() - t0 < 2.0:
        ShopliftingDetector._crowd_scan(fake, slot, img, img, None, time.time())
        time.sleep(0.005)
    assert 3 <= SlowModel.calls <= 5, f"{SlowModel.calls} scans of 0.1 s in 2 s: must stay near 20%"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name, flush=True)
    os._exit(0)
