"""Ghost Detection Pro v2.3.0 Platform, Security, RBAC, License, Backup, Update & Video Lab Tests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent
APP_ROOT = ENGINE_DIR.parent
sys.path.insert(0, str(ENGINE_DIR))

from alert_store import AlertStore
from app_storage import APP_VERSION as STORAGE_VERSION, ConfigStore, load_or_create_api_token
from auth_rbac import DEFAULT_ADMIN_USER, DEFAULT_STAFF_USER, RBACAuditManager, read_initial_credentials
from backup_restore import BackupRestoreManager
from calibration_advisor import CalibrationAdvisor
from fleet_manager import MultiStoreFleetManager
from health_monitor import MissedEventStore, build_service_health, build_store_camera_performance_report, run_step_by_step_diagnostics
from license_manager import LicenseLedger, generate_signed_license_key, verify_signed_license_key
from store_calibrator import StoreAutoCalibrator
from update_manager import UpdateRollbackManager
from version import APP_VERSION
from video_lab import VideoLabManager
import vendor_signing


def _use_ephemeral_vendor_key() -> None:
    """Tests sign with a throwaway Ed25519 pair; the real vendor key never leaves the vendor PC."""
    import base64
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.generate()
    os.environ["GHOST_VENDOR_PRIVATE_KEY"] = base64.b64encode(key.private_bytes_raw()).decode("ascii")
    vendor_signing.VENDOR_PUBLIC_KEY_B64 = base64.b64encode(key.public_key().public_bytes_raw()).decode("ascii")


def test_single_source_version_consistency() -> None:
    ver_file = (APP_ROOT / "VERSION").read_text(encoding="utf-8").strip()
    assert ver_file == APP_VERSION == STORAGE_VERSION == "2.7.0"

    iss = (APP_ROOT / "installer" / "GhostDetection.iss").read_text(encoding="utf-8")
    assert f'#define MyAppVersion "{APP_VERSION}"' in iss
    print(f"TEST_VERSION_CONSISTENCY_OK: {APP_VERSION}")


def test_installer_ships_every_runtime_module() -> None:
    """Every local module reachable from server.py at import time must be in the Inno Setup file list."""
    import ast

    iss = (APP_ROOT / "installer" / "GhostDetection.iss").read_text(encoding="utf-8")
    shipped = set(re.findall(r"ai_engine\\([A-Za-z0-9_]+)\.py", iss))
    local = {p.stem for p in ENGINE_DIR.glob("*.py")}
    seen, todo = set(), ["server"]
    while todo:
        mod = todo.pop()
        path = ENGINE_DIR / f"{mod}.py"
        if mod in seen or not path.is_file():
            continue
        seen.add(mod)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        # Only module-level imports: lazy imports inside functions belong to optional tooling paths.
        for node in tree.body:
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module.split(".")[0]]
            todo.extend(n for n in names if n in local and n not in seen)
    missing = sorted(seen - shipped)
    assert not missing, f"Installer is missing runtime modules: {missing}"
    print("TEST_INSTALLER_MODULES_OK")


def _file_version(path: Path) -> tuple:
    import ctypes

    windows = ctypes.windll.version
    data = ctypes.create_string_buffer(windows.GetFileVersionInfoSizeW(str(path), None))
    assert windows.GetFileVersionInfoW(str(path), 0, len(data), data)
    found, length = ctypes.c_void_p(), ctypes.c_uint()
    assert windows.VerQueryValueW(data, "\\", ctypes.byref(found), ctypes.byref(length))
    high, low = struct.unpack_from("<II", ctypes.string_at(found.value, length.value), 8)
    return high >> 16, high & 0xFFFF, low >> 16, low & 0xFFFF


def test_installer_brings_microsofts_runtime() -> None:
    """A new Windows has no msvcp140.dll. Without it neither the service nor Python's parts nor the AI for the clips start."""
    iss = (APP_ROOT / "installer" / "GhostDetection.iss").read_text(encoding="utf-8")
    (brought,) = re.findall(r'^Source: "\.\.\\vc_redist\.x64\.exe".*$', iss, re.M)
    assert "Check: NeedsRuntime" in brought and "skipifsourcedoesntexist" not in brought, brought
    steps = [line for line in iss[iss.index("[Run]"):iss.index("[UninstallRun]")].splitlines() if line.startswith("Filename:")]
    assert "vc_redist.x64.exe" in steps[0] and "Check: NeedsRuntime" in steps[0], "it has to be there before the service starts"
    assert "/quiet" in steps[0] and "/norestart" in steps[0] and "AfterInstall: TellIfRuntimeIsMissing" in steps[0], steps[0]
    for name in ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        assert f"RuntimeFileIsOld('{name}')" in iss, name

    package = APP_ROOT / "vc_redist.x64.exe"  # not in the repository, like all programs
    if package.is_file() and os.name == "nt":
        for program in (APP_ROOT / "ghost_detection_cpp" / "build").glob("*.exe"):
            head = program.read_bytes()[:4096]
            compiler = tuple(head[struct.unpack_from("<I", head, 0x3C)[0] + 26:][:2])
            assert compiler <= _file_version(package)[:2], f"{program.name} was built with {compiler}, newer than {package.name}"
    print("TEST_INSTALLER_RUNTIME_OK")


def test_rbac_auth_and_audit_log() -> None:
    with tempfile.TemporaryDirectory() as td:
        mgr = RBACAuditManager(Path(td))
        creds = read_initial_credentials(Path(td))
        assert creds is not None and len(creds[DEFAULT_ADMIN_USER]) >= 10
        # No hard-coded default password is accepted
        assert mgr.authenticate(DEFAULT_ADMIN_USER, "Sm107138uu") is None
        assert mgr.authenticate(DEFAULT_ADMIN_USER, "wrong_pass") is None
        admin_s = mgr.authenticate(DEFAULT_ADMIN_USER, creds[DEFAULT_ADMIN_USER])
        assert admin_s is not None and admin_s["role"] == "admin"
        assert admin_s["must_change_password"] is True
        assert mgr.verify_session(admin_s["token"])["username"] == "admin"

        # Forced first-login password change; weak passwords rejected
        assert mgr.change_password(DEFAULT_ADMIN_USER, creds[DEFAULT_ADMIN_USER], "short")["ok"] is False
        assert mgr.change_password(DEFAULT_ADMIN_USER, creds[DEFAULT_ADMIN_USER], "NewAdminPass#2026")["ok"] is True
        assert mgr.verify_session(admin_s["token"])["must_change_password"] is False
        assert DEFAULT_ADMIN_USER not in (read_initial_credentials(Path(td)) or {})

        staff_s = mgr.authenticate(DEFAULT_STAFF_USER, creds[DEFAULT_STAFF_USER])
        assert staff_s is not None and staff_s["role"] == "staff"
        assert mgr.has_permission("admin", "license_manage") is True
        assert mgr.has_permission("staff", "license_manage") is False
        assert mgr.has_permission("staff", "alert_feedback") is True

        up = mgr.upsert_user("guvenlik1", "Mehmet K.", "staff", password="StrongPass1", actor="admin")
        assert up["ok"] is True
        assert mgr.authenticate("guvenlik1", "StrongPass1") is not None

        # Brute-force lockout: 5 failures lock the account, even the right password is refused
        for _ in range(5):
            assert mgr.authenticate("guvenlik1", "Wrong-Guess-1", client_ip="203.0.113.7") is None
        assert mgr.lockout_remaining("guvenlik1", "203.0.113.7") > 0
        assert mgr.authenticate("guvenlik1", "StrongPass1", client_ip="203.0.113.7") is None

        audit = mgr.list_audit(limit=20)
        actions = [e["action"] for e in audit]
        assert "auth.login_failed" in actions
        assert "auth.login" in actions
        assert "user.upsert" in actions
    print("TEST_RBAC_AND_AUDIT_OK")


def test_mobile_pair_code_single_use_and_media_tickets() -> None:
    import system_setup
    from system_setup import PairedDeviceManager

    with tempfile.TemporaryDirectory() as td:
        mgr = PairedDeviceManager(Path(td))
        code = mgr.get_pair_info()["pair_code"]
        dev = mgr.pair_device(code, "Tel 1", "10.0.0.5")
        assert dev is not None
        # Leaked/old QR link cannot enrol a second phone
        assert mgr.pair_device(code, "Saldirgan", "203.0.113.9") is None
        assert all("token" not in d for d in mgr.get_pair_info()["devices"])

        # Expired code is refused and rotated
        code2 = mgr.get_pair_info()["pair_code"]
        mgr._state["pair_code_ts"] -= system_setup.PAIR_CODE_TTL_SEC + 5
        assert mgr.pair_device(code2, "Gec", "10.0.0.6") is None
        assert mgr.get_pair_info()["pair_code"] != code2

        # Short-lived, device-scoped media tickets
        t = mgr.issue_media_ticket(dev["token"])
        assert t is not None and dev["token"] not in t["ticket"]
        assert mgr.verify_media_ticket(t["ticket"])["id"] == dev["id"]
        dev_id, exp, sig = t["ticket"].split(".")
        assert mgr.verify_media_ticket(f"{dev_id}.{int(exp) + 999}.{sig}") is None
        assert mgr.verify_media_ticket(f"{dev_id}.{int(time.time()) - 1}.{sig}") is None
        assert mgr.issue_media_ticket("bogus") is None
        mgr.remove_device(dev["id"])
        assert mgr.verify_media_ticket(t["ticket"]) is None
    print("TEST_MOBILE_PAIRING_AND_TICKETS_OK")


def test_camera_autoconnect_finds_nvr_channels_with_credentials() -> None:
    from camera_autoconnect import find_all_cameras, merge_into_config

    live = {
        "rtsp://admin:Kamera%2123@192.168.1.50:554/Streaming/Channels/102",
        "rtsp://admin:Kamera%2123@192.168.1.50:554/Streaming/Channels/202",
        "rtsp://admin:Kamera%2123@192.168.1.50:554/Streaming/Channels/401",
        "rtsp://192.168.1.60:554/stream2",
    }
    calls = []

    def fake_probe(url: str, timeout: float) -> dict:
        calls.append(url)
        return {"ok": url in live, "preview_jpeg_base64": ""}

    devices = [
        {"ip": "192.168.1.50", "port": 554, "brand": "Generic ONVIF/RTSP"},  # brand unknown -> tries patterns
        {"ip": "192.168.1.60", "port": 554, "brand": "Generic ONVIF/RTSP"},  # no-auth single camera
        {"ip": "192.168.1.70", "port": 554, "brand": "Dahua"},               # wrong password -> unreachable
    ]
    res = find_all_cameras(
        "admin", "Kamera!23", max_channels=4, include_local=False, probe=fake_probe, network_devices=devices, prefer_main=False
    )
    srcs = [c["source"] for c in res["cameras"]]
    assert srcs[:3] == [
        "rtsp://admin:Kamera%2123@192.168.1.50:554/Streaming/Channels/102",
        "rtsp://admin:Kamera%2123@192.168.1.50:554/Streaming/Channels/202",
        "rtsp://admin:Kamera%2123@192.168.1.50:554/Streaming/Channels/401",  # sub failed -> main stream
    ]
    assert "rtsp://192.168.1.60:554/stream2" in srcs
    assert [u["ip"] for u in res["unreachable"]] == ["192.168.1.70"]
    # Never guesses passwords: only the operator-supplied credentials appear in probed URLs
    assert all("@" not in u or "admin:Kamera%2123@" in u for u in calls)

    cfg, added = merge_into_config({"source": "0", "camera_name": "Kamera 1", "extra_cameras": ""}, res["cameras"])
    assert added == 4 and cfg["source"].endswith("/Streaming/Channels/102") and cfg["extra_cameras"].count("\n") == 2
    # Default (prefer_main=True): full-resolution main stream first for zoom/pose crops
    res_main = find_all_cameras(
        "admin", "Kamera!23", max_channels=2, include_local=False,
        probe=lambda u, t: {"ok": "/Streaming/Channels/" in u and u.endswith("01")}, network_devices=devices[:1],
    )
    assert [c["source"][-3:] for c in res_main["cameras"]] == ["101", "201"]
    print("TEST_CAMERA_AUTOCONNECT_OK")


def test_zone_zoom_finds_distant_person_and_maps_coordinates() -> None:
    from fast_backend import NativeResult, _BoxesResult, _KeypointsResult
    from zone_zoom import zone_zoom_pass, zoom_rect_for_zone

    raw = np.zeros((1080, 1920, 3), np.uint8)
    work_shape = (540, 960)  # work frame is half size
    # Full-frame pass found one person far from the shelf, missed the small one at the shelf.
    main = NativeResult(
        _BoxesResult(np.array([[10, 10, 60, 160]], np.float32), np.array([0.9], np.float32), np.array([0], np.float32)),
        {0: "person"}, work_shape,
        keypoints=_KeypointsResult(np.zeros((1, 17, 2), np.float32), np.full((1, 17), 0.6, np.float32)),
    )
    zone = [0.60, 0.40, 0.80, 0.60]  # normalized shelf rect
    rect = zoom_rect_for_zone(zone, 1920, 1080)
    assert rect is not None and rect[0] < 0.60 * 1920 and rect[2] > 0.80 * 1920  # padded
    calls = []

    def fake_predict(crop):
        calls.append(crop.shape)
        kxy = np.tile(np.array([[50.0, 60.0]], np.float32), (17, 1))[None]
        return [NativeResult(
            _BoxesResult(np.array([[40, 30, 80, 150]], np.float32), np.array([0.7], np.float32), np.array([0], np.float32)),
            {0: "person"}, crop.shape[:2],
            keypoints=_KeypointsResult(kxy, np.full((1, 17), 0.8, np.float32)),
        )]

    merged, ran = zone_zoom_pass(fake_predict, raw, work_shape, main, [zone])
    assert ran == 1 and calls[0][:2] == (rect[3] - rect[1], rect[2] - rect[0])  # crop taken from full-res raw
    boxes = merged.boxes.xyxy.cpu().numpy()
    assert len(boxes) == 2  # distant shopper added
    assert np.allclose(boxes[1], [(40 + rect[0]) / 2, (30 + rect[1]) / 2, (80 + rect[0]) / 2, (150 + rect[1]) / 2])
    assert np.allclose(merged.keypoints.xy.cpu().numpy()[1][0], [(50 + rect[0]) / 2, (60 + rect[1]) / 2])

    # Same person seen in both passes is not duplicated; better keypoints win.
    main2 = NativeResult(
        _BoxesResult(boxes[1:2].copy(), np.array([0.5], np.float32), np.array([0], np.float32)),
        {0: "person"}, work_shape,
        keypoints=_KeypointsResult(np.zeros((1, 17, 2), np.float32), np.full((1, 17), 0.3, np.float32)),
    )
    merged2, _ = zone_zoom_pass(fake_predict, raw, work_shape, main2, [zone])
    assert len(merged2.boxes) == 1 and float(merged2.keypoints.conf.cpu().numpy()[0].mean()) > 0.7
    # A shelf zone covering most of the frame gives no zoom benefit -> skipped.
    assert zoom_rect_for_zone([0.0, 0.0, 0.95, 0.95], 1920, 1080) is None
    print("TEST_ZONE_ZOOM_OK")


def test_auto_calibration_is_bounded_and_respects_missed_thefts() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cal = StoreAutoCalibrator(root / "config", root / "alerts")
        advisor = CalibrationAdvisor(cal, root / "config")
        # 20 alerts on "Reyon 1", 85% false alarms -> proposal wants a big tightening
        for k in range(20):
            cal.record_verdict(f"a{k}", "false_alarm" if k < 17 else "confirmed", alert_record={"camera_name": "Reyon 1", "confidence": 70})
        for k in range(20):
            cal.record_verdict(f"b{k}", "false_alarm" if k < 17 else "confirmed", alert_record={"camera_name": "Kasa", "confidence": 70})
        t0 = 1_800_000_000.0
        r1 = advisor.auto_apply({"Kasa": 3}, now_ts=t0)
        assert r1["applied"] is True
        assert r1["cameras"]["Reyon 1"]["threshold_offset"] == 0.03      # one bounded step, not the full jump
        assert r1["cameras"]["Kasa"]["threshold_offset"] <= 0.0           # missed thefts: never tightened
        assert advisor.auto_apply({}, now_ts=t0 + 3600)["applied"] is False  # at most once per day
        for day in range(1, 10):
            advisor.auto_apply({}, now_ts=t0 + day * 86400 + 1)
        assert cal.get_threshold_offset("Reyon 1") <= CalibrationAdvisor.AUTO_MAX_TIGHTEN  # hard ceiling
        assert advisor.rollback(actor="admin")["ok"] is True             # every automatic step is reversible
    print("TEST_AUTO_CALIBRATION_OK")


def test_exit_without_checkout_rule() -> None:
    from decision_engine import ZoneMaskManager
    from exit_trajectory import ExitWithoutCheckoutRule

    def walk(rule, tid, steps):
        fired = None
        for t, shelf, till, exit_, ev in steps:
            r = rule.update("Kamera 1", tid, t, at_shelf=shelf, in_cashier=till, in_exit=exit_, evidence=ev)
            fired = fired or r
        return fired

    rule = ExitWithoutCheckoutRule(evidence_threshold=0.5, min_shelf_dwell_sec=1.0)
    # 1) Took something (video model 0.7 while at shelf), skipped the till, walked to the exit -> alert once
    thief = [(0.0, True, False, False, 0.1), (1.5, True, False, False, 0.7), (4.0, False, False, False, 0.2), (9.0, False, False, True, 0.1)]
    hit = walk(rule, 1, thief)
    assert hit is not None and hit["evidence"] == 0.7
    assert rule.update("Kamera 1", 1, 9.5, at_shelf=False, in_cashier=False, in_exit=True, evidence=0.1) is None  # only once
    # 2) Same, but paid at the till first -> no alert
    payer = [(0.0, True, False, False, 0.1), (1.5, True, False, False, 0.7), (5.0, False, True, False, 0.0), (9.0, False, False, True, 0.0)]
    assert walk(rule, 2, payer) is None
    # 3) Browsed the shelf, nothing suspicious, left -> no alert (empty-handed customers are not flagged)
    browser = [(0.0, True, False, False, 0.1), (2.0, True, False, False, 0.2), (8.0, False, False, True, 0.1)]
    assert walk(rule, 3, browser) is None
    # 4) Walked past the shelf for 0.3 s only -> not an engagement
    passer = [(0.0, True, False, False, 0.9), (0.3, False, False, False, 0.9), (5.0, False, False, True, 0.9)]
    assert walk(rule, 4, passer) is None
    # 5) Shelf dwell triggers the video model periodically (rate-limited), regardless of first-stage cues
    r2 = ExitWithoutCheckoutRule(temporal_trigger_every_sec=3.0)
    r2.update("Kamera 1", 7, 0.0, at_shelf=True, in_cashier=False, in_exit=False, evidence=0.0)
    assert r2.wants_temporal("Kamera 1", 7, 0.5) is False   # not long enough yet
    r2.update("Kamera 1", 7, 1.2, at_shelf=True, in_cashier=False, in_exit=False, evidence=0.0)
    assert r2.wants_temporal("Kamera 1", 7, 1.2) is True
    assert r2.wants_temporal("Kamera 1", 7, 2.0) is False   # rate limit
    r2.update("Kamera 1", 7, 4.5, at_shelf=True, in_cashier=False, in_exit=False, evidence=0.0)
    assert r2.wants_temporal("Kamera 1", 7, 4.5) is True

    with tempfile.TemporaryDirectory() as td:
        zm = ZoneMaskManager(path=Path(td) / "zones.json")
        zm.set_zone("Kamera 1", "cikis", [[[0.8, 0.0], [1.0, 0.0], [1.0, 1.0], [0.8, 1.0]]])
        assert len(zm.get_exit_polygons("Kamera 1", 100, 100)) == 1
        assert ZoneMaskManager(path=Path(td) / "zones.json").get_exit_polygons("Kamera 1", 100, 100)  # persisted
    print("TEST_EXIT_RULE_OK")


def test_alert_levels_alarm_vs_panel_only_suspect() -> None:
    from types import SimpleNamespace
    from alert_decision import alert_level
    from server_state import ServerRuntimeState

    def lvl(trigger, features):
        return alert_level(trigger, features, 0.60)  # medium sensitivity

    assert lvl("exit_without_checkout", {}) == "alarm"
    assert lvl("bag_rule+temporal", {"t_shop": 0.95}) == "suspect"                       # one high score: panel only
    assert lvl("visual_sustained", {"t_mean": 0.75, "t_checks": 3}) == "alarm"            # video model stayed high
    assert lvl("visual_sustained+temporal", {"t_mean": 0.65, "t_checks": 3}) == "suspect"
    assert lvl("visual_hit", {"t_shop": 0.9, "s_peak": 0.9}) == "suspect"                 # old computer without a video model

    pushed = []
    st = ServerRuntimeState()
    st.firebase_bridge = SimpleNamespace(configured=True, send_alert_async=lambda **kw: pushed.append(kw["alert"]["id"]))
    st.device_mgr = SimpleNamespace(get_all_fcm_tokens=lambda: ["tok"])
    st.broadcast_alert_sync({"id": "s1", "level": "suspect"})
    st.broadcast_alert_sync({"id": "a1", "level": "alarm"})
    st.broadcast_alert_sync({"id": "old"})                                                # pre-level events still push
    assert pushed == ["a1", "old"]

    with tempfile.TemporaryDirectory() as td:
        store = AlertStore(Path(td))
        store.save_alert({"id": "s1", "timestamp": "t", "camera_name": "K", "track_id": 1, "confidence": 70, "reason": "r", "level": "suspect"})
        store.save_alert({"id": "a1", "timestamp": "t", "camera_name": "K", "track_id": 2, "confidence": 90, "reason": "r"})
        assert {r["id"]: r["level"] for r in store.load_recent()} == {"s1": "suspect", "a1": "alarm"}
    print("TEST_ALERT_LEVELS_OK")


def test_camera_pacing_merges_track_churn_and_limits_phone_pushes() -> None:
    from types import SimpleNamespace
    from detector import ShopliftingDetector

    det = ShopliftingDetector.__new__(ShopliftingDetector)
    det._active_camera_name = "Kamera 1"
    det.config = SimpleNamespace(camera_name="Kamera 1")
    det._camera_alert_times = {}
    pace = det._camera_paced_level
    assert pace("alarm", 100.0) == "alarm"
    assert pace("suspect", 104.0) is None        # same incident re-fired under a new track ID
    assert pace("alarm", 106.0) is None          # second push inside a minute -> panel, merged
    assert pace("alarm", 130.0) == "suspect"     # later in the minute: panel only
    assert pace("alarm", 161.0) == "alarm"       # a minute after the last push
    det._active_camera_name = "Kamera 2"
    assert pace("alarm", 162.0) == "alarm"       # other cameras are paced on their own
    det._active_camera_name = "Kamera 1"
    assert pace("alarm", 5.0) == "alarm"         # clock went back (new lab video): start fresh
    print("TEST_CAMERA_PACING_OK")


def test_training_package_has_labelled_clips_where_the_shop_wants_it() -> None:
    import zipfile

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        store = AlertStore(root / "alerts", archive=True)
        media = {}
        for aid in ("t1", "f1"):
            for kind, ext in (("frame", "jpg"), ("body", "jpg"), ("clip", "mp4")):
                p = root / "alerts" / f"{kind}_{aid}.{ext}"
                media[(aid, kind)] = p
                if kind != "clip" or aid == "t1":
                    p.write_bytes(b"x")
            store.save_alert({
                "id": aid, "timestamp": "t", "camera_name": "K", "track_id": 1, "confidence": 80, "reason": "r",
                "full_frame_path": str(media[(aid, "frame")]), "suspect_image_path": str(media[(aid, "body")]),
                "video_path": str(media[(aid, "clip")]),
            })
        assert store.record_feedback("t1", "confirmed")["bucket"] == "confirmed"
        assert store.record_feedback("f1", "false_alarm")["bucket"] == "false_alarm"
        media[("f1", "clip")].write_bytes(b"x")          # clip finished recording after the feedback
        store.update_video("f1", "ready", 10.0)
        out = root / "pkg.zip"
        counts = store.build_training_package(out, {"README.txt": b"r"})
        names = set(zipfile.ZipFile(out).namelist())
        assert counts == {"confirmed": 1, "false_alarm": 1, "clips": 2}
        assert "false_alarm/f1/clip_f1.mp4" in names and "confirmed/t1/clip_t1.mp4" in names
        assert "README.txt" in names
        assert AlertStore(root / "alerts").record_feedback("t1", "confirmed")["files"] == []  # not asked for: nothing is copied
    print("TEST_TRAINING_PACKAGE_OK")


def test_usb_camera_in_session_zero_requests_desktop_session() -> None:
    import camera_adapter

    before = os.environ.get("GHOST_DATA_DIR")
    with tempfile.TemporaryDirectory() as td:
        os.environ["GHOST_DATA_DIR"] = td
        try:
            camera_adapter.request_desktop_session()
            flag = Path(td) / "config" / camera_adapter.DESKTOP_SESSION_FLAG
            assert flag.is_file()
        finally:
            os.environ.pop("GHOST_DATA_DIR", None)
            if before is not None:
                os.environ["GHOST_DATA_DIR"] = before
    cpp = (APP_ROOT / "ghost_detection_cpp" / "src" / "service_host.cpp").read_text(encoding="utf-8")
    assert camera_adapter.DESKTOP_SESSION_FLAG in cpp and "CreateProcessAsUserW" in cpp
    print("TEST_DESKTOP_SESSION_FLAG_OK")


def test_remote_tunnel_waits_for_finished_setup() -> None:
    from server_state import ServerRuntimeState

    with tempfile.TemporaryDirectory() as td:
        st = ServerRuntimeState()
        st.config_store = ConfigStore(data_root=Path(td))
        st.rbac = RBACAuditManager(Path(td) / "config")
        creds = read_initial_credentials(Path(td) / "config")
        cfg = {"setup_completed": False, "cloudflare_tunnel_enabled": True}
        assert st.remote_access_allowed(cfg) is False                      # fresh install
        cfg["setup_completed"] = True
        assert st.remote_access_allowed(cfg) is False                      # admin still has the generated password
        assert st.rbac.change_password(DEFAULT_ADMIN_USER, creds[DEFAULT_ADMIN_USER], "OwnerPass#2026")["ok"]
        assert st.remote_access_allowed(cfg) is True
        cfg["cloudflare_tunnel_enabled"] = False
        assert st.remote_access_allowed(cfg) is False                      # owner switched it off
    print("TEST_TUNNEL_GATING_OK")


def test_license_runtime_expiry_and_camera_limit() -> None:
    from datetime import datetime, timezone
    from detector_models import DetectorConfig
    from license_manager import evaluate_license_state

    now = datetime(2027, 1, 10, tzinfo=timezone.utc)
    assert evaluate_license_state({"license_expires_ymd": "20270131", "license_edition": "Pro"}, now)["active"] is True
    st = evaluate_license_state({"license_expires_ymd": "20270109", "license_edition": "Pro"}, now)
    assert st["active"] is False and st["reason"] == "expired"
    assert evaluate_license_state({"setup_completed": True}, now)["active"] is False
    assert evaluate_license_state({}, now)["reason"] == "setup"

    cfg = DetectorConfig(source="rtsp://a/1", extra_cameras="B | rtsp://a/2\nC | rtsp://a/3", max_cameras=2)
    assert [s for s, _ in cfg.camera_entries()] == ["rtsp://a/1", "rtsp://a/2"]
    print("TEST_LICENSE_RUNTIME_OK")


def test_customer_license_generation_verification_and_revocation() -> None:
    # Customer install (no vendor private key) can verify but never issue licenses
    os.environ.pop("GHOST_VENDOR_PRIVATE_KEY", None)
    os.environ["GHOST_VENDOR_KEY_FILE"] = str(Path(tempfile.gettempdir()) / "ghost_no_such_vendor.key")
    with tempfile.TemporaryDirectory() as td:
        assert LicenseLedger(Path(td)).issue_license(customer_name="X", store_name="Y")["ok"] is False
    # Unsigned "legacy" keys are no longer a free lifetime license
    assert verify_signed_license_key("GP-2026-TEST-9001-ABCD")["ok"] is False

    _use_ephemeral_vendor_key()
    with tempfile.TemporaryDirectory() as td:
        ledger = LicenseLedger(Path(td))
        rec = ledger.issue_license(
            customer_name="Örnek Süpermarket A.Ş.",
            store_name="Merkez Şube",
            tier="PRO",
            days=365,
            max_cameras=8,
            notes="Test satışı",
        )
        key = rec["license_key"]
        assert key.startswith("GP-PRO-")
        assert key in rec["handover_text"]

        # Valid offline verification on any PC
        v_ok = verify_signed_license_key(key, hwid="GHOST-AAAA-BBBB-CCCC")
        assert v_ok["ok"] is True and v_ok["signed"] is True and v_ok["max_cameras"] == 8

        # Tampered signature MUST fail
        mid = len(key) - 40
        tampered = key[:mid] + ("A" if key[mid] != "A" else "B") + key[mid + 1:]
        v_bad = verify_signed_license_key(tampered, hwid="GHOST-AAAA-BBBB-CCCC")
        assert v_bad["ok"] is False

        # HWID-locked license passes ONLY on matching HWID
        locked = generate_signed_license_key(tier="ENT", days=180, max_cameras=16, hwid_bind="GHOST-1111-2222-3333")
        assert verify_signed_license_key(locked["license_key"], hwid="GHOST-1111-2222-3333")["ok"] is True
        assert verify_signed_license_key(locked["license_key"], hwid="GHOST-9999-8888-7777")["ok"] is False

        # Revocation tracked in ledger
        assert ledger.is_revoked(key) is False
        assert ledger.revoke_license(rec["license_id"]) is True
        assert ledger.is_revoked(key) is True
    print("TEST_CUSTOMER_LICENSES_OK")


def test_backup_and_verified_cross_pc_restore() -> None:
    with tempfile.TemporaryDirectory() as src_td, tempfile.TemporaryDirectory() as dst_td:
        src_root = Path(src_td)
        dst_root = Path(dst_td)

        # Populate source store state: DPAPI RTSP config, shelves, alerts.db
        cfg = ConfigStore(data_root=src_root)
        cfg.merge_partial({
            "store_name": "Yedek Test Mağazası",
            "source": "rtsp://admin:SuperSecret42@192.168.1.90:554/stream1",
            "cooldown_seconds": 33.0,
        })
        (src_root / "config" / "shelves.json").write_text(json.dumps({"cameras": {"Kamera 1": [0.1, 0.1, 0.9, 0.9]}}), encoding="utf-8")
        astore = AlertStore(src_root / "alerts")
        astore.save_alert({
            "id": "al_bak_01",
            "timestamp": "11.12.2026 10:00:00",
            "camera_name": "Kamera 1",
            "track_id": 5,
            "confidence": 91.5,
            "reason": "Test olay",
            "status": "caught",
        })

        bak_mgr = BackupRestoreManager(data_root=src_root)
        created = bak_mgr.create_backup_bytes(include_media=False, source_hwid="GHOST-SRC-0001", password="kasa-arkasi-42")
        assert created["ok"] is True and created["size_bytes"] > 500
        backup = created["bytes"]
        assert created["filename"].endswith(".ghostyedek") and (src_root / "backups" / created["filename"]).read_bytes() == backup
        # It holds every password of the shop: nothing of it can be read
        assert not any(word in backup for word in (b"SuperSecret42", b"PK\x03\x04", b"settings_portable", b"SQLite format"))

        # Rubbish, a wrong password, no password, and one changed byte must be rejected, and nothing be written
        dst_mgr = BackupRestoreManager(data_root=dst_root)
        for data, password in (
            (b"not-a-zip", ""),
            (backup, "yanlis-sifre-42"),
            (backup, ""),
            (backup[:-9] + bytes([backup[-9] ^ 1]) + backup[-8:], "kasa-arkasi-42"),
        ):
            assert dst_mgr.restore_backup_zip(data, password=password)["ok"] is False
        assert not (dst_root / "config" / "shelves.json").exists()

        # Real restore into clean new-PC directory
        res = dst_mgr.restore_backup_zip(backup, create_safety_backup=False, password="kasa-arkasi-42")
        assert res["ok"] is True and res["post_restore_verification"]["alerts_count"] == 1

        restored_cfg = ConfigStore(data_root=dst_root).load()
        assert restored_cfg["store_name"] == "Yedek Test Mağazası"
        assert restored_cfg["source"] == "rtsp://admin:SuperSecret42@192.168.1.90:554/stream1"
        assert restored_cfg["cooldown_seconds"] == 33.0
        # Secret must stay DPAPI-encrypted on the destination disk!
        assert "SuperSecret42" not in (dst_root / "config" / "settings.json").read_text(encoding="utf-8")
        assert (dst_root / "config" / "shelves.json").is_file()
    print("TEST_BACKUP_AND_VERIFIED_RESTORE_OK")


def test_update_and_automatic_rollback() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        models_dir = root / "models"
        models_dir.mkdir()
        target = models_dir / "fusion_weights.json"
        orig_bytes = b'{"version": 1, "bias": 0.0}'
        target.write_bytes(orig_bytes)

        upd = UpdateRollbackManager(models_dir=models_dir, data_root=root / "data")
        _use_ephemeral_vendor_key()

        # 0) Unsigned manifest is refused outright
        unsigned = upd.apply_manifest({"models": []}, verify_after=lambda: True)
        assert unsigned["ok"] is False and "imza" in unsigned["error"]

        # 1) Valid update succeeds
        new_bytes = b'{"version": 2, "bias": 0.15}'
        new_file = root / "new_fw.json"
        new_file.write_bytes(new_bytes)
        res_ok = upd.apply_manifest(
            vendor_signing.sign_manifest({
                "model_manifest_version": "2026.12.2",
                "models": [{"filename": "fusion_weights.json", "url": str(new_file), "sha256": hashlib.sha256(new_bytes).hexdigest()}],
            }),
            verify_after=lambda: True,
        )
        assert res_ok["ok"] is True and target.read_bytes() == new_bytes

        # 2) Failing post-update verification MUST automatically roll back to previous bytes!
        broken_bytes = b'{"version": 3, "bias": 999.0}'
        broken_file = root / "broken_fw.json"
        broken_file.write_bytes(broken_bytes)
        res_fail = upd.apply_manifest(
            vendor_signing.sign_manifest({
                "model_manifest_version": "2026.12.3",
                "models": [{"filename": "fusion_weights.json", "url": str(broken_file), "sha256": hashlib.sha256(broken_bytes).hexdigest()}],
            }),
            verify_after=lambda: False,
        )
        assert res_fail["ok"] is False and res_fail["rolled_back"] is True
        assert target.read_bytes() == new_bytes

        # 3) Manual rollback to the very first snapshot restores orig_bytes
        snaps = upd.list_snapshots()
        oldest_snap = snaps[-1]["snapshot_id"]
        rb = upd.rollback(oldest_snap)
        assert rb["ok"] is True and target.read_bytes() == orig_bytes
    print("TEST_UPDATE_AND_ROLLBACK_OK")


def test_calibration_proposal_apply_and_rollback() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cal = StoreAutoCalibrator(root / "config", root / "alerts")
        advisor = CalibrationAdvisor(cal, root / "config")

        # Record 8 false alarms (auto_apply=False -> live threshold must stay 0.0!)
        for i in range(8):
            cal.record_verdict(f"fa_{i}", "false_alarm", alert_record={"camera_name": "Reyon 1", "confidence": 82.0})
        assert cal.get_threshold_offset("Reyon 1") == 0.0

        prop = advisor.build_proposal()
        assert prop["ready"] is True and prop["proposed_global_offset"] > 0.0

        applied = advisor.apply_proposal(actor="admin", reason="Test onay")
        assert applied["ok"] is True
        assert cal.get_threshold_offset("Reyon 1") > 0.0

        rolled = advisor.rollback(applied["revision_id"], actor="admin")
        assert rolled["ok"] is True
        assert cal.get_threshold_offset("Reyon 1") == 0.0
    print("TEST_CALIBRATION_PROPOSAL_AND_ROLLBACK_OK")


def test_fleet_health_and_video_lab() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fleet = MultiStoreFleetManager(root / "config")
        reg = fleet.register_store("GHOST-SUBE-02", "Kadıköy Şube", "İstanbul")
        fleet_tok = reg["store"]["fleet_token"]
        hb = {"store_name": "Kadıköy Şube", "cameras_online": 4, "cameras_total": 4, "analyze_fps": 14.5}
        # Unknown stores / wrong tokens are rejected (no anonymous auto-registration)
        assert fleet.ingest_heartbeat("GHOST-EVIL-01", hb)["ok"] is False
        assert fleet.ingest_heartbeat("GHOST-SUBE-02", hb, fleet_token="wrong")["ok"] is False
        assert fleet.ingest_heartbeat("GHOST-SUBE-02", hb, fleet_token=fleet_tok)["ok"] is True
        push = fleet.push_store_config("GHOST-SUBE-02", {"sensitivity_tier": "high"})
        assert push["ok"] is True and push["desired_config_rev"] == 1
        stores = fleet.list_stores()
        assert stores[0]["video_transport"] == "local_only" and stores[0]["status"] == "online"
        assert "fleet_token" not in stores[0]

        # Health + Diagnostics + Missed Events
        missed = MissedEventStore(root / "config")
        missed.add_event("Kamera 1", "Test kaçırılan olay", actor="personel")
        h = build_service_health(None, {}, root)
        d = run_step_by_step_diagnostics(None, {}, root)
        rep = build_store_camera_performance_report(None, "Test Mağaza", missed)
        assert len(d["steps"]) == 6
        assert rep["store"]["missed_events"] == 1
        assert "disk" in h

        # Video Lab: synthesize short MP4 and run live job
        mp4 = root / "sample.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        wr = cv2.VideoWriter(str(mp4), fourcc, 15.0, (320, 240))
        for k in range(12):
            fr = np.full((240, 320, 3), 40 + k * 5, dtype=np.uint8)
            wr.write(fr)
        wr.release()

        vlab = VideoLabManager(root)
        job = vlab.start_job(existing_path=mp4, playback_speed=4.0)
        try:
            for _ in range(150):
                st = job.snapshot_status()
                if st["status"] in ("completed", "error"):
                    break
                time.sleep(0.15)
            st = job.snapshot_status()
            assert st["status"] == "completed", f"Video lab failed: {st}"
            assert st["processed_frames"] >= 10
            jpg = job.get_latest_jpeg()
            assert jpg is not None and jpg[:2] == b"\xff\xd8"
        finally:
            job.stop()
    print("TEST_FLEET_HEALTH_AND_VIDEO_LAB_OK")


def test_live_http_v23_admin_rbac_and_endpoints() -> None:
    import requests

    rt_py = APP_ROOT / "runtime" / "python.exe"
    port = 18766
    if os.name == "nt":
        assert rt_py.is_file()
        py_cmd = [str(rt_py), "-I", str(ENGINE_DIR / "server.py"), str(port)]
    else:
        py_cmd = [sys.executable, str(ENGINE_DIR / "server.py"), str(port)]
    base = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory() as td:
        data_root = Path(td)
        if os.name == "nt":
            env = {
                "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
                "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
                "TEMP": td,
                "TMP": td,
                "PATH": "",
                "GHOST_DATA_DIR": str(data_root),
                "GHOST_NO_AUTOSTART": "1",
            }
        else:
            env = dict(os.environ)
            env["GHOST_DATA_DIR"] = str(data_root)
            env["GHOST_NO_AUTOSTART"] = "1"
        if os.name != "nt":
            py_cmd[-1] = str(port)
        proc = subprocess.Popen(
            py_cmd,
            cwd=str(ENGINE_DIR),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            ready = False
            for _ in range(80):
                try:
                    r = requests.get(f"{base}/health", timeout=0.5)
                    if r.status_code == 200:
                        assert r.json()["version"] == APP_VERSION
                        ready = True
                        break
                except OSError:
                    pass
                time.sleep(0.15)
            assert ready, "Server did not start"

            # Unauthenticated admin route -> 401
            assert requests.get(f"{base}/api/admin/licenses", timeout=2.0).status_code == 401

            creds = read_initial_credentials(data_root / "config") or {}
            assert creds.get(DEFAULT_ADMIN_USER) and creds.get(DEFAULT_STAFF_USER)

            # Staff login -> must change password first, then 403 on admin routes
            s_staff = requests.Session()
            r_sl = s_staff.post(f"{base}/api/auth/login", json={"username": DEFAULT_STAFF_USER, "password": creds[DEFAULT_STAFF_USER]}, timeout=2.0)
            assert r_sl.status_code == 200 and r_sl.json()["session"]["role"] == "staff"
            assert s_staff.get(f"{base}/api/health/detailed", timeout=2.0).status_code == 401
            r_pw = s_staff.post(f"{base}/api/auth/change-password", json={"old_password": creds[DEFAULT_STAFF_USER], "new_password": "StaffPass#2026"}, timeout=2.0)
            assert r_pw.status_code == 200 and r_pw.json()["ok"] is True
            assert s_staff.get(f"{base}/api/admin/licenses", timeout=2.0).status_code == 403
            assert s_staff.get(f"{base}/api/health/detailed", timeout=2.0).status_code == 200

            # Admin with the generated first-run password: blocked until the password is changed
            s_adm = requests.Session()
            r_al = s_adm.post(f"{base}/api/auth/login", json={"username": DEFAULT_ADMIN_USER, "password": creds[DEFAULT_ADMIN_USER]}, timeout=2.0)
            assert r_al.status_code == 200 and r_al.json()["session"]["role"] == "admin"
            assert s_adm.get(f"{base}/api/admin/licenses", timeout=2.0).status_code == 403
            r_pw = s_adm.post(f"{base}/api/auth/change-password", json={"old_password": creds[DEFAULT_ADMIN_USER], "new_password": "AdminPass#2026"}, timeout=2.0)
            assert r_pw.status_code == 200 and r_pw.json()["ok"] is True
            assert s_adm.get(f"{base}/api/admin/licenses", timeout=2.0).status_code == 200

            # Customer PC has no vendor private key -> license issuing is refused
            r_lic = s_adm.post(f"{base}/api/admin/licenses/issue", json={"customer_name": "Canlı Test Market", "store_name": "Şube 1", "tier": "PRO"}, timeout=2.0)
            assert r_lic.status_code == 403

            # Login brute force -> 429 after 5 failures
            codes = [requests.post(f"{base}/api/auth/login", json={"username": "personel", "password": f"bad{i}"}, timeout=2.0).status_code for i in range(6)]
            assert codes[:5] == [401] * 5 and codes[5] == 429

            # Unauthenticated heartbeat from an unknown store -> 401
            r_hb = requests.post(f"{base}/api/admin/fleet/heartbeat", json={"store_id": "GHOST-EVIL-01", "payload": {}}, timeout=2.0)
            assert r_hb.status_code == 401

            assert s_adm.get(f"{base}/api/diagnostics", timeout=2.0).status_code == 200
            assert s_adm.get(f"{base}/api/reports/performance", timeout=2.0).status_code == 200
            r_dpr = s_adm.get(f"{base}/api/reports/daily/print", timeout=2.0)
            assert r_dpr.status_code == 200 and "GÜNLÜK YÖNETİCİ RAPORU" in r_dpr.text
            r_ta = s_adm.post(f"{base}/test-alert", timeout=2.0)
            assert r_ta.status_code == 200 and r_ta.json().get("ok") is True
            cid = r_ta.json()["event"].get("case_id") or r_ta.json()["event"].get("id")
            r_cr = s_adm.get(f"{base}/api/cases/{cid}/report", timeout=2.0)
            assert r_cr.status_code == 200 and "OLAY TUTANAĞI" in r_cr.text and "resmî belge değildir" in r_cr.text and "SHA-256" in r_cr.text
            assert s_adm.get(f"{base}/api/calibration/proposal", timeout=2.0).status_code == 200
            assert s_adm.get(f"{base}/api/admin/fleet/stores", timeout=2.0).status_code == 200
            assert s_adm.post(f"{base}/api/admin/backups/create", json={"password": "kisa"}, timeout=5.0).status_code == 400
            r_bak = s_adm.post(f"{base}/api/admin/backups/create", json={"password": "kasa-arkasi-42"}, timeout=5.0)
            assert r_bak.status_code == 200 and len(r_bak.content) > 400
            r_aud = s_adm.get(f"{base}/api/admin/audit", timeout=2.0)
            assert r_aud.status_code == 200 and len(r_aud.json()["entries"]) >= 2

            tok = load_or_create_api_token(data_root)
            assert requests.post(f"{base}/shutdown", headers={"X-Ghost-Token": tok}, timeout=2.0).status_code == 200
            rc = proc.wait(timeout=4.0)
            assert rc == 0, f"exit {rc}: {proc.stderr.read().decode('utf-8', 'replace')[-3000:]}"
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=3.0)
    print("TEST_LIVE_HTTP_V23_ADMIN_RBAC_OK")


if __name__ == "__main__":
    test_single_source_version_consistency()
    test_installer_ships_every_runtime_module()
    test_installer_brings_microsofts_runtime()
    test_rbac_auth_and_audit_log()
    test_mobile_pair_code_single_use_and_media_tickets()
    test_camera_autoconnect_finds_nvr_channels_with_credentials()
    test_license_runtime_expiry_and_camera_limit()
    test_zone_zoom_finds_distant_person_and_maps_coordinates()
    test_auto_calibration_is_bounded_and_respects_missed_thefts()
    test_exit_without_checkout_rule()
    test_remote_tunnel_waits_for_finished_setup()
    test_customer_license_generation_verification_and_revocation()
    test_backup_and_verified_cross_pc_restore()
    test_update_and_automatic_rollback()
    test_calibration_proposal_apply_and_rollback()
    test_fleet_health_and_video_lab()
    test_live_http_v23_admin_rbac_and_endpoints()
    print("ALL_V23_PLATFORM_TESTS_PASSED")
