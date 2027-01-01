"""Tests for v2.7 Upgrades:
  1. Local desktop Admin Panel removed cleanly; Central Hub Web Admin Panel v3.0 upgraded.
  2. Per-license isolated Telegram chat/group + instant QR pairing (local + Central Hub).
  3. Camera mirror flush (clear_ring_buffer) & 1-click toolbar/setup mirror buttons.
  4. Exact theft-centered clip recording (24s+ ring buffer retention + wall-clock timestamp resampling).
  5. Dynamic body-scale perspective normalization (`distance / torso_height`) across near & distant shoppers.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import types
from unittest import mock

os.environ.setdefault("GHOST_DATA_DIR", tempfile.mkdtemp(prefix="ghost_v27_test_"))

import cv2
import numpy as np

from body_intake_rule import (
    ALERT_MESSAGE,
    BodyIntakeState,
    OwnItemShield,
    norm_torso_dist,
    norm_torso_speed,
    perspective_torso_height,
)
from camera_adapter import LegacyCameraAdapter
from ops_runtime import ClipRecorderQueue
from telegram_bot import build_telegram_qr_links, make_license_pair_token, poll_telegram_qr_pair

AI_DIR = Path(__file__).resolve().parent
REPO_ROOT = AI_DIR.parents[1]


def test_local_admin_panel_removed_and_quick_controls_present():
    html = (AI_DIR / "web_ui" / "index.html").read_text(encoding="utf-8")
    js = (AI_DIR / "web_ui" / "app.js").read_text(encoding="utf-8")
    setup = (AI_DIR / "web_ui" / "setup.html").read_text(encoding="utf-8")

    # Local admin panel is completely gone from the desktop UI
    assert 'id="sec-admin"' not in html
    assert 'data-sec="admin"' not in html
    assert 'id="adminLoginCard"' not in html
    assert "btnAdminLogin" not in js and "btnIssueLic" not in js and "atab-videolab" not in js

    # Prominent 1-click mirror & QR Telegram pairing present in live UI & Setup wizard
    assert 'id="btnStageMirror"' in html
    assert 'id="btnPanelTgQr"' in html and 'id="tgPanelQrCanvas"' in html
    assert 'id="btnStartTgQr"' in setup and 'id="wTgQrCanvas"' in setup
    assert 'id="btnShelfMirror"' in setup


def test_per_license_telegram_qr_isolation_and_pairing():
    tok_a = make_license_pair_token("LICA11", "HWID-AAAA")
    tok_b = make_license_pair_token("LICB22", "HWID-BBBB")
    assert tok_a.startswith("GHOST_") and tok_b.startswith("GHOST_") and tok_a != tok_b

    links_a = build_telegram_qr_links("@GhostTestBot", tok_a)
    assert links_a["private_url"] == f"https://t.me/GhostTestBot?start={tok_a}"
    assert links_a["group_url"] == f"https://t.me/GhostTestBot?startgroup={tok_a}"

    fake_updates = {
        "ok": True,
        "result": [
            {"update_id": 1, "message": {"text": f"/start {tok_b}", "chat": {"id": -100999222, "type": "supergroup", "title": "Market B Grubu"}}},
            {"update_id": 2, "message": {"text": f"/start {tok_a}", "chat": {"id": -100111888, "type": "supergroup", "title": "Market A Grubu"}}},
        ],
    }
    sent_msgs = []

    class _FakeResp:
        status_code = 200
        def json(self):
            return fake_updates

    with mock.patch("requests.get", return_value=_FakeResp()), mock.patch(
        "requests.post", side_effect=lambda url, json=None, **kw: sent_msgs.append((url, json)) or _FakeResp()
    ):
        res_a = poll_telegram_qr_pair("123:ABC", tok_a, store_name="Market A", license_id="LICA11")
        res_b = poll_telegram_qr_pair("123:ABC", tok_b, store_name="Market B", license_id="LICB22")

    assert res_a["paired"] and res_a["chat_id"] == "-100111888" and res_a["chat_title"] == "Market A Grubu"
    assert res_b["paired"] and res_b["chat_id"] == "-100999222" and res_b["chat_title"] == "Market B Grubu"
    assert len(sent_msgs) == 2 and sent_msgs[0][1]["chat_id"] == "-100111888" and sent_msgs[1][1]["chat_id"] == "-100999222"

    # Single Store Group + Unlimited Staff Join QR invite link generation & /davet command
    from telegram_bot import TelegramCommandBot, get_or_create_group_invite_link

    assert "admin=invite_users" in links_a["group_admin_url"]

    class _InvResp:
        def __init__(self, code, body):
            self.status_code = code
            self._body = body
        def json(self):
            return self._body

    with mock.patch(
        "requests.post",
        return_value=_InvResp(200, {"ok": True, "result": {"invite_link": "https://t.me/+StorePilotJoin99"}}),
    ):
        inv = get_or_create_group_invite_link("123:ABC", "-100111888", store_name="Pilot Market")
    assert inv["ok"] and inv["invite_link"] == "https://t.me/+StorePilotJoin99"

    # Private chat must clearly instruct to pair a store group instead
    inv_priv = get_or_create_group_invite_link("123:ABC", "123456789", store_name="Pilot Market")
    assert not inv_priv["ok"] and inv_priv.get("is_private")

    # /davet slash command replies with the single group invite link
    bot = TelegramCommandBot(get_config=lambda: {}, get_detector=lambda: None)
    reply_davet = bot.execute_command("/davet", [], cfg={"store_name": "Pilot Market", "telegram_group_invite_url": "https://t.me/+StorePilotJoin99"})
    assert "https://t.me/+StorePilotJoin99" in reply_davet

    # UI contains Staff Group Join QR box, print poster button & group-invite endpoint
    html = (AI_DIR / "web_ui" / "index.html").read_text(encoding="utf-8")
    js = (AI_DIR / "web_ui" / "app.js").read_text(encoding="utf-8")
    setup = (AI_DIR / "web_ui" / "setup.html").read_text(encoding="utf-8")
    assert 'id="tgStaffJoinQrBox"' in html and 'id="btnPrintStaffQr"' in html
    assert "/api/telegram/group-invite" in js and "renderStaffJoinQr" in js
    assert 'id="wStaffJoinQrBox"' in setup and "/api/telegram/group-invite" in setup


def test_delta_ota_packager_and_ssl_codesign_scripts_present():
    import importlib.util

    ota_script = AI_DIR.parent / "scripts" / "push_delta_ota.py"
    sign_script = AI_DIR.parent / "scripts" / "sign_and_build.ps1"
    ssl_script = REPO_ROOT / "central_hub" / "enable_domain_ssl.sh"
    assert ota_script.is_file() and sign_script.is_file() and ssl_script.is_file()

    spec = importlib.util.spec_from_file_location("push_delta_ota", str(ota_script))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    files = mod.collect_delta_files(AI_DIR, explicit_files=["version.py", "pos_integration.py", "web_ui/manifest.json"])
    raw, sha, packed = mod.build_delta_zip(files)
    assert len(packed) == 3 and len(sha) == 64 and 100 < len(raw) < 200_000


def test_store_domain_finetuning_with_rollback_snapshot(tmp_path: Path):
    from pilot_finetune import finetune_status, run_store_domain_finetune
    from update_manager import UpdateRollbackManager

    alerts = []
    # 5 confirmed thefts (strong visual + pocket signals) vs 5 false alarms (weak signals)
    for i in range(5):
        alerts.append({
            "id": f"pos{i}",
            "status": "confirmed",
            "confidence": 0.90,
            "calib_features": {"yolo_shop": 0.85, "t_shop": 0.80, "skel_prob": 0.72, "mm_prob": 0.82, "pocket_dwell": 2.4, "obj_tracked_conceal": 1.0, "raw_conf": 0.88},
        })
        alerts.append({
            "id": f"neg{i}",
            "status": "false_alarm",
            "confidence": 0.55,
            "calib_features": {"yolo_shop": 0.15, "t_shop": 0.10, "skel_prob": 0.12, "mm_prob": 0.18, "pocket_dwell": 0.2, "obj_tracked_conceal": 0.0, "raw_conf": 0.45},
        })
    mgr = UpdateRollbackManager(models_dir=tmp_path, data_root=tmp_path / "data")
    st0 = finetune_status(tmp_path, alerts)
    assert st0["ready"] and st0["labeled_counts"]["total"] == 10
    res = run_store_domain_finetune(alerts, tmp_path, update_mgr=mgr, apply=True)
    assert res["ok"] and res["applied"] and res["after"]["f1_pct"] >= 90.0 and res["snapshot_id"]
    assert (tmp_path / "fusion_weights.json").is_file()


def test_gpu_accelerator_probe_and_multipc_50cam_sharding():
    from detector_models import DetectorConfig
    from fast_backend import detect_gpu_accelerators

    gpu = detect_gpu_accelerators()
    assert "preferred" in gpu and isinstance(gpu["ort_providers"], list)

    extra = "\n".join(f"Kamera {i} | rtsp://10.0.0.10:554/ch{i}" for i in range(2, 51))
    cfg0 = DetectorConfig(source="rtsp://10.0.0.10:554/ch1", camera_name="Kamera 1", extra_cameras=extra, cluster_node_index=0, cluster_node_total=2)
    cfg1 = DetectorConfig(source="rtsp://10.0.0.10:554/ch1", camera_name="Kamera 1", extra_cameras=extra, cluster_node_index=1, cluster_node_total=2)
    e0, e1 = cfg0.camera_entries(), cfg1.camera_entries()
    assert len(e0) == 25 and len(e1) == 25
    assert set(n for _, n in e0).isdisjoint(set(n for _, n in e1))


def test_pos_barcode_bridge_whatsapp_webhook_and_pwa_assets():
    from alert_channels import send_webhook_alert, send_whatsapp_alert
    from pos_integration import PosCheckoutBridge

    pb = PosCheckoutBridge(clear_window_sec=18.0)
    assert not pb.was_recently_paid("Kasa 1", now=1000.0)
    pb.record_transaction(register_id="Kasa 1", camera_name="Kasa 1", receipt_id="FIS-9", items_count=3, total_tl=210.0, barcodes=["8690123456789"], ts=1000.0)
    assert pb.was_recently_paid("Kasa 1", now=1010.0)
    assert not pb.was_recently_paid("Kasa 1", now=1025.0)
    assert pb.status()["walkout_alarms_cleared"] == 1

    captured = []
    class _OkResp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"ok":true}'

    def _fake_open(req, timeout=8.0):
        captured.append((req.full_url, dict(req.header_items()), req.data))
        return _OkResp()

    ev = {"id": "a99", "camera_name": "Reyon 3", "timestamp": "12:00", "confidence": 0.92, "reason": "Test alarm"}
    with mock.patch("urllib.request.urlopen", side_effect=_fake_open):
        r_wa = send_whatsapp_alert("WA_TOK", "123456789", "905551112233", ev, store_name="Pilot")
        r_wh = send_webhook_alert("https://hooks.example.test/ghost", ev, secret="mysecret", store_name="Pilot")
    assert r_wa["ok"] and r_wa["sent"] == 1
    assert r_wh["ok"] and any("X-ghost-signature" in h or "X-Ghost-Signature" in h for _, h, _ in captured)
    assert (AI_DIR / "web_ui" / "manifest.json").is_file()
    assert (AI_DIR / "web_ui" / "sw.js").is_file()
    kasa = (AI_DIR / "web_ui" / "kasa.html").read_text(encoding="utf-8")
    assert "/sw.js" in kasa and 'id="btnPwaPush"' in kasa


def test_ring_buffer_retention_mirror_flush_and_exact_theft_centered_clip():
    # 1) Ring buffer retains >= 24 seconds even with clip_pre_seconds=5 (never evicts during VLM/ClipAI waits)
    cam = LegacyCameraAdapter(source="0", pre_seconds=5, buffer_fps=8, compressed_buffer=False)
    assert cam.ring_buffer.maxlen >= 24 * 8

    # Populate 20 seconds of frames tagged with distinct brightness matching time offset
    t0 = 1000.0
    for k in range(160):  # 20s @ 8fps
        ts = t0 + k * 0.125
        val = int(min(250, 20 + k))
        cam.ring_buffer.append((ts, np.full((64, 96, 3), val, dtype=np.uint8)))

    win = cam.snapshot_ring_buffer_window(1005.0, 1015.0)
    assert len(win) >= 75 and abs(win[0][0] - 1005.0) <= 0.15 and abs(win[-1][0] - 1015.0) <= 0.15

    # Mirror toggle flush clears stale frames cleanly
    cam.clear_ring_buffer()
    assert len(cam.ring_buffer) == 0 and cam.ring_buffer_bytes() == 0

    # 2) Uneven 2 FPS idle -> 8 FPS active pre-buffer: timestamp resampling must keep theft moment DEAD CENTER!
    alert_ts = 2010.0
    # First 3s (2005..2008) at 2 FPS (blue=50), last 2s (2008..2010) at 8 FPS (blue=180)
    pre_pairs = [(2005.0 + 0.5 * i, np.full((64, 96, 3), (50, 50, 50), dtype=np.uint8)) for i in range(6)]
    pre_pairs += [(2008.0 + 0.125 * i, np.full((64, 96, 3), (180, 180, 180), dtype=np.uint8)) for i in range(17)]
    # Post 5s (2010..2015) at 8 FPS (blue=230)
    post_pairs = [(2010.125 + 0.125 * i, np.full((64, 96, 3), (230, 230, 230), dtype=np.uint8)) for i in range(40)]

    out_mp4 = Path(tempfile.mkdtemp(prefix="ghost_clip_time_")) / "centered.mp4"
    job = {
        "event": {"id": "t1", "timestamp": "test", "camera_name": "K1"},
        "pre_frames": pre_pairs,
        "alert_ts": alert_ts,
        "post_seconds": 5.0,
        "clip_fps": 8.0,
        "kvkk_blur": False,
        "focus_norm": None,
        "logger": None,
    }
    count, _ = ClipRecorderQueue._write_clip(job, out_mp4, post_pairs, 5.0)
    assert count == 80, f"Expected exact 10s @ 8fps = 80 frames, got {count}"
    cap = cv2.VideoCapture(str(out_mp4))
    vals = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        vals.append(float(fr[32, 48, 0]))
    cap.release()
    assert len(vals) >= 78
    # First 3s (~24 frames) must be from the 2 FPS idle segment (~50), NOT compressed into 10 frames!
    assert vals[16] < 90.0, f"Frame 16 (t=2.0s) should still be in idle pre-segment (~50), got {vals[16]}"
    # Frame 36 (t=4.5s, right before theft) must be active pre-segment (~180)
    assert 140.0 <= vals[36] <= 205.0, f"Frame 36 (t=4.5s) should be active pre (~180), got {vals[36]}"
    # Frame 44 (t=5.5s, right after theft) must be post-segment (~230)
    assert vals[44] >= 205.0, f"Frame 44 (t=5.5s) should be post-theft (~230), got {vals[44]}"


def test_dynamic_torso_height_perspective_normalization_near_and_far():
    """Same theft & own-item motions scaled by 0.25x (distant) vs 1.0x (close) must give IDENTICAL verdicts."""
    def _scaled_kps(scale, rw, re, lw=(188.0, 325.0), le=(194.0, 232.0)):
        kps = np.zeros((17, 2), dtype=np.float32)
        cf = np.zeros((17,), dtype=np.float32)
        pts = {
            0: (230.0, 110.0), 1: (222.0, 104.0), 2: (238.0, 104.0), 3: (212.0, 106.0), 4: (248.0, 106.0),
            5: (200.0, 140.0), 6: (260.0, 140.0), 7: le, 8: re, 9: lw, 10: rw,
            11: (205.0, 260.0), 12: (255.0, 260.0),
        }
        for i, (x, y) in pts.items():
            kps[i] = [x * scale, y * scale]
            cf[i] = 0.92
        bbox = tuple(int(round(v * scale)) for v in (180, 90, 280, 380))
        return kps, cf, bbox

    # Verify torso_height ruler scales linearly (120px at 1.0x -> 30px at 0.25x)
    k_near, c_near, b_near = _scaled_kps(1.0, (255.0, 255.0), (288.0, 225.0))
    k_far, c_far, b_far = _scaled_kps(0.25, (255.0, 255.0), (288.0, 225.0))
    th_near = perspective_torso_height(k_near, c_near, b_near)
    th_far = perspective_torso_height(k_far, c_far, b_far)
    assert abs(th_near - 120.0) < 2.0 and abs(th_far - 30.0) < 1.5
    assert abs(norm_torso_dist((0, 0), (60, 0), th_near) - norm_torso_dist((0, 0), (15, 0), th_far)) < 1e-3
    assert abs(norm_torso_speed((0, 0), (60, 0), 0.5, th_near) - norm_torso_speed((0, 0), (15, 0), 0.5, th_far)) < 1e-3

    # Test BOTH near (1.0x) and distant (0.25x) shoppers doing identical shelf grasp -> waist concealment -> BOTH ALERT!
    for sc in (1.0, 0.25):
        intake = BodyIntakeState()
        alerts = 0
        for step in range(18):
            now = 300.0 + step * 0.1
            if step <= 6:
                rw, re = (340.0 + step * 0.5, 200.0), (305.0, 190.0)
            else:
                rw, re = (232.0, 235.0), (280.0, 245.0)
            kps, cf, bbox = _scaled_kps(sc, rw, re)
            res = intake.update(now, kps, cf, bbox)
            if res["alert"]:
                alerts += 1
        assert alerts == 1, f"Perspective scale {sc}x must produce exact 1 theft alert, got {alerts}"

    # Test BOTH near (1.0x) and distant (0.25x) shoppers doing pocket -> belly own-item transfer -> BOTH SILENT!
    for sc in (1.0, 0.25):
        sh = OwnItemShield()
        ret = False
        for step in range(14):
            now = 400.0 + step * 0.2
            if step < 4:
                rw, re = (262.0, 272.0), (288.0, 222.0)
            elif step < 9:
                rw, re = (232.0, 150.0), (272.0, 198.0)
            else:
                rw, re = (230.0, 242.0), (276.0, 232.0)
            kps, cf, bbox = _scaled_kps(sc, rw, re)
            out = sh.update(now, kps, cf, bbox)
            if out["returned"]:
                ret = True
        assert ret and sh.is_vetoed(403.5), f"OwnItemShield failed at perspective scale {sc}x"


def test_central_hub_v3_admin_panel_and_license_telegram_db():
    sys.path.insert(0, str(REPO_ROOT / "central_hub"))
    from hub_db import HubDatabase
    from hub_ui import ADMIN_DASHBOARD_HTML
    from hub_vault import Vault

    # Web Admin UI v3.5 Enterprise features
    for tok in ("v3.5 Enterprise", "licEditModal", "bulkExtendSelected", "simStores", "dbHealthInfo", "renderQrSvg", "openQrModal", "openStoreModal", "bulkCmd", "extendLic", "exportLicensesCsv", "setVidRate", "stepVid"):
        assert tok in ADMIN_DASHBOARD_HTML, f"Missing {tok} in hub_ui.py"

    # Per-license encrypted Telegram isolation + extend + bulk commands
    td = Path(tempfile.mkdtemp(prefix="ghost_hub_v3_"))
    db = HubDatabase(td / "hub.db", Vault(os.urandom(32).hex()))
    try:
        l1 = db.upsert_license(license_id="GP-AAA111", store_name="Market A", expires_ymd="20261231")
        l2 = db.upsert_license(license_id="GP-BBB222", store_name="Market B", expires_ymd="20261231")
        assert l1["telegram_pair_token"].startswith("GHOST_")
        assert l2["telegram_pair_token"].startswith("GHOST_")
        assert l1["telegram_pair_token"] != l2["telegram_pair_token"]

        b1 = db.bind_license_telegram_chat(pair_token=l1["telegram_pair_token"], chat_id="-100111", chat_title="A Grubu")
        b2 = db.bind_license_telegram_chat(pair_token=l2["telegram_pair_token"], chat_id="-100222", chat_title="B Grubu")
        assert b1["telegram_chat_id"] == "-100111" and b2["telegram_chat_id"] == "-100222"

        # Encrypted on disk (plaintext chat_id never written raw to sqlite!)
        raw_db = (td / "hub.db").read_bytes()
        assert b"-100111" not in raw_db and b"A Grubu" not in raw_db

        ext = db.extend_license("GP-AAA111", 30)
        assert ext["expires_ymd"] > "20261231"

        db.record_heartbeat({"hwid": "HW-1", "store_name": "S1", "cameras_total": 4, "cameras_online": 4})
        db.record_heartbeat({"hwid": "HW-2", "store_name": "S2", "cameras_total": 2, "cameras_online": 2})
        assert db.enqueue_command_bulk("request_summary", {}) == 2
        assert len(db.pop_pending_commands("HW-1")) == 1
        assert len(db.pop_pending_commands("HW-2")) == 1
    finally:
        db.close()


def test_remote_pilot_report_pipeline_and_encryption():
    """Verify store-side KVKK-safe pilot report -> encrypted Central Hub storage -> fleet aggregation & UI."""
    from datetime import datetime
    from ops_scheduler import EdgeOpsScheduler

    sys.path.insert(0, str(REPO_ROOT / "central_hub"))
    from hub_db import HubDatabase
    from hub_ui import ADMIN_DASHBOARD_HTML
    from hub_vault import Vault

    today_str = datetime.now().strftime("%d.%m.%Y")
    fake_alerts = [
        {"timestamp": f"{today_str} 18:10:00", "camera_name": "Reyon 1", "status": "caught", "confidence": 0.91},
        {"timestamp": f"{today_str} 18:45:00", "camera_name": "Reyon 1", "status": "confirmed", "confidence": 0.87},
        {"timestamp": f"{today_str} 14:20:00", "camera_name": "Reyon 2", "status": "false_alarm", "confidence": 0.62, "false_alarm_reason": "Kendi Telefonu"},
        {"timestamp": f"{today_str} 19:05:00", "camera_name": "Reyon 1", "status": "pending", "confidence": 0.78},
    ]
    fake_cfg = {
        "store_name": "Pilot Yıldız Market",
        "avg_item_value_tl": 400.0,
        "vlm_check_enabled": True,
        "kvkk_blur_faces": True,
        "telegram_bot_token": "tok",
        "telegram_chat_id": "-1001",
        "sensitivity": 0.65,
        "sector": "market",
    }
    fake_stats = {
        "backend": "openvino-int8",
        "latency_ms": 18.4,
        "fps": 12.0,
        "analyze_fps": 11.8,
        "too_slow": False,
        "clip_ai": "active",
        "calibration": {"threshold_offset": 0.04},
        "camera_statuses": [
            {"name": "Reyon 1", "connected": True, "measured_fps": 12.1, "reconnect_count": 0, "downtime_sec": 0.0},
            {"name": "Reyon 2", "connected": True, "measured_fps": 11.9, "reconnect_count": 2, "downtime_sec": 14.0},
        ],
    }

    tmp_dir = Path(tempfile.mkdtemp(prefix="ghost_pilot_al_"))
    sched = EdgeOpsScheduler(
        get_config=lambda: fake_cfg,
        get_stats=lambda: fake_stats,
        get_alerts=lambda: fake_alerts,
        clean_records=lambda: 0,
        get_hwid=lambda: "HW-PILOT-1",
        models_dir=tmp_dir,
        alerts_dir=tmp_dir,
        notify_lifecycle=False,
    )
    pr = sched.build_pilot_report()
    assert pr["today"]["total"] == 4
    assert pr["today"]["confirmed"] == 2
    assert pr["today"]["false_alarms"] == 1
    assert pr["today"]["pending"] == 1
    assert pr["today"]["precision_pct"] == 66.7
    assert pr["today"]["est_saved_tl"] == 800.0
    assert pr["today"]["peak_window"] == "18:00-20:00"
    assert pr["last_7d"]["confirmed"] == 2 and len(pr["last_7d"]["daily_trend"]) == 7
    assert pr["false_alarm_causes"] == [{"cause": "Kendi Telefonu", "count": 1}]
    assert len(pr["by_camera"]) == 2 and pr["by_camera"][0]["confirmed_7d"] == 2
    assert pr["system_health"]["backend"] == "openvino-int8" and pr["system_health"]["kvkk_blur"] is True
    # Strict KVKK: ZERO image/face/video fields in pilot_report
    pr_txt = str(pr)
    assert "image" not in pr_txt.lower() and "base64" not in pr_txt.lower()

    # Store encrypted in Central Hub SQLite DB & verify fleet_pilot_summary
    td = Path(tempfile.mkdtemp(prefix="ghost_hub_pilot_"))
    db = HubDatabase(td / "hub.db", Vault(os.urandom(32).hex()))
    try:
        db.record_heartbeat({
            "hwid": "HW-PILOT-1",
            "store_name": "Pilot Yıldız Market",
            "license_id": "GP-PILOT1",
            "cameras_total": 2,
            "cameras_online": 2,
            "pilot_report": pr,
        })
        db.record_heartbeat({
            "hwid": "HW-PILOT-2",
            "store_name": "Pilot Güneş Market",
            "license_id": "GP-PILOT2",
            "cameras_total": 4,
            "cameras_online": 4,
            "pilot_report": {
                "today": {"date": today_str, "total": 2, "confirmed": 2, "false_alarms": 0, "pending": 0, "precision_pct": 100.0, "est_saved_tl": 700.0, "peak_window": "17:00-19:00"},
                "last_7d": {"total": 2, "confirmed": 2, "false_alarms": 0, "pending": 0, "precision_pct": 100.0, "est_saved_tl": 700.0, "peak_window": "17:00-19:00"},
                "false_alarm_reasons": [],
                "by_camera": [],
                "system_health": {"backend": "openvino-int8", "latency_ms": 15.0, "kvkk_blur": True},
            },
        })
        # Encrypted on disk: sensitive pilot text MUST NOT appear plaintext inside hub.db!
        raw_bytes = (td / "hub.db").read_bytes()
        assert b"Kendi Telefonu" not in raw_bytes and b"Reyon 1" not in raw_bytes

        stores = db.list_stores()
        st1 = next(s for s in stores if s["store_id"] == "HW-PILOT-1")
        assert st1["pilot_report"]["today"]["confirmed"] == 2
        assert st1["pilot_report"]["by_camera"][0]["name"] == "Reyon 1"

        fp = db.fleet_pilot_summary(stores)
        assert fp["reporting_stores"] == 2
        assert fp["confirmed_7d"] == 4
        assert fp["false_alarms_7d"] == 1
        assert fp["precision_pct"] == 80.0
        assert fp["est_saved_tl_7d"] == 1500.0
        assert fp["top_false_alarm_reasons"][0]["reason"] == "Kendi Telefonu"
    finally:
        db.close()

    # Verify Central Hub Web UI contains all 1-click Pilot Report controls & exports
    for tok in ("tab-pilot", "renderPilotTab", "openPilotModal", "pullLivePilotReport", "printPilotReport", "copyPilotWhatsapp", "downloadPilotJson", "exportPilotCsv", "push_pilot_report"):
        assert tok in ADMIN_DASHBOARD_HTML, f"Missing {tok} in hub_ui.py"


def test_dual_stream_rtsp_and_installer_int8_packaging():
    """Verify Hikvision/Dahua/Uniview/Reolink dual-stream derivation, fallback & INT8 installer entries."""
    from camera_adapter import LegacyCameraAdapter, build_ffmpeg_rtsp_options, derive_sub_stream_url

    assert derive_sub_stream_url("rtsp://admin:pass@192.168.1.10/Streaming/Channels/101") == "rtsp://admin:pass@192.168.1.10/Streaming/Channels/102"
    assert derive_sub_stream_url("rtsp://admin:pass@192.168.1.10/cam/realmonitor?channel=2&subtype=0") == "rtsp://admin:pass@192.168.1.10/cam/realmonitor?channel=2&subtype=1"
    assert derive_sub_stream_url("rtsp://10.0.0.5/media/video1") == "rtsp://10.0.0.5/media/video2"
    assert derive_sub_stream_url("rtsp://10.0.0.5/h264Preview_01_main") == "rtsp://10.0.0.5/h264Preview_01_sub"
    assert derive_sub_stream_url("0") is None
    assert "rtsp_transport;tcp" in build_ffmpeg_rtsp_options()

    cam = LegacyCameraAdapter("rtsp://admin:secret@192.168.1.50/Streaming/Channels/101", auto_sub_stream=True)
    assert cam.dual_stream_active is True
    assert cam.analysis_source.endswith("/Streaming/Channels/102")
    snap = cam.health_snapshot()
    assert snap["dual_stream_active"] is True and "secret" not in snap["analysis_source_safe"]

    iss = (AI_DIR.parent / "installer" / "GhostDetection.iss").read_text(encoding="utf-8")
    assert "yolo26n-pose_int8_openvino_model" in iss
    assert "shoplifting_model_int8_openvino_model" in iss
    assert "own_item_shield.py" in iss
    assert "pose_track_manager.py" in iss


def test_remote_logs_pull_signed_ota_rollback_and_hub_encrypted_backup():
    """End-to-end test for:
      1) Secret-scrubbed remote diagnostic log pull & encrypted Hub storage
      2) Ed25519-signed OTA Code ZIP apply + automatic rollback on bad syntax / failed check
      3) Hot encrypted SQLite Hub backup + PRAGMA integrity_check verification
      4) Domain-ready HubLink origin helper
    """
    import hashlib
    import io
    import zipfile
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    import hub_link
    from ops_scheduler import EdgeOpsScheduler
    from update_manager import UpdateRollbackManager
    import vendor_signing

    sys.path.insert(0, str(REPO_ROOT / "central_hub"))
    from backup_hub import read_last_backup_status, run_encrypted_backup
    from hub_db import HubDatabase
    from hub_ui import ADMIN_DASHBOARD_HTML
    from hub_vault import Vault
    from license_crypto import sign_ota_manifest

    # 1) Secret-scrubbed diagnostic logs
    tmp = Path(tempfile.mkdtemp(prefix="ghost_diag_logs_"))
    (tmp / "logs").mkdir(parents=True, exist_ok=True)
    (tmp / "alerts").mkdir(parents=True, exist_ok=True)
    (tmp / "logs" / "ghost_engine.log").write_text(
        "INFO ok rtsp://admin:SuperSecret99@192.168.1.9/cam\n"
        + "ERROR token=" + "123456789" + ":" + "AAHfakeTelegramTokenSecret12345678\n"
        + "WARNING normal line\n",
        encoding="utf-8",
    )
    sched = EdgeOpsScheduler(
        get_config=lambda: {"store_name": "Test Market"},
        get_stats=lambda: {"backend": "openvino-int8", "latency_ms": 14.2, "camera_statuses": []},
        get_alerts=lambda: [],
        clean_records=lambda: 0,
        get_hwid=lambda: "HW-LOG-1",
        models_dir=tmp,
        alerts_dir=tmp / "alerts",
        notify_lifecycle=False,
    )
    logs = sched.collect_diagnostic_logs(max_lines=50)
    joined = "\n".join(logs["lines"])
    assert logs["error_count"] == 1 and logs["warn_count"] == 1
    assert "SuperSecret99" not in joined and "AAHfakeTelegramTokenSecret" not in joined

    # Store encrypted in Central Hub DB + run encrypted hot backup
    td = Path(tempfile.mkdtemp(prefix="ghost_hub_bk_"))
    vault = Vault(os.urandom(32).hex())
    db = HubDatabase(td / "hub.db", vault)
    try:
        assert db.save_store_logs("HW-LOG-1", logs) is True
        raw_db = (td / "hub.db").read_bytes()
        assert b"WARNING normal line" not in raw_db
        got_logs = db.get_store_logs("HW-LOG-1")
        assert got_logs is not None and got_logs["error_count"] == 1

        bk_dir = td / "backups"
        bk_info = run_encrypted_backup(db_path=td / "hub.db", backup_dir=bk_dir, vault=vault)
        assert bk_info["ok"] is True and bk_info["verified"] is True
        assert read_last_backup_status(bk_dir)["file"] == bk_info["file"]
    finally:
        db.close()

    # 2) Ed25519-signed OTA Code Bundle apply + Automatic Rollback on broken Python syntax!
    ota_root = Path(tempfile.mkdtemp(prefix="ghost_ota_root_"))
    eng_dir = ota_root / "ai_engine"
    eng_dir.mkdir(parents=True, exist_ok=True)
    live_mod = eng_dir / "ota_sample.py"
    live_mod.write_text("VALUE = 1\n", encoding="utf-8")

    key = Ed25519PrivateKey.generate()
    seed_hex = key.private_bytes_raw().hex()
    pub_hex = key.public_key().public_bytes_raw().hex()
    old_hub_pub = vendor_signing.HUB_OTA_PUBLIC_KEY_HEX
    vendor_signing.HUB_OTA_PUBLIC_KEY_HEX = pub_hex
    try:
        mgr = UpdateRollbackManager(models_dir=eng_dir, data_root=ota_root / "data")

        # 2a) Valid signed OTA ZIP succeeds cleanly
        buf_ok = io.BytesIO()
        with zipfile.ZipFile(buf_ok, "w") as zf:
            zf.writestr("ai_engine/ota_sample.py", "VALUE = 2\n")
        raw_ok = buf_ok.getvalue()
        m_ok = sign_ota_manifest({
            "version": "2.7.1",
            "bundle": {"filename": "ok.zip", "url": "mem://ok", "sha256": hashlib.sha256(raw_ok).hexdigest()},
            "models": [],
        }, private_key_hex=seed_hex)
        res_ok = mgr.apply_manifest(m_ok, fetch_bytes=lambda _: raw_ok)
        assert res_ok["ok"] is True and res_ok["restart_required"] is True
        assert "VALUE = 2" in live_mod.read_text(encoding="utf-8")

        # 2b) Broken Python syntax inside signed OTA ZIP -> REJECTED before live overwrite & auto-rolled back!
        buf_bad = io.BytesIO()
        with zipfile.ZipFile(buf_bad, "w") as zf:
            zf.writestr("ai_engine/ota_sample.py", "def broken(:\n")
        raw_bad = buf_bad.getvalue()
        m_bad = sign_ota_manifest({
            "version": "2.7.2",
            "bundle": {"filename": "bad.zip", "url": "mem://bad", "sha256": hashlib.sha256(raw_bad).hexdigest()},
            "models": [],
        }, private_key_hex=seed_hex)
        res_bad = mgr.apply_manifest(m_bad, fetch_bytes=lambda _: raw_bad)
        assert res_bad["ok"] is False and res_bad["rolled_back"] is True
        assert "VALUE = 2" in live_mod.read_text(encoding="utf-8")

        # 2c) Path traversal attempt blocked strictly!
        buf_evil = io.BytesIO()
        with zipfile.ZipFile(buf_evil, "w") as zf:
            zf.writestr("../../evil.exe", b"MZ")
        raw_evil = buf_evil.getvalue()
        m_evil = sign_ota_manifest({
            "version": "2.7.3",
            "bundle": {"filename": "evil.zip", "url": "mem://evil", "sha256": hashlib.sha256(raw_evil).hexdigest()},
            "models": [],
        }, private_key_hex=seed_hex)
        res_evil = mgr.apply_manifest(m_evil, fetch_bytes=lambda _: raw_evil)
        assert res_evil["ok"] is False
    finally:
        vendor_signing.HUB_OTA_PUBLIC_KEY_HEX = old_hub_pub

    # 3) Domain-ready HubLink origin helper + UI tokens
    assert hub_link.default_hub_origin("hub.ghostdetection.com") == "https://hub.ghostdetection.com"
    assert hub_link.default_hub_origin("93.177.102.28") == "http://93.177.102.28"
    for tok in ("logsModal", "openLogsModal", "pullLiveLogs", "publishOtaBundle", "runHubBackupNow", "ota_check"):
        assert tok in ADMIN_DASHBOARD_HTML, f"Missing {tok} in hub_ui.py"


