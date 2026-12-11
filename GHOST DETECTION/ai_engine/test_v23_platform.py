"""Ghost Detection Pro v2.3.0 Platform, Security, RBAC, License, Backup, Update & Video Lab Tests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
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
from auth_rbac import DEFAULT_ADMIN_PASS, DEFAULT_ADMIN_USER, DEFAULT_STAFF_PASS, DEFAULT_STAFF_USER, RBACAuditManager
from backup_restore import BackupRestoreManager
from calibration_advisor import CalibrationAdvisor
from fleet_manager import MultiStoreFleetManager
from health_monitor import MissedEventStore, build_service_health, build_store_camera_performance_report, run_step_by_step_diagnostics
from license_manager import LicenseLedger, generate_signed_license_key, verify_signed_license_key
from store_calibrator import StoreAutoCalibrator
from system_setup import PairedDeviceManager
from update_manager import UpdateRollbackManager
from version import APP_VERSION
from video_lab import VideoLabManager


def test_single_source_version_consistency() -> None:
    ver_file = (APP_ROOT / "VERSION").read_text(encoding="utf-8").strip()
    assert ver_file == APP_VERSION == STORAGE_VERSION == "2.3.0"

    iss = (APP_ROOT / "installer" / "GhostDetection.iss").read_text(encoding="utf-8")
    assert f'#define MyAppVersion "{APP_VERSION}"' in iss

    main_cpp = (APP_ROOT / "ghost_detection_cpp" / "src" / "main.cpp").read_text(encoding="utf-8")
    assert f'kAppVersionW = L"{APP_VERSION}"' in main_cpp

    pubspec = (APP_ROOT / "ghost_mobile_app" / "pubspec.yaml").read_text(encoding="utf-8")
    assert re.search(rf"^version:\s*{re.escape(APP_VERSION)}\+", pubspec, re.M)
    print(f"TEST_VERSION_CONSISTENCY_OK: {APP_VERSION}")


def test_mobile_pair_qr_prefers_public_tunnel() -> None:
    with tempfile.TemporaryDirectory() as td:
        mgr = PairedDeviceManager(Path(td))
        info = mgr.get_pair_info(
            port=8080,
            tunnel_url="https://store-abc.trycloudflare.com",
            store_id="store-test",
        )
        assert info["remote_ready"] is True
        assert info["mobile_url"].startswith("https://store-abc.trycloudflare.com/mobile?")
        assert "pair=" in info["mobile_url"]
        assert "lan=http%3A%2F%2F" in info["mobile_url"]
        assert "store=store-test" in info["mobile_url"]

        local_info = mgr.get_pair_info(port=8080, tunnel_url="", store_id="store-test")
        assert local_info["remote_ready"] is False
        assert local_info["mobile_url"].startswith(f"http://{local_info['lan_ip']}:8080/mobile?")
    print("TEST_MOBILE_QR_REMOTE_AND_LAN_URLS_OK")


def test_rbac_auth_and_audit_log() -> None:
    with tempfile.TemporaryDirectory() as td:
        mgr = RBACAuditManager(Path(td))
        assert mgr.authenticate(DEFAULT_ADMIN_USER, "wrong_pass") is None
        admin_s = mgr.authenticate(DEFAULT_ADMIN_USER, DEFAULT_ADMIN_PASS)
        assert admin_s is not None and admin_s["role"] == "admin"
        assert mgr.verify_session(admin_s["token"])["username"] == "admin"

        staff_s = mgr.authenticate(DEFAULT_STAFF_USER, DEFAULT_STAFF_PASS)
        assert staff_s is not None and staff_s["role"] == "staff"
        assert mgr.has_permission("admin", "license_manage") is True
        assert mgr.has_permission("staff", "license_manage") is False
        assert mgr.has_permission("staff", "alert_feedback") is True

        up = mgr.upsert_user("guvenlik1", "Mehmet K.", "staff", password="StrongPass1", actor="admin")
        assert up["ok"] is True
        assert mgr.authenticate("guvenlik1", "StrongPass1") is not None

        audit = mgr.list_audit(limit=20)
        actions = [e["action"] for e in audit]
        assert "auth.login_failed" in actions
        assert "auth.login" in actions
        assert "user.upsert" in actions
    print("TEST_RBAC_AND_AUDIT_OK")


def test_customer_license_generation_verification_and_revocation() -> None:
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
        tampered = key[:-1] + ("0" if key[-1] != "0" else "1")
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
        created = bak_mgr.create_backup_bytes(include_media=False, source_hwid="GHOST-SRC-0001")
        assert created["ok"] is True and created["size_bytes"] > 500
        zbytes = created["bytes"]

        # Corrupt ZIP must be rejected
        dst_mgr = BackupRestoreManager(data_root=dst_root)
        assert dst_mgr.restore_backup_zip(b"not-a-zip")["ok"] is False

        # Real restore into clean new-PC directory
        res = dst_mgr.restore_backup_zip(zbytes, create_safety_backup=False)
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

        # 1) Valid update succeeds
        new_bytes = b'{"version": 2, "bias": 0.15}'
        new_file = root / "new_fw.json"
        new_file.write_bytes(new_bytes)
        res_ok = upd.apply_manifest(
            {
                "model_manifest_version": "2026.12.2",
                "models": [{"filename": "fusion_weights.json", "url": str(new_file), "sha256": hashlib.sha256(new_bytes).hexdigest()}],
            },
            verify_after=lambda: True,
        )
        assert res_ok["ok"] is True and target.read_bytes() == new_bytes

        # 2) Failing post-update verification MUST automatically roll back to previous bytes!
        broken_bytes = b'{"version": 3, "bias": 999.0}'
        broken_file = root / "broken_fw.json"
        broken_file.write_bytes(broken_bytes)
        res_fail = upd.apply_manifest(
            {
                "model_manifest_version": "2026.12.3",
                "models": [{"filename": "fusion_weights.json", "url": str(broken_file), "sha256": hashlib.sha256(broken_bytes).hexdigest()}],
            },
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
        fleet.register_store("GHOST-SUBE-02", "Kadıköy Şube", "İstanbul")
        fleet.ingest_heartbeat("GHOST-SUBE-02", {"store_name": "Kadıköy Şube", "cameras_online": 4, "cameras_total": 4, "analyze_fps": 14.5})
        push = fleet.push_store_config("GHOST-SUBE-02", {"sensitivity_tier": "high"})
        assert push["ok"] is True and push["desired_config_rev"] == 1
        stores = fleet.list_stores()
        assert stores[0]["video_transport"] == "local_only" and stores[0]["status"] == "online"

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
    assert rt_py.is_file()
    port = 18766
    base = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory() as td:
        data_root = Path(td)
        env = {
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
            "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
            "TEMP": td,
            "TMP": td,
            "PATH": "",
            "GHOST_DATA_DIR": str(data_root),
            "GHOST_NO_AUTOSTART": "1",
        }
        proc = subprocess.Popen(
            [str(rt_py), "-I", str(ENGINE_DIR / "server.py"), str(port)],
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

            # Staff login -> 403 on admin routes
            s_staff = requests.Session()
            r_sl = s_staff.post(f"{base}/api/auth/login", json={"username": DEFAULT_STAFF_USER, "password": DEFAULT_STAFF_PASS}, timeout=2.0)
            assert r_sl.status_code == 200 and r_sl.json()["session"]["role"] == "staff"
            assert s_staff.get(f"{base}/api/admin/licenses", timeout=2.0).status_code == 403
            assert s_staff.get(f"{base}/api/health/detailed", timeout=2.0).status_code == 200

            # Admin login with Sm107138uu -> 200 on ALL admin endpoints!
            s_adm = requests.Session()
            r_al = s_adm.post(f"{base}/api/auth/login", json={"username": DEFAULT_ADMIN_USER, "password": DEFAULT_ADMIN_PASS}, timeout=2.0)
            assert r_al.status_code == 200 and r_al.json()["session"]["role"] == "admin"

            r_lic = s_adm.post(f"{base}/api/admin/licenses/issue", json={"customer_name": "Canlı Test Market", "store_name": "Şube 1", "tier": "PRO"}, timeout=2.0)
            assert r_lic.status_code == 200 and r_lic.json()["license"]["license_key"].startswith("GP-PRO-")

            assert s_adm.get(f"{base}/api/diagnostics", timeout=2.0).status_code == 200
            assert s_adm.get(f"{base}/api/reports/performance", timeout=2.0).status_code == 200
            assert s_adm.get(f"{base}/api/calibration/proposal", timeout=2.0).status_code == 200
            assert s_adm.get(f"{base}/api/admin/fleet/stores", timeout=2.0).status_code == 200
            r_bak = s_adm.post(f"{base}/api/admin/backups/create", timeout=5.0)
            assert r_bak.status_code == 200 and len(r_bak.content) > 400
            r_aud = s_adm.get(f"{base}/api/admin/audit", timeout=2.0)
            assert r_aud.status_code == 200 and len(r_aud.json()["entries"]) >= 2

            tok = load_or_create_api_token(data_root)
            assert requests.post(f"{base}/shutdown", headers={"X-Ghost-Token": tok}, timeout=2.0).status_code == 200
            assert proc.wait(timeout=4.0) == 0
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=3.0)
    print("TEST_LIVE_HTTP_V23_ADMIN_RBAC_OK")


if __name__ == "__main__":
    test_single_source_version_consistency()
    test_rbac_auth_and_audit_log()
    test_customer_license_generation_verification_and_revocation()
    test_backup_and_verified_cross_pc_restore()
    test_update_and_automatic_rollback()
    test_calibration_proposal_apply_and_rollback()
    test_fleet_health_and_video_lab()
    test_live_http_v23_admin_rbac_and_endpoints()
    print("ALL_V23_PLATFORM_TESTS_PASSED")
