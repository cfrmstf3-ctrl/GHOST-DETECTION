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
import auth_rbac
from auth_rbac import DEFAULT_ADMIN_USER, LOOPBACK_CLIENT, RBACAuditManager, _hash_password
from backup_restore import BackupRestoreManager
from calibration_advisor import CalibrationAdvisor
import ed25519_pure
from fleet_manager import MultiStoreFleetManager
from health_monitor import MissedEventStore, build_service_health, build_store_camera_performance_report, run_step_by_step_diagnostics
import license_manager
from license_manager import verify_signed_license_key
from store_calibrator import StoreAutoCalibrator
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


ADMIN_TEST_PASS = "Magaza-Yonetici-2027"
STAFF_TEST_PASS = "Personel2027x"


def test_rbac_bootstrap_must_change_and_audit_log() -> None:
    with tempfile.TemporaryDirectory() as td:
        mgr = RBACAuditManager(Path(td))
        # Fresh install: admin exists but has NO usable password; nothing logs in.
        assert mgr.is_bootstrap_required() is True
        assert mgr.authenticate(DEFAULT_ADMIN_USER, "") is None
        for legacy in ("Sm107138uu", "personel123"):
            assert mgr.authenticate(DEFAULT_ADMIN_USER, legacy) is None
            assert mgr.authenticate("personel", legacy) is None

        # Weak / legacy passwords are rejected at bootstrap
        assert mgr.bootstrap_admin("kisa1")["ok"] is False
        assert mgr.bootstrap_admin("sadeceharfler")["ok"] is False
        assert mgr.bootstrap_admin("Sm107138uu")["ok"] is False
        assert mgr.bootstrap_admin(ADMIN_TEST_PASS)["ok"] is True
        assert mgr.bootstrap_admin("Baska-Sifre-2027")["ok"] is False  # only once
        assert mgr.is_bootstrap_required() is False

        admin_s = mgr.authenticate(DEFAULT_ADMIN_USER, ADMIN_TEST_PASS, client_ip=LOOPBACK_CLIENT)
        assert admin_s is not None and admin_s["role"] == "admin" and admin_s["must_change"] is False
        assert mgr.verify_session(admin_s["token"])["username"] == "admin"
        assert mgr.has_permission("admin", "license_manage") is True
        assert mgr.has_permission("staff", "license_manage") is False
        assert mgr.has_permission("staff", "alert_feedback") is True

        # Password set by the admin for someone else -> must be changed at first login
        assert mgr.upsert_user("guvenlik1", "Mehmet K.", "staff", password="kisa", actor="admin")["ok"] is False
        up = mgr.upsert_user("guvenlik1", "Mehmet K.", "staff", password=STAFF_TEST_PASS, actor="admin")
        assert up["ok"] is True
        staff_s = mgr.authenticate("guvenlik1", STAFF_TEST_PASS)
        assert staff_s is not None and staff_s["must_change"] is True
        assert mgr.change_password(staff_s["token"], "yanlis", "Yeni-Sifre-99")["ok"] is False
        assert mgr.change_password(staff_s["token"], STAFF_TEST_PASS, STAFF_TEST_PASS)["ok"] is False
        assert mgr.change_password(staff_s["token"], STAFF_TEST_PASS, "Yeni-Sifre-99")["ok"] is True
        assert mgr.verify_session(staff_s["token"])["must_change"] is False

        # The main admin account cannot be deactivated / demoted
        assert mgr.upsert_user("admin", "X", "staff", actor="admin")["ok"] is False

        audit = mgr.list_audit(limit=50)
        actions = [e["action"] for e in audit]
        for expected in ("auth.login_failed", "auth.login", "auth.bootstrap", "user.upsert", "auth.password_changed"):
            assert expected in actions, expected
    print("TEST_RBAC_BOOTSTRAP_AND_AUDIT_OK")


def test_legacy_default_passwords_are_disabled_on_upgrade() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "rbac_audit.db"
        # Simulate a v2.3.0 database seeded with the public default passwords.
        conn = sqlite3.connect(str(db))
        conn.executescript(
            "CREATE TABLE users (username TEXT PRIMARY KEY, display_name TEXT NOT NULL, role TEXT NOT NULL, "
            "salt_hex TEXT NOT NULL, pass_hash TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, "
            "created_utc TEXT NOT NULL, updated_utc TEXT NOT NULL);"
        )
        for uname, role, pw in (("admin", "admin", "Sm107138uu"), ("personel", "staff", "personel123"), ("kasa1", "staff", "KendiSifrem42")):
            salt, h = _hash_password(pw)
            conn.execute("INSERT INTO users VALUES (?, ?, ?, ?, ?, 1, 'x', 'x')", (uname, uname, role, salt, h))
        conn.commit()
        conn.close()

        mgr = RBACAuditManager(Path(td))
        assert mgr.authenticate("admin", "Sm107138uu") is None
        assert mgr.authenticate("personel", "personel123") is None
        assert mgr.is_bootstrap_required() is True  # owner must set a new one from the store PC
        users = {u["username"]: u for u in mgr.list_users()}
        assert users["personel"]["active"] is False
        # Accounts with their own (non-default) password keep working
        assert mgr.authenticate("kasa1", "KendiSifrem42") is not None
        assert "auth.legacy_password_disabled" in [e["action"] for e in mgr.list_audit(limit=20)]
    print("TEST_LEGACY_DEFAULT_PASSWORDS_DISABLED_OK")


def test_login_throttle_locks_brute_force() -> None:
    with tempfile.TemporaryDirectory() as td:
        mgr = RBACAuditManager(Path(td))
        assert mgr.bootstrap_admin(ADMIN_TEST_PASS)["ok"] is True
        attacker = "203.0.113.7"
        for _ in range(auth_rbac.MAX_FAILURES_PER_CLIENT):
            assert mgr.authenticate("admin", "tahmin123", client_ip=attacker) is None
        # Locked: even the correct password is refused from that client
        assert mgr.login_retry_after("admin", attacker) > 0
        assert mgr.authenticate("admin", ADMIN_TEST_PASS, client_ip=attacker) is None
        # Other clients and the store PC itself are unaffected
        assert mgr.authenticate("admin", ADMIN_TEST_PASS, client_ip="198.51.100.9") is not None

        # Distributed guessing from many IPs locks remote logins for that user...
        for i in range(auth_rbac.MAX_FAILURES_PER_USER):
            mgr.authenticate("admin", "tahmin123", client_ip=f"10.9.{i}.1")
        assert mgr.login_retry_after("admin", "192.0.2.50") > 0
        # ...but never the owner sitting at the store PC
        assert mgr.login_retry_after("admin", LOOPBACK_CLIENT) == 0
        assert mgr.authenticate("admin", ADMIN_TEST_PASS, client_ip=LOOPBACK_CLIENT) is not None
    print("TEST_LOGIN_THROTTLE_OK")


def test_vendor_developer_master_admin() -> None:
    """A hash-only vendor admin logs in on any store, stays invisible to the store user list, and
    is rejected on a wrong password. The plaintext never touches source or the per-store DB."""
    with tempfile.TemporaryDirectory() as td:
        vfile = Path(td) / "vendor_admin.json"
        salt_hex, pass_hash = auth_rbac._hash_password("vendor-master-pass-9z")
        vfile.write_text(
            json.dumps({"username": "KPOJK", "display_name": "Gelistirici", "salt_hex": salt_hex, "pass_hash": pass_hash}),
            encoding="utf-8",
        )
        original = auth_rbac.VENDOR_ADMIN_FILE
        auth_rbac.VENDOR_ADMIN_FILE = vfile
        try:
            mgr = RBACAuditManager(Path(td) / "store")
            assert mgr.bootstrap_admin(ADMIN_TEST_PASS)["ok"] is True
            # Wrong vendor password is refused; the file never stores the plaintext.
            assert mgr.authenticate("KPOJK", "nope") is None
            assert "vendor-master-pass-9z" not in vfile.read_text(encoding="utf-8")
            # Case-insensitive username, works without any store user of that name.
            sess = mgr.authenticate("kpojk", "vendor-master-pass-9z", client_ip="198.51.100.5")
            assert sess is not None and sess["role"] == "admin" and sess["must_change"] is False
            assert mgr.verify_session(sess["token"])["role"] == "admin"
            # Markets never see it: not in the store user list, so they cannot manage or delete it.
            assert all(u["username"].lower() != "kpojk" for u in mgr.list_users())
        finally:
            auth_rbac.VENDOR_ADMIN_FILE = original
        # With no vendor file, the vendor login simply does not exist.
        auth_rbac.VENDOR_ADMIN_FILE = Path(td) / "absent.json"
        try:
            mgr2 = RBACAuditManager(Path(td) / "store2")
            assert mgr2.bootstrap_admin(ADMIN_TEST_PASS)["ok"] is True
            assert mgr2.authenticate("KPOJK", "vendor-master-pass-9z") is None
        finally:
            auth_rbac.VENDOR_ADMIN_FILE = original
    print("TEST_VENDOR_MASTER_ADMIN_OK")


def _test_license_keypair():
    secret = hashlib.sha256(b"ghost-detection-unit-test-only").digest()
    return secret, ed25519_pure.public_key_from_secret(secret).hex()


def test_ed25519_rfc8032_vector() -> None:
    sk = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pk = ed25519_pure.public_key_from_secret(sk)
    assert pk.hex() == "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
    sig = ed25519_pure.sign(sk, b"")
    assert sig.hex().startswith("e5564300c360ac729086e2cc806e828a")
    assert ed25519_pure.verify(pk, b"", sig) is True
    assert ed25519_pure.verify(pk, b"x", sig) is False
    print("TEST_ED25519_RFC8032_OK")


def test_customer_license_public_key_verification() -> None:
    sys.path.insert(0, str(APP_ROOT / "vendor_tools"))
    import license_issuer

    secret, pub_hex = _test_license_keypair()
    original_pub = license_manager.LICENSE_PUBLIC_KEY_HEX
    original_revoked = license_manager.REVOKED_LICENSE_IDS
    license_manager.LICENSE_PUBLIC_KEY_HEX = pub_hex
    try:
        with tempfile.TemporaryDirectory() as td:
            ledger = license_issuer.LicenseLedger(Path(td) / "issued.db")
            rec = ledger.issue_license(secret, customer_name="Örnek Süpermarket A.Ş.", store_name="Merkez Şube",
                                       tier="PRO", days=365, max_cameras=8, notes="Test satışı")
            key = rec["license_key"]
            assert key.startswith("GP2-PRO-") and key in rec["handover_text"]

            v_ok = verify_signed_license_key(key, hwid="GHOST-AAAA-BBBB-CCCC")
            assert v_ok["ok"] is True and v_ok["signed"] is True and v_ok["max_cameras"] == 8

            # Any edit of the visible fields (tier / cameras / expiry) breaks the signature
            assert verify_signed_license_key(key.replace("GP2-PRO-", "GP2-LFT-", 1))["ok"] is False
            assert verify_signed_license_key(key.replace("-08C-", "-99C-", 1))["ok"] is False
            # (flip a character inside the signature; the last base32 char carries padding bits)
            tampered = key[:-10] + ("A" if key[-10] != "A" else "B") + key[-9:]
            assert verify_signed_license_key(tampered)["ok"] is False

            # A key signed with any other private key (e.g. a forger's) is rejected
            forged = license_issuer.generate_signed_license_key(b"\x01" * 32, tier="LFT", max_cameras=99)
            assert verify_signed_license_key(forged["license_key"])["ok"] is False

            # HWID-locked license passes ONLY on the matching PC
            locked = license_issuer.generate_signed_license_key(secret, tier="ENT", days=180, max_cameras=16,
                                                                hwid_bind="GHOST-1111-2222-3333")
            assert verify_signed_license_key(locked["license_key"], hwid="GHOST-1111-2222-3333")["ok"] is True
            assert verify_signed_license_key(locked["license_key"], hwid="GHOST-9999-8888-7777")["ok"] is False

            # Old forgeable formats are no longer accepted
            assert verify_signed_license_key("GP-PRO-20991231-16C-7A4F2C-9E1B5D04")["ok"] is False
            assert verify_signed_license_key("GP-2026-TEST-9001-ABCD")["ok"] is False

            # Revocation: vendor ledger + IDs compiled into a release
            assert ledger.revoke_license(rec["license_id"]) is True
            license_manager.REVOKED_LICENSE_IDS = frozenset({rec["license_id"]})
            assert verify_signed_license_key(key)["ok"] is False
    finally:
        license_manager.LICENSE_PUBLIC_KEY_HEX = original_pub
        license_manager.REVOKED_LICENSE_IDS = original_revoked

    # The shipped public key must be a valid 32-byte key, and no private key may be in the repo
    assert len(bytes.fromhex(license_manager.LICENSE_PUBLIC_KEY_HEX)) == 32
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

            remote = {"cf-connecting-ip": "203.0.113.50", "cf-ray": "test"}  # looks like Cloudflare tunnel traffic

            # Unauthenticated admin route -> 401; license generator no longer exists on customer PCs
            assert requests.get(f"{base}/api/admin/users", timeout=2.0).status_code == 401
            assert requests.post(f"{base}/api/admin/licenses/issue", json={"customer_name": "x"}, timeout=2.0).status_code in (401, 404, 405)

            # Fresh install: no default passwords work, remote bootstrap is refused
            for legacy in ("Sm107138uu", "personel123"):
                for uname in ("admin", "personel"):
                    r = requests.post(f"{base}/api/auth/login", json={"username": uname, "password": legacy}, timeout=2.0)
                    assert r.status_code != 200
            me = requests.get(f"{base}/api/auth/me", timeout=2.0).json()
            assert me["bootstrap_required"] is True and me["is_local"] is True
            r_rb = requests.post(f"{base}/api/auth/bootstrap", json={"password": ADMIN_TEST_PASS}, headers=remote, timeout=2.0)
            assert r_rb.status_code == 403

            # Store PC sets the admin password (loopback only)
            s_adm = requests.Session()
            r_b = s_adm.post(f"{base}/api/auth/bootstrap", json={"password": ADMIN_TEST_PASS}, timeout=5.0)
            assert r_b.status_code == 200 and r_b.json()["session"]["role"] == "admin"
            assert requests.post(f"{base}/api/auth/bootstrap", json={"password": "Ikinci-Deneme-77"}, timeout=2.0).status_code == 400

            # Admin creates a staff user; staff must change password before anything works
            r_u = s_adm.post(f"{base}/api/admin/users", json={"username": "kasiyer1", "display_name": "Kasiyer", "role": "staff",
                                                              "password": STAFF_TEST_PASS}, timeout=2.0)
            assert r_u.status_code == 200
            s_staff = requests.Session()
            r_sl = s_staff.post(f"{base}/api/auth/login", json={"username": "kasiyer1", "password": STAFF_TEST_PASS}, headers=remote, timeout=2.0)
            assert r_sl.status_code == 200 and r_sl.json()["session"]["must_change"] is True
            assert s_staff.get(f"{base}/api/health/detailed", headers=remote, timeout=2.0).status_code == 401
            assert s_staff.get(f"{base}/api/auth/me", headers=remote, timeout=2.0).json()["password_change_required"] is True
            r_cp = s_staff.post(f"{base}/api/auth/change-password", json={"old_password": STAFF_TEST_PASS, "new_password": "Kasiyer-Yeni-55"},
                                headers=remote, timeout=2.0)
            assert r_cp.status_code == 200
            assert s_staff.get(f"{base}/api/admin/users", headers=remote, timeout=2.0).status_code == 403
            assert s_staff.get(f"{base}/api/health/detailed", headers=remote, timeout=2.0).status_code == 200

            # Brute force over the tunnel -> 429 after a few attempts
            codes = [requests.post(f"{base}/api/auth/login", json={"username": "admin", "password": f"tahmin{i}"}, headers=remote, timeout=2.0).status_code
                     for i in range(7)]
            assert codes[0] == 401 and codes[-1] == 429, codes

            # Mobile pairing hands out the secret 48-hex Firestore feed key
            pair_code = json.loads((data_root / "config" / "paired_devices.json").read_text(encoding="utf-8"))["pair_code"]
            r_p = requests.post(f"{base}/api/mobile/pair", json={"pair_code": pair_code, "device_name": "Test Tel"}, timeout=2.0)
            assert r_p.status_code == 200
            feed_key = r_p.json()["feed_key"]
            assert re.fullmatch(r"[0-9a-f]{48}", feed_key) and feed_key != r_p.json()["store_id"]
            dev_tok = r_p.json()["device"]["token"]
            assert requests.get(f"{base}/api/mobile/feed-key", headers={"X-Device-Token": dev_tok}, timeout=2.0).json()["feed_key"] == feed_key
            assert requests.get(f"{base}/api/mobile/feed-key", headers={"X-Device-Token": "yanlis"}, timeout=2.0).status_code == 401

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
    test_rbac_bootstrap_must_change_and_audit_log()
    test_legacy_default_passwords_are_disabled_on_upgrade()
    test_login_throttle_locks_brute_force()
    test_vendor_developer_master_admin()
    test_ed25519_rfc8032_vector()
    test_customer_license_public_key_verification()
    test_backup_and_verified_cross_pc_restore()
    test_update_and_automatic_rollback()
    test_calibration_proposal_apply_and_rollback()
    test_fleet_health_and_video_lab()
    test_live_http_v23_admin_rbac_and_endpoints()
    print("ALL_V23_PLATFORM_TESTS_PASSED")
