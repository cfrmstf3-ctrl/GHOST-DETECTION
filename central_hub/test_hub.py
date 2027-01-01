"""Unit tests for Ghost Central Hub (fleet, licences, quota, backups, and that everything private is encrypted)."""

from __future__ import annotations

import base64
import contextlib
import http.client
import io
import json
import os
import shutil
import socket
import sqlite3
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hub_server
import hub_vault
from hub_db import HubDatabase, nothing_lost
from hub_server import HubContext, make_handler
from hub_tls import BrowserTLS, _make_certificate
from hub_vault import Vault
from license_crypto import issue_signed_license

SEED = "11" * 32  # signs the licences of these tests
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"GIZLI-VIDEO" * 200
JPG = b"\xff\xd8\xff\xe0" + b"GIZLI-RESIM" * 50 + b"\xff\xd9"
ADMIN = {"Authorization": "Bearer TestAdminPassword99!"}


def _public_key(seed: str) -> str:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(seed)).public_key().public_bytes_raw().hex()


class HubTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ghost_hub_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.vault = Vault("22" * 32)
        self.db = HubDatabase(self.tmp / "hub.db", self.vault)
        self.ctx = HubContext(self.db, admin_password="TestAdminPassword99!", session_secret="a" * 64)
        self.ctx.vlm_caller = lambda frames, note, esc, dist: {
            "ok": True,
            "provider": "mock-gemini",
            "escalated": False,
            "verdict": "theft",
            "confidence": 0.91,
            "reason_tr": "Mock dogrulama",
        }
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.ctx))
        self.port = self.srv.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        trust = mock.patch("license_crypto.GP2_BILLING_PUBLIC_KEY_HEX", _public_key(SEED))
        trust.start()
        self.addCleanup(trust.stop)

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.db.close()

    def _req(self, path: str, method: str = "GET", body=None, headers=None):
        hdrs = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8") or "{}")

    def _licence(self) -> str:
        return issue_signed_license(tier="PRO", private_key_hex=SEED)["license_key"]

    def _back_up(self, key: str, clip_id: str = "ev_test_01", hwid: str = "STOREHWID0003", **more):
        return self._req("/api/evidence/upload", "POST", {
            "clip_id": clip_id, "hwid": hwid, "license_key": key, "store_name": "Kadikoy Subesi", "camera_name": "Reyon 2",
            "reason": "Urun cebe alindi", "confidence": 0.94, "video_b64": base64.b64encode(MP4).decode("ascii"),
            "thumb_b64": base64.b64encode(JPG).decode("ascii"), **more,
        })


class CentralHubTests(HubTestCase):
    def test_fleet_heartbeat_and_offline_detection(self) -> None:
        code, d = self._req("/api/heartbeat", "POST", {
            "hwid": "STOREHWID0001",
            "store_name": "Yildiz Market",
            "license_id": "ABC123",
            "cameras_total": 4,
            "cameras_online": 4,
            "fps": 12.5,
            "alerts_today": 2,
            "visitors_today": 180,
        })
        self.assertEqual(code, 200)
        self.assertTrue(d["ok"])
        stores = self.db.list_stores(offline_sec=180.0)
        self.assertEqual(len(stores), 1)
        self.assertTrue(stores[0]["online"])
        self.assertEqual(stores[0]["store_name"], "Yildiz Market")

    def test_persistent_vlm_quota_and_remote_revoke(self) -> None:
        # Anonymous VLM rejected with 401
        code, _ = self._req("/api/vlm/verify", "POST", {"frames_b64": ["A" * 200]})
        self.assertEqual(code, 401)

        # Register HWID license with tight daily quota = 2 via admin Bearer auth
        code, created = self._req("/admin/api/license/create", "POST", {
            "store_name": "Merkez Subesi",
            "license_key_or_id": "LIC999",
            "hwid": "STOREHWID0002",
            "tier": "PRO",
            "daily_vlm_limit": 2,
        }, headers=ADMIN)
        self.assertEqual(code, 200)
        self.assertEqual(created["license"]["license_id"], "LIC999")

        vhdr = {"User-Agent": "GhostDetectionPro-VLM/2.4"}
        vbody = {"hwid": "STOREHWID0002", "frames_b64": ["B" * 250], "distant_cctv": True}
        # Call 1 & 2 succeed
        c1, d1 = self._req("/api/vlm/verify", "POST", vbody, headers=vhdr)
        c2, d2 = self._req("/api/vlm/verify", "POST", vbody, headers=vhdr)
        self.assertEqual(c1, 200)
        self.assertEqual(c2, 200)
        self.assertEqual(d2["quota"]["used"], 2)

        # Call 3 hits persistent SQLite daily quota -> 429
        c3, d3 = self._req("/api/vlm/verify", "POST", vbody, headers=vhdr)
        self.assertEqual(c3, 429)
        self.assertEqual(d3["error"], "daily_quota_exceeded")

        # Increase quota and then remotely suspend -> immediately blocked with 403!
        self._req("/admin/api/license/quota", "POST", {"license_id": "LIC999", "daily_vlm_limit": 10}, headers=ADMIN)
        self._req("/admin/api/license/status", "POST", {"license_id": "LIC999", "status": "suspended", "reason": "Odeme gecikti"}, headers=ADMIN)
        c4, d4 = self._req("/api/vlm/verify", "POST", vbody, headers=vhdr)
        self.assertEqual(c4, 403)
        self.assertEqual(d4["error"], "license_suspended")
        self.assertEqual(d4["reason"], "Odeme gecikti")

        # License sync also reflects suspended -> 403
        cs, ds = self._req("/api/license/sync", "POST", {"license_id": "LIC999", "hwid": "STOREHWID0002"})
        self.assertEqual(cs, 403)
        self.assertEqual(ds["status"], "suspended")

        # Reactivate -> immediately allowed again!
        self._req("/admin/api/license/status", "POST", {"license_id": "LIC999", "status": "active"}, headers=ADMIN)
        c5, d5 = self._req("/api/vlm/verify", "POST", vbody, headers=vhdr)
        self.assertEqual(c5, 200)
        self.assertTrue(d5["available"])

    def test_dynamic_gemini_pool_auto_split_and_pinned_override(self) -> None:
        """Global Gemini daily pool auto-splits across active licenses while honoring pinned overrides."""
        for lid, hwid, lim in (("DEVPC", "DEVHWID0001", 40), ("MKT1", "MKTHWID0001", 250), ("MKT2", "MKTHWID0002", 250)):
            code, _ = self._req("/admin/api/license/create", "POST", {
                "store_name": lid,
                "license_key_or_id": lid,
                "hwid": hwid,
                "tier": "PRO",
                "daily_vlm_limit": lim,
            }, headers=ADMIN)
            self.assertEqual(code, 200)

        code, res = self._req("/admin/api/settings", "POST", {
            "gemini_global_daily_limit": 100,
            "gemini_auto_split": True,
            "gemini_pinned_licenses": "DEVPC",
        }, headers=ADMIN)
        self.assertEqual(code, 200)
        pool = res["vlm_pool"]
        self.assertTrue(pool["enabled"])
        self.assertEqual(pool["by_license"]["DEVPC"], 40)
        self.assertEqual(pool["by_license"]["MKT1"], 30)
        self.assertEqual(pool["by_license"]["MKT2"], 30)

        vhdr = {"User-Agent": "GhostDetectionPro-VLM/2.4"}
        c1, d1 = self._req("/api/vlm/verify", "POST", {"hwid": "MKTHWID0001", "frames_b64": ["B" * 250]}, headers=vhdr)
        self.assertEqual(c1, 200)
        self.assertEqual(d1["quota"]["limit"], 30)
        c2, d2 = self._req("/api/vlm/verify", "POST", {"hwid": "DEVHWID0001", "frames_b64": ["B" * 250]}, headers=vhdr)
        self.assertEqual(c2, 200)
        self.assertEqual(d2["quota"]["limit"], 40)

        # Adding 3rd active market automatically drops each market's share from 30 -> 20!
        self._req("/admin/api/license/create", "POST", {
            "store_name": "MKT3",
            "license_key_or_id": "MKT3",
            "hwid": "MKTHWID0003",
            "tier": "PRO",
            "daily_vlm_limit": 250,
        }, headers=ADMIN)
        c3, d3 = self._req("/api/vlm/verify", "POST", {"hwid": "MKTHWID0003", "frames_b64": ["B" * 250]}, headers=vhdr)
        self.assertEqual(c3, 200)
        self.assertEqual(d3["quota"]["limit"], 20)

        # Suspending MKT3 automatically raises remaining active markets back to 30!
        self._req("/admin/api/license/status", "POST", {"license_id": "MKT3", "status": "suspended"}, headers=ADMIN)
        c4, d4 = self._req("/api/vlm/verify", "POST", {"hwid": "MKTHWID0002", "frames_b64": ["B" * 250]}, headers=vhdr)
        self.assertEqual(c4, 200)
        self.assertEqual(d4["quota"]["limit"], 30)

        # Global hard cap stops calls once fleet total hits global_limit (4 calls already used today!)
        self._req("/admin/api/settings", "POST", {
            "gemini_global_daily_limit": 4,
            "gemini_auto_split": True,
            "gemini_pinned_licenses": "",
        }, headers=ADMIN)
        c5, d5 = self._req("/api/vlm/verify", "POST", {"hwid": "DEVHWID0001", "frames_b64": ["B" * 250]}, headers=vhdr)
        self.assertEqual(c5, 429)
        self.assertEqual(d5["error"], "daily_quota_exceeded")

    def test_db_backend_placeholder_translation_and_stats(self) -> None:
        from backup_hub import run_encrypted_backup
        from db_backend import is_postgres_url, mask_database_url, translate_qmarks_to_pg

        self.assertEqual(
            translate_qmarks_to_pg("SELECT * FROM t WHERE a = ? AND b = 'what? 100%' AND c LIKE ?"),
            "SELECT * FROM t WHERE a = %s AND b = 'what? 100%%' AND c LIKE %s",
        )
        self.assertTrue(is_postgres_url("postgresql://u:p@localhost:5432/ghosthub"))
        self.assertFalse(is_postgres_url(""))
        self.assertEqual(mask_database_url("postgresql://ghosthub:SUPERSECRET@127.0.0.1:5432/ghosthub"), "postgresql://ghosthub@127.0.0.1:5432/ghosthub")

        st = self.db.db_stats()
        self.assertEqual(st["engine"], "sqlite")
        self.assertIn("rows", st)
        bk = run_encrypted_backup(db_path=self.db.db_path, backup_dir=self.tmp / "bks", vault=self.vault)
        self.assertTrue(bk["ok"] and bk["verified"] and bk["engine"] == "sqlite")

    def test_backup_remote_commands_and_bruteforce_lock(self) -> None:
        code, d = self._back_up(self._licence())
        self.assertEqual((code, d["clip_id"]), (200, "ev_test_01"))

        # Byte-range video streaming works for HTML5 player
        whole = urllib.request.Request(self.base + "/admin/api/evidence/ev_test_01.mp4", headers=ADMIN)
        with urllib.request.urlopen(whole, timeout=5) as r:
            self.assertEqual((r.status, r.read()), (200, MP4))
        part = urllib.request.Request(self.base + "/admin/api/evidence/ev_test_01.mp4", headers={**ADMIN, "Range": "bytes=4-19"})
        with urllib.request.urlopen(part, timeout=5) as r:
            self.assertEqual((r.status, r.read(), r.headers["Content-Range"]), (206, MP4[4:20], f"bytes 4-19/{len(MP4)}"))
        self.assertEqual([a["action"] for a in self.db.list_audit()].count("evidence_view"), 1)

        # Queue remote command -> delivered on next store heartbeat & cleared afterwards
        c_q, _ = self._req("/admin/api/store/command", "POST", {
            "store_id": "STOREHWID0003",
            "command": "set_sensitivity",
            "payload": {"sensitivity": 0.78},
        }, headers=ADMIN)
        self.assertEqual(c_q, 200)
        c_hb, d_hb = self._req("/api/heartbeat", "POST", {"hwid": "STOREHWID0003", "store_name": "Kadikoy Subesi"})
        self.assertEqual(c_hb, 200)
        self.assertEqual([(c["command"], c["payload"]) for c in d_hb["commands"]], [("set_sensitivity", {"sensitivity": 0.78})])
        # Second heartbeat has no duplicate pending command
        _, d_hb2 = self._req("/api/heartbeat", "POST", {"hwid": "STOREHWID0003", "store_name": "Kadikoy Subesi"})
        self.assertEqual(d_hb2["commands"], [])

        # Login brute-force rate limit (5 bad attempts -> 6th blocked with 429, the right password then neither helps)
        for _ in range(5):
            c_bad, _ = self._req("/admin/login", "POST", {"password": "wrong"})
            self.assertEqual(c_bad, 401)
        c_lock, _ = self._req("/admin/login", "POST", {"password": "TestAdminPassword99!"})
        self.assertEqual(c_lock, 429)
        self.assertEqual(self._req("/admin/api/overview", headers=ADMIN)[0], 401)


class NothingReadableTests(HubTestCase):
    """On the disk, on the way, in the log."""

    def _on_disk(self) -> bytes:
        return b"".join(p.read_bytes() for p in self.tmp.rglob("*") if p.is_file())

    def test_nothing_private_can_be_read_on_the_disk(self) -> None:
        key = self._licence()
        self._req("/api/heartbeat", "POST", {"hwid": "STOREHWID0003", "store_name": "Kadikoy Subesi"})
        self._back_up(key)
        self._req("/admin/api/license/create", "POST", {
            "license_key_or_id": key, "store_name": "Kadikoy Subesi", "email": "patron@example.com",
        }, headers=ADMIN)
        self._req("/admin/api/settings", "POST", {"telegram_bot_token": "123456:GIZLI-BOT", "telegram_chat_id": "-100777"}, headers=ADMIN)
        code, seen = self._req("/admin/api/overview", headers=ADMIN)
        self.assertEqual(code, 200)
        self.assertEqual((seen["licenses"][0]["license_key"], seen["licenses"][0]["email"]), (key, "patron@example.com"))
        self.assertEqual((seen["stores"][0]["store_name"], seen["stores"][0]["ip_addr"]), ("Kadikoy Subesi", "127.0.0.1"))
        self.assertEqual((seen["evidence"][0]["camera_name"], seen["evidence"][0]["reason"]), ("Reyon 2", "Urun cebe alindi"))
        self.assertEqual(self.db.get_setting("telegram_bot_token"), "123456:GIZLI-BOT")
        self.assertEqual(seen["telegram_token_masked"], "123456...-BOT")
        disk = self._on_disk()
        for secret in ("GIZLI", "Kadikoy", "patron@", "Reyon 2", "cebe alindi", "-100777", "127.0.0.1", key[-30:]):
            self.assertNotIn(secret.encode("utf-8"), disk, secret)

    def test_an_older_hub_is_encrypted_when_the_new_one_starts(self) -> None:
        """Its rows at once, its files a little later; what lay there in plain text is gone from the disk."""
        folder = self.tmp / "eski"
        (folder / "evidence").mkdir(parents=True)
        old = sqlite3.connect(folder / "hub.db")  # as hub 2.0 has left it
        old.execute("CREATE TABLE licenses (license_id TEXT PRIMARY KEY, license_key TEXT NOT NULL DEFAULT '', store_name TEXT NOT NULL DEFAULT '', email TEXT NOT NULL DEFAULT '', tier TEXT NOT NULL DEFAULT 'PRO', max_cameras INTEGER NOT NULL DEFAULT 8, expires_ymd TEXT NOT NULL DEFAULT '20991231', hwid TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'active', daily_vlm_limit INTEGER NOT NULL DEFAULT 250, revoke_reason TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL DEFAULT 0.0, updated_at REAL NOT NULL DEFAULT 0.0)")
        old.execute("INSERT INTO licenses (license_id, license_key, store_name, email) VALUES ('ABC123', 'GP2-ESKI-ANAHTAR', 'Eski Market', 'eski@example.com')")
        old.execute("CREATE TABLE evidence_clips (clip_id TEXT PRIMARY KEY, store_id TEXT NOT NULL, store_name TEXT NOT NULL DEFAULT '', license_id TEXT NOT NULL DEFAULT '', camera_name TEXT NOT NULL DEFAULT 'Kamera 1', reason TEXT NOT NULL DEFAULT '', confidence REAL NOT NULL DEFAULT 0.0, level TEXT NOT NULL DEFAULT 'alarm', video_file TEXT NOT NULL DEFAULT '', thumb_file TEXT NOT NULL DEFAULT '', size_bytes INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL DEFAULT 0.0)")
        old.execute("INSERT INTO evidence_clips (clip_id, store_id, store_name, reason, video_file, created_at) VALUES ('ev_old', 'S1', 'Eski Market', 'ESKI SEBEP', 'ev_old.mp4', ?)", (time.time(),))
        old.commit()
        old.close()
        (folder / "evidence" / "ev_old.mp4").write_bytes(MP4)
        before = self.tmp / "yedek.db"
        shutil.copy(folder / "hub.db", before)

        db = HubDatabase(folder / "hub.db", self.vault)
        self.addCleanup(db.close)
        self.assertTrue(nothing_lost(before, folder / "hub.db", self.vault))
        self.assertFalse(nothing_lost(folder / "hub.db", before, self.vault))
        before.unlink()
        ctx = HubContext(db, admin_password="x", session_secret="b" * 64)
        self.assertEqual(db.get_license("ABC123")["license_key"], "GP2-ESKI-ANAHTAR")
        self.assertEqual((db.get_evidence("ev_old")["reason"], db.get_evidence("ev_old")["delete_at"]), ("ESKI SEBEP", 0.0))
        self.assertEqual(ctx.read_file("ev_old.mp4"), MP4)  # not encrypted yet, and playable all the same
        with contextlib.redirect_stdout(io.StringIO()) as said:
            stop = threading.Event()
            self.addCleanup(stop.set)
            hub_server._start_cleaning(ctx, stop, first_after_sec=0.01)
            for _ in range(200):
                if "1 eski kanit dosyasi sifrelendi" in said.getvalue():
                    break
                time.sleep(0.02)
        self.assertIn("1 eski kanit dosyasi sifrelendi", said.getvalue())
        self.assertEqual(ctx.read_file("ev_old.mp4"), MP4)
        disk = b"".join(p.read_bytes() for p in folder.rglob("*") if p.is_file())
        for secret in (b"GIZLI", b"ESKI", b"Eski Market", b"eski@"):
            self.assertNotIn(secret, disk)

    def test_another_key_opens_nothing_and_files_cannot_be_swapped(self) -> None:
        sealed = self.vault.seal(MP4, "a.mp4")
        self.assertEqual(self.vault.open(sealed, "a.mp4"), MP4)
        for vault, name in ((self.vault, "b.mp4"), (Vault("33" * 32), "a.mp4")):
            with self.assertRaises(ValueError):
                vault.open(sealed, name)
        with self.assertRaises(ValueError):
            Vault("")
        with self.assertRaises(ValueError):  # and a hub does not start with the wrong key
            HubDatabase(self.tmp / "hub.db", Vault("33" * 32))

    def test_a_store_cannot_break_the_panel_with_what_looks_encrypted(self) -> None:
        fake = "enc1:bozuk"
        code, _ = self._req("/api/heartbeat", "POST", {"hwid": fake, "store_name": fake, "app_version": fake, "tier": fake, "license_id": fake})
        self.assertEqual(code, 200)
        code, seen = self._req("/admin/api/overview", headers=ADMIN)
        self.assertEqual((code, seen["stores"][0]["store_name"], seen["stores"][0]["app_version"]), (200, fake, fake))

    def test_in_plain_text_there_is_only_the_heartbeat_and_it_brings_no_commands(self) -> None:
        self.db.enqueue_command("STOREHWID0003", "mute_alerts", {"minutes": 720})
        calls = []
        self.ctx.vlm_caller = lambda *a: calls.append(a)
        with mock.patch.object(hub_server, "LOCAL", ()):  # as if this came from another computer
            self.assertEqual(self._req("/health")[0], 200)
            code, d = self._req("/api/heartbeat", "POST", {"hwid": "STOREHWID0003", "store_name": "Kadikoy Subesi"})
            self.assertEqual((code, d["commands"]), (200, []))
            for path in ("/api/vlm/verify", "/api/evidence/upload", "/api/evidence/keep", "/api/evidence/delete", "/api/license/sync", "/admin/login", "/admin/api/settings"):
                code, d = self._req(path, "POST", {"password": "TestAdminPassword99!", "license_key": self._licence()}, headers=ADMIN)
                self.assertEqual((code, d["error"]), (426, "tls_required"), path)
            for path in ("/", "/admin/api/overview"):
                line = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
                line.request("GET", path, headers={"Host": "93.177.102.28", **ADMIN})
                answer = line.getresponse()
                self.assertEqual((answer.status, answer.headers["Location"]), (307, f"https://93.177.102.28:{self.port}/"))
                line.close()
        self.assertEqual(calls, [])
        _, d = self._req("/api/heartbeat", "POST", {"hwid": "STOREHWID0003", "store_name": "Kadikoy Subesi"})
        self.assertEqual([c["command"] for c in d["commands"]], ["mute_alerts"])  # it has waited

    def test_passwords_cannot_be_tried_under_invented_addresses(self) -> None:
        with mock.patch.object(hub_server, "LOCAL", ()), mock.patch.object(self.srv.RequestHandlerClass, "_is_private_line", lambda _: True):
            codes = [self._req("/admin/login", "POST", {"password": "wrong"}, headers={"X-Forwarded-For": f"10.0.0.{n}"})[0] for n in range(7)]
        self.assertEqual(codes, [401] * 5 + [429] * 2)

    def test_the_status_page_and_the_log_tell_nothing_about_a_store(self) -> None:
        self._req("/api/heartbeat", "POST", {"hwid": "STOREHWID0003", "store_name": "Kadikoy Subesi"})
        _, d = self._req("/health")
        self.assertEqual(set(d), {"ok", "service", "version", "tls", "vlm_ready", "uptime_sec"})
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self._req("/api/vlm/verify", "POST", {"license_key": self._licence(), "frames_b64": ["B" * 250], "camera_name": "Kasa arkasi"})
        self.assertIn("verdict=theft", said.getvalue())
        self.assertNotIn("Kasa", said.getvalue())
        self.assertNotIn("Mock dogrulama", said.getvalue())

    def test_what_a_store_writes_cannot_become_code_in_the_panel(self) -> None:
        from hub_ui import ADMIN_DASHBOARD_HTML

        self.assertNotRegex(ADMIN_DASHBOARD_HTML, r"""onclick="[^"]*'\$\{""")


class EverythingHasAnEndTests(HubTestCase):
    def test_a_backup_needs_a_licence_and_belongs_to_its_store(self) -> None:
        self.assertEqual(self._back_up("", clip_id="ev_1")[0], 401)
        key = self._licence()
        self.assertEqual(self._back_up(key, clip_id="ev_1")[0], 200)
        other = self._licence()
        self.assertEqual(self._back_up(other, clip_id="ev_1")[0], 409)
        delete = {"clip_id": "ev_1", "hwid": "STOREHWID0003"}
        self.assertEqual(self._req("/api/evidence/delete", "POST", delete, headers={"User-Agent": "GhostDetection-Evidence/2.5"})[0], 401)
        self.assertEqual(self._req("/api/evidence/delete", "POST", {**delete, "license_key": other})[0], 409)
        self.assertEqual(self._req("/api/evidence/delete", "POST", {**delete, "license_key": key}), (200, {"ok": True, "deleted": True}))
        self.assertEqual(self._req("/api/evidence/delete", "POST", {**delete, "license_key": key}), (200, {"ok": True, "deleted": False}))
        self.assertEqual(list(self.ctx.evidence_dir.iterdir()), [])

    def test_a_clip_goes_when_the_store_wants_and_after_thirty_days_at_the_latest(self) -> None:
        key, day = self._licence(), 86400.0
        for clip_id, hours in (("ev_short", 48), ("ev_long", 9999), ("ev_confirmed", 48)):
            self._back_up(key, clip_id=clip_id, keep_hours=hours)
        keep = {"clip_id": "ev_confirmed", "hwid": "STOREHWID0003"}
        self.assertEqual(self._req("/api/evidence/keep", "POST", {**keep, "license_key": self._licence()})[0], 409)  # another store
        self.assertEqual(self._req("/api/evidence/keep", "POST", {**keep, "license_key": key}), (200, {"ok": True, "kept": True}))
        now, stays = time.time(), {"ev_long", "ev_confirmed"}
        for later, left in ((1 * day, {"ev_short"} | stays), (2.1 * day, stays), (29 * day, stays), (30.1 * day, set())):
            with mock.patch("hub_db.time.time", lambda: now + later):
                self.ctx.clean_up()
                self.assertEqual({e["clip_id"] for e in self.db.list_evidence()}, left)
                self.assertEqual({p.stem for p in self.ctx.evidence_dir.iterdir()}, left)

    def test_a_full_disk_takes_the_oldest_first(self) -> None:
        key = self._licence()
        for n in range(3):
            self._back_up(key, clip_id=f"ev_{n}")
            time.sleep(0.01)
        with self.db._lock, self.db._connect() as conn:
            conn.execute("UPDATE evidence_clips SET size_bytes = ?", (300 * 1024 ** 2,))
        self.db.prune_evidence(self.ctx.evidence_dir, max_gb=0.9)
        self.assertEqual(len(self.db.list_evidence()), 3)
        self.db.prune_evidence(self.ctx.evidence_dir, max_gb=0.6)
        self.assertEqual({e["clip_id"] for e in self.db.list_evidence()}, {"ev_1", "ev_2"})

    def test_a_deleted_store_leaves_nothing_behind(self) -> None:
        self._req("/api/heartbeat", "POST", {"hwid": "STOREHWID0003", "store_name": "Kadikoy Subesi"})
        self.db.enqueue_command("STOREHWID0003", "request_summary")
        self._back_up(self._licence())
        self.assertEqual(self._req("/admin/api/store/delete", "POST", {"store_id": "STOREHWID0003"}, headers=ADMIN), (200, {"ok": True}))
        self.assertEqual((self.db.list_stores(), self.db.list_evidence(), self.db.pop_pending_commands("STOREHWID0003")), ([], [], []))
        self.assertEqual(list(self.ctx.evidence_dir.iterdir()), [])

    def test_old_records_go(self) -> None:
        self.db.add_audit("admin", "login", "x")
        self._req("/api/heartbeat", "POST", {"hwid": "STOREHWID0003", "store_name": "Kadikoy Subesi"})
        self.db.enqueue_command("S1", "request_summary")
        self.db.consume_vlm_quota("LIC:1", 10, day_utc="2026-01-01")
        self.db.consume_vlm_quota("LIC:1", 10)
        now = time.time()
        with mock.patch("hub_db.time.time", lambda: now + 40 * 86400.0):
            self.db.prune_records()
            self.assertEqual(self.db.pop_pending_commands("S1"), [])
        self.assertEqual((len(self.db.list_audit()), len(self.db.list_stores())), (1, 1))
        self.assertEqual(sum(d["calls"] for d in self.db.vlm_history_7d()), 1)
        with mock.patch("hub_db.time.time", lambda: now + 91 * 86400.0):
            self.db.prune_records()
        self.assertEqual((len(self.db.list_audit()), self.db.list_stores()), (1, []))
        with mock.patch("hub_db.time.time", lambda: now + 366 * 86400.0):
            self.db.prune_records()
        self.assertEqual(self.db.list_audit(), [])

    def test_admin_license_full_update_bulk_extend_and_delete(self) -> None:
        self.db.upsert_license(
            license_id="LIC-UPD1", store_name="Eski Ad", email="a@b.tr", tier="STD",
            max_cameras=4, expires_ymd="20270101", hwid="OLDHWID", daily_vlm_limit=100,
        )
        self.db.upsert_license(
            license_id="LIC-UPD2", store_name="Ikinci Market", tier="PRO",
            max_cameras=8, expires_ymd="20270201", daily_vlm_limit=200,
        )
        # 1) Full inline edit: exact expiry date, tier, camera count, HWID clear, pinned quota toggle
        st, data = self._req(
            "/admin/api/license/update",
            "POST",
            {
                "license_id": "LIC-UPD1",
                "store_name": "Yeni Market A.S.",
                "email": "patron@yenimarket.tr",
                "tier": "ENT",
                "max_cameras": 32,
                "expires_ymd": "2028-06-15",
                "hwid": "",
                "daily_vlm_limit": 650,
                "status": "active",
                "pinned": True,
            },
            headers=ADMIN,
        )
        self.assertEqual(st, 200)
        self.assertTrue(data["ok"])
        lic = data["license"]
        self.assertEqual(lic["store_name"], "Yeni Market A.S.")
        self.assertEqual(lic["tier"], "ENT")
        self.assertEqual(lic["max_cameras"], 32)
        self.assertEqual(lic["expires_ymd"], "20280615")
        self.assertEqual(lic["hwid"], "")
        self.assertEqual(lic["daily_vlm_limit"], 650)
        self.assertIn("LIC-UPD1", data["vlm_pool"]["pinned_ids"])

        # 2) Bulk extend selected licenses by +30 days
        st_b, data_b = self._req(
            "/admin/api/license/bulk-extend",
            "POST",
            {"days": 30, "license_ids": ["LIC-UPD1", "LIC-UPD2"]},
            headers=ADMIN,
        )
        self.assertEqual(st_b, 200)
        self.assertEqual(data_b["extended_count"], 2)
        self.assertEqual(self.db.get_license("LIC-UPD1")["expires_ymd"], "20280715")

        # 3) Delete license cleanly (also unpins it)
        st_d, data_d = self._req(
            "/admin/api/license/delete",
            "POST",
            {"license_id": "LIC-UPD1"},
            headers=ADMIN,
        )
        self.assertEqual(st_d, 200)
        self.assertTrue(data_d["deleted"])
        self.assertIsNone(self.db.get_license("LIC-UPD1"))
        self.assertNotIn("LIC-UPD1", data_d["vlm_pool"]["pinned_ids"])

    def test_remote_trial_extend_and_100pct_gemini_vlm_allocation(self) -> None:
        # 1) Unlicensed trial pilot store sends heartbeat (HWID only)
        self._req("/api/heartbeat", "POST", {"hwid": "PILOT50HWID01", "store_name": "Buyuk Pilot Market", "cameras_total": 50, "cameras_online": 50})
        # 2) Admin extends trial by +45 days AND unlocks 64 cameras remotely!
        st_t, dt_t = self._req(
            "/admin/api/store/extend-trial",
            "POST",
            {"store_id": "PILOT50HWID01", "days": 45, "max_cameras": 64},
            headers=ADMIN,
        )
        self.assertEqual(st_t, 200)
        self.assertTrue(dt_t["ok"])
        self.assertEqual(dt_t["license"]["max_cameras"], 64)
        # Next heartbeat over TLS receives both the queued `extend_trial` command AND synced `license_max_cameras=64`!
        st_hb, hb = self._req("/api/heartbeat", "POST", {"hwid": "PILOT50HWID01", "store_name": "Buyuk Pilot Market"})
        self.assertEqual(st_hb, 200)
        self.assertEqual(hb["license_max_cameras"], 64)
        self.assertTrue(any(c["command"] == "extend_trial" for c in hb["commands"]))

        # 3) Admin gives 100% of the 1500/day Gemini pool exclusively to this pilot store!
        st_a, da = self._req(
            "/admin/api/vlm/allocate",
            "POST",
            {"mode": "give_all", "store_id": "PILOT50HWID01", "global_limit": 1500},
            headers=ADMIN,
        )
        self.assertEqual(st_a, 200)
        self.assertTrue(da["ok"])
        self.assertEqual(da["license"]["daily_vlm_limit"], 1500)
        self.assertEqual(da["vlm_pool"]["pinned_ids"], [da["license"]["license_id"]])
        self.assertEqual(da["vlm_pool"]["per_auto_license"], 0)

        # 4) Reset all back to equal auto-split
        st_r, dr = self._req("/admin/api/vlm/allocate", "POST", {"mode": "reset_all_auto"}, headers=ADMIN)
        self.assertEqual(st_r, 200)
        self.assertEqual(dr["vlm_pool"]["pinned_ids"], [])


class SettingsTests(unittest.TestCase):
    """What `kur.sh` and `ayar.sh` do to the settings."""

    OLD = '# eski ayar\nHUB_PORT=80\nHUB_ADMIN_PASSWORD="cok gizli"\nHUB_SESSION_SECRET=CHANGE_ME_64_HEX_RANDOM\nGEMINI_API_KEY=abc=def\n'

    def _run(self, text: str, *what: str) -> str:
        with mock.patch.object(sys, "argv", ["hub_vault.py", *what]), mock.patch.object(sys, "stdin", io.StringIO(text)), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(hub_vault.main(), 0)
        return out.getvalue()

    def test_an_old_file_becomes_a_safe_one(self) -> None:
        new = hub_vault.read_settings(self._run(self.OLD, "ayarla"))
        self.assertEqual((new["HUB_PORT"], new["GEMINI_API_KEY"]), ("80", "abc=def"))
        self.assertNotIn("HUB_ADMIN_PASSWORD", new)
        self.assertTrue(hub_vault.password_matches("cok gizli", new["HUB_ADMIN_PASSWORD_HASH"]))
        self.assertFalse(hub_vault.password_matches("cok gizlI", new["HUB_ADMIN_PASSWORD_HASH"]))
        self.assertRegex(new["HUB_DATA_KEY"], r"^[0-9a-f]{64}$")
        self.assertRegex(new["HUB_SESSION_SECRET"], r"^[0-9a-f]{64}$")
        self.assertEqual(hub_vault.read_settings(self._run(hub_vault.write_settings(new), "ayarla")), new)  # a second time nothing changes

    def test_what_stood_in_the_unit_is_encrypted_with_the_rest(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            unit = Path(folder) / "ghost-hub.service"
            unit.write_text('[Service]\nUser=hub\nEnvironment="GEMINI_API_KEY=yeni" HUB_PORT=8080\nEnvironment=BOS\n', encoding="utf-8")
            new = hub_vault.read_settings(self._run(self.OLD, "ayarla", str(unit)))
        self.assertEqual((new["GEMINI_API_KEY"], new["HUB_PORT"], "User" in new, "BOS" in new), ("yeni", "8080", False, False))

    def test_one_setting_is_changed_and_the_key_stays(self) -> None:
        first = self._run(self.OLD, "ayarla")
        new = hub_vault.read_settings(self._run("yeni=deger\n" + first, "degistir", "GEMINI_API_KEY"))
        self.assertEqual(new, {**hub_vault.read_settings(first), "GEMINI_API_KEY": "yeni=deger"})
        new = hub_vault.read_settings(self._run("baska sifre\n" + first, "degistir", "HUB_ADMIN_PASSWORD"))
        self.assertTrue(hub_vault.password_matches("baska sifre", new["HUB_ADMIN_PASSWORD_HASH"]))
        self.assertNotIn("GEMINI_API_KEY", hub_vault.read_settings(self._run("\n" + first, "degistir", "GEMINI_API_KEY")))

    def test_the_list_shows_names_only(self) -> None:
        self.assertEqual(self._run(self.OLD, "adlar").split(), ["HUB_PORT", "HUB_ADMIN_PASSWORD", "HUB_SESSION_SECRET", "GEMINI_API_KEY"])


class HubProgramTests(unittest.TestCase):
    """The hub as it is started on the server."""

    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp(prefix="ghost_hub_test_"))
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)

    @contextlib.contextmanager
    def _running(self, secret: str = ""):
        """`secret`: settings systemd has decrypted; else they come through the environment."""
        with socket.socket() as a, socket.socket() as b:
            a.bind(("127.0.0.1", 0))
            b.bind(("127.0.0.1", 0))
            port, browser_port = a.getsockname()[1], b.getsockname()[1]
        settings = {
            "HUB_HOST": "127.0.0.1", "HUB_PORT": str(port), "HUB_BROWSER_PORT": str(browser_port), "HUB_DB_PATH": str(self.folder / "data" / "hub.db"),
            "GHOST_LICENSE_PRIVATE_KEY_HEX": SEED,
        }
        if secret:
            (self.folder / "gizli").mkdir(exist_ok=True)
            (self.folder / "gizli" / hub_server.SETTINGS_NAME).write_text(secret, encoding="utf-8")
            settings["CREDENTIALS_DIRECTORY"] = str(self.folder / "gizli")
        else:
            settings["HUB_ADMIN_PASSWORD"] = "TestAdminPassword99!"
        start = f"import sys; sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r}); import hub_server; hub_server.main()"
        program = subprocess.Popen([sys.executable, "-u", "-c", start], stdout=subprocess.PIPE, env={**os.environ, **settings}, text=True)
        try:
            yield port, browser_port, program.stdout.readline()
        finally:
            program.kill()
            program.wait()
            program.stdout.close()

    @staticmethod
    def _trusting(port: int) -> ssl.SSLContext:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.load_verify_locations(cadata=ssl.get_server_certificate(("127.0.0.1", port), timeout=5))
        return context

    def test_one_port_for_the_stores_one_for_browsers_and_the_certificate_stays(self) -> None:
        seen = []
        for _ in range(2):
            with self._running() as (port, browser_port, said):
                self.assertIn("(https;", said)
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                    proof = json.loads(r.read())["tls"]["proof"]
                certificate = ssl.get_server_certificate(("127.0.0.1", port), timeout=5)
                for p in (port, browser_port):
                    with urllib.request.urlopen(f"https://127.0.0.1:{p}/health", timeout=5, context=self._trusting(p)) as r:
                        self.assertEqual(json.loads(r.read())["tls"]["proof"], proof)
                seen.append((certificate, proof))
        self.assertEqual(*seen)
        self.assertTrue((self.folder / "hub_data.key").is_file())  # beside the data, not among them

    def test_settings_from_systemd_and_a_cookie_for_encrypted_lines_only(self) -> None:
        secret = hub_vault.write_settings(hub_vault.safe_settings({"HUB_ADMIN_PASSWORD": "parola"}))
        with self._running(secret) as (port, _, _said):
            login = urllib.request.Request(f"https://127.0.0.1:{port}/admin/login", data=b'{"password": "parola"}', method="POST")
            with urllib.request.urlopen(login, timeout=5, context=self._trusting(port)) as r:
                self.assertIn("; Secure; SameSite=Strict", r.headers["Set-Cookie"])
        self.assertFalse((self.folder / "hub_data.key").exists())  # the key is among the settings

    def test_a_renewed_certificate_is_taken_over_while_running(self) -> None:
        own, folder = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER), self.folder / "live"
        tls = BrowserTLS(own, str(folder))
        tls.LOOK_AGAIN_SEC = 0.0
        self.assertIs(tls.context(), own)  # nothing fetched yet
        folder.mkdir()
        contexts = []
        for n in (1, 2):
            _make_certificate(folder / "beide.pem")
            for name in ("privkey.pem", "fullchain.pem"):
                shutil.copy(folder / "beide.pem", folder / name)
            os.utime(folder / "fullchain.pem", (n, n))
            contexts.append(tls.context())
            self.assertIs(tls.context(), contexts[-1])  # unchanged: not read again
        self.assertEqual(len({id(c) for c in (own, *contexts)}), 3)


@unittest.skipUnless(os.environ.get("TEST_POSTGRES_URL", "").strip(), "TEST_POSTGRES_URL not set")
class PostgresEnterpriseTests(unittest.TestCase):
    """Full MVCC concurrency, advisory-lock quota, zero-loss migration & pg_dump tests against real PostgreSQL."""

    def setUp(self) -> None:
        self.pg_url = os.environ["TEST_POSTGRES_URL"].strip()
        self.tmp = Path(tempfile.mkdtemp(prefix="ghost_pg_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.vault = Vault("33" * 32)
        self.db = HubDatabase(self.tmp / "unused.db", self.vault, database_url=self.pg_url)
        with self.db._connect() as conn:
            for tbl in ("store_commands", "audit_log", "evidence_clips", "vlm_usage", "licenses", "stores", "hub_settings"):
                conn.execute(f"TRUNCATE TABLE {tbl} RESTART IDENTITY CASCADE")
        self.db.set_setting("vault", "ok")

    def tearDown(self) -> None:
        self.db.close()

    def test_postgres_mvcc_parallel_quota_skip_locked_migration_and_backup(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from backup_hub import run_encrypted_backup
        from migrate_sqlite_to_pg import migrate_sqlite_to_postgres

        self.assertTrue(self.db.is_postgres)
        self.assertEqual(self.db.db_stats()["engine"], "postgresql")

        # 1) 16-thread parallel MVCC + advisory lock atomic global Gemini quota (exact limit=10 -> ZERO overspend!)
        self.db.upsert_license(license_id="PG-LIC-1", hwid="PGHWID001", store_name="Atasehir Subesi", daily_vlm_limit=50)
        self.db.upsert_license(license_id="PG-LIC-2", hwid="PGHWID002", store_name="Besiktas Subesi", daily_vlm_limit=50)

        def _hit(i: int) -> bool:
            subj = "LIC:PG-LIC-1" if i % 2 == 0 else "LIC:PG-LIC-2"
            ok, _, _ = self.db.consume_vlm_quota(subj, 50, tier="PRO", store_name="Sub", global_limit=10)
            return ok

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(_hit, range(24)))
        self.assertEqual(sum(results), 10, "Advisory lock must enforce exact global_limit=10 under 16 concurrent threads!")

        # 2) Concurrent pop_pending_commands with FOR UPDATE SKIP LOCKED -> ZERO double delivery!
        for i in range(6):
            self.db.enqueue_command("PGHWID001", "set_sensitivity", {"v": i})
        with ThreadPoolExecutor(max_workers=8) as pool:
            batches = list(pool.map(lambda _: self.db.pop_pending_commands("PGHWID001"), range(8)))
        delivered_ids = [c["id"] for b in batches for c in b]
        self.assertEqual(len(delivered_ids), 6)
        self.assertEqual(len(set(delivered_ids)), 6, "SKIP LOCKED must guarantee zero duplicate command delivery!")

        # 3) Zero-loss SQLite -> PostgreSQL migration + AES-256-GCM cryptographic verification
        sq_path = self.tmp / "legacy.db"
        sq_db = HubDatabase(sq_path, self.vault, database_url="")
        sq_db.upsert_license(license_id="MIG-01", hwid="MIGHW01", store_name="Sifreli Market", email="patron@market.tr", daily_vlm_limit=300)
        sq_db.record_heartbeat({"hwid": "MIGHW01", "store_name": "Sifreli Market", "license_id": "MIG-01", "cameras_total": 8, "cameras_online": 8})
        sq_db.set_setting("gemini_global_daily_limit", "1500")
        sq_db.add_audit("admin", "migrate_test", "MIG-01", "gizli detay")
        sq_db.close()

        mig = migrate_sqlite_to_postgres(sq_path, self.pg_url, self.vault, verify=True)
        self.assertTrue(mig["ok"] and mig["verified"])
        lic_pg = self.db.get_license(license_id="MIG-01")
        self.assertIsNotNone(lic_pg)
        self.assertEqual(lic_pg["store_name"], "Sifreli Market")
        self.assertEqual(lic_pg["email"], "patron@market.tr")
        self.assertEqual(self.db.get_setting("gemini_global_daily_limit"), "1500")

        # 4) Hot encrypted pg_dump + pg_restore round-trip integrity verification
        if shutil.which("pg_dump") and shutil.which("pg_restore"):
            bk = run_encrypted_backup(
                db_path=self.tmp / "unused.db",
                backup_dir=self.tmp / "pg_bks",
                vault=self.vault,
                database_url=self.pg_url,
            )
            self.assertTrue(bk["ok"] and bk["verified"] and bk["engine"] == "postgresql")


if __name__ == "__main__":
    unittest.main()
