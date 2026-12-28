"""Unit tests for Ghost Central Hub (SQLite Fleet, Remote License Revocation, Persistent VLM Quota)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hub_db import HubDatabase
from hub_server import HubContext, make_handler


class CentralHubTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ghost_hub_test_"))
        self.db = HubDatabase(self.tmp / "hub.db")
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
            return e.code, json.loads(e.read().decode("utf-8"))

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
        ahdr = {"Authorization": "Bearer TestAdminPassword99!"}
        code, created = self._req("/admin/api/license/create", "POST", {
            "store_name": "Merkez Subesi",
            "license_key_or_id": "LIC999",
            "hwid": "STOREHWID0002",
            "tier": "PRO",
            "daily_vlm_limit": 2,
        }, headers=ahdr)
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
        self._req("/admin/api/license/quota", "POST", {"license_id": "LIC999", "daily_vlm_limit": 10}, headers=ahdr)
        self._req("/admin/api/license/status", "POST", {"license_id": "LIC999", "status": "suspended", "reason": "Odeme gecikti"}, headers=ahdr)
        c4, d4 = self._req("/api/vlm/verify", "POST", vbody, headers=vhdr)
        self.assertEqual(c4, 403)
        self.assertEqual(d4["error"], "license_suspended")

        # License sync also reflects suspended -> 403
        cs, ds = self._req("/api/license/sync", "POST", {"license_id": "LIC999", "hwid": "STOREHWID0002"})
        self.assertEqual(cs, 403)
        self.assertEqual(ds["status"], "suspended")

        # Reactivate -> immediately allowed again!
        self._req("/admin/api/license/status", "POST", {"license_id": "LIC999", "status": "active"}, headers=ahdr)
        c5, d5 = self._req("/api/vlm/verify", "POST", vbody, headers=vhdr)
        self.assertEqual(c5, 200)
        self.assertTrue(d5["available"])

    def test_v2_evidence_archive_remote_commands_and_bruteforce_lock(self) -> None:
        import base64

        ahdr = {"Authorization": "Bearer TestAdminPassword99!"}
        vhdr = {"User-Agent": "GhostDetection-Evidence/2.3.0"}

        # 1) Upload red-alarm KVKK evidence MP4 + JPG thumbnail
        fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"X" * 2048
        fake_jpg = b"\xff\xd8\xff\xe0" + b"J" * 512 + b"\xff\xd9"
        c_up, d_up = self._req("/api/evidence/upload", "POST", {
            "clip_id": "ev_test_01",
            "hwid": "STOREHWID0003",
            "store_name": "Kadikoy Subesi",
            "camera_name": "Reyon 2",
            "reason": "Urun cebe alindi",
            "confidence": 0.94,
            "video_b64": base64.b64encode(fake_mp4).decode("ascii"),
            "thumb_b64": base64.b64encode(fake_jpg).decode("ascii"),
        }, headers=vhdr)
        self.assertEqual(c_up, 200)
        self.assertEqual(d_up["clip_id"], "ev_test_01")

        # Byte-range video streaming works for HTML5 player
        req = urllib.request.Request(
            self.base + "/admin/api/evidence/ev_test_01.mp4",
            headers={**ahdr, "Range": "bytes=0-15"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            self.assertEqual(r.status, 206)
            self.assertEqual(len(r.read()), 16)

        # 2) Queue remote command -> delivered on next store heartbeat & cleared afterwards
        c_q, _ = self._req("/admin/api/store/command", "POST", {
            "store_id": "STOREHWID0003",
            "command": "set_sensitivity",
            "payload": {"sensitivity": 0.78},
        }, headers=ahdr)
        self.assertEqual(c_q, 200)
        c_hb, d_hb = self._req("/api/heartbeat", "POST", {"hwid": "STOREHWID0003", "store_name": "Kadikoy Subesi"})
        self.assertEqual(c_hb, 200)
        self.assertEqual(len(d_hb["commands"]), 1)
        self.assertEqual(d_hb["commands"][0]["command"], "set_sensitivity")
        # Second heartbeat has no duplicate pending command
        _, d_hb2 = self._req("/api/heartbeat", "POST", {"hwid": "STOREHWID0003", "store_name": "Kadikoy Subesi"})
        self.assertEqual(d_hb2["commands"], [])

        # 3) Login brute-force rate limit (5 bad attempts -> 6th blocked with 429)
        for _ in range(5):
            c_bad, _ = self._req("/admin/login", "POST", {"password": "wrong"})
            self.assertEqual(c_bad, 401)
        c_lock, _ = self._req("/admin/login", "POST", {"password": "wrong"})
        self.assertEqual(c_lock, 429)


if __name__ == "__main__":
    unittest.main()
