"""Verification tests for system-wide bottleneck fixes across Edge Engine and Central Hub."""

from __future__ import annotations

import gzip
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from alert_store import AlertStore
from camera_adapter import LegacyCameraAdapter
from detector import ShopliftingDetector
from detector_alerts import CUE_WAIT_SEC
from detector_models import DetectorConfig, PersonTrackState
from vlm_verifier import IncidentQuestions, _KeepAliveHTTPPool, _get_thread_clahe

HUB_DIR = Path(__file__).resolve().parents[2] / "central_hub"
if str(HUB_DIR) not in sys.path:
    sys.path.insert(0, str(HUB_DIR))

from hub_db import HubDatabase
from hub_server import HubContext, _ProductionHubServer, make_handler
from hub_tls import open_tls
from hub_vault import Vault


def test_o1_ring_buffer_bytes_accuracy_and_eviction() -> None:
    cam = LegacyCameraAdapter(source="0", pre_seconds=2, buffer_fps=8, compressed_buffer=True)
    frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    # Push 45 frames -> exceeds maxlen=32, exercising eviction accounting
    for i in range(45):
        cam._publish(frame, now=1000.0 + i * 0.20, ring=True)
    exact = sum(len(item) for _, item in cam.ring_buffer)
    assert cam.ring_buffer_bytes() == exact
    assert exact > 0

    t0 = time.perf_counter()
    for _ in range(1000):
        _ = cam.ring_buffer_bytes()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 25.0, f"O(1) ring_buffer_bytes too slow: {dt_ms:.2f}ms"


def test_alert_store_wal_mode_and_windows_tempdir_cleanup() -> None:
    with tempfile.TemporaryDirectory() as td:
        store = AlertStore(Path(td))
        for i in range(25):
            store.save_alert({
                "id": f"al_{i:02d}",
                "created_ts": 1000.0 + i,
                "timestamp": "28.12.2026 14:00:00",
                "camera_name": "Kam1",
                "track_id": i,
                "confidence": 91.0,
                "reason": "Test",
            })
        conn = sqlite3.connect(str(store.db_path))
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0].lower()
            idxs = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        finally:
            conn.close()
        assert mode == "wal", f"Expected WAL, got {mode}"
        assert "idx_alerts_status" in idxs
        assert len(store.load_recent(50)) == 25
    # Exiting TemporaryDirectory() without WinError 32 confirms zero open Windows FD locks!


def test_hub_db_persistent_wal_indexes_and_throughput() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ghost_hub_perf_"))
    db = HubDatabase(tmp / "hub.db", Vault("22" * 32))
    try:
        with db._connect() as c1:
            idxs = {r[0] for r in c1.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        with db._connect() as c2:
            assert c1 is c2, "HubDatabase must reuse persistent SQLite connection"
        for expected in (
            "idx_licenses_hwid",
            "idx_commands_store_status",
            "idx_evidence_created",
            "idx_audit_ts",
            "idx_stores_last_seen",
        ):
            assert expected in idxs, f"Missing index: {expected}"

        t0 = time.perf_counter()
        for i in range(120):
            db.record_heartbeat({"hwid": f"STORE{i:04d}", "store_name": f"Market {i}", "cameras_total": 4, "cameras_online": 4})
        dt = time.perf_counter() - t0
        assert dt < 1.5, f"120 WAL heartbeats took too long: {dt:.2f}s"
    finally:
        db.close()


def test_hub_server_backlog_gzip_and_vlm_keepalive_pool() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ghost_hub_srv_"))
    db = HubDatabase(tmp / "hub.db", Vault("22" * 32))
    ctx = HubContext(db, admin_password="PerfAdminPassword99!", session_secret="b" * 64)
    ctx.vlm_caller = lambda frames, note, esc, dist: {
        "ok": True,
        "provider": "mock-gemini",
        "escalated": False,
        "verdict": "theft",
        "confidence": 0.92,
        "reason_tr": "Keep-alive test",
    }
    srv = _ProductionHubServer(("127.0.0.1", 0), make_handler(ctx), lambda: open_tls(tmp)[0])
    assert srv.request_queue_size == 128
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1) Gzip compression on large HTML dashboard
        req = urllib.request.Request(f"http://127.0.0.1:{port}/", headers={"Accept-Encoding": "gzip"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.headers.get("Content-Encoding") == "gzip"
            compressed = resp.read()
            raw_html = gzip.decompress(compressed)
            assert len(compressed) < len(raw_html) * 0.5
            assert b"Ghost" in raw_html

        # 2) Keep-alive HTTP pool reuses warm connection across consecutive VLM calls
        pool = _KeepAliveHTTPPool(max_idle_per_host=4, idle_ttl=30.0)
        body = json.dumps({"hwid": "POOLTEST0001", "frames_b64": ["C" * 240]}).encode("utf-8")
        hdrs = {"Content-Type": "application/json", "User-Agent": "GhostDetectionPro-VLM/2.4"}
        st1, _, b1 = pool.post(f"http://127.0.0.1:{port}/api/vlm/verify", body, hdrs, timeout_sec=5.0)
        st2, _, b2 = pool.post(f"http://127.0.0.1:{port}/api/vlm/verify", body, hdrs, timeout_sec=5.0)
        assert st1 == 200 and st2 == 200
        assert json.loads(b1.decode("utf-8"))["verdict"] == "theft"
        assert json.loads(b2.decode("utf-8"))["quota"]["used"] == 2
        assert len(pool._idle.get(("http", "127.0.0.1", port), [])) >= 1
    finally:
        srv.shutdown()
        srv.server_close()
        db.close()


def test_team_vlm_event_no_nameerror_and_thread_clahe_cached() -> None:
    # Thread-local CLAHE returns exact same instance on repeated calls
    assert _get_thread_clahe() is _get_thread_clahe()

    # _verify_team_event must run cleanly without NameError and emit at conf=0.74 (>= 0.72)
    det = ShopliftingDetector.__new__(ShopliftingDetector)
    det.config = DetectorConfig()
    det._async_temporal = False
    det.camera = None
    det._vlm_rescue_lock = threading.Lock()
    det.questions, det._cues, det.clip_checks = IncidentQuestions(), [], SimpleNamespace(waiting=[])
    det.tracks = {1: PersonTrackState(track_id=1), 2: PersonTrackState(track_id=2)}
    det._focus_until = {}
    det._logger = SimpleNamespace(warning=lambda *a, **k: None, info=lambda *a, **k: None)
    emitted = []
    det._emit_alert = lambda **kw: emitted.append(kw)
    det.vlm_verifier = SimpleNamespace(
        verify=lambda *a, **k: {"available": True, "verdict": "theft", "confidence": 0.74, "reason_tr": "Ekip paslasma"}
    )
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    tev = SimpleNamespace(kind="team_handoff", tids=(1, 2), union_bbox=(10, 10, 100, 100), frames=[(1.0, frame)])
    det._verify_team_event(tev, frame, "Kam1", 10.0)
    det._settle_cues(10.0 + CUE_WAIT_SEC)
    assert len(emitted) == 1
    assert "EKIP PASLASMA" in emitted[0]["reason"]


def test_viewer_heartbeat_wakes_detector_immediately() -> None:
    det = ShopliftingDetector.__new__(ShopliftingDetector)
    det.slots = []
    det._frame_lock = threading.Lock()
    det._latest_jpeg = b"\xff\xd8\xff\xd9"
    det._last_viewer_ts = 0.0
    jpg = det.get_latest_jpeg()
    assert jpg == b"\xff\xd8\xff\xd9"
    assert det._last_viewer_ts > 0.0


def run_all() -> None:
    tests = [
        test_o1_ring_buffer_bytes_accuracy_and_eviction,
        test_alert_store_wal_mode_and_windows_tempdir_cleanup,
        test_hub_db_persistent_wal_indexes_and_throughput,
        test_hub_server_backlog_gzip_and_vlm_keepalive_pool,
        test_team_vlm_event_no_nameerror_and_thread_clahe_cached,
        test_viewer_heartbeat_wakes_detector_immediately,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} BOTTLENECK TESTS PASSED!")


if __name__ == "__main__":
    run_all()
