"""Ghost Detection v2.1.0 Product, Security, KVKK & Clean-PATH Embedded Runtime Tests.

Verifies:
  1) Windows DPAPI roundtrip (`dpapi_protect` / `dpapi_unprotect`) & secret redaction.
  2) Persistent settings save/reload & encrypted RTSP/Telegram storage (no plaintext passwords on disk).
  3) Partial `/config` merge preserving unspecified fields (`cooldown_seconds`, `conf_threshold`, etc.).
  4) Local API `X-Ghost-Token` enforcement: `/health` 200 (version 2.1.0), unauthenticated `/alerts` & `/test-alert` 401,
     authenticated `/alerts` & `/config` 200, and NO wildcard CORS header.
  5) KVKK face-crop default OFF: zero `face_*.jpg` files written when `save_face_crops=False`.
  6) Feedback audit trail: `alerts.db` records Windows username + UTC timestamp.
  7) Zero `ultralytics` import in shipping runtime (`fast_backend.load_yolo` on OpenVINO).
  8) Standalone embedded `runtime\\python.exe` boots & serves `/health`, `401`/`200`, partial `/config`,
     and graceful `/shutdown` with EMPTY system PATH (no system Python).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time

import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent
APP_ROOT = ENGINE_DIR.parent
sys.path.insert(0, str(ENGINE_DIR))

from alert_store import AlertStore
from app_storage import (
    APP_VERSION,
    ConfigStore,
    dpapi_protect,
    dpapi_unprotect,
    load_or_create_api_token,
    redact_secrets,
)
from detector import DetectorConfig, ShopliftingDetector
from fast_backend import load_yolo


def test_dpapi_roundtrip_and_redaction() -> None:
    secret = "rtsp://admin:SuperGizliSifre!99@192.168.1.55:554/stream1"
    enc = dpapi_protect(secret)
    assert enc.startswith("dpapi:") or enc.startswith("b64:")
    assert "SuperGizliSifre" not in enc
    assert dpapi_unprotect(enc) == secret

    red = redact_secrets(f"Baglanti hatasi: {secret} | bot=123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ123456")
    assert "SuperGizliSifre" not in red
    assert "ABCDEFGHIJKLMNOPQRSTUVWXYZ" not in red
    print("TEST_DPAPI_OK")


def test_persistent_config_and_partial_merge() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        store = ConfigStore(data_root=root)
        saved = store.merge_partial(
            {
                "source": "rtsp://kasa:Gizli123@10.0.0.12:554/h264",
                "camera_name": "Kasa 1",
                "cooldown_seconds": 27.5,
                "sensitivity_tier": "high",
                "telegram_bot_token": "999888777:AAABBBCCCDDDEEEFFFGGGHHHIIIJJJ",
                "telegram_chat_id": "12345",
            }
        )
        assert saved["cooldown_seconds"] == 27.5
        assert saved["sensitivity"] == 0.78

        # Disk file must NOT contain plaintext RTSP password or Telegram token
        raw_disk = store.path.read_text(encoding="utf-8")
        assert "Gizli123" not in raw_disk
        assert "AAABBBCCC" not in raw_disk
        assert "source_dpapi" in raw_disk
        assert "telegram_bot_token_dpapi" in raw_disk

        # Partial merge updating only camera_name must preserve cooldown_seconds=27.5 & RTSP URL!
        store2 = ConfigStore(data_root=root)
        merged = store2.merge_partial({"camera_name": "Reyon A"})
        assert merged["camera_name"] == "Reyon A"
        assert merged["cooldown_seconds"] == 27.5
        assert merged["sensitivity"] == 0.78
        assert merged["source"] == "rtsp://kasa:Gizli123@10.0.0.12:554/h264"
        assert merged["telegram_bot_token"] == "999888777:AAABBBCCCDDDEEEFFFGGGHHHIIIJJJ"

        # Public view must never return raw Telegram token
        pub = ConfigStore.public_view(merged)
        assert "telegram_bot_token" not in pub
        assert pub["telegram_configured"] is True
        assert pub["sensitivity_tier"] == "high"
    print("TEST_CONFIG_PERSIST_AND_PARTIAL_MERGE_OK")


def test_kvkk_face_crop_default_off_and_feedback_audit() -> None:
    with tempfile.TemporaryDirectory() as td:
        alerts_dir = Path(td) / "alerts"
        cfg = DetectorConfig(alerts_dir=str(alerts_dir), save_face_crops=False)
        det = ShopliftingDetector(cfg)
        det._io_worker.start()
        try:
            frame = np.full((360, 480, 3), 80, dtype=np.uint8)
            ev = det._emit_alert(frame, (100, 50, 260, 320), 0.91, "KVKK test", 7)
            time.sleep(0.4)
            assert ev["face_image_path"] == "", f"Expected empty face_image_path, got {ev['face_image_path']}"
            face_files = list(alerts_dir.glob("face_*.jpg"))
            body_files = list(alerts_dir.glob("body_*.jpg"))
            assert len(face_files) == 0, f"KVKK violation: face files written while disabled: {face_files}"
            assert len(body_files) == 1, "Expected body JPEG to be written"

            # Verify feedback persists Windows username + UTC timestamp in alerts.db
            fb = det.record_alert_feedback(ev["id"], "confirmed")
            assert fb is not None and fb["feedback_user"] and fb["feedback_utc"].endswith("Z")
            conn = sqlite3.connect(str(alerts_dir / "alerts.db"))
            row = conn.execute("SELECT status, feedback_user, feedback_utc FROM alerts WHERE id = ?", (ev["id"],)).fetchone()
            conn.close()
            assert row is not None and row[0] == "caught" and bool(row[1]) and row[2].endswith("Z")
        finally:
            det.clip_queue.stop()
            det._io_worker.stop(timeout=2.0)
            det.event_bus.close()
    print("TEST_KVKK_FACE_OFF_AND_AUDIT_OK")


def test_zero_ultralytics_shipping_inference() -> None:
    os.environ.pop("GHOST_DEV_ULTRALYTICS", None)
    mdl, loaded, backend, _ = load_yolo("shoplifting_model.pt")
    assert backend.startswith("openvino") or backend.startswith("onnxruntime")
    assert "ultralytics" not in sys.modules, "Shipping runtime must NOT import ultralytics!"
    res = mdl.predict(np.zeros((240, 320, 3), dtype=np.uint8), imgsz=480, conf=0.25)
    assert len(res) == 1
    print(f"TEST_ZERO_ULTRALYTICS_OK: loaded={Path(loaded).name} backend={backend}")


def test_multiple_shelf_polygons_per_camera() -> None:
    """One camera can hold several shelf runs; old single-polygon and rect entries still load."""
    from evidence_pipeline import load_shelves_file, point_in_shelf, save_shelves_file, shelf_pixels, shelf_polygons_pixels

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "shelves.json"
        two_runs = [[[0.0, 0.0], [0.2, 0.0], [0.2, 0.2]], [[0.5, 0.5], [0.9, 0.5], [0.9, 0.9], [0.5, 0.9]]]
        save_shelves_file(path, {"A": two_runs, "B": [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3]], "C": [0.1, 0.1, 0.4, 0.4]})
        shelves = load_shelves_file(path)
    assert len(shelf_polygons_pixels(shelves, "A", 100, 100)) == 2
    assert len(shelf_polygons_pixels(shelves, "B", 100, 100)) == 1
    assert shelf_polygons_pixels(shelves, "C", 100, 100) == []
    assert shelf_pixels(shelves, "A", 100, 100) == (0, 0, 90, 90)
    assert shelf_pixels(shelves, "C", 100, 100) == (10, 10, 40, 40)
    assert point_in_shelf(shelves, "A", 100, 100, 70, 70, (0, 0, 0, 0))
    assert not point_in_shelf(shelves, "A", 100, 100, 40, 40, (0, 0, 0, 0))
    print("TEST_MULTI_SHELF_POLYGONS_OK")


def test_embedded_runtime_clean_path_and_api_auth() -> None:
    import requests

    rt_py = APP_ROOT / "runtime" / "python.exe"
    assert rt_py.is_file(), f"Embedded runtime missing: {rt_py}"

    port = 18765
    base = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory() as td:
        data_root = Path(td)
        env = {
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
            "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
            "TEMP": td,
            "TMP": td,
            "PATH": "",  # STRICT: ZERO system PATH, ZERO system Python!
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
            # Wait for /health
            ok_health = None
            for _ in range(80):
                try:
                    r = requests.get(f"{base}/health", timeout=0.5)
                    if r.status_code == 200:
                        ok_health = r
                        break
                except Exception:
                    pass
                time.sleep(0.15)
            assert ok_health is not None, f"Embedded runtime server failed to start! stderr={proc.stderr.read().decode('utf-8','ignore') if proc.poll() is not None else 'running'}"
            hj = ok_health.json()
            assert hj["ok"] is True and hj["version"] == APP_VERSION
            assert ok_health.headers.get("access-control-allow-origin") != "*"

            # Tokenless requests MUST return 401
            assert requests.get(f"{base}/alerts", timeout=1.0).status_code == 401
            assert requests.post(f"{base}/test-alert", json={}, timeout=1.0).status_code == 401
            assert requests.get(f"{base}/config", headers={"X-Ghost-Token": "wrong"}, timeout=1.0).status_code == 401

            # Read DPAPI-encrypted token created by embedded server
            token = load_or_create_api_token(data_root)
            hdrs = {"X-Ghost-Token": token}

            # Tokened requests MUST return 200
            r_al = requests.get(f"{base}/alerts", headers=hdrs, timeout=1.0)
            assert r_al.status_code == 200 and "alerts" in r_al.json()

            # Partial /config merge must preserve cooldown_seconds (20.0)
            r_cfg = requests.post(
                f"{base}/config",
                headers=hdrs,
                json={"camera_name": "Test Reyon 1", "sensitivity_tier": "low"},
                timeout=2.0,
            )
            assert r_cfg.status_code == 200
            cfg_out = r_cfg.json()["config"]
            assert cfg_out["camera_name"] == "Test Reyon 1"
            assert cfg_out["cooldown_seconds"] == 20.0
            assert cfg_out["save_face_crops"] is False

            # Graceful /shutdown must exit cleanly in <3s
            r_sd = requests.post(f"{base}/shutdown", headers=hdrs, timeout=2.0)
            assert r_sd.status_code == 200
            rc = proc.wait(timeout=4.0)
            assert rc == 0, f"Expected clean exit 0, got {rc}"

            # Verify engine.log exists and does NOT leak API token
            log_file = data_root / "logs" / "engine.log"
            assert log_file.is_file()
            assert token not in log_file.read_text(encoding="utf-8", errors="ignore")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=3.0)
    print("TEST_CLEAN_PATH_EMBEDDED_RUNTIME_AND_API_AUTH_OK")


if __name__ == "__main__":
    test_dpapi_roundtrip_and_redaction()
    test_persistent_config_and_partial_merge()
    test_kvkk_face_crop_default_off_and_feedback_audit()
    test_zero_ultralytics_shipping_inference()
    test_multiple_shelf_polygons_per_camera()
    test_embedded_runtime_clean_path_and_api_auth()
    print("ALL_V21_PRODUCT_TESTS_PASSED")
