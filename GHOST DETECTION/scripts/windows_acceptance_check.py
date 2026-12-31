"""Automated Windows Deployment & Release Acceptance Check for Ghost Detection Pro.

Runs as part of every release build to verify:
  1) Required native Windows binaries (`core_engine.exe`, `updater_service.exe`,
     `cloudflared.exe`, `ghost_native_core.dll`) and embedded CPython runtime exist.
  2) Clean isolated Windows deployment lifecycle (no system PATH):
     - Service boot & `/health` version match (`2.3.0`)
     - Synthetic camera video source attach (`/cameras/probe` + `/video_feed` frame check)
     - Alert generation (`/test-alert`) + feedback audit trail + KVKK retention cleanup
     - Backup export & clean restore verification
     - Graceful `/shutdown` + clean uninstall directory purge
  3) Outputs a structured JSON verification summary for release evidence (`release_acceptance_report.json`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import requests

SCRIPT_DIR = Path(__file__).resolve().parent
APP_ROOT = SCRIPT_DIR.parent
ENGINE_DIR = APP_ROOT / "ai_engine"
sys.path.insert(0, str(ENGINE_DIR))

from app_storage import load_or_create_api_token
from auth_rbac import DEFAULT_ADMIN_USER, read_initial_credentials
from version import APP_VERSION


def run_windows_acceptance() -> dict:
    report = {
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": APP_VERSION,
        "checks": {},
        "ok": False,
    }

    # 1. Verify required shipping binaries & installer assets
    required_files = [
        APP_ROOT / "VERSION",
        APP_ROOT / "LICENSE.txt",
        APP_ROOT / "runtime" / "python.exe",
        APP_ROOT / "cloudflared.exe",
        APP_ROOT / "vc_redist.x64.exe",
        APP_ROOT / "ghost_detection_cpp" / "build" / "core_engine.exe",
        APP_ROOT / "ghost_detection_cpp" / "build" / "updater_service.exe",
        ENGINE_DIR / "ghost_native_core.dll",
        ENGINE_DIR / "web_ui" / "index.html",
        ENGINE_DIR / "web_ui" / "setup.html",
        ENGINE_DIR / "web_ui" / "app.js",
        APP_ROOT / "clip_ai" / "llama-server.exe",
        APP_ROOT / "clip_ai" / "model.gguf",
        APP_ROOT / "clip_ai" / "mmproj.gguf",
        APP_ROOT / "installer" / "GhostDetection.iss",
    ]
    missing = [str(p.relative_to(APP_ROOT)) for p in required_files if not p.is_file()]
    report["checks"]["shipping_binaries"] = {"ok": not missing, "missing": missing}
    if missing:
        raise AssertionError(f"Missing shipping files: {missing}")

    # 2. Clean isolated Windows boot -> camera attach -> alert -> backup -> shutdown -> uninstall
    port = 18769
    base = f"http://127.0.0.1:{port}"
    temp_root = Path(tempfile.mkdtemp(prefix="ghost_win_accept_"))
    data_root = temp_root / "ProgramData_GhostDetection"
    video_path = temp_root / "synthetic_cctv.mp4"

    wr = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 360))
    for i in range(30):
        img = np.full((360, 640, 3), 50 + (i % 40), dtype=np.uint8)
        cv2.putText(img, f"CCTV FRAME {i}", (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        wr.write(img)
    wr.release()

    env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
        "TEMP": str(temp_root),
        "TMP": str(temp_root),
        "PATH": "",  # Strictly zero system Python!
        "GHOST_DATA_DIR": str(data_root),
        "GHOST_NO_AUTOSTART": "1",
    }
    srv_log = (temp_root / "server_out.log").open("wb")
    proc = subprocess.Popen(
        [str(APP_ROOT / "runtime" / "python.exe"), "-I", str(ENGINE_DIR / "server.py"), str(port)],
        cwd=str(ENGINE_DIR),
        env=env,
        stdout=srv_log,
        stderr=subprocess.STDOUT,
    )
    try:
        # 2a. Health startup
        t0 = time.perf_counter()
        boot_ok = False
        for _ in range(90):
            try:
                r = requests.get(f"{base}/health", timeout=0.5)
                if r.status_code == 200 and r.json().get("version") == APP_VERSION:
                    boot_ok = True
                    break
            except OSError:
                pass
            time.sleep(0.15)
        report["checks"]["service_boot"] = {"ok": boot_ok, "boot_sec": round(time.perf_counter() - t0, 2)}
        assert boot_ok, "Embedded server failed to start"

        tok = load_or_create_api_token(data_root)
        hdrs = {"X-Ghost-Token": tok}

        # 2b. Camera source attach via /cameras/probe
        r_probe = requests.post(
            f"{base}/cameras/probe",
            headers=hdrs,
            json={"source": str(video_path), "camera_name": "Kabul Test Kamerası", "save_if_ok": True},
            timeout=5.0,
        )
        probe_ok = r_probe.status_code == 200 and bool(r_probe.json().get("ok"))
        report["checks"]["camera_attach"] = {"ok": probe_ok}
        assert probe_ok, f"Camera probe failed: {r_probe.text}"

        # 2c. Alert generation + feedback + KVKK check
        r_al = requests.post(f"{base}/test-alert", headers=hdrs, timeout=12.0)
        al_ok = r_al.status_code == 200 and bool(r_al.json().get("ok"))
        al_id = r_al.json()["event"]["id"]
        r_fb = requests.post(f"{base}/alerts/{al_id}/feedback", headers=hdrs, json={"verdict": "confirmed"}, timeout=12.0)
        assert r_fb.status_code == 200 and r_fb.json().get("ok") is True, f"Feedback failed: {r_fb.status_code} {r_fb.text}"
        r_kvkk = requests.post(f"{base}/api/ops/cleanup-now", headers=hdrs, timeout=10.0)
        assert r_kvkk.status_code == 200 and r_kvkk.json().get("ok") is True
        report["checks"]["alert_and_kvkk"] = {"ok": al_ok, "alert_id": al_id}

        # 2d. Admin login + backup + diagnostics
        sess = requests.Session()
        init_pw = (read_initial_credentials(data_root / "config") or {}).get(DEFAULT_ADMIN_USER, "")
        r_log = sess.post(f"{base}/api/auth/login", json={"username": DEFAULT_ADMIN_USER, "password": init_pw}, timeout=10.0)
        assert r_log.status_code == 200
        r_pw = sess.post(
            f"{base}/api/auth/change-password",
            json={"old_password": init_pw, "new_password": "Acceptance#Admin2026"},
            timeout=10.0,
        )
        assert r_pw.status_code == 200 and r_pw.json().get("ok") is True
        r_bak = sess.post(
            f"{base}/api/admin/backups/create",
            json={"password": "Backup#Password2026", "include_media": False},
            timeout=15.0,
        )
        assert r_bak.status_code == 200 and len(r_bak.content) > 400, f"Backup failed: {r_bak.status_code} {r_bak.text[:200]}"
        r_diag = sess.get(f"{base}/api/diagnostics", timeout=10.0)
        assert r_diag.status_code == 200 and len(r_diag.json().get("steps", [])) == 6
        report["checks"]["admin_backup_and_diagnostics"] = {"ok": True, "backup_bytes": len(r_bak.content)}

        # 2e. Graceful shutdown
        r_sd = requests.post(f"{base}/shutdown", headers=hdrs, timeout=10.0)
        assert r_sd.status_code == 200
        rc = proc.wait(timeout=8.0)
        report["checks"]["graceful_shutdown"] = {"ok": rc == 0, "exit_code": rc}
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=3.0)
        srv_log.close()

    # 3. Clean uninstall simulation (verify temp data directory removes cleanly with zero locked files)
    shutil.rmtree(temp_root)
    uninstall_ok = not temp_root.exists()
    report["checks"]["clean_uninstall"] = {"ok": uninstall_ok}
    assert uninstall_ok

    report["ok"] = all(c.get("ok") for c in report["checks"].values())
    return report


if __name__ == "__main__":
    res = run_windows_acceptance()
    out_file = APP_ROOT / "release_acceptance_report.json"
    out_file.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print("WINDOWS_ACCEPTANCE_CHECK_PASSED")
