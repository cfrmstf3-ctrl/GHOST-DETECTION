"""Automated Hot Encrypted SQLite Backup & Integrity Verifier for Ghost Central Hub.

Features:
  - Uses SQLite Online Backup API (`conn.backup()`) so the live WAL database can be backed up
    with ZERO downtime and ZERO lock corruption.
  - Compresses (`gzip`) and encrypts with the Hub's AES-256-GCM vault key (`hub_vault.Vault`)
    so even backup files contain ZERO plaintext customer data.
  - Verifies EVERY backup immediately after writing by decrypting, decompressing, and running
    `PRAGMA integrity_check` in a temporary file.
  - Retains the last N rolling backups (default 14 days), writes `last_backup.json` status for
    the Central Hub Admin Dashboard, and optionally syncs off-site via `rclone`, `aws s3 cp`,
    or `scp` when env vars (`BACKUP_RCLONE_REMOTE`, `BACKUP_S3_URI`, `BACKUP_SCP_TARGET`) are set.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from hub_vault import Vault, read_settings, write_private

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = Path(os.environ.get("HUB_DB_PATH", str(BASE_DIR / "data" / "hub.db")))
DEFAULT_BACKUP_DIR = Path(os.environ.get("HUB_BACKUP_DIR", "/var/backups/ghost-hub"))


def _load_hub_env() -> None:
    cred_dir = os.environ.get("CREDENTIALS_DIRECTORY", "").strip()
    if cred_dir:
        for cname in ("ghost-hub-ayar", "settings"):
            cred_file = Path(cred_dir) / cname
            if cred_file.is_file():
                for k, v in read_settings(cred_file.read_text(encoding="utf-8", errors="ignore")).items():
                    os.environ.setdefault(k, v)
                break
    env_file = BASE_DIR / ".env"
    if env_file.is_file():
        for k, v in read_settings(env_file.read_text(encoding="utf-8", errors="ignore")).items():
            os.environ.setdefault(k, v)


def _load_vault(db_path: Path) -> Vault:
    _load_hub_env()
    key_hex = os.environ.get("HUB_DATA_KEY", "").strip()
    if not key_hex:
        key_file = db_path.resolve().parent.with_name("hub_data.key")
        if key_file.is_file():
            key_hex = key_file.read_text(encoding="ascii", errors="ignore").strip()
    return Vault(key_hex)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_encrypted_backup(
    db_path: Optional[Path] = None,
    backup_dir: Optional[Path] = None,
    vault: Optional[Vault] = None,
    keep_count: int = 14,
) -> Dict[str, Any]:
    _load_hub_env()
    db_path = Path(db_path) if db_path is not None else Path(os.environ.get("HUB_DB_PATH", str(DEFAULT_DB_PATH)))
    backup_dir = Path(backup_dir) if backup_dir is not None else Path(os.environ.get("HUB_BACKUP_DIR", str(DEFAULT_BACKUP_DIR)))
    if not db_path.is_file():
        raise FileNotFoundError(f"Hub veritabani bulunamadi: {db_path}")

    backup_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(backup_dir, 0o700)
    except OSError:
        pass

    v = vault or _load_vault(db_path)
    now_dt = datetime.now(timezone.utc)
    stamp = now_dt.strftime("%Y%m%d_%H%M%S")
    out_file = backup_dir / f"hub_{stamp}.db.gz.enc"

    with tempfile.TemporaryDirectory(prefix="ghost_hub_bk_") as td:
        tmp_db = Path(td) / "snapshot.db"
        src_conn = sqlite3.connect(str(db_path), timeout=20.0)
        dst_conn = sqlite3.connect(str(tmp_db))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()

        raw_db = tmp_db.read_bytes()
        gz_bytes = gzip.compress(raw_db, compresslevel=6)
        enc_bytes = v.seal(gz_bytes, f"backup:{out_file.name}")

        write_private(out_file, enc_bytes)

        # Immediate round-trip decrypt + decompress + SQLite PRAGMA integrity_check verification
        check_gz = v.open(out_file.read_bytes(), f"backup:{out_file.name}")
        check_raw = gzip.decompress(check_gz)
        verify_db = Path(td) / "verify.db"
        verify_db.write_bytes(check_raw)
        chk_conn = sqlite3.connect(str(verify_db))
        try:
            res = chk_conn.execute("PRAGMA integrity_check").fetchone()
            verified = bool(res and str(res[0]).lower() == "ok")
        finally:
            chk_conn.close()
        if not verified:
            out_file.unlink(missing_ok=True)
            raise RuntimeError("Yedek butunluk dogrulamasi (PRAGMA integrity_check) basarisiz!")

    # Prune old rolling backups
    existing = sorted(backup_dir.glob("hub_*.db.gz.enc"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in existing[max(1, int(keep_count)):]:
        try:
            old.unlink()
        except OSError:
            pass

    # Optional off-site sync (Cloudflare R2 / S3 / rclone / SCP)
    offsite_status = "yerel_vds_sifreli"
    rclone_dest = os.environ.get("BACKUP_RCLONE_REMOTE", "").strip()
    s3_uri = os.environ.get("BACKUP_S3_URI", "").strip()
    scp_target = os.environ.get("BACKUP_SCP_TARGET", "").strip()
    if rclone_dest and shutil.which("rclone"):
        r = subprocess.run(["rclone", "copy", str(out_file), rclone_dest], capture_output=True, text=True, timeout=120)
        offsite_status = f"rclone_ok:{rclone_dest}" if r.returncode == 0 else f"rclone_err:{r.stderr.strip()[:80]}"
    elif s3_uri and shutil.which("aws"):
        r = subprocess.run(["aws", "s3", "cp", str(out_file), f"{s3_uri.rstrip('/')}/{out_file.name}"], capture_output=True, text=True, timeout=120)
        offsite_status = f"s3_ok:{s3_uri}" if r.returncode == 0 else f"s3_err:{r.stderr.strip()[:80]}"
    elif scp_target and shutil.which("scp"):
        r = subprocess.run(["scp", "-o", "BatchMode=yes", str(out_file), scp_target], capture_output=True, text=True, timeout=120)
        offsite_status = f"scp_ok:{scp_target}" if r.returncode == 0 else f"scp_err:{r.stderr.strip()[:80]}"

    status = {
        "ok": True,
        "utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ts": time.time(),
        "file": out_file.name,
        "size_kb": round(out_file.stat().st_size / 1024.0, 1),
        "sha256": _sha256_bytes(enc_bytes)[:16],
        "verified": True,
        "retained_count": min(len(existing), max(1, int(keep_count))),
        "offsite": offsite_status,
    }
    status_path = backup_dir / "last_backup.json"
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(status_path, 0o600)
    except OSError:
        pass
    return status


def read_last_backup_status(backup_dir: Path = DEFAULT_BACKUP_DIR) -> Optional[Dict[str, Any]]:
    p = Path(backup_dir) / "last_backup.json"
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else None
    except Exception:
        return None


if __name__ == "__main__":
    info = run_encrypted_backup()
    print(json.dumps(info, ensure_ascii=False))
