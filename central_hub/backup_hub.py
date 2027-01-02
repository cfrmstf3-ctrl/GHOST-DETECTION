"""Automated Hot Encrypted Backup & Integrity Verifier for Ghost Central Hub (SQLite WAL + PostgreSQL).

Features:
  - Dual-engine automatic detection:
      * PostgreSQL (`HUB_DATABASE_URL` / `DATABASE_URL`): runs consistent MVCC snapshot
        `pg_dump --format=custom --no-owner --no-privileges` with ZERO locks, compresses with gzip,
        encrypts with AES-256-GCM (`hub_vault.Vault`), and immediately verifies round-trip integrity
        via decrypt + decompress + `pg_restore --list`.
      * SQLite WAL (`hub.db`): runs Online Backup API (`conn.backup()`) with ZERO downtime,
        compresses + AES-256-GCM encrypts, and verifies round-trip via `PRAGMA integrity_check`.
  - Retains the last N rolling backups (default 14 days), writes `last_backup.json` status for
    the Central Hub Admin Dashboard, and optionally syncs off-site via `rclone`, `aws s3 cp`,
    or `scp` when env vars (`BACKUP_RCLONE_REMOTE`, `BACKUP_S3_URI`, `BACKUP_SCP_TARGET`) are set.
"""

from __future__ import annotations

import gzip
import hashlib
import hmac
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from db_backend import is_postgres_url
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


def _sign_s3_sigv4(
    method: str,
    endpoint_url: str,
    bucket: str,
    object_key: str,
    payload_sha256: str,
    *,
    access_key: str,
    secret_key: str,
    region: str = "auto",
    now_utc: Optional[datetime] = None,
) -> Tuple[str, Dict[str, str]]:
    """Build an AWS SigV4 signed PUT URL + headers (zero external deps; R2 / B2 / S3 / MinIO)."""
    dt = now_utc or datetime.now(timezone.utc)
    amz_date = dt.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = dt.strftime("%Y%m%d")
    base = endpoint_url.rstrip("/")
    parsed = urllib.parse.urlsplit(base)
    host = parsed.netloc
    clean_bucket = bucket.strip("/")
    clean_key = object_key.lstrip("/")
    canonical_uri = f"/{urllib.parse.quote(clean_bucket, safe='')}/{urllib.parse.quote(clean_key, safe='/')}"
    canonical_headers = f"host:{host}\nx-amz-content-sha256:{payload_sha256}\nx-amz-date:{amz_date}\n"
    signed_headers = "host;x-amz-content-sha256;x-amz-date"
    canonical_request = "\n".join([method, canonical_uri, "", canonical_headers, signed_headers, payload_sha256])
    credential_scope = f"{date_stamp}/{region}/s3/aws4_request"
    string_to_sign = "\n".join([
        "AWS4-HMAC-SHA256",
        amz_date,
        credential_scope,
        hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
    ])

    def _hmac(key_b: bytes, msg: str) -> bytes:
        return hmac.new(key_b, msg.encode("utf-8"), hashlib.sha256).digest()

    k_date = _hmac(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _hmac(k_date, region)
    k_service = _hmac(k_region, "s3")
    k_signing = _hmac(k_service, "aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    auth = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{credential_scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    full_url = f"{parsed.scheme}://{host}{canonical_uri}"
    headers = {
        "Host": host,
        "x-amz-content-sha256": payload_sha256,
        "x-amz-date": amz_date,
        "Authorization": auth,
        "Content-Type": "application/octet-stream",
    }
    return full_url, headers


def _upload_s3_sigv4(
    out_file: Path,
    *,
    endpoint_url: str,
    bucket: str,
    access_key: str,
    secret_key: str,
    region: str = "auto",
    prefix: str = "ghost-hub-backups",
    timeout_sec: float = 45.0,
) -> Tuple[bool, str]:
    raw = out_file.read_bytes()
    sha = _sha256_bytes(raw)
    obj_key = f"{prefix.strip('/')}/{out_file.name}" if prefix.strip("/") else out_file.name
    url, headers = _sign_s3_sigv4(
        "PUT",
        endpoint_url,
        bucket,
        obj_key,
        sha,
        access_key=access_key,
        secret_key=secret_key,
        region=region or "auto",
    )
    req = urllib.request.Request(url, data=raw, headers=headers, method="PUT")
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_sec)) as resp:
            if 200 <= int(resp.status) < 300:
                return True, f"s3_sigv4_ok:{bucket}/{obj_key}"
            return False, f"s3_sigv4_http_{resp.status}"
    except Exception as exc:
        return False, f"s3_sigv4_err:{str(exc)[:80]}"


def _sync_offsite(out_file: Path) -> str:
    offsite_status = "yerel_vds_sifreli"
    # 1) Native zero-dependency S3 / Cloudflare R2 / Backblaze B2 SigV4 PUT
    s3_ep = os.environ.get("BACKUP_S3_ENDPOINT", "").strip()
    s3_bkt = os.environ.get("BACKUP_S3_BUCKET", "").strip()
    s3_ak = os.environ.get("BACKUP_S3_ACCESS_KEY", "").strip()
    s3_sk = os.environ.get("BACKUP_S3_SECRET_KEY", "").strip()
    if s3_ep and s3_bkt and s3_ak and s3_sk:
        ok, msg = _upload_s3_sigv4(
            out_file,
            endpoint_url=s3_ep,
            bucket=s3_bkt,
            access_key=s3_ak,
            secret_key=s3_sk,
            region=os.environ.get("BACKUP_S3_REGION", "auto").strip() or "auto",
            prefix=os.environ.get("BACKUP_S3_PREFIX", "ghost-hub-backups").strip(),
        )
        return msg if ok else msg
    # 2) Optional external CLI syncs (rclone / aws cli / scp)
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
    return offsite_status


def run_encrypted_backup(
    db_path: Optional[Path] = None,
    backup_dir: Optional[Path] = None,
    vault: Optional[Vault] = None,
    keep_count: int = 14,
    database_url: str = "",
) -> Dict[str, Any]:
    _load_hub_env()
    db_path = Path(db_path) if db_path is not None else Path(os.environ.get("HUB_DB_PATH", str(DEFAULT_DB_PATH)))
    backup_dir = Path(backup_dir) if backup_dir is not None else Path(os.environ.get("HUB_BACKUP_DIR", str(DEFAULT_BACKUP_DIR)))
    eff_pg_url = str(database_url or os.environ.get("HUB_DATABASE_URL", "") or os.environ.get("DATABASE_URL", "")).strip()
    use_pg = is_postgres_url(eff_pg_url)

    backup_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(backup_dir, 0o700)
    except OSError:
        pass

    v = vault or _load_vault(db_path)
    now_dt = datetime.now(timezone.utc)
    stamp = now_dt.strftime("%Y%m%d_%H%M%S")

    if use_pg:
        pg_dump = shutil.which("pg_dump")
        pg_restore = shutil.which("pg_restore")
        if not pg_dump or not pg_restore:
            raise RuntimeError("PostgreSQL yedekleme icin pg_dump ve pg_restore kurulu olmali.")
        out_file = backup_dir / f"hub_pg_{stamp}.dump.gz.enc"
        with tempfile.TemporaryDirectory(prefix="ghost_hub_pgbk_") as td:
            raw_dump = Path(td) / "snapshot.dump"
            proc = subprocess.run(
                [pg_dump, "--format=custom", "--no-owner", "--no-privileges", "--file", str(raw_dump), eff_pg_url],
                capture_output=True,
                text=True,
                timeout=180,
            )
            if proc.returncode != 0 or not raw_dump.is_file():
                raise RuntimeError(f"pg_dump basarisiz: {(proc.stderr or proc.stdout).strip()[:200]}")

            gz_bytes = gzip.compress(raw_dump.read_bytes(), compresslevel=6)
            enc_bytes = v.seal(gz_bytes, f"backup:{out_file.name}")
            write_private(out_file, enc_bytes)

            # Immediate round-trip decrypt + decompress + pg_restore TOC integrity verification
            check_gz = v.open(out_file.read_bytes(), f"backup:{out_file.name}")
            verify_dump = Path(td) / "verify.dump"
            verify_dump.write_bytes(gzip.decompress(check_gz))
            chk = subprocess.run([pg_restore, "--list", str(verify_dump)], capture_output=True, text=True, timeout=60)
            if chk.returncode != 0 or "TABLE" not in chk.stdout:
                out_file.unlink(missing_ok=True)
                raise RuntimeError(f"pg_restore yedek dogrulamasi basarisiz: {chk.stderr.strip()[:160]}")
        engine_lbl = "postgresql"
        glob_pat = "hub_*.enc"
    else:
        if not db_path.is_file():
            raise FileNotFoundError(f"Hub veritabani bulunamadi: {db_path}")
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
        engine_lbl = "sqlite"
        glob_pat = "hub_*.enc"

    existing = sorted(backup_dir.glob(glob_pat), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in existing[max(1, int(keep_count)):]:
        try:
            old.unlink()
        except OSError:
            pass

    status = {
        "ok": True,
        "engine": engine_lbl,
        "utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ts": time.time(),
        "file": out_file.name,
        "size_kb": round(out_file.stat().st_size / 1024.0, 1),
        "sha256": _sha256_bytes(enc_bytes)[:16],
        "verified": True,
        "retained_count": min(len(existing), max(1, int(keep_count))),
        "offsite": _sync_offsite(out_file),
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
