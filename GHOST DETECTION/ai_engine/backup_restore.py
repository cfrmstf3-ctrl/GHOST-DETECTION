"""Encrypted, Verified Backup & Cross-PC Atomic Restore for Ghost Detection Pro.

Backs up and restores:
  - Store settings (`settings.json`, exported in portable form so restoring on a brand-new PC
    transparently re-encrypts RTSP/Telegram/Tunnel secrets under the new PC's Windows DPAPI!)
  - Shelf & Zone polygons (`shelves.json`, `zones.json`)
  - Incident cases & alert database (`incidents_state.json`, `alerts.db`)
  - Calibration state & feedback history (`store_calibration.json`, `store_feedback_log.jsonl`)
  - RBAC users, audit log, paired devices, issued licenses, and fleet registry
  - SHA-256 manifest verifying every archived file before restore + automatic pre-restore safety snapshot!

A backup holds every password of the shop and who did what when, so it is encrypted with a password the administrator
chooses. The copy this computer makes of itself before a restore has a password nobody knows, kept by Windows (DPAPI): it
opens on this computer only. Copies in `backups/` go after 30 days.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import secrets
import sqlite3
import tempfile
import time
from typing import Any, Dict, List, Optional
import zipfile

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app_storage import ConfigStore, dpapi_protect, dpapi_unprotect, ensure_data_dirs
from version import APP_VERSION, CONFIG_SCHEMA_VERSION

MAGIC = b"GHOST-YEDEK-1\n"  # then a line of JSON (salt, nonce, `pc_key` if Windows keeps the password), then the encrypted ZIP
SUFFIX = ".ghostyedek"
MIN_PASSWORD_LEN = 10
KEEP_DAYS, KEEP_COUNT = 30.0, 10

_CONFIG_FILES = (
    "shelves.json",
    "zones.json",
    "incidents_state.json",
    "store_calibration.json",
    "store_feedback_log.jsonl",
    "verdict_memory.json",
    "paired_devices.json",
    "rbac_audit.db",
    "licenses.db",
    "fleet_stores.json",
    "calibration_history.json",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _key(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**15, r=8, p=1, maxmem=64 * 1024 * 1024, dklen=32)


def seal_backup(zip_bytes: bytes, password: str = "") -> bytes:
    """Without a password it opens on this computer only."""
    head: Dict[str, str] = {}
    if not password:
        password = secrets.token_hex(32)
        head["pc_key"] = dpapi_protect(password)
    salt, nonce = secrets.token_bytes(16), secrets.token_bytes(12)
    head.update(salt=base64.b64encode(salt).decode("ascii"), nonce=base64.b64encode(nonce).decode("ascii"))
    top = MAGIC + json.dumps(head).encode("ascii") + b"\n"
    return top + AESGCM(_key(password, salt)).encrypt(nonce, zip_bytes, top)


def open_backup(data: bytes, password: str = "") -> bytes:
    """The ZIP in a backup. Those of versions before 2.5 are one already. ValueError: wrong password or damaged."""
    if not data.startswith(MAGIC):
        return data
    try:
        line, sealed = data[len(MAGIC) :].split(b"\n", 1)
        head = json.loads(line)
        password = password or dpapi_unprotect(str(head.get("pc_key") or ""))
        salt, nonce = base64.b64decode(head["salt"]), base64.b64decode(head["nonce"])
        return AESGCM(_key(password, salt)).decrypt(nonce, sealed, data[: len(data) - len(sealed)])
    except (InvalidTag, OSError, RuntimeError, KeyError, AttributeError, ValueError) as exc:
        raise ValueError("Yedek açılamadı: şifre yanlış, dosya bozuk ya da bu yedek başka bir bilgisayara ait.") from exc


def _sqlite_snapshot_bytes(db_path: Path) -> bytes:
    """Create a consistent SQLite backup snapshot even while the DB is open."""
    if not db_path.is_file():
        return b""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        src = sqlite3.connect(str(db_path), timeout=5.0)
        dst = sqlite3.connect(str(tmp_path))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


class BackupRestoreManager:
    """Exports and verifies atomic ZIP backups across machines."""

    def __init__(self, data_root: Optional[Path] = None, logger: Any = None) -> None:
        self.dirs = ensure_data_dirs(data_root)
        self.backups_dir = self.dirs["root"] / "backups"
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        self._logger = logger

    def create_backup_bytes(
        self,
        include_media: bool = False,
        source_hwid: str = "",
        note: str = "",
        password: str = "",
    ) -> Dict[str, Any]:
        """Build a verified, encrypted backup in memory and also save a copy to `backups/`. `password`: see `seal_backup`."""
        cfg_store = ConfigStore(data_root=self.dirs["root"])
        portable_cfg = cfg_store.load()
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename = f"ghost_backup_{stamp}{SUFFIX}"

        files_payload: Dict[str, bytes] = {
            "config/settings_portable.json": json.dumps(portable_cfg, ensure_ascii=False, indent=2).encode("utf-8"),
        }

        for fname in _CONFIG_FILES:
            p = self.dirs["config"] / fname
            if not p.is_file():
                continue
            if p.suffix.lower() == ".db":
                raw = _sqlite_snapshot_bytes(p)
            else:
                raw = p.read_bytes()
            if raw:
                files_payload[f"config/{fname}"] = raw

        alerts_db = self.dirs["alerts"] / "alerts.db"
        if alerts_db.is_file():
            raw_db = _sqlite_snapshot_bytes(alerts_db)
            if raw_db:
                files_payload["alerts/alerts.db"] = raw_db

        if include_media and self.dirs["alerts"].is_dir():
            media_budget = 64 * 1024 * 1024  # cap optional media bundle at 64 MB
            used = 0
            for mp in sorted(self.dirs["alerts"].iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                if not mp.is_file() or mp.suffix.lower() not in (".jpg", ".jpeg"):
                    continue
                b = mp.read_bytes()
                if used + len(b) > media_budget:
                    break
                files_payload[f"alerts/media/{mp.name}"] = b
                used += len(b)

        manifest = {
            "format": "ghost-backup-v1",
            "app_version": APP_VERSION,
            "config_schema_version": CONFIG_SCHEMA_VERSION,
            "created_utc": now_utc,
            "source_hwid": source_hwid,
            "note": note,
            "file_count": len(files_payload),
            "checksums": {arc: _sha256_bytes(data) for arc, data in sorted(files_payload.items())},
        }

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("backup_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
            for arc, data in sorted(files_payload.items()):
                zf.writestr(arc, data)
        zbytes = seal_backup(buf.getvalue(), password)

        # Persist archive copy locally so admin can inspect/re-download recent backups
        out_path = self.backups_dir / filename
        out_path.write_bytes(zbytes)
        if self._logger is not None:
            self._logger.info("Yedek olusturuldu: %s (%d dosya, %.1f KB)", filename, len(files_payload), len(zbytes) / 1024.0)

        return {
            "ok": True,
            "filename": filename,
            "path": str(out_path),
            "size_bytes": len(zbytes),
            "manifest": manifest,
            "bytes": zbytes,
        }

    def _copies(self) -> List[Path]:
        files = [p for pattern in (f"*{SUFFIX}", "*.zip") for p in self.backups_dir.glob(pattern)]
        return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)

    def clean(self, now: Optional[float] = None) -> int:
        """Encrypts what older versions left open (it opens on this computer only) and deletes old copies."""
        now = time.time() if now is None else float(now)
        removed = 0
        for old in self.backups_dir.glob("*.zip"):
            try:
                sealed = old.with_suffix(SUFFIX)
                sealed.write_bytes(seal_backup(old.read_bytes()))
                old.unlink()
            except OSError as exc:
                if self._logger is not None:
                    self._logger.warning("Eski yedek sifrelenemedi (%s): %s", old.name, exc)
        for i, p in enumerate(self._copies()):
            if i >= KEEP_COUNT or now - p.stat().st_mtime > KEEP_DAYS * 86400.0:
                try:
                    p.unlink()
                    removed += 1
                except OSError:
                    continue
        return removed

    def list_backups(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for p in self._copies()[:30]:
            st = p.stat()
            out.append(
                {
                    "filename": p.name,
                    "size_kb": round(st.st_size / 1024.0, 1),
                    "modified_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )
        return out

    def verify_backup_zip(self, zip_bytes: bytes) -> Dict[str, Any]:
        """Validate ZIP integrity, manifest structure, and SHA-256 checksum of every archived file."""
        try:
            zf = zipfile.ZipFile(io.BytesIO(zip_bytes), "r")
        except zipfile.BadZipFile as exc:
            return {"ok": False, "error": f"Geçersiz ZIP yedek dosyası: {exc}"}

        with zf:
            if "backup_manifest.json" not in zf.namelist():
                return {"ok": False, "error": "Yedek arşivinde backup_manifest.json bulunamadı."}
            try:
                manifest = json.loads(zf.read("backup_manifest.json").decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return {"ok": False, "error": f"Manifest okunamadı: {exc}"}

            checksums = manifest.get("checksums")
            if not isinstance(checksums, dict) or not checksums:
                return {"ok": False, "error": "Manifest dosya doğrulama özetleri eksik."}

            mismatches: List[str] = []
            for arc, expected_sha in checksums.items():
                if arc not in zf.namelist():
                    mismatches.append(f"Eksik dosya: {arc}")
                    continue
                if _sha256_bytes(zf.read(arc)) != expected_sha:
                    mismatches.append(f"Bozuk checksum: {arc}")
            if mismatches:
                return {"ok": False, "error": "Yedek bütünlük doğrulaması başarısız.", "mismatches": mismatches}

            return {"ok": True, "manifest": manifest, "verified_files": len(checksums)}

    def restore_backup_zip(
        self,
        data: bytes,
        create_safety_backup: bool = True,
        password: str = "",
    ) -> Dict[str, Any]:
        """Open and verify a backup, snapshot current state, atomically restore files & re-encrypt DPAPI secrets."""
        try:
            zip_bytes = open_backup(data, password)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        check = self.verify_backup_zip(zip_bytes)
        if not check.get("ok"):
            return check

        safety_file = ""
        if create_safety_backup:
            try:
                snap = self.create_backup_bytes(include_media=False, note="pre_restore_safety")
                safety_file = str(snap.get("filename", ""))
            except OSError as exc:
                if self._logger is not None:
                    self._logger.warning("Geri yukleme oncesi guvenlik yedegi alinamadi: %s", exc)

        restored_files: List[str] = []
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            # 1) Restore portable settings -> re-encrypted with THIS Windows PC's DPAPI!
            if "config/settings_portable.json" in zf.namelist():
                portable_cfg = json.loads(zf.read("config/settings_portable.json").decode("utf-8"))
                if isinstance(portable_cfg, dict):
                    cfg_store = ConfigStore(data_root=self.dirs["root"])
                    cfg_store.save(portable_cfg)
                    restored_files.append("config/settings.json")

            # 2) Restore config JSONs, JSONLs & SQLite DBs safely via atomic temp replacement
            for fname in _CONFIG_FILES:
                arc = f"config/{fname}"
                if arc not in zf.namelist():
                    continue
                dst = self.dirs["config"] / fname
                tmp = dst.with_suffix(dst.suffix + ".restore_tmp")
                tmp.write_bytes(zf.read(arc))
                tmp.replace(dst)
                restored_files.append(arc)

            # 3) Restore alerts.db & optional media
            if "alerts/alerts.db" in zf.namelist():
                dst = self.dirs["alerts"] / "alerts.db"
                tmp = dst.with_suffix(".db.restore_tmp")
                tmp.write_bytes(zf.read("alerts/alerts.db"))
                tmp.replace(dst)
                restored_files.append("alerts/alerts.db")

            for name in zf.namelist():
                if name.startswith("alerts/media/") and not name.endswith("/"):
                    safe_name = Path(name).name
                    dst = self.dirs["alerts"] / safe_name
                    dst.write_bytes(zf.read(name))
                    restored_files.append(f"alerts/{safe_name}")

        # 4) Post-restore live integrity check (verify settings decrypt & alerts.db queries succeed)
        verify = self._verify_live_after_restore()
        if self._logger is not None:
            self._logger.info("Yedek geri yuklendi: %d dosya | dogrulama=%s", len(restored_files), verify["ok"])

        return {
            "ok": verify["ok"],
            "restored_count": len(restored_files),
            "restored_files": restored_files,
            "safety_backup": safety_file,
            "manifest": check["manifest"],
            "post_restore_verification": verify,
        }

    def _verify_live_after_restore(self) -> Dict[str, Any]:
        checks: Dict[str, Any] = {"settings_ok": False, "alerts_db_ok": True, "alerts_count": 0}
        try:
            cfg = ConfigStore(data_root=self.dirs["root"]).load()
            checks["settings_ok"] = isinstance(cfg, dict) and bool(cfg.get("version"))
            checks["store_name"] = cfg.get("store_name", "")
        except (OSError, ValueError, RuntimeError) as exc:
            checks["settings_error"] = str(exc)

        alerts_db = self.dirs["alerts"] / "alerts.db"
        if alerts_db.is_file():
            try:
                conn = sqlite3.connect(str(alerts_db), timeout=3.0)
                try:
                    cnt = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()
                    checks["alerts_count"] = int(cnt[0]) if cnt else 0
                finally:
                    conn.close()
            except sqlite3.Error as exc:
                checks["alerts_db_ok"] = False
                checks["alerts_db_error"] = str(exc)

        checks["ok"] = bool(checks["settings_ok"] and checks["alerts_db_ok"])
        return checks
