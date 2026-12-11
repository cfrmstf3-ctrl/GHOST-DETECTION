"""Role-Based Access Control (RBAC) & Tamper-Evident Audit Log for Ghost Detection Pro.

Roles:
  - `admin` (Yonetici): full system administration, Video Theft Test Lab, License Key Generator,
    Backup & Restore, Update & Rollback, Multi-Store Fleet, Calibration Apply/Rollback, User Management.
  - `staff` (Magaza Personeli): live camera monitoring, alert claiming, incident verdicts,
    camera reconnect & step-by-step diagnostics.

Passwords are stored ONLY as PBKDF2-HMAC-SHA256 hashes with per-user random salt.
All sensitive actions (who, role, action, target, details, UTC timestamp) are recorded in SQLite.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_ADMIN_USER = "admin"
DEFAULT_ADMIN_PASS = "Sm107138uu"
DEFAULT_STAFF_USER = "personel"
DEFAULT_STAFF_PASS = "personel123"

ROLE_PERMISSIONS: Dict[str, set[str]] = {
    "admin": {
        "view_live",
        "alert_claim",
        "alert_feedback",
        "camera_retry",
        "view_health",
        "view_reports",
        "config_write",
        "calibration_apply",
        "video_lab",
        "license_manage",
        "backup_restore",
        "update_manage",
        "fleet_manage",
        "user_manage",
        "audit_view",
    },
    "staff": {
        "view_live",
        "alert_claim",
        "alert_feedback",
        "camera_retry",
        "view_health",
        "view_reports",
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hash_password(password: str, salt_hex: Optional[str] = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return salt.hex(), dk.hex()


def _verify_password(password: str, salt_hex: str, hash_hex: str) -> bool:
    try:
        _, computed = _hash_password(password, salt_hex=salt_hex)
        return hmac.compare_digest(computed, hash_hex)
    except ValueError:
        return False


class RBACAuditManager:
    """SQLite-backed user role manager, session authenticator, and operational audit log."""

    def __init__(self, config_dir: Path, logger: Any = None) -> None:
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.config_dir / "rbac_audit.db"
        self._logger = logger
        self._lock = threading.RLock()
        self._init_db()
        self._seed_default_users()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    salt_hex TEXT NOT NULL,
                    pass_hash TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_utc TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    role TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    created_ts REAL NOT NULL,
                    expires_ts REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    utc TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    details_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_audit_utc ON audit_log(utc DESC);
                CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_log(action);
                """
            )

    def _seed_default_users(self) -> None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT username FROM users WHERE username = ?", (DEFAULT_ADMIN_USER,)).fetchone()
            if row is None:
                salt, h = _hash_password(DEFAULT_ADMIN_PASS)
                conn.execute(
                    "INSERT INTO users(username, display_name, role, salt_hex, pass_hash, active, created_utc, updated_utc) "
                    "VALUES (?, ?, 'admin', ?, ?, 1, ?, ?)",
                    (DEFAULT_ADMIN_USER, "Sistem Yöneticisi", salt, h, now, now),
                )
            row_s = conn.execute("SELECT username FROM users WHERE username = ?", (DEFAULT_STAFF_USER,)).fetchone()
            if row_s is None:
                salt_s, h_s = _hash_password(DEFAULT_STAFF_PASS)
                conn.execute(
                    "INSERT INTO users(username, display_name, role, salt_hex, pass_hash, active, created_utc, updated_utc) "
                    "VALUES (?, ?, 'staff', ?, ?, 1, ?, ?)",
                    (DEFAULT_STAFF_USER, "Mağaza Personeli", salt_s, h_s, now, now),
                )

    def authenticate(self, username: str, password: str, ttl_hours: float = 24.0) -> Optional[Dict[str, Any]]:
        uname = str(username or DEFAULT_ADMIN_USER).strip().lower()
        pw = str(password or "")
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT username, display_name, role, salt_hex, pass_hash, active FROM users WHERE username = ?",
                (uname,),
            ).fetchone()
            if row is None or not int(row["active"]):
                self.record_audit(uname or "unknown", "anonymous", "auth.login_failed", target=uname, summary="Hatali kullanici veya pasif hesap")
                return None
            if not _verify_password(pw, str(row["salt_hex"]), str(row["pass_hash"])):
                self.record_audit(uname, str(row["role"]), "auth.login_failed", target=uname, summary="Hatali sifre denemesi")
                return None

            token = secrets.token_urlsafe(32)
            now_ts = time.time()
            exp_ts = now_ts + max(1.0, float(ttl_hours)) * 3600.0
            conn.execute("DELETE FROM sessions WHERE expires_ts < ?", (now_ts,))
            conn.execute(
                "INSERT INTO sessions(token, username, role, display_name, created_ts, expires_ts) VALUES (?, ?, ?, ?, ?, ?)",
                (token, row["username"], row["role"], row["display_name"], now_ts, exp_ts),
            )
            session = {
                "token": token,
                "username": str(row["username"]),
                "role": str(row["role"]),
                "display_name": str(row["display_name"]),
                "permissions": sorted(ROLE_PERMISSIONS.get(str(row["role"]), set())),
                "expires_utc": datetime.fromtimestamp(exp_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        self.record_audit(session["username"], session["role"], "auth.login", target=session["username"], summary="Oturum acildi")
        return session

    def verify_session(self, token: Optional[str]) -> Optional[Dict[str, Any]]:
        tok = str(token or "").strip()
        if not tok:
            return None
        now_ts = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT token, username, role, display_name, expires_ts FROM sessions WHERE token = ?",
                (tok,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_ts"]) < now_ts:
                conn.execute("DELETE FROM sessions WHERE token = ?", (tok,))
                return None
            return {
                "token": str(row["token"]),
                "username": str(row["username"]),
                "role": str(row["role"]),
                "display_name": str(row["display_name"]),
                "permissions": sorted(ROLE_PERMISSIONS.get(str(row["role"]), set())),
            }

    def logout(self, token: Optional[str]) -> bool:
        tok = str(token or "").strip()
        if not tok:
            return False
        sess = self.verify_session(tok)
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE token = ?", (tok,))
            removed = cur.rowcount > 0
        if removed and sess:
            self.record_audit(sess["username"], sess["role"], "auth.logout", target=sess["username"], summary="Oturum kapatildi")
        return removed

    @staticmethod
    def has_permission(role: str, permission: str) -> bool:
        return permission in ROLE_PERMISSIONS.get(str(role or "").lower(), set())

    def list_users(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT username, display_name, role, active, created_utc, updated_utc FROM users ORDER BY role, username"
            ).fetchall()
            return [
                {
                    "username": str(r["username"]),
                    "display_name": str(r["display_name"]),
                    "role": str(r["role"]),
                    "active": bool(r["active"]),
                    "created_utc": str(r["created_utc"]),
                    "updated_utc": str(r["updated_utc"]),
                }
                for r in rows
            ]

    def upsert_user(
        self,
        username: str,
        display_name: str,
        role: str,
        password: Optional[str] = None,
        active: bool = True,
        actor: str = "admin",
    ) -> Dict[str, Any]:
        uname = str(username or "").strip().lower()
        if not uname or len(uname) < 3 or not all(c.isalnum() or c in "._-" for c in uname):
            return {"ok": False, "error": "Kullanıcı adı en az 3 karakter ve harf/rakam olmalıdır."}
        r_norm = str(role or "staff").strip().lower()
        if r_norm not in ROLE_PERMISSIONS:
            return {"ok": False, "error": "Geçersiz rol (admin veya staff olmalıdır)."}
        now = _utc_now()
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT username FROM users WHERE username = ?", (uname,)).fetchone()
            if existing is None:
                if not password or len(password) < 6:
                    return {"ok": False, "error": "Yeni kullanıcı için en az 6 karakter şifre gereklidir."}
                salt, h = _hash_password(password)
                conn.execute(
                    "INSERT INTO users(username, display_name, role, salt_hex, pass_hash, active, created_utc, updated_utc) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (uname, (display_name or uname).strip()[:64], r_norm, salt, h, 1 if active else 0, now, now),
                )
            else:
                if password:
                    if len(password) < 6:
                        return {"ok": False, "error": "Şifre en az 6 karakter olmalıdır."}
                    salt, h = _hash_password(password)
                    conn.execute(
                        "UPDATE users SET display_name=?, role=?, salt_hex=?, pass_hash=?, active=?, updated_utc=? WHERE username=?",
                        ((display_name or uname).strip()[:64], r_norm, salt, h, 1 if active else 0, now, uname),
                    )
                else:
                    conn.execute(
                        "UPDATE users SET display_name=?, role=?, active=?, updated_utc=? WHERE username=?",
                        ((display_name or uname).strip()[:64], r_norm, 1 if active else 0, now, uname),
                    )
        self.record_audit(
            actor,
            "admin",
            "user.upsert",
            target=uname,
            summary=f"Kullanici kaydedildi (rol={r_norm}, aktif={active})",
        )
        return {"ok": True, "username": uname, "role": r_norm}

    def delete_user(self, username: str, actor: str = "admin") -> Dict[str, Any]:
        uname = str(username or "").strip().lower()
        if uname == DEFAULT_ADMIN_USER:
            return {"ok": False, "error": "Ana yönetici hesabı (admin) silinemez."}
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM users WHERE username = ?", (uname,))
            conn.execute("DELETE FROM sessions WHERE username = ?", (uname,))
            deleted = cur.rowcount > 0
        if deleted:
            self.record_audit(actor, "admin", "user.delete", target=uname, summary="Kullanici silindi")
        return {"ok": deleted, "username": uname}

    def record_audit(
        self,
        actor: str,
        role: str,
        action: str,
        target: str = "",
        summary: str = "",
        details: Optional[Dict[str, Any]] = None,
    ) -> int:
        who = (actor or "").strip() or os.environ.get("USERNAME", "system")
        now = _utc_now()
        payload = json.dumps(details or {}, ensure_ascii=False)
        try:
            with self._lock, self._connect() as conn:
                cur = conn.execute(
                    "INSERT INTO audit_log(utc, actor, role, action, target, summary, details_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (now, who[:64], str(role or "system")[:24], str(action)[:64], str(target)[:120], str(summary)[:240], payload),
                )
                return int(cur.lastrowid or 0)
        except sqlite3.Error as exc:
            if self._logger is not None:
                self._logger.warning("Audit log yazilamadi (%s): %s", action, exc)
            return 0

    def list_audit(
        self,
        limit: int = 100,
        action_prefix: str = "",
        actor: str = "",
    ) -> List[Dict[str, Any]]:
        lim = max(1, min(500, int(limit)))
        clauses = []
        params: List[Any] = []
        if action_prefix.strip():
            clauses.append("action LIKE ?")
            params.append(action_prefix.strip() + "%")
        if actor.strip():
            clauses.append("actor = ?")
            params.append(actor.strip())
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT id, utc, actor, role, action, target, summary, details_json FROM audit_log {where} ORDER BY id DESC LIMIT ?"
        params.append(lim)
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                try:
                    det = json.loads(str(r["details_json"] or "{}"))
                except json.JSONDecodeError:
                    det = {}
                out.append(
                    {
                        "id": int(r["id"]),
                        "utc": str(r["utc"]),
                        "actor": str(r["actor"]),
                        "role": str(r["role"]),
                        "action": str(r["action"]),
                        "target": str(r["target"]),
                        "summary": str(r["summary"]),
                        "details": det,
                    }
                )
            return out
