"""Role-Based Access Control (RBAC) & Tamper-Evident Audit Log for Ghost Detection Pro.

Roles:
  - `admin` (Yonetici): full system administration, Video Theft Test Lab, License Key Generator,
    Backup & Restore, Update & Rollback, Multi-Store Fleet, Calibration Apply/Rollback, User Management.
  - `staff` (Magaza Personeli): live camera monitoring, alert claiming, incident verdicts,
    camera reconnect & step-by-step diagnostics.

Passwords are stored ONLY as PBKDF2-HMAC-SHA256 hashes with per-user random salt, session tokens as SHA-256 hashes.
All sensitive actions (who, role, action, target, details, UTC timestamp) are recorded in SQLite and kept for two years.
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
DEFAULT_STAFF_USER = "personel"
INITIAL_CREDENTIALS_FILE = "initial_credentials.json"
PASSWORD_RESET_FILE = "sifre_sifirla.txt"  # put into the config folder by an administrator of the PC: a forgotten password
MIN_PASSWORD_LEN = 10

AUDIT_DAYS = 730.0

# Brute-force protection: N failed attempts inside the window lock the user/IP pair.
LOGIN_MAX_FAILURES = 5
LOGIN_WINDOW_SEC = 15 * 60
LOGIN_LOCK_SEC = 15 * 60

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


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _verify_password(password: str, salt_hex: str, hash_hex: str) -> bool:
    try:
        _, computed = _hash_password(password, salt_hex=salt_hex)
        return hmac.compare_digest(computed, hash_hex)
    except ValueError:
        return False


def read_initial_credentials(config_dir: Path) -> Optional[Dict[str, str]]:
    """Return the one-time generated first-run passwords (deleted once admin changes the password)."""
    path = Path(config_dir) / INITIAL_CREDENTIALS_FILE
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else None


def _validate_new_password(password: str) -> Optional[str]:
    pw = str(password or "")
    if len(pw) < MIN_PASSWORD_LEN:
        return f"Şifre en az {MIN_PASSWORD_LEN} karakter olmalıdır."
    if pw.isdigit() or pw.isalpha():
        return "Şifre hem harf hem rakam/sembol içermelidir."
    return None


class RBACAuditManager:
    """SQLite-backed user role manager, session authenticator, and operational audit log."""

    def __init__(self, config_dir: Path, logger: Any = None) -> None:
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.config_dir / "rbac_audit.db"
        self._logger = logger
        self._lock = threading.RLock()
        self._failures: Dict[str, List[float]] = {}
        self._locked_until: Dict[str, float] = {}
        self._init_db()
        self._reset_forgotten_password()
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
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(users)").fetchall()}
            if "must_change" not in cols:
                # Existing installs were seeded with the old public default passwords -> force a change.
                conn.execute("ALTER TABLE users ADD COLUMN must_change INTEGER NOT NULL DEFAULT 1")

    def _reset_forgotten_password(self) -> None:
        """Only administrators of the PC can write into this folder (app_storage.close_data_root). The account gets a new one-time
        password, which the panel shows on this computer until the owner has chosen another."""
        flag = self.config_dir / PASSWORD_RESET_FILE
        if not flag.is_file():
            return
        flag.unlink()
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE username = ?", (DEFAULT_ADMIN_USER,))
            conn.execute("DELETE FROM users WHERE username = ?", (DEFAULT_ADMIN_USER,))
        self.record_audit("windows_yoneticisi", "local", "auth.password_reset", target=DEFAULT_ADMIN_USER, summary="Unutulan yonetici sifresi sifirlandi")

    def _seed_default_users(self) -> None:
        """Seed admin/staff with random one-time passwords (never a hard-coded default)."""
        now = _utc_now()
        generated: Dict[str, str] = {}
        with self._lock, self._connect() as conn:
            for uname, display, role in (
                (DEFAULT_ADMIN_USER, "Sistem Yöneticisi", "admin"),
                (DEFAULT_STAFF_USER, "Mağaza Personeli", "staff"),
            ):
                if conn.execute("SELECT username FROM users WHERE username = ?", (uname,)).fetchone() is not None:
                    continue
                pw = secrets.token_urlsafe(9)
                salt, h = _hash_password(pw)
                conn.execute(
                    "INSERT INTO users(username, display_name, role, salt_hex, pass_hash, active, created_utc, updated_utc, must_change) "
                    "VALUES (?, ?, ?, ?, ?, 1, ?, ?, 1)",
                    (uname, display, role, salt, h, now, now),
                )
                generated[uname] = pw
        if generated:
            path = self.config_dir / INITIAL_CREDENTIALS_FILE
            merged = read_initial_credentials(self.config_dir) or {}
            merged.update(generated)
            path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
            if self._logger is not None:
                self._logger.info("Ilk kurulum sifreleri olusturuldu: %s (yalnizca yerel kurulum ekraninda gosterilir)", path)

    # -- brute-force lockout -------------------------------------------------
    @staticmethod
    def _lock_keys(username: str, client_ip: str) -> List[tuple[str, int]]:
        """(key, max_failures) pairs. Loopback logins are only limited per user+IP so a remote
        attacker can never lock the store PC's own admin out of the local console."""
        local = client_ip in ("", "127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1")
        keys = [(f"u:{username}|ip:{client_ip}", LOGIN_MAX_FAILURES)]
        if not local:
            keys.append((f"ip:{client_ip}", LOGIN_MAX_FAILURES * 2))
            keys.append((f"u:{username}|remote", LOGIN_MAX_FAILURES * 4))
        return keys

    def lockout_remaining(self, username: str, client_ip: str = "") -> int:
        """Seconds until the user/IP may try again (0 = not locked)."""
        now = time.time()
        uname = str(username or "").strip().lower()
        with self._lock:
            rem = max((self._locked_until.get(k, 0.0) - now) for k, _ in self._lock_keys(uname, client_ip))
        return int(rem) + 1 if rem > 0 else 0

    def _register_failure(self, username: str, client_ip: str) -> None:
        now = time.time()
        with self._lock:
            for k, limit in self._lock_keys(username, client_ip):
                hits = [t for t in self._failures.get(k, []) if now - t < LOGIN_WINDOW_SEC]
                hits.append(now)
                self._failures[k] = hits
                if len(hits) >= limit:
                    self._locked_until[k] = now + LOGIN_LOCK_SEC
                    self._failures[k] = []

    def _clear_failures(self, username: str, client_ip: str) -> None:
        with self._lock:
            for k, _ in self._lock_keys(username, client_ip):
                self._failures.pop(k, None)
                self._locked_until.pop(k, None)

    def authenticate(
        self, username: str, password: str, ttl_hours: float = 24.0, client_ip: str = ""
    ) -> Optional[Dict[str, Any]]:
        uname = str(username or DEFAULT_ADMIN_USER).strip().lower()
        pw = str(password or "")
        if self.lockout_remaining(uname, client_ip) > 0:
            self.record_audit(uname or "unknown", "anonymous", "auth.login_locked", target=uname, summary=f"Kilitli hesap/IP denemesi ({client_ip})")
            return None
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT username, display_name, role, salt_hex, pass_hash, active, must_change FROM users WHERE username = ?",
                (uname,),
            ).fetchone()
            if row is None or not int(row["active"]):
                self._register_failure(uname, client_ip)
                self.record_audit(uname or "unknown", "anonymous", "auth.login_failed", target=uname, summary="Hatali kullanici veya pasif hesap")
                return None
            if not _verify_password(pw, str(row["salt_hex"]), str(row["pass_hash"])):
                self._register_failure(uname, client_ip)
                self.record_audit(uname, str(row["role"]), "auth.login_failed", target=uname, summary=f"Hatali sifre denemesi ({client_ip})")
                return None
            self._clear_failures(uname, client_ip)

            token = secrets.token_urlsafe(32)
            now_ts = time.time()
            exp_ts = now_ts + max(1.0, float(ttl_hours)) * 3600.0
            conn.execute("DELETE FROM sessions WHERE expires_ts < ?", (now_ts,))
            conn.execute(
                "INSERT INTO sessions(token, username, role, display_name, created_ts, expires_ts) VALUES (?, ?, ?, ?, ?, ?)",
                (_token_hash(token), row["username"], row["role"], row["display_name"], now_ts, exp_ts),
            )
            session = {
                "token": token,
                "username": str(row["username"]),
                "role": str(row["role"]),
                "display_name": str(row["display_name"]),
                "permissions": sorted(ROLE_PERMISSIONS.get(str(row["role"]), set())),
                "must_change_password": bool(int(row["must_change"])),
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
                "SELECT s.username, s.role, s.display_name, s.expires_ts, u.must_change "
                "FROM sessions s JOIN users u ON u.username = s.username WHERE s.token = ? AND u.active = 1",
                (_token_hash(tok),),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_ts"]) < now_ts:
                conn.execute("DELETE FROM sessions WHERE token = ?", (_token_hash(tok),))
                return None
            return {
                "token": tok,
                "username": str(row["username"]),
                "role": str(row["role"]),
                "display_name": str(row["display_name"]),
                "permissions": sorted(ROLE_PERMISSIONS.get(str(row["role"]), set())),
                "must_change_password": bool(int(row["must_change"])),
            }

    def change_password(self, username: str, old_password: str, new_password: str) -> Dict[str, Any]:
        uname = str(username or "").strip().lower()
        err = _validate_new_password(new_password)
        if err:
            return {"ok": False, "error": err}
        if old_password == new_password:
            return {"ok": False, "error": "Yeni şifre eskisiyle aynı olamaz."}
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT role, salt_hex, pass_hash FROM users WHERE username = ?", (uname,)).fetchone()
            if row is None or not _verify_password(str(old_password or ""), str(row["salt_hex"]), str(row["pass_hash"])):
                return {"ok": False, "error": "Mevcut şifre hatalı."}
            salt, h = _hash_password(new_password)
            conn.execute(
                "UPDATE users SET salt_hex=?, pass_hash=?, must_change=0, updated_utc=? WHERE username=?",
                (salt, h, _utc_now(), uname),
            )
            role = str(row["role"])
        creds = read_initial_credentials(self.config_dir)
        if creds is not None and uname in creds:
            creds.pop(uname, None)
            path = self.config_dir / INITIAL_CREDENTIALS_FILE
            if creds:
                path.write_text(json.dumps(creds, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                path.unlink(missing_ok=True)
        self.record_audit(uname, role, "auth.password_changed", target=uname, summary="Sifre degistirildi")
        return {"ok": True}

    def logout(self, token: Optional[str]) -> bool:
        tok = str(token or "").strip()
        if not tok:
            return False
        sess = self.verify_session(tok)
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE token = ?", (_token_hash(tok),))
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
                err = _validate_new_password(password or "")
                if err:
                    return {"ok": False, "error": err}
                salt, h = _hash_password(password)
                conn.execute(
                    "INSERT INTO users(username, display_name, role, salt_hex, pass_hash, active, created_utc, updated_utc, must_change) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)",
                    (uname, (display_name or uname).strip()[:64], r_norm, salt, h, 1 if active else 0, now, now),
                )
            else:
                if password:
                    err = _validate_new_password(password)
                    if err:
                        return {"ok": False, "error": err}
                    salt, h = _hash_password(password)
                    conn.execute(
                        "UPDATE users SET display_name=?, role=?, salt_hex=?, pass_hash=?, active=?, must_change=1, updated_utc=? WHERE username=?",
                        ((display_name or uname).strip()[:64], r_norm, salt, h, 1 if active else 0, now, uname),
                    )
                    conn.execute("DELETE FROM sessions WHERE username = ?", (uname,))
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

    def clean_audit(self, now: Optional[float] = None) -> int:
        """Forgets what is older than `AUDIT_DAYS` and sessions that have ended."""
        now = time.time() if now is None else float(now)
        oldest = datetime.fromtimestamp(now - AUDIT_DAYS * 86400.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE expires_ts < ?", (now,))
            return int(conn.execute("DELETE FROM audit_log WHERE utc < ?", (oldest,)).rowcount)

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
