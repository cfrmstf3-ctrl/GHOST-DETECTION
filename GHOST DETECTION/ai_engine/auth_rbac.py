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
LEGACY_STAFF_USER = "personel"

# Developer (vendor) master admin. Ships with the code (same on every install) as a HASH ONLY in
# `vendor_admin.json`; the plaintext never lives in source, in the per-store DB, or in the user list.
# Set/rotate it on the vendor PC with `vendor_tools/set_vendor_admin.py` (getpass). Absent file -> disabled.
VENDOR_ADMIN_FILE = Path(__file__).resolve().parent / "vendor_admin.json"


def _load_vendor_admin() -> Optional[Dict[str, str]]:
    try:
        data = json.loads(VENDOR_ADMIN_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    uname = str(data.get("username", "")).strip().lower()
    salt = str(data.get("salt_hex", "")).strip()
    phash = str(data.get("pass_hash", "")).strip()
    if not (uname and salt and phash):
        return None
    return {
        "username": uname,
        "display_name": str(data.get("display_name") or "Gelistirici").strip() or "Gelistirici",
        "salt_hex": salt,
        "pass_hash": phash,
    }

# Passwords that older releases (<= 2.3.0) seeded on EVERY install. They are public, so any
# account still using one is disabled on startup: the admin must set a new password from the
# store PC itself (loopback-only bootstrap) and the legacy staff account is deactivated.
_LEGACY_DEFAULT_PASSWORDS = ("Sm107138uu", "personel123")

MIN_ADMIN_PASSWORD_LEN = 10
MIN_STAFF_PASSWORD_LEN = 8

# Brute-force protection: failures counted in a sliding window.
LOGIN_WINDOW_SEC = 15 * 60
MAX_FAILURES_PER_CLIENT = 5  # same username from the same client IP
MAX_FAILURES_PER_USER = 20  # same username from any IP (distributed guessing)
LOOPBACK_CLIENT = "loopback"


def validate_password_strength(password: str, role: str = "staff") -> Optional[str]:
    """Return a Turkish error message if the password is too weak, else None."""
    pw = str(password or "")
    min_len = MIN_ADMIN_PASSWORD_LEN if str(role).lower() == "admin" else MIN_STAFF_PASSWORD_LEN
    if len(pw) < min_len:
        return f"Şifre en az {min_len} karakter olmalıdır."
    if not any(c.isalpha() for c in pw) or not any(c.isdigit() for c in pw):
        return "Şifre en az bir harf ve bir rakam içermelidir."
    if len(set(pw)) < 4:
        return "Şifre çok basit; daha fazla farklı karakter kullanın."
    if pw in _LEGACY_DEFAULT_PASSWORDS:
        return "Bu şifre eski sürümlerin herkese açık varsayılan şifresidir; başka bir şifre seçin."
    return None


class LoginThrottle:
    """In-memory sliding-window failure counter (per client+user and per user)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._fails: Dict[str, List[float]] = {}

    def _prune(self, key: str, now: float) -> List[float]:
        lst = [t for t in self._fails.get(key, []) if now - t < LOGIN_WINDOW_SEC]
        if lst:
            self._fails[key] = lst
        else:
            self._fails.pop(key, None)
        return lst

    @staticmethod
    def _keys(username: str, client_ip: str) -> tuple[str, str]:
        return f"c|{client_ip}|{username}", f"u|{username}"

    def retry_after(self, username: str, client_ip: str) -> float:
        """Seconds until a new attempt is allowed (0 when not locked)."""
        now = time.time()
        k_client, k_user = self._keys(username, client_ip)
        checks = [(k_client, MAX_FAILURES_PER_CLIENT)]
        # A remote attacker must not be able to lock the owner out of the store PC itself,
        # so the per-user (any IP) limit does not apply to loopback logins.
        if client_ip != LOOPBACK_CLIENT:
            checks.append((k_user, MAX_FAILURES_PER_USER))
        with self._lock:
            waits = []
            for key, limit in checks:
                lst = self._prune(key, now)
                if len(lst) >= limit:
                    waits.append(LOGIN_WINDOW_SEC - (now - lst[-limit]))
            return max(waits) if waits else 0.0

    def record_failure(self, username: str, client_ip: str) -> None:
        now = time.time()
        with self._lock:
            for key in self._keys(username, client_ip):
                self._fails.setdefault(key, []).append(now)

    def reset(self, username: str, client_ip: str) -> None:
        with self._lock:
            self._fails.pop(self._keys(username, client_ip)[0], None)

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
        self.throttle = LoginThrottle()
        self._vendor_admin = _load_vendor_admin()
        self._init_db()
        self._ensure_admin_account()
        self._disable_legacy_default_passwords()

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
                conn.execute("ALTER TABLE users ADD COLUMN must_change INTEGER NOT NULL DEFAULT 0")

    def _ensure_admin_account(self) -> None:
        """Create the `admin` row WITHOUT a usable password; it is set via loopback-only bootstrap."""
        now = _utc_now()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT username FROM users WHERE username = ?", (DEFAULT_ADMIN_USER,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO users(username, display_name, role, salt_hex, pass_hash, active, created_utc, updated_utc, must_change) "
                    "VALUES (?, ?, 'admin', '', '', 1, ?, ?, 0)",
                    (DEFAULT_ADMIN_USER, "Sistem Yöneticisi", now, now),
                )

    def _disable_legacy_default_passwords(self) -> None:
        """Invalidate any account still using a publicly known password from older releases."""
        disabled: List[str] = []
        now = _utc_now()
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT username, role, salt_hex, pass_hash FROM users").fetchall()
            for r in rows:
                if not str(r["pass_hash"]):
                    continue
                if any(_verify_password(old, str(r["salt_hex"]), str(r["pass_hash"])) for old in _LEGACY_DEFAULT_PASSWORDS):
                    uname = str(r["username"])
                    # admin keeps its row (bootstrap again from the store PC); others are deactivated.
                    active = 1 if uname == DEFAULT_ADMIN_USER else 0
                    conn.execute(
                        "UPDATE users SET salt_hex='', pass_hash='', active=?, updated_utc=? WHERE username=?",
                        (active, now, uname),
                    )
                    conn.execute("DELETE FROM sessions WHERE username = ?", (uname,))
                    disabled.append(uname)
        for uname in disabled:
            self.record_audit("system", "system", "auth.legacy_password_disabled", target=uname,
                              summary="Herkese acik eski varsayilan sifre devre disi birakildi")

    # ------------------------------------------------------------------
    # First-run bootstrap (only reachable from the store PC itself)
    # ------------------------------------------------------------------
    def is_bootstrap_required(self) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT pass_hash FROM users WHERE username = ?", (DEFAULT_ADMIN_USER,)
            ).fetchone()
            return row is None or not str(row["pass_hash"])

    def bootstrap_admin(self, password: str) -> Dict[str, Any]:
        """Set the first admin password. Callers MUST ensure the request came from loopback."""
        err = validate_password_strength(password, "admin")
        if err:
            return {"ok": False, "error": err}
        now = _utc_now()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT pass_hash FROM users WHERE username = ?", (DEFAULT_ADMIN_USER,)).fetchone()
            if row is not None and str(row["pass_hash"]):
                return {"ok": False, "error": "Yönetici şifresi zaten belirlenmiş."}
            salt, h = _hash_password(password)
            if row is None:
                conn.execute(
                    "INSERT INTO users(username, display_name, role, salt_hex, pass_hash, active, created_utc, updated_utc, must_change) "
                    "VALUES (?, ?, 'admin', ?, ?, 1, ?, ?, 0)",
                    (DEFAULT_ADMIN_USER, "Sistem Yöneticisi", salt, h, now, now),
                )
            else:
                conn.execute(
                    "UPDATE users SET salt_hex=?, pass_hash=?, active=1, must_change=0, updated_utc=? WHERE username=?",
                    (salt, h, now, DEFAULT_ADMIN_USER),
                )
        self.record_audit(DEFAULT_ADMIN_USER, "admin", "auth.bootstrap", target=DEFAULT_ADMIN_USER,
                          summary="Ilk yonetici sifresi magaza bilgisayarindan belirlendi")
        return {"ok": True}

    def authenticate(
        self,
        username: str,
        password: str,
        ttl_hours: float = 24.0,
        client_ip: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Return a session dict, or None on bad credentials / lockout (see `login_retry_after`)."""
        uname = str(username or DEFAULT_ADMIN_USER).strip().lower()
        pw = str(password or "")
        if self.throttle.retry_after(uname, client_ip) > 0:
            self.record_audit(uname or "unknown", "anonymous", "auth.login_locked", target=uname,
                              summary=f"Cok fazla hatali deneme, gecici kilit ({client_ip or '-'})")
            return None

        vendor = self._vendor_admin
        if vendor is not None and uname == vendor["username"]:
            if not _verify_password(pw, vendor["salt_hex"], vendor["pass_hash"]):
                self.throttle.record_failure(uname, client_ip)
                self.record_audit(uname, "admin", "auth.login_failed", target=uname,
                                  summary=f"Hatali gelistirici sifresi ({client_ip or '-'})")
                return None
            self.throttle.reset(uname, client_ip)
            token = secrets.token_urlsafe(32)
            now_ts = time.time()
            exp_ts = now_ts + max(1.0, float(ttl_hours)) * 3600.0
            with self._lock, self._connect() as conn:
                conn.execute("DELETE FROM sessions WHERE expires_ts < ?", (now_ts,))
                conn.execute(
                    "INSERT INTO sessions(token, username, role, display_name, created_ts, expires_ts) VALUES (?, ?, ?, ?, ?, ?)",
                    (token, vendor["username"], "admin", vendor["display_name"], now_ts, exp_ts),
                )
            self.record_audit(vendor["username"], "admin", "auth.login", target=vendor["username"],
                              summary=f"Gelistirici (vendor) oturumu acildi ({client_ip or '-'})")
            return {
                "token": token,
                "username": vendor["username"],
                "role": "admin",
                "display_name": vendor["display_name"],
                "must_change": False,
                "permissions": sorted(ROLE_PERMISSIONS.get("admin", set())),
                "expires_utc": datetime.fromtimestamp(exp_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }

        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT username, display_name, role, salt_hex, pass_hash, active, must_change FROM users WHERE username = ?",
                (uname,),
            ).fetchone()
            if row is None or not int(row["active"]) or not str(row["pass_hash"]):
                self.throttle.record_failure(uname, client_ip)
                self.record_audit(uname or "unknown", "anonymous", "auth.login_failed", target=uname,
                                  summary=f"Hatali kullanici, pasif hesap veya sifresi belirlenmemis ({client_ip or '-'})")
                return None
            if not _verify_password(pw, str(row["salt_hex"]), str(row["pass_hash"])):
                self.throttle.record_failure(uname, client_ip)
                self.record_audit(uname, str(row["role"]), "auth.login_failed", target=uname,
                                  summary=f"Hatali sifre denemesi ({client_ip or '-'})")
                return None

            self.throttle.reset(uname, client_ip)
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
                "must_change": bool(row["must_change"]),
                "permissions": sorted(ROLE_PERMISSIONS.get(str(row["role"]), set())),
                "expires_utc": datetime.fromtimestamp(exp_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        self.record_audit(session["username"], session["role"], "auth.login", target=session["username"],
                          summary=f"Oturum acildi ({client_ip or '-'})")
        return session

    def login_retry_after(self, username: str, client_ip: str = "") -> float:
        return self.throttle.retry_after(str(username or DEFAULT_ADMIN_USER).strip().lower(), client_ip)

    def verify_session(self, token: Optional[str]) -> Optional[Dict[str, Any]]:
        """Return the session (including `must_change`) or None. Callers that grant access
        must refuse sessions whose `must_change` is True (see ServerRuntimeState)."""
        tok = str(token or "").strip()
        if not tok:
            return None
        now_ts = time.time()
        vendor = self._vendor_admin
        with self._lock, self._connect() as conn:
            srow = conn.execute(
                "SELECT token, username, role, display_name, expires_ts FROM sessions WHERE token = ?",
                (tok,),
            ).fetchone()
            if srow is None:
                return None
            if float(srow["expires_ts"]) < now_ts:
                conn.execute("DELETE FROM sessions WHERE token = ?", (tok,))
                return None
            uname = str(srow["username"])
            # Developer master session: not a store user, so it skips the users table entirely.
            if vendor is not None and uname == vendor["username"]:
                return {
                    "token": str(srow["token"]),
                    "username": uname,
                    "role": "admin",
                    "display_name": str(srow["display_name"]),
                    "must_change": False,
                    "permissions": sorted(ROLE_PERMISSIONS.get("admin", set())),
                }
            urow = conn.execute(
                "SELECT must_change, active FROM users WHERE username = ?", (uname,)
            ).fetchone()
            if urow is None or not int(urow["active"]):
                conn.execute("DELETE FROM sessions WHERE token = ?", (tok,))
                return None
            return {
                "token": str(srow["token"]),
                "username": uname,
                "role": str(srow["role"]),
                "display_name": str(srow["display_name"]),
                "must_change": bool(urow["must_change"]),
                "permissions": sorted(ROLE_PERMISSIONS.get(str(srow["role"]), set())),
            }

    def change_password(self, token: Optional[str], old_password: str, new_password: str) -> Dict[str, Any]:
        """Let a logged-in user change their own password (also clears `must_change`)."""
        sess = self.verify_session(token)
        if sess is None:
            return {"ok": False, "error": "Oturum bulunamadı veya süresi doldu.", "status": 401}
        uname = sess["username"]
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT role, salt_hex, pass_hash FROM users WHERE username = ?", (uname,)).fetchone()
            if row is None or not _verify_password(str(old_password or ""), str(row["salt_hex"]), str(row["pass_hash"])):
                return {"ok": False, "error": "Mevcut şifre hatalı.", "status": 400}
            if str(old_password or "") == str(new_password or ""):
                return {"ok": False, "error": "Yeni şifre eskisiyle aynı olamaz.", "status": 400}
            err = validate_password_strength(new_password, str(row["role"]))
            if err:
                return {"ok": False, "error": err, "status": 400}
            salt, h = _hash_password(new_password)
            conn.execute(
                "UPDATE users SET salt_hex=?, pass_hash=?, must_change=0, updated_utc=? WHERE username=?",
                (salt, h, _utc_now(), uname),
            )
            # Sign out every other session of this user.
            conn.execute("DELETE FROM sessions WHERE username = ? AND token != ?", (uname, sess["token"]))
        self.record_audit(uname, sess["role"], "auth.password_changed", target=uname, summary="Kullanici kendi sifresini degistirdi")
        return {"ok": True}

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
        if uname == DEFAULT_ADMIN_USER and (r_norm != "admin" or not active):
            return {"ok": False, "error": "Ana yönetici hesabı (admin) pasifleştirilemez veya rolü değiştirilemez."}
        if password:
            pw_err = validate_password_strength(password, r_norm)
            if pw_err:
                return {"ok": False, "error": pw_err}
        # A password chosen by someone else must be replaced by its owner at first login.
        must_change = 0 if str(actor or "").strip().lower() == uname else 1
        now = _utc_now()
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT username FROM users WHERE username = ?", (uname,)).fetchone()
            if existing is None:
                if not password:
                    return {"ok": False, "error": "Yeni kullanıcı için şifre gereklidir."}
                salt, h = _hash_password(password)
                conn.execute(
                    "INSERT INTO users(username, display_name, role, salt_hex, pass_hash, active, created_utc, updated_utc, must_change) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (uname, (display_name or uname).strip()[:64], r_norm, salt, h, 1 if active else 0, now, now, must_change),
                )
            else:
                if password:
                    salt, h = _hash_password(password)
                    conn.execute(
                        "UPDATE users SET display_name=?, role=?, salt_hex=?, pass_hash=?, active=?, updated_utc=?, must_change=? WHERE username=?",
                        ((display_name or uname).strip()[:64], r_norm, salt, h, 1 if active else 0, now, must_change, uname),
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
