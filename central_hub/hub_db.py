"""Persistent Dual-Engine Storage for Ghost Detection Pro Central Hub (SQLite WAL + PostgreSQL 17 MVCC).

Default (1-50 stores, zero dependencies):
  - Uses WAL-mode SQLite (`hub.db`) with `secure_delete=ON` (~25 MB RAM, 180+ req/s).

Enterprise Scale (50-1,000+ stores, multi-node HA):
  - Set `HUB_DATABASE_URL=postgresql://user:pass@host:5432/ghosthub` to activate pooled PostgreSQL
    with row-level MVCC concurrency, `FOR UPDATE SKIP LOCKED` command dispatch, and advisory
    transaction locks for exact multi-server global Gemini VLM quota accounting.

Whatever concerns a person or opens something lies encrypted in it (`PRIVATE`, `hub_vault.py`)
using AES-256-GCM with column AAD binding on BOTH SQLite and PostgreSQL. Only what the hub
must index/search stays readable: license/store IDs, timestamps, and counters.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from db_backend import create_backend, is_postgres_url
from hub_vault import TEXT_MARK, Vault, read_settings

PRIVATE = {
    "stores": ("store_name", "ip_addr", "notes", "pilot_report_json", "diag_logs_json"),
    "licenses": ("license_key", "store_name", "email", "revoke_reason", "telegram_chat_id", "telegram_chat_title"),
    "vlm_usage": ("store_name",),
    "audit_log": ("detail",),
    "evidence_clips": ("store_name", "camera_name", "reason"),
    "store_commands": ("payload_json",),
    "hub_settings": ("value",),
}
SEALED = {column for columns in PRIVATE.values() for column in columns}
DAY_SEC = 86400.0
KEEP_CLIPS_DAYS = 30  # at most: a store may ask for less
KEEP_COMMANDS_DAYS, KEEP_USAGE_DAYS, KEEP_SILENT_STORES_DAYS, KEEP_AUDIT_DAYS = 30, 90, 90, 365


def utc_day_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class HubDatabase:
    def __init__(self, db_path: str | Path, vault: Vault, *, database_url: str = "") -> None:
        self.db_path = Path(db_path)
        self.vault = vault
        env_url = os.environ.get("HUB_DATABASE_URL", "").strip() or os.environ.get("DATABASE_URL", "").strip()
        self.database_url = str(database_url or env_url).strip()
        self._backend = create_backend(self.db_path, self.database_url)
        self.engine: str = self._backend.engine
        self.is_postgres: bool = bool(self._backend.is_postgres)
        self._lock = self._backend.lock
        self._init_schema()
        if self.get_setting("vault") != "ok":  # fails with another key than the one everything here is encrypted with
            self.set_setting("vault", "ok")
        self._seal_old_rows()

    def _connect(self) -> Any:
        """Return a transactional backend context manager (SQLite WAL or PostgreSQL pooled MVCC)."""
        return self._backend.transaction()

    def db_stats(self) -> Dict[str, Any]:
        info = self._backend.stats()
        try:
            with self._connect() as conn:
                counts: Dict[str, int] = {}
                for tbl in ("stores", "licenses", "vlm_usage", "evidence_clips", "store_commands", "audit_log"):
                    r = conn.execute(f"SELECT COUNT(*) AS cnt FROM {tbl}").fetchone()
                    counts[tbl] = int(r["cnt"]) if r else 0
                info["rows"] = counts
        except Exception:
            pass
        return info

    def close(self) -> None:
        self._backend.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _read(self, row: Any) -> Dict[str, Any]:
        if isinstance(row, dict):
            return {k: self.vault.open_text(v, k) if k in SEALED else v for k, v in row.items()}
        return {k: self.vault.open_text(v, k) if k in SEALED else v for k, v in zip(row.keys(), row)}

    def _seal_old_rows(self) -> None:
        """The rows of a hub that did not encrypt yet. The file is written anew on SQLite so old text does not linger."""
        done = 0
        id_col = "ctid" if self.is_postgres else "rowid"
        with self._connect() as conn:
            for table, columns in PRIVATE.items():
                for column in columns:
                    old = conn.execute(
                        f"SELECT {id_col} AS n, {column} AS v FROM {table} WHERE {column} <> '' AND substr({column}, 1, ?) <> ?",
                        (len(TEXT_MARK), TEXT_MARK),
                    ).fetchall()
                    if old:
                        conn.executemany(
                            f"UPDATE {table} SET {column} = ? WHERE {id_col} = ?",
                            [(self.vault.seal_text(str(r["v"]), column), r["n"]) for r in old],
                        )
                        done += len(old)
        if done and not self.is_postgres:
            with self._lock:
                raw = self._backend._raw()
                raw.execute("VACUUM")
                raw.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def _init_schema(self) -> None:
        if self.is_postgres:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS stores (
                        store_id TEXT PRIMARY KEY,
                        store_name TEXT NOT NULL DEFAULT 'Magaza',
                        license_id TEXT NOT NULL DEFAULT '',
                        tier TEXT NOT NULL DEFAULT 'TRL',
                        app_version TEXT NOT NULL DEFAULT '',
                        cameras_total INTEGER NOT NULL DEFAULT 0,
                        cameras_online INTEGER NOT NULL DEFAULT 0,
                        fps DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                        cpu_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                        ram_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                        disk_free_gb DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                        alerts_today INTEGER NOT NULL DEFAULT 0,
                        visitors_today INTEGER NOT NULL DEFAULT 0,
                        ip_addr TEXT NOT NULL DEFAULT '',
                        last_seen_ts DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                        offline_alerted INTEGER NOT NULL DEFAULT 0,
                        notes TEXT NOT NULL DEFAULT '',
                        pilot_report_json TEXT NOT NULL DEFAULT '',
                        diag_logs_json TEXT NOT NULL DEFAULT ''
                    );

                    CREATE TABLE IF NOT EXISTS licenses (
                        license_id TEXT PRIMARY KEY,
                        license_key TEXT NOT NULL DEFAULT '',
                        store_name TEXT NOT NULL DEFAULT '',
                        email TEXT NOT NULL DEFAULT '',
                        tier TEXT NOT NULL DEFAULT 'PRO',
                        max_cameras INTEGER NOT NULL DEFAULT 8,
                        expires_ymd TEXT NOT NULL DEFAULT '20991231',
                        hwid TEXT NOT NULL DEFAULT '',
                        status TEXT NOT NULL DEFAULT 'active',
                        daily_vlm_limit INTEGER NOT NULL DEFAULT 250,
                        revoke_reason TEXT NOT NULL DEFAULT '',
                        telegram_pair_token TEXT NOT NULL DEFAULT '',
                        telegram_chat_id TEXT NOT NULL DEFAULT '',
                        telegram_chat_title TEXT NOT NULL DEFAULT '',
                        created_at DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                        updated_at DOUBLE PRECISION NOT NULL DEFAULT 0.0
                    );

                    CREATE TABLE IF NOT EXISTS vlm_usage (
                        day_utc TEXT NOT NULL,
                        subject TEXT NOT NULL,
                        tier TEXT NOT NULL DEFAULT '',
                        store_name TEXT NOT NULL DEFAULT '',
                        calls_used INTEGER NOT NULL DEFAULT 0,
                        theft_count INTEGER NOT NULL DEFAULT 0,
                        normal_count INTEGER NOT NULL DEFAULT 0,
                        escalated_count INTEGER NOT NULL DEFAULT 0,
                        last_call_ts DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                        PRIMARY KEY (day_utc, subject)
                    );

                    CREATE TABLE IF NOT EXISTS audit_log (
                        id BIGSERIAL PRIMARY KEY,
                        ts DOUBLE PRECISION NOT NULL,
                        actor TEXT NOT NULL,
                        action TEXT NOT NULL,
                        target TEXT NOT NULL,
                        detail TEXT NOT NULL DEFAULT ''
                    );

                    CREATE TABLE IF NOT EXISTS evidence_clips (
                        clip_id TEXT PRIMARY KEY,
                        store_id TEXT NOT NULL,
                        store_name TEXT NOT NULL DEFAULT '',
                        license_id TEXT NOT NULL DEFAULT '',
                        camera_name TEXT NOT NULL DEFAULT 'Kamera 1',
                        reason TEXT NOT NULL DEFAULT '',
                        confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                        level TEXT NOT NULL DEFAULT 'alarm',
                        video_file TEXT NOT NULL DEFAULT '',
                        thumb_file TEXT NOT NULL DEFAULT '',
                        size_bytes BIGINT NOT NULL DEFAULT 0,
                        created_at DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                        delete_at DOUBLE PRECISION NOT NULL DEFAULT 0.0
                    );

                    CREATE TABLE IF NOT EXISTS store_commands (
                        id BIGSERIAL PRIMARY KEY,
                        store_id TEXT NOT NULL,
                        command TEXT NOT NULL,
                        payload_json TEXT NOT NULL DEFAULT '{}',
                        status TEXT NOT NULL DEFAULT 'pending',
                        created_at DOUBLE PRECISION NOT NULL,
                        delivered_at DOUBLE PRECISION NOT NULL DEFAULT 0.0
                    );

                    CREATE TABLE IF NOT EXISTS hub_settings (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL DEFAULT ''
                    );

                    ALTER TABLE evidence_clips ADD COLUMN IF NOT EXISTS delete_at DOUBLE PRECISION NOT NULL DEFAULT 0.0;
                    ALTER TABLE stores ADD COLUMN IF NOT EXISTS pilot_report_json TEXT NOT NULL DEFAULT '';
                    ALTER TABLE stores ADD COLUMN IF NOT EXISTS diag_logs_json TEXT NOT NULL DEFAULT '';
                    ALTER TABLE licenses ADD COLUMN IF NOT EXISTS telegram_pair_token TEXT NOT NULL DEFAULT '';
                    ALTER TABLE licenses ADD COLUMN IF NOT EXISTS telegram_chat_id TEXT NOT NULL DEFAULT '';
                    ALTER TABLE licenses ADD COLUMN IF NOT EXISTS telegram_chat_title TEXT NOT NULL DEFAULT '';

                    CREATE INDEX IF NOT EXISTS idx_licenses_hwid ON licenses(hwid, updated_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_licenses_status ON licenses(status);
                    CREATE INDEX IF NOT EXISTS idx_licenses_tg_token ON licenses(telegram_pair_token);
                    CREATE INDEX IF NOT EXISTS idx_commands_store_status ON store_commands(store_id, status, id);
                    CREATE INDEX IF NOT EXISTS idx_evidence_created ON evidence_clips(created_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_evidence_store ON evidence_clips(store_id);
                    CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts DESC);
                    CREATE INDEX IF NOT EXISTS idx_stores_last_seen ON stores(last_seen_ts DESC);
                    CREATE INDEX IF NOT EXISTS idx_vlm_usage_day ON vlm_usage(day_utc, calls_used DESC);
                    """
                )
            return

        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS stores (
                    store_id TEXT PRIMARY KEY,
                    store_name TEXT NOT NULL DEFAULT 'Magaza',
                    license_id TEXT NOT NULL DEFAULT '',
                    tier TEXT NOT NULL DEFAULT 'TRL',
                    app_version TEXT NOT NULL DEFAULT '',
                    cameras_total INTEGER NOT NULL DEFAULT 0,
                    cameras_online INTEGER NOT NULL DEFAULT 0,
                    fps REAL NOT NULL DEFAULT 0.0,
                    cpu_pct REAL NOT NULL DEFAULT 0.0,
                    ram_pct REAL NOT NULL DEFAULT 0.0,
                    disk_free_gb REAL NOT NULL DEFAULT 0.0,
                    alerts_today INTEGER NOT NULL DEFAULT 0,
                    visitors_today INTEGER NOT NULL DEFAULT 0,
                    ip_addr TEXT NOT NULL DEFAULT '',
                    last_seen_ts REAL NOT NULL DEFAULT 0.0,
                    offline_alerted INTEGER NOT NULL DEFAULT 0,
                    notes TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS licenses (
                    license_id TEXT PRIMARY KEY,
                    license_key TEXT NOT NULL DEFAULT '',
                    store_name TEXT NOT NULL DEFAULT '',
                    email TEXT NOT NULL DEFAULT '',
                    tier TEXT NOT NULL DEFAULT 'PRO',
                    max_cameras INTEGER NOT NULL DEFAULT 8,
                    expires_ymd TEXT NOT NULL DEFAULT '20991231',
                    hwid TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    daily_vlm_limit INTEGER NOT NULL DEFAULT 250,
                    revoke_reason TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL DEFAULT 0.0,
                    updated_at REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS vlm_usage (
                    day_utc TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    tier TEXT NOT NULL DEFAULT '',
                    store_name TEXT NOT NULL DEFAULT '',
                    calls_used INTEGER NOT NULL DEFAULT 0,
                    theft_count INTEGER NOT NULL DEFAULT 0,
                    normal_count INTEGER NOT NULL DEFAULT 0,
                    escalated_count INTEGER NOT NULL DEFAULT 0,
                    last_call_ts REAL NOT NULL DEFAULT 0.0,
                    PRIMARY KEY (day_utc, subject)
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS evidence_clips (
                    clip_id TEXT PRIMARY KEY,
                    store_id TEXT NOT NULL,
                    store_name TEXT NOT NULL DEFAULT '',
                    license_id TEXT NOT NULL DEFAULT '',
                    camera_name TEXT NOT NULL DEFAULT 'Kamera 1',
                    reason TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.0,
                    level TEXT NOT NULL DEFAULT 'alarm',
                    video_file TEXT NOT NULL DEFAULT '',
                    thumb_file TEXT NOT NULL DEFAULT '',
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS store_commands (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    store_id TEXT NOT NULL,
                    command TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at REAL NOT NULL,
                    delivered_at REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS hub_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_licenses_hwid ON licenses(hwid, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_commands_store_status ON store_commands(store_id, status, id);
                CREATE INDEX IF NOT EXISTS idx_evidence_created ON evidence_clips(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts DESC);
                CREATE INDEX IF NOT EXISTS idx_stores_last_seen ON stores(last_seen_ts DESC);
                """
            )
            if "delete_at" not in {r["name"] for r in conn.execute("PRAGMA table_info(evidence_clips)")}:
                conn.execute("ALTER TABLE evidence_clips ADD COLUMN delete_at REAL NOT NULL DEFAULT 0.0")
            store_cols = {r["name"] for r in conn.execute("PRAGMA table_info(stores)")}
            if "pilot_report_json" not in store_cols:
                conn.execute("ALTER TABLE stores ADD COLUMN pilot_report_json TEXT NOT NULL DEFAULT ''")
            if "diag_logs_json" not in store_cols:
                conn.execute("ALTER TABLE stores ADD COLUMN diag_logs_json TEXT NOT NULL DEFAULT ''")
            lic_cols = {r["name"] for r in conn.execute("PRAGMA table_info(licenses)")}
            if "telegram_pair_token" not in lic_cols:
                conn.execute("ALTER TABLE licenses ADD COLUMN telegram_pair_token TEXT NOT NULL DEFAULT ''")
            if "telegram_chat_id" not in lic_cols:
                conn.execute("ALTER TABLE licenses ADD COLUMN telegram_chat_id TEXT NOT NULL DEFAULT ''")
            if "telegram_chat_title" not in lic_cols:
                conn.execute("ALTER TABLE licenses ADD COLUMN telegram_chat_title TEXT NOT NULL DEFAULT ''")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_licenses_tg_token ON licenses(telegram_pair_token)")

    def add_audit(self, actor: str, action: str, target: str, detail: str = "") -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO audit_log (ts, actor, action, target, detail) VALUES (?, ?, ?, ?, ?)",
                (time.time(), actor[:48], action[:64], target[:80], self.vault.seal_text(detail[:300], "detail")),
            )

    def list_audit(self, limit: int = 80) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, ts, actor, action, target, detail FROM audit_log ORDER BY id DESC LIMIT ?",
                (max(1, min(500, int(limit))),),
            ).fetchall()
        return [self._read(r) for r in rows]

    # ---------- Licenses (Persistent Registry + Remote Revocation + Custom Quota) ----------

    def upsert_license(
        self,
        *,
        license_id: str,
        license_key: str = "",
        store_name: str = "",
        email: str = "",
        tier: str = "PRO",
        max_cameras: int = 8,
        expires_ymd: str = "20991231",
        hwid: str = "",
        status: str = "active",
        daily_vlm_limit: int = 250,
        revoke_reason: str = "",
    ) -> Dict[str, Any]:
        lid = str(license_id or "").strip().upper()
        if not lid:
            raise ValueError("license_id required")
        now = time.time()
        clean_status = status if status in ("active", "suspended", "revoked") else "active"
        clean_tier = str(tier or "PRO").strip().upper()
        clean_hwid = str(hwid or "").strip().upper()
        license_key, store_name, email, revoke_reason = (
            self.vault.seal_text(str(text or "").strip(), column)
            for column, text in (("license_key", license_key), ("store_name", store_name), ("email", email), ("revoke_reason", revoke_reason))
        )
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (lid,)).fetchone()
            if existing is None:
                pair_tok = "GHOST_" + secrets.token_hex(6).upper()
                conn.execute(
                    """
                    INSERT INTO licenses (
                        license_id, license_key, store_name, email, tier, max_cameras,
                        expires_ymd, hwid, status, daily_vlm_limit, revoke_reason,
                        telegram_pair_token, telegram_chat_id, telegram_chat_title, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', '', ?, ?)
                    """,
                    (
                        lid, license_key, store_name, email, clean_tier,
                        max(1, int(max_cameras)), str(expires_ymd).strip(), clean_hwid,
                        clean_status, max(0, int(daily_vlm_limit)), revoke_reason,
                        pair_tok, now, now,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE licenses SET
                        license_key = COALESCE(NULLIF(?, ''), license_key),
                        store_name = COALESCE(NULLIF(?, ''), store_name),
                        email = COALESCE(NULLIF(?, ''), email),
                        tier = ?,
                        max_cameras = ?,
                        expires_ymd = ?,
                        hwid = COALESCE(NULLIF(?, ''), hwid),
                        status = ?,
                        daily_vlm_limit = ?,
                        revoke_reason = ?,
                        updated_at = ?
                    WHERE license_id = ?
                    """,
                    (
                        license_key, store_name, email, clean_tier,
                        max(1, int(max_cameras)), str(expires_ymd).strip(), clean_hwid,
                        clean_status, max(0, int(daily_vlm_limit)), revoke_reason, now, lid,
                    ),
                )
            row = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (lid,)).fetchone()
        return self._read(row)

    def get_license(self, license_id: str = "", hwid: str = "") -> Optional[Dict[str, Any]]:
        lid = str(license_id or "").strip().upper()
        hw = str(hwid or "").strip().upper()
        with self._lock, self._connect() as conn:
            if lid:
                row = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (lid,)).fetchone()
                if row is not None:
                    return self._read(row)
            if hw:
                row = conn.execute(
                    "SELECT * FROM licenses WHERE hwid = ? ORDER BY updated_at DESC LIMIT 1", (hw,)
                ).fetchone()
                if row is not None:
                    return self._read(row)
        return None

    def set_license_status(self, license_id: str, status: str, reason: str = "") -> Optional[Dict[str, Any]]:
        lid = str(license_id or "").strip().upper()
        if status not in ("active", "suspended", "revoked"):
            raise ValueError("invalid status")
        now = time.time()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE licenses SET status = ?, revoke_reason = ?, updated_at = ? WHERE license_id = ?",
                (status, self.vault.seal_text(reason.strip()[:200], "revoke_reason"), now, lid),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (lid,)).fetchone()
        return self._read(row) if row else None

    def set_license_quota(self, license_id: str, daily_vlm_limit: int) -> Optional[Dict[str, Any]]:
        lid = str(license_id or "").strip().upper()
        now = time.time()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE licenses SET daily_vlm_limit = ?, updated_at = ? WHERE license_id = ?",
                (max(0, int(daily_vlm_limit)), now, lid),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (lid,)).fetchone()
        return self._read(row) if row else None

    def extend_license(self, license_id: str, add_days: int) -> Optional[Dict[str, Any]]:
        """Extend a license's expiry date from max(today, current_expiry) by add_days."""
        lid = str(license_id or "").strip().upper()
        days = max(1, min(36500, int(add_days)))
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (lid,)).fetchone()
            if row is None:
                return None
            cur_ymd = str(row["expires_ymd"] or "").strip()
            base_dt = datetime.now(timezone.utc)
            if len(cur_ymd) == 8 and cur_ymd.isdigit() and cur_ymd != "20991231":
                try:
                    parsed = datetime.strptime(cur_ymd, "%Y%m%d").replace(tzinfo=timezone.utc)
                    if parsed > base_dt:
                        base_dt = parsed
                except ValueError:
                    pass
            new_ymd = "20991231" if days >= 30000 else (base_dt + timedelta(days=days)).strftime("%Y%m%d")
            conn.execute(
                "UPDATE licenses SET expires_ymd = ?, status = 'active', updated_at = ? WHERE license_id = ?",
                (new_ymd, now, lid),
            )
            out = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (lid,)).fetchone()
        return self._read(out) if out else None

    def update_license(
        self,
        license_id: str,
        *,
        store_name: Optional[str] = None,
        email: Optional[str] = None,
        tier: Optional[str] = None,
        max_cameras: Optional[int] = None,
        expires_ymd: Optional[str] = None,
        hwid: Optional[str] = None,
        status: Optional[str] = None,
        daily_vlm_limit: Optional[int] = None,
        revoke_reason: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Update any subset of editable fields on an existing license (supports HWID clear & exact expiry date)."""
        lid = str(license_id or "").strip().upper()
        if not lid:
            return None
        sets: List[str] = []
        vals: List[Any] = []
        if store_name is not None:
            sets.append("store_name = ?")
            vals.append(self.vault.seal_text(str(store_name).strip()[:120], "store_name"))
        if email is not None:
            sets.append("email = ?")
            vals.append(self.vault.seal_text(str(email).strip()[:140], "email"))
        if tier is not None:
            clean_tier = str(tier).strip().upper()[:12] or "PRO"
            sets.append("tier = ?")
            vals.append(clean_tier)
        if max_cameras is not None:
            sets.append("max_cameras = ?")
            vals.append(max(1, min(256, int(max_cameras))))
        if expires_ymd is not None:
            clean_ymd = re.sub(r"[^0-9]", "", str(expires_ymd))[:8]
            if len(clean_ymd) != 8:
                raise ValueError("invalid_expires_ymd")
            sets.append("expires_ymd = ?")
            vals.append(clean_ymd)
        if hwid is not None:
            clean_hwid = re.sub(r"\s+", "", str(hwid)).upper()[:64]
            sets.append("hwid = ?")
            vals.append(clean_hwid)
        if status is not None:
            st = str(status).strip().lower()
            if st not in ("active", "suspended", "revoked"):
                raise ValueError("invalid_status")
            sets.append("status = ?")
            vals.append(st)
        if daily_vlm_limit is not None:
            sets.append("daily_vlm_limit = ?")
            vals.append(max(0, min(500000, int(daily_vlm_limit))))
        if revoke_reason is not None:
            sets.append("revoke_reason = ?")
            vals.append(self.vault.seal_text(str(revoke_reason).strip()[:200], "revoke_reason"))
        if not sets:
            return self.get_license(license_id=lid)
        sets.append("updated_at = ?")
        vals.append(time.time())
        vals.append(lid)
        with self._lock, self._connect() as conn:
            cur = conn.execute(f"UPDATE licenses SET {', '.join(sets)} WHERE license_id = ?", tuple(vals))
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (lid,)).fetchone()
        return self._read(row) if row else None

    def delete_license(self, license_id: str) -> bool:
        lid = str(license_id or "").strip().upper()
        if not lid:
            return False
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM licenses WHERE license_id = ?", (lid,))
            return cur.rowcount > 0

    def extend_licenses_bulk(self, add_days: int, license_ids: Optional[List[str]] = None) -> int:
        """Extend selected licenses (or all active non-lifetime licenses if empty) by `add_days`."""
        days = max(1, min(36500, int(add_days)))
        targets = [str(x).strip().upper() for x in (license_ids or []) if str(x).strip()]
        if not targets:
            with self._lock, self._connect() as conn:
                rows = conn.execute(
                    "SELECT license_id FROM licenses WHERE status = 'active' AND expires_ymd <> '20991231'"
                ).fetchall()
                targets = [str(r["license_id"]) for r in rows]
        count = 0
        for lid in targets:
            if self.extend_license(lid, days) is not None:
                count += 1
        return count

    def ensure_license_telegram_token(self, license_id: str, *, rotate: bool = False) -> Optional[Dict[str, Any]]:
        """Ensure each license has its own unique QR pairing token (strict per-license Telegram chat isolation)."""
        lid = str(license_id or "").strip().upper()
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (lid,)).fetchone()
            if row is None:
                return None
            tok = str(row["telegram_pair_token"] or "").strip()
            if rotate or not tok:
                tok = "GHOST_" + secrets.token_hex(6).upper()
                conn.execute(
                    "UPDATE licenses SET telegram_pair_token = ?, updated_at = ? WHERE license_id = ?",
                    (tok, now, lid),
                )
                row = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (lid,)).fetchone()
        return self._read(row) if row else None

    def bind_license_telegram_chat(
        self,
        *,
        license_id: str = "",
        pair_token: str = "",
        chat_id: str = "",
        chat_title: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Bind a dedicated Telegram chat/group ID to a specific license (encrypted at rest)."""
        lid = str(license_id or "").strip().upper()
        tok = str(pair_token or "").strip().upper()
        cid = str(chat_id or "").strip()[:64]
        title = str(chat_title or "").strip()[:120]
        now = time.time()
        with self._lock, self._connect() as conn:
            row = None
            if lid:
                row = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (lid,)).fetchone()
            elif tok:
                row = conn.execute("SELECT * FROM licenses WHERE telegram_pair_token = ?", (tok,)).fetchone()
            if row is None:
                return None
            target_lid = str(row["license_id"])
            conn.execute(
                "UPDATE licenses SET telegram_chat_id = ?, telegram_chat_title = ?, updated_at = ? WHERE license_id = ?",
                (
                    self.vault.seal_text(cid, "telegram_chat_id"),
                    self.vault.seal_text(title, "telegram_chat_title"),
                    now,
                    target_lid,
                ),
            )
            out = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (target_lid,)).fetchone()
        return self._read(out) if out else None

    def set_store_notes(self, store_id: str, notes: str) -> Optional[Dict[str, Any]]:
        sid = str(store_id or "").strip().upper()[:64]
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE stores SET notes = ? WHERE store_id = ?",
                (self.vault.seal_text(str(notes or "").strip()[:400], "notes"), sid),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM stores WHERE store_id = ?", (sid,)).fetchone()
        return self._read(row) if row else None

    def enqueue_command_bulk(
        self,
        command: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        online_only: bool = True,
        offline_sec: float = 180.0,
    ) -> int:
        stores = self.list_stores(offline_sec=offline_sec)
        count = 0
        for st in stores:
            if online_only and not st.get("online"):
                continue
            self.enqueue_command(str(st["store_id"]), command, payload)
            count += 1
        return count

    def list_licenses(self) -> List[Dict[str, Any]]:
        day = utc_day_key()
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM licenses ORDER BY updated_at DESC, created_at DESC").fetchall()
            usage_rows = conn.execute(
                "SELECT subject, calls_used, theft_count, normal_count FROM vlm_usage WHERE day_utc = ?",
                (day,),
            ).fetchall()
        usage_map = {str(u["subject"]): dict(u) for u in usage_rows}
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = self._read(r)
            u = usage_map.get(f"LIC:{d['license_id']}") or (
                usage_map.get(f"HWID:{d['hwid']}") if d.get("hwid") else None
            )
            d["vlm_used_today"] = int(u["calls_used"]) if u else 0
            d["vlm_thefts_today"] = int(u["theft_count"]) if u else 0
            out.append(d)
        return out

    # ---------- Stores Fleet Heartbeat (Feature #2) ----------

    def record_heartbeat(self, data: Dict[str, Any], ip_addr: str = "") -> Tuple[Dict[str, Any], bool]:
        """Upsert store telemetry (supports both flat JSON and ops_scheduler wrapped {store_id, payload})."""
        inner = data.get("payload") if isinstance(data.get("payload"), dict) else data
        sid = str(inner.get("hwid") or data.get("store_id") or inner.get("store_id") or "").strip().upper()[:64]
        if not sid:
            raise ValueError("hwid or store_id required")
        now = time.time()
        with self._lock, self._connect() as conn:
            prev = conn.execute("SELECT offline_alerted, notes, pilot_report_json FROM stores WHERE store_id = ?", (sid,)).fetchone()
            was_offline = bool(prev and int(prev["offline_alerted"]) == 1)
            prev_notes = str(prev["notes"]) if prev else ""
            raw_pilot = inner.get("pilot_report")
            if isinstance(raw_pilot, dict) and raw_pilot:
                pilot_sealed = self.vault.seal_text(json.dumps(raw_pilot, ensure_ascii=False)[:16000], "pilot_report_json")
            else:
                pilot_sealed = str(prev["pilot_report_json"]) if prev else ""
            conn.execute(
                """
                INSERT INTO stores (
                    store_id, store_name, license_id, tier, app_version,
                    cameras_total, cameras_online, fps, cpu_pct, ram_pct, disk_free_gb,
                    alerts_today, visitors_today, ip_addr, last_seen_ts, offline_alerted, notes, pilot_report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(store_id) DO UPDATE SET
                    store_name = excluded.store_name,
                    license_id = excluded.license_id,
                    tier = excluded.tier,
                    app_version = excluded.app_version,
                    cameras_total = excluded.cameras_total,
                    cameras_online = excluded.cameras_online,
                    fps = excluded.fps,
                    cpu_pct = excluded.cpu_pct,
                    ram_pct = excluded.ram_pct,
                    disk_free_gb = excluded.disk_free_gb,
                    alerts_today = excluded.alerts_today,
                    visitors_today = excluded.visitors_today,
                    ip_addr = excluded.ip_addr,
                    last_seen_ts = excluded.last_seen_ts,
                    offline_alerted = 0,
                    pilot_report_json = COALESCE(NULLIF(excluded.pilot_report_json, ''), stores.pilot_report_json)
                """,
                (
                    sid,
                    self.vault.seal_text(str(inner.get("store_name") or "Magaza").strip()[:80], "store_name"),
                    str(inner.get("license_id") or "").strip().upper()[:32],
                    str(inner.get("tier") or inner.get("license_status") or "TRL").strip().upper()[:16],
                    str(inner.get("app_version") or inner.get("version") or "").strip()[:24],
                    max(0, int(inner.get("cameras_total") or 0)),
                    max(0, int(inner.get("cameras_online") or 0)),
                    float(inner.get("fps") or inner.get("analyze_fps") or 0.0),
                    float(inner.get("cpu_pct") or 0.0),
                    float(inner.get("ram_pct") or 0.0),
                    float(inner.get("disk_free_gb") or 0.0),
                    max(0, int(inner.get("alerts_today") or 0)),
                    max(0, int(inner.get("visitors_today") or 0)),
                    self.vault.seal_text(str(ip_addr or "")[:48], "ip_addr"),
                    now,
                    prev_notes,
                    pilot_sealed,
                ),
            )
            row = conn.execute("SELECT * FROM stores WHERE store_id = ?", (sid,)).fetchone()
        return self._read(row), was_offline

    def list_stores(self, offline_sec: float = 180.0) -> List[Dict[str, Any]]:
        now = time.time()
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM stores ORDER BY last_seen_ts DESC").fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = self._read(r)
            age = max(0.0, now - float(d.get("last_seen_ts") or 0.0))
            d["age_sec"] = round(age, 1)
            d["online"] = age <= offline_sec
            raw_p = str(d.pop("pilot_report_json", "") or "").strip()
            try:
                d["pilot_report"] = json.loads(raw_p) if raw_p else None
            except Exception:
                d["pilot_report"] = None
            raw_logs = str(d.pop("diag_logs_json", "") or "").strip()
            d["has_diag_logs"] = bool(raw_logs)
            out.append(d)
        return out

    def save_store_logs(self, store_id: str, logs: Dict[str, Any]) -> bool:
        """Encrypt & store sanitized remote diagnostic logs for a store (KVKK-safe, capped to 48 KB)."""
        sid = str(store_id or "").strip().upper()[:64]
        if not sid or not isinstance(logs, dict):
            return False
        raw_txt = json.dumps(logs, ensure_ascii=False)[:48000]
        sealed = self.vault.seal_text(raw_txt, "diag_logs_json")
        with self._lock, self._connect() as conn:
            cur = conn.execute("UPDATE stores SET diag_logs_json = ? WHERE store_id = ?", (sealed, sid))
            if cur.rowcount == 0:
                conn.execute(
                    "INSERT INTO stores (store_id, store_name, last_seen_ts, diag_logs_json) VALUES (?, ?, ?, ?)",
                    (sid, self.vault.seal_text(sid, "store_name"), time.time(), sealed),
                )
        return True

    def get_store_logs(self, store_id: str) -> Optional[Dict[str, Any]]:
        sid = str(store_id or "").strip().upper()[:64]
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT diag_logs_json FROM stores WHERE store_id = ?", (sid,)).fetchone()
        if not row:
            return None
        raw = self.vault.open_text(str(row["diag_logs_json"] or ""), "diag_logs_json").strip()
        if not raw:
            return None
        try:
            d = json.loads(raw)
            return d if isinstance(d, dict) else None
        except Exception:
            return None

    def fleet_pilot_summary(self, stores: Optional[List[Dict[str, Any]]] = None, offline_sec: float = 180.0) -> Dict[str, Any]:
        """Aggregate 7-day precision, prevented theft count, saved TL & top false-alarm reasons across all pilot stores."""
        st_list = stores if stores is not None else self.list_stores(offline_sec=offline_sec)
        tot_7d = conf_7d = fa_7d = pend_7d = 0
        saved_tl = 0.0
        fa_map: Dict[str, int] = {}
        reporting_stores = 0
        for s in st_list:
            pr = s.get("pilot_report")
            if not isinstance(pr, dict):
                continue
            reporting_stores += 1
            w = pr.get("last_7d") or {}
            tot_7d += int(w.get("total") or 0)
            conf_7d += int(w.get("confirmed") or 0)
            fa_7d += int(w.get("false_alarms") or 0)
            pend_7d += int(w.get("pending") or 0)
            saved_tl += float(w.get("est_saved_tl") or 0.0)
            for item in (pr.get("false_alarm_causes") or pr.get("false_alarm_reasons") or []):
                rn = str(item.get("cause") or item.get("reason") or "").strip()
                if rn:
                    fa_map[rn] = fa_map.get(rn, 0) + int(item.get("count") or 0)
        reviewed = conf_7d + fa_7d
        prec = round(100.0 * conf_7d / float(reviewed), 1) if reviewed > 0 else None
        top_fa = sorted(fa_map.items(), key=lambda x: x[1], reverse=True)[:6]
        return {
            "reporting_stores": reporting_stores,
            "total_7d": tot_7d,
            "confirmed_7d": conf_7d,
            "false_alarms_7d": fa_7d,
            "pending_7d": pend_7d,
            "precision_pct": prec,
            "est_saved_tl_7d": round(saved_tl, 0),
            "top_false_alarm_reasons": [{"reason": r, "count": c} for r, c in top_fa],
        }

    def delete_store(self, store_id: str, evidence_dir: Optional[Path] = None) -> bool:
        """Everything the hub knows about a store: its clips, commands and daily counts go, too. Its licence stays."""
        sid = str(store_id or "").strip().upper()
        with self._lock, self._connect() as conn:
            clips = conn.execute("SELECT video_file, thumb_file FROM evidence_clips WHERE store_id = ?", (sid,)).fetchall()
            conn.execute("DELETE FROM evidence_clips WHERE store_id = ?", (sid,))
            conn.execute("DELETE FROM store_commands WHERE store_id = ?", (sid,))
            conn.execute("DELETE FROM vlm_usage WHERE subject = ?", (f"HWID:{sid}",))
            cur = conn.execute("DELETE FROM stores WHERE store_id = ?", (sid,))
        self._delete_files(evidence_dir, clips)
        return cur.rowcount > 0 or bool(clips)

    @staticmethod
    def _delete_files(evidence_dir: Optional[Path], rows: List[sqlite3.Row]) -> None:
        for name in (str(r[c] or "").strip() for r in rows for c in ("video_file", "thumb_file")):
            if name and evidence_dir is not None:
                try:
                    (evidence_dir / Path(name).name).unlink(missing_ok=True)
                except OSError:
                    pass

    def find_newly_offline_stores(self, offline_sec: float = 180.0) -> List[Dict[str, Any]]:
        cutoff = time.time() - float(offline_sec)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM stores WHERE last_seen_ts > 0 AND last_seen_ts < ? AND offline_alerted = 0",
                (cutoff,),
            ).fetchall()
            out = [self._read(r) for r in rows]
            if out:
                conn.executemany(
                    "UPDATE stores SET offline_alerted = 1 WHERE store_id = ?",
                    [(r["store_id"],) for r in out],
                )
        return out

    # ---------- Persistent Daily VLM Quota (Feature #3) ----------

    def vlm_pool_allocation(
        self,
        *,
        global_limit: int = 0,
        auto_split: bool = False,
        pinned_ids: Optional[Sequence[str]] = None,
        day_utc: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compute live fair-share Gemini daily quota across all active licenses.

        Pinned licenses (e.g. a dedicated dev/owner PC) keep their explicit `daily_vlm_limit`
        (capped at `global_limit`); the remaining pool splits evenly across all other active
        non-expired licenses so total fleet allocation never exceeds the Gemini daily limit.
        """
        day = day_utc or utc_day_key()
        today_ymd = day.replace("-", "")
        g_lim = max(0, int(global_limit or 0))
        pinned_set = {str(x).strip().upper() for x in (pinned_ids or ()) if str(x).strip()}
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT license_id, hwid, status, expires_ymd, daily_vlm_limit FROM licenses WHERE status = 'active'"
            ).fetchall()
            used_row = conn.execute(
                "SELECT COALESCE(SUM(calls_used), 0) AS tot FROM vlm_usage WHERE day_utc = ?",
                (day,),
            ).fetchone()
        used_today = int(used_row["tot"]) if used_row else 0
        active_rows = [
            dict(r)
            for r in rows
            if not str(r["expires_ymd"] or "").strip() or str(r["expires_ymd"]).strip() >= today_ymd
        ]
        enabled = bool(auto_split and g_lim > 0)
        by_license: Dict[str, int] = {}
        pinned_total = 0
        pinned_count = 0
        auto_rows: List[Dict[str, Any]] = []
        if enabled:
            for r in active_rows:
                lid = str(r["license_id"]).upper()
                if lid in pinned_set and int(r["daily_vlm_limit"] or 0) > 0:
                    lim_p = min(g_lim - pinned_total, max(1, int(r["daily_vlm_limit"])))
                    by_license[lid] = max(0, lim_p)
                    pinned_total += max(0, lim_p)
                    pinned_count += 1
                else:
                    auto_rows.append(r)
            remaining = max(0, g_lim - pinned_total)
            if auto_rows:
                per_auto = max(1, remaining // len(auto_rows)) if remaining > 0 else 0
                for r in auto_rows:
                    by_license[str(r["license_id"]).upper()] = per_auto
            else:
                per_auto = remaining if active_rows else g_lim
        else:
            per_auto = 0
            for r in active_rows:
                by_license[str(r["license_id"]).upper()] = max(0, int(r["daily_vlm_limit"] or 0))
        return {
            "enabled": enabled,
            "global_limit": g_lim,
            "used_today": used_today,
            "active_licenses": len(active_rows),
            "pinned_count": pinned_count,
            "pinned_ids": sorted(pinned_set),
            "pinned_total": pinned_total,
            "auto_licenses": len(auto_rows),
            "per_auto_license": per_auto,
            "by_license": by_license,
        }

    def consume_vlm_quota(
        self,
        subject: str,
        daily_limit: int,
        *,
        tier: str = "",
        store_name: str = "",
        day_utc: Optional[str] = None,
        global_limit: int = 0,
    ) -> Tuple[bool, int, int]:
        """Atomically check & increment persistent daily VLM counter. Returns (allowed, used, limit)."""
        day = day_utc or utc_day_key()
        subj = str(subject).strip().upper()[:80]
        lim = max(0, int(daily_limit))
        g_lim = max(0, int(global_limit or 0))
        now = time.time()
        with self._lock, self._connect() as conn:
            if self.is_postgres:
                lock_key = f"ghost_vlm:{day}" if g_lim > 0 else f"ghost_vlm:{day}:{subj}"
                conn.execute("SELECT pg_advisory_xact_lock(hashtext(?))", (lock_key,))
            row = conn.execute(
                "SELECT calls_used FROM vlm_usage WHERE day_utc = ? AND subject = ?",
                (day, subj),
            ).fetchone()
            cur_used = int(row["calls_used"]) if row else 0
            if cur_used >= lim:
                return False, cur_used, lim
            if g_lim > 0:
                tot_row = conn.execute(
                    "SELECT COALESCE(SUM(calls_used), 0) AS tot FROM vlm_usage WHERE day_utc = ?",
                    (day,),
                ).fetchone()
                if int(tot_row["tot"] if tot_row else 0) >= g_lim:
                    return False, cur_used, lim
            new_used = cur_used + 1
            conn.execute(
                """
                INSERT INTO vlm_usage (day_utc, subject, tier, store_name, calls_used, last_call_ts)
                VALUES (?, ?, ?, ?, 1, ?)
                ON CONFLICT(day_utc, subject) DO UPDATE SET
                    calls_used = vlm_usage.calls_used + 1,
                    tier = COALESCE(NULLIF(excluded.tier, ''), vlm_usage.tier),
                    store_name = COALESCE(NULLIF(excluded.store_name, ''), vlm_usage.store_name),
                    last_call_ts = excluded.last_call_ts
                """,
                (day, subj, tier[:16], self.vault.seal_text(store_name[:80], "store_name"), now),
            )
            return True, new_used, lim

    def record_vlm_outcome(
        self,
        subject: str,
        verdict: str,
        *,
        escalated: bool = False,
        day_utc: Optional[str] = None,
    ) -> None:
        day = day_utc or utc_day_key()
        subj = str(subject).strip().upper()[:80]
        is_theft = 1 if str(verdict).lower() == "theft" else 0
        is_norm = 1 if str(verdict).lower() in ("normal", "own_item", "placing_back") else 0
        is_esc = 1 if escalated else 0
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE vlm_usage SET
                    theft_count = theft_count + ?,
                    normal_count = normal_count + ?,
                    escalated_count = escalated_count + ?
                WHERE day_utc = ? AND subject = ?
                """,
                (is_theft, is_norm, is_esc, day, subj),
            )

    def vlm_summary_today(self) -> Dict[str, Any]:
        day = utc_day_key()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM vlm_usage WHERE day_utc = ? ORDER BY calls_used DESC",
                (day,),
            ).fetchall()
        items = [self._read(r) for r in rows]
        total_calls = sum(int(i["calls_used"]) for i in items)
        total_thefts = sum(int(i["theft_count"]) for i in items)
        total_escalated = sum(int(i["escalated_count"]) for i in items)
        # ~0.03 TL per call estimate (Gemini 3.5 Flash-Lite / Flash)
        est_cost_tl = round(total_calls * 0.03, 2)
        return {
            "day_utc": day,
            "total_calls": total_calls,
            "total_thefts": total_thefts,
            "total_escalated": total_escalated,
            "est_cost_tl": est_cost_tl,
            "subjects": items,
        }

    def vlm_history_7d(self) -> List[Dict[str, Any]]:
        now_utc = datetime.now(timezone.utc)
        days = [(now_utc - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(6, -1, -1)]
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT day_utc,
                       SUM(calls_used) AS calls,
                       SUM(theft_count) AS thefts,
                       SUM(normal_count) AS normals,
                       SUM(escalated_count) AS escalated
                FROM vlm_usage
                WHERE day_utc >= ?
                GROUP BY day_utc
                """,
                (days[0],),
            ).fetchall()
        by_day = {str(r["day_utc"]): dict(r) for r in rows}
        out: List[Dict[str, Any]] = []
        for d in days:
            r = by_day.get(d) or {}
            calls = int(r.get("calls") or 0)
            out.append({
                "day": d,
                "label": d[5:],
                "calls": calls,
                "thefts": int(r.get("thefts") or 0),
                "normals": int(r.get("normals") or 0),
                "escalated": int(r.get("escalated") or 0),
                "est_cost_tl": round(calls * 0.03, 2),
            })
        return out

    # ---------- Settings (Persistent Runtime Config) ----------

    def get_setting(self, key: str, default: str = "") -> str:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value FROM hub_settings WHERE key = ?", (key,)).fetchone()
        return self.vault.open_text(str(row["value"]), "value") if row is not None else default

    def set_setting(self, key: str, value: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO hub_settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key[:64], self.vault.seal_text(str(value or "")[:500], "value")),
            )

    def get_all_settings(self) -> Dict[str, str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM hub_settings").fetchall()
        return {str(r["key"]): self.vault.open_text(str(r["value"]), "value") for r in rows}

    # ---------- Remote Store Commands (Delivered on Heartbeat) ----------

    def enqueue_command(self, store_id: str, command: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        sid = str(store_id or "").strip().upper()[:64]
        cmd = str(command or "").strip()[:48]
        if not sid or not cmd:
            raise ValueError("store_id and command required")
        now = time.time()
        pjson = json.dumps(payload or {}, ensure_ascii=False)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "INSERT INTO store_commands (store_id, command, payload_json, status, created_at) "
                "VALUES (?, ?, ?, 'pending', ?) RETURNING id",
                (sid, cmd, self.vault.seal_text(pjson, "payload_json"), now),
            ).fetchone()
            cid = int(row["id"]) if row else 0
        return {"id": cid, "store_id": sid, "command": cmd, "payload": payload or {}, "status": "pending", "created_at": now}

    def pop_pending_commands(self, store_id: str) -> List[Dict[str, Any]]:
        sid = str(store_id or "").strip().upper()[:64]
        now = time.time()
        skip_locked = " FOR UPDATE SKIP LOCKED" if self.is_postgres else ""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT id, command, payload_json, created_at FROM store_commands WHERE store_id = ? AND status = 'pending' ORDER BY id ASC LIMIT 20{skip_locked}",
                (sid,),
            ).fetchall()
            if rows:
                conn.executemany(
                    "UPDATE store_commands SET status = 'delivered', delivered_at = ? WHERE id = ?",
                    [(now, int(r["id"])) for r in rows],
                )
        out: List[Dict[str, Any]] = []
        for r in rows:
            try:
                pl = json.loads(self.vault.open_text(r["payload_json"], "payload_json") or "{}")
            except Exception:
                pl = {}
            out.append({"id": int(r["id"]), "command": str(r["command"]), "payload": pl, "created_at": float(r["created_at"])})
        return out

    # ---------- Clips the stores back up here (only if they switched that on) ----------

    def add_evidence(
        self,
        *,
        clip_id: str,
        store_id: str,
        store_name: str,
        license_id: str,
        camera_name: str,
        reason: str,
        confidence: float,
        level: str,
        video_file: str,
        thumb_file: str,
        size_bytes: int,
        keep_hours: float = 24.0 * KEEP_CLIPS_DAYS,
    ) -> Dict[str, Any]:
        now = time.time()
        delete_at = now + 3600.0 * max(1.0, min(24.0 * KEEP_CLIPS_DAYS, float(keep_hours)))
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evidence_clips (
                    clip_id, store_id, store_name, license_id, camera_name, reason,
                    confidence, level, video_file, thumb_file, size_bytes, created_at, delete_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(clip_id) DO UPDATE SET
                    store_id = excluded.store_id,
                    store_name = excluded.store_name,
                    license_id = excluded.license_id,
                    camera_name = excluded.camera_name,
                    reason = excluded.reason,
                    confidence = excluded.confidence,
                    level = excluded.level,
                    video_file = excluded.video_file,
                    thumb_file = excluded.thumb_file,
                    size_bytes = excluded.size_bytes,
                    created_at = excluded.created_at,
                    delete_at = excluded.delete_at
                """,
                (
                    clip_id[:48], str(store_id).upper()[:64], self.vault.seal_text(store_name[:80], "store_name"), str(license_id).upper()[:32],
                    self.vault.seal_text(camera_name[:64], "camera_name"), self.vault.seal_text(reason[:240], "reason"),
                    float(confidence), level[:24],
                    video_file[:120], thumb_file[:120], max(0, int(size_bytes)), now, delete_at,
                ),
            )
            row = conn.execute("SELECT * FROM evidence_clips WHERE clip_id = ?", (clip_id[:48],)).fetchone()
        return self._read(row)

    def list_evidence(self, limit: int = 80) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM evidence_clips ORDER BY created_at DESC LIMIT ?",
                (max(1, min(300, int(limit))),),
            ).fetchall()
        return [self._read(r) for r in rows]

    def get_evidence(self, clip_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM evidence_clips WHERE clip_id = ?", (clip_id[:48],)).fetchone()
        return self._read(row) if row else None

    def delete_evidence(self, clip_id: str, evidence_dir: Optional[Path] = None) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT video_file, thumb_file FROM evidence_clips WHERE clip_id = ?", (clip_id[:48],)).fetchone()
            if not row:
                return False
            conn.execute("DELETE FROM evidence_clips WHERE clip_id = ?", (clip_id[:48],))
        self._delete_files(evidence_dir, [row])
        return True

    def keep_evidence(self, clip_id: str) -> bool:
        """The store has confirmed the alert: the clip may stay as long as any clip may."""
        with self._lock, self._connect() as conn:
            return conn.execute(
                "UPDATE evidence_clips SET delete_at = created_at + ? WHERE clip_id = ?", (KEEP_CLIPS_DAYS * DAY_SEC, clip_id[:48])
            ).rowcount > 0

    def evidence_storage_stats(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt, COALESCE(SUM(size_bytes), 0) AS total_bytes FROM evidence_clips").fetchone()
        total_b = int(row["total_bytes"]) if row else 0
        return {"count": int(row["cnt"]) if row else 0, "total_mb": round(total_b / (1024 * 1024), 2), "total_gb": round(total_b / (1024 ** 3), 3)}

    def prune_evidence(self, evidence_dir: Path, *, max_gb: float = 40.0, max_age_days: int = KEEP_CLIPS_DAYS) -> int:
        """The clips whose time is over, then the oldest ones until the rest fits."""
        now = time.time()
        max_bytes = int(max(0.5, float(max_gb)) * (1024 ** 3))
        with self._lock, self._connect() as conn:
            over, left = [], []
            for r in conn.execute("SELECT * FROM evidence_clips ORDER BY created_at ASC").fetchall():
                ends = min(r["created_at"] + max(1, int(max_age_days)) * DAY_SEC, r["delete_at"] or float("inf"))
                (over if ends <= now else left).append(r)
            total = sum(int(r["size_bytes"] or 0) for r in left)
            while total > max_bytes and left:
                over.append(left.pop(0))
                total -= int(over[-1]["size_bytes"] or 0)
            conn.executemany("DELETE FROM evidence_clips WHERE clip_id = ?", [(r["clip_id"],) for r in over])
        self._delete_files(evidence_dir, over)
        return len(over)

    def prune_records(self) -> None:
        """Whatever else grows without an end: delivered commands, daily counts, stores that no longer report, the admin's log."""
        now = time.time()
        first_day = datetime.fromtimestamp(now - KEEP_USAGE_DAYS * DAY_SEC, timezone.utc).strftime("%Y-%m-%d")
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM store_commands WHERE created_at < ?", (now - KEEP_COMMANDS_DAYS * DAY_SEC,))
            conn.execute("DELETE FROM vlm_usage WHERE day_utc < ?", (first_day,))
            conn.execute("DELETE FROM stores WHERE last_seen_ts < ?", (now - KEEP_SILENT_STORES_DAYS * DAY_SEC,))
            conn.execute("DELETE FROM audit_log WHERE ts < ?", (now - KEEP_AUDIT_DAYS * DAY_SEC,))


def nothing_lost(before: str, now: str, vault: Vault) -> bool:
    """Whether everything of the file `before` can be read in the file `now`. The stores go on reporting meanwhile: of what
    they write themselves only the row has to be there."""
    return _contents(before, vault) <= _contents(now, vault)


def _contents(path: str, vault: Vault) -> set:
    conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        found = set()
        for table, columns in {**PRIVATE, "stores": ("notes",), "vlm_usage": ()}.items():
            info = conn.execute(f"PRAGMA table_info({table})").fetchall()
            ids = [c["name"] for c in info if c["pk"]]
            present = {c["name"] for c in info}
            for row in conn.execute(f"SELECT * FROM {table}") if ids else ():  # an older hub does not have every table
                found.add((table, *(row[i] for i in ids), *(vault.open_text(str(row[c]), c) if c in present else "" for c in columns)))
        return found
    finally:
        conn.close()


if __name__ == "__main__":  # for `kur.sh`: the two files; the settings come through the standard input
    key = read_settings(sys.stdin.read())["HUB_DATA_KEY"]
    raise SystemExit(0 if nothing_lost(sys.argv[1], sys.argv[2], Vault(key)) else 1)
