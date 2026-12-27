"""Persistent SQLite storage for Ghost Detection Pro Central Hub (Fleet + Licenses + VLM Quota).

Uses WAL mode and thread-safe connections so hundreds of stores can send heartbeats,
check remote revocation, and enforce exact persistent daily Gemini VLM quotas on a
single lightweight VDS (~25 MB RAM).
"""

from __future__ import annotations

import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def utc_day_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class HubDatabase:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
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
                """
            )

    def add_audit(self, actor: str, action: str, target: str, detail: str = "") -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO audit_log (ts, actor, action, target, detail) VALUES (?, ?, ?, ?, ?)",
                (time.time(), actor[:48], action[:64], target[:80], detail[:300]),
            )

    def list_audit(self, limit: int = 80) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, ts, actor, action, target, detail FROM audit_log ORDER BY id DESC LIMIT ?",
                (max(1, min(500, int(limit))),),
            ).fetchall()
        return [dict(r) for r in rows]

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
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (lid,)).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO licenses (
                        license_id, license_key, store_name, email, tier, max_cameras,
                        expires_ymd, hwid, status, daily_vlm_limit, revoke_reason, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        lid, license_key.strip(), store_name.strip(), email.strip(), clean_tier,
                        max(1, int(max_cameras)), str(expires_ymd).strip(), clean_hwid,
                        clean_status, max(0, int(daily_vlm_limit)), revoke_reason.strip(), now, now,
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
                        license_key.strip(), store_name.strip(), email.strip(), clean_tier,
                        max(1, int(max_cameras)), str(expires_ymd).strip(), clean_hwid,
                        clean_status, max(0, int(daily_vlm_limit)), revoke_reason.strip(), now, lid,
                    ),
                )
            row = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (lid,)).fetchone()
        return dict(row)

    def get_license(self, license_id: str = "", hwid: str = "") -> Optional[Dict[str, Any]]:
        lid = str(license_id or "").strip().upper()
        hw = str(hwid or "").strip().upper()
        with self._lock, self._connect() as conn:
            if lid:
                row = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (lid,)).fetchone()
                if row is not None:
                    return dict(row)
            if hw:
                row = conn.execute(
                    "SELECT * FROM licenses WHERE hwid = ? ORDER BY updated_at DESC LIMIT 1", (hw,)
                ).fetchone()
                if row is not None:
                    return dict(row)
        return None

    def set_license_status(self, license_id: str, status: str, reason: str = "") -> Optional[Dict[str, Any]]:
        lid = str(license_id or "").strip().upper()
        if status not in ("active", "suspended", "revoked"):
            raise ValueError("invalid status")
        now = time.time()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE licenses SET status = ?, revoke_reason = ?, updated_at = ? WHERE license_id = ?",
                (status, reason.strip()[:200], now, lid),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM licenses WHERE license_id = ?", (lid,)).fetchone()
        return dict(row) if row else None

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
        return dict(row) if row else None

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
            d = dict(r)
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
            prev = conn.execute("SELECT offline_alerted, notes FROM stores WHERE store_id = ?", (sid,)).fetchone()
            was_offline = bool(prev and int(prev["offline_alerted"]) == 1)
            prev_notes = str(prev["notes"]) if prev else ""
            conn.execute(
                """
                INSERT INTO stores (
                    store_id, store_name, license_id, tier, app_version,
                    cameras_total, cameras_online, fps, cpu_pct, ram_pct, disk_free_gb,
                    alerts_today, visitors_today, ip_addr, last_seen_ts, offline_alerted, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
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
                    offline_alerted = 0
                """,
                (
                    sid,
                    str(inner.get("store_name") or "Magaza").strip()[:80],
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
                    str(ip_addr or "")[:48],
                    now,
                    prev_notes,
                ),
            )
            row = conn.execute("SELECT * FROM stores WHERE store_id = ?", (sid,)).fetchone()
        return dict(row), was_offline

    def list_stores(self, offline_sec: float = 180.0) -> List[Dict[str, Any]]:
        now = time.time()
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM stores ORDER BY last_seen_ts DESC").fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            age = max(0.0, now - float(d.get("last_seen_ts") or 0.0))
            d["age_sec"] = round(age, 1)
            d["online"] = age <= offline_sec
            out.append(d)
        return out

    def delete_store(self, store_id: str) -> bool:
        sid = str(store_id or "").strip().upper()
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM stores WHERE store_id = ?", (sid,))
            return cur.rowcount > 0

    def find_newly_offline_stores(self, offline_sec: float = 180.0) -> List[Dict[str, Any]]:
        cutoff = time.time() - float(offline_sec)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM stores WHERE last_seen_ts > 0 AND last_seen_ts < ? AND offline_alerted = 0",
                (cutoff,),
            ).fetchall()
            out = [dict(r) for r in rows]
            if out:
                conn.executemany(
                    "UPDATE stores SET offline_alerted = 1 WHERE store_id = ?",
                    [(r["store_id"],) for r in out],
                )
        return out

    # ---------- Persistent Daily VLM Quota (Feature #3) ----------

    def consume_vlm_quota(
        self,
        subject: str,
        daily_limit: int,
        *,
        tier: str = "",
        store_name: str = "",
        day_utc: Optional[str] = None,
    ) -> Tuple[bool, int, int]:
        """Atomically check & increment persistent daily VLM counter. Returns (allowed, used, limit)."""
        day = day_utc or utc_day_key()
        subj = str(subject).strip().upper()[:80]
        lim = max(0, int(daily_limit))
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT calls_used FROM vlm_usage WHERE day_utc = ? AND subject = ?",
                (day, subj),
            ).fetchone()
            cur_used = int(row["calls_used"]) if row else 0
            if cur_used >= lim:
                return False, cur_used, lim
            new_used = cur_used + 1
            conn.execute(
                """
                INSERT INTO vlm_usage (day_utc, subject, tier, store_name, calls_used, last_call_ts)
                VALUES (?, ?, ?, ?, 1, ?)
                ON CONFLICT(day_utc, subject) DO UPDATE SET
                    calls_used = calls_used + 1,
                    tier = COALESCE(NULLIF(excluded.tier, ''), tier),
                    store_name = COALESCE(NULLIF(excluded.store_name, ''), store_name),
                    last_call_ts = excluded.last_call_ts
                """,
                (day, subj, tier[:16], store_name[:80], now),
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
        items = [dict(r) for r in rows]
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
