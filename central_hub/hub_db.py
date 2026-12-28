"""Persistent SQLite storage for Ghost Detection Pro Central Hub (Fleet + Licenses + VLM Quota).

Uses WAL mode and thread-safe connections so hundreds of stores can send heartbeats,
check remote revocation, and enforce exact persistent daily Gemini VLM quotas on a
single lightweight VDS (~25 MB RAM).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def utc_day_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class HubDatabase:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        """Return persistent WAL SQLite connection (zero per-request FD leaks or PRAGMA storms)."""
        if self._conn is None:
            conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=15000")
            conn.execute("PRAGMA cache_size=-16000")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA mmap_size=67108864")
            self._conn = conn
        return self._conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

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
        return str(row["value"]) if row is not None else default

    def set_setting(self, key: str, value: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO hub_settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key[:64], str(value or "")[:500]),
            )

    def get_all_settings(self) -> Dict[str, str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM hub_settings").fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}

    # ---------- Remote Store Commands (Delivered on Heartbeat) ----------

    def enqueue_command(self, store_id: str, command: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        sid = str(store_id or "").strip().upper()[:64]
        cmd = str(command or "").strip()[:48]
        if not sid or not cmd:
            raise ValueError("store_id and command required")
        now = time.time()
        pjson = json.dumps(payload or {}, ensure_ascii=False)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO store_commands (store_id, command, payload_json, status, created_at) VALUES (?, ?, ?, 'pending', ?)",
                (sid, cmd, pjson, now),
            )
            cid = int(cur.lastrowid or 0)
        return {"id": cid, "store_id": sid, "command": cmd, "payload": payload or {}, "status": "pending", "created_at": now}

    def pop_pending_commands(self, store_id: str) -> List[Dict[str, Any]]:
        sid = str(store_id or "").strip().upper()[:64]
        now = time.time()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, command, payload_json, created_at FROM store_commands WHERE store_id = ? AND status = 'pending' ORDER BY id ASC LIMIT 20",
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
                pl = json.loads(r["payload_json"] or "{}")
            except Exception:
                pl = {}
            out.append({"id": int(r["id"]), "command": str(r["command"]), "payload": pl, "created_at": float(r["created_at"])})
        return out

    # ---------- Cloud Evidence Clip Archive (60 GB VDS Storage) ----------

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
    ) -> Dict[str, Any]:
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO evidence_clips (
                    clip_id, store_id, store_name, license_id, camera_name, reason,
                    confidence, level, video_file, thumb_file, size_bytes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clip_id[:48], str(store_id).upper()[:64], store_name[:80], str(license_id).upper()[:32],
                    camera_name[:64], reason[:240], float(confidence), level[:24],
                    video_file[:120], thumb_file[:120], max(0, int(size_bytes)), now,
                ),
            )
            row = conn.execute("SELECT * FROM evidence_clips WHERE clip_id = ?", (clip_id[:48],)).fetchone()
        return dict(row)

    def list_evidence(self, limit: int = 80) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM evidence_clips ORDER BY created_at DESC LIMIT ?",
                (max(1, min(300, int(limit))),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_evidence(self, clip_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM evidence_clips WHERE clip_id = ?", (clip_id[:48],)).fetchone()
        return dict(row) if row else None

    def delete_evidence(self, clip_id: str, evidence_dir: Optional[Path] = None) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT video_file, thumb_file FROM evidence_clips WHERE clip_id = ?", (clip_id[:48],)).fetchone()
            if not row:
                return False
            conn.execute("DELETE FROM evidence_clips WHERE clip_id = ?", (clip_id[:48],))
        if evidence_dir is not None:
            for col in ("video_file", "thumb_file"):
                fn = str(row[col] or "").strip()
                if fn:
                    p = (evidence_dir / Path(fn).name)
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
        return True

    def evidence_storage_stats(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt, COALESCE(SUM(size_bytes), 0) AS total_bytes FROM evidence_clips").fetchone()
        total_b = int(row["total_bytes"]) if row else 0
        return {"count": int(row["cnt"]) if row else 0, "total_mb": round(total_b / (1024 * 1024), 2), "total_gb": round(total_b / (1024 ** 3), 3)}

    def prune_evidence(self, evidence_dir: Path, *, max_gb: float = 40.0, max_age_days: int = 30) -> int:
        cutoff = time.time() - max(1, int(max_age_days)) * 86400.0
        max_bytes = int(max(0.5, float(max_gb)) * (1024 ** 3))
        removed_rows: List[Tuple[str, str, str]] = []
        with self._lock, self._connect() as conn:
            old_rows = conn.execute(
                "SELECT clip_id, video_file, thumb_file FROM evidence_clips WHERE created_at < ?",
                (cutoff,),
            ).fetchall()
            for r in old_rows:
                removed_rows.append((str(r["clip_id"]), str(r["video_file"]), str(r["thumb_file"])))
            if old_rows:
                conn.executemany("DELETE FROM evidence_clips WHERE clip_id = ?", [(r[0],) for r in removed_rows])

            all_rows = conn.execute(
                "SELECT clip_id, video_file, thumb_file, size_bytes FROM evidence_clips ORDER BY created_at ASC"
            ).fetchall()
            total = sum(int(r["size_bytes"] or 0) for r in all_rows)
            idx = 0
            extra_del: List[str] = []
            while total > max_bytes and idx < len(all_rows):
                r = all_rows[idx]
                total -= int(r["size_bytes"] or 0)
                removed_rows.append((str(r["clip_id"]), str(r["video_file"]), str(r["thumb_file"])))
                extra_del.append(str(r["clip_id"]))
                idx += 1
            if extra_del:
                conn.executemany("DELETE FROM evidence_clips WHERE clip_id = ?", [(cid,) for cid in extra_del])

        for _, vf, tf in removed_rows:
            for fn in (vf, tf):
                if fn:
                    try:
                        (evidence_dir / Path(fn).name).unlink(missing_ok=True)
                    except OSError:
                        pass
        return len(removed_rows)
