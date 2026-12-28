"""Persistent SQLite alert history, feedback archiving, and automatic disk cleanup.

- Stores alerts in <alerts_dir>/alerts.db so history survives app restarts.
- Archives human-reviewed alerts ('confirmed'/'caught' vs 'false_alarm') into
  <alerts_dir>/feedback/<label>/<alert_id>/ for future camera-specific fine-tuning.
- Automatically cleans raw alert media older than max_age_days (default 14) or
  when total raw media exceeds max_gb (default 2.0 GB). Never touches feedback/.
"""

from __future__ import annotations

import base64
from contextlib import closing
from datetime import datetime, timezone
import getpass
import json
import os
import shutil
import sqlite3
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY,
    created_ts REAL NOT NULL,
    timestamp TEXT NOT NULL,
    camera_name TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    confidence REAL NOT NULL,
    reason TEXT NOT NULL,
    suspect_image_path TEXT DEFAULT '',
    face_image_path TEXT DEFAULT '',
    full_frame_path TEXT DEFAULT '',
    video_path TEXT DEFAULT '',
    video_status TEXT DEFAULT 'recording',
    video_duration_sec REAL DEFAULT 0.0,
    status TEXT DEFAULT 'pending',
    feedback_user TEXT DEFAULT '',
    feedback_utc TEXT DEFAULT '',
    level TEXT DEFAULT 'alarm'
);
CREATE INDEX IF NOT EXISTS idx_alerts_created ON alerts(created_ts DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status);
"""


class AlertStore:
    def __init__(self, alerts_dir: Path, max_age_days: int = 14, max_gb: float = 2.0) -> None:
        self.alerts_dir = Path(alerts_dir)
        self.alerts_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.alerts_dir / "alerts.db"
        self.feedback_dir = self.alerts_dir / "feedback"
        self.max_age_days = max(1, int(max_age_days))
        self.max_bytes = int(max(0.2, float(max_gb)) * (1024 ** 3))
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA temp_store=MEMORY")
        return conn

    def _init_db(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            with conn:
                conn.executescript(SCHEMA)
                cols = {r[1] for r in conn.execute("PRAGMA table_info(alerts)").fetchall()}
                if "feedback_user" not in cols:
                    conn.execute("ALTER TABLE alerts ADD COLUMN feedback_user TEXT DEFAULT ''")
                if "feedback_utc" not in cols:
                    conn.execute("ALTER TABLE alerts ADD COLUMN feedback_utc TEXT DEFAULT ''")
                if "level" not in cols:
                    conn.execute("ALTER TABLE alerts ADD COLUMN level TEXT DEFAULT 'alarm'")
                if "alert_type" not in cols:
                    conn.execute("ALTER TABLE alerts ADD COLUMN alert_type TEXT DEFAULT 'security'")

    def save_alert(self, event: Dict[str, Any]) -> None:
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO alerts (
                        id, created_ts, timestamp, camera_name, track_id, confidence, reason,
                        suspect_image_path, face_image_path, full_frame_path, video_path,
                        video_status, video_duration_sec, status, level, alert_type
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(event.get("id", "")),
                        float(event.get("created_ts", time.time())),
                        str(event.get("timestamp", "")),
                        str(event.get("camera_name", "")),
                        int(event.get("track_id", 0)),
                        float(event.get("confidence", 0.0)),
                        str(event.get("reason", "")),
                        str(event.get("suspect_image_path", "")),
                        str(event.get("face_image_path", "")),
                        str(event.get("full_frame_path", "")),
                        str(event.get("video_path", "")),
                        str(event.get("video_status", "recording")),
                        float(event.get("video_duration_sec", 0.0)),
                        str(event.get("status", "pending")),
                        str(event.get("level", "alarm")),
                        str(event.get("alert_type", "security")),
                    ),
                )

    def update_video(self, alert_id: str, video_status: str, duration_sec: float = 0.0) -> None:
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    "UPDATE alerts SET video_status = ?, video_duration_sec = ? WHERE id = ?",
                    (str(video_status), float(duration_sec), str(alert_id)),
                )
                row = conn.execute("SELECT video_path FROM alerts WHERE id = ?", (str(alert_id),)).fetchone()
        # Staff often give feedback while the clip is still recording: archive it once it is ready.
        clip = Path(row["video_path"] or "") if row is not None else Path("")
        if clip.is_file():
            for bucket in ("confirmed", "false_alarm"):
                dest = self.feedback_dir / bucket / str(alert_id)
                if dest.is_dir() and not (dest / clip.name).is_file():
                    try:
                        shutil.copy2(clip, dest / clip.name)
                    except OSError:
                        pass

    def load_recent(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM alerts ORDER BY created_ts DESC LIMIT ?", (int(limit),)
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            b64 = ""
            sp = Path(item.get("suspect_image_path") or "")
            if sp.is_file():
                try:
                    b64 = base64.b64encode(sp.read_bytes()).decode("ascii")
                except Exception:
                    b64 = ""
            item["suspect_image_base64"] = b64
            out.append(item)
        return out

    def record_feedback(self, alert_id: str, verdict: str) -> Optional[Dict[str, Any]]:
        """verdict: 'confirmed' | 'caught' | 'false_alarm'"""
        v = verdict.strip().lower()
        if v in ("confirmed", "caught", "true", "hirsizlik", "real"):
            status = "caught"
            bucket = "confirmed"
        elif v in ("false_alarm", "false", "normal", "yanlis"):
            status = "false_alarm"
            bucket = "false_alarm"
        else:
            return None

        fb_user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
        if not fb_user:
            try:
                fb_user = getpass.getuser()
            except (ImportError, OSError, KeyError):
                fb_user = "GhostService"
        fb_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        with self._lock, closing(self._connect()) as conn:
            with conn:
                row = conn.execute("SELECT * FROM alerts WHERE id = ?", (str(alert_id),)).fetchone()
                if row is None:
                    return None
                conn.execute(
                    "UPDATE alerts SET status = ?, feedback_user = ?, feedback_utc = ? WHERE id = ?",
                    (status, fb_user, fb_utc, str(alert_id)),
                )
                info = dict(row)
                info["status"] = status
                info["feedback_user"] = fb_user
                info["feedback_utc"] = fb_utc

        dest = self.feedback_dir / bucket / str(alert_id)
        dest.mkdir(parents=True, exist_ok=True)
        copied: List[str] = []
        for key in ("full_frame_path", "suspect_image_path", "video_path"):  # never face crops (KVKK)
            p = Path(info.get(key) or "")
            if p.is_file():
                try:
                    shutil.copy2(p, dest / p.name)
                    copied.append(p.name)
                except Exception:
                    pass
        (dest / "meta.json").write_text(
            json.dumps({**info, "feedback_bucket": bucket, "archived_files": copied}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {
            "id": alert_id,
            "status": status,
            "bucket": bucket,
            "feedback_user": fb_user,
            "feedback_utc": fb_utc,
            "archived_dir": str(dest.resolve()),
            "files": copied,
        }

    def build_training_package(self, out_path: Path, extra_files: Optional[Dict[str, bytes]] = None) -> Dict[str, int]:
        """Zip the staff-labelled feedback archive (clips, frames, meta) for model retraining."""
        counts = {"confirmed": 0, "false_alarm": 0, "clips": 0}
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for bucket in ("confirmed", "false_alarm"):
                root = self.feedback_dir / bucket
                if not root.is_dir():
                    continue
                for case in sorted(p for p in root.iterdir() if p.is_dir()):
                    counts[bucket] += 1
                    for f in case.iterdir():
                        if f.is_file() and not f.name.startswith("face_"):
                            zf.write(f, f"{bucket}/{case.name}/{f.name}")
                            counts["clips"] += int(f.suffix.lower() in (".mp4", ".avi"))
            for name, data in (extra_files or {}).items():
                zf.writestr(name, data)
        return counts

    def cleanup(self) -> Dict[str, int]:
        """Delete raw alert media older than max_age_days or exceeding max_bytes. Never touches feedback/."""
        now = time.time()
        cutoff = now - self.max_age_days * 86400.0
        media_exts = {".jpg", ".jpeg", ".png", ".mp4", ".avi"}
        files: List[tuple[float, int, Path]] = []
        removed = 0
        freed = 0

        for p in self.alerts_dir.iterdir():
            if not p.is_file() or p.suffix.lower() not in media_exts:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_mtime < cutoff:
                try:
                    p.unlink()
                    removed += 1
                    freed += st.st_size
                except OSError:
                    pass
            else:
                files.append((st.st_mtime, st.st_size, p))

        total_size = sum(sz for _, sz, _ in files)
        if total_size > self.max_bytes:
            files.sort(key=lambda x: x[0])  # oldest first
            for _, sz, p in files:
                if total_size <= self.max_bytes:
                    break
                try:
                    p.unlink()
                    total_size -= sz
                    removed += 1
                    freed += sz
                except OSError:
                    pass

        if removed:
            with self._lock, closing(self._connect()) as conn:
                with conn:
                    conn.execute("DELETE FROM alerts WHERE created_ts < ?", (cutoff,))
        return {"removed_files": removed, "freed_mb": round(freed / (1024 * 1024), 2)}
