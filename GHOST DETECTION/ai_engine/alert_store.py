"""Persistent SQLite alert history, the pictures and videos of the alerts, and how long all of it is kept.

Everything goes by itself once there is no reason left to keep it (KVKK art. 4 and 7). `cleanup` is the only place
that decides, and the table is what it decides by:

- pictures and video of an alert nobody has confirmed, and of a false alarm: `retention_hours` (24-168, by default 48)
- of a confirmed incident: `confirmed_days` (by default 180)
- kept on purpose ("Kaniti sakla"): until somebody deletes it
- what is left of an alert then (time, camera, verdict - for the reports): ROW_DAYS
- copies for training a model, made only where the shop has switched that on: ARCHIVE_DAYS, and gone when it is switched
  off. Older versions made such copies without being asked; nothing of them is deleted before OLD_COPIES_DAYS have
  passed since the update, and the panel says so.
- when the disk limit is reached, the oldest of the first kind go earlier; confirmed ones never do.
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
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROW_DAYS = 90.0
ARCHIVE_DAYS = 90.0
OLD_COPIES_DAYS = 30.0
MEDIA_KEYS = ("suspect_image_path", "face_image_path", "full_frame_path", "video_path")
MEDIA_EXTS = {".jpg", ".jpeg", ".png", ".mp4", ".avi"}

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
CREATE TABLE IF NOT EXISTS notes (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class AlertStore:
    def __init__(
        self, alerts_dir: Path, retention_hours: float = 48.0, confirmed_days: float = 180.0, archive: bool = False, max_gb: float = 2.0
    ) -> None:
        """`archive`: the shop wants copies of the alerts it has judged, to train a model with."""
        self.alerts_dir = Path(alerts_dir)
        self.alerts_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.alerts_dir / "alerts.db"
        self.feedback_dir = self.alerts_dir / "feedback"
        self.archive = bool(archive)
        self.keep_for(retention_hours, confirmed_days)
        self.max_bytes = int(max(0.2, float(max_gb)) * (1024 ** 3))
        self._lock = threading.Lock()
        self._init_db()

    def keep_for(self, retention_hours: float, confirmed_days: float) -> None:
        self.retention_hours = max(24.0, min(168.0, float(retention_hours or 48.0)))
        self.confirmed_days = max(7.0, min(365.0, float(confirmed_days or 180.0)))

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA secure_delete=ON")  # what is deleted or replaced is overwritten, not only given up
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
                if "hold" not in cols:  # kept on purpose: never deleted by itself
                    conn.execute("ALTER TABLE alerts ADD COLUMN hold INTEGER DEFAULT 0")

    def save_alert(self, event: Dict[str, Any]) -> None:
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO alerts (
                        id, created_ts, timestamp, camera_name, track_id, confidence, reason,
                        suspect_image_path, face_image_path, full_frame_path, video_path,
                        video_status, video_duration_sec, status, level, alert_type, hold
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        int(bool(event.get("keep_evidence"))),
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
        return self._load("1 = 1", (), limit)

    def load_confirmed(self, limit: int = 200) -> List[Dict[str, Any]]:
        """Confirmed incidents and those kept on purpose, also when a hundred others have come since."""
        return self._load("status = 'caught' OR hold = 1", (), limit)

    def find(self, alert_id: str) -> Optional[Dict[str, Any]]:
        return next(iter(self._load("id = ?", (str(alert_id),), 1)), None)

    def ids(self) -> List[str]:
        with self._lock, closing(self._connect()) as conn:
            return [str(r["id"]) for r in conn.execute("SELECT id FROM alerts").fetchall()]

    def _load(self, which: str, values: Tuple[Any, ...], limit: int) -> List[Dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(f"SELECT * FROM alerts WHERE {which} ORDER BY created_ts DESC LIMIT ?", (*values, int(limit))).fetchall()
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
            item["keep_evidence"] = bool(item.pop("hold", 0))
            out.append(item)
        return out

    def record_feedback(self, alert_id: str, verdict: str) -> Optional[Dict[str, Any]]:
        """verdict: 'confirmed' | 'caught' | 'false_alarm' | 'keep_evidence' (confirmed, and kept until somebody deletes it)"""
        v = verdict.strip().lower()
        hold = v == "keep_evidence"
        if hold or v in ("confirmed", "caught", "true", "hirsizlik", "real"):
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
                hold = hold or (status == "caught" and bool(row["hold"]))
                conn.execute(
                    "UPDATE alerts SET status = ?, feedback_user = ?, feedback_utc = ?, hold = ? WHERE id = ?",
                    (status, fb_user, fb_utc, int(hold), str(alert_id)),
                )
                info = dict(row)
                info["status"] = status
                info["feedback_user"] = fb_user
                info["feedback_utc"] = fb_utc
                info["hold"] = int(hold)

        done = {"id": alert_id, "status": status, "bucket": bucket, "hold": hold, "feedback_user": fb_user, "feedback_utc": fb_utc}
        if not self.archive:
            return {**done, "archived_dir": "", "files": []}
        for other in ("confirmed", "false_alarm"):  # judged differently before
            if other != bucket:
                shutil.rmtree(self.feedback_dir / other / str(alert_id), ignore_errors=True)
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
        return {**done, "archived_dir": str(dest.resolve()), "files": copied}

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

    def _own(self, path: Any) -> Optional[Path]:
        """`path` if it lies in the folder of the alerts: nothing else may ever be deleted from here."""
        text = str(path or "").strip()
        if not text:
            return None
        try:
            p = Path(text).resolve()
            return p if p.is_relative_to(self.alerts_dir.resolve()) else None
        except (OSError, ValueError):
            return None

    @staticmethod
    def _alert_of(name: str) -> str:
        """clip_20261228_141500_ab12cd34.mp4 -> ab12cd34"""
        return Path(name).stem.rsplit("_", 1)[-1]

    def _copies(self, alert_id: str) -> Iterable[Path]:
        """What was put aside of an alert for training (`hard_negatives`: by versions before 2.5)."""
        for bucket in ("confirmed", "false_alarm"):
            folder = self.feedback_dir / bucket / alert_id
            if folder.is_dir():
                yield folder
        for folder, name in (("active_learning/labeled", f"*/{alert_id}.*"), ("hard_negatives", f"*/{alert_id}_*")):
            if (self.alerts_dir / folder).is_dir():
                yield from (self.alerts_dir / folder).glob(name)

    def delete_alert(self, alert_id: str) -> Optional[Dict[str, Any]]:
        """Removes an alert and everything recorded of it; the row it had, or None if there was none.

        Raises OSError if a file cannot be deleted (a video that is being watched): the row stays then, to try again."""
        aid = str(alert_id or "").strip()
        if not aid or not aid.replace("-", "").replace("_", "").isalnum():
            return None
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM alerts WHERE id = ?", (aid,)).fetchone()
        if row is None:
            return None
        files = {p for p in (self._own(row[key]) for key in MEDIA_KEYS) if p is not None}
        files.update(p for p in self.alerts_dir.iterdir() if p.is_file() and p.suffix.lower() in MEDIA_EXTS and self._alert_of(p.name) == aid)
        for p in files:
            p.unlink(missing_ok=True)
        for copy in list(self._copies(aid)):
            if copy.is_dir():
                shutil.rmtree(copy)
            else:
                copy.unlink(missing_ok=True)
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute("DELETE FROM alerts WHERE id = ?", (aid,))
        return dict(row)

    def held(self) -> Dict[str, Any]:
        """What is kept on purpose: how many alerts, and since when the oldest."""
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS n, MIN(created_ts) AS oldest FROM alerts WHERE hold = 1").fetchone()
        days = (time.time() - float(row["oldest"])) / 86400.0 if row["n"] else 0.0
        return {"count": int(row["n"]), "oldest_days": max(0, int(days))}

    def cleanup(self, now: Optional[float] = None) -> Dict[str, Any]:
        """Deletes what has been kept long enough (see above). `expired`: alerts whose pictures are gone now, `forgotten`:
        alerts of which nothing is left."""
        now = time.time() if now is None else float(now)
        with self._lock, closing(self._connect()) as conn:
            rows = {
                str(r["id"]): r
                for r in conn.execute("SELECT id, created_ts, status, hold, " + ", ".join(MEDIA_KEYS) + " FROM alerts").fetchall()
            }
        routine, confirmed = self.retention_hours * 3600.0, self.confirmed_days * 86400.0

        def limit(row: Any) -> float:
            """Seconds the pictures of an alert are kept."""
            if row["hold"]:
                return float("inf")
            return confirmed if str(row["status"]) in ("caught", "confirmed") else routine

        removed, freed, first_to_go = 0, 0, []
        left: Dict[str, int] = {}
        total = 0
        for p in self.alerts_dir.iterdir():
            if not p.is_file() or p.suffix.lower() not in MEDIA_EXTS:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            aid = self._alert_of(p.name)
            row = rows.get(aid)
            since, may = (float(row["created_ts"]), limit(row)) if row is not None else (st.st_mtime, routine)
            if now - since > may and self._remove(p):
                removed, freed = removed + 1, freed + st.st_size
                continue
            total += st.st_size
            left[aid] = left.get(aid, 0) + 1
            if may <= routine:
                first_to_go.append((since, st.st_size, p, aid))
        for since, size, p, aid in sorted(first_to_go, key=lambda f: f[0]):
            if total <= self.max_bytes:
                break
            if now - since > 60.0 and self._remove(p):  # one that is being recorded is not finished
                total, removed, freed = total - size, removed + 1, freed + size
                left[aid] -= 1

        expired = [aid for aid, r in rows.items() if not left.get(aid) and now - float(r["created_ts"]) > 120.0 and any(r[k] for k in MEDIA_KEYS)]
        forgotten = [aid for aid, r in rows.items() if not left.get(aid) and not r["hold"] and now - float(r["created_ts"]) > ROW_DAYS * 86400.0]
        if expired or forgotten:
            with self._lock, closing(self._connect()) as conn:
                with conn:
                    none = ", ".join(f"{k} = ''" for k in MEDIA_KEYS)
                    conn.executemany(f"UPDATE alerts SET video_status = 'expired', {none} WHERE id = ?", [(aid,) for aid in expired])
                    conn.executemany("DELETE FROM alerts WHERE id = ?", [(aid,) for aid in forgotten])
        removed += self._clean_archive(now)
        return {"removed_files": removed, "freed_mb": round(freed / (1024 * 1024), 2), "expired": expired, "forgotten": forgotten}

    @staticmethod
    def _remove(p: Path) -> bool:
        try:
            p.unlink()
            return True
        except OSError:  # being watched or sent: the next time
            return False

    def _archive_files(self) -> List[Path]:
        roots = (self.feedback_dir, self.alerts_dir / "active_learning", self.alerts_dir / "hard_negatives")
        return [p for root in roots if root.is_dir() for p in root.rglob("*") if p.is_file()]

    def _archive_since(self, now: Optional[float] = None) -> Optional[float]:
        """When this version first looked after the copies; `now`: note it, if that is the first time."""
        with self._lock, closing(self._connect()) as conn:
            with conn:
                if now is not None:
                    conn.execute("INSERT OR IGNORE INTO notes (key, value) VALUES ('copies_since', ?)", (str(now),))
                row = conn.execute("SELECT value FROM notes WHERE key = 'copies_since'").fetchone()
        return float(row["value"]) if row is not None else None

    def archive_state(self) -> Dict[str, Any]:
        """For the panel: how many copies for training there are, and when they go if nobody wants them."""
        files = self._archive_files()
        size = 0
        for p in files:
            try:
                size += p.stat().st_size
            except OSError:
                continue
        since = self._archive_since()
        goes = None if self.archive or not files else (since or time.time()) + OLD_COPIES_DAYS * 86400.0
        return {
            "enabled": self.archive,
            "clips": sum(1 for p in files if p.suffix.lower() in (".mp4", ".avi")),
            "mb": round(size / (1024 * 1024), 1),
            "deleted_on": time.strftime("%d.%m.%Y", time.localtime(max(goes, time.time()))) if goes else "",
        }

    def delete_archive(self) -> int:
        """All copies for training, now."""
        return self._delete_archived(float("inf"))

    def _clean_archive(self, now: float) -> int:
        if not self._archive_files() or now - (self._archive_since(now) or now) < OLD_COPIES_DAYS * 86400.0:
            return 0
        return self._delete_archived(now - ARCHIVE_DAYS * 86400.0 if self.archive else float("inf"))

    def _delete_archived(self, before: float) -> int:
        removed = 0
        for p in self._archive_files():
            try:
                if p.stat().st_mtime < before:
                    p.unlink()
                    removed += 1
            except OSError:
                continue
        for root in (self.feedback_dir, self.alerts_dir / "active_learning", self.alerts_dir / "hard_negatives"):
            for folder in sorted((d for d in root.rglob("*") if d.is_dir()), key=lambda d: len(d.parts), reverse=True) if root.is_dir() else ():
                try:
                    folder.rmdir()  # only an empty one goes
                except OSError:
                    continue
        return removed
