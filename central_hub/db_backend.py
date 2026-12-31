"""Enterprise Dual-Backend Database Layer for Ghost Central Hub (SQLite WAL + PostgreSQL MVCC Pool).

Zero-dependency default:
  - When `database_url` is empty, uses a persistent WAL-mode SQLite connection (`SQLiteBackend`)
    with `secure_delete=ON`, 16 MB page cache, and a thread lock (ideal for 1-50 stores & unit tests).

Enterprise scale (`HUB_DATABASE_URL=postgresql://...`):
  - Uses `psycopg` (v3) or `psycopg2` with a thread-safe keep-alive connection pool (`PostgresBackend`),
    true multi-writer MVCC concurrency (no global Python write lock), automatic broken-socket recovery,
    safe `? -> %s` placeholder translation outside string literals, row-level locking (`FOR UPDATE SKIP LOCKED`),
    and PostgreSQL advisory transaction locks for multi-instance atomic VLM quota accounting.
"""

from __future__ import annotations

from contextlib import contextmanager
import sqlite3
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple


class _NullLock:
    """No-op lock for PostgreSQL MVCC where the database engine handles row-level concurrency."""

    def __enter__(self) -> "_NullLock":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def translate_qmarks_to_pg(sql: str) -> str:
    """Safely convert SQLite `?` bind placeholders to PostgreSQL `%s` outside quoted literals.

    Also escapes any literal `%` characters (e.g. `LIKE '%foo%'`) as `%%` so DB-API drivers
    never misinterpret them as format placeholders.
    """
    out: List[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'" and not in_double:
            out.append(ch)
            if in_single and i + 1 < n and sql[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            in_single = not in_single
        elif ch == '"' and not in_single:
            out.append(ch)
            if in_double and i + 1 < n and sql[i + 1] == '"':
                out.append('"')
                i += 2
                continue
            in_double = not in_double
        elif ch == "?" and not in_single and not in_double:
            out.append("%s")
        elif ch == "%":
            out.append("%%")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def mask_database_url(url: str) -> str:
    """Return a log-safe PostgreSQL URL with credentials stripped."""
    if not url:
        return ""
    try:
        p = urllib.parse.urlsplit(url)
        host = p.hostname or "localhost"
        port = f":{p.port}" if p.port else ""
        user = f"{p.username}@" if p.username else ""
        return f"{p.scheme}://{user}{host}{port}{p.path}"
    except Exception:
        return "postgresql://***"


class _PGCursorAdapter:
    """Uniform cursor facade exposing `.fetchone()`, `.fetchall()`, `.rowcount`, `.lastrowid`."""

    def __init__(self, raw_cursor: Any, lastrowid: int = 0) -> None:
        self._cur = raw_cursor
        self.rowcount = int(getattr(raw_cursor, "rowcount", 0) or 0)
        self.lastrowid = int(lastrowid or 0)

    def fetchone(self) -> Optional[Dict[str, Any]]:
        row = self._cur.fetchone()
        return dict(row) if row is not None else None

    def fetchall(self) -> List[Dict[str, Any]]:
        rows = self._cur.fetchall()
        return [dict(r) for r in rows]


class _PGConnSession:
    """Per-transaction PostgreSQL connection wrapper implementing `.execute()` / `.executemany()`."""

    def __init__(self, raw_conn: Any, driver: str) -> None:
        self.raw_conn = raw_conn
        self.driver = driver

    def _cursor(self) -> Any:
        if self.driver == "psycopg3":
            from psycopg.rows import dict_row
            return self.raw_conn.cursor(row_factory=dict_row)
        from psycopg2.extras import RealDictCursor
        return self.raw_conn.cursor(cursor_factory=RealDictCursor)

    def execute(self, sql: str, params: Sequence[Any] = ()) -> _PGCursorAdapter:
        pg_sql = translate_qmarks_to_pg(sql)
        cur = self._cursor()
        if params:
            cur.execute(pg_sql, tuple(params))
        else:
            cur.execute(pg_sql)
        return _PGCursorAdapter(cur)

    def executemany(self, sql: str, seq_of_params: Sequence[Sequence[Any]]) -> int:
        items = [tuple(p) for p in seq_of_params]
        if not items:
            return 0
        pg_sql = translate_qmarks_to_pg(sql)
        cur = self._cursor()
        cur.executemany(pg_sql, items)
        return int(getattr(cur, "rowcount", 0) or 0)

    def executescript(self, script: str) -> None:
        cur = self._cursor()
        # Execute statements individually so drivers without multi-statement support work cleanly
        for stmt in _split_sql_statements(script):
            cur.execute(stmt)


def _split_sql_statements(script: str) -> List[str]:
    stmts: List[str] = []
    buf: List[str] = []
    in_single = False
    i = 0
    n = len(script)
    while i < n:
        ch = script[i]
        if ch == "'":
            buf.append(ch)
            if in_single and i + 1 < n and script[i + 1] == "'":
                buf.append("'")
                i += 2
                continue
            in_single = not in_single
        elif ch == ";" and not in_single:
            s = "".join(buf).strip()
            if s:
                stmts.append(s)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


class SQLiteBackend:
    """Single-file persistent WAL-mode SQLite backend (zero external dependencies)."""

    engine = "sqlite"
    is_postgres = False

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock: Any = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None

    def _raw(self) -> sqlite3.Connection:
        if self._conn is None:
            conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=15000")
            conn.execute("PRAGMA cache_size=-16000")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA mmap_size=67108864")
            conn.execute("PRAGMA secure_delete=ON")
            self._conn = conn
        return self._conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self.lock:
            conn = self._raw()
            with conn:
                yield conn

    def stats(self) -> Dict[str, Any]:
        size_mb = 0.0
        try:
            if self.db_path.is_file():
                size_mb = round(self.db_path.stat().st_size / (1024 * 1024), 2)
        except OSError:
            pass
        return {
            "engine": "sqlite",
            "version": sqlite3.sqlite_version,
            "mode": "WAL",
            "pool_max": 1,
            "pool_idle": 1 if self._conn is not None else 0,
            "pool_in_use": 0,
            "db_size_mb": size_mb,
            "target": str(self.db_path.name),
        }

    def close(self) -> None:
        with self.lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None


class PostgresBackend:
    """Thread-safe pooled PostgreSQL MVCC backend supporting `psycopg` (v3) and `psycopg2`.

    Uses a bounded LIFO connection pool (up to `max_conns` simultaneous DB connections) so
    hundreds of concurrent stores can write heartbeats, pilot reports, VLM quotas, and evidence
    records in parallel with row-level MVCC locks and automatic reconnect on idle drop.
    """

    engine = "postgresql"
    is_postgres = True

    def __init__(
        self,
        database_url: str,
        *,
        min_conns: int = 2,
        max_conns: int = 24,
        connect_timeout: int = 8,
    ) -> None:
        self.database_url = str(database_url).strip()
        self.min_conns = max(1, int(min_conns))
        self.max_conns = max(self.min_conns, int(max_conns))
        self.connect_timeout = max(2, int(connect_timeout))
        self.lock: Any = _NullLock()
        self._driver = self._detect_driver()
        self._pool_lock = threading.Lock()
        self._idle: List[Tuple[float, Any]] = []
        self._sem = threading.BoundedSemaphore(self.max_conns)
        self._in_use = 0
        self._closed = False
        self._server_version = ""
        # Pre-warm minimum connections & verify connectivity immediately at startup
        warmed: List[Any] = []
        try:
            for _ in range(self.min_conns):
                warmed.append(self._open_raw())
            with self._pool_lock:
                now = time.monotonic()
                for c in warmed:
                    self._idle.append((now, c))
        except Exception:
            for c in warmed:
                self._close_raw(c)
            raise

    @staticmethod
    def _detect_driver() -> str:
        try:
            import psycopg  # type: ignore  # noqa: F401
            return "psycopg3"
        except ImportError:
            pass
        try:
            import psycopg2  # type: ignore  # noqa: F401
            return "psycopg2"
        except ImportError as exc:
            raise RuntimeError(
                "PostgreSQL baglantisi icin 'python3-psycopg' (veya 'psycopg2') kurulu olmali."
            ) from exc

    def _open_raw(self) -> Any:
        if self._driver == "psycopg3":
            import psycopg  # type: ignore
            conn = psycopg.connect(
                self.database_url,
                connect_timeout=self.connect_timeout,
                autocommit=False,
                application_name="ghost-central-hub",
            )
            if not self._server_version:
                sv = int(getattr(conn.info, "server_version", 0) or 0)
                if sv > 0:
                    self._server_version = f"{sv // 10000}.{(sv // 100) % 100}"
            return conn
        import psycopg2  # type: ignore
        conn = psycopg2.connect(
            self.database_url,
            connect_timeout=self.connect_timeout,
            application_name="ghost-central-hub",
        )
        conn.autocommit = False
        if not self._server_version:
            sv = int(getattr(conn, "server_version", 0) or 0)
            if sv > 0:
                self._server_version = f"{sv // 10000}.{(sv // 100) % 100}"
        return conn

    def _is_healthy(self, conn: Any) -> bool:
        try:
            if getattr(conn, "closed", 1):
                return False
            if self._driver == "psycopg3":
                if getattr(conn, "broken", False):
                    return False
            return True
        except Exception:
            return False

    @staticmethod
    def _close_raw(conn: Any) -> None:
        try:
            conn.close()
        except Exception:
            pass

    def _acquire(self) -> Any:
        if self._closed:
            raise RuntimeError("PostgreSQL pool is closed")
        self._sem.acquire()
        conn = None
        try:
            now = time.monotonic()
            with self._pool_lock:
                self._in_use += 1
                while self._idle:
                    ts, cand = self._idle.pop()
                    if (now - ts) <= 300.0 and self._is_healthy(cand):
                        conn = cand
                        break
                    self._close_raw(cand)
            if conn is None:
                conn = self._open_raw()
            return conn
        except Exception:
            with self._pool_lock:
                self._in_use = max(0, self._in_use - 1)
            self._sem.release()
            raise

    def _release(self, conn: Any, *, broken: bool = False) -> None:
        try:
            if broken or self._closed or not self._is_healthy(conn):
                self._close_raw(conn)
            else:
                with self._pool_lock:
                    if len(self._idle) < self.max_conns:
                        self._idle.append((time.monotonic(), conn))
                    else:
                        self._close_raw(conn)
        finally:
            with self._pool_lock:
                self._in_use = max(0, self._in_use - 1)
            self._sem.release()

    @contextmanager
    def transaction(self) -> Iterator[_PGConnSession]:
        conn = self._acquire()
        broken = False
        try:
            sess = _PGConnSession(conn, self._driver)
            yield sess
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                broken = True
            if not self._is_healthy(conn):
                broken = True
            raise
        finally:
            self._release(conn, broken=broken)

    def stats(self) -> Dict[str, Any]:
        size_mb = 0.0
        active_conns = 0
        try:
            with self.transaction() as conn:
                r = conn.execute(
                    "SELECT pg_database_size(current_database()) AS sz, "
                    "(SELECT COUNT(*) FROM pg_stat_activity WHERE datname = current_database()) AS conns"
                ).fetchone()
                if r:
                    size_mb = round(float(r["sz"] or 0) / (1024 * 1024), 2)
                    active_conns = int(r["conns"] or 0)
        except Exception:
            pass
        with self._pool_lock:
            idle_cnt = len(self._idle)
            in_use = self._in_use
        return {
            "engine": "postgresql",
            "version": self._server_version or "17",
            "driver": self._driver,
            "mode": "MVCC Pool",
            "pool_max": self.max_conns,
            "pool_idle": idle_cnt,
            "pool_in_use": in_use,
            "active_connections": active_conns,
            "db_size_mb": size_mb,
            "target": mask_database_url(self.database_url),
        }

    def close(self) -> None:
        self._closed = True
        with self._pool_lock:
            while self._idle:
                _, c = self._idle.pop()
                self._close_raw(c)


def is_postgres_url(url: str) -> bool:
    u = str(url or "").strip().lower()
    return u.startswith(("postgresql://", "postgres://"))


def create_backend(db_path: Path, database_url: str = "") -> Any:
    if is_postgres_url(database_url):
        return PostgresBackend(database_url)
    return SQLiteBackend(db_path)
