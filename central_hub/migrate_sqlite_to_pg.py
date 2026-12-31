"""Zero-Loss SQLite -> PostgreSQL Migration & Cryptographic Integrity Verifier for Ghost Central Hub.

Usage:
  python3 migrate_sqlite_to_pg.py --sqlite /opt/ghost-hub/data/hub.db --postgres postgresql://ghosthub:PASS@127.0.0.1:5432/ghosthub

Guarantees:
  - Idempotent upsert across all 7 Central Hub tables (`stores`, `licenses`, `vlm_usage`,
    `audit_log`, `evidence_clips`, `store_commands`, `hub_settings`).
  - Preserves existing AES-256-GCM ciphertext columns verbatim (re-encrypts any legacy plaintext).
  - Advances PostgreSQL `BIGSERIAL` sequences (`audit_log_id_seq`, `store_commands_id_seq`) so
    future inserts never collide with migrated IDs.
  - Verifies 100% row-for-row cryptographic equality after migration by decrypting every private
    field from BOTH SQLite and PostgreSQL using `Vault`. Exits non-zero if anything mismatches!
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from hub_db import PRIVATE, SEALED, HubDatabase
from hub_vault import TEXT_MARK, Vault, read_settings

TABLES_ORDER: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("hub_settings", ("key",)),
    ("stores", ("store_id",)),
    ("licenses", ("license_id",)),
    ("vlm_usage", ("day_utc", "subject")),
    ("evidence_clips", ("clip_id",)),
    ("audit_log", ("id",)),
    ("store_commands", ("id",)),
)


def _load_data_key(sqlite_path: Path) -> str:
    key = os.environ.get("HUB_DATA_KEY", "").strip()
    if key:
        return key
    cred_path = Path("/opt/ghost-hub/ayar.cred")
    if cred_path.is_file():
        try:
            raw = subprocess.check_output(
                ["systemd-creds", "decrypt", "--name=ghost-hub-ayar", str(cred_path), "-"],
                timeout=8,
            ).decode("utf-8", "ignore")
            key = read_settings(raw).get("HUB_DATA_KEY", "").strip()
            if key:
                return key
        except Exception:
            pass
    for cand in (sqlite_path.resolve().parent.with_name("hub_data.key"), Path("/opt/ghost-hub/.env")):
        if cand.is_file():
            txt = cand.read_text(encoding="utf-8", errors="ignore").strip()
            if cand.name == ".env":
                key = read_settings(txt).get("HUB_DATA_KEY", "").strip()
            else:
                key = txt
            if key:
                return key
    raise RuntimeError("HUB_DATA_KEY bulunamadi (env, ayar.cred veya hub_data.key gerekli).")


def migrate_sqlite_to_postgres(
    sqlite_path: str | Path,
    postgres_url: str,
    vault: Vault,
    *,
    verify: bool = True,
) -> Dict[str, Any]:
    src_path = Path(sqlite_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"SQLite dosyasi bulunamadi: {src_path}")

    # Ensure destination PostgreSQL schema & indexes exist via HubDatabase
    pg_db = HubDatabase(src_path, vault, database_url=postgres_url)
    src_conn = sqlite3.connect(f"{src_path.resolve().as_uri()}?mode=ro", uri=True, timeout=20.0)
    src_conn.row_factory = sqlite3.Row
    migrated: Dict[str, int] = {}

    try:
        with pg_db._connect() as pg_conn:
            for table, pk_cols in TABLES_ORDER:
                src_info = src_conn.execute(f"PRAGMA table_info({table})").fetchall()
                if not src_info:
                    migrated[table] = 0
                    continue
                src_cols = [str(r["name"]) for r in src_info]
                rows = src_conn.execute(f"SELECT {', '.join(src_cols)} FROM {table}").fetchall()
                if not rows:
                    migrated[table] = 0
                    continue

                placeholders = ", ".join(["?"] * len(src_cols))
                pk_clause = ", ".join(pk_cols)
                update_cols = [c for c in src_cols if c not in pk_cols]
                if update_cols:
                    set_clause = ", ".join(f"{c} = excluded.{c}" for c in update_cols)
                    sql = (
                        f"INSERT INTO {table} ({', '.join(src_cols)}) VALUES ({placeholders}) "
                        f"ON CONFLICT({pk_clause}) DO UPDATE SET {set_clause}"
                    )
                else:
                    sql = f"INSERT INTO {table} ({', '.join(src_cols)}) VALUES ({placeholders}) ON CONFLICT({pk_clause}) DO NOTHING"

                private_cols = set(PRIVATE.get(table, ()))
                batch: List[Tuple[Any, ...]] = []
                for r in rows:
                    vals: List[Any] = []
                    for c in src_cols:
                        v = r[c]
                        if c in private_cols and isinstance(v, str) and v and not v.startswith(TEXT_MARK):
                            v = vault.seal_text(v, c)
                        vals.append(v)
                    batch.append(tuple(vals))
                pg_conn.executemany(sql, batch)
                migrated[table] = len(batch)

            # Synchronize PostgreSQL BIGSERIAL sequences to MAX(id)
            for seq_tbl in ("audit_log", "store_commands"):
                pg_conn.execute(
                    f"SELECT setval(pg_get_serial_sequence('{seq_tbl}', 'id'), "
                    f"COALESCE((SELECT MAX(id) FROM {seq_tbl}), 1), "
                    f"(SELECT COUNT(*) > 0 FROM {seq_tbl}))"
                )

        verified = True
        if verify:
            verified = verify_migration(src_conn, pg_db, vault)
            if not verified:
                raise RuntimeError("Kriptografik goc dogrulamasi basarisiz oldu!")
        return {"ok": True, "migrated_rows": migrated, "total_rows": sum(migrated.values()), "verified": verified}
    finally:
        src_conn.close()
        pg_db.close()


def verify_migration(src_conn: sqlite3.Connection, pg_db: HubDatabase, vault: Vault) -> bool:
    """Assert every single row & decrypted private column in SQLite exists identically in PostgreSQL."""
    with pg_db._connect() as pg_conn:
        for table, pk_cols in TABLES_ORDER:
            src_info = src_conn.execute(f"PRAGMA table_info({table})").fetchall()
            if not src_info:
                continue
            cols = [str(r["name"]) for r in src_info]
            src_rows = src_conn.execute(f"SELECT {', '.join(cols)} FROM {table}").fetchall()
            pg_rows = pg_conn.execute(f"SELECT {', '.join(cols)} FROM {table}").fetchall()

            def _normalize(rows_in: Any) -> Dict[Tuple[Any, ...], Dict[str, Any]]:
                out: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
                for r in rows_in:
                    d = dict(r) if isinstance(r, dict) else {k: r[k] for k in cols}
                    key = tuple(d[pk] for pk in pk_cols)
                    norm: Dict[str, Any] = {}
                    for c in cols:
                        val = d[c]
                        if c in SEALED and isinstance(val, str):
                            val = vault.open_text(val, c)
                        elif isinstance(val, float):
                            val = round(val, 4)
                        norm[c] = val
                    out[key] = norm
                return out

            src_map = _normalize(src_rows)
            pg_map = _normalize(pg_rows)
            for k, expected in src_map.items():
                got = pg_map.get(k)
                if got != expected:
                    print(f"MISMATCH {table} pk={k}: expected={expected} got={got}", file=sys.stderr)
                    return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Migrate Ghost Central Hub SQLite DB -> PostgreSQL with AES-256-GCM verification")
    ap.add_argument("--sqlite", default=os.environ.get("HUB_DB_PATH", "/opt/ghost-hub/data/hub.db"))
    ap.add_argument("--postgres", default=os.environ.get("HUB_DATABASE_URL", "") or os.environ.get("DATABASE_URL", ""))
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    if not args.postgres:
        print("Hata: --postgres veya HUB_DATABASE_URL belirtilmeli.", file=sys.stderr)
        return 2
    vault = Vault(_load_data_key(Path(args.sqlite)))
    res = migrate_sqlite_to_postgres(args.sqlite, args.postgres, vault, verify=not args.no_verify)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
