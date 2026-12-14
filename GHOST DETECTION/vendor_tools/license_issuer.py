"""Ghost Detection Pro — VENDOR-ONLY license issuing tool.

This tool runs only on the vendor's (your) own computer. It is NOT part of the customer
installer, and the private signing key it uses must never be committed, shared or shipped.

Commands (run from the "GHOST DETECTION" folder):
  python vendor_tools/license_issuer.py keygen
      Creates a new Ed25519 key pair. The private key is saved outside the repository
      (default: %USERPROFILE%\\.ghost_vendor\\license_signing_key.hex) and the public key is
      printed: paste it into LICENSE_PUBLIC_KEY_HEX in ai_engine/license_manager.py.

  python vendor_tools/license_issuer.py issue --customer "Yilmaz Market" --store "Kadikoy" \
      --tier PRO [--days 365] [--cameras 8] [--hwid GHOST-XXXX-XXXX-XXXX] [--notes "..."]
      Signs a license key, records it in the local ledger and prints the WhatsApp handover text.

  python vendor_tools/license_issuer.py list
  python vendor_tools/license_issuer.py revoke <LICENSE_ID>
      Marks a license as revoked in the ledger. Offline keys keep working on customer PCs
      until the ID is added to REVOKED_LICENSE_IDS in license_manager.py and a new release ships.

Private key location can be overridden with the GHOST_LICENSE_PRIVATE_KEY_FILE environment
variable. Back up the private key file safely: if it is lost, no new keys can be issued for
installed customers; if it leaks, anyone can issue keys and you must rotate the key pair.
"""

from __future__ import annotations

import argparse
import os
import secrets
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_AI_ENGINE = Path(__file__).resolve().parent.parent / "ai_engine"
sys.path.insert(0, str(_AI_ENGINE))

import ed25519_pure  # noqa: E402
from license_manager import (  # noqa: E402
    LICENSE_PUBLIC_KEY_HEX,
    LICENSE_TIERS,
    LIFETIME_EXPIRY_YMD,
    build_customer_handover_text,
    encode_signature,
    license_payload,
)


def _vendor_dir() -> Path:
    return Path(os.environ.get("USERPROFILE") or Path.home()) / ".ghost_vendor"


def private_key_path() -> Path:
    override = os.environ.get("GHOST_LICENSE_PRIVATE_KEY_FILE", "").strip()
    return Path(override) if override else _vendor_dir() / "license_signing_key.hex"


def load_private_key(path: Optional[Path] = None) -> bytes:
    p = path or private_key_path()
    if not p.is_file():
        raise SystemExit(f"Özel anahtar bulunamadı: {p}\nÖnce 'keygen' komutunu çalıştırın veya yedeğinizi bu konuma koyun.")
    key = bytes.fromhex(p.read_text(encoding="ascii").strip())
    if len(key) != 32:
        raise SystemExit(f"Özel anahtar dosyası bozuk: {p}")
    return key


def generate_signed_license_key(
    private_key: bytes,
    tier: str = "PRO",
    days: int = 365,
    max_cameras: Optional[int] = None,
    hwid_bind: str = "",
) -> Dict[str, Any]:
    t = str(tier or "PRO").strip().upper()
    if t not in LICENSE_TIERS:
        raise ValueError(f"Geçersiz paket: {tier}")
    meta = LICENSE_TIERS[t]
    cams = max(1, min(99, int(max_cameras if max_cameras is not None else meta["default_cameras"])))
    if t == "LFT":
        expiry_ymd = LIFETIME_EXPIRY_YMD
    else:
        valid_days = max(1, min(36500, int(days or meta["default_days"])))
        expiry_ymd = (datetime.now(timezone.utc) + timedelta(days=valid_days)).strftime("%Y%m%d")
    lic_id = secrets.token_hex(3).upper()
    bind = "".join(str(hwid_bind or "").split()).upper()
    sig = ed25519_pure.sign(private_key, license_payload(t, expiry_ymd, cams, lic_id, bind))
    key = f"GP2-{t}-{expiry_ymd}-{cams:02d}C-{lic_id}-{encode_signature(sig)}"
    return {
        "license_id": lic_id,
        "license_key": key,
        "tier": t,
        "edition": meta["label"],
        "max_cameras": cams,
        "expires_ymd": expiry_ymd,
        "hwid_bound": bind,
    }


class LicenseLedger:
    """Vendor-side SQLite record of issued keys (who got which key, revoked or not)."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else _vendor_dir() / "issued_licenses.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS issued_licenses (
                    license_id TEXT PRIMARY KEY,
                    license_key TEXT NOT NULL UNIQUE,
                    customer_name TEXT NOT NULL,
                    store_name TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    edition TEXT NOT NULL,
                    max_cameras INTEGER NOT NULL,
                    expires_ymd TEXT NOT NULL,
                    hwid_bound TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    notes TEXT NOT NULL DEFAULT '',
                    created_utc TEXT NOT NULL
                )
                """
            )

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

    def issue_license(
        self,
        private_key: bytes,
        customer_name: str,
        store_name: str,
        tier: str = "PRO",
        days: int = 365,
        max_cameras: Optional[int] = None,
        hwid_bind: str = "",
        notes: str = "",
    ) -> Dict[str, Any]:
        gen = generate_signed_license_key(private_key, tier=tier, days=days, max_cameras=max_cameras, hwid_bind=hwid_bind)
        rec = {
            **gen,
            "customer_name": (customer_name or "Müşteri").strip()[:80],
            "store_name": (store_name or "Mağaza 1").strip()[:80],
            "status": "active",
            "notes": (notes or "").strip()[:240],
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO issued_licenses(license_id, license_key, customer_name, store_name, tier, edition, "
                "max_cameras, expires_ymd, hwid_bound, status, notes, created_utc) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)",
                (
                    rec["license_id"], rec["license_key"], rec["customer_name"], rec["store_name"], rec["tier"],
                    rec["edition"], rec["max_cameras"], rec["expires_ymd"], rec["hwid_bound"], rec["notes"],
                    rec["created_utc"],
                ),
            )
        rec["handover_text"] = build_customer_handover_text(rec)
        return rec

    def list_licenses(self, limit: int = 500) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM issued_licenses ORDER BY created_utc DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    def revoke_license(self, license_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE issued_licenses SET status = 'revoked' WHERE license_id = ?",
                (str(license_id or "").strip().upper(),),
            )
            return cur.rowcount > 0


def _cmd_keygen(args: argparse.Namespace) -> None:
    path = private_key_path()
    if path.exists() and not args.force:
        raise SystemExit(f"Zaten bir özel anahtar var: {path}\nÜzerine yazmak (eski anahtarlar geçersiz olur) için --force kullanın.")
    secret = secrets.token_bytes(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(secret.hex(), encoding="ascii")
    pub = ed25519_pure.public_key_from_secret(secret).hex()
    print(f"Özel anahtar kaydedildi (GİZLİ — yedekleyin, paylaşmayın): {path}")
    print("Bu açık anahtarı ai_engine/license_manager.py içindeki LICENSE_PUBLIC_KEY_HEX alanına yazın:")
    print(pub)


def _cmd_issue(args: argparse.Namespace) -> None:
    key = load_private_key()
    pub = ed25519_pure.public_key_from_secret(key).hex()
    if pub != LICENSE_PUBLIC_KEY_HEX:
        raise SystemExit(
            "Özel anahtar, license_manager.py içindeki LICENSE_PUBLIC_KEY_HEX ile eşleşmiyor.\n"
            "Bu anahtarla üretilen lisanslar müşteride doğrulanmaz."
        )
    rec = LicenseLedger().issue_license(
        key,
        customer_name=args.customer,
        store_name=args.store,
        tier=args.tier,
        days=args.days,
        max_cameras=args.cameras,
        hwid_bind=args.hwid,
        notes=args.notes,
    )
    print(rec["handover_text"])


def _cmd_list(_: argparse.Namespace) -> None:
    for r in LicenseLedger().list_licenses():
        print(f"{r['license_id']}  {r['status']:<8} {r['tier']}  {r['expires_ymd']}  {r['max_cameras']:>2} kam  {r['customer_name']} — {r['store_name']}")


def _cmd_revoke(args: argparse.Namespace) -> None:
    ok = LicenseLedger().revoke_license(args.license_id)
    print("İptal edildi." if ok else "Bu kimlikte lisans bulunamadı.")
    if ok:
        print(f"Müşteri PC'lerinde de geçersiz olması için '{args.license_id.upper()}' kimliğini "
              "license_manager.py içindeki REVOKED_LICENSE_IDS listesine ekleyip yeni sürüm yayınlayın.")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Ghost Detection Pro — satıcı lisans aracı")
    sub = ap.add_subparsers(dest="cmd", required=True)

    kg = sub.add_parser("keygen", help="Yeni imzalama anahtar çifti oluştur")
    kg.add_argument("--force", action="store_true")
    kg.set_defaults(func=_cmd_keygen)

    iss = sub.add_parser("issue", help="Müşteri lisansı üret")
    iss.add_argument("--customer", required=True)
    iss.add_argument("--store", default="Mağaza 1")
    iss.add_argument("--tier", default="PRO", choices=sorted(LICENSE_TIERS))
    iss.add_argument("--days", type=int, default=365)
    iss.add_argument("--cameras", type=int, default=None)
    iss.add_argument("--hwid", default="")
    iss.add_argument("--notes", default="")
    iss.set_defaults(func=_cmd_issue)

    ls = sub.add_parser("list", help="Üretilen lisansları listele")
    ls.set_defaults(func=_cmd_list)

    rv = sub.add_parser("revoke", help="Lisansı defterde iptal et")
    rv.add_argument("license_id")
    rv.set_defaults(func=_cmd_revoke)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
