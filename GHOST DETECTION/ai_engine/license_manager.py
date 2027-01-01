"""Cryptographically Signed Offline Customer License Key Generator & Ledger.

Format of issued customer license keys:
  GP-<TIER>-<YYYYMMDD>-<NN>C-<ID6>-<SIG103>
  SIG = base32 Ed25519 signature by the vendor private key (see `vendor_signing.py`).

Features:
  - 100% offline verification on any customer store PC (Ed25519 public-key signature + expiry check
    + optional HWID binding). Only the vendor machine holding the private key can issue keys.
  - SQLite issued-license ledger inside `%ProgramData%\\Ghost Detection\\config\\licenses.db` so the
    vendor/admin can issue, inspect, copy handover instructions, or revoke customer licenses cleanly.
  - 14-day `TRIAL`/`DEMO` activation. Unsigned legacy keys are no longer accepted.
"""

from __future__ import annotations

import base64
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import re
import secrets
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import vendor_signing

LICENSE_TIERS: Dict[str, Dict[str, Any]] = {
    "TRL": {"label": "14 Günlük Mağaza Deneme", "default_cameras": 2, "default_days": 14},
    "STD": {"label": "Ghost Detection Standart", "default_cameras": 4, "default_days": 365},
    "PRO": {"label": "Ghost Detection Pro", "default_cameras": 8, "default_days": 365},
    "ENT": {"label": "Ghost Detection Kurumsal (Çoklu Mağaza)", "default_cameras": 64, "default_days": 365},
    "LFT": {"label": "Ghost Detection Pro — Ömür Boyu", "default_cameras": 16, "default_days": 36500},
}

_SIGNED_KEY_RE = re.compile(
    r"^GP-(TRL|STD|PRO|ENT|LFT)-(\d{8})-(\d{2})C-([A-Z0-9]{6})-([A-Z2-7]{100,110})$"
)
# GP2 Ed25519 keys issued by the Vercel iyzico/Stripe checkout webhook (docs/api/_lib/license.js)
_GP2_KEY_RE = re.compile(
    r"^GP2-(TRL|STD|PRO|ENT|LFT)-(\d{8})-(\d{2})C-([A-F0-9]{6})-([A-Z2-7]{100,110})$"
)
GP2_BILLING_PUBLIC_KEY_HEX = "4844d71485782ee3c0eb02edfb9ae5301ec8c624894dd185481d079c167f40b9"
REVOKED_REFUSAL = "Satıcınız bu lisansı iptal etti. Başka bir anahtar girin ya da satıcınızla görüşün."


def _license_payload(tier: str, expiry_ymd: str, max_cams: int, lic_id: str, hwid_bind: str = "") -> bytes:
    return f"GPLIC1|{tier}|{expiry_ymd}|{max_cams:02d}|{lic_id}|{(hwid_bind or '*').upper()}".encode("utf-8")


def _gp2_payload(tier: str, expiry_ymd: str, max_cams: int, lic_id: str, hwid_bind: str = "") -> bytes:
    bind = re.sub(r"\s+", "", str(hwid_bind or "")).upper() or "*"
    return f"GP2|{tier}|{expiry_ymd}|{int(max_cams):02d}|{lic_id}|{bind}".encode("utf-8")


def _verify_sig(sig_b32: str, tier: str, expiry_ymd: str, max_cams: int, lic_id: str, hwid_bind: str = "") -> bool:
    try:
        sig = vendor_signing.b32decode(sig_b32)
    except ValueError:
        return False
    return vendor_signing.verify_bytes(_license_payload(tier, expiry_ymd, max_cams, lic_id, hwid_bind), sig)


def _signed_by_seller(message: bytes, sig: bytes) -> bool:
    """With the vendor's own key or with the one of the website, which gives out the licences that are bought there."""
    if vendor_signing.verify_bytes(message, sig):
        return True
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(GP2_BILLING_PUBLIC_KEY_HEX))
        pub.verify(sig, message)
        return True
    except (InvalidSignature, ValueError):
        return False


def _verify_gp2_sig(sig_b32: str, tier: str, expiry_ymd: str, max_cams: int, lic_id: str, hwid_bind: str = "") -> bool:
    try:
        sig = vendor_signing.b32decode(sig_b32)
    except ValueError:
        return False
    return _signed_by_seller(_gp2_payload(tier, expiry_ymd, max_cams, lic_id, hwid_bind), sig)


def licence_answer(answer: Dict[str, Any], license_id: str, hwid: str, question: str) -> str:
    """What the seller's website says of a licence: "active", "revoked" or "renewed". Empty unless the seller has signed it for
    this licence, this computer and this question (a random number): a network can answer anything, and the name of a website
    can pass to somebody else. The other side is `signAnswer` in docs/api/_lib/license.js."""
    status = str(answer.get("status") or "")
    try:
        sig = base64.b64decode(str(answer.get("signature") or ""))
    except ValueError:
        return ""
    return status if _signed_by_seller(f"GHOST-LICENCE-1|{status}|{license_id}|{hwid}|{question}".encode("utf-8"), sig) else ""


def generate_signed_license_key(
    tier: str = "PRO",
    days: int = 365,
    max_cameras: Optional[int] = None,
    hwid_bind: str = "",
) -> Dict[str, Any]:
    """Generate an offline-verifiable cryptographically signed customer license key."""
    t = str(tier or "PRO").strip().upper()
    if t not in LICENSE_TIERS:
        t = "PRO"
    meta = LICENSE_TIERS[t]
    cams = int(max_cameras if max_cameras is not None else meta["default_cameras"])
    cams = max(1, min(99, cams))
    if t == "LFT":
        expiry_ymd = "20991231"
    else:
        valid_days = max(1, min(36500, int(days or meta["default_days"])))
        exp_dt = datetime.now(timezone.utc) + timedelta(days=valid_days)
        expiry_ymd = exp_dt.strftime("%Y%m%d")

    lic_id = secrets.token_hex(3).upper()
    bind = re.sub(r"\s+", "", str(hwid_bind or "")).upper()
    sig = vendor_signing.b32encode(vendor_signing.sign_bytes(_license_payload(t, expiry_ymd, cams, lic_id, bind)))
    key = f"GP-{t}-{expiry_ymd}-{cams:02d}C-{lic_id}-{sig}"
    return {
        "license_id": lic_id,
        "license_key": key,
        "tier": t,
        "edition": meta["label"],
        "max_cameras": cams,
        "expires_ymd": expiry_ymd,
        "hwid_bound": bind,
    }


def verify_signed_license_key(key: str, hwid: str = "") -> Dict[str, Any]:
    """Verify signed GP-TIER-YYYYMMDD-NNC-ID-SIG key offline (plus DEMO/TRIAL & legacy keys)."""
    cleaned = re.sub(r"\s+", "", str(key or "")).upper()
    now_utc = datetime.now(timezone.utc)
    now_str = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    if not cleaned or cleaned in ("TRIAL", "DENEME", "DEMO"):
        return {
            "ok": True,
            "signed": False,
            "tier": "TRL",
            "edition": "14 Günlük Mağaza Deneme Lisansı",
            "max_cameras": 2,
            "expires_ymd": (now_utc + timedelta(days=14)).strftime("%Y%m%d"),
            "key_masked": "TRIAL-14D",
            "hwid": hwid,
            "activated_utc": now_str,
        }

    m = _SIGNED_KEY_RE.match(cleaned)
    m2 = None if m else _GP2_KEY_RE.match(cleaned)
    if m or m2:
        tier, expiry_ymd, cams_s, lic_id, got_sig = (m or m2).groups()
        cams = int(cams_s)
        verifier = _verify_sig if m else _verify_gp2_sig
        # Check unbound signature first, then HWID-bound signature
        unbound_ok = verifier(got_sig, tier, expiry_ymd, cams, lic_id, "")
        bound_ok = bool(hwid) and not unbound_ok and verifier(got_sig, tier, expiry_ymd, cams, lic_id, hwid)
        if not (unbound_ok or bound_ok):
            return {
                "ok": False,
                "error": "Lisans anahtarı imzası doğrulanamadı (yanlış anahtar veya farklı cihaza kilitli).",
            }
        try:
            exp_dt = datetime.strptime(expiry_ymd, "%Y%m%d").replace(tzinfo=timezone.utc)
        except ValueError:
            return {"ok": False, "error": "Lisans son kullanma tarihi geçersiz."}
        if exp_dt.date() < now_utc.date():
            return {
                "ok": False,
                "error": f"Lisans süresi dolmuş (Son tarih: {expiry_ymd[:4]}-{expiry_ymd[4:6]}-{expiry_ymd[6:8]}).",
            }
        meta = LICENSE_TIERS[tier]
        return {
            "ok": True,
            "signed": True,
            "license_id": lic_id,
            "tier": tier,
            "edition": f"{meta['label']} ({cams} Kamera)",
            "max_cameras": cams,
            "expires_ymd": expiry_ymd,
            "hwid_locked": bound_ok,
            "key_masked": f"{cleaned[:10]}••••{cleaned[-6:]}",
            "hwid": hwid,
            "activated_utc": now_str,
        }

    # Unsigned "legacy" keys used to be accepted as a lifetime PRO license -> rejected now.
    return {"ok": False, "error": "Lisans anahtarı geçersiz. Satıcıdan imzalı (GP-PRO-...) bir anahtar isteyin."}


def revocation(cfg: Dict[str, Any], license_id: str = "") -> str:
    """Whether the seller has revoked this licence, for example after a refund: "" no, "soon" the answer was so once, "closed" it
    was so again a day later (`ask_about_licence` in routers/billing_router.py). Another licence is not touched by it."""
    number = license_id or str(cfg.get("license_id") or "")
    if not number or cfg.get("license_revoked_id") != number:
        return ""
    return "closed" if cfg.get("license_revoked") else "soon"


def evaluate_license_state(cfg: Dict[str, Any], today: Optional[datetime] = None) -> Dict[str, Any]:
    """Runtime license check from the activated config (revoked by the seller, expiry, camera limit)."""
    now = today or datetime.now(timezone.utc)
    exp = str(cfg.get("license_expires_ymd") or "")
    edition = str(cfg.get("license_edition") or "")
    base = {
        "edition": edition,
        "tier": str(cfg.get("license_tier") or ""),
        "max_cameras": int(cfg.get("license_max_cameras") or 0),
        "expires_ymd": exp,
        "revoked": revocation(cfg),
    }
    if base["revoked"] == "closed":
        return {**base, "active": False, "reason": "revoked", "days_left": 0}
    if not exp:
        if edition:
            # Activated before expiry tracking existed -> keep working (grandfathered).
            return {**base, "active": True, "reason": "legacy", "days_left": None}
        if not cfg.get("setup_completed"):
            return {**base, "active": True, "reason": "setup", "days_left": None}
        return {**base, "active": False, "reason": "unlicensed", "days_left": 0}
    try:
        exp_dt = datetime.strptime(exp, "%Y%m%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return {**base, "active": False, "reason": "invalid", "days_left": 0}
    days_left = (exp_dt.date() - now.date()).days
    if days_left < 0:
        return {**base, "active": False, "reason": "expired", "days_left": days_left}
    return {**base, "active": True, "reason": "ok", "days_left": days_left}


def build_customer_handover_text(record: Dict[str, Any]) -> str:
    exp = str(record.get("expires_ymd", ""))
    exp_fmt = "Süresiz" if exp == "20991231" else (f"{exp[6:8]}.{exp[4:6]}.{exp[:4]}" if len(exp) == 8 else exp)
    device_line = (
        f"Cihaz: {record['hwid_bound']} kimlikli bilgisayar\n" if record.get("hwid_bound") else "Cihaz: kilitsiz\n"
    )
    return (
        "Ghost Detection Pro lisans bilgileri\n\n"
        f"Müşteri: {record.get('customer_name', '')}\n"
        f"Şube: {record.get('store_name', '')}\n"
        f"Paket: {record.get('edition', 'Pro')}, en fazla {record.get('max_cameras', 8)} kamera\n"
        f"Geçerlilik: {exp_fmt}\n"
        f"{device_line}\n"
        f"Lisans anahtarı:\n{record.get('license_key', '')}\n\n"
        "Kurulum:\n"
        "1. GhostDetection_Setup.exe dosyasını mağaza bilgisayarına kurun.\n"
        "2. Açılan kurulum ekranında \"Lisans anahtarım var\" seçeneğine anahtarı yapıştırın.\n"
        "3. Yönetici şifresini belirleyin, kameraları tarayın ve personel telefonlarını eşleştirin."
    )


class LicenseLedger:
    """SQLite ledger for vendor-issued customer license keys."""

    def __init__(self, config_dir: Path, logger: Any = None) -> None:
        self.db_path = Path(config_dir) / "licenses.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._logger = logger
        self._lock = threading.RLock()
        self._init_db()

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
                    created_by TEXT NOT NULL DEFAULT 'admin',
                    created_utc TEXT NOT NULL
                )
                """
            )

    def issue_license(
        self,
        customer_name: str,
        store_name: str,
        tier: str = "PRO",
        days: int = 365,
        max_cameras: Optional[int] = None,
        hwid_bind: str = "",
        notes: str = "",
        created_by: str = "admin",
    ) -> Dict[str, Any]:
        try:
            gen = generate_signed_license_key(tier=tier, days=days, max_cameras=max_cameras, hwid_bind=hwid_bind)
        except PermissionError as exc:
            return {"ok": False, "error": str(exc)}
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        rec = {
            **gen,
            "customer_name": (customer_name or "Müşteri").strip()[:80],
            "store_name": (store_name or "Mağaza 1").strip()[:80],
            "status": "active",
            "notes": (notes or "").strip()[:240],
            "created_by": (created_by or "admin").strip()[:64],
            "created_utc": now,
        }
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO issued_licenses(license_id, license_key, customer_name, store_name, tier, edition, "
                "max_cameras, expires_ymd, hwid_bound, status, notes, created_by, created_utc) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)",
                (
                    rec["license_id"],
                    rec["license_key"],
                    rec["customer_name"],
                    rec["store_name"],
                    rec["tier"],
                    rec["edition"],
                    rec["max_cameras"],
                    rec["expires_ymd"],
                    rec["hwid_bound"],
                    rec["notes"],
                    rec["created_by"],
                    rec["created_utc"],
                ),
            )
        rec["handover_text"] = build_customer_handover_text(rec)
        return rec

    def list_licenses(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM issued_licenses ORDER BY created_utc DESC LIMIT ?",
                (max(1, min(500, int(limit))),),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["handover_text"] = build_customer_handover_text(d)
                out.append(d)
            return out

    def is_revoked(self, license_key: str) -> bool:
        cleaned = re.sub(r"\s+", "", str(license_key or "")).upper()
        if not cleaned:
            return False
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT status FROM issued_licenses WHERE license_key = ?",
                (cleaned,),
            ).fetchone()
            return row is not None and str(row["status"]) == "revoked"

    def revoke_license(self, license_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE issued_licenses SET status = 'revoked' WHERE license_id = ?",
                (str(license_id or "").strip().upper(),),
            )
            return cur.rowcount > 0
