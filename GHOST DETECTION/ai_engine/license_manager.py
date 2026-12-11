"""Cryptographically Signed Offline Customer License Key Generator & Ledger.

Format of issued customer license keys:
  GP-<TIER>-<YYYYMMDD>-<NN>C-<ID6>-<SIG8>
  Example: GP-PRO-20271211-08C-7A4F2C-9E1B5D04

Features:
  - 100% offline verification on any customer store PC (HMAC-SHA256 signature + expiry check + optional HWID binding).
  - SQLite issued-license ledger inside `%ProgramData%\\Ghost Detection\\config\\licenses.db` so the
    vendor/admin can issue, inspect, copy handover instructions, or revoke customer licenses cleanly.
  - Backwards compatible with 14-day `TRIAL`/`DEMO` activation and legacy `GP-XXXX-XXXX-XXXX` test keys.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

# Signing key for offline HMAC verification (overridable via GHOST_LICENSE_SECRET env for private vendor builds)
_DEFAULT_SIGNING_SECRET = "GhostDetectionPro-v2.3-OfflineHMAC-Key-2026!#9071"

LICENSE_TIERS: Dict[str, Dict[str, Any]] = {
    "TRL": {"label": "14 Günlük Mağaza Deneme", "default_cameras": 2, "default_days": 14},
    "STD": {"label": "Ghost Detection Standart", "default_cameras": 4, "default_days": 365},
    "PRO": {"label": "Ghost Detection Pro", "default_cameras": 8, "default_days": 365},
    "ENT": {"label": "Ghost Detection Kurumsal (Çoklu Mağaza)", "default_cameras": 32, "default_days": 365},
    "LFT": {"label": "Ghost Detection Pro — Ömür Boyu", "default_cameras": 16, "default_days": 36500},
}

_SIGNED_KEY_RE = re.compile(
    r"^GP-(TRL|STD|PRO|ENT|LFT)-(\d{8})-(\d{2})C-([A-Z0-9]{6})-([A-F0-9]{8})$"
)


def _signing_secret() -> bytes:
    import os

    val = os.environ.get("GHOST_LICENSE_SECRET", "").strip() or _DEFAULT_SIGNING_SECRET
    return val.encode("utf-8")


def _compute_sig(tier: str, expiry_ymd: str, max_cams: int, lic_id: str, hwid_bind: str = "") -> str:
    payload = f"{tier}|{expiry_ymd}|{max_cams:02d}|{lic_id}|{(hwid_bind or '*').upper()}".encode("utf-8")
    return hmac.new(_signing_secret(), payload, hashlib.sha256).hexdigest()[:8].upper()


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
    sig = _compute_sig(t, expiry_ymd, cams, lic_id, bind)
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
    if m:
        tier, expiry_ymd, cams_s, lic_id, got_sig = m.groups()
        cams = int(cams_s)
        # Check unbound signature first, then HWID-bound signature
        sig_any = _compute_sig(tier, expiry_ymd, cams, lic_id, "")
        sig_hwid = _compute_sig(tier, expiry_ymd, cams, lic_id, hwid) if hwid else ""
        sig_ok = hmac.compare_digest(got_sig, sig_any) or (bool(sig_hwid) and hmac.compare_digest(got_sig, sig_hwid))
        if not sig_ok:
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
            "hwid_locked": bool(sig_hwid and hmac.compare_digest(got_sig, sig_hwid) and not hmac.compare_digest(got_sig, sig_any)),
            "key_masked": f"{cleaned[:10]}••••{cleaned[-6:]}",
            "hwid": hwid,
            "activated_utc": now_str,
        }

    # Backwards-compatible legacy format (e.g. GP-2026-TEST-9001)
    alnum = re.sub(r"[^A-Z0-9]", "", cleaned)
    if len(alnum) < 12:
        return {"ok": False, "error": "Lisans anahtarı geçersiz. Örnek format: GP-PRO-20271211-08C-XXXXXX-XXXXXXXX"}
    return {
        "ok": True,
        "signed": False,
        "tier": "PRO",
        "edition": "Ghost Detection Pro — Mağaza Lisansı (Legacy)",
        "max_cameras": 8,
        "expires_ymd": "20991231",
        "key_masked": f"{cleaned[:5]}••••{cleaned[-4:]}",
        "hwid": hwid,
        "activated_utc": now_str,
    }


def build_customer_handover_text(record: Dict[str, Any]) -> str:
    exp = str(record.get("expires_ymd", ""))
    exp_fmt = "Ömür Boyu" if exp == "20991231" else (f"{exp[6:8]}.{exp[4:6]}.{exp[:4]}" if len(exp) == 8 else exp)
    hwid_line = f"Cihaz Kilidi (HWID): {record['hwid_bound']}\n" if record.get("hwid_bound") else "Cihaz Kilidi: Tek Mağaza PC (Esnek Kurulum)\n"
    return (
        f"GHOST DETECTION PRO — MÜŞTERİ LİSANS BİLGİLERİ\n"
        f"Müşteri / Mağaza: {record.get('customer_name', '')} — {record.get('store_name', '')}\n"
        f"Paket: {record.get('edition', 'Pro')} (Maks. {record.get('max_cameras', 8)} Kamera)\n"
        f"Geçerlilik: {exp_fmt}\n"
        f"{hwid_line}"
        f"LİSANS ANAHTARI: {record.get('license_key', '')}\n\n"
        f"Kurulum Adımları:\n"
        f"1) GhostDetection_Setup.exe dosyasını mağaza bilgisayarına kurun.\n"
        f"2) Otomatik açılan kurulum sihirbazında yukarıdaki Lisans Anahtarını yapıştırın.\n"
        f"3) Kamera taramasını tamamlayıp telefondaki Ghost Detection APK ile QR kodu okutun."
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
        gen = generate_signed_license_key(tier=tier, days=days, max_cameras=max_cameras, hwid_bind=hwid_bind)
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
