"""Ed25519 GP/GP2 license verification & optional key issuance for Ghost Central Hub.

100% compatible with ai_engine/license_manager.py and docs/api/_lib/license.js.
"""

from __future__ import annotations

import base64
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

BASE32_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"
VENDOR_PUBLIC_KEY_HEX = base64.b64decode("8lVuGrJUUHc+zub95nUg1CI33iPHg2UQJUnsxT6eLC4=").hex()
GP2_BILLING_PUBLIC_KEY_HEX = "4844d71485782ee3c0eb02edfb9ae5301ec8c624894dd185481d079c167f40b9"

ANY_SIGNED_KEY_RE = re.compile(r"^(GP2?)-(STD|PRO|ENT|LFT|TRL)-(\d{8})-(\d{2})C-([A-Z0-9]{6})-([A-Z2-7]{103})$")


def _b32_encode_nopad(data: bytes) -> str:
    return base64.b32encode(data).decode("ascii").rstrip("=")


def _b32_decode_nopad(text: str) -> bytes:
    pad = "=" * ((8 - (len(text) % 8)) % 8)
    return base64.b32decode(text + pad)


def _utc_ymd(dt: Optional[datetime] = None) -> str:
    d = dt or datetime.now(timezone.utc)
    return d.strftime("%Y%m%d")


def _verify_ed25519(pub_hex: str, payload: bytes, sig: bytes) -> bool:
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex))
        pub.verify(sig, payload)
        return True
    except Exception:
        return False


def verify_signed_license_key(key_raw: str, hwid_raw: str = "") -> Dict[str, Any]:
    cleaned = re.sub(r"\s+", "", str(key_raw or "")).upper()
    m = ANY_SIGNED_KEY_RE.match(cleaned)
    if not m:
        return {"valid": False, "reason": "invalid_format"}
    prefix, tier, expiry_ymd, cams, lic_id, sig_b32 = m.groups()
    if expiry_ymd < _utc_ymd():
        return {"valid": False, "reason": "expired", "license_id": lic_id, "tier": tier}

    try:
        sig = _b32_decode_nopad(sig_b32)
    except Exception:
        return {"valid": False, "reason": "bad_signature", "license_id": lic_id, "tier": tier}

    scheme = "GP2" if prefix == "GP2" else "GPLIC1"
    hwid = re.sub(r"\s+", "", str(hwid_raw or "")).upper()
    binds = ["*"] + ([hwid] if hwid else [])
    pub_keys = [VENDOR_PUBLIC_KEY_HEX, GP2_BILLING_PUBLIC_KEY_HEX] if prefix == "GP2" else [VENDOR_PUBLIC_KEY_HEX]

    sig_ok = False
    for pub_hex in pub_keys:
        for bind in binds:
            payload = f"{scheme}|{tier}|{expiry_ymd}|{cams}|{lic_id}|{bind}".encode("utf-8")
            if _verify_ed25519(pub_hex, payload, sig):
                sig_ok = True
                break
        if sig_ok:
            break

    if not sig_ok:
        return {"valid": False, "reason": "bad_signature", "license_id": lic_id, "tier": tier}

    return {
        "valid": True,
        "license_id": lic_id,
        "tier": tier,
        "is_paid": tier != "TRL",
        "expires_ymd": expiry_ymd,
        "max_cameras": int(cams),
    }


def can_issue_keys(private_key_hex: str = "") -> bool:
    seed = (private_key_hex or os.environ.get("GHOST_LICENSE_PRIVATE_KEY_HEX") or "").strip()
    return bool(re.fullmatch(r"[0-9a-fA-F]{64}", seed))


def issue_signed_license(
    *,
    tier: str = "PRO",
    duration_days: int = 31,
    max_cameras: int = 8,
    hwid: str = "",
    private_key_hex: str = "",
) -> Dict[str, Any]:
    seed = (private_key_hex or os.environ.get("GHOST_LICENSE_PRIVATE_KEY_HEX") or "").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", seed):
        return {"ok": False, "error": "GHOST_LICENSE_PRIVATE_KEY_HEX tanimli degil."}
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    except Exception as exc:
        return {"ok": False, "error": f"cryptography yuklu degil: {exc}"}

    clean_tier = str(tier or "PRO").strip().upper()
    if clean_tier not in ("STD", "PRO", "ENT", "LFT", "TRL"):
        clean_tier = "PRO"
    if clean_tier == "LFT" or int(duration_days) >= 36000:
        expiry_ymd = "20991231"
    else:
        expiry_ymd = _utc_ymd(datetime.now(timezone.utc) + timedelta(days=max(1, int(duration_days))))

    lic_id = secrets.token_hex(3).upper()
    cams_str = f"{max(1, min(99, int(max_cameras))):02d}"
    bind = re.sub(r"\s+", "", str(hwid or "")).upper() or "*"
    payload = f"GP2|{clean_tier}|{expiry_ymd}|{cams_str}|{lic_id}|{bind}".encode("utf-8")

    priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(seed))
    sig = priv.sign(payload)
    key = f"GP2-{clean_tier}-{expiry_ymd}-{cams_str}C-{lic_id}-{_b32_encode_nopad(sig)}"
    return {
        "ok": True,
        "license_key": key,
        "license_id": lic_id,
        "tier": clean_tier,
        "expires_ymd": expiry_ymd,
        "max_cameras": int(cams_str),
        "hwid_bound": bind != "*",
    }


def sign_ota_manifest(manifest: Dict[str, Any], private_key_hex: str = "") -> Dict[str, Any]:
    """Ed25519-sign an OTA update manifest identically to `vendor_signing._canonical_manifest`."""
    import json

    seed = (private_key_hex or os.environ.get("GHOST_LICENSE_PRIVATE_KEY_HEX") or "").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", seed):
        raise ValueError("GHOST_LICENSE_PRIVATE_KEY_HEX tanimli degil; OTA manifest imzalanamadi.")
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    body = {k: v for k, v in manifest.items() if k != "signature"}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(seed))
    sig_b64 = base64.b64encode(priv.sign(canon)).decode("ascii")
    return {**body, "signature": sig_b64}
