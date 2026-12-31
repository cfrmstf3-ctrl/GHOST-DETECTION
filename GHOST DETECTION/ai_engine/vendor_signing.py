"""Vendor Ed25519 signing for offline license keys and update manifests.

Only the PUBLIC key ships with the product, so a customer (or anyone reading this source)
can verify licenses/manifests but can never forge them. The private key lives only on the
vendor's machine:

  - env `GHOST_VENDOR_PRIVATE_KEY`  (base64 of the raw 32-byte Ed25519 seed), or
  - env `GHOST_VENDOR_KEY_FILE`     (path to a file containing that base64), or
  - the key imported through Admin Panel -> Lisanslar -> "Satıcı İmza Anahtarı"
    (`<data>/config/vendor_signing.dpapi`, DPAPI-encrypted, never included in backups), or
  - `~/.ghost_vendor/vendor_signing.key` (default vendor location, never inside the repo).

Rotate the key by generating a new pair and replacing `VENDOR_PUBLIC_KEY_B64`; previously
issued licenses then need to be re-issued.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

VENDOR_PUBLIC_KEY_B64 = "8lVuGrJUUHc+zub95nUg1CI33iPHg2UQJUnsxT6eLC4="
HUB_OTA_PUBLIC_KEY_HEX = "4844d71485782ee3c0eb02edfb9ae5301ec8c624894dd185481d079c167f40b9"
PANEL_KEY_FILENAME = "vendor_signing.dpapi"


def _panel_key_path() -> Optional[Path]:
    try:
        from app_storage import get_data_root

        return get_data_root() / "config" / PANEL_KEY_FILENAME
    except (OSError, RuntimeError):
        return None


def _parse_private_key(raw_b64: str) -> Optional[Ed25519PrivateKey]:
    try:
        key = Ed25519PrivateKey.from_private_bytes(base64.b64decode(raw_b64.strip()))
    except ValueError:
        return None
    pub = key.public_key().public_bytes_raw()
    if base64.b64encode(pub).decode("ascii") != VENDOR_PUBLIC_KEY_B64:
        # A key that does not match the shipped public key would produce unverifiable output.
        return None
    return key


def _default_key_file() -> Optional[Path]:
    try:
        return Path.home() / ".ghost_vendor" / "vendor_signing.key"
    except RuntimeError:  # service accounts / stripped environments may have no home directory
        return None


def _public_key() -> Ed25519PublicKey:
    return Ed25519PublicKey.from_public_bytes(base64.b64decode(VENDOR_PUBLIC_KEY_B64))


def load_private_key() -> Optional[Ed25519PrivateKey]:
    """Vendor-only private key; returns None on customer installs (signing is then unavailable)."""
    raw_b64 = os.environ.get("GHOST_VENDOR_PRIVATE_KEY", "").strip()
    env_path = os.environ.get("GHOST_VENDOR_KEY_FILE", "").strip()
    if not raw_b64 and env_path and Path(env_path).is_file():
        raw_b64 = Path(env_path).read_text(encoding="utf-8").strip()
    if not raw_b64:
        panel = _panel_key_path()
        if panel is not None and panel.is_file():
            try:
                from app_storage import dpapi_unprotect

                raw_b64 = dpapi_unprotect(panel.read_text(encoding="utf-8").strip())
            except (OSError, RuntimeError, ValueError):
                raw_b64 = ""
    if not raw_b64 and not env_path:
        home = _default_key_file()
        if home is not None and home.is_file():
            raw_b64 = home.read_text(encoding="utf-8").strip()
    return _parse_private_key(raw_b64) if raw_b64 else None


def install_panel_key(raw_b64: str) -> Dict[str, Any]:
    """Store the vendor key (imported from the Admin Panel) DPAPI-encrypted in the data dir."""
    key = _parse_private_key(str(raw_b64 or ""))
    if key is None:
        return {"ok": False, "error": "Anahtar geçersiz veya bu ürünün imza anahtarıyla eşleşmiyor."}
    path = _panel_key_path()
    if path is None:
        return {"ok": False, "error": "Veri klasörüne yazılamadı."}
    from app_storage import dpapi_protect

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dpapi_protect(raw_b64.strip()), encoding="utf-8")
    return {"ok": True}


def remove_panel_key() -> bool:
    path = _panel_key_path()
    if path is not None and path.is_file():
        path.unlink()
        return True
    return False


def signing_status() -> Dict[str, Any]:
    panel = _panel_key_path()
    return {
        "can_sign": can_sign(),
        "panel_key_installed": bool(panel is not None and panel.is_file()),
        "public_key": VENDOR_PUBLIC_KEY_B64,
    }


def can_sign() -> bool:
    return load_private_key() is not None


def sign_bytes(message: bytes) -> bytes:
    key = load_private_key()
    if key is None:
        raise PermissionError("Satıcı imza anahtarı bu bilgisayarda yok (yalnızca satıcı bilgisayarında imzalanabilir).")
    return key.sign(message)


def verify_bytes(message: bytes, signature: bytes, *, allow_hub_key: bool = False) -> bool:
    keys = [_public_key()]
    if allow_hub_key:
        try:
            keys.append(Ed25519PublicKey.from_public_bytes(bytes.fromhex(HUB_OTA_PUBLIC_KEY_HEX)))
        except ValueError:
            pass
    for pub in keys:
        try:
            pub.verify(signature, message)
            return True
        except (InvalidSignature, ValueError):
            continue
    return False


# --- base32 helpers (license keys are typed/pasted, so avoid +/= characters) -------------
def b32encode(data: bytes) -> str:
    return base64.b32encode(data).decode("ascii").rstrip("=")


def b32decode(text: str) -> bytes:
    pad = "=" * (-len(text) % 8)
    return base64.b32decode(text + pad)


# --- update manifests --------------------------------------------------------------------
def _canonical_manifest(manifest: Dict[str, Any]) -> bytes:
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sign_manifest(manifest: Dict[str, Any]) -> Dict[str, Any]:
    signed = {k: v for k, v in manifest.items() if k != "signature"}
    signed["signature"] = base64.b64encode(sign_bytes(_canonical_manifest(signed))).decode("ascii")
    return signed


def verify_manifest(manifest: Dict[str, Any]) -> bool:
    sig_b64 = str(manifest.get("signature") or "")
    if not sig_b64:
        return False
    try:
        sig = base64.b64decode(sig_b64)
    except ValueError:
        return False
    return verify_bytes(_canonical_manifest(manifest), sig, allow_hub_key=True)
