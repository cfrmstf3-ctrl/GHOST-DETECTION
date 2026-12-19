#!/usr/bin/env python3
"""Set or rotate the embedded developer (vendor) admin login that ships with the product.

Run this ONLY on the vendor machine. The password is read with getpass (never echoed, never on the
command line, never written to disk) and only its PBKDF2-HMAC-SHA256 hash is stored in
`ai_engine/vendor_admin.json`. Markets receive that file inside the package but can never recover the
password from it, and the account never appears in the store's user list.

    cd "GHOST DETECTION"
    python vendor_tools/set_vendor_admin.py            # set/rotate
    python vendor_tools/set_vendor_admin.py --remove    # drop the vendor login from the build

Rotate the password only by running this again and rebuilding the installer; a shipped build cannot
be changed remotely. Never reuse a password that has appeared in source, chat, or e-mail.
"""
from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / "ai_engine"
sys.path.insert(0, str(ENGINE))

from auth_rbac import VENDOR_ADMIN_FILE, _hash_password, validate_password_strength  # noqa: E402

# Public, already-burned strings that must never be used as a secret vendor password.
_BURNED = {"sm107138uu", "personel123", "admin", "123456", "password"}


def main() -> int:
    ap = argparse.ArgumentParser(description="Gelistirici (vendor) yonetici girisini ayarla")
    ap.add_argument("--remove", action="store_true", help="vendor_admin.json dosyasini sil (vendor girisini kapat)")
    ap.add_argument("--username", default="", help="Kullanici adi (varsayilan sorulur)")
    args = ap.parse_args()

    if args.remove:
        if VENDOR_ADMIN_FILE.exists():
            VENDOR_ADMIN_FILE.unlink()
            print(f"Silindi: {VENDOR_ADMIN_FILE}")
        else:
            print("Zaten yok.")
        return 0

    username = (args.username or input("Gelistirici kullanici adi [KPOJK]: ").strip() or "KPOJK")
    pw = getpass.getpass("Sifre (ekranda gorunmez): ")
    pw2 = getpass.getpass("Sifre (tekrar): ")
    if pw != pw2:
        print("HATA: sifreler eslesmedi.")
        return 1
    if pw.strip().lower() in _BURNED:
        print("HATA: bu sifre kodda/herkese acik oldugu icin kullanilamaz. Baska bir sifre secin.")
        return 1
    err = validate_password_strength(pw, "admin")
    if err:
        print(f"HATA: {err}")
        return 1

    salt_hex, pass_hash = _hash_password(pw)
    VENDOR_ADMIN_FILE.write_text(
        json.dumps(
            {"username": username, "display_name": "Gelistirici", "salt_hex": salt_hex, "pass_hash": pass_hash},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Yazildi: {VENDOR_ADMIN_FILE}")
    print(f"Kullanici: {username}  |  Sifre diske YAZILMADI (yalniz hash). Kurulum paketini yeniden derleyin.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
