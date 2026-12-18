"""Sign an update/model manifest with the vendor Ed25519 key (vendor machine only).

Usage:
    python scripts/sign_update_manifest.py manifest.json            # writes manifest.signed.json
    python scripts/sign_update_manifest.py manifest.json -o out.json

The private key is read from GHOST_VENDOR_PRIVATE_KEY / GHOST_VENDOR_KEY_FILE or
~/.ghost_vendor/vendor_signing.key (see ai_engine/vendor_signing.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ai_engine"))

import vendor_signing  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifest", type=Path)
    ap.add_argument("-o", "--output", type=Path)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    for item in manifest.get("models", []):
        if not str(item.get("url", "")).startswith("https://"):
            print(f"HATA: {item.get('filename')} için url HTTPS olmalı.", file=sys.stderr)
            return 2
    signed = vendor_signing.sign_manifest(manifest)
    assert vendor_signing.verify_manifest(signed)
    out = args.output or args.manifest.with_suffix(".signed.json")
    out.write_text(json.dumps(signed, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"İmzalı manifest yazıldı: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
