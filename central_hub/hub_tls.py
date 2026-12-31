"""TLS on the hub's own port, so that pictures, clips and licence keys do not travel readable through the internet.

The hub makes its own certificate and keeps it beside the database. The key that signs the licences vouches for it: its
public half is in the program of every store (`ai_engine/hub_link.py`), which sends private things to no other hub and never
in plain text. So the stores depend on no authority and on no certificate that runs out.

Browsers know nothing of that key and warn of such a certificate. For them `kur.sh` can fetch one from Let's Encrypt, which
is good for six days and is renewed by itself (`BrowserTLS`).
"""

from __future__ import annotations

import base64
import hashlib
import os
import ssl
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.x509.oid import NameOID

from license_crypto import can_issue_keys

PROOF_OF = b"GHOST-HUB-TLS-1|"  # the same in `hub_link.py`


def _make_certificate(path: Path) -> None:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Ghost Central Hub")])
    # The stores know this very certificate. Dates would only shut out a computer whose clock is wrong.
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime(2015, 1, 1, tzinfo=timezone.utc))
        .not_valid_after(datetime(2049, 12, 31, tzinfo=timezone.utc))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .sign(key, hashes.SHA256())
    )
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(".new")
    with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
        f.write(pem + certificate.public_bytes(serialization.Encoding.PEM))
    os.replace(new, path)


def open_tls(folder: Path, licence_key_hex: str = "") -> Tuple[ssl.SSLContext, str]:
    """The hub's TLS, and the proof (base64) that its certificate is the hub's own: "" where the licence key is not kept."""
    path = Path(folder) / "hub_tls.pem"
    if not path.is_file():
        _make_certificate(path)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(path)
    seed = (licence_key_hex or os.environ.get("GHOST_LICENSE_PRIVATE_KEY_HEX") or "").strip()
    if not can_issue_keys(seed):
        return context, ""
    certificate = x509.load_pem_x509_certificate(path.read_bytes()).public_bytes(serialization.Encoding.DER)
    signer = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(seed))
    return context, base64.b64encode(signer.sign(PROOF_OF + hashlib.sha256(certificate).digest())).decode("ascii")


class BrowserTLS:
    """The certificate for browsers: the one in `folder` (`fullchain.pem`, `privkey.pem`), read again when it has been
    renewed; the hub's own as long as there is none."""

    LOOK_AGAIN_SEC = 60.0

    def __init__(self, own: ssl.SSLContext, folder: str = "") -> None:
        self._now, self._folder = own, Path(folder) if folder else None
        self._lock = threading.Lock()
        self._seen, self._look_at = 0.0, float("-inf")

    def context(self) -> ssl.SSLContext:
        with self._lock:
            if self._folder is not None and time.monotonic() >= self._look_at:
                self._look_at = time.monotonic() + self.LOOK_AGAIN_SEC
                try:
                    changed = (self._folder / "fullchain.pem").stat().st_mtime
                    if changed != self._seen:
                        new = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                        new.minimum_version = ssl.TLSVersion.TLSv1_2
                        new.load_cert_chain(self._folder / "fullchain.pem", self._folder / "privkey.pem")
                        self._now, self._seen = new, changed
                except (OSError, ValueError):  # not fetched yet, or just being replaced: the one before does
                    pass
            return self._now
