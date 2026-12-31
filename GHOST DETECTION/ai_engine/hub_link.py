"""The line to the hub (Gemini questions, evidence clips, licences, heartbeats): encrypted as soon as the hub can.

The hub is a bare address, which no authority certifies. So it makes its own certificate, and the key that signs the licences
vouches for it; the public half of that key is in this program. A hub that has been vouched for once is remembered: from then
on nothing goes out in plain text. A hub of before 30 December 2026 has no TLS yet: it still gets the heartbeats, but nothing
private (pictures, videos, the licence key), and what it says is not obeyed.
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import os
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from app_storage import get_data_root
from license_manager import GP2_BILLING_PUBLIC_KEY_HEX

HUB_HOST = os.environ.get("GHOST_HUB_HOST", "93.177.102.28").strip() or "93.177.102.28"


def _is_raw_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def default_hub_origin(host: Optional[str] = None) -> str:
    """Return domain HTTPS origin when a real domain is configured, or pinned-TLS HTTP upgrade URL for raw IP."""
    h = str(host or os.environ.get("GHOST_HUB_HOST") or HUB_HOST).strip()
    if h.startswith(("http://", "https://")):
        return h.rstrip("/")
    return f"http://{h}" if _is_raw_ip(h) else f"https://{h}"
PROOF_OF = b"GHOST-HUB-TLS-1|"  # the same in the hub's `hub_tls.py`
ASK_AGAIN_SEC = 600.0  # a hub without TLS may have been updated meanwhile, one that could not vouch for itself may have got the key
MEET_SEC = 4.0


def _pinned(certificate: str) -> ssl.SSLContext:
    """Accepts this very certificate and no other."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.check_hostname = False  # there is no name, only an address
    context.load_verify_locations(cadata=certificate)
    return context


def _is_nearby(host: str) -> bool:
    """This computer or the shop's own network, where the pictures of the cameras travel as well."""
    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return host == "localhost"


class HubLink:
    def __init__(self, host: str = HUB_HOST, memory: Optional[Path] = None, vouching_key: str = GP2_BILLING_PUBLIC_KEY_HEX) -> None:
        self.host = host
        self.clock = time.monotonic
        self._memory, self._key = memory, vouching_key
        self._lock = threading.Lock()
        self._vouched: Optional[Dict[str, str]] = None  # address -> certificate; None: not read yet
        self._lines: Dict[str, ssl.SSLContext] = {}
        self._ask_at: Dict[str, float] = {}

    def call(self, url: str, send: Callable[[str, Optional[ssl.SSLContext]], Any], private: bool = False) -> Any:
        """`send(url, context)`, encrypted if `url` is the hub's. Any other address is left alone.

        `private`: raises an OSError unless the line is encrypted and leads to the one it is meant for."""
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "http" or parts.hostname != self.host:
            if private and parts.scheme != "https" and not _is_nearby(parts.hostname or ""):
                raise OSError("bu adresle baglanti sifreli degil")
            return send(url, None)
        place = f"{parts.hostname}:{parts.port or 80}"
        line = self._line(place)
        if private and not self._knows(place):
            raise OSError("hub ile baglanti henuz sifreli degil")
        if line is None:
            return send(url, None)
        try:
            return send(urllib.parse.urlunsplit(("https", place, parts.path, parts.query, "")), line)
        except OSError as exc:
            if any(isinstance(e, ssl.SSLCertVerificationError) for e in (exc, getattr(exc, "reason", None))):  # it has a new one
                with self._lock:
                    self._lines.pop(place, None)
                    self._ask_at.pop(place, None)
            raise

    def is_safe(self, url: str) -> bool:
        """Whether what comes back from this address was written there, and by nobody on the way."""
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "http" or parts.hostname != self.host:
            return parts.scheme == "https" or _is_nearby(parts.hostname or "")
        place = f"{parts.hostname}:{parts.port or 80}"
        try:
            return self._line(place) is not None and self._knows(place)
        except OSError:
            return False

    def _knows(self, place: str) -> bool:
        with self._lock:
            return place in (self._vouched or {})

    def _line(self, place: str) -> Optional[ssl.SSLContext]:
        with self._lock:
            if self._vouched is None:
                self._vouched = self._read()
                self._lines.update({p: _pinned(c) for p, c in self._vouched.items()})
            if place in self._lines and place in self._vouched:
                return self._lines[place]
            if self.clock() >= self._ask_at.get(place, float("-inf")):
                self._ask_at[place] = self.clock() + ASK_AGAIN_SEC
                try:
                    self._meet(place)
                except (OSError, ValueError, AttributeError):  # not in reach, or no hub of ours
                    pass
            if place not in self._lines and place in self._vouched:
                raise OSError("hub ile sifreli baglanti kurulamadi")
            return self._lines.get(place)

    def _meet(self, place: str) -> None:
        with urllib.request.urlopen(f"http://{place}/health", timeout=MEET_SEC) as resp:
            tls = json.loads(resp.read().decode("utf-8", "ignore")).get("tls")
        if not isinstance(tls, dict):
            return
        host, port = place.rsplit(":", 1)
        certificate = ssl.get_server_certificate((host, int(port)), timeout=MEET_SEC)
        if self._is_vouched_for(certificate, str(tls.get("proof") or "")):
            self._vouched[place] = certificate
            self._write()
        elif place in self._vouched:
            return
        self._lines[place] = _pinned(certificate)

    def _is_vouched_for(self, certificate: str, proof: str) -> bool:
        said = PROOF_OF + hashlib.sha256(ssl.PEM_cert_to_DER_cert(certificate)).digest()
        try:
            Ed25519PublicKey.from_public_bytes(bytes.fromhex(self._key)).verify(base64.b64decode(proof), said)
            return True
        except (InvalidSignature, ValueError):
            return False

    def _path(self) -> Path:
        return self._memory or get_data_root() / "config" / "hub_tls.json"

    def _read(self) -> Dict[str, str]:
        try:
            known = json.loads(self._path().read_text(encoding="utf-8"))
            return {str(p): str(c) for p, c in known.items() if _pinned(str(c))}
        except (OSError, ValueError, AttributeError):  # `ssl.SSLError` is an OSError
            return {}

    def _write(self) -> None:
        try:
            self._path().parent.mkdir(parents=True, exist_ok=True)
            self._path().write_text(json.dumps(self._vouched), encoding="utf-8")
        except OSError:
            pass


HUB = HubLink()


def urlopen(request: urllib.request.Request, timeout: float, private: bool = False) -> Any:
    """`urllib.request.urlopen`, encrypted on the way to the hub. `private`: see `HubLink.call`."""

    def send(url: str, context: Optional[ssl.SSLContext]) -> Any:
        request.full_url = url
        return urllib.request.urlopen(request, timeout=timeout, context=context)

    return HUB.call(request.full_url, send, private)
