"""What lies on the disk of the hub is encrypted: clips and pictures as files, and in the database whatever concerns a person
or opens something (licence keys, names, e-mail and IP addresses, the reason of an alert, the Telegram token).

The key does not lie beside them. It is `HUB_DATA_KEY` in the settings of the hub, which `kur.sh` keeps encrypted, too. A copy
of the data folder is worth nothing without it, and it cannot be replaced: whoever loses the key loses the data."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import shlex
import sys
from pathlib import Path
from typing import Dict, Mapping

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

FILE_MARK = b"GHOSTVLT1"
TEXT_MARK = "enc1:"
NONCE = 12


class Vault:
    """AES-256-GCM. `about` (the name of a file or a column) is sealed with it: nothing can be passed off as something else."""

    def __init__(self, key_hex: str) -> None:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", key_hex or ""):
            raise ValueError("HUB_DATA_KEY 64 haneli onaltilik bir sayi olmali")
        self._aes = AESGCM(bytes.fromhex(key_hex))

    def seal(self, data: bytes, about: str) -> bytes:
        nonce = os.urandom(NONCE)
        return FILE_MARK + nonce + self._aes.encrypt(nonce, data, about.encode("utf-8"))

    def open(self, stored: bytes, about: str) -> bytes:
        """What was stored before the hub encrypted anything comes back as it is."""
        if not self.is_sealed(stored):
            return stored
        body = stored[len(FILE_MARK):]
        try:
            return self._aes.decrypt(body[:NONCE], body[NONCE:], about.encode("utf-8"))
        except InvalidTag as exc:
            raise ValueError(f"{about}: baska bir anahtarla sifrelenmis ya da bozulmus") from exc

    @staticmethod
    def is_sealed(stored: bytes) -> bool:
        return stored.startswith(FILE_MARK)

    def seal_text(self, text: str, about: str) -> str:
        """An empty text stays empty: that nothing is there is no secret."""
        return TEXT_MARK + base64.b64encode(self.seal(text.encode("utf-8"), about)).decode("ascii") if text else ""

    def open_text(self, stored: str, about: str) -> str:
        if not stored.startswith(TEXT_MARK):
            return stored
        return self.open(base64.b64decode(stored[len(TEXT_MARK):]), about).decode("utf-8")


def write_private(path: Path, data: bytes) -> None:
    """A whole file or none, readable for the hub alone."""
    new = path.with_name(path.name + ".new")
    with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600), "wb") as f:
        f.write(data)
    os.replace(new, path)


def seal_files(vault: Vault, folder: Path) -> int:
    """Encrypts the clips and pictures of an older hub, which lie there as they came."""
    done = 0
    for path in sorted(folder.iterdir()) if folder.is_dir() else ():
        if not path.is_file() or path.suffix == ".new":
            continue
        with path.open("rb") as f:
            if vault.is_sealed(f.read(len(FILE_MARK))):
                continue
        write_private(path, vault.seal(path.read_bytes(), path.name))
        done += 1
    return done


# ---------- Passwords: only what checks them is kept ----------

def hash_password(password: str) -> str:
    salt = os.urandom(16)
    return f"scrypt${salt.hex()}${_scrypt(password, salt).hex()}"


def password_matches(password: str, stored: str) -> bool:
    try:
        kind, salt, digest = stored.split("$")
        return kind == "scrypt" and hmac.compare_digest(_scrypt(password, bytes.fromhex(salt)), bytes.fromhex(digest))
    except ValueError:
        return False


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)


# ---------- The settings of the hub (`.env`) ----------

def read_settings(text: str) -> Dict[str, str]:
    found: Dict[str, str] = {}
    for line in text.splitlines():
        name, equals, value = line.strip().partition("=")
        if equals and name.strip() and not name.startswith("#"):
            found[name.strip()] = value.strip().strip('"').strip("'")
    return found


def unit_settings(text: str) -> Dict[str, str]:
    """What the systemd unit of an older hub handed over itself, readable for everybody on that computer."""
    found: Dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("Environment="):
            for part in shlex.split(line[len("Environment="):]):
                name, equals, value = part.partition("=")
                if equals:
                    found[name] = value
    return found


def safe_settings(old: Mapping[str, str]) -> Dict[str, str]:
    """The same settings with what an older hub did not have: a key for the data, one for the logins, the password only as
    a hash."""
    new = dict(old)
    if not re.fullmatch(r"[0-9a-fA-F]{64}", new.get("HUB_DATA_KEY", "")):
        new["HUB_DATA_KEY"] = secrets.token_hex(32)
    if len(new.get("HUB_SESSION_SECRET", "")) < 32 or new["HUB_SESSION_SECRET"].startswith("CHANGE_ME"):
        new["HUB_SESSION_SECRET"] = secrets.token_hex(32)
    password = new.pop("HUB_ADMIN_PASSWORD", "")
    if password:
        new["HUB_ADMIN_PASSWORD_HASH"] = hash_password(password)
    return new


def write_settings(settings: Mapping[str, str]) -> str:
    return "".join(f"{name}={value}\n" for name, value in settings.items())


def main() -> int:
    """For `kur.sh` and `ayar.sh`; settings come and go through the standard input and output, never through the command line.

    ayarla [UNIT]    the settings of an older hub made safe, with those from its systemd unit
    degistir NAME    first line: the new value (empty: the setting goes), the rest: the settings
    adlar            only the names of what is set"""
    text = sys.stdin.read()
    what, *names = sys.argv[1:]
    if what == "ayarla":
        settings = read_settings(text)
        for unit in names:
            settings.update(unit_settings(Path(unit).read_text(encoding="utf-8")))
        sys.stdout.write(write_settings(safe_settings(settings)))
    elif what == "degistir" and len(names) == 1 and re.fullmatch(r"[A-Z][A-Z0-9_]*", names[0]):
        value, _, rest = text.partition("\n")
        settings = read_settings(rest)
        settings.pop(names[0], None)
        if value.strip():
            settings[names[0]] = value.strip()
        sys.stdout.write(write_settings(safe_settings(settings)))
    elif what == "adlar":
        sys.stdout.write("".join(f"{name}\n" for name, value in read_settings(text).items() if value))
    else:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
