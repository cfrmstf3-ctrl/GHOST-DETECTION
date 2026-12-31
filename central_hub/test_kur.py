"""`kur.sh` and `ayar.sh` against a pretended server: a folder for its disk, small scripts for systemctl, systemd-creds and so on.

The hub of version 2.0 is played by a few lines (`OLD_HUB`); the new one is the real program. Needs a POSIX shell with the usual
tools; on Windows `GHOST_SH` names one (that of Git, for example)."""

from __future__ import annotations

import json
import os
import shutil
import socket
import sqlite3
import ssl
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
NOT_SENT = shutil.ignore_patterns("__pycache__", "data", "test_*")
SH = os.environ.get("GHOST_SH") or (shutil.which("sh") if os.name == "posix" else None)

OLD_HUB = '''import http.server, os
port = [l.split("=")[1] for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")).read().split() if l.startswith("HUB_PORT")][0]
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"ok": true, "version": "eski"}')
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", int(port)), H).serve_forever()
'''
# systemctl: starts what ExecStart says, with the decrypted settings where systemd would put them.
SYSTEMCTL = '''import os, re, subprocess, sys, time
from pathlib import Path
disk = Path(os.environ["DISK"]); running = disk / "calisan"
unit = disk / "birimler" / "ghost-hub.service"
def stop():
    if running.exists():
        pid = int(running.read_text())
        (subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True) if os.name == "nt" else os.kill(pid, 9))
        running.unlink(); time.sleep(0.3)
def start():
    env = dict(os.environ); text = unit.read_text()
    command = re.search(r"^ExecStart=(.*)$", text, re.M)[1].split()
    secret = re.search(r"^LoadCredentialEncrypted=([^:]+):(.*)$", text, re.M)
    if secret:
        place = disk / "acilan"; place.mkdir(exist_ok=True)
        (place / secret[1]).write_text(Path(secret[2]).read_text()[::-1]); env["CREDENTIALS_DIRECTORY"] = str(place)
    p = subprocess.Popen([sys.executable, str(disk / "araclar" / "python3.py"), *command[1:]], env=env, stdin=subprocess.DEVNULL, stdout=(disk / "gunluk").open("a"), stderr=subprocess.STDOUT)
    running.write_text(str(p.pid))
what = sys.argv[1]
if what in ("stop", "restart"): stop()
if what in ("start", "restart"): start()
'''
# python3: the runtime of this repository leaves the folder of a program out of its path, unlike any other Python.
PYTHON = '''import os, runpy, sys
args = sys.argv[1:]
if args[0] in ("-c", "-"):
    text = args.pop(1) if args[0] == "-c" else sys.stdin.read()
    sys.path.insert(0, ""); sys.argv = args
    exec(compile(text, "<string>", "exec"), {"__name__": "__main__"})
else:
    sys.path.insert(0, os.path.dirname(args[0])); sys.argv = args
    runpy.run_path(args[0], run_name="__main__")
'''
CREDS = '''import sys  # "encrypts" by writing backwards
what, name, source, target = sys.argv[1:]
with open(source, "rb") as f: data = f.read()[::-1]
with (sys.stdout.buffer if target == "-" else open(target, "wb")) as f: f.write(data)
'''


@unittest.skipUnless(SH, "kabuk yok (GHOST_SH)")
class SetupScriptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.disk = Path(tempfile.mkdtemp(prefix="ghost_kur_"))
        self.addCleanup(shutil.rmtree, self.disk, ignore_errors=True)
        self.hub, self.units, tools, run = (self.disk / n for n in ("ghost-hub", "birimler", "araclar", "bellek"))
        for folder in (self.hub / "data" / "evidence", self.units, tools, run):
            folder.mkdir(parents=True)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        python = Path(sys.executable).as_posix()
        for name, text in (("systemctl", SYSTEMCTL), ("systemd-creds", CREDS), ("python3", PYTHON)):
            (tools / f"{name}.py").write_text(text, encoding="utf-8")
            self._tool(tools / name, f'exec "{python}" "{(tools / name).as_posix()}.py" "$@"')
        self._tool(tools / "id", "echo 0")
        for name in ("ufw", "journalctl", "chown") + (() if os.name == "posix" else ("chmod",)):
            self._tool(tools / name, "exit 0")
        if os.name != "posix":
            self._tool(tools / "sleep", f'exec "{python}" -c "import time; time.sleep($1)"')
            self._tool(tools / "cksum", f'exec "{python}" -c "import sys, zlib; print(zlib.crc32(sys.stdin.buffer.read()))"')
        self.env = {
            **os.environ, "GHOST_KLASOR": self.hub.as_posix(), "GHOST_BIRIMLER": self.units.as_posix(), "GHOST_BELLEK": run.as_posix(),
            "DISK": str(self.disk), "PATH": os.pathsep.join([str(tools), str(Path(SH).parent), os.environ["PATH"]]),
            "PYTHONDONTWRITEBYTECODE": "1", "HUB_HOST": "127.0.0.1", "HUB_BROWSER_PORT": "0",
        }
        self.tools, self.run = tools, run
        self.addCleanup(self._sh, "-c", "systemctl stop")
        # The old hub, running, with a licence and a clip.
        (self.hub / "hub_server.py").write_text(OLD_HUB, encoding="utf-8")
        (self.hub / ".env").write_text(
            f"HUB_PORT={self.port}\nHUB_ADMIN_PASSWORD=cok-gizli\nGHOST_LICENSE_PRIVATE_KEY_HEX={'12' * 32}\n", encoding="utf-8", newline="\n"
        )
        self.old_unit = f"[Service]\nEnvironment=GEMINI_API_KEY=birimdeki-anahtar\nExecStart={(tools / "python3").as_posix()} {self.hub.as_posix()}/hub_server.py\n"
        (self.units / "ghost-hub.service").write_text(self.old_unit, encoding="utf-8", newline="\n")
        db = sqlite3.connect(self.hub / "data" / "hub.db")
        db.execute("CREATE TABLE licenses (license_id TEXT PRIMARY KEY, license_key TEXT NOT NULL DEFAULT '', store_name TEXT NOT NULL DEFAULT '', email TEXT NOT NULL DEFAULT '', tier TEXT NOT NULL DEFAULT 'PRO', max_cameras INTEGER NOT NULL DEFAULT 8, expires_ymd TEXT NOT NULL DEFAULT '20991231', hwid TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'active', daily_vlm_limit INTEGER NOT NULL DEFAULT 250, revoke_reason TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL DEFAULT 0.0, updated_at REAL NOT NULL DEFAULT 0.0)")
        db.execute("INSERT INTO licenses (license_id, store_name) VALUES ('ABC123', 'Eski Market')")
        db.commit()
        db.close()
        self._sh("-c", "systemctl start")
        # Wait briefly for the simulated OLD_HUB process to bind its port on slower CI runners
        import time
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                self._health("http")
                break
            except OSError:
                time.sleep(0.1)

    @staticmethod
    def _tool(path: Path, line: str) -> None:
        path.write_text(f"#!/bin/sh\n{line}\n", encoding="utf-8", newline="\n")
        path.chmod(0o755)

    def _sh(self, *args: str, say: str = "") -> subprocess.CompletedProcess:
        return subprocess.run([SH, *args], env=self.env, input=say, capture_output=True, text=True, encoding="utf-8", timeout=120)

    def _install(self) -> subprocess.CompletedProcess:
        package = self.disk / "paket"
        shutil.copytree(HERE, package, ignore=NOT_SENT, dirs_exist_ok=True)
        return self._sh((package / "kur.sh").as_posix())

    def _health(self, scheme: str = "https") -> dict:
        line = ssl.create_default_context()
        line.check_hostname, line.verify_mode = False, ssl.CERT_NONE
        with urllib.request.urlopen(f"{scheme}://127.0.0.1:{self.port}/health", timeout=5, context=line) as r:
            return json.load(r)

    def _readable(self) -> str:
        return "\n".join(p.read_bytes().decode("latin-1") for p in self.disk.rglob("*") if p.is_file() and "acilan" not in p.parts)

    def test_an_update_encrypts_everything_and_leaves_no_plain_copy(self) -> None:
        self.assertEqual(self._health("http")["version"], "eski")
        done = self._install()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("ve ayarlar artik sifreli", done.stdout)
        self.assertNotIn("DIKKAT", done.stdout)
        self.assertTrue(self._health()["tls"]["proof"])
        self.assertTrue(self._health()["vlm_ready"])  # the key from the old unit is still in use
        self.assertFalse((self.hub / ".env").exists())
        self.assertEqual(list(self.disk.glob("ghost-hub-yedek-*")), [])
        self.assertEqual(list(self.run.iterdir()), [])
        left = self._readable()
        for secret in ("cok-gizli", "birimdeki-anahtar", "Eski Market", "12" * 32):
            self.assertFalse(secret in left, secret)

        # The same package once more: the data key stays, so the data stay readable.
        again = self._install()
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
        self.assertTrue(self._health()["tls"]["proof"])

        # One setting changed later.
        names = self._sh((self.hub / "ayar.sh").as_posix())
        self.assertIn("GEMINI_API_KEY", names.stdout.split())
        self.assertNotIn("birimdeki-anahtar", names.stdout)
        changed = self._sh((self.hub / "ayar.sh").as_posix(), "GEMINI_API_KEY", say="\n")
        self.assertIn("TAMAM", changed.stdout, changed.stderr)
        self._sh("-c", "sleep 2")
        self.assertFalse(self._health()["vlm_ready"])
        self.assertIn("OLMADI", self._sh((self.hub / "ayar.sh").as_posix(), "bozuk ad", say="x\n").stdout)

    def test_a_new_version_that_does_not_run_changes_nothing(self) -> None:
        before = {p.name: p.read_bytes() for p in self.hub.iterdir() if p.is_file()}
        data = (self.hub / "data" / "hub.db").read_bytes()
        shutil.copytree(HERE, self.disk / "paket", ignore=NOT_SENT)
        server = self.disk / "paket" / "hub_server.py"
        server.write_text(server.read_text(encoding="utf-8").replace("def main() -> None:\n", "def main() -> None:\n    raise SystemExit('bozuk surum')\n"), encoding="utf-8")
        done = self._sh((self.disk / "paket" / "kur.sh").as_posix())
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("Eski surum yeniden calisiyor", done.stdout)
        self.assertEqual(self._health("http")["version"], "eski")
        self.assertEqual({n: (self.hub / n).read_bytes() for n in before}, before)
        self.assertEqual((self.hub / "data" / "hub.db").read_bytes(), data)
        self.assertEqual((self.units / "ghost-hub.service").read_text(encoding="utf-8"), self.old_unit)
        self.assertFalse((self.hub / "ayar.cred").exists())

    @unittest.skipUnless(os.name == "nt", "PowerShell")
    def test_the_one_command_from_windows(self) -> None:
        decode = "import base64, sys; sys.stdout.buffer.write(base64.b64decode(sys.stdin.buffer.read()))"
        self._tool(self.tools / "base64", f"exec python3 -c '{decode}'")
        pretend = f"""
            function Read-Host {{ 'H' }}
            function curl.exe {{ '{{"ok": true, "tls": {{"proof": "x"}}}}' }}
            function ssh.exe {{ $input | & '{SH}' -c $args[-1] }}
            & '{HERE / "SUNUCUYU-YUKLE.ps1"}'"""
        done = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", pretend],
            env=self.env, stdin=subprocess.DEVNULL, capture_output=True, timeout=120,
        )
        said = done.stdout.decode("utf-8", "replace")
        self.assertIn("ve ayarlar artik sifreli", said, done.stderr)
        self.assertIn("https://93.177.102.28/", said)
        self.assertTrue(self._health()["tls"]["proof"])

    def test_without_systemd_creds_the_settings_stay_in_a_file(self) -> None:
        (self.tools / "systemd-creds").unlink()
        done = self._install()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("systemd-creds yok", done.stdout)
        text = (self.hub / ".env").read_text(encoding="utf-8")
        self.assertIn("HUB_DATA_KEY=", text)
        self.assertNotIn("cok-gizli", text)
        self.assertTrue(self._health()["ok"])


if __name__ == "__main__":
    unittest.main()
