"""Ghost Detection Pro — 1-Click Delta OTA Packager & Remote Pusher (~50-300 KB).

Instead of rebuilding and reinstalling a 450 MB `.exe` for every code/UI improvement,
packages ONLY changed `.py`, `routers/*.py`, and `web_ui/*` files into a tiny delta ZIP,
syntax-verifies every Python file (`py_compile`), signs/publishes it to the Central Hub
(`POST /admin/api/ota/publish`), and optionally dispatches `ota_check` to target store(s).

Example:
  python push_delta_ota.py --version 2.7.1 --notes "Blur & POS iyilestirmesi" --push-all
  python push_delta_ota.py --version 2.7.1 --since HEAD~1 --store HWID123
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import py_compile
import ssl
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from typing import List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
AI_ENGINE_DIR = REPO_ROOT / "GHOST DETECTION" / "ai_engine"
ALLOWED_EXTS = {".py", ".html", ".js", ".css", ".json"}
EXCLUDED_PREFIXES = ("test_", "eval_", "bench_", "hizli_benchmark", "indir_test_")


def collect_delta_files(
    ai_dir: Path = AI_ENGINE_DIR,
    *,
    explicit_files: Sequence[str] = (),
    git_since: str = "",
) -> List[Tuple[Path, str]]:
    """Collect whitelisted code/UI files under `ai_engine/` for a delta OTA ZIP."""
    rels: List[str] = []
    if explicit_files:
        rels = [str(f).replace("\\", "/").strip() for f in explicit_files if str(f).strip()]
    elif git_since:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "diff", "--name-only", git_since, "HEAD"],
            text=True,
            encoding="utf-8",
        )
        prefix = "GHOST DETECTION/ai_engine/"
        for line in out.splitlines():
            clean = line.strip().replace("\\", "/")
            if clean.startswith(prefix):
                rels.append(clean[len(prefix):])
    else:
        for p in sorted(ai_dir.glob("*.py")):
            rels.append(p.name)
        for sub in ("routers", "web_ui"):
            sdir = ai_dir / sub
            if sdir.is_dir():
                for p in sorted(sdir.rglob("*")):
                    if p.is_file():
                        rels.append(p.relative_to(ai_dir).as_posix())

    picked: List[Tuple[Path, str]] = []
    seen = set()
    for r in rels:
        rel = r.lstrip("/")
        if rel.startswith("ai_engine/"):
            rel = rel[len("ai_engine/"):]
        p = Path(rel)
        if p.is_absolute() or ".." in p.parts:
            continue
        if p.suffix.lower() not in ALLOWED_EXTS:
            continue
        if len(p.parts) > 1 and p.parts[0] not in ("routers", "web_ui"):
            continue
        if len(p.parts) == 1 and p.name.startswith(EXCLUDED_PREFIXES):
            continue
        full = ai_dir / p
        if not full.is_file() or p.as_posix() in seen:
            continue
        seen.add(p.as_posix())
        picked.append((full, p.as_posix()))
    return picked


def build_delta_zip(files: Sequence[Tuple[Path, str]]) -> Tuple[bytes, str, List[str]]:
    """Compile-check every Python file and build a deterministic compressed OTA delta ZIP."""
    if not files:
        raise ValueError("OTA delta paketi icin degisen dosya bulunamadi.")
    buf = io.BytesIO()
    packed: List[str] = []
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for src, rel in files:
                if src.suffix.lower() == ".py":
                    cfile = Path(td) / (hashlib.md5(rel.encode()).hexdigest() + ".pyc")
                    py_compile.compile(str(src), cfile=str(cfile), doraise=True)
                zf.write(src, arcname=rel)
                packed.append(rel)
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    return raw, sha, packed


def publish_to_hub(
    hub_url: str,
    admin_token: str,
    version: str,
    notes: str,
    zip_bytes: bytes,
    *,
    push_store: str = "",
    push_all: bool = False,
) -> dict:
    base = hub_url.rstrip("/")
    ctx = ssl.create_default_context()
    if "93.177.102.28" in base or "127.0.0.1" in base:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

    def _post(path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Admin-Token": admin_token},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30.0, context=ctx) as resp:
            return json.loads(resp.read().decode("utf-8"))

    res = _post(
        "/admin/api/ota/publish",
        {
            "version": version,
            "release_notes": notes,
            "bundle_b64": base64.b64encode(zip_bytes).decode("ascii"),
        },
    )
    if not res.get("ok"):
        return res
    if push_store:
        res["push_store"] = _post("/admin/api/store/command", {"store_id": push_store, "command": "ota_check", "payload": {"version": version}})
    elif push_all:
        res["push_bulk"] = _post("/admin/api/store/command-bulk", {"command": "ota_check", "payload": {"version": version}, "online_only": True})
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & push signed Ghost Detection Pro delta OTA ZIP")
    ap.add_argument("--version", required=True, help="Release version tag, e.g. 2.7.1")
    ap.add_argument("--notes", default="", help="Turkish release notes")
    ap.add_argument("--since", default="", help="Git ref for delta files (e.g. HEAD~1). Omit for full lightweight code+UI pack.")
    ap.add_argument("--files", nargs="*", default=[], help="Explicit relative paths under ai_engine/")
    ap.add_argument("--hub-url", default="https://93.177.102.28", help="Central Hub URL")
    ap.add_argument("--admin-token", default="", help="Hub X-Admin-Token (or env GHOST_HUB_ADMIN_TOKEN)")
    ap.add_argument("--store", default="", help="Immediately queue ota_check to this store_id")
    ap.add_argument("--push-all", action="store_true", help="Immediately queue ota_check to all online stores")
    ap.add_argument("--out", default="", help="Optional local path to save the ZIP without uploading")
    args = ap.parse_args()

    files = collect_delta_files(explicit_files=args.files, git_since=args.since)
    raw, sha, packed = build_delta_zip(files)
    print(f"Delta OTA hazir: {len(packed)} dosya | {len(raw) / 1024:.1f} KB | SHA256={sha}")
    if args.out:
        Path(args.out).write_bytes(raw)
        print(f"Kaydedildi: {args.out}")
        return 0
    import os
    tok = args.admin_token or os.environ.get("GHOST_HUB_ADMIN_TOKEN", "")
    if not tok:
        print("Hata: --admin-token veya GHOST_HUB_ADMIN_TOKEN gerekli.", file=sys.stderr)
        return 2
    out = publish_to_hub(args.hub_url, tok, args.version, args.notes, raw, push_store=args.store, push_all=args.push_all)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
