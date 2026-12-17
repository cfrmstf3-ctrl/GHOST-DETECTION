#!/usr/bin/env python3
"""Eğitim günlüğünü okuyup epoch ilerlemesini terminalde canlı gösterir."""

from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

LOG = Path("/home/kpojk/Masaüstü/eğitim/hazir_50/train.log")
RESULTS = Path("/home/kpojk/Masaüstü/eğitim/hazir_50/runs/detect/egitim_50/results.csv")
PIDFILE = Path("/home/kpojk/Masaüstü/eğitim/hazir_50/train.pid")

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
PROGRESS = re.compile(
    r"(\d+)/(\d+)\s+(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+):\s+(\d+)%"
    r".*?(\d+)/(\d+)\s+([\d.]+)it/s\s+(\S+)<(\S+)"
)


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _pid() -> int:
    try:
        return int(PIDFILE.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0


def _gpu() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "ekran kartı okunamadı"
    parts = [p.strip() for p in out.split(",")]
    if len(parts) < 4:
        return out
    util, used, total, temp = parts[:4]
    return f"GPU {util}%   bellek {used}/{total} MiB   {temp}°C"


def _epochs() -> list[dict[str, str]]:
    if not RESULTS.is_file():
        return []
    try:
        with RESULTS.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError:
        return []
    return rows


def _cell(row: dict[str, str], *keys: str) -> str:
    for key in keys:
        if key in row and row[key] not in ("", None):
            try:
                return f"{float(row[key]):.3f}"
            except ValueError:
                return row[key]
    return "-"


def _bar(pct: int, width: int = 36) -> str:
    pct = max(0, min(100, pct))
    fill = int(width * pct / 100)
    return "█" * fill + "░" * (width - fill)


def _draw(progress: re.Match[str] | None, note: str) -> None:
    rows = _epochs()
    lines = ["\033[H", "\033[1mGhost Eğitim  ·  canlı epoch\033[0m", ""]
    if progress is None:
        lines.append("Epoch satırı bekleniyor…")
        lines.append("")
    else:
        epoch, total, mem, box, cls, dfl, _inst, _imgsz, pct, step, steps, speed, elapsed, eta = progress.groups()
        lines.append(f"Epoch  {epoch} / {total}     adım {step}/{steps}     {speed} adım/sn")
        lines.append(f"[{_bar(int(pct))}] {int(pct):3d}%")
        lines.append(f"süre {elapsed}    kalan {eta}    karttaki eğitim belleği {mem}")
        lines.append(f"kayıp   kutu {float(box):.3f}    sınıf {float(cls):.3f}    dfl {float(dfl):.3f}")
        lines.append("")
    lines.append(_gpu())
    state = "çalışıyor" if _alive(_pid()) else "süreç durdu"
    lines.append(f"durum  {state}")
    if note:
        lines.append(note)
    lines.append("")
    lines.append("\033[1mBiten epochlar\033[0m")
    lines.append(f"{'epoch':>5}  {'mAP50':>7}  {'mAP50-95':>9}  {'hassas':>7}  {'hatırla':>7}")
    if not rows:
        lines.append("  ilk epoch henüz bitmedi")
    else:
        for row in rows[-16:]:
            ep = row.get("epoch", "?").split(".")[0]
            lines.append(
                f"{ep:>5}  {_cell(row, 'metrics/mAP50(B)'):>7}  "
                f"{_cell(row, 'metrics/mAP50-95(B)'):>9}  "
                f"{_cell(row, 'metrics/precision(B)'):>7}  "
                f"{_cell(row, 'metrics/recall(B)'):>7}"
            )
    lines.append("")
    lines.append("Pencereyi kapatmak kaydı durdurmaz.  Ctrl+C yalnız bu izlemeyi kapatır.")
    text = "\n".join(lines)
    # Eski satırlar aşağıda kalmasın.
    width = shutil.get_terminal_size((100, 40)).lines
    extra = max(0, width - text.count("\n") - 1)
    print(text + "\n" * extra, end="", flush=True)


def main() -> None:
    os.system("printf '\\033]0;Ghost Eğitim — Epochlar\\a'")
    print("\033[?1049h\033[2J", end="", flush=True)
    offset = 0
    pending = ""
    last: re.Match[str] | None = None
    note = ""
    try:
        while True:
            if LOG.is_file():
                size = LOG.stat().st_size
                if size < offset:
                    offset = 0
                    pending = ""
                with LOG.open("rb") as handle:
                    handle.seek(offset)
                    chunk = handle.read()
                    offset = handle.tell()
                if chunk:
                    pending += chunk.decode("utf-8", "replace")
                    pending = ANSI.sub("", pending)
                    parts = re.split(r"[\r\n]", pending)
                    pending = parts.pop() if parts else ""
                    if len(pending) > 4000:
                        pending = pending[-2000:]
                    for part in parts:
                        if "out of memory" in part.lower():
                            note = "Bellek doldu. Eğitim durmuş olabilir."
                        found = PROGRESS.search(part)
                        if found:
                            last = found
                            note = ""
            _draw(last, note)
            time.sleep(0.4)
    except KeyboardInterrupt:
        pass
    finally:
        print("\033[?1049l", end="", flush=True)


if __name__ == "__main__":
    main()
