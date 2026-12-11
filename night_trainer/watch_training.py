#!/usr/bin/env python3
"""Live ANSI Terminal Dashboard for Ghost Detection Pro Overnight RTX 5060 Training.
Closing this viewer (Ctrl+C or closing the window) NEVER stops the background trainer!
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

NIGHT_DIR = Path(__file__).resolve().parent
STATUS_PATH = NIGHT_DIR / "status.json"
LOG_PATH = NIGHT_DIR / "overnight.log"
CACHE_DIR = NIGHT_DIR / "cache"

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
MAGENTA = "\033[95m"
WHITE = "\033[97m"


def _bar(pct: float, width: int = 24, color: str = GREEN) -> str:
    pct = max(0.0, min(100.0, pct))
    filled = int(round(pct / 100.0 * width))
    return f"{color}{'█' * filled}{DIM}{'░' * (width - filled)}{RESET}"


def _cmd_out(cmd: list[str], timeout: float = 2.0) -> str:
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout, text=True).strip()
    except Exception:
        return ""


def _dir_size_mb(p: Path) -> float:
    if not p.is_dir():
        return 0.0
    total = 0
    for f in p.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            pass
    return total / (1024.0 * 1024.0)


def _count_files(p: Path, pattern: str = "*.npy") -> int:
    if not p.is_dir():
        return 0
    return sum(1 for _ in p.glob(pattern))


def render() -> str:
    cols = shutil.get_terminal_size((110, 36)).columns
    w = max(78, min(124, cols - 2))
    sep = f"{DIM}{'─' * w}{RESET}"

    svc_active = _cmd_out(["systemctl", "--user", "is-active", "ghost-night-trainer.service"]) == "active"
    inhibit_on = "GhostDetection-NightTrain" in _cmd_out(["systemd-inhibit", "--list"])

    gpu_raw = _cmd_out([
        "nvidia-smi",
        "--query-gpu=name,temperature.gpu,memory.used,memory.total,utilization.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ])
    gpu_name, gpu_temp, vram_u, vram_t, gpu_u, gpu_w = "RTX 5060", 0, 0, 8151, 0, "0"
    if gpu_raw:
        parts = [x.strip() for x in gpu_raw.split(",")]
        if len(parts) >= 6:
            gpu_name, gpu_temp, vram_u, vram_t, gpu_u, gpu_w = (
                parts[0], int(float(parts[1])), int(float(parts[2])), int(float(parts[3])), int(float(parts[4])), parts[5]
            )

    mem_tot, mem_avail = 23.0, 12.0
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemTotal:"):
                mem_tot = int(ln.split()[1]) / (1024.0 * 1024.0)
            elif ln.startswith("MemAvailable:"):
                mem_avail = int(ln.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    mem_used = max(0.0, mem_tot - mem_avail)

    cg_raw = _cmd_out(["systemctl", "--user", "show", "ghost-night-trainer.service", "-p", "MemoryCurrent", "--value"])
    cg_gb = (int(cg_raw) / (1024.0 ** 3)) if cg_raw.isdigit() else 0.0
    disk_free = shutil.disk_usage(str(NIGHT_DIR)).free / (1024.0 ** 3)

    st = {}
    if STATUS_PATH.is_file():
        try:
            st = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            st = {}

    tr_sk = _count_files(CACHE_DIR / "skeletons" / "train")
    ho_sk = _count_files(CACHE_DIR / "skeletons" / "holdout")
    tr_tb = _count_files(CACHE_DIR / "tubes" / "train")
    hn_yo = _count_files(CACHE_DIR / "yolo_hn" / "images", "*.jpg")

    raw_mb = _dir_size_mb(CACHE_DIR / "raw_downloads")
    raw_extra = f"  {YELLOW}[Aktif Indirme: {raw_mb:.0f} MB]{RESET}" if raw_mb > 1.0 else ""

    best = st.get("best") or {}
    now_s = time.strftime("%H:%M:%S")
    svc_badge = f"{GREEN}{BOLD}● AKTIF{RESET}" if svc_active else f"{RED}{BOLD}● DURDU{RESET}"
    inh_badge = f"{GREEN}UYKU ENGELI ACIK{RESET}" if inhibit_on else f"{YELLOW}UYKU ENGELI KAPALI{RESET}"

    vram_pct = 100.0 * vram_u / max(1, vram_t)
    cg_pct = 100.0 * cg_gb / 7.0
    t_col = GREEN if gpu_temp < 70 else (YELLOW if gpu_temp < 80 else RED)

    lines = [
        f"{CYAN}{BOLD}  GHOST DETECTION PRO — CANLI GECE EGITIM EKRANI (4 MODEL OTONOM){RESET}   {DIM}{now_s}{RESET}",
        sep,
        f"  Servis: {svc_badge}   |   {inh_badge}   |   Tur: {BOLD}{WHITE}#{st.get('round', 0)}{RESET}   |   Bos Disk: {CYAN}{disk_free:.1f} GB{RESET}",
        f"  Asama : {MAGENTA}{BOLD}{st.get('stage', '-')}{RESET}  {WHITE}{st.get('detail', '')}{RESET}{raw_extra}",
        sep,
        f"  {BOLD}GPU{RESET} ({gpu_name})  [{_bar(gpu_u, 20, CYAN)}] {gpu_u:3d}%   |  VRAM: {vram_u:4d}/{vram_t} MiB ({vram_pct:4.1f}%)  |  {t_col}{gpu_temp}°C{RESET}  |  {gpu_w}W",
        f"  {BOLD}RAM{RESET} (Egitim CGroup) [{_bar(cg_pct, 20, GREEN if cg_gb < 5.0 else YELLOW)}] {cg_gb:4.2f}/7.00 GB  |  Sistem Bos RAM: {GREEN if mem_avail > 6 else RED}{mem_avail:.2f} GB{RESET} / {mem_tot:.1f} GB (Antigravity Guvende)",
        sep,
        f"  {BOLD}VERI HAVUZU:{RESET}  Egitim: {CYAN}{tr_sk}{RESET} iskelet, {CYAN}{tr_tb}{RESET} video tupu  |  Holdout (Korunan): {CYAN}{ho_sk}{RESET}  |  Zor-Negatif YOLO: {YELLOW}{hn_yo}{RESET} kare",
        f"  {BOLD}ISLENEN SETLER:{RESET} {DIM}{', '.join(st.get('datasets_ingested') or []) or 'hazirlaniyor...'}{RESET}",
        sep,
        f"  {BOLD}4 MODEL EN IYI GORULMEMIS KAMERA SKORLARI (Yalnizca Rekor Kirarsa Canliya Alinir):{RESET}",
        f"    1) {WHITE}skeleton_stgcn_action.onnx{RESET}      : F1={GREEN}{best.get('stgcn_unseen_f1', 0.0):.4f}{RESET}  |  Recall={best.get('stgcn_unseen_recall', 0.0):.3f}  |  FPR={best.get('stgcn_unseen_fpr', 1.0):.3f}",
        f"    2) {WHITE}temporal_action_model_int8.onnx{RESET} : F1={GREEN}{best.get('temporal_unseen_f1', 0.0):.4f}{RESET}  |  Recall={best.get('temporal_unseen_recall', 0.0):.3f}  |  FPR={best.get('temporal_unseen_fpr', 1.0):.3f}",
        f"    3) {WHITE}multimodal_ensemble.joblib{RESET}      : F1={GREEN}{best.get('mm_unseen_f1', 0.0):.4f}{RESET}  |  Recall={best.get('mm_unseen_recall', 0.0):.3f}  |  FPR={best.get('mm_unseen_fpr', 1.0):.3f}",
        f"    4) {WHITE}shoplifting_model.pt (YOLO HN){RESET}  : mAP50={GREEN}{best.get('yolo_best_map50', 0.0):.4f}{RESET}",
        sep,
        f"  {BOLD}CANLI EGITIM GUNLUGU (overnight.log):{RESET}",
    ]

    if LOG_PATH.is_file():
        try:
            tail = LOG_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()[-12:]
            for ln in tail:
                if "[TERFI!]" in ln:
                    lines.append(f"  {GREEN}{BOLD}{ln[:w]}{RESET}")
                elif "[WARN]" in ln or "[HATA" in ln:
                    lines.append(f"  {YELLOW}{ln[:w]}{RESET}")
                else:
                    lines.append(f"  {DIM}{ln[:w]}{RESET}")
        except Exception:
            pass

    lines.append(sep)
    lines.append(f"  {DIM}Bu pencereyi kapatmak (Ctrl+C) egitimi DURDURMAZ. Durdurmak icin: ./night_trainer/stop_overnight.sh{RESET}")
    return "\033[H\033[J" + "\n".join(lines)


def main() -> None:
    try:
        while True:
            sys.stdout.write(render())
            sys.stdout.flush()
            time.sleep(2.0)
    except KeyboardInterrupt:
        print("\nIzleme ekrani kapatildi (arka plandaki egitim calismaya devam ediyor).")


if __name__ == "__main__":
    main()
