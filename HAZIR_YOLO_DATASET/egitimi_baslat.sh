#!/usr/bin/env bash
# Ghost Detection — Linux / RTX 5060 / Ryzen 9
# Kullanim:  bash egitimi_baslat.sh
# Elektrik kesilirse ayni komut kaldigi epoch'tan devam eder.

set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

echo "========================================================"
echo "  GHOST DETECTION — RTX 5060 Linux egitimi"
echo "  Siniflar: normal / suspicious / shoplifting"
echo "========================================================"

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi yok. Once NVIDIA surucusunu kur (RTX 5060 icin 570 veya daha yeni)."
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if ! command -v python3 >/dev/null 2>&1; then
    echo "python3 yok. Kur: sudo apt install python3 python3-venv python3-pip"
    exit 1
fi

if [[ ! -x .venv_gpu/bin/python ]]; then
    echo "[1/2] Sanal ortam ve CUDA 12.8 PyTorch kuruluyor (ilk sefer, birkac dakika)..."
    python3 -m venv .venv_gpu
    .venv_gpu/bin/pip install --upgrade pip
    .venv_gpu/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    .venv_gpu/bin/pip install -U ultralytics
fi

if ! .venv_gpu/bin/python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"; then
    echo "PyTorch CUDA gormuyor, cu128 surumu yeniden kuruluyor..."
    .venv_gpu/bin/pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[2/2] Egitim basliyor..."
exec .venv_gpu/bin/python -u train_5060.py "$@"
