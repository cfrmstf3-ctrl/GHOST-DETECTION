#!/usr/bin/env bash
# Ek veri setleri. Ana hirsizlik egitiminden ayri.
# Kullanim, zip acildiktan sonra:
#   cd HAZIR_YOLO_DATASET
#   bash ek_egitimi_baslat.sh
# ek_veri klasoru bu klasorun yaninda olmali.

set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

echo "========================================================"
echo "  EK EGITIM — market urunleri + CCTV poz"
echo "  ghost_5060 modeline dokunmaz"
echo "========================================================"

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi yok. Once NVIDIA surucusunu kur."
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if ! command -v python3 >/dev/null 2>&1; then
    echo "python3 yok. Kur: sudo apt install python3 python3-venv python3-pip"
    exit 1
fi

if [[ ! -x .venv_gpu/bin/python ]]; then
    echo "Sanal ortam kuruluyor..."
    python3 -m venv .venv_gpu
    .venv_gpu/bin/pip install --upgrade pip
    .venv_gpu/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    .venv_gpu/bin/pip install -U ultralytics
fi

if ! .venv_gpu/bin/python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"; then
    .venv_gpu/bin/pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec .venv_gpu/bin/python -u train_ek.py "$@"
