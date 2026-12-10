#!/usr/bin/env bash
set -euo pipefail
# Normal Linux terminalinde calistir (Cursor icinden degil; 12GB bellek tavani var).
# 2. asama zamansal hareket modelini (r2plus1d_18) egitir ve ai_engine/temporal_action_model.pt olarak kaydeder.
VENV="/home/kpojk/Masaüstü/ghost_5060/HAZIR_YOLO_DATASET/.venv_gpu/bin/python"
SCRIPT="/home/kpojk/Masaüstü/ghost_5060/HAZIR_YOLO_DATASET/temporal_egit.py"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "$VENV" "$SCRIPT" --train-only --epochs 15 --batch 16
