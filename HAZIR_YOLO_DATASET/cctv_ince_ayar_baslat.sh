#!/usr/bin/env bash
set -euo pipefail
# Normal Linux terminalinde calistir (Cursor icinden degil; 12GB bellek tavani var).
# best.pt ve shoplifting_model.pt ustune yazmaz; shoplifting_model_cctv_v1.pt uretir.
VENV="/home/kpojk/Masaüstü/ghost_5060/HAZIR_YOLO_DATASET/.venv_gpu/bin/python"
SCRIPT="/home/kpojk/Masaüstü/ghost_5060/HAZIR_YOLO_DATASET/cctv_video_set_hazirla.py"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "$VENV" "$SCRIPT" --train-only --name ghost_5060_cctv_v1 --epochs 15
