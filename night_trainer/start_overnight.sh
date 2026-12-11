#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="/home/kpojk/Masaüstü/ghost_5060/HAZIR_YOLO_DATASET/.venv_gpu/bin/python"
UNIT_NAME="ghost-night-trainer"

rm -f "$DIR/STOP"

# Cleanly stop any prior instance
systemctl --user stop "${UNIT_NAME}.service" 2>/dev/null || true
systemctl --user reset-failed "${UNIT_NAME}.service" 2>/dev/null || true

# Launch as a detached transient systemd --user service:
#  - Survives terminal/shell exit cleanly
#  - Hard kernel RAM cgroup cap (MemoryHigh=5G, MemoryMax=7G) -> Antigravity IDE CANNOT OOM!
#  - CPUQuota=800% (8/24 cores), Nice=15, idle IO -> desktop & IDE stay silky smooth
#  - Restart=on-failure (30s) -> auto-recovers overnight from transient errors
#  - systemd-inhibit -> prevents sleep/idle/lid-suspend until stop_overnight.sh is run!
systemd-run --user \
  --unit="$UNIT_NAME" \
  --description="Ghost Detection Pro Overnight Autonomous RTX 5060 Trainer" \
  --working-directory="$DIR" \
  -p MemoryHigh=5G \
  -p MemoryMax=7G \
  -p CPUQuota=800% \
  -p Nice=15 \
  -p IOSchedulingClass=idle \
  -p Restart=on-failure \
  -p RestartSec=30 \
  -p TimeoutStopSec=10 \
  -p KillMode=control-group \
  -p StandardOutput="append:$DIR/launcher.log" \
  -p StandardError="append:$DIR/launcher.log" \
  /usr/bin/systemd-inhibit \
    --what=sleep:idle:handle-lid-switch \
    --who="GhostDetection-NightTrain" \
    --why="Gece boyu otonom RTX 5060 yapay zeka egitimi" \
    --mode=block \
    "$VENV_PY" -u "$DIR/overnight_trainer.py"

sleep 2
systemctl --user status "${UNIT_NAME}.service" --no-pager | head -n 18
