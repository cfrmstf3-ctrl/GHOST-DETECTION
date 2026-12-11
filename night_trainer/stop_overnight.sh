#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT_NAME="ghost-night-trainer"

echo "Durdurma sinyali gonderiliyor..."
touch "$DIR/STOP"
systemctl --user stop "${UNIT_NAME}.service" 2>/dev/null || true
systemctl --user reset-failed "${UNIT_NAME}.service" 2>/dev/null || true

echo "Gece egitimi durduruldu ve uyku modu engeli kaldirildi."
if [[ -f "$DIR/status.json" ]]; then
  cat "$DIR/status.json"
fi
