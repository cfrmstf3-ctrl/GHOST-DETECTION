#!/usr/bin/env bash
set -euo pipefail

# Ghost Detection Pro v2.3.0 — Linux One-Command Installer (Ubuntu/Debian/Fedora/Arch)
# Runs 100% locally on CPU/GPU; mobile access works via browser QR (no Android APK needed).

REPO_URL="https://github.com/gezgin1314/GHOST-DETECTION.git"
INSTALL_DIR="${GHOST_INSTALL_DIR:-$HOME/.local/share/ghost-detection}"
DATA_DIR="${GHOST_DATA_DIR:-$HOME/.local/share/ghost-detection-data}"
PORT="${GHOST_PORT:-8080}"

echo "============================================================"
echo "  Ghost Detection Pro v2.3.0 — Linux Kurulum Yardimcisi"
echo "============================================================"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[HATA] python3 bulunamadi. Lutfen Python 3.10+ kurun:"
  echo "  Ubuntu/Debian: sudo apt update && sudo apt install -y python3 python3-venv python3-pip git ffmpeg libgl1"
  echo "  Fedora:        sudo dnf install -y python3 python3-pip git ffmpeg mesa-libGL"
  echo "  Arch:          sudo pacman -S --noconfirm python git ffmpeg"
  exit 1
fi

if ! command -v git >/dev/null 2>&1; then
  echo "[HATA] git bulunamadi. Lutfen git kurup tekrar deneyin."
  exit 1
fi

mkdir -p "$DATA_DIR"

if [ -d "$INSTALL_DIR/.git" ]; then
  echo "[1/4] Mevcut kurulum guncelleniyor: $INSTALL_DIR"
  git -C "$INSTALL_DIR" pull --ff-only || true
else
  echo "[1/4] Depo indiriliyor: $REPO_URL"
  rm -rf "$INSTALL_DIR"
  git clone --depth 1 "$REPO_URL" "$INSTALL_DIR"
fi

ENGINE_DIR="$INSTALL_DIR/GHOST DETECTION/ai_engine"
if [ ! -f "$ENGINE_DIR/server.py" ]; then
  echo "[HATA] ai_engine/server.py bulunamadi: $ENGINE_DIR"
  exit 1
fi

echo "[2/4] Python sanal ortami ve kutuphaneler kuruluyor..."
python3 -m venv "$ENGINE_DIR/.venv"
# shellcheck disable=SC1091
source "$ENGINE_DIR/.venv/bin/activate"
pip install --upgrade pip wheel >/dev/null
pip install \
  fastapi uvicorn[standard] python-multipart pydantic \
  opencv-python-headless numpy scipy scikit-learn joblib \
  openvino onnxruntime pyzmq psutil requests

echo "[3/4] Baslatici komut ve systemd kullanici servisi olusturuluyor..."
BIN_DIR="$HOME/.local/bin"
mkdir -p "$BIN_DIR"
cat > "$BIN_DIR/ghost-detection" <<EOF
#!/usr/bin/env bash
export GHOST_DATA_DIR="$DATA_DIR"
cd "$ENGINE_DIR"
exec "$ENGINE_DIR/.venv/bin/python" "$ENGINE_DIR/server.py" "\${1:-$PORT}"
EOF
chmod +x "$BIN_DIR/ghost-detection"

if command -v systemctl >/dev/null 2>&1; then
  SVC_DIR="$HOME/.config/systemd/user"
  mkdir -p "$SVC_DIR"
  cat > "$SVC_DIR/ghost-detection.service" <<EOF
[Unit]
Description=Ghost Detection Pro AI Store Security Engine
After=network-online.target

[Service]
Type=simple
Environment=GHOST_DATA_DIR=$DATA_DIR
WorkingDirectory=$ENGINE_DIR
ExecStart=$ENGINE_DIR/.venv/bin/python $ENGINE_DIR/server.py $PORT
Restart=always
RestartSec=5

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload || true
  systemctl --user enable --now ghost-detection.service || true
fi

echo "[4/4] Kurulum tamamlandi!"
echo ""
echo "  Yonetim Paneli:   http://localhost:$PORT"
echo "  Kurulum Sihirbazi: http://localhost:$PORT/setup"
echo "  Manuel Baslatma:  $BIN_DIR/ghost-detection"
echo "  Servis Durumu:    systemctl --user status ghost-detection.service"
echo ""
echo "Not: Telefon bildirimi icin APK gerekmez; paneldeki QR kodu telefon tarayicisiyla okutmaniz yeterlidir."
