#!/usr/bin/env bash
# Ghost Detection Pro — Linux Cross-Signing Helper (Authenticode PE/EXE)
# Supports:
#   1. PFX / P12 certificate via osslsigncode or jsign
#   2. SSL.com eSigner / Cloud HSM via jsign
#
# Usage:
#   ./scripts/sign_linux.sh dist/GhostDetection_Setup.exe /path/to/cert.pfx "$PFX_PASS"
#   ./scripts/sign_linux.sh --verify dist/GhostDetection_Setup.exe
set -euo pipefail

TSA_PRIMARY="http://timestamp.digicert.com"
TSA_FALLBACK="http://time.certum.pl"
APP_NAME="Ghost Detection Pro"
APP_URL="https://cfrmstf3-ctrl.github.io/GHOST-DETECTION/"

if [[ "${1:-}" == "--verify" ]]; then
    TARGET="${2:?Hedef EXE yolu gerekli}"
    if command -v osslsigncode >/dev/null 2>&1; then
        osslsigncode verify -in "$TARGET"
    else
        echo "Dogrulama icin osslsigncode kurun (Arch: sudo pacman -S osslsigncode | Ubuntu: sudo apt install osslsigncode)"
        exit 1
    fi
    exit 0
fi

TARGET="${1:?Kullanim: $0 <target.exe> <cert.pfx> [password]}"
PFX_PATH="${2:?PFX dosya yolu gerekli}"
PFX_PASS="${3:-${GHOST_SIGN_PFX_PASSWORD:-}}"

if [[ ! -f "$TARGET" ]]; then
    echo "HATA: Dosya bulunamadi: $TARGET" >&2
    exit 2
fi
if [[ ! -f "$PFX_PATH" ]]; then
    echo "HATA: PFX bulunamadi: $PFX_PATH" >&2
    exit 2
fi

TMP_OUT="${TARGET}.signed.tmp"
rm -f "$TMP_OUT"

if command -v osslsigncode >/dev/null 2>&1; then
    echo "[sign_linux] osslsigncode ile imzalaniyor: $TARGET"
    PASS_ARGS=()
    [[ -n "$PFX_PASS" ]] && PASS_ARGS=(-pass "$PFX_PASS")
    if ! osslsigncode sign \
        -pkcs12 "$PFX_PATH" "${PASS_ARGS[@]}" \
        -n "$APP_NAME" -i "$APP_URL" \
        -h sha256 -ts "$TSA_PRIMARY" \
        -in "$TARGET" -out "$TMP_OUT"; then
        echo "[sign_linux] Birincil TSA basarisiz, yedek TSA deneniyor ($TSA_FALLBACK)..."
        osslsigncode sign \
            -pkcs12 "$PFX_PATH" "${PASS_ARGS[@]}" \
            -n "$APP_NAME" -i "$APP_URL" \
            -h sha256 -ts "$TSA_FALLBACK" \
            -in "$TARGET" -out "$TMP_OUT"
    fi
    mv "$TMP_OUT" "$TARGET"
    osslsigncode verify -in "$TARGET"
    echo "[sign_linux] BASARILI: $TARGET imzalandi."
elif command -v jsign >/dev/null 2>&1; then
    echo "[sign_linux] jsign ile imzalaniyor: $TARGET"
    jsign --keystore "$PFX_PATH" --storetype PKCS12 --storepass "$PFX_PASS" \
        --alg SHA-256 --tsaurl "$TSA_PRIMARY" \
        --name "$APP_NAME" --url "$APP_URL" "$TARGET"
    echo "[sign_linux] BASARILI: $TARGET imzalandi."
else
    echo "HATA: osslsigncode veya jsign kurulu degil." >&2
    echo "Kurulum (Arch/CachyOS): sudo pacman -S osslsigncode" >&2
    echo "Kurulum (Ubuntu/Debian): sudo apt install osslsigncode" >&2
    exit 1
fi
