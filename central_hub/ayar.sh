#!/bin/sh
# Hub'in ayarlari sifreli durur. Bu betik onlarin adlarini gosterir ya da birini degistirir:
#
#   /opt/ghost-hub/ayar.sh                      hangi ayarlar var (degerlerini gostermez)
#   /opt/ghost-hub/ayar.sh GEMINI_API_KEY       yeni degeri sorar, sifreler, hub'i yeniden baslatir
#   /opt/ghost-hub/ayar.sh HUB_ADMIN_PASSWORD   panel sifresi (yalniz ozeti saklanir)
set -u
umask 077

KLASOR=${GHOST_KLASOR:-/opt/ghost-hub}
BIRIMLER=${GHOST_BIRIMLER:-/etc/systemd/system}
BELLEK=${GHOST_BELLEK:-/run}
AYAR=ghost-hub-ayar
GIZLI=$KLASOR/ayar.cred
BIRIM=$(grep -ls "$KLASOR" "$BIRIMLER"/*.service 2>/dev/null | head -n 1)
[ -n "$BIRIM" ] || { echo "OLMADI: hub bu sunucuda kurulu degil"; exit 1; }
PY=$(sed -n 's/^ExecStart=\([^ ]*\).*/\1/p' "$BIRIM" | head -n 1)

oku() { if [ -f "$GIZLI" ]; then systemd-creds decrypt --name=$AYAR "$GIZLI" -; else cat "$KLASOR/.env"; fi; }

if [ $# = 0 ]; then
  oku | "$PY" "$KLASOR/hub_vault.py" adlar
  exit $?
fi

YENI=$(mktemp "$BELLEK/ghost.XXXXXX") || exit 1
trap 'rm -f "$YENI" "$GIZLI.yeni"; stty echo 2>/dev/null' EXIT
trap 'exit 1' HUP INT TERM
printf '%s icin yeni deger (bos birakirsan ayar silinir): ' "$1"
stty -echo 2>/dev/null
read -r DEGER
stty echo 2>/dev/null
printf '\n'
{ printf '%s\n' "$DEGER"; oku; } | "$PY" "$KLASOR/hub_vault.py" degistir "$1" > "$YENI" && grep -q '^HUB_DATA_KEY=' "$YENI" \
  || { echo "OLMADI: ayar degistirilmedi. Ad buyuk harflerle yazilir, ornek: GEMINI_API_KEY"; exit 1; }
if [ -f "$GIZLI" ]; then
  systemd-creds encrypt --name=$AYAR "$YENI" "$GIZLI.yeni" >/dev/null 2>&1 && mv "$GIZLI.yeni" "$GIZLI" \
    || { echo "OLMADI: sifrelenemedi, eski ayar duruyor"; exit 1; }
else
  cat "$YENI" > "$KLASOR/.env"
fi
systemctl restart "$(basename "$BIRIM")" && echo "TAMAM: ayar kaydedildi, hub yeniden basladi."
