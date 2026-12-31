#!/bin/sh
# Ghost Central Hub'i kurar ya da gunceller. Sunucuda root olarak calisir; SUNUCUYU-YUKLE.ps1 onu dosyalarla birlikte gonderir.
#
#   sh kur.sh [ADRES]      ADRES: panel icin tarayicilarin tanidigi bir sertifika da alinir (Let's Encrypt). Bu, onun
#                          sartlarini kabul etmek demektir: https://letsencrypt.org/repository/
#
# Yeni surum calismazsa ya da verilerin hepsi yerinde degilse eskisine geri doner. Hicbir sifreyi ekrana yazmaz.
set -u
umask 077
trap '' HUP PIPE   # baglanti koparsa isi yarida birakmaz

YENI=$(cd "$(dirname "$0")" && pwd)
KLASOR=${GHOST_KLASOR:-/opt/ghost-hub}
BIRIMLER=${GHOST_BIRIMLER:-/etc/systemd/system}
BELLEK=${GHOST_BELLEK:-/run}   # diske yazilmaz
ADRES=${1:-}
AYAR=ghost-hub-ayar            # hub_server.SETTINGS_NAME
DOSYALAR="hub_server.py hub_db.py db_backend.py migrate_sqlite_to_pg.py hub_tls.py hub_ui.py hub_vault.py license_crypto.py backup_hub.py enable_domain_tls.sh kur.sh ayar.sh"

yaz() { printf '%s\n' "$*"; }
dur() { yaz "OLMADI: $*"; exit 1; }

[ "$(id -u)" = 0 ] || dur "bu betik root olarak calismali"
for d in $DOSYALAR; do [ -f "$YENI/$d" ] || dur "$d pakette yok"; done

BIRIM=$(grep -ls "$KLASOR" "$BIRIMLER"/*.service 2>/dev/null | head -n 1)
BIRIM=${BIRIM:-$BIRIMLER/ghost-hub.service}
AD=$(basename "$BIRIM")
birimden() { [ -f "$BIRIM" ] && sed -n "$1" "$BIRIM"; }

PY=$(birimden 's/^ExecStart=[-@:+!]*\([^ ]*python[^ ]*\).*/\1/p' | head -n 1)
{ [ -n "$PY" ] && [ -x "$PY" ]; } || PY=$(command -v python3) || dur "python3 yok"
sifreleme_var() { "$PY" -c 'import cryptography.hazmat.primitives.ciphers.aead' 2>/dev/null; }
if ! sifreleme_var; then
  yaz "Sifreleme kutuphanesi (python3-cryptography) kuruluyor..."
  { apt-get install -y -q python3-cryptography || { apt-get update -q && apt-get install -y -q python3-cryptography; }; } >/dev/null 2>&1
  sifreleme_var || PY=$(command -v python3)
  sifreleme_var || dur "python3-cryptography kurulamadi; hicbir sey degistirilmedi"
fi
(cd "$YENI" && PYTHONDONTWRITEBYTECODE=1 "$PY" -c 'import hub_server') || dur "yeni program bu sunucuda acilmiyor; hicbir sey degistirilmedi"

ACIK=$(mktemp "$BELLEK/ghost.XXXXXX") || dur "gecici dosya acilamadi"
trap 'rm -f "$ACIK"' EXIT
trap 'exit 1' INT TERM

if [ -f "$KLASOR/.env" ]; then ayarlar() { cat "$KLASOR/.env"; }
elif [ -f "$KLASOR/ayar.cred" ]; then ayarlar() { systemd-creds decrypt --name=$AYAR "$KLASOR/ayar.cred" -; }
else dur "$KLASOR icinde ayar dosyasi (.env) yok; ornegi .env.example"
fi
if [ -f "$BIRIM" ]; then set -- "$BIRIM"; else set --; fi
{ ayarlar | "$PY" "$YENI/hub_vault.py" ayarla "$@" > "$ACIK"; } && grep -q '^HUB_DATA_KEY=' "$ACIK" || dur "ayarlar okunamadi; hicbir sey degistirilmedi"
KAPI=$(sed -n 's/^HUB_PORT=//p' "$ACIK"); KAPI=${KAPI:-80}
VERI=$(sed -n 's/^HUB_DB_PATH=//p' "$ACIK"); VERI=${VERI:-$KLASOR/data/hub.db}
VERI_KLASORU=$(dirname "$VERI")
ESKI=$KLASOR-yedek-$(date +%Y%m%d-%H%M%S)
ESKI_VERI=$ESKI/veri/$(basename "$VERI")

cevap() {  # $1: https ya da http; 0: calisiyor, 3: calisiyor ama magazalar bu sunucuyu taniyamaz
  "$PY" - "$1" "$KAPI" <<'EOF' 2>/dev/null
import json, ssl, sys, urllib.request
line = ssl.create_default_context()
line.check_hostname, line.verify_mode = False, ssl.CERT_NONE  # bu sunucunun kendisi
with urllib.request.urlopen(f"{sys.argv[1]}://127.0.0.1:{sys.argv[2]}/health", timeout=5, context=line) as r:
    said = json.load(r)
if not said.get("ok"):
    sys.exit(1)
sys.exit(0 if sys.argv[1] == "http" or (said.get("tls") or {}).get("proof") else 3)
EOF
}
bekle() {
  for n in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    cevap "$1"; SONUC=$?
    case $SONUC in 0|3) return $SONUC;; esac
    sleep 1
  done
  return 1
}

geri_don() {
  trap '' INT TERM
  yaz "OLMADI: $1"
  yaz "Eski surume donuluyor..."
  journalctl -u "$AD" -n 15 --no-pager 2>/dev/null
  systemctl stop "$AD"
  rm -f "$VERI" "$VERI-wal" "$VERI-shm" "$KLASOR/ayar.cred"
  for y in "$ESKI"/veri/*; do [ -f "$y" ] && cp -p "$y" "$VERI_KLASORU/"; done
  for y in "$ESKI"/program/* "$ESKI"/program/.env; do [ -f "$y" ] && cp -p "$y" "$KLASOR/"; done
  if [ -f "$ESKI/$AD" ]; then cp -p "$ESKI/$AD" "$BIRIM"; else rm -f "$BIRIM"; fi
  systemctl daemon-reload
  systemctl start "$AD"
  if bekle http; then yaz "Eski surum yeniden calisiyor. Yedek: $ESKI"; else yaz "DIKKAT: eski surum da cevap vermiyor. Yedek: $ESKI"; fi
  exit 1
}

yaz "Yedek aliniyor; hub kisa bir sure duruyor..."
systemctl stop "$AD" 2>/dev/null
mkdir -p "$KLASOR" "$VERI_KLASORU/acme" "$ESKI/program" "$ESKI/veri"
for e in "$KLASOR"/*.py "$KLASOR"/*.sh "$KLASOR/.env" "$KLASOR/ayar.cred"; do [ -f "$e" ] && cp -p "$e" "$ESKI/program/"; done
for e in "$VERI" "$VERI-wal" "$VERI-shm"; do [ -f "$e" ] && cp -p "$e" "$ESKI/veri/"; done
[ -f "$BIRIM" ] && cp -p "$BIRIM" "$ESKI/$AD"
if { [ -f "$VERI" ] && ! cmp -s "$VERI" "$ESKI_VERI"; } || { [ -f "$BIRIM" ] && ! cmp -s "$BIRIM" "$ESKI/$AD"; }; then
  systemctl start "$AD"
  dur "yedek alinamadi (disk dolu olabilir); hicbir sey degistirilmedi"
fi
trap 'geri_don "yarida kesildi"' INT TERM

for d in $DOSYALAR; do cp "$YENI/$d" "$KLASOR/$d" || geri_don "$d kopyalanamadi"; done

# Ayarlar (Gemini anahtari, lisans imza anahtari, yonetici sifresi, veri anahtari) yalniz bu makinede acilabilen bir dosyada.
GIZLI=
if command -v systemd-creds >/dev/null 2>&1 \
  && systemd-creds encrypt --name=$AYAR "$ACIK" "$KLASOR/ayar.cred" >/dev/null 2>&1 \
  && [ "$(systemd-creds decrypt --name=$AYAR "$KLASOR/ayar.cred" - 2>/dev/null | cksum)" = "$(cksum < "$ACIK")" ]; then
  GIZLI="LoadCredentialEncrypted=$AYAR:$KLASOR/ayar.cred"
else
  rm -f "$KLASOR/ayar.cred"
  cat "$ACIK" > "$KLASOR/.env" || geri_don "ayarlar yazilamadi"
fi

KIM=$(birimden '/^\(User\|Group\|AmbientCapabilities\)=/p')
cat > "$BIRIM" <<EOF || geri_don "servis dosyasi yazilamadi"
[Unit]
Description=Ghost Central Hub
Wants=network-online.target
After=network-online.target

[Service]
WorkingDirectory=$KLASOR
ExecStart=$PY $KLASOR/hub_server.py
Restart=always
RestartSec=3
$KIM
$GIZLI
UMask=0077
NoNewPrivileges=yes
PrivateTmp=yes
ProtectHome=yes
ProtectSystem=full

[Install]
WantedBy=multi-user.target
EOF
chmod 644 "$BIRIM"
KIM=$(birimden 's/^User=//p' | head -n 1)
[ -n "$KIM" ] && chown -R "$KIM": "$KLASOR" "$VERI_KLASORU"

yaz "Yeni surum baslatiliyor..."
systemctl daemon-reload
systemctl enable "$AD" >/dev/null 2>&1
systemctl restart "$AD"
bekle https; SONUC=$?
[ $SONUC = 1 ] && geri_don "yeni surum cevap vermiyor"
if [ -f "$ESKI_VERI" ]; then
  "$PY" "$KLASOR/hub_db.py" "$ESKI_VERI" "$VERI" < "$ACIK" || geri_don "sifrelenen veriler eskisiyle ayni degil"
fi
trap 'exit 1' INT TERM

# Calisiyor: sifresiz kopyalara gerek kalmadi.
sil() { for f in "$@"; do [ -f "$f" ] && { shred -u "$f" 2>/dev/null || rm -f "$f"; }; done; }
[ -n "$GIZLI" ] && sil "$KLASOR/.env"
sil "$ESKI"/veri/* "$ESKI/program/.env" "$ESKI/$AD"
rm -rf "$ESKI"
find "$KLASOR" -maxdepth 1 -type f -exec chmod 600 {} +
chmod 700 "$KLASOR" "$VERI_KLASORU" "$KLASOR/kur.sh" "$KLASOR/ayar.sh"
if command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -q 'Status: active'; then ufw allow 443/tcp >/dev/null; fi

yaz "TAMAM: baglantilar, videolar, musteri bilgileri${GIZLI:+ ve ayarlar} artik sifreli."
[ -z "$GIZLI" ] && yaz "Not: bu sunucuda systemd-creds yok; ayarlar yalniz root'un okuyabildigi $KLASOR/.env dosyasinda."
[ $SONUC = 3 ] && yaz "DIKKAT: ayarlarda GHOST_LICENSE_PRIVATE_KEY_HEX yok. Magazalar bu sunucunun gercek oldugunu anlayamaz ve ona resim gondermez."

if [ -n "$ADRES" ]; then
  yaz "Panel icin tarayici sertifikasi aliniyor (Let's Encrypt)..."
  [ -x /snap/bin/certbot ] || snap install --classic certbot >/dev/null 2>&1
  if /snap/bin/certbot certonly --non-interactive --agree-tos --register-unsafely-without-email --preferred-profile shortlived \
    --webroot --webroot-path "$VERI_KLASORU/acme" --ip-address "$ADRES" --cert-name ghost-hub --keep-until-expiring >/dev/null 2>&1; then
    yaz "TAMAM: panel tarayicida uyarisiz acilir. Sertifika kendiliginden yenilenir."
  else
    yaz "Sertifika alinamadi. Panel yine sifreli calisir, ama tarayici bir uyari gosterir. Ayrintilar: /var/log/letsencrypt/letsencrypt.log"
  fi
fi
exit 0
