#!/usr/bin/env bash
# Ghost Detection Pro — 1-Command Let's Encrypt HTTPS Domain SSL Setup (Caddy Reverse Proxy)
# Usage on VDS (93.177.102.28):
#   sudo bash /opt/ghost-hub/enable_domain_ssl.sh panel.ghostdetection.com
#
# Prerequisites:
#   - DNS A record of <domain> points to this server's public IP (93.177.102.28)
#   - Ports 80 and 443 open on firewall (ufw allow 80/tcp; ufw allow 443/tcp)
set -euo pipefail

DOMAIN="${1:-}"
if [[ -z "$DOMAIN" ]]; then
  echo "Kullanim: sudo bash $0 <alan-adi>   (ornek: sudo bash $0 panel.ghostdetection.com)"
  exit 1
fi

echo "[1/4] Caddy kurulumu kontrol ediliyor..."
if ! command -v caddy >/dev/null 2>&1; then
  apt-get update -qq
  apt-get install -y -qq debian-keyring debian-archive-keyring apt-transport-https curl
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' | tee /etc/apt/sources.list.d/caddy-stable.list >/dev/null
  apt-get update -qq
  apt-get install -y -qq caddy
fi

echo "[2/4] Caddyfile yaziliyor ($DOMAIN -> 127.0.0.1:8080, otomatik Let's Encrypt SSL + HSTS)..."
cat >/etc/caddy/Caddyfile <<EOF
$DOMAIN {
    encode zstd gzip
    header {
        Strict-Transport-Security "max-age=31536000; includeSubDomains"
        X-Frame-Options "SAMEORIGIN"
        X-Content-Type-Options "nosniff"
    }
    reverse_proxy 127.0.0.1:8080 {
        flush_interval -1
        header_up X-Forwarded-Proto https
        header_up X-Real-IP {remote_host}
    }
}
EOF

echo "[3/4] HUB_PUBLIC_DOMAIN ortami guncelleniyor..."
ENV_FILE="/etc/ghost-hub.env"
if [[ -f "$ENV_FILE" ]]; then
  grep -v '^HUB_PUBLIC_DOMAIN=' "$ENV_FILE" > "${ENV_FILE}.tmp" || true
  echo "HUB_PUBLIC_DOMAIN=$DOMAIN" >> "${ENV_FILE}.tmp"
  mv "${ENV_FILE}.tmp" "$ENV_FILE"
  chmod 600 "$ENV_FILE"
fi

echo "[4/4] Servisler yeniden yukleniyor..."
systemctl enable --now caddy
systemctl reload caddy
systemctl restart ghost-hub || true

echo ""
echo "✅ TAMAM! Ucretsiz Let's Encrypt SSL aktif: https://$DOMAIN/"
echo "   Sertifika Caddy tarafindan 60 gunde bir otomatik yenilenir."
