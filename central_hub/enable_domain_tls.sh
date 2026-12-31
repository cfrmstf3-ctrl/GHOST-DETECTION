#!/usr/bin/env bash
# Ghost Central Hub — 1-Command Domain + Free Let's Encrypt HTTPS Activation
# Usage (after pointing your DNS A record to this VDS IP):
#   sudo bash /opt/ghost-hub/enable_domain_tls.sh hub.seninmarkan.com mail@seninmarkan.com
set -euo pipefail

DOMAIN="${1:-}"
EMAIL="${2:-}"
if [[ -z "$DOMAIN" || -z "$EMAIL" ]]; then
  echo "Kullanim: sudo bash $0 <alan-adi> <e-posta>"
  echo "Ornek:    sudo bash $0 hub.ghostdetection.com admin@ghostdetection.com"
  exit 1
fi

WEBROOT="/opt/ghost-hub/data/acme"
CERT_LIVE="/etc/letsencrypt/live/ghost-hub"

mkdir -p "${WEBROOT}/.well-known/acme-challenge"
chown -R ghosthub:ghosthub "${WEBROOT}"

if ! command -v certbot >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq certbot
fi

certbot certonly --webroot -w "${WEBROOT}" --cert-name ghost-hub -d "${DOMAIN}" \
  --email "${EMAIL}" --agree-tos --non-interactive --keep-until-expiring

# Let ghosthub user read renewed certs safely
chgrp -R ghosthub /etc/letsencrypt/live /etc/letsencrypt/archive
chmod 750 /etc/letsencrypt/live /etc/letsencrypt/archive
chmod 640 "${CERT_LIVE}/privkey.pem" "${CERT_LIVE}/fullchain.pem"

# Wire cert dir into systemd drop-in so BrowserTLS hot-reloads renewed certificates automatically
mkdir -p /etc/systemd/system/ghost-hub.service.d
cat >/etc/systemd/system/ghost-hub.service.d/domain-tls.conf <<EOF
[Service]
Environment=HUB_BROWSER_CERT_DIR=${CERT_LIVE}
Environment=HUB_PUBLIC_DOMAIN=${DOMAIN}
EOF

systemctl daemon-reload
systemctl restart ghost-hub
echo "OK! https://${DOMAIN}/ artik gecerli Let's Encrypt SSL sertifikasi ile yayinda."
echo "Magaza PC'lerinde GHOST_HUB_HOST=${DOMAIN} tanimlayarak alan adina gecebilirsiniz."
