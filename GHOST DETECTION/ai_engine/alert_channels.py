"""Multi-Channel Alert Dispatchers: Official WhatsApp Business Cloud API & Signed Webhooks.

Complements Telegram & local `/kasa` PWA push notifications for corporate retail chains
that prefer WhatsApp Business, Slack, Microsoft Teams, NVR relays, or SIEM webhooks.
Non-blocking, zero extra dependencies, secret-redacted logging.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import threading
from typing import Any, Dict, List, Optional
import urllib.request

from app_storage import redact_secrets


def _parse_whatsapp_numbers(raw: str) -> List[str]:
    out: List[str] = []
    seen = set()
    for part in re.split(r"[,;\s]+", str(raw or "").strip()):
        digits = re.sub(r"[^\d]", "", part)
        if 10 <= len(digits) <= 15 and digits not in seen:
            seen.add(digits)
            out.append(digits)
    return out


def build_alert_message_text(event: Dict[str, Any], store_name: str = "") -> str:
    cam = str(event.get("camera_name") or "Kamera 1")
    conf = int(round(float(event.get("confidence") or 0.0) * 100.0))
    reason = str(event.get("reason") or "Ürün gizlenmiş olabilir. Videoyu izleyin.")
    ts = str(event.get("timestamp") or "")
    aid = str(event.get("id") or "")
    header = f"🚨 Ghost Detection Pro — {store_name}" if store_name else "🚨 Ghost Detection Pro Alarm"
    return f"{header}\n📷 Kamera: {cam}\n⏰ Saat: {ts}\n🎯 Güven: %{conf}\n📝 Detay: {reason}\n🆔 Olay: #{aid}"


def send_whatsapp_alert(
    token: str,
    phone_number_id: str,
    recipients_raw: str,
    event: Dict[str, Any],
    *,
    store_name: str = "",
    timeout: float = 8.0,
    logger: Any = None,
) -> Dict[str, Any]:
    """Send an instant text alert via Meta WhatsApp Business Cloud API v20.0."""
    tok = str(token or "").strip()
    pid = re.sub(r"[^\d]", "", str(phone_number_id or "").strip())
    nums = _parse_whatsapp_numbers(recipients_raw)
    if not tok or not pid or not nums:
        return {"ok": False, "sent": 0, "error": "whatsapp_not_configured"}

    url = f"https://graph.facebook.com/v20.0/{pid}/messages"
    body_text = build_alert_message_text(event, store_name=store_name)
    sent = 0
    errors: List[str] = []
    for num in nums[:10]:
        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": num,
            "type": "text",
            "text": {"preview_url": False, "body": body_text[:1024]},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {tok}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if 200 <= int(getattr(resp, "status", 200)) < 300:
                    sent += 1
        except Exception as exc:
            err = redact_secrets(str(exc))
            errors.append(err)
            if logger is not None:
                logger.warning("WhatsApp bildirimi gonderilemedi (%s): %s", num[-4:], err)
    return {"ok": sent > 0, "sent": sent, "total": len(nums), "errors": errors}


def send_webhook_alert(
    webhook_url: str,
    event: Dict[str, Any],
    *,
    secret: str = "",
    store_name: str = "",
    timeout: float = 8.0,
    logger: Any = None,
) -> Dict[str, Any]:
    """Dispatch a signed JSON webhook payload (Slack / MS Teams / NVR relay / SIEM)."""
    url = str(webhook_url or "").strip()
    if not url.startswith(("https://", "http://")):
        return {"ok": False, "error": "webhook_not_configured"}
    payload = {
        "source": "ghost-detection-pro",
        "store_name": store_name,
        "text": build_alert_message_text(event, store_name=store_name),
        "alert": {
            "id": str(event.get("id") or ""),
            "camera_name": str(event.get("camera_name") or ""),
            "timestamp": str(event.get("timestamp") or ""),
            "level": str(event.get("level") or "alarm"),
            "confidence": round(float(event.get("confidence") or 0.0), 3),
            "reason": str(event.get("reason") or ""),
            "track_id": int(event.get("track_id") or 0),
        },
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "GhostDetection-Webhook/2.7"}
    sec = str(secret or "").strip()
    if sec:
        sig = hmac.new(sec.encode("utf-8"), raw, hashlib.sha256).hexdigest()
        headers["X-Ghost-Signature"] = f"sha256={sig}"
    req = urllib.request.Request(url, data=raw, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            code = int(getattr(resp, "status", 200))
            return {"ok": 200 <= code < 300, "status": code}
    except Exception as exc:
        err = redact_secrets(str(exc))
        if logger is not None:
            logger.warning("Webhook bildirimi basarisiz: %s", err)
        return {"ok": False, "error": err}


def dispatch_extra_channels_async(
    cfg: Dict[str, Any],
    event: Dict[str, Any],
    *,
    logger: Any = None,
) -> None:
    """Fire configured WhatsApp Business & Webhook channels asynchronously on confirmed alarms."""
    if not isinstance(cfg, dict) or str(event.get("level") or "alarm") != "alarm":
        return
    wa_tok = str(cfg.get("whatsapp_token") or "").strip()
    wa_pid = str(cfg.get("whatsapp_phone_id") or "").strip()
    wa_rec = str(cfg.get("whatsapp_recipients") or "").strip()
    wh_url = str(cfg.get("webhook_url") or "").strip()
    wh_sec = str(cfg.get("webhook_secret") or "").strip()
    store = str(cfg.get("store_name") or "").strip()
    if not ((wa_tok and wa_pid and wa_rec) or wh_url):
        return

    def _run() -> None:
        if wa_tok and wa_pid and wa_rec:
            send_whatsapp_alert(wa_tok, wa_pid, wa_rec, event, store_name=store, logger=logger)
        if wh_url:
            send_webhook_alert(wh_url, event, secret=wh_sec, store_name=store, logger=logger)

    threading.Thread(target=_run, daemon=True, name="ghost-extra-channels").start()
