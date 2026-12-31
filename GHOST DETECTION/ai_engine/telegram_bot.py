"""Ghost Detection Pro — Interactive Telegram Command Center (Zero-Port Long Polling).

Provides bidirectional Telegram operations with 0 TL infrastructure cost (no inbound port
or public server required):
  1. Inline alert buttons on every photo & 10s MP4 clip:
       - "👁️ Ben İlgileniyorum"   -> claims alert/case and announces staff name to store group
       - "✅ Doğru"                -> confirms the incident; its pictures are kept longer
       - "❌ Yanlış Alarm"         -> logs hard-negative & updates local store calibrator
  2. Store group slash commands:
       - /durum         -> live FPS, active cameras, CPU/RAM, today's alerts, mute status
       - /ozet          -> daily executive summary (total / confirmed / false alarm / pending)
       - /sustur [dk]   -> mute Telegram alarms for N minutes (default 30, 0 = unmute)
       - /ac            -> unmute alarms immediately
       - /yardim        -> Turkish command list
  3. 1-click Chat ID auto-discovery (`discover_telegram_chat_id`) for the 20-second setup wizard.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from app_storage import APP_VERSION, redact_secrets

try:
    import psutil  # type: ignore
except ImportError:
    psutil = None


def build_alert_inline_keyboard(alert_id: str) -> str:
    """Return JSON-encoded Telegram InlineKeyboardMarkup for an alert."""
    aid = str(alert_id or "").strip()
    if not aid:
        return ""
    markup = {
        "inline_keyboard": [
            [
                {"text": "👁️ Ben İlgileniyorum", "callback_data": f"claim:{aid}"},
            ],
            [
                {"text": "✅ Doğru", "callback_data": f"confirm:{aid}"},
                {"text": "❌ Yanlış Alarm", "callback_data": f"false:{aid}"},
            ],
        ]
    }
    return json.dumps(markup, ensure_ascii=False)


def make_license_pair_token(license_id: str = "", hwid: str = "") -> str:
    """Create a unique per-license Telegram deep-link pairing token (`GHOST_<TAG><RAND>`).

    Each license/store gets its own isolated token so scanning the QR binds ONLY that
    store's dedicated private chat or store group — never mixing alerts across licenses.
    """
    raw_tag = re.sub(r"[^A-Z0-9]", "", str(license_id or hwid or "").upper())[:4]
    rnd = secrets.token_hex(5).upper()
    return f"GHOST_{raw_tag}{rnd}"


def build_telegram_qr_links(bot_username: str, pair_token: str) -> Dict[str, str]:
    """Build Telegram deep-link URLs for private DM (?start=) and dedicated store group (?startgroup=)."""
    bot = str(bot_username or "").strip().lstrip("@")
    tok = str(pair_token or "").strip().upper()
    if not bot or not tok:
        return {"private_url": "", "group_url": ""}
    return {
        "private_url": f"https://t.me/{bot}?start={tok}",
        "group_url": f"https://t.me/{bot}?startgroup={tok}",
    }


def get_telegram_bot_username(bot_token: str, timeout: float = 6.0) -> Dict[str, Any]:
    """Fetch bot @username via Telegram getMe for instant QR deep-link generation."""
    tok = str(bot_token or "").strip()
    if not tok or ":" not in tok:
        return {"ok": False, "bot_username": "", "error": "Geçerli bir Telegram Bot Token girin."}
    try:
        import requests

        resp = requests.get(f"https://api.telegram.org/bot{tok}/getMe", timeout=timeout)
        if resp.status_code >= 400:
            return {"ok": False, "bot_username": "", "error": f"Bot Token geçersiz (HTTP {resp.status_code})."}
        data = resp.json()
        if not data.get("ok"):
            return {"ok": False, "bot_username": "", "error": "Bot doğrulanamadı."}
        info = data.get("result") or {}
        uname = str(info.get("username") or "").strip().lstrip("@")
        return {"ok": bool(uname), "bot_username": uname, "bot_name": str(info.get("first_name") or "")}
    except Exception as exc:
        return {"ok": False, "bot_username": "", "error": f"Telegram bağlantı hatası: {redact_secrets(str(exc))}"}


def poll_telegram_qr_pair(
    bot_token: str,
    pair_token: str,
    *,
    store_name: str = "Mağaza",
    license_id: str = "",
    timeout: float = 6.0,
) -> Dict[str, Any]:
    """Check recent Telegram updates for THIS license's unique QR pair token (`/start GHOST_...`).

    Strictly isolates per license: ignores chats/messages that do not contain `pair_token`.
    Sends a welcome confirmation message to the matched private chat or store group.
    """
    tok = str(bot_token or "").strip()
    ptok = str(pair_token or "").strip().upper()
    if not tok or ":" not in tok:
        return {"ok": False, "paired": False, "error": "Telegram Bot Token eksik."}
    if not ptok:
        return {"ok": False, "paired": False, "error": "QR eşleşme kodu eksik."}
    try:
        import requests

        resp = requests.get(
            f"https://api.telegram.org/bot{tok}/getUpdates",
            params={"limit": 60, "timeout": 1},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return {"ok": False, "paired": False, "error": f"Telegram API yanıtı: HTTP {resp.status_code}"}
        data = resp.json()
        for item in reversed(data.get("result") or []):
            msg = item.get("message") or item.get("channel_post") or {}
            text = str(msg.get("text") or "").strip()
            if ptok not in text.upper():
                continue
            chat = msg.get("chat") or {}
            cid = str(chat.get("id") or "").strip()
            if not cid:
                continue
            title = (
                chat.get("title")
                or " ".join(x for x in (chat.get("first_name"), chat.get("last_name")) if x).strip()
                or chat.get("username")
                or cid
            )
            chat_type = str(chat.get("type") or "private")
            lic_note = f" (Lisans: {license_id})" if license_id else ""
            confirm = (
                f"✅ Ghost Detection Pro — {store_name}{lic_note} Telegram bağlantısı QR ile kuruldu!\n"
                f"Bu sohbet yalnızca bu lisansın/mağazanın alarmlarına özeldir.\n"
                f"Komutlar: /durum · /ozet · /sustur 30 · /ac"
            )
            try:
                requests.post(
                    f"https://api.telegram.org/bot{tok}/sendMessage",
                    json={"chat_id": cid, "text": confirm},
                    timeout=timeout,
                )
            except Exception:
                pass
            return {
                "ok": True,
                "paired": True,
                "chat_id": cid,
                "chat_title": str(title),
                "chat_type": chat_type,
            }
        return {"ok": True, "paired": False}
    except Exception as exc:
        return {"ok": False, "paired": False, "error": f"Telegram eşleşme kontrol hatası: {redact_secrets(str(exc))}"}


def discover_telegram_chat_id(bot_token: str, timeout: float = 8.0) -> Dict[str, Any]:
    """Inspect recent Telegram getUpdates + getMe to auto-discover chat_id for the setup wizard."""
    tok = str(bot_token or "").strip()
    if not tok or ":" not in tok:
        return {"ok": False, "error": "Geçerli bir Telegram Bot Token girin (örn. 123456:ABC...).", "chats": []}
    try:
        import requests

        me_resp = requests.get(f"https://api.telegram.org/bot{tok}/getMe", timeout=timeout)
        if me_resp.status_code >= 400:
            return {"ok": False, "error": f"Bot Token geçersiz görünüyor (HTTP {me_resp.status_code}).", "chats": []}
        me_data = me_resp.json()
        if not me_data.get("ok"):
            return {"ok": False, "error": "Bot doğrulanamadı; tokenı kontrol edin.", "chats": []}
        bot_info = me_data.get("result") or {}
        bot_username = str(bot_info.get("username") or "")

        upd_resp = requests.get(
            f"https://api.telegram.org/bot{tok}/getUpdates",
            params={"limit": 30, "timeout": 1},
            timeout=timeout,
        )
        chats_map: Dict[str, Dict[str, Any]] = {}
        if upd_resp.status_code == 200:
            upd_data = upd_resp.json()
            for item in reversed(upd_data.get("result") or []):
                msg = (
                    item.get("message")
                    or item.get("channel_post")
                    or (item.get("callback_query") or {}).get("message")
                    or (item.get("my_chat_member") or {})
                )
                chat = (msg or {}).get("chat") or {}
                cid = chat.get("id")
                if cid is None:
                    continue
                cid_str = str(cid)
                if cid_str in chats_map:
                    continue
                title = (
                    chat.get("title")
                    or " ".join(x for x in (chat.get("first_name"), chat.get("last_name")) if x).strip()
                    or chat.get("username")
                    or cid_str
                )
                chats_map[cid_str] = {
                    "chat_id": cid_str,
                    "title": str(title),
                    "type": str(chat.get("type") or "private"),
                }
        chats = list(chats_map.values())
        if not chats:
            hint = f"@{bot_username}" if bot_username else "botunuza"
            return {
                "ok": False,
                "bot_username": bot_username,
                "chats": [],
                "error": f"Henüz sohbet bulunamadı. Telegram'da {hint} bota /start yazın (veya mağaza grubuna ekleyip bir mesaj atın), sonra tekrar tıklayın.",
            }
        return {
            "ok": True,
            "bot_username": bot_username,
            "chat_id": chats[0]["chat_id"],
            "chats": chats,
        }
    except Exception as exc:
        return {"ok": False, "error": f"Telegram bağlantı hatası: {redact_secrets(str(exc))}", "chats": []}


class TelegramCommandBot:
    """Zero-port background long-polling worker for Telegram inline buttons & slash commands."""

    def __init__(
        self,
        get_config: Callable[[], Dict[str, Any]],
        get_detector: Callable[[], Any],
        on_claim: Optional[Callable[[str, str], Dict[str, Any]]] = None,
        on_feedback: Optional[Callable[[str, str, str], Optional[Dict[str, Any]]]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._get_config = get_config
        self._get_detector = get_detector
        self._on_claim = on_claim
        self._on_feedback = on_feedback
        self._logger = logger or logging.getLogger("ghost.telegram")
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._offset: int = 0
        self._lock = threading.Lock()
        self._muted_until: float = 0.0
        self._last_poll_ok: float = 0.0
        self._running: bool = False

    @property
    def is_running(self) -> bool:
        return bool(self._running and self._thread is not None and self._thread.is_alive())

    @property
    def muted_until(self) -> float:
        with self._lock:
            return self._muted_until

    def is_muted(self, now: Optional[float] = None) -> bool:
        t = time.time() if now is None else now
        with self._lock:
            return t < self._muted_until

    def set_mute_minutes(self, minutes: int) -> float:
        mins = max(0, min(480, int(minutes)))
        until = (time.time() + mins * 60.0) if mins > 0 else 0.0
        with self._lock:
            self._muted_until = until
        det = self._get_detector()
        if det is not None and hasattr(det, "set_telegram_muted_until"):
            det.set_telegram_muted_until(until)
        return until

    def status(self) -> Dict[str, Any]:
        cfg = self._get_config() or {}
        tok = str(cfg.get("telegram_bot_token") or "").strip()
        cid = str(cfg.get("telegram_chat_id") or "").strip()
        now = time.time()
        mu = self.muted_until
        rem_sec = max(0, int(mu - now))
        return {
            "configured": bool(tok and cid),
            "running": self.is_running,
            "muted": rem_sec > 0,
            "mute_remaining_sec": rem_sec,
            "kvkk_blur_faces": bool(cfg.get("kvkk_blur_faces", True)),
            "last_poll_ok": self._last_poll_ok,
        }

    def start(self) -> None:
        if self.is_running:
            return
        self._stop.clear()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="GhostTelegramBot", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)

    def _allowed_chat_ids(self, cfg: Dict[str, Any]) -> set[str]:
        raw = str(cfg.get("telegram_chat_id") or "").strip()
        return {part.strip() for part in raw.replace(";", ",").split(",") if part.strip()}

    def _api_post(self, token: str, method: str, payload: Dict[str, Any], timeout: float = 8.0) -> Optional[Dict[str, Any]]:
        try:
            import requests

            resp = requests.post(f"https://api.telegram.org/bot{token}/{method}", json=payload, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
        except Exception as exc:
            self._logger.debug("Telegram %s hatasi: %s", method, redact_secrets(str(exc)))
        return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            cfg = self._get_config() or {}
            tok = str(cfg.get("telegram_bot_token") or "").strip()
            allowed = self._allowed_chat_ids(cfg)
            if not tok or not allowed:
                self._stop.wait(4.0)
                continue
            try:
                import requests

                params: Dict[str, Any] = {
                    "timeout": 20,
                    "allowed_updates": json.dumps(["message", "callback_query"]),
                }
                if self._offset > 0:
                    params["offset"] = self._offset
                resp = requests.get(
                    f"https://api.telegram.org/bot{tok}/getUpdates",
                    params=params,
                    timeout=26.0,
                )
                if resp.status_code != 200:
                    self._stop.wait(5.0)
                    continue
                data = resp.json()
                self._last_poll_ok = time.time()
                for upd in data.get("result") or []:
                    uid = int(upd.get("update_id") or 0)
                    if uid >= self._offset:
                        self._offset = uid + 1
                    self.handle_update(upd, token=tok, allowed_chats=allowed, cfg=cfg)
            except Exception as exc:
                self._logger.debug("Telegram polling yenileniyor: %s", redact_secrets(str(exc)))
                self._stop.wait(5.0)

    def handle_update(
        self,
        upd: Dict[str, Any],
        token: str = "",
        allowed_chats: Optional[set[str]] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Process a single Telegram update (callback_query or slash command). Testable offline."""
        cfg = cfg if cfg is not None else (self._get_config() or {})
        allowed = allowed_chats if allowed_chats is not None else self._allowed_chat_ids(cfg)

        cb = upd.get("callback_query")
        if cb:
            return self._handle_callback(cb, token=token, allowed=allowed)

        msg = upd.get("message") or upd.get("channel_post")
        if msg:
            return self._handle_message(msg, token=token, allowed=allowed, cfg=cfg)
        return None

    def _sender_name(self, user_obj: Dict[str, Any]) -> str:
        first = str(user_obj.get("first_name") or "").strip()
        last = str(user_obj.get("last_name") or "").strip()
        uname = str(user_obj.get("username") or "").strip()
        full = " ".join(x for x in (first, last) if x).strip()
        return full or (f"@{uname}" if uname else "Mağaza Personeli")

    @staticmethod
    def _learned_text(res: Any) -> str:
        """What the verdict changed; without Markdown characters that would make Telegram refuse the message."""
        note = (res.get("learned") or {}).get("text", "") if isinstance(res, dict) else ""
        return "\n🧠 " + "".join(c for c in str(note) if c not in "*_`[]") if note else ""

    def _handle_callback(self, cb: Dict[str, Any], token: str, allowed: set[str]) -> Dict[str, Any]:
        msg = cb.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id") or "")
        cb_id = str(cb.get("id") or "")
        if allowed and chat_id not in allowed:
            return {"ok": False, "ignored": "unauthorized_chat"}

        data = str(cb.get("data") or "")
        if ":" not in data:
            return {"ok": False, "ignored": "malformed_callback"}
        action, alert_id = data.split(":", 1)
        alert_id = alert_id.strip()
        actor = self._sender_name(cb.get("from") or {})
        toast_text = "İşlem kaydedildi"
        reply_text = ""

        learned = ""
        if action == "claim":
            if self._on_claim is not None:
                self._on_claim(alert_id, actor)
            else:
                det = self._get_detector()
                if det is not None:
                    det.incidents.claim_alert(alert_id, actor)
            toast_text = f"✅ {actor} ilgileniyor"
            reply_text = f"👁️ *{actor}* bu olayla ilgileniyor (Olay `#{alert_id}`)."
        elif action == "confirm":
            if self._on_feedback is not None:
                res = self._on_feedback(alert_id, "confirmed", "")
            else:
                det = self._get_detector()
                res = det.record_alert_feedback(alert_id, "confirmed") if det is not None else None
            learned = self._learned_text(res)
            toast_text = "✅ Doğru olarak kaydedildi"
            reply_text = f"✅ *{actor}* uyarıyı *Doğru* işaretledi (Olay `#{alert_id}`)." + learned
        elif action == "false":
            if self._on_feedback is not None:
                res = self._on_feedback(alert_id, "false_alarm", "telegram_personel")
            else:
                det = self._get_detector()
                res = det.record_alert_feedback(alert_id, "false_alarm", false_alarm_reason="telegram_personel") if det is not None else None
            learned = self._learned_text(res)
            toast_text = "❌ Yanlış alarm kaydedildi"
            reply_text = f"❌ *{actor}* uyarıyı *Yanlış Alarm* işaretledi (Olay `#{alert_id}`)." + learned
        else:
            return {"ok": False, "ignored": "unknown_action"}

        if token and cb_id:
            self._api_post(token, "answerCallbackQuery", {"callback_query_id": cb_id, "text": toast_text})
        if token and chat_id and reply_text:
            self._api_post(
                token,
                "sendMessage",
                {
                    "chat_id": chat_id,
                    "text": reply_text,
                    "parse_mode": "Markdown",
                    "reply_to_message_id": msg.get("message_id"),
                },
            )
        return {"ok": True, "action": action, "alert_id": alert_id, "actor": actor, "reply": reply_text}

    def _handle_message(self, msg: Dict[str, Any], token: str, allowed: set[str], cfg: Dict[str, Any]) -> Dict[str, Any]:
        chat_id = str((msg.get("chat") or {}).get("id") or "")
        if allowed and chat_id not in allowed:
            return {"ok": False, "ignored": "unauthorized_chat"}
        text = str(msg.get("text") or "").strip()
        if not text.startswith("/"):
            return {"ok": False, "ignored": "not_command"}

        parts = text.split()
        cmd = parts[0].lower().split("@")[0]
        reply = self.execute_command(cmd, parts[1:], cfg=cfg)
        if token and chat_id and reply:
            self._api_post(token, "sendMessage", {"chat_id": chat_id, "text": reply})
        return {"ok": True, "command": cmd, "reply": reply}

    def execute_command(self, cmd: str, args: List[str], cfg: Optional[Dict[str, Any]] = None) -> str:
        cfg = cfg if cfg is not None else (self._get_config() or {})
        store = str(cfg.get("store_name") or "Mağaza 1")
        det = self._get_detector()
        stats = dict(getattr(det, "stats", {}) or {}) if det is not None else {}
        alerts = list(getattr(det, "alerts_history", []) or []) if det is not None else []

        if cmd in ("/durum", "/status"):
            fps = float(stats.get("fps", 0.0) or 0.0)
            cams = int(stats.get("connected_cameras", 0) or 0)
            total_cams = int(stats.get("camera_count", len(getattr(det, "slots", []) or [])) or 0)
            cpu_str = f"%{psutil.cpu_percent(interval=None):.0f}" if psutil is not None else "-"
            ram_str = f"%{psutil.virtual_memory().percent:.0f}" if psutil is not None else "-"
            mute_rem = max(0, int((self.muted_until - time.time()) / 60))
            mute_line = f"🔇 Sessizde ({mute_rem} dk kaldı)" if self.is_muted() else "🔔 Aktif"
            kvkk_line = "Açık" if cfg.get("kvkk_blur_faces", True) else "Kapalı"
            watch_line = f"Kamera: {cams}/{total_cams} bağlı | Hız: {fps:.1f} FPS" if stats.get("running") else "⛔ Kameralar şu an izlenmiyor. Nedeni panelde yazıyor."
            return (
                f"🛡️ Ghost Detection Pro v{APP_VERSION} — {store}\n"
                f"{watch_line}\n"
                f"Sistem: CPU {cpu_str} | RAM {ram_str}\n"
                f"Bildirim: {mute_line} | Yüz kapatma: {kvkk_line}\n"
                f"Son kayıtlı alarm: {len(alerts)}"
            )

        if cmd in ("/ozet", "/rapor"):
            try:
                from server_state import state as _srv_state
                if _srv_state.ops_scheduler is not None and hasattr(_srv_state.ops_scheduler, "build_boss_summary_text"):
                    return _srv_state.ops_scheduler.build_boss_summary_text()
            except Exception:
                pass
            confirmed = sum(1 for a in alerts if str(a.get("status", "")).lower() in ("caught", "confirmed"))
            false_a = sum(1 for a in alerts if str(a.get("status", "")).lower() == "false_alarm")
            pending = max(0, len(alerts) - confirmed - false_a)
            return (
                f"📊 Günlük Özet — {store}\n"
                f"Toplam İncelenen Uyarı: {len(alerts)}\n"
                f"✅ Doğrulanan: {confirmed}\n"
                f"❌ Yanlış Alarm: {false_a}\n"
                f"⏳ İnceleme Bekleyen: {pending}"
            )

        if cmd == "/sustur":
            mins = 30
            if args:
                try:
                    mins = int(args[0])
                except ValueError:
                    mins = 30
            self.set_mute_minutes(mins)
            if mins <= 0:
                return "🔔 Telegram bildirimleri yeniden açıldı."
            return f"🔇 Telegram bildirimleri {mins} dakika susturuldu (yerel kayıt ve panel izlemesi kesintisiz devam eder). Yeniden açmak için /ac yazın."

        if cmd in ("/ac", "/unmute"):
            self.set_mute_minutes(0)
            return "🔔 Telegram bildirimleri yeniden açıldı."

        return (
            f"🤖 Ghost Detection Pro v{APP_VERSION} Komutları:\n"
            "/durum — Anlık kamera, FPS ve sistem durumu\n"
            "/ozet — Günlük vaka özeti\n"
            "/sustur 30 — Mal diziminde 30 dk bildirimi sustur\n"
            "/ac — Susturmayı hemen kapat"
        )
