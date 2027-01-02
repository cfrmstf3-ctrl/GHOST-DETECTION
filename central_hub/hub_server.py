"""Ghost Detection Pro — Central Hub Server v2.0 (Enterprise Command Plane on VDS).

Features:
  - Feature #2: Multi-Store Live Fleet Management Panel + 7/24 Heartbeat Offline Telegram Watchdog
  - Feature #3: Persistent SQLite License Registry, 1-Click Remote Suspend/Revoke,
                Online `/api/license/sync`, and Persistent Daily Gemini VLM Quota Proxy (`/api/vlm/verify`)
                with Resilient Multi-Model 503 Fallback (`_call_gemini_2stage`)
  - Feature #4: Backup of alarm clips for stores that switched it on (at most 30 days / 40 GB, HTTP Range streaming)
  - Feature #5: Zero-Port-Forward Remote Store Command Queue (sensitivity, mute, restart, summary via heartbeat)
  - Hardened Security: Login brute-force rate limiter (5 attempts / 5 min per IP), HttpOnly HMAC sessions, security headers.

What is encrypted:
  - on the way: everything (`hub_tls.py`). In plain text the hub takes no more than the heartbeat of an older program, which
    says nothing about a person, and sends no commands back (`PLAIN_PATHS`)
  - on the disk: clips, pictures and every private field of the database (`hub_vault.py`); the settings by systemd (`kur.sh`)
  - the pictures for Gemini are passed on and never stored or logged

Runs on Python 3 stdlib + python3-cryptography (~20 MB RAM on Ubuntu 25.04 VDS).
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import hmac
import http.client
import http.cookies
import io
import json
import os
import re
import secrets
import shutil
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from backup_hub import DEFAULT_BACKUP_DIR, read_last_backup_status, run_encrypted_backup
from db_backend import mask_database_url
from hub_db import KEEP_CLIPS_DAYS, HubDatabase, utc_day_key
from hub_tls import BrowserTLS, open_tls
from hub_ui import ADMIN_DASHBOARD_HTML
from hub_vault import Vault, hash_password, password_matches, read_settings, seal_files, write_private
from license_crypto import can_issue_keys, issue_signed_license, sign_ota_manifest, verify_signed_license_key

PROMPT_TEXT = "\n".join([
    "You are an expert retail loss-prevention security verifier reviewing 4 to 10 chronological frames (oldest to newest, stamped #1 t=0.0s ... #10) of ONE tracked target shopper.",
    "TARGET SELECTION (CRITICAL FOR CROWDED STORES): Only the single suspect being evaluated is framed by thin bright-green outer corner brackets labeled 'HEDEF'. Focus EXCLUSIVELY on that ONE person inside the green 'HEDEF' corners! Completely ignore all other shoppers, bystanders, or staff visible beside or behind them; NEVER blame the 'HEDEF' target for another shopper's hand movement.",
    "CLEAN FRAMES: Images are clean raw video with NO pose skeleton overlay; ONLY faces/heads are anonymized with contour blur for KVKK privacy. If an image is split side-by-side with 'EL/CEP ZOOM' on the right, the left half shows the full target ('HEDEF') and surroundings while the right half is a sharpened close-up of the target's hands, pockets, waist, or bag.",
    "FAST MOVEMENTS & QUICK SLEIGHT-OF-HAND: Real shoplifting can be fast (0.2 to 1.0 seconds: quick grab of a VISIBLE object from shelf/table/counter/side -> rapid tuck into a pocket, waistband, inside jacket/hoodie/shirt, or bag), and fast hands may have slight motion blur. Do NOT dismiss a fast grab-and-tuck as 'normal' when an actual object visibly moves from outside into a pocket/clothes/bag and disappears. HOWEVER — CRITICAL ANTI-FALSE-ALARM RULE: If the hands are EMPTY throughout (no product/object visibly held or grabbed — merely gesturing, waving, adjusting clothes/shirt, putting empty hands down near waist/lap/pockets, or sitting/standing normally), ALWAYS classify as 'normal' with item_seen='no' and confidence 0.90-0.98!",
    "First observe step-by-step across frames: (1) item_seen: did the person hold/grab any product/object in hand? (2) origin_and_type: is the object clearly a personal belonging (smartphone/phone, wallet, keys, earbuds/AirPods, glasses, card, lighter) OR did you VISIBLY see it come OUT of the person's own pocket/waist/shirt/bag FIRST, OR was it picked up/held from outside (shelf, rack, fridge, table, counter, desk, side)? (3) action_flow: where did the hand/item move? (4) hand_after: did the hand emerge empty after touching a pocket/coat/waist/bag?",
    "CHECK PERSONAL OWN ITEMS FIRST vs THEFT: Classify as 'own_item' (conf 0.85-0.98) ONLY when the object is unmistakably a personal belonging (smartphone/phone, wallet, keys, earbuds, glasses, bank/ID card, lighter/vape) OR when the person was looking down at/using their own phone OR when the frames clearly show the person pulling the object OUT of their own pocket/waist/shirt/bag first and putting it back into their own pocket, belly/waistband/under-shirt, coat, or bag without taking an outside product. Conversely, if the person grabs or holds ANY non-phone object from outside (shelf, table, desk, rack, counter, or side — even in a tight/demo camera without a full supermarket aisle) and tucks, slips, stuffs, or drops it into a pocket, waistband, inside a jacket/hoodie/shirt, or personal bag, ALWAYS classify as 'theft'!",
    "Cameras may be mounted at high ceiling angles (45-75 deg top-down), 90-deg side aisle profiles, back/diagonal corners, close-up counter/desk angles, or wide lenses with distant shoppers. Examine reach-and-grab followed by hand plunging into pocket/waist/coat/shirt/open bag, sudden jacket/bag bulge, crouched low-shelf tuck, or an item disappearing from hand before walking away.",
    "Classify as 'normal' or 'placing_back' when: hands are genuinely empty throughout (merely resting in pockets without ever holding or grabbing an object), merely walking/browsing, simply turning around without hiding any object, touching face/hair/glasses, adjusting clothes without concealing an item, placing merchandise into an open store shopping basket or wheeled cart ('normal'), returning an item back onto a shelf/table ('placing_back'), or holding an item openly without concealing it.",
    "Classify into ONE verdict:",
    '- "theft": Picks up or holds an outside object/product (NOT clearly their own phone/wallet/keys pulled from their own pocket) and conceals/tucks/stuffs/drops it into a pocket, jacket, hoodie, shirt/belly/waistband, or bag (even very quickly in 0.2-1.0s!), consumes an unpaid item, or flees unpaid.',
    '- "own_item": Holds, uses, or pulls their own smartphone, wallet, keys, earbuds, glasses, or personal item visibly out of their own pocket/waist/bag and puts it back into their own pocket, belly/waistband/under-shirt, jacket, or bag.',
    '- "placing_back": Picks up an item and puts it back down onto a shelf, rack, table, or counter.',
    '- "normal": Empty hands throughout, walking, browsing, adjusting clothes without hiding an object, or holding an item openly without concealing it.',
    '- "uncertain": Too blurry, too dark, occluded, or genuinely ambiguous.',
    'Return ONLY valid JSON with observations FIRST: {"item_seen":"yes|no|unclear","action_flow":"short 6-12 word English motion summary","hand_after":"empty|holding|put_back|unclear","verdict":"theft|own_item|placing_back|normal|uncertain","confidence":0.0,"reason_tr":"Kisa 1 cumle Turkce aciklama"}',
])

MAX_EVIDENCE_VIDEO_BYTES = 12 * 1024 * 1024  # 12 MB safety cap per 10s clip
MAX_EVIDENCE_THUMB_BYTES = 1 * 1024 * 1024   # 1 MB safety cap per thumbnail
PLAIN_PATHS = ("/health", "/api/heartbeat")
CHALLENGE_PATH = "/.well-known/acme-challenge/"  # how Let's Encrypt asks whether this address is ours
LOCAL = ("127.0.0.1", "::1")
SETTINGS_NAME = "ghost-hub-ayar"  # the same in `kur.sh` and `ayar.sh`
BROWSER_CERT = os.environ.get("HUB_BROWSER_CERT_DIR", "/etc/letsencrypt/live/ghost-hub")  # where certbot puts what `kur.sh` / `enable_domain_tls.sh` asks it for


def load_settings(base_dir: Path) -> None:
    """What systemd has decrypted for this program alone, or a plain `.env`."""
    decrypted = Path(os.environ.get("CREDENTIALS_DIRECTORY") or base_dir) / SETTINGS_NAME
    place = decrypted if decrypted.is_file() else base_dir / ".env"
    if place.is_file():
        for name, value in read_settings(place.read_text(encoding="utf-8", errors="ignore")).items():
            os.environ.setdefault(name, value)


def _parse_json_loose(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{[\s\S]*\}", str(text or ""))
    if not m:
        return None
    try:
        out = json.loads(m.group(0))
        return out if isinstance(out, dict) else None
    except Exception:
        return None


def _to_action(verdict: str, confidence: float) -> str:
    v = str(verdict or "uncertain").lower()
    c = max(0.0, min(1.0, float(confidence or 0.0)))
    if v == "theft" and c >= 0.70:
        return "alarm"
    if v == "own_item" and c >= 0.50:
        return "drop"
    if v in ("placing_back", "normal") and c >= 0.78:
        return "drop"
    return "suspect"


def _send_telegram(text: str, *, db: Optional[HubDatabase] = None, chat_id_override: str = "") -> Tuple[bool, str]:
    token = (db.get_setting("telegram_bot_token") if db else "") or os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = str(chat_id_override or "").strip() or (db.get_setting("telegram_chat_id") if db else "") or os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False, "telegram_not_configured"
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body = json.dumps({"chat_id": chat_id, "text": text, "disable_web_page_preview": True}).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=8) as r:
            return (r.status == 200), "ok"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except Exception as exc:
        return False, str(exc)[:100]


def _tg_get_bot_username(db: Optional[HubDatabase] = None) -> str:
    token = (db.get_setting("telegram_bot_token") if db else "") or os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        return ""
    cached = db.get_setting("telegram_bot_username") if db else ""
    if cached:
        return cached
    try:
        req = urllib.request.Request(f"https://api.telegram.org/bot{token}/getMe", method="GET")
        with urllib.request.urlopen(req, timeout=6) as r:
            data = json.loads(r.read().decode("utf-8", "ignore"))
            uname = str((data.get("result") or {}).get("username") or "").strip().lstrip("@")
            if uname and db is not None:
                db.set_setting("telegram_bot_username", uname)
            return uname
    except Exception:
        return ""


def _tg_poll_pair_token(pair_token: str, *, db: Optional[HubDatabase] = None) -> Dict[str, Any]:
    """Scan recent Telegram updates for `/start <PAIR_TOKEN>` or group addition matching THIS license's unique token."""
    tok_clean = str(pair_token or "").strip().upper()
    bot_tok = (db.get_setting("telegram_bot_token") if db else "") or os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not bot_tok:
        return {"ok": False, "paired": False, "error": "telegram_bot_token_missing"}
    if not tok_clean:
        return {"ok": False, "paired": False, "error": "pair_token_missing"}
    try:
        url = f"https://api.telegram.org/bot{bot_tok}/getUpdates?limit=60&timeout=1"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read().decode("utf-8", "ignore"))
        for item in reversed(data.get("result") or []):
            msg = item.get("message") or item.get("channel_post") or {}
            text = str(msg.get("text") or "").strip()
            if tok_clean in text.upper():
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
                return {
                    "ok": True,
                    "paired": True,
                    "chat_id": cid,
                    "chat_title": str(title),
                    "chat_type": str(chat.get("type") or "private"),
                }
        return {"ok": True, "paired": False}
    except Exception as exc:
        return {"ok": False, "paired": False, "error": str(exc)[:120]}


def _system_metrics() -> Dict[str, Any]:
    disk = shutil.disk_usage("/")
    disk_free_gb = round(disk.free / (1024 ** 3), 1)
    ram_pct = 0.0
    try:
        meminfo: Dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    meminfo[parts[0].rstrip(":")] = int(parts[1])
        total = max(1, meminfo.get("MemTotal", 1))
        avail = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
        ram_pct = round(100.0 * (1.0 - avail / float(total)), 1)
    except Exception:
        pass
    load_1m = 0.0
    try:
        load_1m = round(os.getloadavg()[0], 2)
    except Exception:
        pass
    return {"ram_pct": ram_pct, "disk_free_gb": disk_free_gb, "load_1m": load_1m}


def _is_transient_gemini_error(err: str, status_code: int = 0) -> bool:
    low = str(err or "").lower()
    if status_code in (429, 500, 502, 503, 504):
        return True
    return any(tok in low for tok in ("high demand", "overloaded", "temporarily", "unavailable", "timed out", "timeout", "503", "429"))


class _GeminiHTTPSPool:
    """Thread-safe keep-alive HTTPS pool for generativelanguage.googleapis.com.

    Eliminates redundant 150-350 ms TCP+TLS handshakes across Stage-1 -> Stage-2
    Gemini escalations and concurrent multi-store VLM verifications.
    """

    def __init__(self, host: str = "generativelanguage.googleapis.com", max_idle: int = 8, idle_ttl: float = 50.0) -> None:
        self.host = host
        self.max_idle = max(2, int(max_idle))
        self.idle_ttl = float(idle_ttl)
        self._lock = threading.Lock()
        self._idle: List[Tuple[float, http.client.HTTPSConnection]] = []
        self._ssl_ctx = ssl.create_default_context()

    def _acquire(self, timeout_sec: float) -> http.client.HTTPSConnection:
        now = time.monotonic()
        with self._lock:
            while self._idle:
                ts, conn = self._idle.pop()
                if (now - ts) <= self.idle_ttl and conn.sock is not None:
                    conn.timeout = float(timeout_sec)
                    try:
                        conn.sock.settimeout(float(timeout_sec))
                    except Exception:
                        pass
                    return conn
                try:
                    conn.close()
                except Exception:
                    pass
        return http.client.HTTPSConnection(self.host, 443, timeout=float(timeout_sec), context=self._ssl_ctx)

    def _release(self, conn: http.client.HTTPSConnection) -> None:
        with self._lock:
            if len(self._idle) < self.max_idle and conn.sock is not None:
                self._idle.append((time.monotonic(), conn))
                return
        try:
            conn.close()
        except Exception:
            pass

    def post_json(self, path: str, body: bytes, api_key: str, timeout_sec: float = 11.0) -> Tuple[int, bytes]:
        headers = {"Content-Type": "application/json", "Connection": "keep-alive", "x-goog-api-key": api_key}
        last_exc: Optional[BaseException] = None
        for attempt in range(2):
            conn = self._acquire(timeout_sec)
            reused = conn.sock is not None
            try:
                conn.request("POST", path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = int(resp.status)
                if resp.will_close:
                    conn.close()
                else:
                    self._release(conn)
                return status, raw
            except (http.client.HTTPException, OSError, BrokenPipeError, ConnectionResetError) as exc:
                last_exc = exc
                try:
                    conn.close()
                except Exception:
                    pass
                # Retry immediately once if a kept-alive idle socket was closed by Google's edge
                if reused and attempt == 0:
                    continue
                raise
        assert last_exc is not None
        raise last_exc


_GEMINI_POOL = _GeminiHTTPSPool()
_MODEL_COOLDOWN_LOCK = threading.Lock()
_MODEL_COOLDOWN_UNTIL: Dict[str, float] = {}


def _is_model_cooling(model: str) -> bool:
    with _MODEL_COOLDOWN_LOCK:
        return time.monotonic() < _MODEL_COOLDOWN_UNTIL.get(model, 0.0)


def _mark_model_rpm_cooldown(model: str, sec: float = 25.0) -> None:
    with _MODEL_COOLDOWN_LOCK:
        _MODEL_COOLDOWN_UNTIL[model] = max(_MODEL_COOLDOWN_UNTIL.get(model, 0.0), time.monotonic() + float(sec))


def _call_gemini_model(
    frames_b64: List[str],
    context_note: str,
    model: str,
    *,
    extra_instruction: str = "",
    timeout_sec: float = 11.0,
    thinking_budget: Optional[int] = None,
) -> Dict[str, Any]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {"ok": False, "error": "missing_gemini_api_key", "transient": False}
    path = f"/v1beta/models/{urllib.parse.quote(model, safe='')}:generateContent"
    prompt = f"{PROMPT_TEXT}\n{extra_instruction}\nContext: {context_note}" if extra_instruction else f"{PROMPT_TEXT}\nContext: {context_note}"
    parts: List[Dict[str, Any]] = [{"text": prompt}]
    for b64 in frames_b64:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
    gen_cfg: Dict[str, Any] = {
        "temperature": 0.1,
        "maxOutputTokens": 280,
        "responseMimeType": "application/json",
    }
    if thinking_budget is not None:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": int(thinking_budget)}

    body = json.dumps({"contents": [{"role": "user", "parts": parts}], "generationConfig": gen_cfg}).encode("utf-8")
    try:
        status, raw = _GEMINI_POOL.post_json(path, body, api_key, timeout_sec=timeout_sec)
        data = json.loads(raw.decode("utf-8", "ignore")) if raw else {}
        if status < 200 or status >= 300:
            msg = ((data.get("error") or {}).get("message") if isinstance(data, dict) else None) or f"gemini_http_{status}"
            return {"ok": False, "error": str(msg)[:160], "transient": _is_transient_gemini_error(msg, status)}
    except Exception as exc:
        msg = str(exc)[:140]
        return {"ok": False, "error": msg, "transient": _is_transient_gemini_error(msg, 0)}

    cands = data.get("candidates") or []
    txt = ""
    if cands and isinstance(cands[0], dict):
        p_list = ((cands[0].get("content") or {}).get("parts")) or []
        txt = "".join(str(p.get("text") or "") for p in p_list if isinstance(p, dict) and not p.get("thought"))
    parsed = _parse_json_loose(txt)
    if not parsed:
        return {"ok": False, "error": "gemini_parse_failed", "transient": False}
    return {
        "ok": True,
        "provider": model,
        "verdict": str(parsed.get("verdict") or "uncertain").lower(),
        "confidence": max(0.0, min(1.0, float(parsed.get("confidence") or 0.0))),
        "reason_tr": str(parsed.get("reason_tr") or "")[:180],
        "item_seen": str(parsed.get("item_seen") or "")[:24],
        "hand_after": str(parsed.get("hand_after") or "")[:24],
    }


def _call_gemini_2stage(frames_b64: List[str], context_note: str, escalate_borderline: bool, distant_cctv: bool) -> Dict[str, Any]:
    """Fast flagship Gemini Vision with live-verified fallback chain.

    Uses `gemini-3-flash-preview` FIRST (live-benchmarked ~474ms, faster AND vastly sharper on fast
    sleight-of-hand / small items than `flash-lite`), falling back smoothly to `gemini-3.5-flash-lite`
    only on transient 429/503! Escalates to thinking reasoning only when truly uncertain.
    """
    pro_primary = os.environ.get("GEMINI_PRO_MODEL", "gemini-3-flash-preview").strip() or "gemini-3-flash-preview"
    lite_primary = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

    # Prefer flagship Flash with thinkingBudget=0 FIRST (~1.5-2.5s on 6 real images, ZERO timeouts + crisp vision!),
    # falling back seamlessly to gemini-3.5-flash-lite (~1.2s) only on transient errors!
    stage1_specs: List[Tuple[str, Optional[int], float]] = []
    seen_s1 = set()
    for m, tb, tmo in (
        (pro_primary, 0 if "flash-preview" in pro_primary else None, 7.5),
        ("gemini-3-flash-preview", 0, 7.5),
        (lite_primary, None, 5.5),
        ("gemini-3.1-flash-lite", None, 5.5),
    ):
        if m and m not in seen_s1:
            seen_s1.add(m)
            stage1_specs.append((m, tb, tmo))

    s1: Dict[str, Any] = {"ok": False, "error": "no_models"}
    # Skip models currently cooling down from an RPM 429 spike (unless every model is cooling)
    active_specs = [sp for sp in stage1_specs if not _is_model_cooling(sp[0])] or stage1_specs
    for m, tb, tmo in active_specs:
        s1 = _call_gemini_model(frames_b64, context_note, m, timeout_sec=tmo, thinking_budget=tb)
        if s1.get("ok"):
            break
        err_l = str(s1.get("error") or "").lower()
        if "429" in err_l or "quota" in err_l or "resource_exhausted" in err_l or "rate" in err_l:
            _mark_model_rpm_cooldown(m, sec=25.0)
        if not s1.get("transient"):
            break
    if not s1.get("ok"):
        return s1

    v = s1["verdict"]
    c = float(s1["confidence"])
    # Escalate ONLY when genuinely uncertain or borderline theft (keeps 95% of alerts single-pass ~1.5-2.5s!)
    should_esc = (
        v == "uncertain"
        or (v == "theft" and 0.45 <= c < 0.72)
        or (escalate_borderline and v == "normal" and c < 0.68)
    )
    if should_esc:
        s2_note = (
            "Second-pass distant ceiling CCTV expert review: compare the left 'RAF' wide panel and right 'HD YAKIN' close-up across all timestamps. Pay special attention to FAST 0.2-1.0s grab-and-tuck movements even with slight motion blur. Classify as 'own_item' only if clearly a phone/wallet/keys or pulled from own pocket first; classify as 'theft' if an outside object was concealed into pocket, coat, waistband, or bag."
            if distant_cctv
            else "Second-pass expert review: examine the EL/CEP ZOOM panels and timestamps extra carefully for FAST 0.2-1.0s sleight-of-hand tucks (even with slight motion blur). Classify as 'own_item' only if clearly a personal phone/wallet/keys or visibly pulled OUT of own pocket/bag first; classify as 'theft' if an outside item was tucked/slipped into pocket, waistband, shirt, coat, or bag."
        )
        stage2_specs: List[Tuple[str, Optional[int]]] = [(pro_primary, 512)]
        if lite_primary != pro_primary:
            stage2_specs.append((lite_primary, 512))

        for m, tb in stage2_specs:
            s2 = _call_gemini_model(frames_b64, context_note, m, extra_instruction=s2_note, timeout_sec=8.5, thinking_budget=tb)
            if s2.get("ok"):
                lbl = f"{m}[think]" if tb else m
                return {**s2, "provider": f"{s1['provider']}->{lbl}", "escalated": True}
            if not s2.get("transient"):
                continue
    return {**s1, "escalated": False}


class HubContext:
    def __init__(
        self,
        db: HubDatabase,
        *,
        admin_password: str = "",
        admin_password_hash: str = "",
        session_secret: str,
        evidence_dir: Optional[Path] = None,
    ) -> None:
        self.db = db
        self.vault = db.vault
        self.admin_hash = admin_password_hash or (hash_password(admin_password) if admin_password else "")
        self.session_secret = session_secret or secrets.token_hex(32)
        self.evidence_dir = Path(evidence_dir) if evidence_dir is not None else (db.db_path.parent / "evidence")
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.ota_dir = db.db_path.parent / "ota_releases"
        self.ota_dir.mkdir(parents=True, exist_ok=True)
        self.backup_dir = Path(os.environ.get("HUB_BACKUP_DIR") or (db.db_path.parent / "backups"))
        self.started_at = time.time()
        self.tls_proof: Optional[str] = None  # `hub_tls.open_tls`; None: no TLS
        self.browser_port = 0  # where browsers find the panel, if not on the port of the stores
        self.challenge_dir = db.db_path.parent / "acme"
        self._watched: Dict[str, float] = {}
        self._burst_lock = threading.Lock()
        self._burst: Dict[Tuple[str, int], int] = {}
        self._login_lock = threading.Lock()
        self._login_fails: Dict[str, List[float]] = {}
        self.vlm_caller = _call_gemini_2stage

    def sign_session(self) -> str:
        ts = str(int(time.time()))
        sig = hmac.new(self.session_secret.encode("utf-8"), f"admin|{ts}".encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{ts}.{sig}"

    def verify_session(self, token: str) -> bool:
        if not token or "." not in token:
            return False
        ts_s, sig = token.split(".", 1)
        try:
            if abs(time.time() - int(ts_s)) > 86400 * 7:
                return False
        except ValueError:
            return False
        expected = hmac.new(self.session_secret.encode("utf-8"), f"admin|{ts_s}".encode("utf-8"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected)

    def is_admin_password(self, password: str, ip: str) -> bool:
        """Whoever has been wrong too often is not even listened to."""
        if not self.admin_hash or not self.check_login_allowed(ip):
            return False
        if password_matches(password, self.admin_hash):
            self.clear_login_failures(ip)
            return True
        self.record_login_failure(ip)
        return False

    def store_file(self, name: str, data: bytes) -> None:
        write_private(self.evidence_dir / name, self.vault.seal(data, name))

    def read_file(self, name: str) -> Optional[bytes]:
        try:
            return self.vault.open((self.evidence_dir / name).read_bytes(), name)
        except (OSError, ValueError):
            return None

    def note_viewing(self, clip_id: str) -> None:
        """Who has looked at which clip belongs in the log, once per viewing: a player asks for a clip piece by piece."""
        now = time.time()
        with self._login_lock:
            seen, self._watched = self._watched.get(clip_id, 0.0), {**{c: t for c, t in self._watched.items() if now - t < 600.0}, clip_id: now}
        if now - seen > 600.0:
            self.db.add_audit("admin", "evidence_view", clip_id)

    def clean_up(self) -> None:
        max_gb = float(self.db.get_setting("evidence_max_gb") or os.environ.get("HUB_EVIDENCE_MAX_GB", "40"))
        self.db.prune_evidence(self.evidence_dir, max_gb=max_gb)
        self.db.prune_records()

    def check_login_allowed(self, ip: str) -> bool:
        now = time.time()
        with self._login_lock:
            hist = [t for t in self._login_fails.get(ip, []) if now - t < 300.0]
            self._login_fails[ip] = hist
            return len(hist) < 5

    def record_login_failure(self, ip: str) -> None:
        now = time.time()
        with self._login_lock:
            hist = [t for t in self._login_fails.get(ip, []) if now - t < 300.0]
            hist.append(now)
            self._login_fails[ip] = hist

    def clear_login_failures(self, ip: str) -> None:
        with self._login_lock:
            self._login_fails.pop(ip, None)

    def check_burst(self, subject: str, limit_per_min: int) -> bool:
        bucket = int(time.time() // 60)
        key = (subject, bucket)
        with self._burst_lock:
            if len(self._burst) > 1000:
                self._burst = {k: v for k, v in self._burst.items() if k[1] >= bucket - 1}
            cnt = self._burst.get(key, 0) + 1
            self._burst[key] = cnt
            return cnt <= limit_per_min

    def vlm_pool_status(self) -> Dict[str, Any]:
        """Read global Gemini daily pool & fair-share auto-split config from settings/env."""
        raw_lim = self.db.get_setting("gemini_global_daily_limit") or os.environ.get("GEMINI_GLOBAL_DAILY_LIMIT", "0")
        try:
            g_lim = max(0, int(str(raw_lim).strip() or "0"))
        except ValueError:
            g_lim = 0
        raw_split = self.db.get_setting("gemini_auto_split")
        if raw_split == "":
            raw_split = os.environ.get("GEMINI_AUTO_SPLIT", "1" if g_lim > 0 else "0")
        auto_split = str(raw_split).strip().lower() in ("1", "true", "yes", "on")
        raw_pins = self.db.get_setting("gemini_pinned_licenses") or os.environ.get("GEMINI_PINNED_LICENSES", "")
        pinned = [p.strip().upper() for p in re.split(r"[,;\s]+", raw_pins) if p.strip()]
        return self.db.vlm_pool_allocation(global_limit=g_lim, auto_split=auto_split, pinned_ids=pinned)

    def authorize_vlm(self, headers: Dict[str, str], body: Dict[str, Any]) -> Dict[str, Any]:
        lic_key = str(body.get("license_key") or headers.get("x-ghost-license-key") or "").strip()
        lic_id = str(body.get("license_id") or headers.get("x-ghost-license") or "").strip().upper()
        hwid = re.sub(r"\s+", "", str(body.get("hwid") or headers.get("x-ghost-hwid") or "")).upper()
        ua = str(headers.get("user-agent") or "")

        paid_def = max(10, int(os.environ.get("VLM_DAILY_QUOTA_PAID", "250")))
        trial_def = max(5, int(os.environ.get("VLM_DAILY_QUOTA_TRIAL", "120")))
        free_def = max(5, int(os.environ.get("VLM_DAILY_QUOTA_FREE_TRIAL", "120")))
        pool = self.vlm_pool_status()
        pool_on = bool(pool["enabled"])
        g_lim = int(pool["global_limit"]) if pool_on else 0

        def _eff_limit(rec_obj: Optional[Dict[str, Any]], fallback_lim: int) -> int:
            if not pool_on:
                return int(rec_obj["daily_vlm_limit"]) if rec_obj is not None else fallback_lim
            if rec_obj is not None:
                lid_k = str(rec_obj["license_id"]).upper()
                if lid_k in pool["by_license"]:
                    return int(pool["by_license"][lid_k])
            return min(fallback_lim, int(pool["per_auto_license"])) if pool["per_auto_license"] > 0 else 0

        if lic_key:
            ver = verify_signed_license_key(lic_key, hwid)
            if not ver.get("valid"):
                return {"ok": False, "status": 401, "error": f"license_{ver.get('reason', 'invalid')}"}
            vid = str(ver["license_id"])
            rec = self.db.get_license(license_id=vid, hwid=hwid)
            if rec is not None and rec["license_id"] != vid and rec["status"] != "active":
                rec = None  # an earlier licence of this computer: the money was given back, and another one was bought
            if rec is not None:
                if rec["status"] != "active":
                    return {"ok": False, "status": 403, "error": f"license_{rec['status']}", "reason": rec.get("revoke_reason") or "Lisans askiya alindi/iptal edildi."}
                limit = _eff_limit(rec, paid_def if ver["is_paid"] else trial_def)
                store_name = str(rec.get("store_name") or "")
            else:
                limit = _eff_limit(None, paid_def if ver["is_paid"] else trial_def)
                store_name = ""
            return {"ok": True, "subject": f"LIC:{vid}", "tier": ver["tier"], "daily_limit": limit, "global_limit": g_lim, "store_name": store_name}

        if lic_id:
            rec = self.db.get_license(license_id=lic_id)
            if rec is not None and rec["status"] != "active":
                return {"ok": False, "status": 403, "error": f"license_{rec['status']}", "reason": rec.get("revoke_reason") or "Lisans askiya alindi/iptal edildi."}

        if re.fullmatch(r"[A-Z0-9_-]{8,64}", hwid) and ua.startswith(("GhostDetectionPro-VLM/", "GhostDetection-")):
            rec = self.db.get_license(hwid=hwid)
            if rec is not None:
                if rec["status"] != "active":
                    return {"ok": False, "status": 403, "error": f"license_{rec['status']}", "reason": rec.get("revoke_reason") or "HWID askiya alindi/iptal edildi."}
                limit = _eff_limit(rec, free_def)
                return {"ok": True, "subject": f"HWID:{hwid}", "tier": rec["tier"], "daily_limit": limit, "global_limit": g_lim, "store_name": str(rec.get("store_name") or "")}
            return {"ok": True, "subject": f"HWID:{hwid}", "tier": "TRIAL_HWID", "daily_limit": _eff_limit(None, free_def), "global_limit": g_lim, "store_name": ""}

        return {"ok": False, "status": 401, "error": "license_required"}

    def authorize_backup(self, headers: Dict[str, str], body: Dict[str, Any]) -> Dict[str, Any]:
        """Clips are taken and deleted for a signed licence only: the number of a computer alone is no proof of anything."""
        auth = self.authorize_vlm(headers, body)
        return auth if not auth.get("ok") or auth["subject"].startswith("LIC:") else {"ok": False, "status": 401, "error": "license_required"}


def make_handler(ctx: HubContext):
    class GhostHubHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 25.0

        def setup(self) -> None:
            super().setup()
            try:
                self.connection.settimeout(self.timeout)
            except Exception:
                pass

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _client_ip(self) -> str:
            """The caller's address. Only a proxy on this very machine is believed when it names somebody else: otherwise
            everybody could try passwords under ever new addresses."""
            peer = self.client_address[0] if self.client_address else ""
            named = self.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            return named if named and peer in LOCAL else peer

        def _is_private_line(self) -> bool:
            """TLS, or the machine itself (a proxy that has taken the TLS off, an SSH tunnel)."""
            if isinstance(self.connection, ssl.SSLSocket):
                return True
            return bool(self.client_address) and self.client_address[0] in LOCAL and self.headers.get("X-Forwarded-Proto", "https") == "https"

        def _refuse_plain(self, path: str) -> None:
            """Without waiting for the pictures that may still be coming. A browser is sent to the encrypted panel; a store's
            older program goes on to its other address, which is encrypted."""
            self.close_connection = True
            size = str(self.headers.get("Content-Length") or "0")
            if size.isdigit() and int(size) <= 65536:  # unread it would tear the line down before the answer arrives
                self.rfile.read(int(size))
            if self.command == "GET" and not path.startswith("/api/"):
                host = urllib.parse.urlsplit("//" + self.headers.get("Host", "")).hostname or ""
                if re.fullmatch(r"[A-Za-z0-9.-]{1,253}", host):
                    port = "" if ctx.browser_port == 443 else f":{ctx.browser_port or self.server.server_address[1]}"
                    self._send_bytes(307, b"", "text/plain", {"Location": f"https://{host}{port}/", "Connection": "close"})
                    return
            self._send_json(426, {"ok": False, "available": False, "error": "tls_required"}, {"Upgrade": "TLS/1.2", "Connection": "close"})

        def _security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")

        def _send_bytes(self, code: int, body: bytes, content_type: str, extra_headers: Optional[Dict[str, str]] = None) -> None:
            use_gzip = (
                len(body) >= 2048
                and "gzip" in str(self.headers.get("Accept-Encoding") or "").lower()
                and any(t in content_type for t in ("application/json", "text/html", "text/plain", "javascript", "text/css"))
            )
            payload = gzip.compress(body, compresslevel=5) if use_gzip else body
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", str(len(payload)))
            self._security_headers()
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if payload:
                self.wfile.write(payload)

        def _send_range(self, data: Optional[bytes], content_type: str) -> None:
            if data is None:
                self._send_json(404, {"ok": False, "error": "file_not_found"})
                return
            total = len(data)
            rng = self.headers.get("Range", "")
            start, end = 0, max(0, total - 1)
            code = 200
            if rng.startswith("bytes="):
                m = re.match(r"bytes=(\d*)-(\d*)", rng.strip())
                if m:
                    if m.group(1):
                        start = min(total - 1, int(m.group(1)))
                    if m.group(2):
                        end = min(total - 1, int(m.group(2)))
                    if start > end:
                        start = 0
                    code = 206
            length = max(0, end - start + 1)
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self._security_headers()
            self.end_headers()
            self.wfile.write(data[start:start + length])

        def _send_json(self, code: int, payload: Dict[str, Any], extra_headers: Optional[Dict[str, str]] = None) -> None:
            self._send_bytes(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", extra_headers)

        def _read_json(self, max_bytes: int = 18_000_000) -> Optional[Dict[str, Any]]:
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                return None
            if length < 0 or length > max_bytes:
                return None
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8", "ignore"))
                return data if isinstance(data, dict) else {}
            except Exception:
                return None

        def _is_admin(self) -> bool:
            cookie_hdr = self.headers.get("Cookie", "")
            if cookie_hdr:
                jar = http.cookies.SimpleCookie()
                try:
                    jar.load(cookie_hdr)
                    if "ghost_hub_sess" in jar and ctx.verify_session(jar["ghost_hub_sess"].value):
                        return True
                except Exception:
                    pass
            auth = self.headers.get("Authorization", "")
            return auth.startswith("Bearer ") and ctx.is_admin_password(auth[7:].strip(), self._client_ip())

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = urllib.parse.parse_qs(parsed.query)

            if path.startswith(CHALLENGE_PATH):
                token = path[len(CHALLENGE_PATH):]
                place = ctx.challenge_dir.joinpath(*CHALLENGE_PATH.strip("/").split("/"), token)
                if re.fullmatch(r"[A-Za-z0-9_-]{8,128}", token) and place.is_file():
                    self._send_bytes(200, place.read_bytes(), "text/plain")
                else:
                    self._send_bytes(404, b"", "text/plain")
                return

            if path not in PLAIN_PATHS and not self._is_private_line():
                self._refuse_plain(path)
                return

            if path == "/":
                self._send_bytes(200, ADMIN_DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/health":  # for everybody: how many stores there are and what they do is nobody's business
                self._send_json(200, {
                    "ok": True,
                    "service": "ghost-central-hub",
                    "version": "2.2.0",
                    "tls": None if ctx.tls_proof is None else {"proof": ctx.tls_proof},
                    "vlm_ready": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
                    "uptime_sec": round(time.time() - ctx.started_at, 1),
                })
                return

            if path == "/api/vlm/verify":
                self._send_json(200, {
                    "ok": True,
                    "ready": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
                    "provider": os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                    "fallback_provider": "gemini-3.1-flash-lite",
                    "escalation_provider": os.environ.get("GEMINI_PRO_MODEL", "gemini-3-flash-preview"),
                    "auth_enforced": True,
                    "persistent_sqlite_quota": True,
                    "daily_quota_paid": int(os.environ.get("VLM_DAILY_QUOTA_PAID", "250")),
                    "daily_quota_trial": int(os.environ.get("VLM_DAILY_QUOTA_FREE_TRIAL", "120")),
                })
                return

            if path == "/api/license/sync":
                self._handle_license_sync({"license_id": (qs.get("license_id") or [""])[0], "hwid": (qs.get("hwid") or [""])[0]})
                return

            if path == "/api/ota/manifest":
                raw_m = ctx.db.get_setting("ota_manifest_json")
                if not raw_m:
                    self._send_json(200, {"ok": True, "available": False})
                    return
                try:
                    m_obj = json.loads(raw_m)
                except Exception:
                    self._send_json(200, {"ok": True, "available": False})
                    return
                self._send_json(200, {"ok": True, "available": True, **m_obj})
                return

            m_ota = re.fullmatch(r"/api/ota/file/([A-Za-z0-9._-]{3,80})", path)
            if m_ota:
                fn = Path(m_ota.group(1)).name
                fpath = ctx.ota_dir / fn
                if not fpath.is_file():
                    self._send_json(404, {"ok": False, "error": "ota_file_not_found"})
                    return
                self._send_bytes(200, fpath.read_bytes(), "application/octet-stream")
                return

            # --- Admin-protected GET routes ---
            if not self._is_admin():
                self._send_json(401, {"ok": False, "error": "unauthorized"})
                return

            if path == "/admin/api/overview":
                tg_tok = ctx.db.get_setting("telegram_bot_token") or os.environ.get("TELEGRAM_BOT_TOKEN", "")
                tg_chat = ctx.db.get_setting("telegram_chat_id") or os.environ.get("TELEGRAM_CHAT_ID", "")
                tg_bot_user = ctx.db.get_setting("telegram_bot_username") or (_tg_get_bot_username(ctx.db) if tg_tok else "")
                offline_s = float(ctx.db.get_setting("offline_sec") or os.environ.get("HUB_OFFLINE_SEC", "180"))
                max_gb = float(ctx.db.get_setting("evidence_max_gb") or os.environ.get("HUB_EVIDENCE_MAX_GB", "40"))
                stores_list = ctx.db.list_stores(offline_sec=offline_s)
                lics_list = ctx.db.list_licenses()
                vlm_pool = ctx.vlm_pool_status()
                pinned_set = set(vlm_pool.get("pinned_ids") or [])
                for lic_item in lics_list:
                    lid_k = str(lic_item.get("license_id") or "").upper()
                    if vlm_pool["enabled"] and lid_k in vlm_pool["by_license"]:
                        lic_item["effective_vlm_limit"] = int(vlm_pool["by_license"][lid_k])
                        lic_item["quota_mode"] = "pinned" if lid_k in pinned_set else "auto"
                    else:
                        lic_item["effective_vlm_limit"] = int(lic_item.get("daily_vlm_limit") or 0)
                        lic_item["quota_mode"] = "fixed"
                ota_raw = ctx.db.get_setting("ota_manifest_json")
                ota_info = None
                if ota_raw:
                    try:
                        ota_info = json.loads(ota_raw)
                    except Exception:
                        ota_info = None
                bk_status = read_last_backup_status(ctx.backup_dir) or read_last_backup_status(DEFAULT_BACKUP_DIR)
                self._send_json(200, {
                    "ok": True,
                    "stores": stores_list,
                    "fleet_pilot": ctx.db.fleet_pilot_summary(stores_list, offline_sec=offline_s),
                    "licenses": lics_list,
                    "vlm": ctx.db.vlm_summary_today(),
                    "vlm_pool": vlm_pool,
                    "vlm_7d": ctx.db.vlm_history_7d(),
                    "evidence": ctx.db.list_evidence(120),
                    "evidence_storage": {**ctx.db.evidence_storage_stats(), "max_gb": max_gb},
                    "audit": ctx.db.list_audit(120),
                    "system": _system_metrics(),
                    "db": ctx.db.db_stats(),
                    "ota": ota_info,
                    "backup": bk_status,
                    "public_domain": os.environ.get("HUB_PUBLIC_DOMAIN", "").strip(),
                    "tls_status": {
                        "enabled": bool(os.environ.get("HUB_TLS_CERT", "").strip() or os.environ.get("HUB_PUBLIC_DOMAIN", "").strip()),
                        "domain": os.environ.get("HUB_PUBLIC_DOMAIN", "").strip() or os.environ.get("HUB_PUBLIC_HOST", "93.177.102.28"),
                        "trusted_ca": bool(os.environ.get("HUB_PUBLIC_DOMAIN", "").strip()),
                        "self_signed": not bool(os.environ.get("HUB_PUBLIC_DOMAIN", "").strip()),
                        "ssl_script": "/opt/ghost-hub/enable_domain_ssl.sh",
                    },
                    "vlm_ready": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
                    "vlm_model": os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                    "telegram_ready": bool(tg_tok and tg_chat),
                    "telegram_bot_username": tg_bot_user,
                    "telegram_paired_count": sum(1 for l in lics_list if str(l.get("telegram_chat_id") or "").strip()),
                    "telegram_chat_id": tg_chat,
                    "telegram_token_masked": (tg_tok[:6] + "..." + tg_tok[-4:]) if len(tg_tok) > 12 else ("Ayarlı" if tg_tok else ""),
                    "offline_sec": offline_s,
                    "can_issue_keys": can_issue_keys(),
                })
                return

            if path == "/admin/api/store/pilot-report":
                sid = str((qs.get("store_id") or [""])[0]).strip().upper()
                offline_s = float(ctx.db.get_setting("offline_sec") or os.environ.get("HUB_OFFLINE_SEC", "180"))
                stores_list = ctx.db.list_stores(offline_sec=offline_s)
                if sid:
                    match = next((s for s in stores_list if str(s.get("store_id") or "").upper() == sid), None)
                    if match is None:
                        self._send_json(404, {"ok": False, "error": "store_not_found"})
                        return
                    self._send_json(200, {"ok": True, "store": match, "pilot_report": match.get("pilot_report")})
                    return
                self._send_json(200, {"ok": True, "fleet_pilot": ctx.db.fleet_pilot_summary(stores_list, offline_sec=offline_s), "stores": stores_list})
                return

            if path == "/admin/api/store/logs":
                sid = str((qs.get("store_id") or [""])[0]).strip().upper()
                if not sid:
                    self._send_json(400, {"ok": False, "error": "store_id_required"})
                    return
                logs = ctx.db.get_store_logs(sid)
                self._send_json(200, {"ok": True, "store_id": sid, "logs": logs})
                return

            # Stream evidence MP4 / JPG safely
            m_ev = re.fullmatch(r"/admin/api/evidence/([A-Za-z0-9_-]{4,48})\.(mp4|jpg)", path)
            if m_ev:
                cid, ext = m_ev.group(1), m_ev.group(2)
                rec = ctx.db.get_evidence(cid)
                if not rec:
                    self._send_json(404, {"ok": False, "error": "evidence_not_found"})
                    return
                fname = rec["video_file"] if ext == "mp4" else rec["thumb_file"]
                if not fname:
                    self._send_json(404, {"ok": False, "error": "file_missing"})
                    return
                if ext == "mp4":
                    ctx.note_viewing(cid)
                self._send_range(ctx.read_file(Path(fname).name), "video/mp4" if ext == "mp4" else "image/jpeg")
                return

            self._send_json(404, {"ok": False, "error": "not_found"})

        def _handle_license_sync(self, body: Dict[str, Any]) -> None:
            lic_key = str(body.get("license_key") or "").strip()
            lic_id = str(body.get("license_id") or "").strip().upper()
            hwid = re.sub(r"\s+", "", str(body.get("hwid") or "")).upper()
            sig_info = verify_signed_license_key(lic_key, hwid) if lic_key else None
            if sig_info and sig_info.get("valid"):
                lic_id = str(sig_info["license_id"])
            rec = ctx.db.get_license(license_id=lic_id, hwid=hwid)
            if rec is not None:
                active = rec["status"] == "active"
                self._send_json(200 if active else 403, {
                    "ok": active,
                    "status": rec["status"],
                    "license_id": rec["license_id"],
                    "tier": rec["tier"],
                    "max_cameras": rec["max_cameras"],
                    "expires_ymd": rec["expires_ymd"],
                    "daily_vlm_limit": rec["daily_vlm_limit"],
                    "reason": rec.get("revoke_reason") or "",
                })
                return
            if sig_info is not None:
                self._send_json(200 if sig_info["valid"] else 401, {"ok": bool(sig_info["valid"]), "status": "active" if sig_info["valid"] else sig_info["reason"], **sig_info})
                return
            self._send_json(200, {"ok": True, "status": "unregistered", "license_id": lic_id})

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path.rstrip("/")
            if path not in PLAIN_PATHS and not self._is_private_line():
                self._refuse_plain(path)
                return
            body = self._read_json()
            if body is None:
                self._send_json(400, {"ok": False, "error": "invalid_json"})
                return

            # --- Admin auth with brute-force protection ---
            if path == "/admin/login":
                ip = self._client_ip()
                if not ctx.check_login_allowed(ip):
                    self._send_json(429, {"ok": False, "error": "Cok fazla hatali deneme. 5 dakika bekleyin."})
                    return
                if not ctx.is_admin_password(str(body.get("password") or ""), ip):
                    self._send_json(401, {"ok": False, "error": "Yonetici sifresi hatali."})
                    return
                ctx.db.add_audit("admin", "login", ip)
                secure = "Secure; " if isinstance(self.connection, ssl.SSLSocket) else ""
                self._send_json(200, {"ok": True}, extra_headers={
                    "Set-Cookie": f"ghost_hub_sess={ctx.sign_session()}; Path=/; HttpOnly; {secure}SameSite=Strict; Max-Age=604800"
                })
                return

            if path == "/admin/logout":
                self._send_json(200, {"ok": True}, extra_headers={
                    "Set-Cookie": "ghost_hub_sess=; Path=/; HttpOnly; Max-Age=0"
                })
                return

            # --- Public / Store Endpoints ---
            if path == "/api/heartbeat":
                try:
                    row, recovered = ctx.db.record_heartbeat(body, ip_addr=self._client_ip())
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                if recovered:
                    _send_telegram(
                        f"✅ GHOST HUB: {row['store_name']} ({row['store_id']}) tekrar CEVRIMICI oldu! "
                        f"({row['cameras_online']}/{row['cameras_total']} kamera aktif)",
                        db=ctx.db,
                    )
                rec = ctx.db.get_license(license_id=row.get("license_id", ""), hwid=row.get("store_id", ""))
                lic_status = rec["status"] if rec else "active"
                # A command that anybody on the way could have written ("say nothing for twelve hours") waits for a safe line.
                private_line = self._is_private_line()
                cmds = ctx.db.pop_pending_commands(row["store_id"]) if private_line else []
                hb_out: Dict[str, Any] = {
                    "ok": True,
                    "store_id": row["store_id"],
                    "license_status": lic_status,
                    "revoke_reason": (rec or {}).get("revoke_reason", ""),
                    "commands": cmds,
                }
                if private_line and rec is not None:
                    hb_out["license_expires_ymd"] = str(rec.get("expires_ymd") or "")
                    hb_out["license_max_cameras"] = int(rec.get("max_cameras") or 0)
                    hb_out["license_tier"] = str(rec.get("tier") or "")
                self._send_json(200, hb_out)
                return

            if path == "/api/license/sync":
                self._handle_license_sync(body)
                return

            if path == "/api/store/logs":
                sid = re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("hwid") or body.get("store_id") or "")).upper()[:64]
                logs = body.get("logs")
                if not sid or not isinstance(logs, dict):
                    self._send_json(400, {"ok": False, "error": "invalid_logs_payload"})
                    return
                ctx.db.save_store_logs(sid, logs)
                self._send_json(200, {"ok": True, "store_id": sid, "lines": len(logs.get("lines") or [])})
                return

            if path in ("/api/evidence/upload", "/api/evidence/keep", "/api/evidence/delete"):
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                auth = ctx.authorize_backup(hdrs, body)
                if not auth.get("ok"):
                    self._send_json(int(auth.get("status", 401)), {"ok": False, "error": auth.get("error", "unauthorized")})
                    return
                lic = auth["subject"].removeprefix("LIC:")
                sid = re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("hwid") or body.get("store_id") or auth["subject"])).upper()[:64]
                cid = re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("clip_id") or f"ev_{int(time.time())}_{secrets.token_hex(3)}"))[:48]
                there = ctx.db.get_evidence(cid)
                if there is not None and (there["store_id"], there["license_id"]) != (sid, lic):
                    self._send_json(409, {"ok": False, "error": "clip_of_another_store"})
                    return
                if path == "/api/evidence/delete":  # deleted in the store, or no theft after all
                    self._send_json(200, {"ok": True, "deleted": ctx.db.delete_evidence(cid, ctx.evidence_dir)})
                    return
                if path == "/api/evidence/keep":  # confirmed in the store
                    self._send_json(200, {"ok": True, "kept": ctx.db.keep_evidence(cid)})
                    return
                video_b64 = str(body.get("video_b64") or "").strip()
                thumb_b64 = str(body.get("thumb_b64") or "").strip()
                if not video_b64 and not thumb_b64:
                    self._send_json(400, {"ok": False, "error": "video_or_thumb_required"})
                    return
                v_file, t_file, total_sz = "", "", 0
                try:
                    if video_b64:
                        v_raw = base64.b64decode(video_b64, validate=True)
                        if len(v_raw) > MAX_EVIDENCE_VIDEO_BYTES:
                            self._send_json(413, {"ok": False, "error": "video_too_large"})
                            return
                        v_file = f"{cid}.mp4"
                        ctx.store_file(v_file, v_raw)
                        total_sz += len(v_raw)
                    if thumb_b64:
                        t_raw = base64.b64decode(thumb_b64, validate=True)
                        if len(t_raw) <= MAX_EVIDENCE_THUMB_BYTES:
                            t_file = f"{cid}.jpg"
                            ctx.store_file(t_file, t_raw)
                            total_sz += len(t_raw)
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": f"bad_media_b64: {exc}"})
                    return

                ev_row = ctx.db.add_evidence(
                    clip_id=cid,
                    store_id=sid,
                    store_name=str(body.get("store_name") or auth.get("store_name") or sid),
                    license_id=lic,
                    camera_name=str(body.get("camera_name") or "Kamera 1"),
                    reason=str(body.get("reason") or "Supheli gizleme"),
                    confidence=float(body.get("confidence") or 0.0),
                    level=str(body.get("level") or "alarm"),
                    video_file=v_file,
                    thumb_file=t_file,
                    size_bytes=total_sz,
                    keep_hours=float(body.get("keep_hours") or 24.0 * KEEP_CLIPS_DAYS),
                )
                ctx.clean_up()
                self._send_json(200, {"ok": True, "clip_id": ev_row["clip_id"], "size_bytes": total_sz})
                return

            if path == "/api/vlm/verify":
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                auth = ctx.authorize_vlm(hdrs, body)
                if not auth.get("ok"):
                    self._send_json(int(auth.get("status", 401)), {
                        "ok": False,
                        "available": False,
                        "error": auth.get("error", "unauthorized"),
                        "reason": auth.get("reason") or "Gecerli lisans gerekli veya lisans askiya alindi.",
                    })
                    return

                burst_lim = max(5, int(os.environ.get("VLM_BURST_PER_MIN", "15")))
                if not ctx.check_burst(auth["subject"], burst_lim):
                    self._send_json(429, {"ok": False, "available": False, "error": "rate_limited", "reason": "Dakikalik VLM hiz limiti asildi."})
                    return

                allowed, used, limit = ctx.db.consume_vlm_quota(
                    auth["subject"],
                    int(auth["daily_limit"]),
                    tier=str(auth["tier"]),
                    store_name=str(auth.get("store_name") or ""),
                    global_limit=int(auth.get("global_limit") or 0),
                )
                day = utc_day_key()
                if not allowed:
                    self._send_json(429, {
                        "ok": False,
                        "available": False,
                        "error": "daily_quota_exceeded",
                        "quota": {"used": used, "limit": limit, "tier": auth["tier"], "day": day},
                        "reason": f"Gunluk kalici Bulut AI kotasi ({limit}) doldu.",
                    })
                    return

                raw_frames = body.get("frames_b64")
                frames = [f for f in (raw_frames if isinstance(raw_frames, list) else []) if isinstance(f, str) and 100 < len(f) < 480000][:10]
                if not frames:
                    self._send_json(400, {"ok": False, "error": "No valid JPEG frames provided"})
                    return

                if not os.environ.get("GEMINI_API_KEY", "").strip() and ctx.vlm_caller is _call_gemini_2stage:
                    self._send_json(200, {
                        "ok": True,
                        "available": False,
                        "verdict": "uncertain",
                        "action": "suspect",
                        "quota": {"used": used, "limit": limit, "tier": auth["tier"], "day": day},
                        "reason": "GEMINI_API_KEY henuz VDS /opt/ghost-hub/.env dosyasina eklenmedi.",
                    })
                    return

                trigger = str(body.get("trigger") or "unknown")[:48]
                cam = str(body.get("camera_name") or "Kamera")[:48]
                esc_border = bool(body.get("escalate_borderline"))
                distant_cctv = bool(body.get("distant_cctv") or trigger in ("overhead_conceal", "shelf_delta_conceal", "departure_final_check"))
                has_traj = bool(body.get("has_trajectory"))
                has_target_box = bool(body.get("has_target_box"))
                crowded_scene = bool(body.get("crowded_scene"))
                has_post = bool(body.get("has_post_trigger"))
                store_ctx = re.sub(r"[\r\n\t]+", " ", str(body.get("store_context") or "")).strip()[:280]
                traj_hint = " Thin cyan->yellow arrows on the zoomed panel ('EL/CEP ZOOM' or 'HD YAKIN') trace the shopper's wrist/hand movement path." if has_traj else ""
                target_hint = (
                    " | CROWDED STORE TARGET LOCK ('HEDEF'): Multiple shoppers are visible in the store! Evaluate EXCLUSIVELY the single person framed inside the thin bright-green 'HEDEF' corner brackets and ignore all bystanders."
                    if crowded_scene
                    else (
                        " | TARGET LOCK ('HEDEF'): Focus strictly on the person framed inside the thin bright-green 'HEDEF' corner brackets."
                        if has_target_box
                        else ""
                    )
                )
                extra = ""
                if trigger == "team_handoff":
                    extra = " | MULTI-PERSON HANDOFF CHECK: Two shoppers are in frame; check if Person A took a store item from a shelf and passed/dropped it to Person B's hands, clothes, or bag."
                elif trigger == "team_shielding":
                    extra = " | TEAM SHIELDING CHECK: Two overlapping shoppers near a shelf; check if one partially shields the camera while the other conceals a store item into a pocket, coat, or bag."
                elif trigger == "shelf_sweep":
                    extra = " | BULK SHELF-SWEEP CHECK: Check if the shopper rapidly sweeps multiple unpaid items from a shelf into a bag, backpack, or coat."
                elif trigger == "open_bag_drop":
                    extra = " | OPEN BAG / STROLLER DROP CHECK: The shopper's hand hovered above an open bag/backpack/stroller mouth right after shelf interaction and plunged downward into the opening. Verify whether an unpaid store item was dropped inside the bag."
                elif trigger == "waistband_tuck":
                    extra = " | TWO-HAND WAISTBAND / INNER-JACKET TUCK CHECK: After shelf interaction, both hands converged at the central torso/belt/inner-jacket (classic lift-jacket-and-stuff concealment). Verify carefully across frames."
                elif trigger == "crouch_conceal":
                    extra = " | LOW-SHELF CROUCH CONCEALMENT CHECK: Shopper crouched down near a bottom shelf after shelf interaction and lingered/tucked near low coat/backpack/ankles before standing up. Verify whether an unpaid store item was concealed rather than merely inspecting low-shelf labels."
                elif trigger == "in_store_consumption":
                    extra = " | IN-STORE CONSUMPTION CHECK: After shelf interaction, the shopper repeatedly/sustainedly brought an item to their mouth (not a phone call at the ear). Confirm 'theft' if they are eating/drinking unpaid store merchandise in the aisle."
                elif trigger == "package_tamper_detag":
                    extra = " | PACKAGE RIPPING / DETAGGING CHECK: After shelf grab, both hands worked closely together in front of chest/waist with tearing/prying motion (opening a box or removing a security tag). Verify carefully across frames."
                elif trigger == "grab_and_run":
                    extra = " | GRAB-AND-RUN SPRINT CHECK: Immediately after shelf interaction / picking an item, the shopper suddenly sprinted rapidly toward the exit without stopping at the cashier. Confirm 'theft' if fleeing with unpaid merchandise."
                elif trigger == "multi_cue_corroborated":
                    extra = " | MULTI-CUE CORROBORATED CHECK: Multiple independent physical signals (e.g. tracked object disappearance, palm vanish, coat/bag bulge, shelf change, counter-surveillance head scan) fired together within 10s. Review all frames carefully for theft concealment."
                elif trigger == "bulge_conceal":
                    extra = " | COAT / BAG BULGE COMPARISON: Frame #1 shows the shopper BEFORE shelf interaction (flat coat/bag), while later frames show a noticeable coat/hoodie/bag volume expansion after shelf interaction. Compare silhouette before vs after to confirm if unpaid merchandise was stuffed inside."
                elif trigger == "walkout_unpaid_exit":
                    extra = " | OPEN-CARRY WALK-OUT CHECK: The shopper held an object openly after shelf interaction and walked directly toward the exit without stopping at the cashier. Confirm 'theft' if they are walking out carrying unpaid store merchandise, or 'normal' if empty-handed / own item."
                elif trigger == "stroller_cart_conceal":
                    extra = " | STROLLER / PERSONAL TROLLEY DROP CHECK: After shelf/item interaction, the shopper reached sharply downward toward a baby stroller, personal shopping trolley, or low personal bag (NOT an open store basket). Confirm 'theft' if an unpaid store item was dropped/hidden inside, or 'normal' if empty-handed / tending to a child."
                elif trigger == "fast_snatch_conceal":
                    extra = " | RAPID SNATCH-AND-TUCK CHECK: The hand reached outside and plunged VERY FAST (<0.8s) straight into a pocket, waistband, jacket, or bag. Inspect all frames closely even if the hand has motion blur; confirm 'theft' if an outside object was hidden, or 'own_item'/'normal' if empty-handed or clearly their own phone/wallet."
                elif trigger == "object_tracked_conceal":
                    extra = " | TRACKED OBJECT CONCEALMENT: The persistent object tracker locked onto a specific item held in the shopper's hand across multiple frames, tracked its trajectory into a pocket/jacket/bag, and verified the item vanished from both hands and was NOT left behind on the shelf or table. Verify concealment carefully."
                elif trigger == "item_vanish_conceal":
                    extra = " | ITEM-IN-HAND VANISH CHECK: Local palm analysis detected an object visibly held in the shopper's hand that disappeared right after the hand went into a pocket, jacket, hoodie, waistband, or bag and emerged empty. Verify carefully across timestamps."
                elif trigger == "departure_final_check":
                    extra = f" | FULL-ARC DEPARTURE CHECK: This distant shopper interacted with a shelf and is now leaving the aisle. Review earliest frames (#1-#3 at shelf) vs latest frames (#6-#8 departing) to see if an item taken from the shelf disappeared into a pocket, coat, waistband, or personal bag.{traj_hint}"
                elif trigger == "shelf_delta_conceal":
                    extra = f" | SHELF-DELTA + DISTANT CCTV CHECK: Shelf pixels visibly changed where this shopper paused before departing with empty hands. Check left 'RAF' panel + right 'HD YAKIN' close-up to confirm if a store item was concealed into pocket, coat, or bag.{traj_hint}"
                elif distant_cctv:
                    extra = f" | DISTANT CEILING CCTV MODE: Left panel ('RAF') shows the wide aisle/shelf with a thin green box around the tracked shopper; right panel ('HD YAKIN') is a contrast-enhanced close-up of that shopper (face blurred for KVKK).{traj_hint}"
                if not distant_cctv and traj_hint:
                    extra += traj_hint
                if target_hint:
                    extra += target_hint
                if has_post:
                    extra += " | POST-TRIGGER OUTCOME FRAMES INCLUDED: The final 2-3 frames were captured 1.0-1.5s AFTER the concealment motion so you can verify whether the hand emerged empty (item hidden -> theft) or still holds/returned the item."
                if store_ctx:
                    extra += f" | {store_ctx}"

                context_note = f"trigger={trigger}, camera={cam}, frames={len(frames)}{extra}"
                out = ctx.vlm_caller(frames, context_note, esc_border, distant_cctv)
                if not out.get("ok"):
                    self._send_json(200, {
                        "ok": True,
                        "available": False,
                        "verdict": "uncertain",
                        "action": "suspect",
                        "quota": {"used": used, "limit": limit, "tier": auth["tier"], "day": day},
                        "reason": out.get("error") or "vlm_error",
                    })
                    return

                ctx.db.record_vlm_outcome(auth["subject"], out["verdict"], escalated=bool(out.get("escalated")), day_utc=day)
                # Nothing about what somebody did and where: the log of the system is kept for long and is not encrypted.
                print(
                    f"[VLM] subj={auth['subject']} trig={trigger} frames={len(frames)} verdict={out['verdict']} "
                    f"conf={out['confidence']:.2f} esc={bool(out.get('escalated'))} prov={out['provider']}",
                    flush=True,
                )
                self._send_json(200, {
                    "ok": True,
                    "available": True,
                    "provider": out["provider"],
                    "escalated": bool(out.get("escalated")),
                    "verdict": out["verdict"],
                    "confidence": out["confidence"],
                    "item_seen": str(out.get("item_seen") or ""),
                    "hand_after": str(out.get("hand_after") or ""),
                    "action": _to_action(out["verdict"], out["confidence"]),
                    "reason_tr": out["reason_tr"],
                    "quota": {"used": used, "limit": limit, "tier": auth["tier"], "day": day},
                })
                return

            # --- Admin Mutations ---
            if not self._is_admin():
                self._send_json(401, {"ok": False, "error": "unauthorized"})
                return

            if path == "/admin/api/license/create":
                tier = str(body.get("tier") or "PRO").upper()
                max_cams_map = {"STD": 4, "PRO": 8, "ENT": 64, "LFT": 16, "TRL": 4}
                max_cams = int(body.get("max_cameras") or max_cams_map.get(tier, 8))
                days = int(body.get("duration_days") or (36500 if tier == "LFT" else 31))
                quota = int(body.get("daily_vlm_limit") if body.get("daily_vlm_limit") is not None else (250 if tier != "TRL" else 60))
                raw_in = str(body.get("license_key_or_id") or "").strip()
                hwid = re.sub(r"\s+", "", str(body.get("hwid") or "")).upper()
                store_name = str(body.get("store_name") or "").strip()
                email = str(body.get("email") or "").strip()

                lic_key, lic_id = "", ""
                exp_ymd = "20991231" if tier == "LFT" else time.strftime("%Y%m%d", time.gmtime(time.time() + days * 86400))

                if raw_in.upper().startswith(("GP-", "GP2-")):
                    ver = verify_signed_license_key(raw_in, hwid)
                    if not ver.get("valid"):
                        self._send_json(400, {"ok": False, "error": f"Gecersiz GP/GP2 anahtari: {ver.get('reason')}"})
                        return
                    lic_key = raw_in.strip()
                    lic_id = str(ver["license_id"])
                    tier = str(ver["tier"])
                    max_cams = int(ver["max_cameras"])
                    exp_ymd = str(ver["expires_ymd"])
                elif raw_in:
                    lic_id = re.sub(r"[^A-Za-z0-9_-]", "", raw_in).upper()[:24]
                elif can_issue_keys():
                    issued = issue_signed_license(tier=tier, duration_days=days, max_cameras=max_cams, hwid=hwid)
                    if not issued.get("ok"):
                        self._send_json(500, {"ok": False, "error": issued.get("error")})
                        return
                    lic_key, lic_id, exp_ymd = issued["license_key"], issued["license_id"], issued["expires_ymd"]
                else:
                    lic_id = secrets.token_hex(3).upper()

                rec = ctx.db.upsert_license(
                    license_id=lic_id, license_key=lic_key, store_name=store_name, email=email,
                    tier=tier, max_cameras=max_cams, expires_ymd=exp_ymd, hwid=hwid,
                    status="active", daily_vlm_limit=quota,
                )
                ctx.db.add_audit("admin", "license_create", lic_id, f"tier={tier} store={store_name} quota={quota}")
                self._send_json(200, {"ok": True, "license": rec})
                return

            if path == "/admin/api/license/status":
                lid = str(body.get("license_id") or "").strip().upper()
                status = str(body.get("status") or "").strip().lower()
                reason = str(body.get("reason") or "").strip()
                if status not in ("active", "suspended", "revoked"):
                    self._send_json(400, {"ok": False, "error": "invalid status"})
                    return
                rec = ctx.db.set_license_status(lid, status, reason)
                if not rec:
                    self._send_json(404, {"ok": False, "error": "license_not_found"})
                    return
                ctx.db.add_audit("admin", f"license_{status}", lid, reason)
                self._send_json(200, {"ok": True, "license": rec})
                return

            if path == "/admin/api/license/quota":
                lid = str(body.get("license_id") or "").strip().upper()
                lim = int(body.get("daily_vlm_limit") or 0)
                rec = ctx.db.set_license_quota(lid, lim)
                if not rec:
                    self._send_json(404, {"ok": False, "error": "license_not_found"})
                    return
                ctx.db.add_audit("admin", "license_quota", lid, f"daily_vlm_limit={lim}")
                self._send_json(200, {"ok": True, "license": rec})
                return

            if path == "/admin/api/license/extend":
                lid = str(body.get("license_id") or "").strip().upper()
                add_days = int(body.get("days") or 30)
                rec = ctx.db.extend_license(lid, add_days)
                if not rec:
                    self._send_json(404, {"ok": False, "error": "license_not_found"})
                    return
                ctx.db.add_audit("admin", "license_extend", lid, f"+{add_days}d -> {rec['expires_ymd']}")
                self._send_json(200, {"ok": True, "license": rec, "vlm_pool": ctx.vlm_pool_status()})
                return

            if path == "/admin/api/license/update":
                lid = str(body.get("license_id") or "").strip().upper()
                if not lid:
                    self._send_json(400, {"ok": False, "error": "license_id_required"})
                    return
                kwargs: Dict[str, Any] = {}
                for k in ("store_name", "email", "tier", "hwid", "status", "revoke_reason"):
                    if k in body and body[k] is not None:
                        kwargs[k] = str(body[k])
                if "max_cameras" in body and body["max_cameras"] is not None:
                    kwargs["max_cameras"] = int(body["max_cameras"])
                if "daily_vlm_limit" in body and body["daily_vlm_limit"] is not None:
                    kwargs["daily_vlm_limit"] = int(body["daily_vlm_limit"])
                if "expires_ymd" in body and body["expires_ymd"] is not None:
                    kwargs["expires_ymd"] = re.sub(r"[^0-9]", "", str(body["expires_ymd"]))[:8]
                try:
                    rec = ctx.db.update_license(lid, **kwargs)
                    if rec and body.get("add_days"):
                        rec = ctx.db.extend_license(lid, int(body["add_days"]))
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                if not rec:
                    self._send_json(404, {"ok": False, "error": "license_not_found"})
                    return
                if "pinned" in body and body["pinned"] is not None:
                    raw_pins = ctx.db.get_setting("gemini_pinned_licenses") or os.environ.get("VLM_PINNED_LICENSES", "")
                    pin_set = {p.strip().upper() for p in re.split(r"[,;\s]+", raw_pins) if p.strip()}
                    if bool(body["pinned"]):
                        pin_set.add(lid)
                    else:
                        pin_set.discard(lid)
                    ctx.db.set_setting("gemini_pinned_licenses", ",".join(sorted(pin_set)))
                ctx.db.add_audit(
                    "admin",
                    "license_update",
                    lid,
                    f"tier={rec['tier']} exp={rec['expires_ymd']} quota={rec['daily_vlm_limit']} status={rec['status']}",
                )
                self._send_json(200, {"ok": True, "license": rec, "vlm_pool": ctx.vlm_pool_status()})
                return

            if path == "/admin/api/license/delete":
                lid = str(body.get("license_id") or "").strip().upper()
                if not lid:
                    self._send_json(400, {"ok": False, "error": "license_id_required"})
                    return
                deleted = ctx.db.delete_license(lid)
                if not deleted:
                    self._send_json(404, {"ok": False, "error": "license_not_found"})
                    return
                raw_pins = ctx.db.get_setting("gemini_pinned_licenses") or ""
                if raw_pins:
                    pin_set = {p.strip().upper() for p in re.split(r"[,;\s]+", raw_pins) if p.strip()}
                    if lid in pin_set:
                        pin_set.discard(lid)
                        ctx.db.set_setting("gemini_pinned_licenses", ",".join(sorted(pin_set)))
                ctx.db.add_audit("admin", "license_delete", lid, "deleted")
                self._send_json(200, {"ok": True, "deleted": True, "vlm_pool": ctx.vlm_pool_status()})
                return

            if path == "/admin/api/license/bulk-extend":
                add_days = max(1, min(36500, int(body.get("days") or 30)))
                lids = body.get("license_ids") if isinstance(body.get("license_ids"), list) else None
                cnt = ctx.db.extend_licenses_bulk(add_days, license_ids=lids)
                ctx.db.add_audit("admin", "license_bulk_extend", f"{cnt} licenses", f"+{add_days}d")
                self._send_json(200, {"ok": True, "extended_count": cnt})
                return

            if path == "/admin/api/store/extend-trial":
                sid = re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("store_id") or "")).upper()[:64]
                if not sid:
                    self._send_json(400, {"ok": False, "error": "store_id_required"})
                    return
                days = int(body.get("days") or 0)
                exact_ymd = re.sub(r"[^0-9]", "", str(body.get("expires_ymd") or ""))[:8]
                max_cams = int(body.get("max_cameras") or 0)
                stores_all = ctx.db.list_stores(offline_sec=999999.0)
                st_match = next((s for s in stores_all if str(s.get("store_id") or "").upper() == sid), None)
                store_name = str(body.get("store_name") or (st_match or {}).get("store_name") or sid)
                rec = ctx.db.get_license(license_id=str((st_match or {}).get("license_id") or ""), hwid=sid)
                if rec is None:
                    lid_new = f"TRL-{sid[-6:]}" if len(sid) >= 6 else f"TRL-{secrets.token_hex(3).upper()}"
                    base_days = days if days > 0 else 30
                    init_ymd = exact_ymd if len(exact_ymd) == 8 else (
                        "20991231" if base_days >= 30000 else time.strftime("%Y%m%d", time.gmtime(time.time() + base_days * 86400))
                    )
                    rec = ctx.db.upsert_license(
                        license_id=lid_new,
                        store_name=store_name,
                        tier="ENT" if max_cams >= 32 else "TRL",
                        max_cameras=max_cams if max_cams > 0 else 64,
                        expires_ymd=init_ymd,
                        hwid=sid,
                        status="active",
                        daily_vlm_limit=int(body.get("daily_vlm_limit") or 250),
                    )
                else:
                    upd_kw: Dict[str, Any] = {"status": "active", "revoke_reason": ""}
                    if len(exact_ymd) == 8:
                        upd_kw["expires_ymd"] = exact_ymd
                    if max_cams > 0:
                        upd_kw["max_cameras"] = min(99, max_cams)
                    if body.get("daily_vlm_limit") is not None:
                        upd_kw["daily_vlm_limit"] = max(0, int(body["daily_vlm_limit"]))
                    rec = ctx.db.update_license(rec["license_id"], **upd_kw) or rec
                    if len(exact_ymd) != 8 and days > 0:
                        rec = ctx.db.extend_license(rec["license_id"], days) or rec
                cmd_pl = {
                    "expires_ymd": str(rec["expires_ymd"]),
                    "max_cameras": int(rec["max_cameras"]),
                    "tier": str(rec["tier"]),
                    "days": days,
                }
                ctx.db.enqueue_command(sid, "extend_trial", cmd_pl)
                ctx.db.add_audit("admin", "store_extend_trial", sid, f"lic={rec['license_id']} exp={rec['expires_ymd']} cams={rec['max_cameras']}")
                self._send_json(200, {"ok": True, "license": rec, "command_payload": cmd_pl, "vlm_pool": ctx.vlm_pool_status()})
                return

            if path == "/admin/api/vlm/allocate":
                mode = str(body.get("mode") or "exact").strip().lower()
                lid = str(body.get("license_id") or "").strip().upper()
                sid = re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("store_id") or "")).upper()[:64]
                if "global_limit" in body and body["global_limit"] is not None:
                    ctx.db.set_setting("gemini_global_daily_limit", str(max(0, min(500000, int(body["global_limit"])))))
                pool_now = ctx.vlm_pool_status()
                g_lim = max(0, int(pool_now.get("global_limit") or 1500))

                if mode == "reset_all_auto":
                    ctx.db.set_setting("gemini_auto_split", "1")
                    ctx.db.set_setting("gemini_pinned_licenses", "")
                    ctx.db.add_audit("admin", "vlm_allocate", "ALL", f"reset_all_auto pool={g_lim}")
                    self._send_json(200, {"ok": True, "vlm_pool": ctx.vlm_pool_status()})
                    return

                rec = ctx.db.get_license(license_id=lid, hwid=sid)
                if rec is None and sid:
                    stores_all = ctx.db.list_stores(offline_sec=999999.0)
                    st_match = next((s for s in stores_all if str(s.get("store_id") or "").upper() == sid), None)
                    lid_new = lid or (f"TRL-{sid[-6:]}" if len(sid) >= 6 else f"TRL-{secrets.token_hex(3).upper()}")
                    rec = ctx.db.upsert_license(
                        license_id=lid_new,
                        store_name=str((st_match or {}).get("store_name") or sid),
                        tier="TRL",
                        max_cameras=64,
                        expires_ymd=time.strftime("%Y%m%d", time.gmtime(time.time() + 30 * 86400)),
                        hwid=sid,
                        status="active",
                        daily_vlm_limit=g_lim or 250,
                    )
                if rec is None:
                    self._send_json(404, {"ok": False, "error": "license_or_store_not_found"})
                    return

                target_lid = str(rec["license_id"]).upper()
                raw_pins = ctx.db.get_setting("gemini_pinned_licenses") or os.environ.get("VLM_PINNED_LICENSES", "")
                pin_set = {p.strip().upper() for p in re.split(r"[,;\s]+", raw_pins) if p.strip()}

                if mode == "give_all":
                    alloc = max(1, g_lim)
                    ctx.db.set_license_quota(target_lid, alloc)
                    ctx.db.set_setting("gemini_global_daily_limit", str(alloc))
                    ctx.db.set_setting("gemini_auto_split", "1")
                    ctx.db.set_setting("gemini_pinned_licenses", target_lid)  # Exclusive 100% of global pool!
                    detail = f"give_all 100% ({alloc}/{alloc})"
                elif mode == "percent":
                    pct = max(1, min(100, int(body.get("percent") or 50)))
                    alloc = max(1, int(round(g_lim * pct / 100.0)))
                    ctx.db.set_license_quota(target_lid, alloc)
                    pin_set.add(target_lid)
                    ctx.db.set_setting("gemini_auto_split", "1")
                    ctx.db.set_setting("gemini_pinned_licenses", ",".join(sorted(pin_set)))
                    detail = f"percent {pct}% -> {alloc}/{g_lim}"
                elif mode == "reset_auto":
                    pin_set.discard(target_lid)
                    ctx.db.set_setting("gemini_auto_split", "1")
                    ctx.db.set_setting("gemini_pinned_licenses", ",".join(sorted(pin_set)))
                    detail = "reset_auto"
                else:
                    alloc = max(0, min(500000, int(body.get("daily_limit") or 0)))
                    ctx.db.set_license_quota(target_lid, alloc)
                    pin_set.add(target_lid)
                    ctx.db.set_setting("gemini_pinned_licenses", ",".join(sorted(pin_set)))
                    detail = f"exact={alloc}"

                updated_rec = ctx.db.get_license(license_id=target_lid)
                ctx.db.add_audit("admin", "vlm_allocate", target_lid, detail)
                self._send_json(200, {"ok": True, "license": updated_rec, "vlm_pool": ctx.vlm_pool_status()})
                return

            if path == "/admin/api/license/telegram-pair":
                lid = str(body.get("license_id") or "").strip().upper()
                rotate = bool(body.get("rotate"))
                rec = ctx.db.ensure_license_telegram_token(lid, rotate=rotate)
                if not rec:
                    self._send_json(404, {"ok": False, "error": "license_not_found"})
                    return
                bot_user = _tg_get_bot_username(ctx.db)
                tok = str(rec.get("telegram_pair_token") or "")
                priv_url = f"https://t.me/{bot_user}?start={tok}" if (bot_user and tok) else ""
                grp_url = f"https://t.me/{bot_user}?startgroup={tok}" if (bot_user and tok) else ""
                if rotate:
                    ctx.db.add_audit("admin", "license_tg_rotate", lid, "rotated pair token")
                self._send_json(200, {
                    "ok": True,
                    "license_id": rec["license_id"],
                    "store_name": rec.get("store_name") or rec["license_id"],
                    "bot_username": bot_user,
                    "pair_token": tok,
                    "private_url": priv_url,
                    "group_url": grp_url,
                    "telegram_chat_id": rec.get("telegram_chat_id") or "",
                    "telegram_chat_title": rec.get("telegram_chat_title") or "",
                })
                return

            if path == "/admin/api/license/telegram-poll":
                lid = str(body.get("license_id") or "").strip().upper()
                rec = ctx.db.ensure_license_telegram_token(lid, rotate=False)
                if not rec:
                    self._send_json(404, {"ok": False, "error": "license_not_found"})
                    return
                res = _tg_poll_pair_token(str(rec.get("telegram_pair_token") or ""), db=ctx.db)
                if res.get("paired"):
                    updated = ctx.db.bind_license_telegram_chat(
                        license_id=lid,
                        chat_id=str(res["chat_id"]),
                        chat_title=str(res.get("chat_title") or ""),
                    )
                    store_lbl = str((updated or rec).get("store_name") or lid)
                    _send_telegram(
                        f"✅ Ghost Detection Pro — {store_lbl} (Lisans: {lid}) için özel Telegram sohbeti QR ile bağlandı!\n"
                        f"Bu sohbet yalnızca bu lisansın/mağazanın alarmlarına özeldir.",
                        db=ctx.db,
                        chat_id_override=str(res["chat_id"]),
                    )
                    ctx.db.add_audit("admin", "license_tg_pair", lid, f"chat={res.get('chat_title') or res['chat_id']}")
                    self._send_json(200, {"ok": True, "paired": True, "chat_id": res["chat_id"], "chat_title": res.get("chat_title") or "", "license": updated})
                    return
                self._send_json(200, {
                    "ok": bool(res.get("ok", True)),
                    "paired": bool(rec.get("telegram_chat_id")),
                    "chat_id": rec.get("telegram_chat_id") or "",
                    "chat_title": rec.get("telegram_chat_title") or "",
                    "error": res.get("error") or "",
                })
                return

            if path == "/admin/api/store/command":
                sid = str(body.get("store_id") or "").strip().upper()
                cmd = str(body.get("command") or "").strip()
                pl = body.get("payload") if isinstance(body.get("payload"), dict) else {}
                allowed_cmds = {"set_sensitivity", "mute_alerts", "unmute_alerts", "restart_service", "request_summary", "push_pilot_report", "pull_logs", "ota_check", "extend_trial", "run_finetune"}
                if not sid or cmd not in allowed_cmds:
                    self._send_json(400, {"ok": False, "error": "invalid_store_or_command"})
                    return
                queued = ctx.db.enqueue_command(sid, cmd, pl)
                ctx.db.add_audit("admin", f"store_cmd:{cmd}", sid, json.dumps(pl, ensure_ascii=False))
                self._send_json(200, {"ok": True, "command": queued})
                return

            if path == "/admin/api/store/command-bulk":
                cmd = str(body.get("command") or "").strip()
                pl = body.get("payload") if isinstance(body.get("payload"), dict) else {}
                allowed_cmds = {"set_sensitivity", "mute_alerts", "unmute_alerts", "restart_service", "request_summary", "push_pilot_report", "pull_logs", "ota_check", "extend_trial", "run_finetune"}
                if cmd not in allowed_cmds:
                    self._send_json(400, {"ok": False, "error": "invalid_command"})
                    return
                offline_s = float(ctx.db.get_setting("offline_sec") or os.environ.get("HUB_OFFLINE_SEC", "180"))
                cnt = ctx.db.enqueue_command_bulk(cmd, pl, online_only=bool(body.get("online_only", True)), offline_sec=offline_s)
                ctx.db.add_audit("admin", f"store_cmd_bulk:{cmd}", f"{cnt} stores", json.dumps(pl, ensure_ascii=False))
                self._send_json(200, {"ok": True, "queued_count": cnt})
                return

            if path == "/admin/api/ota/publish":
                ver = re.sub(r"[^0-9A-Za-z._-]", "", str(body.get("version") or "")).strip()[:32]
                notes = str(body.get("release_notes") or "").strip()[:300]
                b64 = str(body.get("bundle_b64") or "").strip()
                if not ver or not b64:
                    self._send_json(400, {"ok": False, "error": "version_and_bundle_required"})
                    return
                try:
                    raw_zip = base64.b64decode(b64, validate=True)
                    if not (22 <= len(raw_zip) <= 25 * 1024 * 1024):
                        raise ValueError("invalid_size")
                    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
                        names = [n for n in zf.namelist() if not n.endswith("/")]
                    if not names:
                        raise ValueError("empty_zip")
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": f"invalid_zip:{exc}"})
                    return
                fname = f"ghost_ota_{ver}.zip"
                (ctx.ota_dir / fname).write_bytes(raw_zip)
                sha = hashlib.sha256(raw_zip).hexdigest()
                pub_dom = os.environ.get("HUB_PUBLIC_DOMAIN", "").strip()
                has_tls = bool(pub_dom or os.environ.get("HUB_TLS_CERT", "").strip())
                scheme = "https" if has_tls else "http"
                base_origin = f"{scheme}://{pub_dom or os.environ.get('HUB_PUBLIC_HOST', '93.177.102.28')}"
                manifest = {
                    "version": ver,
                    "release_notes": notes,
                    "published_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "file_count": len(names),
                    "bundle": {
                        "filename": fname,
                        "url": f"{base_origin}/api/ota/file/{fname}",
                        "sha256": sha,
                        "size_bytes": len(raw_zip),
                    },
                    "models": [],
                }
                if body.get("signature"):
                    signed = {**manifest, "signature": str(body["signature"]).strip()}
                elif can_issue_keys():
                    signed = sign_ota_manifest(manifest)
                else:
                    self._send_json(400, {"ok": False, "error": "signing_key_missing"})
                    return
                ctx.db.set_setting("ota_manifest_json", json.dumps(signed, ensure_ascii=False))
                ctx.db.add_audit("admin", "ota_publish", ver, f"{fname} ({len(names)} files, sha={sha[:12]})")
                self._send_json(200, {"ok": True, "manifest": signed})
                return

            if path == "/admin/api/backup/run":
                try:
                    info = run_encrypted_backup(
                        db_path=ctx.db.db_path,
                        backup_dir=ctx.backup_dir,
                        vault=ctx.vault,
                        database_url=ctx.db.database_url,
                    )
                    ctx.db.add_audit("admin", "hub_backup", info["file"], f"{info['size_kb']} KB ({info.get('engine', 'sqlite')}, {info['offsite']})")
                    self._send_json(200, {"ok": True, "backup": info})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if path == "/admin/api/store/notes":
                sid = str(body.get("store_id") or "").strip().upper()
                notes = str(body.get("notes") or "").strip()
                rec = ctx.db.set_store_notes(sid, notes)
                if not rec:
                    self._send_json(404, {"ok": False, "error": "store_not_found"})
                    return
                ctx.db.add_audit("admin", "store_notes", sid, notes[:80])
                self._send_json(200, {"ok": True, "store": rec})
                return

            if path == "/admin/api/store/delete":
                sid = str(body.get("store_id") or "").strip().upper()
                ok = ctx.db.delete_store(sid, ctx.evidence_dir)
                if ok:
                    ctx.db.add_audit("admin", "store_delete", sid, "")
                self._send_json(200, {"ok": ok})
                return

            if path == "/admin/api/evidence/delete":
                cid = str(body.get("clip_id") or "").strip()
                ok = ctx.db.delete_evidence(cid, ctx.evidence_dir)
                if ok:
                    ctx.db.add_audit("admin", "evidence_delete", cid, "")
                self._send_json(200, {"ok": ok})
                return

            if path == "/admin/api/settings":
                if "telegram_bot_token" in body and str(body["telegram_bot_token"]).strip():
                    ctx.db.set_setting("telegram_bot_token", str(body["telegram_bot_token"]).strip())
                    ctx.db.set_setting("telegram_bot_username", "")
                    _tg_get_bot_username(ctx.db)
                if "telegram_chat_id" in body:
                    ctx.db.set_setting("telegram_chat_id", str(body["telegram_chat_id"]).strip())
                if "offline_sec" in body:
                    ctx.db.set_setting("offline_sec", str(max(60, min(3600, int(body["offline_sec"] or 180)))))
                if "evidence_max_gb" in body:
                    ctx.db.set_setting("evidence_max_gb", str(max(1, min(50, int(body["evidence_max_gb"] or 40)))))
                if "gemini_global_daily_limit" in body:
                    ctx.db.set_setting("gemini_global_daily_limit", str(max(0, min(500000, int(body["gemini_global_daily_limit"] or 0)))))
                if "gemini_auto_split" in body:
                    ctx.db.set_setting("gemini_auto_split", "1" if bool(body["gemini_auto_split"]) else "0")
                if "gemini_pinned_licenses" in body:
                    pins = ",".join(
                        sorted({p.strip().upper() for p in re.split(r"[,;\s]+", str(body["gemini_pinned_licenses"] or "")) if p.strip()})
                    )
                    ctx.db.set_setting("gemini_pinned_licenses", pins)
                ctx.db.add_audit("admin", "settings_update", "hub", "updated settings")
                self._send_json(200, {"ok": True, "vlm_pool": ctx.vlm_pool_status()})
                return

            if path == "/admin/api/telegram/test":
                ok, info = _send_telegram("✅ Ghost Central Hub: 7/24 elektrik/internet kesintisi gözcüsü bağlantısı doğrulandı!", db=ctx.db)
                self._send_json(200 if ok else 400, {"ok": ok, "detail": info})
                return

            self._send_json(404, {"ok": False, "error": "not_found"})

    return GhostHubHandler


def _start_offline_watchdog(db: HubDatabase, stop_ev: threading.Event) -> None:
    def _loop() -> None:
        while not stop_ev.wait(30.0):
            try:
                offline_sec = float(db.get_setting("offline_sec") or os.environ.get("HUB_OFFLINE_SEC", "180"))
                dropped = db.find_newly_offline_stores(offline_sec=offline_sec)
                for st in dropped:
                    mins = max(1, int(round((time.time() - float(st["last_seen_ts"])) / 60.0)))
                    _send_telegram(
                        f"🚨 ACİL GHOST HUB: {st['store_name']} ({st['store_id']}) "
                        f"{mins} dk'dır ÇEVRİMDIŞI! Elektrik, internet kesintisi veya sabotaj olabilir.",
                        db=db,
                    )
            except Exception:
                pass

    threading.Thread(target=_loop, name="hub-offline-watchdog", daemon=True).start()


def _start_cleaning(ctx: HubContext, stop_ev: threading.Event, first_after_sec: float = 120.0, every_sec: float = 3600.0) -> None:
    """Encrypts what an older hub has left readable, and deletes on time even if no store sends anything any more.

    Not at once: until then `kur.sh` has found out whether the new hub runs, and could still go back to the old one."""

    def _loop() -> None:
        pause = first_after_sec
        while not stop_ev.wait(pause):
            pause = every_sec
            try:
                ctx.clean_up()
                done = seal_files(ctx.vault, ctx.evidence_dir)
                if done:
                    print(f"{done} eski kanit dosyasi sifrelendi", flush=True)
            except Exception as exc:
                print(f"temizlik yapilamadi: {exc}", flush=True)

    threading.Thread(target=_loop, name="hub-cleaning", daemon=True).start()


class _ProductionHubServer(ThreadingHTTPServer):
    """High-concurrency ThreadingHTTPServer with 128-slot TCP backlog and daemon threads.

    Whoever begins with a TLS handshake gets TLS. In plain text there is only what `PLAIN_PATHS` allows."""

    request_queue_size = 128
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: Tuple[str, int], handler: Any, tls: Callable[[], ssl.SSLContext]) -> None:
        super().__init__(address, handler)
        self._tls = tls

    def finish_request(self, request: Any, client_address: Any) -> None:  # in the thread of this connection
        request.settimeout(15.0)
        try:
            encrypted = request.recv(1, socket.MSG_PEEK) == b"\x16"
            line = self._tls().wrap_socket(request, server_side=True) if encrypted else request
        except OSError:  # a port scanner, or a store that has hung up
            return
        try:
            super().finish_request(line, client_address)
        finally:
            if encrypted:
                self.shutdown_request(line)  # `request` is only its empty shell by now

    def handle_error(self, request: Any, client_address: Any) -> None:
        """A caller that hangs up is no news, and the log keeps no addresses."""
        exc = sys.exc_info()[1]
        if not isinstance(exc, OSError):
            print(f"istek islenemedi: {type(exc).__name__}: {exc}", flush=True)


def main() -> None:
    os.umask(0o077)  # what the hub writes is for the hub alone
    base_dir = Path(__file__).resolve().parent
    load_settings(base_dir)
    host = os.environ.get("HUB_HOST", "0.0.0.0").strip()
    port = int(os.environ.get("HUB_PORT", "80"))
    db_path = Path(os.environ.get("HUB_DB_PATH", str(base_dir / "data" / "hub.db")))
    db_url = os.environ.get("HUB_DATABASE_URL", "").strip() or os.environ.get("DATABASE_URL", "").strip()

    db = HubDatabase(db_path, Vault(_data_key(db_path)), database_url=db_url)
    ctx = HubContext(
        db,
        admin_password=os.environ.get("HUB_ADMIN_PASSWORD", "").strip(),
        admin_password_hash=os.environ.get("HUB_ADMIN_PASSWORD_HASH", "").strip(),
        session_secret=os.environ.get("HUB_SESSION_SECRET", "").strip(),
    )
    own_tls, ctx.tls_proof = open_tls(db_path.parent)
    vouched = "" if ctx.tls_proof else "; sertifika lisans anahtariyla imzali degil: GHOST_LICENSE_PRIVATE_KEY_HEX yok"
    stop_ev = threading.Event()
    _start_offline_watchdog(db, stop_ev)
    _start_cleaning(ctx, stop_ev)

    server = _ProductionHubServer((host, port), make_handler(ctx), lambda: own_tls)
    # Browsers: on their usual port, with a certificate they know if there is one. The stores know the hub's own.
    browser_port = int(os.environ.get("HUB_BROWSER_PORT", "443"))
    try:
        if browser_port:
            panel = _ProductionHubServer((host, browser_port), make_handler(ctx), BrowserTLS(own_tls, BROWSER_CERT).context)
            ctx.browser_port = browser_port
            threading.Thread(target=panel.serve_forever, name="hub-browser-port", daemon=True).start()
    except OSError as exc:
        print(f"{browser_port} numarali kapi acilamadi ({exc}); panel https://...:{port}/ adresinde", flush=True)
    db_desc = f"{mask_database_url(db_url)} [pg-mvcc-pool]" if db.is_postgres else str(db_path)
    print(f"Ghost Central Hub v2.2 listening on {host}:{port} (https{vouched}; db={db_desc}, backlog=128)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        server.server_close()
        db.close()


def _data_key(db_path: Path) -> str:
    """The key for the data. `kur.sh` puts it into the encrypted settings; a hub started by hand keeps its own beside the
    data folder, never in it."""
    key = os.environ.get("HUB_DATA_KEY", "").strip()
    if key:
        return key
    place = db_path.resolve().parent.with_name("hub_data.key")
    if not place.is_file():
        write_private(place, secrets.token_hex(32).encode("ascii"))
    return place.read_text(encoding="ascii").strip()


if __name__ == "__main__":
    main()
