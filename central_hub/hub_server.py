"""Ghost Detection Pro — Central Hub Server (Fleet Panel + Persistent SQLite Licenses & VLM Quota).

Features:
  - Feature #2: Multi-Store Live Fleet Management Panel + 7/24 Heartbeat Offline Telegram Watchdog
  - Feature #3: Persistent SQLite License Registry, 1-Click Remote Suspend/Revoke,
                Online `/api/license/sync`, and Persistent Daily Gemini VLM Quota Proxy (`/api/vlm/verify`)

Runs on Python 3 stdlib + python3-cryptography (~25 MB RAM on Ubuntu 25.04 VDS).
All secrets are loaded strictly from environment variables / `.env` (never hardcoded).
"""

from __future__ import annotations

import hashlib
import hmac
import http.cookies
import json
import os
import re
import secrets
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from hub_db import HubDatabase, utc_day_key
from hub_ui import ADMIN_DASHBOARD_HTML
from license_crypto import can_issue_keys, issue_signed_license, verify_signed_license_key

PROMPT_TEXT = "\n".join([
    "You are a conservative retail loss-prevention security verifier reviewing 4 to 8 chronological frames (oldest to newest, stamped #1 t=0.0s ... #8) of one store shopper.",
    "Faces are blurred for KVKK privacy. If an image is split side-by-side with 'EL/CEP ZOOM' on the right, the left half shows the full shopper and shelf context while the right half is a close-up of the shopper's hands, pockets, waist, or bag.",
    "Be strict and avoid false alarms: ONLY choose 'theft' when you CLEARLY see an unpaid store item taken from a shelf/rack/fridge and visually concealed into a pocket, inside a jacket/clothes, waistband, or bag (or consumed).",
    "Do NOT guess 'theft' when hands look empty, when a shopper merely browses/reaches/walks, when an item is returned to a shelf, when holding merchandise openly in hand, or when low resolution makes it unclear whether any store item was concealed.",
    "Classify into ONE verdict:",
    '- "theft": Clearly takes an unpaid store item and conceals it into a pocket, jacket, under clothes, waistband, or personal bag (or consumes it).',
    '- "own_item": Takes their own phone, wallet, or keys from their own pocket/bag and returns it to their own pocket/bag.',
    '- "placing_back": Picks up a store item and returns it onto a shelf, rack, or counter.',
    '- "normal": Empty hands, walking, browsing, adjusting clothes, touching own pocket without hiding a store item, or carrying merchandise openly.',
    '- "uncertain": Too blurry, too dark, occluded, or ambiguous to confirm concealment.',
    'Return ONLY valid JSON: {"verdict":"theft|own_item|placing_back|normal|uncertain","confidence":0.0,"reason_tr":"Kisa 1 cumle Turkce aciklama"}',
])


def load_dotenv(env_path: str | Path) -> None:
    p = Path(env_path)
    if not p.is_file():
        return
    for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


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
    if v in ("own_item", "placing_back", "normal") and c >= 0.78:
        return "drop"
    return "suspect"


def _send_telegram(text: str) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body = json.dumps({"chat_id": chat_id, "text": text, "disable_web_page_preview": True}).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=8) as r:
            return r.status == 200
    except Exception:
        return False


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


def _call_gemini_model(
    frames_b64: List[str],
    context_note: str,
    model: str,
    *,
    extra_instruction: str = "",
    timeout_sec: float = 12.0,
    thinking_budget: Optional[int] = None,
) -> Dict[str, Any]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {"ok": False, "error": "missing_gemini_api_key"}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(model, safe='')}:generateContent?key={urllib.parse.quote(api_key, safe='')}"
    prompt = f"{PROMPT_TEXT}\n{extra_instruction}\nContext: {context_note}" if extra_instruction else f"{PROMPT_TEXT}\nContext: {context_note}"
    parts: List[Dict[str, Any]] = [{"text": prompt}]
    for b64 in frames_b64:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
    gen_cfg: Dict[str, Any] = {
        "temperature": 0.1,
        "maxOutputTokens": 180,
        "responseMimeType": "application/json",
    }
    if thinking_budget is not None:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": int(thinking_budget)}

    body = json.dumps({"contents": [{"role": "user", "parts": parts}], "generationConfig": gen_cfg}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8", "ignore"))
    except urllib.error.HTTPError as exc:
        try:
            err_j = json.loads(exc.read().decode("utf-8", "ignore"))
            msg = (err_j.get("error") or {}).get("message") or f"gemini_http_{exc.code}"
        except Exception:
            msg = f"gemini_http_{exc.code}"
        return {"ok": False, "error": str(msg)[:160]}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:140]}

    cands = data.get("candidates") or []
    txt = ""
    if cands and isinstance(cands[0], dict):
        p_list = ((cands[0].get("content") or {}).get("parts")) or []
        txt = "".join(str(p.get("text") or "") for p in p_list if isinstance(p, dict))
    parsed = _parse_json_loose(txt)
    if not parsed:
        return {"ok": False, "error": "gemini_parse_failed"}
    return {
        "ok": True,
        "provider": model,
        "verdict": str(parsed.get("verdict") or "uncertain").lower(),
        "confidence": max(0.0, min(1.0, float(parsed.get("confidence") or 0.0))),
        "reason_tr": str(parsed.get("reason_tr") or "")[:180],
    }


def _call_gemini_2stage(frames_b64: List[str], context_note: str, escalate_borderline: bool, distant_cctv: bool) -> Dict[str, Any]:
    lite = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    pro = os.environ.get("GEMINI_PRO_MODEL", "gemini-3.5-flash").strip() or "gemini-3.5-flash"
    s1 = _call_gemini_model(frames_b64, context_note, lite, timeout_sec=10.0)
    if not s1.get("ok"):
        return s1

    v = s1["verdict"]
    c = float(s1["confidence"])
    should_esc = (
        v == "uncertain"
        or (v == "theft" and c < (0.85 if distant_cctv else 0.80))
        or (v == "normal" and c < (0.85 if distant_cctv else 0.80))
        or (escalate_borderline and v == "normal" and c < (0.88 if distant_cctv else 0.83))
    )
    if pro and pro != lite and should_esc:
        s2_note = (
            "Second-pass distant ceiling CCTV expert review: compare the left 'RAF' wide-aisle panel and the right 'HD YAKIN' enhanced close-up across timestamps. Confirm 'theft' ONLY if you see the tracked shopper (green box) take a store product from a shelf/rack and conceal it inside a pocket, jacket, coat, waistband, or personal bag (or consume it)."
            if distant_cctv
            else "Second-pass expert review: examine the EL/CEP ZOOM panels and timestamps extra carefully for fast sleight-of-hand pocket, coat, waistband, or bag concealment vs normal shopping."
        )
        s2 = _call_gemini_model(frames_b64, context_note, pro, extra_instruction=s2_note, timeout_sec=12.0, thinking_budget=0)
        if s2.get("ok"):
            return {**s2, "provider": f"{lite}->{pro}", "escalated": True}
    return {**s1, "escalated": False}


class HubContext:
    def __init__(self, db: HubDatabase, *, admin_password: str, session_secret: str) -> None:
        self.db = db
        self.admin_password = admin_password
        self.session_secret = session_secret or secrets.token_hex(32)
        self.started_at = time.time()
        self._burst_lock = threading.Lock()
        self._burst: Dict[Tuple[str, int], int] = {}
        self.vlm_caller = _call_gemini_2stage  # overridable in unit tests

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

    def check_burst(self, subject: str, limit_per_min: int) -> bool:
        bucket = int(time.time() // 60)
        key = (subject, bucket)
        with self._burst_lock:
            if len(self._burst) > 1000:
                self._burst = {k: v for k, v in self._burst.items() if k[1] >= bucket - 1}
            cnt = self._burst.get(key, 0) + 1
            self._burst[key] = cnt
            return cnt <= limit_per_min

    def authorize_vlm(self, headers: Dict[str, str], body: Dict[str, Any]) -> Dict[str, Any]:
        lic_key = str(body.get("license_key") or headers.get("x-ghost-license-key") or "").strip()
        lic_id = str(body.get("license_id") or headers.get("x-ghost-license") or "").strip().upper()
        hwid = re.sub(r"\s+", "", str(body.get("hwid") or headers.get("x-ghost-hwid") or "")).upper()
        ua = str(headers.get("user-agent") or "")

        paid_def = max(10, int(os.environ.get("VLM_DAILY_QUOTA_PAID", "250")))
        trial_def = max(5, int(os.environ.get("VLM_DAILY_QUOTA_TRIAL", "60")))
        free_def = max(5, int(os.environ.get("VLM_DAILY_QUOTA_FREE_TRIAL", "30")))

        # 1) Signed Ed25519 key (GP / GP2)
        if lic_key:
            ver = verify_signed_license_key(lic_key, hwid)
            if not ver.get("valid"):
                return {"ok": False, "status": 401, "error": f"license_{ver.get('reason', 'invalid')}"}
            vid = str(ver["license_id"])
            rec = self.db.get_license(license_id=vid, hwid=hwid)
            if rec is not None:
                if rec["status"] != "active":
                    return {"ok": False, "status": 403, "error": f"license_{rec['status']}", "reason": rec.get("revoke_reason") or "Lisans askiya alindi/iptal edildi."}
                limit = int(rec["daily_vlm_limit"])
                store_name = str(rec.get("store_name") or "")
            else:
                limit = paid_def if ver["is_paid"] else trial_def
                store_name = ""
            return {"ok": True, "subject": f"LIC:{vid}", "tier": ver["tier"], "daily_limit": limit, "store_name": store_name}

        # 2) Registered license_id in SQLite (revocation / quota check)
        if lic_id:
            rec = self.db.get_license(license_id=lic_id)
            if rec is not None and rec["status"] != "active":
                return {"ok": False, "status": 403, "error": f"license_{rec['status']}", "reason": rec.get("revoke_reason") or "Lisans askiya alindi/iptal edildi."}

        # 3) Active unpaid trial via official client HWID
        if re.fullmatch(r"[A-Z0-9_-]{8,64}", hwid) and ua.startswith("GhostDetectionPro-VLM/"):
            rec = self.db.get_license(hwid=hwid)
            if rec is not None:
                if rec["status"] != "active":
                    return {"ok": False, "status": 403, "error": f"license_{rec['status']}", "reason": rec.get("revoke_reason") or "HWID askiya alindi/iptal edildi."}
                return {"ok": True, "subject": f"HWID:{hwid}", "tier": rec["tier"], "daily_limit": int(rec["daily_vlm_limit"]), "store_name": str(rec.get("store_name") or "")}
            return {"ok": True, "subject": f"HWID:{hwid}", "tier": "TRIAL_HWID", "daily_limit": free_def, "store_name": ""}

        return {"ok": False, "status": 401, "error": "license_required"}


def make_handler(ctx: HubContext):
    class GhostHubHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return  # quiet structured logging

        def _client_ip(self) -> str:
            xf = self.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            return xf or (self.client_address[0] if self.client_address else "")

        def _send_bytes(self, code: int, body: bytes, content_type: str, extra_headers: Optional[Dict[str, str]] = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Ghost-License, X-Ghost-License-Key, X-Ghost-HWID")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, payload: Dict[str, Any], extra_headers: Optional[Dict[str, str]] = None) -> None:
            self._send_bytes(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", extra_headers)

        def _read_json(self, max_bytes: int = 4_500_000) -> Optional[Dict[str, Any]]:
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
            if auth.startswith("Bearer ") and ctx.admin_password:
                return hmac.compare_digest(auth[7:].strip(), ctx.admin_password)
            return False

        def do_OPTIONS(self) -> None:
            self._send_bytes(204, b"", "text/plain")

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/":
                self._send_bytes(200, ADMIN_DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/health":
                stores = ctx.db.list_stores()
                vlm = ctx.db.vlm_summary_today()
                self._send_json(200, {
                    "ok": True,
                    "service": "ghost-central-hub",
                    "stores_online": sum(1 for s in stores if s["online"]),
                    "stores_total": len(stores),
                    "vlm_ready": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
                    "vlm_calls_today": vlm["total_calls"],
                    "uptime_sec": round(time.time() - ctx.started_at, 1),
                })
                return

            if path == "/api/vlm/verify":
                self._send_json(200, {
                    "ok": True,
                    "ready": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
                    "provider": os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                    "escalation_provider": os.environ.get("GEMINI_PRO_MODEL", "gemini-3.5-flash"),
                    "auth_enforced": True,
                    "persistent_sqlite_quota": True,
                    "daily_quota_paid": int(os.environ.get("VLM_DAILY_QUOTA_PAID", "250")),
                    "daily_quota_trial": int(os.environ.get("VLM_DAILY_QUOTA_FREE_TRIAL", "30")),
                })
                return

            if path == "/api/license/sync":
                lic_id = (qs.get("license_id") or [""])[0]
                hwid = (qs.get("hwid") or [""])[0]
                self._handle_license_sync({"license_id": lic_id, "hwid": hwid})
                return

            if path == "/admin/api/overview":
                if not self._is_admin():
                    self._send_json(401, {"ok": False, "error": "unauthorized"})
                    return
                self._send_json(200, {
                    "ok": True,
                    "stores": ctx.db.list_stores(),
                    "licenses": ctx.db.list_licenses(),
                    "vlm": ctx.db.vlm_summary_today(),
                    "audit": ctx.db.list_audit(60),
                    "system": _system_metrics(),
                    "vlm_ready": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
                    "vlm_model": os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                    "telegram_ready": bool(os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID")),
                    "can_issue_keys": can_issue_keys(),
                })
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
            body = self._read_json()
            if body is None:
                self._send_json(400, {"ok": False, "error": "invalid_json"})
                return

            # --- Admin auth ---
            if path == "/admin/login":
                pw = str(body.get("password") or "")
                if not ctx.admin_password or not hmac.compare_digest(pw, ctx.admin_password):
                    self._send_json(401, {"ok": False, "error": "Yonetici sifresi hatali."})
                    return
                tok = ctx.sign_session()
                self._send_json(200, {"ok": True}, extra_headers={
                    "Set-Cookie": f"ghost_hub_sess={tok}; Path=/; HttpOnly; SameSite=Lax; Max-Age=604800"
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
                    _send_telegram(f"✅ GHOST HUB: {row['store_name']} ({row['store_id']}) tekrar CEVRIMICI oldu! ({row['cameras_online']}/{row['cameras_total']} kamera aktif)")
                rec = ctx.db.get_license(license_id=row.get("license_id", ""), hwid=row.get("store_id", ""))
                lic_status = rec["status"] if rec else "active"
                self._send_json(200, {
                    "ok": True,
                    "store_id": row["store_id"],
                    "license_status": lic_status,
                    "revoke_reason": (rec or {}).get("revoke_reason", ""),
                })
                return

            if path == "/api/license/sync":
                self._handle_license_sync(body)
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
                frames = [f for f in (raw_frames if isinstance(raw_frames, list) else []) if isinstance(f, str) and 100 < len(f) < 480000][:8]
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
                distant_cctv = bool(body.get("distant_cctv") or trigger == "overhead_conceal")
                extra = ""
                if trigger == "team_handoff":
                    extra = " | MULTI-PERSON HANDOFF CHECK: Two shoppers are in frame; check if Person A took a store item from a shelf and passed/dropped it to Person B's hands, clothes, or bag."
                elif trigger == "team_shielding":
                    extra = " | TEAM SHIELDING CHECK: Two overlapping shoppers near a shelf; check if one partially shields the camera while the other conceals a store item into a pocket, coat, or bag."
                elif trigger == "shelf_sweep":
                    extra = " | BULK SHELF-SWEEP CHECK: Check if the shopper rapidly sweeps multiple unpaid items from a shelf into a bag, backpack, or coat."
                elif distant_cctv:
                    extra = " | DISTANT CEILING CCTV MODE: Left panel ('RAF') shows the wide aisle/shelf with a thin green box around the tracked shopper; right panel ('HD YAKIN') is a contrast-enhanced close-up of that shopper (face blurred for KVKK)."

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
                self._send_json(200, {
                    "ok": True,
                    "available": True,
                    "provider": out["provider"],
                    "escalated": bool(out.get("escalated")),
                    "verdict": out["verdict"],
                    "confidence": out["confidence"],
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
                max_cams_map = {"STD": 4, "PRO": 8, "ENT": 32, "LFT": 16, "TRL": 4}
                max_cams = int(body.get("max_cameras") or max_cams_map.get(tier, 8))
                days = int(body.get("duration_days") or (36500 if tier == "LFT" else 31))
                quota = int(body.get("daily_vlm_limit") if body.get("daily_vlm_limit") is not None else (250 if tier != "TRL" else 60))
                raw_in = str(body.get("license_key_or_id") or "").strip()
                hwid = re.sub(r"\s+", "", str(body.get("hwid") or "")).upper()
                store_name = str(body.get("store_name") or "").strip()
                email = str(body.get("email") or "").strip()

                lic_key = ""
                lic_id = ""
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
                    lic_key = issued["license_key"]
                    lic_id = issued["license_id"]
                    exp_ymd = issued["expires_ymd"]
                else:
                    lic_id = secrets.token_hex(3).upper()

                rec = ctx.db.upsert_license(
                    license_id=lic_id,
                    license_key=lic_key,
                    store_name=store_name,
                    email=email,
                    tier=tier,
                    max_cameras=max_cams,
                    expires_ymd=exp_ymd,
                    hwid=hwid,
                    status="active",
                    daily_vlm_limit=quota,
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

            if path == "/admin/api/store/delete":
                sid = str(body.get("store_id") or "").strip().upper()
                ok = ctx.db.delete_store(sid)
                if ok:
                    ctx.db.add_audit("admin", "store_delete", sid, "")
                self._send_json(200, {"ok": ok})
                return

            self._send_json(404, {"ok": False, "error": "not_found"})

    return GhostHubHandler


def _start_offline_watchdog(db: HubDatabase, stop_ev: threading.Event, offline_sec: float = 180.0) -> None:
    def _loop() -> None:
        while not stop_ev.wait(30.0):
            try:
                dropped = db.find_newly_offline_stores(offline_sec=offline_sec)
                for st in dropped:
                    mins = max(1, int(round((time.time() - float(st["last_seen_ts"])) / 60.0)))
                    _send_telegram(
                        f"🚨 ACİL GHOST HUB: {st['store_name']} ({st['store_id']}) "
                        f"{mins} dk'dır ÇEVRİMDIŞI! Elektrik, internet kesintisi veya sabotaj olabilir."
                    )
            except Exception:
                pass

    threading.Thread(target=_loop, name="hub-offline-watchdog", daemon=True).start()


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    load_dotenv(base_dir / ".env")
    host = os.environ.get("HUB_HOST", "0.0.0.0").strip()
    port = int(os.environ.get("HUB_PORT", "8787"))
    db_path = os.environ.get("HUB_DB_PATH", str(base_dir / "data" / "hub.db"))
    admin_pw = os.environ.get("HUB_ADMIN_PASSWORD", "").strip()
    sess_sec = os.environ.get("HUB_SESSION_SECRET", "").strip() or secrets.token_hex(32)
    offline_sec = float(os.environ.get("HUB_OFFLINE_SEC", "180"))

    db = HubDatabase(db_path)
    ctx = HubContext(db, admin_password=admin_pw, session_secret=sess_sec)
    stop_ev = threading.Event()
    _start_offline_watchdog(db, stop_ev, offline_sec=offline_sec)

    server = ThreadingHTTPServer((host, port), make_handler(ctx))
    print(f"Ghost Central Hub listening on http://{host}:{port} (db={db_path})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        server.server_close()


if __name__ == "__main__":
    main()
