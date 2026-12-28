"""Ghost Detection Pro — Central Hub Server v2.0 (Enterprise Command Plane on VDS).

Features:
  - Feature #2: Multi-Store Live Fleet Management Panel + 7/24 Heartbeat Offline Telegram Watchdog
  - Feature #3: Persistent SQLite License Registry, 1-Click Remote Suspend/Revoke,
                Online `/api/license/sync`, and Persistent Daily Gemini VLM Quota Proxy (`/api/vlm/verify`)
                with Resilient Multi-Model 503 Fallback (`gemini-3.5-flash-lite` -> `gemini-2.5-flash-lite` -> `gemini-2.5-flash`)
  - Feature #4: Encrypted/KVKK Cloud Evidence MP4+JPG Archive (60 GB VDS, 30-day / 40 GB auto-prune, HTTP Range streaming)
  - Feature #5: Zero-Port-Forward Remote Store Command Queue (sensitivity, mute, restart, summary via heartbeat)
  - Hardened Security: Login brute-force rate limiter (5 attempts / 5 min per IP), HttpOnly HMAC sessions, security headers.

Runs on Python 3 stdlib + python3-cryptography (~20 MB RAM on Ubuntu 25.04 VDS).
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import hmac
import http.client
import http.cookies
import json
import os
import re
import secrets
import shutil
import ssl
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
    "You are an expert retail loss-prevention security verifier reviewing 4 to 10 chronological frames (oldest to newest, stamped #1 t=0.0s ... #10) of one tracked person.",
    "Faces are blurred for KVKK privacy. If an image is split side-by-side with 'EL/CEP ZOOM' on the right, the left half shows the full person and surroundings while the right half is a sharpened close-up of hands, pockets, waist, or bag (thin cyan->yellow arrows trace recent wrist movement).",
    "First observe step-by-step across frames: (1) item_seen: did the person hold/grab any product/object in hand? (2) action_flow: where did the hand/item move (shelf -> pocket/waistband/coat/bag/mouth vs shelf -> back onto shelf vs own pocket -> own phone)? (3) hand_after: did the hand emerge empty after touching a pocket/coat/bag?",
    "Choose 'theft' whenever the person holds or picks up ANY object/item (from a shelf, rack, fridge, counter, table, or even already holding it in frame #1) and visually tucks, stuffs, hides, drops, or slips it into a pocket, waistband, inside a jacket/hoodie/shirt, or inside a personal bag/stroller — OR puts an unpaid item to their mouth to consume it, OR sprints out / walks out unpaid.",
    "Do NOT require a supermarket shelf to be visible! Tight camera angles, test/demo rooms, and close-up CCTV views often crop shelves out — if an object that did NOT come out of their own pocket is visibly hidden/stuffed inside a pocket, hoodie, coat, waistband, or bag, classify it as 'theft'!",
    "Cameras may be mounted at high ceiling angles (45-75 deg top-down), 90-deg side aisle profiles, back/diagonal corners, or wide lenses with distant shoppers. From steep/top-down/rear angles, examine shelf-reach followed by elbows pulling tightly inward into chest/waist/coat/open bag, sudden jacket/bag bulge, crouched low-shelf tuck, or an item disappearing from hand before walking away.",
    "Avoid false alarms strictly ONLY when: hands are empty throughout (even if resting inside pockets!), merely walking/browsing, touching face/chin/glasses/hair, adjusting shirt/hoodie/collar/belt without hiding an object, placing merchandise into an open store shopping basket or wheeled shopping cart ('normal'), returning an item back onto a shelf/table ('placing_back'), holding an item openly without hiding it, or pulling their OWN phone/wallet/keys OUT of their own pocket/bag first and putting it back ('own_item').",
    "Classify into ONE verdict:",
    '- "theft": Conceals/stuffs/drops an item into a pocket, jacket, hoodie, under clothes, waistband, or bag, consumes an unpaid item, or flees unpaid.',
    '- "own_item": Takes their own phone, wallet, or keys OUT of their own pocket/bag and returns it to their own pocket/bag.',
    '- "placing_back": Picks up an item and puts it back down onto a shelf, rack, table, or counter.',
    '- "normal": Empty hands, walking, browsing, adjusting clothes without hiding an object, or holding an item openly without concealing it.',
    '- "uncertain": Too blurry, too dark, occluded, or genuinely ambiguous.',
    'Return ONLY valid JSON with observations FIRST: {"item_seen":"yes|no|unclear","action_flow":"short 6-12 word English motion summary","hand_after":"empty|holding|put_back|unclear","verdict":"theft|own_item|placing_back|normal|uncertain","confidence":0.0,"reason_tr":"Kisa 1 cumle Turkce aciklama"}',
])

MAX_EVIDENCE_VIDEO_BYTES = 12 * 1024 * 1024  # 12 MB safety cap per 10s clip
MAX_EVIDENCE_THUMB_BYTES = 1 * 1024 * 1024   # 1 MB safety cap per thumbnail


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


def _send_telegram(text: str, *, db: Optional[HubDatabase] = None) -> Tuple[bool, str]:
    token = (db.get_setting("telegram_bot_token") if db else "") or os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = (db.get_setting("telegram_chat_id") if db else "") or os.environ.get("TELEGRAM_CHAT_ID", "").strip()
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

    def post_json(self, path_and_query: str, body: bytes, timeout_sec: float = 11.0) -> Tuple[int, bytes]:
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        last_exc: Optional[BaseException] = None
        for attempt in range(2):
            conn = self._acquire(timeout_sec)
            reused = conn.sock is not None
            try:
                conn.request("POST", path_and_query, body=body, headers=headers)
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
    path_q = f"/v1beta/models/{urllib.parse.quote(model, safe='')}:generateContent?key={urllib.parse.quote(api_key, safe='')}"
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
        status, raw = _GEMINI_POOL.post_json(path_q, body, timeout_sec=timeout_sec)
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
    """2-stage Gemini Vision with live-verified 503 fallback & real Stage-2 Pro reasoning chain.

    Stage-1 fast chain: gemini-3.5-flash-lite -> gemini-3.1-flash-lite -> gemini-3-flash-preview
    Stage-2 expert chain: gemini-3-flash-preview -> gemini-3.5-flash-lite (thinkingBudget=512)
    """
    lite_primary = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    pro_primary = os.environ.get("GEMINI_PRO_MODEL", "gemini-3-flash-preview").strip() or "gemini-3-flash-preview"

    stage1_chain: List[str] = []
    for m in (lite_primary, "gemini-3.1-flash-lite", "gemini-3-flash-preview"):
        if m and m not in stage1_chain:
            stage1_chain.append(m)

    s1: Dict[str, Any] = {"ok": False, "error": "no_models"}
    for m in stage1_chain:
        s1 = _call_gemini_model(frames_b64, context_note, m, timeout_sec=6.5)
        if s1.get("ok") or not s1.get("transient"):
            break
    if not s1.get("ok"):
        return s1

    v = s1["verdict"]
    c = float(s1["confidence"])
    should_esc = (
        v == "uncertain"
        or (v == "theft" and c < (0.88 if distant_cctv else 0.86))
        or (v == "normal" and c < 0.90)
        or (escalate_borderline and v in ("normal", "own_item", "placing_back") and c < 0.94)
    )
    if should_esc:
        s2_note = (
            "Second-pass distant ceiling CCTV expert review: carefully compare the left 'RAF' wide-aisle panel and the right 'HD YAKIN' enhanced close-up (including any thin cyan->yellow hand trajectory arrows) across all timestamps from start to finish. Check whether a store item was taken from the shelf/rack and visibly concealed inside a pocket, jacket, coat, waistband, or personal bag before walking away. Still avoid false alarms on empty-handed browsing."
            if distant_cctv
            else "Second-pass expert review: examine the EL/CEP ZOOM panels and timestamps extra carefully for fast sleight-of-hand pocket, coat, waistband, or bag concealment vs normal shopping."
        )
        stage2_specs: List[Tuple[str, Optional[int]]] = []
        if pro_primary and pro_primary != s1["provider"]:
            stage2_specs.append((pro_primary, None))
        if "gemini-3-flash-preview" != pro_primary and "gemini-3-flash-preview" != s1["provider"]:
            stage2_specs.append(("gemini-3-flash-preview", None))
        # Guaranteed reasoning fallback using 512-token thinking budget on Flash-Lite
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
        admin_password: str,
        session_secret: str,
        evidence_dir: Optional[Path] = None,
    ) -> None:
        self.db = db
        self.admin_password = admin_password
        self.session_secret = session_secret or secrets.token_hex(32)
        self.evidence_dir = Path(evidence_dir) if evidence_dir is not None else (db.db_path.parent / "evidence")
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.started_at = time.time()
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

    def authorize_vlm(self, headers: Dict[str, str], body: Dict[str, Any]) -> Dict[str, Any]:
        lic_key = str(body.get("license_key") or headers.get("x-ghost-license-key") or "").strip()
        lic_id = str(body.get("license_id") or headers.get("x-ghost-license") or "").strip().upper()
        hwid = re.sub(r"\s+", "", str(body.get("hwid") or headers.get("x-ghost-hwid") or "")).upper()
        ua = str(headers.get("user-agent") or "")

        paid_def = max(10, int(os.environ.get("VLM_DAILY_QUOTA_PAID", "250")))
        trial_def = max(5, int(os.environ.get("VLM_DAILY_QUOTA_TRIAL", "120")))
        free_def = max(5, int(os.environ.get("VLM_DAILY_QUOTA_FREE_TRIAL", "120")))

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

        if lic_id:
            rec = self.db.get_license(license_id=lic_id)
            if rec is not None and rec["status"] != "active":
                return {"ok": False, "status": 403, "error": f"license_{rec['status']}", "reason": rec.get("revoke_reason") or "Lisans askiya alindi/iptal edildi."}

        if re.fullmatch(r"[A-Z0-9_-]{8,64}", hwid) and ua.startswith(("GhostDetectionPro-VLM/", "GhostDetection-")):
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
            xf = self.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            return xf or (self.client_address[0] if self.client_address else "")

        def _security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Ghost-License, X-Ghost-License-Key, X-Ghost-HWID")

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

        def _send_file_range(self, file_path: Path, content_type: str) -> None:
            if not file_path.is_file():
                self._send_json(404, {"ok": False, "error": "file_not_found"})
                return
            total = file_path.stat().st_size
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
            with open(file_path, "rb") as fh:
                fh.seek(start)
                rem = length
                while rem > 0:
                    chunk = fh.read(min(65536, rem))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    rem -= len(chunk)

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
                ev_st = ctx.db.evidence_storage_stats()
                self._send_json(200, {
                    "ok": True,
                    "service": "ghost-central-hub",
                    "version": "2.0.0",
                    "stores_online": sum(1 for s in stores if s["online"]),
                    "stores_total": len(stores),
                    "vlm_ready": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
                    "vlm_calls_today": vlm["total_calls"],
                    "evidence_clips": ev_st["count"],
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

            # --- Admin-protected GET routes ---
            if not self._is_admin():
                self._send_json(401, {"ok": False, "error": "unauthorized"})
                return

            if path == "/admin/api/overview":
                tg_tok = ctx.db.get_setting("telegram_bot_token") or os.environ.get("TELEGRAM_BOT_TOKEN", "")
                tg_chat = ctx.db.get_setting("telegram_chat_id") or os.environ.get("TELEGRAM_CHAT_ID", "")
                offline_s = float(ctx.db.get_setting("offline_sec") or os.environ.get("HUB_OFFLINE_SEC", "180"))
                max_gb = float(ctx.db.get_setting("evidence_max_gb") or os.environ.get("HUB_EVIDENCE_MAX_GB", "40"))
                self._send_json(200, {
                    "ok": True,
                    "stores": ctx.db.list_stores(offline_sec=offline_s),
                    "licenses": ctx.db.list_licenses(),
                    "vlm": ctx.db.vlm_summary_today(),
                    "vlm_7d": ctx.db.vlm_history_7d(),
                    "evidence": ctx.db.list_evidence(60),
                    "evidence_storage": {**ctx.db.evidence_storage_stats(), "max_gb": max_gb},
                    "audit": ctx.db.list_audit(60),
                    "system": _system_metrics(),
                    "vlm_ready": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
                    "vlm_model": os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                    "telegram_ready": bool(tg_tok and tg_chat),
                    "telegram_chat_id": tg_chat,
                    "telegram_token_masked": (tg_tok[:6] + "..." + tg_tok[-4:]) if len(tg_tok) > 12 else ("Ayarlı" if tg_tok else ""),
                    "offline_sec": offline_s,
                    "can_issue_keys": can_issue_keys(),
                })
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
                safe_path = ctx.evidence_dir / Path(fname).name
                self._send_file_range(safe_path, "video/mp4" if ext == "mp4" else "image/jpeg")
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

            # --- Admin auth with brute-force protection ---
            if path == "/admin/login":
                ip = self._client_ip()
                if not ctx.check_login_allowed(ip):
                    self._send_json(429, {"ok": False, "error": "Cok fazla hatali deneme. 5 dakika bekleyin."})
                    return
                pw = str(body.get("password") or "")
                if not ctx.admin_password or not hmac.compare_digest(pw, ctx.admin_password):
                    ctx.record_login_failure(ip)
                    self._send_json(401, {"ok": False, "error": "Yonetici sifresi hatali."})
                    return
                ctx.clear_login_failures(ip)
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
                    _send_telegram(
                        f"✅ GHOST HUB: {row['store_name']} ({row['store_id']}) tekrar CEVRIMICI oldu! "
                        f"({row['cameras_online']}/{row['cameras_total']} kamera aktif)",
                        db=ctx.db,
                    )
                rec = ctx.db.get_license(license_id=row.get("license_id", ""), hwid=row.get("store_id", ""))
                lic_status = rec["status"] if rec else "active"
                cmds = ctx.db.pop_pending_commands(row["store_id"])
                self._send_json(200, {
                    "ok": True,
                    "store_id": row["store_id"],
                    "license_status": lic_status,
                    "revoke_reason": (rec or {}).get("revoke_reason", ""),
                    "commands": cmds,
                })
                return

            if path == "/api/license/sync":
                self._handle_license_sync(body)
                return

            if path == "/api/evidence/upload":
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                auth = ctx.authorize_vlm(hdrs, body)
                if not auth.get("ok"):
                    self._send_json(int(auth.get("status", 401)), {"ok": False, "error": auth.get("error", "unauthorized")})
                    return
                sid = re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("hwid") or body.get("store_id") or auth["subject"])).upper()[:64]
                cid = re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("clip_id") or f"ev_{int(time.time())}_{secrets.token_hex(3)}"))[:48]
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
                        (ctx.evidence_dir / v_file).write_bytes(v_raw)
                        total_sz += len(v_raw)
                    if thumb_b64:
                        t_raw = base64.b64decode(thumb_b64, validate=True)
                        if len(t_raw) <= MAX_EVIDENCE_THUMB_BYTES:
                            t_file = f"{cid}.jpg"
                            (ctx.evidence_dir / t_file).write_bytes(t_raw)
                            total_sz += len(t_raw)
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": f"bad_media_b64: {exc}"})
                    return

                ev_row = ctx.db.add_evidence(
                    clip_id=cid,
                    store_id=sid,
                    store_name=str(body.get("store_name") or auth.get("store_name") or sid),
                    license_id=str(body.get("license_id") or ""),
                    camera_name=str(body.get("camera_name") or "Kamera 1"),
                    reason=str(body.get("reason") or "Supheli gizleme"),
                    confidence=float(body.get("confidence") or 0.0),
                    level=str(body.get("level") or "alarm"),
                    video_file=v_file,
                    thumb_file=t_file,
                    size_bytes=total_sz,
                )
                max_gb = float(ctx.db.get_setting("evidence_max_gb") or os.environ.get("HUB_EVIDENCE_MAX_GB", "40"))
                ctx.db.prune_evidence(ctx.evidence_dir, max_gb=max_gb, max_age_days=30)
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
                has_post = bool(body.get("has_post_trigger"))
                store_ctx = re.sub(r"[\r\n\t]+", " ", str(body.get("store_context") or "")).strip()[:280]
                traj_hint = " Thin cyan->yellow arrows on the zoomed panel ('EL/CEP ZOOM' or 'HD YAKIN') trace the shopper's wrist/hand movement path." if has_traj else ""
                extra = ""
                if trigger == "team_handoff":
                    extra = " | MULTI-PERSON HANDOFF CHECK: Two shoppers are in frame; check if Person A took a store item from a shelf and passed/dropped it to Person B's hands, clothes, or bag."
                elif trigger == "team_shielding":
                    extra = " | TEAM SHIELDING CHECK: Two overlapping shoppers near a shelf; check if one partially shields the camera while the other conceals a store item into a pocket, coat, or bag."
                elif trigger == "shelf_sweep":
                    extra = " | BULK SHELF-SWEEP CHECK: Check if the shopper rapidly sweeps multiple unpaid items from a shelf into a bag, backpack, or coat."
                elif trigger == "open_bag_drop":
                    extra = " | OPEN BAG / STROLLER DROP CHECK: The shopper's hand hovered above an open bag/backpack/stroller mouth right after shelf interaction and plunged downward into the opening. Verify whether an unpaid store item was dropped inside the bag."
                elif trigger == "back_turn_conceal":
                    extra = " | BACK-TURN BODY-SHIELDING CONCEALMENT CHECK: Frame #1 shows the shopper interacting with the shelf/item, then they turned their back/side to the camera hiding their wrists with elbows tucked inward before turning away. Compare BEFORE (holding item) vs AFTER (empty hands / coat or bag bulge) to confirm concealment."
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
                print(
                    f"[VLM] subj={auth['subject']} trig={trigger} cam={cam} frames={len(frames)} "
                    f"verdict={out['verdict']} conf={out['confidence']:.2f} esc={bool(out.get('escalated'))} "
                    f"prov={out['provider']} reason={out['reason_tr']!r}",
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
                max_cams_map = {"STD": 4, "PRO": 8, "ENT": 32, "LFT": 16, "TRL": 4}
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

            if path == "/admin/api/store/command":
                sid = str(body.get("store_id") or "").strip().upper()
                cmd = str(body.get("command") or "").strip()
                pl = body.get("payload") if isinstance(body.get("payload"), dict) else {}
                allowed_cmds = {"set_sensitivity", "mute_alerts", "unmute_alerts", "restart_service", "request_summary"}
                if not sid or cmd not in allowed_cmds:
                    self._send_json(400, {"ok": False, "error": "invalid_store_or_command"})
                    return
                queued = ctx.db.enqueue_command(sid, cmd, pl)
                ctx.db.add_audit("admin", f"store_cmd:{cmd}", sid, json.dumps(pl, ensure_ascii=False))
                self._send_json(200, {"ok": True, "command": queued})
                return

            if path == "/admin/api/store/delete":
                sid = str(body.get("store_id") or "").strip().upper()
                ok = ctx.db.delete_store(sid)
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
                if "telegram_chat_id" in body:
                    ctx.db.set_setting("telegram_chat_id", str(body["telegram_chat_id"]).strip())
                if "offline_sec" in body:
                    ctx.db.set_setting("offline_sec", str(max(60, min(3600, int(body["offline_sec"] or 180)))))
                if "evidence_max_gb" in body:
                    ctx.db.set_setting("evidence_max_gb", str(max(1, min(50, int(body["evidence_max_gb"] or 40)))))
                ctx.db.add_audit("admin", "settings_update", "hub", "updated settings")
                self._send_json(200, {"ok": True})
                return

            if path == "/admin/api/telegram/test":
                ok, info = _send_telegram("✅ Ghost Central Hub (VDS 93.177.102.28): 7/24 elektrik/internet kesintisi gözcüsü bağlantısı doğrulandı!", db=ctx.db)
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


class _ProductionHubServer(ThreadingHTTPServer):
    """High-concurrency ThreadingHTTPServer with 128-slot TCP backlog and daemon threads."""

    request_queue_size = 128
    daemon_threads = True
    allow_reuse_address = True


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    load_dotenv(base_dir / ".env")
    host = os.environ.get("HUB_HOST", "0.0.0.0").strip()
    port = int(os.environ.get("HUB_PORT", "80"))
    db_path = os.environ.get("HUB_DB_PATH", str(base_dir / "data" / "hub.db"))
    admin_pw = os.environ.get("HUB_ADMIN_PASSWORD", "").strip()
    sess_sec = os.environ.get("HUB_SESSION_SECRET", "").strip() or secrets.token_hex(32)

    db = HubDatabase(db_path)
    ctx = HubContext(db, admin_password=admin_pw, session_secret=sess_sec)
    stop_ev = threading.Event()
    _start_offline_watchdog(db, stop_ev)

    server = _ProductionHubServer((host, port), make_handler(ctx))
    print(f"Ghost Central Hub v2.0 listening on http://{host}:{port} (db={db_path}, backlog=128)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        server.server_close()
        db.close()


if __name__ == "__main__":
    main()
