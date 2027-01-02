"""Ghost Detection Pro - Persistent Local Storage, Windows DPAPI, Rotating Logs & Telegram.

All persistent data lives outside the installation directory under:
  %ProgramData%\\Ghost Detection\\
    config\\settings.json      (non-secret settings + DPAPI-encrypted RTSP/Telegram blobs)
    config\\api_token.dpapi    (32-byte random local API token, DPAPI-encrypted for current user)
    config\\shelves.json
    config\\zones.json
    logs\\engine.log           (5 MB x 3 rotating log, secrets automatically redacted)
    alerts\\                   (evidence JPEGs/MP4s, alerts.db, feedback\\ archive)
"""

from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import secrets
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from version import APP_VERSION, CONFIG_SCHEMA_VERSION

_RTSP_CRED_RE = re.compile(r"(rtsp[s]?://)([^/\s:@]+):([^/\s@]+)@", re.IGNORECASE)
_TG_TOKEN_RE = re.compile(r"\b\d{8,12}:[A-Za-z0-9_-]{25,}\b")


def redact_secrets(text: str) -> str:
    """Strip RTSP passwords, Telegram tokens, and hex API tokens before writing any log."""
    if not text:
        return ""
    out = _RTSP_CRED_RE.sub(r"\1***:***@", str(text))
    out = _TG_TOKEN_RE.sub("***TELEGRAM_TOKEN***", out)
    return out


# ---------------------------------------------------------------------------
# Windows DPAPI (CryptProtectData / CryptUnprotectData, Current-User Scope)
# ---------------------------------------------------------------------------
class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _dpapi_available() -> bool:
    return os.name == "nt"


def dpapi_protect(plaintext: str) -> str:
    """Encrypt UTF-8 text with Windows DPAPI (CryptProtectData) -> 'dpapi:<base64>'."""
    if not plaintext:
        return ""
    raw = plaintext.encode("utf-8")
    if not _dpapi_available():
        return "b64:" + base64.b64encode(raw).decode("ascii")

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    kernel32.LocalFree.restype = wintypes.HLOCAL

    buf = ctypes.create_string_buffer(raw, len(raw))
    in_blob = _DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    out_blob = _DATA_BLOB()
    # Flags = 0x5 (CRYPTPROTECT_UI_FORBIDDEN | CRYPTPROTECT_LOCAL_MACHINE):
    # Readable by both LocalSystem Windows Service and interactive desktop user on this store PC.
    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "GhostDetectionSecret",
        None,
        None,
        None,
        0x5,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError("CryptProtectData failed")
    try:
        enc = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        return "dpapi:" + base64.b64encode(enc).decode("ascii")
    finally:
        kernel32.LocalFree(out_blob.pbData)


def dpapi_unprotect(encoded: str) -> str:
    """Decrypt 'dpapi:<base64>' string using Windows DPAPI (CryptUnprotectData)."""
    if not encoded:
        return ""
    if encoded.startswith("b64:"):
        return base64.b64decode(encoded[4:].encode("ascii")).decode("utf-8")
    if not encoded.startswith("dpapi:"):
        return encoded
    if not _dpapi_available():
        raise RuntimeError("DPAPI only available on Windows")

    raw = base64.b64decode(encoded[6:].encode("ascii"))
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    kernel32.LocalFree.restype = wintypes.HLOCAL

    buf = ctypes.create_string_buffer(raw, len(raw))
    in_blob = _DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    out_blob = _DATA_BLOB()
    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        None,
        None,
        None,
        0x1,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError("CryptUnprotectData failed")
    try:
        dec = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        return dec.decode("utf-8")
    finally:
        kernel32.LocalFree(out_blob.pbData)


# ---------------------------------------------------------------------------
# ProgramData Directory Hierarchy
# ---------------------------------------------------------------------------
def get_data_root() -> Path:
    """Return writable data root: %ProgramData%\\Ghost Detection (overridable via GHOST_DATA_DIR)."""
    env_override = os.environ.get("GHOST_DATA_DIR", "").strip()
    if env_override:
        root = Path(env_override)
        root.mkdir(parents=True, exist_ok=True)
        return root

    if os.name != "nt":
        linux_root = Path.home() / ".local" / "share" / "Ghost Detection"
        linux_root.mkdir(parents=True, exist_ok=True)
        return linux_root

    prog_data = Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / "Ghost Detection"
    try:
        prog_data.mkdir(parents=True, exist_ok=True)
        probe = prog_data / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return prog_data
    except OSError:
        fallback = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Ghost Detection"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def ensure_data_dirs(root: Optional[Path] = None) -> Dict[str, Path]:
    base = root or get_data_root()
    paths = {
        "root": base,
        "config": base / "config",
        "logs": base / "logs",
        "alerts": base / "alerts",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def _is_installed_service() -> bool:
    """The installed program runs as LocalSystem, whose profile is a folder of Windows itself."""
    return os.name == "nt" and os.environ.get("USERPROFILE", "").lower().endswith("\\config\\systemprofile")


def close_data_root(root: Path) -> bool:
    """Records, settings and backups are for the program and for administrators (law 6698, art. 12). Installers up to 2.4.0 had
    opened them to every Windows user of the shop's PC; those keep the log files only, which support needs."""
    if os.environ.get("GHOST_DATA_DIR", "").strip() or not _is_installed_service():
        return False
    tool = str(Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "icacls.exe")
    # S-1-5-18: LocalSystem, S-1-5-32-544: administrators, S-1-5-32-545: users. The logs come first: later the way there is closed.
    steps = (
        [str(root / "logs"), "/grant:r", "*S-1-5-32-545:(OI)(CI)RX"],
        [str(root), "/inheritance:r", "/grant:r", "*S-1-5-18:(OI)(CI)F", "*S-1-5-32-544:(OI)(CI)F", "/remove:g", "*S-1-5-32-545"],
    )
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        codes = [subprocess.run([tool, *step, "/Q"], capture_output=True, timeout=300, check=False, creationflags=flags).returncode for step in steps]
    except (OSError, subprocess.SubprocessError) as exc:
        codes = [type(exc).__name__]
    if any(codes):
        get_engine_logger().warning("Kayit klasoru diger Windows kullanicilarina kapatilamadi: %s", codes)
    return not any(codes)


# ---------------------------------------------------------------------------
# Rotating File Logger (5 MB x 3 files, secret-redacting)
# ---------------------------------------------------------------------------
class _RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            record.msg = redact_secrets(msg)
            record.args = ()
        except (TypeError, ValueError, AttributeError):
            pass
        return True


_LOGGER_LOCK = threading.Lock()
_ENGINE_LOGGER: Optional[logging.Logger] = None


def get_engine_logger(data_root: Optional[Path] = None) -> logging.Logger:
    global _ENGINE_LOGGER
    with _LOGGER_LOCK:
        if _ENGINE_LOGGER is not None and data_root is None:
            return _ENGINE_LOGGER
        dirs = ensure_data_dirs(data_root)
        log_path = dirs["logs"] / "engine.log"
        logger_name = f"ghost_engine_{str(log_path)}"
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            handler = RotatingFileHandler(
                str(log_path),
                maxBytes=5 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
            handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            handler.addFilter(_RedactFilter())
            logger.addHandler(handler)
        if data_root is None:
            _ENGINE_LOGGER = logger
        return logger


# ---------------------------------------------------------------------------
# Local API Token (32 random bytes, stored DPAPI-encrypted, never logged)
# ---------------------------------------------------------------------------
def load_or_create_api_token(data_root: Optional[Path] = None) -> str:
    dirs = ensure_data_dirs(data_root)
    token_file = dirs["config"] / "api_token.dpapi"
    if token_file.is_file():
        try:
            tok = dpapi_unprotect(token_file.read_text(encoding="utf-8").strip())
            if len(tok) >= 32:
                return tok
        except (OSError, ValueError, RuntimeError):
            get_engine_logger(data_root).warning("Kayitli API token cozulemedi; yeni token uretiliyor.")
    tok = secrets.token_hex(32)  # 32 random bytes -> 64 hex chars
    token_file.write_text(dpapi_protect(tok), encoding="utf-8")
    return tok


# ---------------------------------------------------------------------------
# Persistent Settings Store (DPAPI for RTSP credentials & Telegram token)
# ---------------------------------------------------------------------------
SENSITIVITY_TIERS: Dict[str, float] = {
    "low": 0.50,
    "medium": 0.65,
    "high": 0.78,
}


def sensitivity_from_tier(tier: str, fallback: float = 0.65) -> float:
    return SENSITIVITY_TIERS.get(str(tier or "").strip().lower(), fallback)


def tier_from_sensitivity(val: float) -> str:
    v = float(val)
    if v <= 0.57:
        return "low"
    if v >= 0.72:
        return "high"
    return "medium"


DEFAULT_SETTINGS: Dict[str, Any] = {
    "version": APP_VERSION,
    "config_schema_version": CONFIG_SCHEMA_VERSION,
    "first_run_done": True,
    "cameras_discovered": False,
    "source": "0",
    "camera_name": "Kamera 1",
    "mirror_cameras": "",               # aynalanan kamera adlari, satir satir
    "model_path": "yolo26n-pose.pt",
    "mode": "pose",
    "sensitivity": 0.65,
    "sound_enabled": True,

    "graphics_boost": True,  # the networks may use the built-in Intel graphics chip (gpu_twin.py)
    "kvkk_blur_faces": True,   # hide the heads of all people in the pictures and videos of alerts, here and on the phone
    "tamper_alert_enabled": False,
    "auto_low_light": True,        # Adaptive gamma+CLAHE lift only when scene luminance is genuinely dark
    "conf_threshold": 0.30,
    "nms_iou": 0.50,
    "agnostic_nms": True,
    "tta_mode": "off",
    "imgsz": 320,
    "process_every_n": 1,
    "cooldown_seconds": 20.0,
    "denoise": False,
    "legacy_enhance": True,
    "draw_masks": False,
    "draw_skeleton": True,
    "strict_three_stage": False,
    "use_fsm_gating": True,
    "adaptive_threshold": False,
    "dual_stream_hand_crop": False,
    "dynamic_frame_skip": True,
    "smoothing_votes": 3,
    "active_learning_enabled": False,
    "clip_ai_enabled": True,            # an AI on this computer watches the 10-second clip before an alert goes out (clip_ai.py)
    # A few small pictures of an alert, heads hidden, are looked at by an AI on the internet (vlm_verifier.py). They leave the
    # shop and the country, so the owner decides: the set-up asks, and "vlm_consent" holds the answer ("yes", "no", "" = not
    # asked yet; shops that had it switched on before there was a question keep it on and are asked in the panel).
    "vlm_check_enabled": False,
    "vlm_consent": "",
    "vlm_consent_utc": "",
    "vlm_consent_by": "",
    "cloud_vlm_url": "",                # empty: vlm_verifier's own address
    "clip_pre_seconds": 9,
    "clip_post_seconds": 6,
    "clip_fps": 8,
    "retention_hours": 48,              # pictures and videos of alerts nobody has confirmed: 24-168 h (alert_store.py)
    "confirmed_retention_days": 180,    # ... of confirmed ones: 7-365 days; those kept on purpose stay until deleted by hand
    "hub_evidence_backup": False,       # a copy of certain alarms (heads hidden) at the provider's server
    "hub_evidence_url": "",
    "heartbeat_url": "",                # where the state of the program is reported (no pictures); empty: the provider's server
    "heartbeat_token": "",              # per-store X-Fleet-Token issued by the central fleet admin
    "auto_calibration_enabled": True,   # bounded daily threshold adjustment from staff feedback
    "update_manifest_url": "",          # Optional off-hours silent model update manifest URL
    "cloudflare_tunnel_enabled": False,  # the panel gets an address on the internet; whatever is looked at there passes Cloudflare (abroad)
    "cloudflare_tunnel_token": "",      # Optional free named tunnel token (leave blank for trycloudflare.com)
    "cloudflare_custom_url": "",        # Optional custom domain if using named tunnel
    "performance_profile": "balanced",  # "eco" (eski PC) | "balanced" | "pro"
    "focus_zoom_enabled": True,         # green focus circle + magnified PiP auto-crop
    "overlay_style": "sade",            # "sade": ince iskelet + el pencereleri | "detayli": kutu, etiketler, odak
    "fall_detection_enabled": True,     # Fall / fainting geometric detector (O(1) CPU)
    "heatmap_enabled": False,           # Foot-point density heatmap overlay
    "fire_alert_enabled": False,        # Lightweight fire-candidate flicker monitor (opt-in)
    "after_hours_alert_enabled": False, # After-hours motion monitor outside opening/closing hours
    "opening_time": "08:00",
    "closing_time": "22:00",
    "daily_summary_enabled": True,      # Automatic evening executive summary to boss Telegram at closing_time
    "camera_offline_alert_minutes": 3,  # Telegram alert when any camera disconnects/freezes >= N minutes
    "loitering_seconds": 45.0,          # Dwell threshold for user-drawn loitering polygons
    "loiter_seconds": 60.0,
    "email_sender": "",
    "email_password": "",
    "email_receiver": "",
    "smtp_server": "",
    "smtp_port": 587,
    "store_name": "Mağaza 1",
    "sector": "market",
    "license_edition": "",
    "license_key": "",                  # DPAPI-protected full signed key for Cloud VLM verification (never exposed to UI)
    "license_key_masked": "",
    "license_tier": "",
    "license_id": "",
    "license_last_sync_utc": "",        # last answer of the seller, who is asked once a day
    "license_revoked_id": "",           # number of a licence that the seller has revoked (money given back) ...
    "license_revoked_by": "",           # ... on the website ("site") or with the button on the hub ("hub"), ...
    "license_revoked_utc": "",          # ... when the program first heard of it ...
    "license_revoked": False,           # ... and that it was still so a day later: analysis stops, as after the last day
    "license_max_cameras": 0,           # enforced camera limit from the activated license (0 = unlimited/legacy)
    "license_expires_ymd": "",          # re-checked at start-up and hourly; analysis stops when expired
    "trial_started_ymd": "",            # first trial activation date (re-entering TRIAL never resets it)
    "setup_completed": False,
    "panel_login": False,               # the panel asks for a password on the shop's computer too; the set-up switches it on
    "extra_cameras": "",
    "cluster_node_index": 0,            # Multi-PC sharding: 0-based PC index (0..cluster_node_total-1)
    "cluster_node_total": 1,            # Multi-PC sharding: total PCs sharing store cameras (1 = single PC)
    "telegram_bot_token": "",
    "telegram_chat_id": "",
    "telegram_chat_title": "",
    "telegram_group_invite_url": "",
    "telegram_pair_token": "",
    "telegram_staff_chat_ids": "",      # Optional cashier/security group Chat ID(s), comma-separated (urgent red alarms ONLY)
    "notify_suspects": True,  # what is not certain (yellow) goes to the owner's Telegram as well, without a sound
    "telegram_video": True,   # False: only the words go to Telegram (its computers are abroad), the video stays in the shop
    "staff_uniform_enabled": False,     # KVKK-safe torso color exemption for store employees (zero face recognition)
    "staff_uniform_color": "",          # Preset uniform/apron color: kirmizi, mavi, lacivert, yesil, turuncu, sari, bordo, mor
    "basket_filter_enabled": True,      # Recognize retail shopping baskets so dropping items into a basket is never theft
    "basket_color": "auto",             # "auto" | kirmizi | mavi | yesil | turuncu | sari
    "avg_item_value_tl": 350.0,         # Estimated average saved item value (TL) for executive loss-prevention PDF report
    "ads_enabled": True,                # the advertisement bar of the panel: every installation, also with a paid licence
    "ad_feed_url": "",
    "ad_iframe_url": "https://cfrmstf3-ctrl.github.io/GHOST-DETECTION/ad-frame.html",
    "ad_telegram_footer": "",           # optional line under every Telegram alert
    "google_account_email": "",
    "google_account_name": "",
    "google_account_uid": "",
}

# Default of earlier versions, stored in their settings files; paid licences show advertisements too.
_OLD_AD_FOOTER = "Ghost Detection Ücretsiz Sürüm • Reklamsız PRO için yükseltin."

_SECRET_FIELDS = ("source", "extra_cameras", "telegram_bot_token", "email_password", "cloudflare_tunnel_token", "heartbeat_token", "license_key")
_CAMERA_FIELDS = ("source", "extra_cameras")  # an address may hold a password; the number of a webcam does not


class ConfigStore:
    """Persistent JSON settings store with DPAPI encryption for sensitive fields."""

    def __init__(self, data_root: Optional[Path] = None) -> None:
        self.dirs = ensure_data_dirs(data_root)
        self.path = self.dirs["config"] / "settings.json"
        self._lock = threading.Lock()

    @staticmethod
    def _is_live_camera_source(source: str, name: str = "") -> bool:
        src = str(source or "").strip().strip('"').strip("'")
        low = src.lower()
        label = str(name or "").strip().lower()
        if not src:
            return False
        if label.startswith("video -") or label.startswith("test video"):
            return False
        if low.startswith(("rtsp://", "rtsps://", "http://", "https://", "rtmp://")):
            return True
        if src.isdigit() or low.startswith("/dev/video") or low.startswith("\\\\.\\") or "video=" in low:
            return True
        if Path(src).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".ts"}:
            return False
        if "/" in src or "\\" in src:
            return False
        return True

    def _sanitize_camera_config(self, merged: Dict[str, Any]) -> Dict[str, Any]:
        """Remove stale test-video sources from live camera config (migration safety)."""
        src = str(merged.get("source", "0") or "0").strip()
        name = str(merged.get("camera_name", "Kamera 1") or "Kamera 1").strip()
        if not self._is_live_camera_source(src, name):
            merged["source"] = "0"
            merged["camera_name"] = "Kamera 1"

        cleaned_lines: List[str] = []
        seen: set[str] = set()
        for line in str(merged.get("extra_cameras", "") or "").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "|" in line:
                nm, s = line.split("|", 1)
                nm, s = nm.strip() or "Kamera", s.strip()
            else:
                nm, s = f"Kamera {len(cleaned_lines) + 2}", line
            if not self._is_live_camera_source(s, nm):
                continue
            k = s.lower()
            if k in seen or k == str(merged.get("source", "")).strip().lower():
                continue
            seen.add(k)
            cleaned_lines.append(f"{nm} | {s}")
        merged["extra_cameras"] = "\n".join(cleaned_lines)
        return merged

    def load(self) -> Dict[str, Any]:
        cfg = dict(DEFAULT_SETTINGS)
        if not self.path.is_file():
            return cfg
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            get_engine_logger(self.dirs["root"]).warning("settings.json okunamadi, varsayilan yukleniyor: %s", exc)
            return cfg
        if not isinstance(raw, dict):
            return cfg

        for k, v in raw.items():
            if k.endswith("_dpapi"):
                base_k = k[:-6]
                if base_k in DEFAULT_SETTINGS and isinstance(v, str) and v:
                    try:
                        cfg[base_k] = dpapi_unprotect(v)
                    except (OSError, ValueError, RuntimeError) as exc:
                        get_engine_logger(self.dirs["root"]).warning("DPAPI alani cozulemedi (%s): %s", base_k, exc)
                        cfg[base_k] = DEFAULT_SETTINGS[base_k]
            elif k in DEFAULT_SETTINGS and k not in _SECRET_FIELDS:
                cfg[k] = v
            elif k in _SECRET_FIELDS and f"{k}_dpapi" not in raw:
                # Plaintext non-credential legacy value (e.g. "0")
                cfg[k] = v
        if cfg["ad_telegram_footer"] == _OLD_AD_FOOTER:
            cfg["ad_telegram_footer"] = ""
        saved_by = raw.get("config_schema_version")
        if saved_by == 5:  # only a build of 25 December 2026: its finer pose input was slower and found no more
            from smart_analytics import resolve_performance_profile

            cfg["imgsz"] = resolve_performance_profile(str(cfg["performance_profile"]))[1]["imgsz"]
            if cfg["conf_threshold"] == 0.22:
                cfg["conf_threshold"] = DEFAULT_SETTINGS["conf_threshold"]
        if not isinstance(saved_by, int) or saved_by < 6:
            # Notes used to ring like alarms, so they were switched off, and with them went every second theft the engine
            # caught. They are silent now and start switched on; whoever switches them off from now on keeps it so.
            cfg["notify_suspects"] = True
            # The panel of every shop was opened to the internet, unasked and without a word about it, for phones that can no longer
            # be paired. It stays open only for those who have set up a tunnel of their own.
            if not cfg["cloudflare_tunnel_token"]:
                cfg["cloudflare_tunnel_enabled"] = False
            cfg["config_schema_version"] = CONFIG_SCHEMA_VERSION
        cfg["version"] = APP_VERSION
        cfg = self._sanitize_camera_config(cfg)
        return cfg

    def save(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            merged = dict(DEFAULT_SETTINGS)
            for k in DEFAULT_SETTINGS:
                if k in cfg and cfg[k] is not None:
                    merged[k] = cfg[k]
            merged["version"] = APP_VERSION
            merged = self._sanitize_camera_config(merged)

            disk_obj: Dict[str, Any] = {}
            for k, v in merged.items():
                if k in _SECRET_FIELDS:
                    s_val = str(v or "")
                    if s_val and (k not in _CAMERA_FIELDS or not s_val.isdigit()):
                        disk_obj[f"{k}_dpapi"] = dpapi_protect(s_val)
                    else:
                        disk_obj[k] = s_val
                else:
                    disk_obj[k] = v

            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(disk_obj, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.path)
            return merged

    def encrypt_old_secrets(self) -> bool:
        """Versions before 2.5 wrote the licence key and two tokens down as they are."""
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(raw, dict) or not any(raw.get(k) for k in _SECRET_FIELDS if k not in _CAMERA_FIELDS):
            return False
        self.save(self.load())
        return True

    def merge_partial(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        """Merge ONLY explicitly provided non-None fields over current saved settings."""
        cur = self.load()
        if "sensitivity_tier" in patch and patch["sensitivity_tier"]:
            cur["sensitivity"] = sensitivity_from_tier(str(patch["sensitivity_tier"]), float(cur["sensitivity"]))
        if "performance_profile" in patch and patch["performance_profile"]:
            from smart_analytics import resolve_performance_profile
            prof_key, prof_vals = resolve_performance_profile(str(patch["performance_profile"]))
            cur["performance_profile"] = prof_key
            # Apply profile hardware defaults unless explicitly overridden in the same patch
            for pk in ("imgsz", "process_every_n", "dynamic_frame_skip", "draw_masks", "dual_stream_hand_crop"):
                if pk not in patch:
                    cur[pk] = prof_vals[pk]
        for k, v in patch.items():
            if k in ("sensitivity_tier", "performance_profile"):
                continue
            if k in DEFAULT_SETTINGS and v is not None:
                cur[k] = v
        return self.save(cur)

    @staticmethod
    def public_view(cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Safe UI view: no token and no password goes back, only whether there is one."""
        out = dict(cfg)
        out.pop("license_key", None)
        for key in ("cloudflare_tunnel_token", "heartbeat_token"):
            out[f"{key}_set"] = bool(out.pop(key, ""))
        tok = str(out.pop("telegram_bot_token", "") or "")
        out["telegram_configured"] = bool(tok and str(out.get("telegram_chat_id", "")).strip())
        epw = str(out.pop("email_password", "") or "")
        out["email_configured"] = bool(epw and str(out.get("email_sender", "")).strip() and str(out.get("email_receiver", "")).strip())
        out["sensitivity_tier"] = tier_from_sensitivity(float(out.get("sensitivity", 0.65)))
        return out


# ---------------------------------------------------------------------------
# Optional Telegram Notifier (Body JPEG ONLY — NEVER Face JPEG, Non-Blocking)
# ---------------------------------------------------------------------------
TELEGRAM_RETRY_SEC = (3.0, 12.0)  # waits before the second and third try


def send_telegram_text(bot_token: str, chat_id: str, text: str, timeout: float = 8.0, logger: Any = None) -> bool:
    """Send a plain text operational alert/report to one or more Telegram chat IDs (comma/newline separated)."""
    from pilot_store_features import parse_telegram_chat_ids

    tok = str(bot_token or "").strip()
    cids = parse_telegram_chat_ids(chat_id)
    if not cids and str(chat_id or "").strip():
        cids = [str(chat_id).strip()]
    body = str(text or "").strip()
    if not tok or not cids or not body:
        return False
    any_ok = False
    try:
        import requests

        for cid in cids:
            try:
                resp = requests.post(
                    f"https://api.telegram.org/bot{tok}/sendMessage",
                    data={"chat_id": cid, "text": body},
                    timeout=timeout,
                )
                ok = 200 <= int(resp.status_code) < 300
                if ok:
                    any_ok = True
                elif logger is not None:
                    logger.warning("Telegram metin bildirimi basarisiz (chat=%s, HTTP %s).", cid, resp.status_code)
            except Exception as exc:
                if logger is not None:
                    logger.warning("Telegram metin bildirimi hatasi (chat=%s): %s", cid, redact_secrets(str(exc)))
        return any_ok
    except Exception as exc:
        if logger is not None:
            logger.warning("Telegram metin bildirimi hatasi: %s", redact_secrets(str(exc)))
        return False


def send_telegram_instant_alert_async(
    bot_token: str,
    chat_id: str,
    event: Dict[str, Any],
    photo_bytes: Optional[bytes] = None,
    logger: Optional[logging.Logger] = None,
    ad_footer: str = "",
    reply_markup: str = "",
    hint: str = "",
    extra_chat_ids: str = "",
) -> Optional[threading.Thread]:
    """Zero-delay instant Telegram alert (<0.3s) sending the KVKK face-blurred snapshot photo + buttons
    immediately at detection time, while the 15-second video finishes recording in the background."""
    from pilot_store_features import resolve_telegram_recipients

    tok = str(bot_token or "").strip()
    cids = resolve_telegram_recipients(chat_id, extra_chat_ids, role="alarm")
    if not cids and str(chat_id or "").strip():
        cids = [str(chat_id).strip()]
    if not tok or ":" not in tok or not cids:
        return None

    caption = (
        f"🚨 ANLIK ALARM — Ghost Detection v{APP_VERSION}\n"
        f"Saat: {event.get('timestamp', '')}\n"
        f"Kamera: {event.get('camera_name', '')}\n"
        f"Güven: %{event.get('confidence', 0)} | {event.get('reason', '')}\n"
        f"🎬 15 sn blurlu delil videosu hazırlanıyor..."
    )
    if hint:
        caption += f"\nℹ️ {hint}"
    if str(ad_footer or "").strip():
        caption += f"\n{str(ad_footer).strip()[:160]}"

    def _worker() -> None:
        try:
            import requests
        except ImportError:
            return
        for target_cid in cids:
            try:
                if photo_bytes:
                    form: Dict[str, Any] = {"chat_id": target_cid, "caption": caption[:1024]}
                    if reply_markup:
                        form["reply_markup"] = reply_markup
                    resp = requests.post(
                        f"https://api.telegram.org/bot{tok}/sendPhoto",
                        data=form,
                        files={"photo": ("alarm_kvkk.jpg", photo_bytes, "image/jpeg")},
                        timeout=8.0,
                    )
                    if resp.status_code < 400:
                        continue
                payload: Dict[str, Any] = {"chat_id": target_cid, "text": caption[:4000]}
                if reply_markup:
                    payload["reply_markup"] = reply_markup
                requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", json=payload, timeout=8.0)
            except Exception as exc:
                if logger is not None:
                    logger.warning("Anlik Telegram uyarisi gonderilemedi (chat=%s): %s", target_cid, redact_secrets(str(exc)))

    th = threading.Thread(target=_worker, daemon=True, name="ghost-tg-instant")
    th.start()
    return th


def send_telegram_alert_async(
    bot_token: str,
    chat_id: str,
    event: Dict[str, Any],
    video_path: Optional[Path] = None,
    logger: Optional[logging.Logger] = None,
    ad_footer: str = "",
    reply_markup: str = "",
    hint: str = "",
    extra_chat_ids: str = "",
) -> Optional[threading.Thread]:
    """One message per alert per recipient: the evidence video with its buttons. Only without a usable clip is it text.

    Supports multiple comma-separated Patron + Cashier/Security Chat IDs cleanly in one worker thread. What is not certain
    (level "suspect") is for the owner alone and comes without a sound.
    A lost connection or "too many messages" (alerts in quick succession) is tried again; a refusal is not."""
    from pilot_store_features import resolve_telegram_recipients

    sure = str(event.get("level", "alarm")) != "suspect"
    tok = str(bot_token or "").strip()
    cids = resolve_telegram_recipients(chat_id, extra_chat_ids, role="alarm" if sure else "note")
    if not cids and str(chat_id or "").strip():
        cids = [str(chat_id).strip()]
    if not tok or ":" not in tok or not cids:
        return None

    caption = (
        f"{'🚨' if sure else '🟡'} Ghost Detection v{APP_VERSION} {'Alarm' if sure else 'Şüpheli hareket (kesin değil)'}\n"
        f"Saat: {event.get('timestamp', '')}\n"
        f"Kamera: {event.get('camera_name', '')}\n"
        f"Güven: %{event.get('confidence', 0)} | {event.get('reason', '')}"
    )
    if hint:
        caption += f"\n\nℹ️ {hint}"
    if str(ad_footer or "").strip():
        caption += f"\n\n{str(ad_footer).strip()[:160]}"

    def _send_video(requests: Any, target_cid: str) -> Any:
        form: Dict[str, Any] = {"chat_id": target_cid, "caption": caption, "supports_streaming": "true"}
        if not sure:
            form["disable_notification"] = "true"
        if reply_markup:
            form["reply_markup"] = reply_markup
        with video_path.open("rb") as fh:
            return requests.post(
                f"https://api.telegram.org/bot{tok}/sendVideo", data=form,
                files={"video": (video_path.name, fh, "video/mp4")}, timeout=30.0,
            )

    def _send_text(requests: Any, target_cid: str) -> Any:
        payload: Dict[str, Any] = {"chat_id": target_cid, "text": caption + "\n\n(Videoyu mağazadaki panelden izleyin.)"}
        if not sure:
            payload["disable_notification"] = True
        if reply_markup:
            payload["reply_markup"] = reply_markup
        return requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", json=payload, timeout=8.0)

    def _delivered(send: Callable[[Any, str], Any], requests: Any, target_cid: str) -> bool:
        for wait in (*TELEGRAM_RETRY_SEC, None):
            try:
                resp = send(requests, target_cid)
                if resp.status_code < 400:
                    return True
                problem = f"HTTP {resp.status_code}"
                if resp.status_code == 429:
                    asked = (resp.json().get("parameters") or {}).get("retry_after", 0)
                    wait = None if wait is None else min(60.0, max(wait, float(asked)))
                elif resp.status_code < 500:
                    wait = None  # refused: the same message would be refused again
            except (OSError, ValueError) as exc:
                problem = redact_secrets(str(exc))
            if logger is not None:
                logger.warning("Telegram bildirimi gonderilemedi (chat=%s, %s)%s", target_cid, problem, "" if wait is None else f", {wait:.0f} sn sonra yeniden")
            if wait is None:
                return False
            time.sleep(wait)
        return False

    def _worker() -> None:
        try:
            import requests
        except ImportError as exc:
            if logger is not None:
                logger.warning("Telegram bildirimi gonderilemedi: %s", exc)
            return
        has_vid = video_path is not None and video_path.is_file()
        for target_cid in cids:
            if has_vid and _delivered(_send_video, requests, target_cid):
                if logger is not None:
                    logger.info("Telegram video bildirimi gonderildi: id=%s lvl=%s chat=%s", event.get("id", ""), event.get("level", ""), target_cid)
                continue
            if _delivered(_send_text, requests, target_cid) and logger is not None:
                logger.info("Telegram metin bildirimi gonderildi: id=%s lvl=%s chat=%s", event.get("id", ""), event.get("level", ""), target_cid)

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    return th


def send_test_telegram(cfg: Dict[str, Any]) -> str:
    """Send one test message to all configured Patron + Staff Telegram Chat IDs; returns '' on success or Turkish error."""
    from pilot_store_features import resolve_telegram_recipients

    tok = str(cfg.get("telegram_bot_token") or "").strip()
    cids = resolve_telegram_recipients(cfg.get("telegram_chat_id"), cfg.get("telegram_staff_chat_ids"), role="alarm")
    if not cids and str(cfg.get("telegram_chat_id") or "").strip():
        cids = [str(cfg.get("telegram_chat_id")).strip()]
    if not tok or not cids:
        return "Telegram Bot Token ve Chat ID alanlarını doldurun."
    try:
        import requests

        store = str(cfg.get("store_name") or "Mağaza 1").strip()
        url = f"https://api.telegram.org/bot{tok}/sendMessage"
        failed: List[str] = []
        for cid in cids:
            resp = requests.post(
                url,
                json={
                    "chat_id": cid,
                    "text": f"Ghost Detection Pro v{APP_VERSION} ({store}) — Telegram bildirim testi başarılı!",
                },
                timeout=8.0,
            )
            if resp.status_code >= 400:
                failed.append(f"{cid} (HTTP {resp.status_code})")
        if failed:
            return f"Bazı alıcılara gönderilemedi: {', '.join(failed)} — Bot Token veya Chat ID hatalı olabilir."
        return ""
    except (OSError, ValueError, ImportError) as exc:
        return f"Telegram bağlantı hatası: {redact_secrets(str(exc))}"


# ---------------------------------------------------------------------------
# Optional e-mail alerts (SMTP): words only, the picture of the person stays in the shop
# ---------------------------------------------------------------------------
_SMTP_BY_DOMAIN = {
    "gmail.com": "smtp.gmail.com",
    "googlemail.com": "smtp.gmail.com",
    "yandex.com": "smtp.yandex.com",
    "yandex.com.tr": "smtp.yandex.com.tr",
    "yahoo.com": "smtp.mail.yahoo.com",
    "icloud.com": "smtp.mail.me.com",
    "outlook.com": "smtp.office365.com",
    "hotmail.com": "smtp.office365.com",
}


def _send_email(
    sender: str,
    password: str,
    receiver: str,
    server: str,
    port: int,
    subject: str,
    body: str,
) -> None:
    import smtplib
    import ssl
    from email.message import EmailMessage

    sender = sender.strip()
    to = [a.strip() for a in receiver.replace(";", ",").split(",") if a.strip()]
    host = server.strip() or _SMTP_BY_DOMAIN.get(sender.rpartition("@")[2].lower(), "")
    if not host:
        raise ValueError("Bu e-posta saglayicisi taninmiyor; SMTP sunucusu girilmeli.")
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = sender, ", ".join(to), subject
    msg.set_content(body)
    ctx = ssl.create_default_context()
    secret = password.replace(" ", "") if host == "smtp.gmail.com" else password
    if int(port) == 465:
        with smtplib.SMTP_SSL(host, 465, timeout=15, context=ctx) as s:
            s.login(sender, secret)
            s.send_message(msg)
    else:
        with smtplib.SMTP(host, int(port), timeout=15) as s:
            s.starttls(context=ctx)
            s.login(sender, secret)
            s.send_message(msg)


def send_email_alert_async(
    sender: str,
    password: str,
    receiver: str,
    server: str,
    port: int,
    event: Dict[str, Any],
    logger: Optional[logging.Logger] = None,
) -> None:
    if not (sender.strip() and password and receiver.strip()):
        return
    body = (
        f"Saat: {event.get('timestamp', '')}\n"
        f"Kamera: {event.get('camera_name', '')}\n"
        f"{event.get('reason', '')}\n\n"
        "Uyarı suçlama değildir. Videoyu panelde izleyin, kararı siz verin."
    )
    subject = f"Ghost Detection uyarısı - {event.get('camera_name', '')}".replace("\r", " ").replace("\n", " ")

    def _worker() -> None:
        try:
            _send_email(sender, password, receiver, server, port, subject, body)
        except (OSError, ValueError) as exc:
            if logger is not None:
                logger.warning("E-posta bildirimi gonderilemedi: %s", type(exc).__name__)

    threading.Thread(target=_worker, daemon=True, name="ghost-email").start()


def send_test_email(cfg: Dict[str, Any]) -> str:
    """Returns an empty string on success, or an actionable Turkish error message."""
    import smtplib

    sender, pw, to = (str(cfg.get(k, "") or "") for k in ("email_sender", "email_password", "email_receiver"))
    if not (sender.strip() and pw and to.strip()):
        return "Once gonderen adresi, uygulama sifresini ve alici adresini kaydedin."
    try:
        _send_email(
            sender,
            pw,
            to,
            str(cfg.get("smtp_server", "")),
            int(cfg.get("smtp_port", 587)),
            "Ghost Detection deneme e-postasi",
            "E-posta bildirimi calisiyor.",
        )
    except smtplib.SMTPAuthenticationError:
        return "Giris reddedildi. Normal sifre degil, uygulama sifresi gerekir."
    except ValueError as exc:
        return str(exc)
    except OSError as exc:
        return f"E-posta sunucusuna gonderilemedi ({type(exc).__name__})."
    return ""
