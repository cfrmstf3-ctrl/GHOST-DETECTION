"""Enterprise Edge Setup Infrastructure for Ghost Detection Pro.

Zero external cloud dependencies — runs 100% locally on the store PC:
  1) Hardware & CPU Instruction Profiler (AVX2 / VNNI / RAM / iGPU -> auto profile & camera limit)
  2) Hardware ID (HWID) & Sector-Preset Store License Activation
  3) ONVIF WS-Discovery (UDP 239.255.255.250:3702) + Parallel LAN RTSP (554/8554) NVR Scanner
     with Hikvision / Dahua / Uniview / XMeye Sub-Stream + Mainstream channel thumbnail probing
  4) Serverless LAN Staff Phone Pairing Manager (QR Code -> http://<LAN_IP>:8080/mobile)
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
from datetime import datetime, timezone
import hashlib
import hmac
import ipaddress
import json
import os
import platform
import re
import secrets
import socket
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 1. Sector Presets (Market, Eczane, Kozmetik, Teknoloji, Giyim)
# ---------------------------------------------------------------------------
SECTOR_PRESETS: Dict[str, Dict[str, Any]] = {
    "market": {
        "label": "Market / Süpermarket",
        "sensitivity": 0.65,
        "sensitivity_tier": "medium",
        "cooldown_seconds": 20.0,
        "desc": "Geniş reyonlar ve yüksek müşteri trafiği için dengeli eşik.",
    },
    "kozmetik": {
        "label": "Kozmetik / Parfümeri",
        "sensitivity": 0.78,
        "sensitivity_tier": "high",
        "cooldown_seconds": 20.0,
        "desc": "Küçük boyutlu hızlı ürün saklamalarına karşı yüksek hassasiyet.",
    },
    "eczane": {
        "label": "Eczane / Dermokozmetik",
        "sensitivity": 0.75,
        "sensitivity_tier": "high",
        "cooldown_seconds": 20.0,
        "desc": "Küçük kutulu dermokozmetik reyonları için artırılmış odak.",
    },
    "teknoloji": {
        "label": "Teknoloji / Aksesuar",
        "sensitivity": 0.72,
        "sensitivity_tier": "high",
        "cooldown_seconds": 20.0,
        "desc": "Aksesuar ve yüksek değerli küçük ürünler için yüksek koruma.",
    },
    "giyim": {
        "label": "Giyim / Mağaza",
        "sensitivity": 0.58,
        "sensitivity_tier": "low",
        "cooldown_seconds": 25.0,
        "desc": "Kıyafet deneme ve inceleme hareketlerinde düşük yanlış alarm.",
    },
}


# ---------------------------------------------------------------------------
# 2. Automatic Hardware Profiler (CPU, AVX2, VNNI, RAM, iGPU)
# ---------------------------------------------------------------------------
def _detect_cpu_features() -> Dict[str, Any]:
    avx2 = False
    vnni = False
    cpu_name = platform.processor() or platform.machine() or "x86_64"
    cores_logical = os.cpu_count() or 2

    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            # PF_AVX2_INSTRUCTIONS_AVAILABLE = 40
            avx2 = bool(k32.IsProcessorFeaturePresent(40))
        except Exception:
            avx2 = False
        try:
            out = subprocess.check_output(
                ["wmic", "cpu", "get", "Name"],
                stderr=subprocess.DEVNULL,
                timeout=2,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).decode(errors="ignore")
            lines = [ln.strip() for ln in out.splitlines() if ln.strip() and "name" not in ln.lower()]
            if lines:
                cpu_name = lines[0]
        except Exception:
            pass
        # Intel 10th-gen+ / Ryzen 7000+ heuristic for AVX-VNNI if AVX2 is present
        if avx2 and re.search(r"(i[3579]-1[0-4]\d{2}|Ultra|Ryzen\s+[579]\s+[789]\d{3})", cpu_name, re.I):
            vnni = True
    else:
        try:
            txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"model name\s*:\s*(.+)", txt)
            if m:
                cpu_name = m.group(1).strip()
            flags_m = re.search(r"flags\s*:\s*(.+)", txt)
            if flags_m:
                flags = set(flags_m.group(1).split())
                avx2 = "avx2" in flags
                vnni = ("avx512_vnni" in flags) or ("avx_vnni" in flags)
        except Exception:
            pass

    return {
        "cpu_name": cpu_name,
        "cores": int(cores_logical),
        "avx2": bool(avx2),
        "vnni": bool(vnni),
    }


def run_at_full_speed() -> bool:
    """Ask Windows to keep this program off its slow, power-saving cores, where any program without a window may end up
    (measured on a Core 5 120U: the person network then takes 55 ms instead of 20). False when that is not possible."""
    if os.name != "nt":
        return False

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

    wish = PowerThrottling(1, 1, 0)  # execution speed: chosen by the program, not throttled
    api = ctypes.WinDLL("kernel32")
    api.GetCurrentProcess.restype = ctypes.c_void_p
    api.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    return bool(api.SetProcessInformation(api.GetCurrentProcess(), 4, ctypes.byref(wish), ctypes.sizeof(wish)))


def _detect_ram_gb() -> float:
    try:
        import psutil
        return round(psutil.virtual_memory().total / (1024.0 ** 3), 1)
    except Exception:
        pass
    if os.name == "nt":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return round(st.ullTotalPhys / (1024.0 ** 3), 1)
        except Exception:
            pass
    else:
        try:
            txt = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"MemTotal:\s+(\d+)\s+kB", txt)
            if m:
                return round(int(m.group(1)) / (1024.0 ** 2), 1)
        except Exception:
            pass
    return 8.0


def _detect_gpu_info() -> str:
    if os.name == "nt":
        try:
            out = subprocess.check_output(
                ["wmic", "path", "win32_VideoController", "get", "Name"],
                stderr=subprocess.DEVNULL,
                timeout=2,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).decode(errors="ignore")
            lines = [ln.strip() for ln in out.splitlines() if ln.strip() and "name" not in ln.lower()]
            if lines:
                return " + ".join(lines[:2])
        except Exception:
            pass
    else:
        try:
            out = subprocess.check_output(["lspci"], stderr=subprocess.DEVNULL, timeout=2).decode(errors="ignore")
            gpus = [ln.split(":", 2)[-1].strip() for ln in out.splitlines() if re.search(r"(VGA|3D controller)", ln, re.I)]
            if gpus:
                return " + ".join(gpus[:2])
        except Exception:
            pass
    return "Dahili Grafik / CPU Modu"


def profile_hardware() -> Dict[str, Any]:
    """Benchmark host hardware and pick optimal AI profile, engine backend, and camera limit."""
    cpu = _detect_cpu_features()
    ram_gb = _detect_ram_gb()
    gpu_name = _detect_gpu_info()
    cores = cpu["cores"]
    avx2 = cpu["avx2"]
    vnni = cpu["vnni"]
    is_intel = "intel" in cpu["cpu_name"].lower() or "intel" in gpu_name.lower()
    has_nvidia = "nvidia" in gpu_name.lower() or "rtx" in gpu_name.lower() or "gtx" in gpu_name.lower()

    if cores <= 4 and (ram_gb < 7.0 or not avx2):
        rec_profile = "eco"
        max_cameras = 2 if cores >= 4 else 1
        tier_label = "Eski PC / Düşük Güç (Eco)"
    elif cores >= 8 and ram_gb >= 14.0 and (avx2 or has_nvidia):
        rec_profile = "pro"
        max_cameras = 8 if has_nvidia else 6
        tier_label = "Güçlü İş İstasyonu (Pro)"
    else:
        rec_profile = "balanced"
        max_cameras = 4
        tier_label = "Standart Mağaza PC (Önerilen)"

    if is_intel or avx2:
        rec_engine = "OpenVINO INT8 / FP16 CPU"
    else:
        rec_engine = "ONNX Runtime SSE2 CPU"
    if has_nvidia:
        rec_engine = "OpenVINO + NVIDIA GPU Hazır"

    return {
        "cpu_name": cpu["cpu_name"],
        "cores": cores,
        "avx2": avx2,
        "vnni": vnni,
        "ram_gb": ram_gb,
        "gpu_name": gpu_name,
        "recommended_profile": rec_profile,
        "recommended_engine": rec_engine,
        "tier_label": tier_label,
        "max_cameras": max_cameras,
        "os": f"{platform.system()} {platform.release()}",
    }


# ---------------------------------------------------------------------------
# 3. Hardware ID (HWID) & Offline Store License Activation
# ---------------------------------------------------------------------------
def get_hardware_id() -> str:
    """Return deterministic machine HWID in format GHOST-XXXX-XXXX-XXXX."""
    parts = [platform.node(), platform.machine(), str(uuid.getnode())]
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as k:
                val, _ = winreg.QueryValueEx(k, "MachineGuid")
                if val:
                    parts.append(str(val))
        except Exception:
            pass
    else:
        for p in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
            if Path(p).is_file():
                parts.append(Path(p).read_text(encoding="utf-8", errors="ignore").strip())
                break
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest().upper()
    return f"GHOST-{digest[0:4]}-{digest[4:8]}-{digest[8:12]}"


def validate_license_key(key: str, hwid: str) -> Dict[str, Any]:
    """Validate cryptographically signed offline customer license key or 14-day trial activation."""
    from license_manager import verify_signed_license_key

    return verify_signed_license_key(key, hwid=hwid)


# ---------------------------------------------------------------------------
# 4. LAN IP + ONVIF WS-Discovery + Parallel RTSP (554/8554) NVR Scanner
# ---------------------------------------------------------------------------
def get_local_lan_ip() -> str:
    """Return this store PC's active LAN IPv4 address (never sends data over internet)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.4)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass
    try:
        host_ip = socket.gethostbyname(socket.gethostname())
        if host_ip and not host_ip.startswith("127."):
            return host_ip
    except Exception:
        pass
    return "127.0.0.1"


_WS_DISCOVERY_PROBE = """<?xml version="1.0" encoding="UTF-8"?>
<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"
            xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"
            xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"
            xmlns:dn="http://www.onvif.org/ver10/network/wsdl">
  <e:Header>
    <w:MessageID>uuid:{msg_id}</w:MessageID>
    <w:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>
    <w:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>
  </e:Header>
  <e:Body>
    <d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe>
  </e:Body>
</e:Envelope>"""


def _fingerprint_brand(text: str) -> str:
    low = str(text or "").lower()
    if any(k in low for k in ("hikvision", "hik-", "ds-7", "ds-2", "isapi")):
        return "Hikvision"
    if any(k in low for k in ("dahua", "dh-", "nvr4", "ipc-hdw")):
        return "Dahua"
    if any(k in low for k in ("uniview", "unv", "ipc3")):
        return "Uniview"
    if any(k in low for k in ("xmeye", "netip", "h264dvr", "sofia")):
        return "XMeye"
    if "axis" in low:
        return "Axis"
    return "Generic ONVIF/RTSP"


def _ws_discovery_scan(timeout_sec: float = 1.6) -> Dict[str, Dict[str, Any]]:
    found: Dict[str, Dict[str, Any]] = {}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
        sock.settimeout(0.35)
        payload = _WS_DISCOVERY_PROBE.format(msg_id=str(uuid.uuid4())).encode("utf-8")
        sock.sendto(payload, ("239.255.255.250", 3702))
        deadline = time.monotonic() + max(0.6, timeout_sec)
        while time.monotonic() < deadline:
            try:
                data, addr = sock.recvfrom(65535)
            except socket.timeout:
                continue
            except Exception:
                break
            ip = addr[0]
            txt = data.decode("utf-8", errors="ignore")
            brand = _fingerprint_brand(txt)
            xaddr_m = re.search(r"<[^:>]*XAddrs[^>]*>([^<]+)<", txt)
            found[ip] = {
                "ip": ip,
                "port": 554,
                "brand": brand,
                "protocol": "ONVIF",
                "xaddr": xaddr_m.group(1).strip() if xaddr_m else "",
            }
    except Exception:
        pass
    finally:
        sock.close()
    return found


def _probe_rtsp_port(ip: str, port: int, timeout: float = 0.25) -> Optional[Dict[str, Any]]:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        if s.connect_ex((ip, port)) != 0:
            return None
        banner = ""
        try:
            req = f"OPTIONS rtsp://{ip}:{port}/ RTSP/1.0\r\nCSeq: 1\r\nUser-Agent: GhostDiscovery\r\n\r\n"
            s.sendall(req.encode("ascii"))
            banner = s.recv(1024).decode("utf-8", errors="ignore")
        except Exception:
            pass
        return {
            "ip": ip,
            "port": port,
            "brand": _fingerprint_brand(banner),
            "protocol": "RTSP",
            "xaddr": "",
        }
    except Exception:
        return None
    finally:
        s.close()


def discover_network_cameras(timeout_sec: float = 2.6) -> List[Dict[str, Any]]:
    """Run ONVIF WS-Discovery + parallel /24 LAN RTSP (554, 8554) discovery."""
    devices = _ws_discovery_scan(timeout_sec=1.3)
    lan_ip = get_local_lan_ip()
    if lan_ip and not lan_ip.startswith("127."):
        try:
            net = ipaddress.IPv4Network(f"{lan_ip}/24", strict=False)
            targets = [(str(host), p) for host in net.hosts() if str(host) != lan_ip for p in (554, 8554)]
            with ThreadPoolExecutor(max_workers=64) as ex:
                futs = [ex.submit(_probe_rtsp_port, ip, port, 0.22) for ip, port in targets]
                deadline = time.monotonic() + max(1.0, timeout_sec)
                for f in as_completed(futs, timeout=max(1.2, timeout_sec + 0.5)):
                    if time.monotonic() > deadline:
                        break
                    try:
                        res = f.result(timeout=0.05)
                    except Exception:
                        res = None
                    if res:
                        ip = res["ip"]
                        if ip not in devices:
                            devices[ip] = res
                        else:
                            devices[ip]["port"] = res["port"]
                            if devices[ip]["brand"].startswith("Generic") and not res["brand"].startswith("Generic"):
                                devices[ip]["brand"] = res["brand"]
        except Exception:
            pass

    out = list(devices.values())
    out.sort(key=lambda d: tuple(int(x) for x in d["ip"].split(".")) if d["ip"].count(".") == 3 else (0,))
    return out


def build_nvr_channel_urls(
    ip: str,
    port: int,
    brand: str,
    username: str,
    password: str,
    channel: int,
) -> Tuple[str, str]:
    """Return (sub_stream_url, main_stream_url) for the given NVR/camera brand."""
    from urllib.parse import quote

    u = quote(username or "", safe="")
    p = quote(password or "", safe="")
    auth = f"{u}:{p}@" if u else ""
    base = f"rtsp://{auth}{ip}:{int(port)}"
    bl = str(brand or "").lower()
    if "hikvision" in bl:
        return (
            f"{base}/Streaming/Channels/{channel}02",
            f"{base}/Streaming/Channels/{channel}01",
        )
    if "dahua" in bl:
        return (
            f"{base}/cam/realmonitor?channel={channel}&subtype=1",
            f"{base}/cam/realmonitor?channel={channel}&subtype=0",
        )
    if "uniview" in bl:
        return (
            f"{base}/unicast/c{channel}/s1/live",
            f"{base}/unicast/c{channel}/s0/live",
        )
    if "xmeye" in bl:
        return (
            f"rtsp://{ip}:{int(port)}/user={u}&password={p}&channel={channel}&stream=1.sdp",
            f"rtsp://{ip}:{int(port)}/user={u}&password={p}&channel={channel}&stream=0.sdp",
        )
    if channel == 1:
        return (f"{base}/stream2", f"{base}/stream1")
    return (f"{base}/ch{channel}/sub", f"{base}/ch{channel}/main")


def probe_nvr_channels(
    ip: str,
    port: int = 554,
    brand: str = "Hikvision",
    username: str = "admin",
    password: str = "",
    max_channels: int = 8,
    timeout_sec: float = 2.8,
) -> List[Dict[str, Any]]:
    """Probe NVR channels in parallel, returning live thumbnails + verified sub/main URLs."""
    try:
        import cv2
    except Exception:
        cv2 = None

    def _check_ch(ch: int) -> Optional[Dict[str, Any]]:
        sub_url, main_url = build_nvr_channel_urls(ip, port, brand, username, password, ch)
        if cv2 is None:
            return None
        for url_try in (sub_url, main_url):
            cap = None
            try:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;2500000"
                cap = cv2.VideoCapture(url_try, cv2.CAP_FFMPEG)
                if not cap.isOpened():
                    continue
                t0 = time.monotonic()
                while time.monotonic() - t0 < timeout_sec:
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        h, w = frame.shape[:2]
                        thumb = cv2.resize(frame, (320, max(120, int(h * 320 / max(1, w)))), interpolation=cv2.INTER_AREA)
                        ok_j, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                        b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok_j else ""
                        return {
                            "channel": ch,
                            "name": f"Kanal {ch} ({brand})",
                            "sub_url": sub_url,
                            "main_url": main_url,
                            "active_url": url_try,
                            "width": int(w),
                            "height": int(h),
                            "thumbnail_base64": b64,
                            "ok": True,
                        }
                    time.sleep(0.05)
            except Exception:
                pass
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
        return None

    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(4, max(1, max_channels))) as ex:
        futs = {ex.submit(_check_ch, ch): ch for ch in range(1, max_channels + 1)}
        for f in as_completed(futs):
            try:
                item = f.result()
                if item:
                    results.append(item)
            except Exception:
                pass
    results.sort(key=lambda x: x["channel"])
    return results


# ---------------------------------------------------------------------------
# 5. Serverless LAN Staff Phone Pairing Manager (QR Code -> /mobile)
# ---------------------------------------------------------------------------
PAIR_CODE_TTL_SEC = 24 * 3600
MEDIA_TICKET_TTL_SEC = 10 * 60


class PairedDeviceManager:
    """Manages store staff mobile devices paired locally via QR code on LAN Wi-Fi.

    Pair codes are single-use and expire after `PAIR_CODE_TTL_SEC`, so a QR/WhatsApp link
    that leaks later cannot enrol new phones. Media/WebSocket URLs carry short-lived,
    device-scoped HMAC tickets instead of the long-lived device token.
    """

    def __init__(self, config_dir: Path) -> None:
        self.path = Path(config_dir) / "paired_devices.json"
        self._lock = threading.Lock()
        self._state = self._load()
        self._online_ids: set = set()

    def _load(self) -> Dict[str, Any]:
        default = {
            "pair_code": secrets.token_urlsafe(12),
            "pair_code_ts": time.time(),
            "ticket_secret": secrets.token_hex(32),
            "devices": [],
        }
        if not self.path.is_file():
            self._save_raw(default)
            return default
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                default["pair_code"] = str(raw.get("pair_code") or default["pair_code"])
                # Older files have no timestamp -> treat the code as expired so it is rotated.
                default["pair_code_ts"] = float(raw.get("pair_code_ts") or 0.0)
                default["ticket_secret"] = str(raw.get("ticket_secret") or default["ticket_secret"])
                default["devices"] = list(raw.get("devices") or [])
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
        self._save_raw(default)
        return default

    def _rotate_locked(self) -> None:
        self._state["pair_code"] = secrets.token_urlsafe(12)
        self._state["pair_code_ts"] = time.time()
        self._save_raw(self._state)

    def _pair_code_expired_locked(self) -> bool:
        return time.time() - float(self._state.get("pair_code_ts") or 0.0) > PAIR_CODE_TTL_SEC

    def _save_raw(self, obj: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def get_pair_info(self, port: int = 8080, tunnel_url: str = "", store_id: str = "") -> Dict[str, Any]:
        from urllib.parse import quote
        lan_ip = get_local_lan_ip()
        lan_base = f"http://{lan_ip}:{int(port)}"
        with self._lock:
            if self._pair_code_expired_locked():
                self._rotate_locked()
            code = self._state["pair_code"]
            code_expires = float(self._state["pair_code_ts"]) + PAIR_CODE_TTL_SEC
            devs = []
            for d in self._state["devices"]:
                dc = dict(d)
                dc["online"] = dc["id"] in self._online_ids
                dc["has_fcm"] = bool(dc.get("fcm_token"))
                dc.pop("fcm_token", None)
                dc.pop("token", None)
                dc.pop("firebase_uid", None)
                devs.append(dc)
        # Prefer public HTTPS tunnel URL as primary QR base when active so phones work on 4G/5G (no same-Wi-Fi needed!)
        primary_base = tunnel_url.rstrip("/") if tunnel_url else lan_base
        mob_url = f"{primary_base}/mobile?pair={quote(code, safe='')}&lan={quote(lan_base, safe='')}"
        if tunnel_url and primary_base != tunnel_url.rstrip("/"):
            mob_url += f"&tunnel={quote(tunnel_url.rstrip('/'), safe='')}"
        if store_id:
            mob_url += f"&store={quote(store_id, safe='')}"
        return {
            "lan_ip": lan_ip,
            "lan_url": lan_base,
            "tunnel_url": tunnel_url,
            "remote_ready": bool(tunnel_url),
            "store_id": store_id,
            "port": int(port),
            "pair_code": code,
            "pair_code_expires_utc": datetime.fromtimestamp(code_expires, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mobile_url": mob_url,
            "device_count": len(devs),
            "online_count": sum(1 for d in devs if d["online"]),
            "fcm_count": sum(1 for d in devs if d["has_fcm"]),
            "devices": devs,
        }

    def rotate_pair_code(self) -> str:
        with self._lock:
            self._rotate_locked()
            return self._state["pair_code"]

    def pair_device(
        self, pair_code: str, name: str, ip: str, user_agent: str = "", fcm_token: str = "", firebase_uid: str = ""
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._pair_code_expired_locked():
                return None
            if not secrets.compare_digest(str(pair_code or "").strip(), self._state["pair_code"]):
                return None
            dev_id = str(uuid.uuid4())[:10]
            dev_token = secrets.token_urlsafe(24)
            clean_name = (name or "").strip()[:48] or self._guess_device_name(user_agent)
            entry = {
                "id": dev_id,
                "name": clean_name,
                "ip": str(ip or ""),
                "token": dev_token,
                "fcm_token": str(fcm_token or "").strip(),
                "firebase_uid": str(firebase_uid or "").strip()[:128],
                "paired_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            self._state["devices"].append(entry)
            # Single-use: the code that was just consumed can never enrol another phone.
            self._rotate_locked()
            return dict(entry)

    # -- short-lived media / websocket tickets -------------------------------
    def _ticket_sig(self, dev_id: str, exp: int) -> str:
        msg = f"{dev_id}.{exp}".encode("utf-8")
        return hmac.new(self._state["ticket_secret"].encode("utf-8"), msg, hashlib.sha256).hexdigest()[:32]

    def issue_media_ticket(self, dev_token: str, ttl_sec: int = MEDIA_TICKET_TTL_SEC) -> Optional[Dict[str, Any]]:
        dev = self.verify_device_token(dev_token)
        if dev is None:
            return None
        exp = int(time.time()) + int(ttl_sec)
        return {"ticket": f"{dev['id']}.{exp}.{self._ticket_sig(dev['id'], exp)}", "expires_ts": exp}

    def verify_media_ticket(self, ticket: Optional[str]) -> Optional[Dict[str, Any]]:
        parts = str(ticket or "").strip().split(".")
        if len(parts) != 3:
            return None
        dev_id, exp_s, sig = parts
        try:
            exp = int(exp_s)
        except ValueError:
            return None
        if exp < time.time() or not hmac.compare_digest(sig, self._ticket_sig(dev_id, exp)):
            return None
        with self._lock:
            for d in self._state["devices"]:
                if d.get("id") == dev_id:
                    return dict(d)
        return None

    def get_device(self, dev_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            for d in self._state["devices"]:
                if d.get("id") == dev_id:
                    return dict(d)
        return None

    def update_fcm_token(self, dev_token: str, fcm_token: str, firebase_uid: str = "") -> Optional[Dict[str, Any]]:
        """Update push token (and optionally the Firebase Auth uid); returns the device or None."""
        with self._lock:
            for d in self._state["devices"]:
                if secrets.compare_digest(str(dev_token or "").strip(), str(d.get("token", ""))):
                    if fcm_token:
                        d["fcm_token"] = str(fcm_token).strip()
                    if firebase_uid:
                        d["firebase_uid"] = str(firebase_uid).strip()[:128]
                    self._save_raw(self._state)
                    return dict(d)
        return None

    def get_all_fcm_tokens(self) -> List[str]:
        with self._lock:
            return [str(d["fcm_token"]).strip() for d in self._state["devices"] if str(d.get("fcm_token", "")).strip()]

    @staticmethod
    def _guess_device_name(ua: str) -> str:
        low = str(ua or "").lower()
        if "iphone" in low:
            return "Personel iPhone"
        if "ipad" in low:
            return "Mağaza iPad"
        if "android" in low:
            return "Personel Android"
        return "Personel Telefonu"

    def verify_device_token(self, token: Optional[str]) -> Optional[Dict[str, Any]]:
        if not token:
            return None
        with self._lock:
            for d in self._state["devices"]:
                if secrets.compare_digest(str(token).strip(), str(d.get("token", ""))):
                    return dict(d)
        return None

    def set_online(self, dev_id: str, online: bool) -> None:
        with self._lock:
            if online:
                self._online_ids.add(dev_id)
            else:
                self._online_ids.discard(dev_id)

    def remove_device(self, dev_id: str) -> bool:
        with self._lock:
            before = len(self._state["devices"])
            self._state["devices"] = [d for d in self._state["devices"] if d["id"] != dev_id]
            self._online_ids.discard(dev_id)
            if len(self._state["devices"]) != before:
                self._save_raw(self._state)
                return True
            return False
