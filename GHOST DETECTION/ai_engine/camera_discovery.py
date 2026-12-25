"""Camera auto-discovery and safe source probing.

- `discover_local_cameras()`: finds connected USB/webcam devices (Windows DirectShow/MSMF, Linux V4L2)
  in parallel with strict timeouts.
- `probe_source()`: tests a user-pasted camera address (index, /dev/videoX, rtsp://..., or video file).
- A camera the engine is already reading is never opened again: its reader answers for it.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Cameras the engine has open: source -> its reader (camera_adapter.py). DirectShow keeps one object per camera and
# process, so opening such a camera again and closing it stops the running one as well: the light goes off, the picture
# stands still, and the reader may never return from the driver.
_running: Dict[str, Any] = {}


def next_picture(cap: cv2.VideoCapture) -> Tuple[bool, Optional[np.ndarray]]:
    """`VideoCapture.read()` that tells the truth.

    A DirectShow camera that delivers nothing (often so after the computer has slept) keeps `read()` waiting for a second.
    Then it reports success and hands over whatever was in that piece of memory: pictures from hours ago. `retrieve()` says
    that there was none."""
    if not cap.grab():
        return False, None
    ok, frame = cap.retrieve()
    return (True, frame) if ok and frame is not None else (False, None)


def camera_started(reader: Any) -> None:
    _running[reader.source] = reader


def camera_stopped(reader: Any) -> None:
    if _running.get(reader.source) is reader:
        del _running[reader.source]


def _picture_of_running(reader: Any, timeout_sec: float) -> Any:
    """Current picture of a camera the engine is reading; None if it delivers none within the time."""
    deadline = time.monotonic() + timeout_sec
    while True:
        frame = reader.read() if reader.connected else None
        if frame is not None or time.monotonic() >= deadline:
            return frame
        time.sleep(0.05)


def _backends_beside_running() -> List[int]:
    """Every backend numbers the cameras in its own order. While one is running, only the backend it runs on can tell
    the others apart from it."""
    used = [r.backend_api for r in list(_running.values()) if r.source.isdigit() and r.connected]
    return used[:1] or local_camera_backends()


def local_camera_backends() -> List[int]:
    """Return platform-appropriate OpenCV VideoCapture backends for local USB cameras."""
    any_api = int(getattr(cv2, "CAP_ANY", 0))
    if os.name == "nt":
        return [int(getattr(cv2, "CAP_DSHOW", 700)), int(getattr(cv2, "CAP_MSMF", 1400)), any_api]
    if sys.platform == "darwin":
        return [int(getattr(cv2, "CAP_AVFOUNDATION", 1200)), any_api]
    return [int(getattr(cv2, "CAP_V4L2", 200)), any_api]


def _open_ffmpeg_with_timeout(src: str, timeout_sec: float) -> Any:
    ms = max(500, int(timeout_sec * 1000))
    params: List[int] = []
    if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
        params += [int(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC), ms]
    if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
        params += [int(cv2.CAP_PROP_READ_TIMEOUT_MSEC), ms]
    api = getattr(cv2, "CAP_FFMPEG", 1900)
    try:
        if params:
            return cv2.VideoCapture(src, api, params)
    except Exception:
        pass
    return cv2.VideoCapture(src, api)


def _probe_dshow_index(idx: int, timeout_sec: float = 1.5) -> bool:
    reader = _running.get(str(idx))
    if reader is not None:
        return _picture_of_running(reader, timeout_sec) is not None
    t0 = time.perf_counter()
    for api in _backends_beside_running():
        cap = None
        try:
            cap = cv2.VideoCapture(idx, api)
            if not cap or not cap.isOpened():
                continue
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while (time.perf_counter() - t0) < timeout_sec:
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    return True
                time.sleep(0.05)
        except Exception:
            pass
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    return False


def _probe_linux_video_device(path: str, timeout_sec: float = 1.2) -> bool:
    t0 = time.perf_counter()
    cap = None
    try:
        cap = cv2.VideoCapture(path)
        if not cap or not cap.isOpened():
            return False
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        while (time.perf_counter() - t0) < timeout_sec:
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return True
            time.sleep(0.05)
        return False
    except Exception:
        return False
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def discover_local_cameras(max_index: int = 10, timeout_sec: float = 1.2) -> List[Dict[str, str]]:
    """Probe local camera devices in parallel (USB/webcam)."""
    import glob
    import os as _os

    found: List[Dict[str, str]] = []
    seen: set[str] = set()

    # Linux V4L2 devices
    devs = sorted(glob.glob("/dev/video*"))
    if devs:
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(devs)))) as ex:
            futs = {ex.submit(_probe_linux_video_device, d, timeout_sec): d for d in devs}
            for fut in as_completed(futs):
                d = futs[fut]
                try:
                    if fut.result():
                        found.append({"source": d, "name": f"USB Kamera ({_os.path.basename(d)})"})
                        seen.add(d)
                except Exception:
                    pass

    # Windows/macOS numeric indices
    found_indices: List[int] = []
    with ThreadPoolExecutor(max_workers=min(8, max(1, max_index))) as ex:
        futs = {ex.submit(_probe_dshow_index, i, timeout_sec): i for i in range(max_index)}
        for fut in as_completed(futs):
            idx = futs[fut]
            try:
                if fut.result():
                    found_indices.append(idx)
            except Exception:
                pass
    found_indices.sort()
    for k, idx in enumerate(found_indices):
        src = str(idx)
        if src in seen:
            continue
        found.append({"source": src, "name": f"Kamera {len(found) + 1}"})
        seen.add(src)

    # Stable names
    for i, cam in enumerate(found, start=1):
        if not cam.get("name"):
            cam["name"] = f"Kamera {i}"
    return found


def probe_source(source: str, timeout_sec: float = 3.0) -> Dict[str, Any]:
    """Test a single source (webcam index, rtsp://..., or video file) strictly within `timeout_sec`."""
    src = str(source or "").strip()
    if not src:
        return {"ok": False, "error": "Goruntu gelmedi"}
    reader = _running.get(src)
    if reader is not None:
        frame = _picture_of_running(reader, timeout_sec)
        return {"ok": False, "error": "Goruntu gelmedi"} if frame is None else _encode_probe_ok(frame, src)

    result: Dict[str, Any] = {"ok": False, "error": "Goruntu gelmedi"}

    def _worker() -> None:
        t0 = time.perf_counter()
        cap = None
        try:
            if src.isdigit():
                idx = int(src)
                for api in _backends_beside_running():
                    if (time.perf_counter() - t0) >= timeout_sec:
                        break
                    cap = cv2.VideoCapture(idx, api)
                    if cap and cap.isOpened():
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        until = time.perf_counter() + 2.5
                        while time.perf_counter() < min(until, t0 + timeout_sec):
                            ok, frame = next_picture(cap)
                            if ok and frame.size > 0:
                                result.clear()
                                result.update(_encode_probe_ok(frame, src))
                                return
                            time.sleep(0.05)
                    if cap is not None:
                        cap.release()
                        cap = None
                return

            cap = _open_ffmpeg_with_timeout(src, timeout_sec)
            if not cap or not cap.isOpened():
                if not src.lower().startswith(("rtsp://", "http://", "https://")):
                    cap = cv2.VideoCapture(src)
            if not cap or not cap.isOpened():
                return
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while (time.perf_counter() - t0) < timeout_sec:
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    result.clear()
                    result.update(_encode_probe_ok(frame, src))
                    return
                time.sleep(0.05)
        except Exception:
            return
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    th.join(timeout=max(0.5, float(timeout_sec)) + 0.25)
    return result


def _encode_probe_ok(frame: Any, source: str) -> Dict[str, Any]:
    h, w = frame.shape[:2]
    if w > 640:
        frame = cv2.resize(frame, (640, max(2, int(h * (640.0 / w)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
    b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""
    return {"ok": True, "source": source, "width": w, "height": h, "preview_jpeg_base64": b64}


# ---------------------------------------------------------------------------
# Pure-Python WS-Discovery ONVIF IP Camera Scanner (Zero extra dependencies)
# ---------------------------------------------------------------------------

_WS_DISCOVERY_MULTICAST = ("239.255.255.250", 3702)
_ONVIF_BRAND_PATHS = {
    "hikvision": "/Streaming/Channels/101",
    "dahua": "/cam/realmonitor?channel=1&subtype=0",
    "tp-link": "/stream1",
    "tapo": "/stream1",
    "uniview": "/unicast/c1/s0/live",
    "reolink": "/h264Preview_01_main",
    "axis": "/axis-media/media.amp",
    "imou": "/cam/realmonitor?channel=1&subtype=0",
}


def _detect_onvif_brand(xml_text: str) -> str:
    low = xml_text.lower()
    for key, label in (
        ("hikvision", "Hikvision"),
        ("dahua", "Dahua"),
        ("tapo", "TP-Link Tapo"),
        ("tp-link", "TP-Link"),
        ("uniview", "Uniview"),
        ("reolink", "Reolink"),
        ("axis", "Axis"),
        ("imou", "Imou"),
        ("bosch", "Bosch"),
    ):
        if key in low:
            return label
    return "ONVIF IP Kamera"


def build_onvif_rtsp_urls(ip: str, brand: str = "", username: str = "", password: str = "") -> List[str]:
    """Return ordered RTSP candidate URLs for a discovered ONVIF camera IP."""
    from urllib.parse import quote

    auth = ""
    if username:
        u = quote(str(username), safe="")
        p = quote(str(password or ""), safe="")
        auth = f"{u}:{p}@" if password else f"{u}@"
    low = str(brand or "").lower()
    primary = "/stream1"
    for k, path in _ONVIF_BRAND_PATHS.items():
        if k in low:
            primary = path
            break
    candidates = [
        f"rtsp://{auth}{ip}:554{primary}",
        f"rtsp://{auth}{ip}:554/Streaming/Channels/101",
        f"rtsp://{auth}{ip}:554/cam/realmonitor?channel=1&subtype=0",
        f"rtsp://{auth}{ip}:554/stream1",
        f"rtsp://{auth}{ip}:554/live/ch0",
    ]
    seen = set()
    ordered: List[str] = []
    for url in candidates:
        if url not in seen:
            seen.add(url)
            ordered.append(url)
    return ordered


def discover_onvif_cameras(
    username: str = "",
    password: str = "",
    timeout_sec: float = 2.5,
) -> List[Dict[str, Any]]:
    """Broadcast a WS-Discovery UDP Probe on the LAN and return discovered ONVIF IP cameras."""
    import re
    import socket
    import uuid

    msg_id = f"urn:uuid:{uuid.uuid4()}"
    probe_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope" '
        'xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing" '
        'xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" '
        'xmlns:dn="http://www.onvif.org/ver10/network/wsdl">'
        "<e:Header>"
        f"<w:MessageID>{msg_id}</w:MessageID>"
        '<w:To e:mustUnderstand="true">urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>'
        '<w:Action a:mustUnderstand="true" xmlns:a="http://schemas.xmlsoap.org/ws/2004/08/addressing">'
        "http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>"
        "</e:Header>"
        "<e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body>"
        "</e:Envelope>"
    ).encode("utf-8")

    found: Dict[str, Dict[str, Any]] = {}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
        sock.settimeout(0.35)
        try:
            sock.sendto(probe_xml, _WS_DISCOVERY_MULTICAST)
        except OSError:
            return []

        deadline = time.monotonic() + max(0.5, min(float(timeout_sec), 6.0))
        while time.monotonic() < deadline:
            try:
                data, addr = sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            ip = str(addr[0])
            if ip in found:
                continue
            text = data.decode("utf-8", errors="ignore")
            xaddr_m = re.search(r"<[^:>]*:?XAddrs[^>]*>([^<]+)<", text, re.IGNORECASE)
            xaddr = xaddr_m.group(1).strip().split()[0] if xaddr_m else f"http://{ip}/onvif/device_service"
            brand = _detect_onvif_brand(text)
            urls = build_onvif_rtsp_urls(ip, brand=brand, username=username, password=password)
            found[ip] = {
                "ip": ip,
                "brand": brand,
                "name": f"{brand} ({ip})",
                "xaddr": xaddr,
                "rtsp_url": urls[0],
                "candidate_urls": urls,
            }
    finally:
        try:
            sock.close()
        except OSError:
            pass

    return list(found.values())
