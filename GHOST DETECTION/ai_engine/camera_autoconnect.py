"""One-shot "find and connect every camera" for the install wizard and first service start.

Pipeline:
  1. USB / local capture devices (`discover_local_cameras`).
  2. LAN discovery: ONVIF WS-Discovery + RTSP port scan (`discover_network_cameras`).
  3. For each network device, find a working RTSP URL pattern on channel 1 — the detected
     brand first, then the other common NVR/IPC brand patterns, then credential-less paths —
     using only the camera username/password the operator typed in (no password guessing).
  4. If the device is an NVR/DVR (multi-channel pattern), enumerate channels 2..N in parallel.
  5. Stream choice: the full-resolution main stream by default, because the shelf-zone zoom
     and distant-person pose refinement crop from the original frame (a 640x360 sub-stream
     leaves a distant shopper too few pixels). On low-end PCs (`prefer_main=False`, eco
     profile) the sub-stream is used to keep CPU decode load down.

Everything is bounded by per-probe timeouts so a full scan stays well under a minute.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from camera_discovery import discover_local_cameras, probe_source
from system_setup import build_nvr_channel_urls, discover_network_cameras

BRAND_PATTERNS: Tuple[str, ...] = ("Hikvision", "Dahua", "Uniview", "XMeye", "Generic")
_NOAUTH_PATHS: Tuple[str, ...] = (
    "/Streaming/Channels/102",
    "/Streaming/Channels/101",
    "/cam/realmonitor?channel=1&subtype=1",
    "/stream2",
    "/stream1",
    "/live",
    "/h264",
)
_MULTI_CHANNEL_BRANDS = ("Hikvision", "Dahua", "Uniview", "XMeye")

ProbeFn = Callable[[str, float], Dict[str, Any]]


def _default_probe(url: str, timeout: float) -> Dict[str, Any]:
    return probe_source(url, timeout_sec=timeout)


def _brand_order(detected: str) -> List[str]:
    det = next((b for b in BRAND_PATTERNS if b.lower() in str(detected or "").lower()), "")
    order = [det] if det else []
    return order + [b for b in BRAND_PATTERNS if b != det]


def _find_channel1(
    ip: str, port: int, brand: str, username: str, password: str, probe: ProbeFn, timeout: float, prefer_main: bool = True
) -> Optional[Dict[str, Any]]:
    """Return the first working stream on channel 1 and which brand pattern produced it."""
    if username:
        for b in _brand_order(brand):
            sub, main = build_nvr_channel_urls(ip, port, b, username, password, 1)
            for url in ((main, sub) if prefer_main else (sub, main)):
                res = probe(url, timeout)
                if res.get("ok"):
                    return {"brand": b, "sub": sub, "main": main, "active": url, "probe": res}
    for path in _NOAUTH_PATHS:
        url = f"rtsp://{ip}:{port}{path}"
        res = probe(url, timeout)
        if res.get("ok"):
            return {"brand": "", "sub": url, "main": url, "active": url, "probe": res}
    return None


def _scan_device(
    dev: Dict[str, Any], username: str, password: str, max_channels: int, probe: ProbeFn, timeout: float,
    prefer_main: bool = True,
) -> List[Dict[str, Any]]:
    ip = str(dev.get("ip", "")).strip()
    if not ip:
        return []
    port = int(dev.get("port") or 554)
    first = _find_channel1(ip, port, str(dev.get("brand", "")), username, password, probe, timeout, prefer_main)
    if first is None:
        return []
    label = first["brand"] or str(dev.get("brand") or "Kamera")
    out = [{
        "name": f"{label} {ip} K1",
        "source": first["active"],
        "main_url": first["main"],
        "ip": ip,
        "channel": 1,
        "brand": label,
        "preview_jpeg_base64": first["probe"].get("preview_jpeg_base64", ""),
    }]
    if first["brand"] not in _MULTI_CHANNEL_BRANDS or max_channels <= 1:
        return out

    def _ch(ch: int) -> Optional[Dict[str, Any]]:
        sub, main = build_nvr_channel_urls(ip, port, first["brand"], username, password, ch)
        for url in ((main, sub) if prefer_main else (sub, main)):
            res = probe(url, timeout)
            if res.get("ok"):
                return {
                    "name": f"{label} {ip} K{ch}",
                    "source": url,
                    "main_url": main,
                    "ip": ip,
                    "channel": ch,
                    "brand": label,
                    "preview_jpeg_base64": res.get("preview_jpeg_base64", ""),
                }
        return None

    with ThreadPoolExecutor(max_workers=4) as ex:
        for item in ex.map(_ch, range(2, max_channels + 1)):
            if item:
                out.append(item)
    return out


def find_all_cameras(
    username: str = "",
    password: str = "",
    max_channels: int = 16,
    include_local: bool = True,
    include_network: bool = True,
    probe: Optional[ProbeFn] = None,
    probe_timeout: float = 2.2,
    network_devices: Optional[Sequence[Dict[str, Any]]] = None,
    prefer_main: bool = True,
) -> Dict[str, Any]:
    """Discover every reachable camera stream. Returns {cameras, network_devices, unreachable}."""
    probe_fn = probe or _default_probe
    cams: List[Dict[str, Any]] = []
    if include_local:
        for c in discover_local_cameras(max_index=10, timeout_sec=1.2):
            cams.append({"name": c.get("name") or f"Kamera {len(cams) + 1}", "source": str(c["source"]), "brand": "USB", "channel": 0})

    devices = list(network_devices) if network_devices is not None else (
        discover_network_cameras(timeout_sec=2.6) if include_network else []
    )
    unreachable: List[Dict[str, Any]] = []
    if devices:
        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(
                lambda d: _scan_device(
                    d, username.strip(), password, max(1, min(32, int(max_channels))), probe_fn, probe_timeout, prefer_main
                ),
                devices[:24],
            ))
        for dev, found in zip(devices[:24], results):
            if found:
                cams.extend(found)
            else:
                unreachable.append({"ip": dev.get("ip"), "brand": dev.get("brand"), "port": dev.get("port")})

    seen: set[str] = set()
    unique = []
    for c in cams:
        if c["source"] in seen:
            continue
        seen.add(c["source"])
        unique.append(c)
    return {"cameras": unique, "network_devices": devices, "unreachable": unreachable}


def merge_into_config(cfg: Dict[str, Any], cameras: Sequence[Dict[str, Any]], replace: bool = False) -> Tuple[Dict[str, Any], int]:
    """Add cameras to the `source` / `extra_cameras` config fields. Returns (cfg, added_count)."""
    existing: List[Tuple[str, str]] = []
    if not replace:
        if str(cfg.get("source", "")).strip() and cfg.get("cameras_discovered"):
            existing.append((str(cfg.get("camera_name") or "Kamera 1"), str(cfg["source"]).strip()))
        for ln in str(cfg.get("extra_cameras", "")).splitlines():
            if "|" in ln:
                nm, src = ln.split("|", 1)
                existing.append((nm.strip(), src.strip()))
            elif ln.strip():
                existing.append((f"Kamera {len(existing) + 1}", ln.strip()))
    known = {src for _, src in existing}
    added = 0
    for c in cameras:
        src = str(c.get("source", "")).strip()
        if not src or src in known:
            continue
        existing.append((str(c.get("name") or f"Kamera {len(existing) + 1}"), src))
        known.add(src)
        added += 1
    if existing:
        cfg["camera_name"], cfg["source"] = existing[0]
        cfg["extra_cameras"] = "\n".join(f"{nm} | {src}" for nm, src in existing[1:])
    cfg["cameras_discovered"] = True
    return cfg, added
