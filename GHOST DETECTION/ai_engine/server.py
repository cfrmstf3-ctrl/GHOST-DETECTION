"""
Ghost Detection Pro v2.2.0 — Local Edge Service & Web Console (FastAPI + WebSocket + MJPEG)

Enterprise Serverless Edge Architecture:
  - Runs as a background Windows Service (auto-restarts on crash) on port 8080 (configurable via CLI).
  - Admin Web UI (`/` and `/setup`) is restricted strictly to localhost (`127.0.0.1` / `::1`) with
    HttpOnly SameSite=Strict session cookie OR DPAPI `X-Ghost-Token` header.
  - LAN Staff Mobile App (`/mobile`) lets store staff scan a QR code on store Wi-Fi to receive
    real-time alerts, Oxania green-focus snapshots, and 30s MP4 evidence videos with 1-tap feedback.
    Remote LAN devices CANNOT access admin settings, camera credentials, zones, or `/shutdown`.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import secrets
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set

import uvicorn
from fastapi import FastAPI, File, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from pydantic import BaseModel

from app_storage import (
    APP_VERSION,
    ConfigStore,
    ensure_data_dirs,
    get_engine_logger,
    load_or_create_api_token,
)
from camera_discovery import discover_local_cameras, probe_source
from detector import DetectorConfig, ShopliftingDetector
from incident_manager import FALSE_ALARM_REASONS
from mobile_bridge import CloudflareTunnelManager, FirebasePushBridge
from ops_scheduler import EdgeOpsScheduler
from system_setup import (
    SECTOR_PRESETS,
    PairedDeviceManager,
    discover_network_cameras,
    get_hardware_id,
    get_local_lan_ip,
    probe_nvr_channels,
    profile_hardware,
    validate_license_key,
)

WEB_UI_DIR = Path(__file__).resolve().parent / "web_ui"

loop_ref: asyncio.AbstractEventLoop | None = None
ws_clients: Set[WebSocket] = set()
mobile_ws_clients: Dict[WebSocket, str] = {}
detector: ShopliftingDetector | None = None
config_store: ConfigStore | None = None
device_mgr: PairedDeviceManager | None = None
ops_scheduler: EdgeOpsScheduler | None = None
tunnel_mgr: CloudflareTunnelManager | None = None
firebase_bridge: FirebasePushBridge | None = None
_api_token: str = ""
_uvicorn_server: Any = None
_active_port: int = 8080
_hw_profile_cache: Optional[Dict[str, Any]] = None


def _is_loopback(request_or_ws: Any) -> bool:
    try:
        host = request_or_ws.client.host if request_or_ws.client else ""
    except Exception:
        host = ""
    return host in ("127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1")


def _build_detector_config(saved: Dict[str, Any], alerts_dir: str) -> DetectorConfig:
    return DetectorConfig(
        source=str(saved.get("source", "0")),
        camera_name=str(saved.get("camera_name", "Kamera 1")),
        model_path=str(saved.get("model_path", "yolov8n-pose.pt")),
        mode=str(saved.get("mode", "pose")),
        sensitivity=float(saved.get("sensitivity", 0.65)),
        conf_threshold=float(saved.get("conf_threshold", 0.30)),
        nms_iou=float(saved.get("nms_iou", 0.50)),
        agnostic_nms=bool(saved.get("agnostic_nms", True)),
        tta_mode=str(saved.get("tta_mode", "off")),
        imgsz=int(saved.get("imgsz", 320)),
        process_every_n=int(saved.get("process_every_n", 2)),
        cooldown_seconds=max(20.0, float(saved.get("cooldown_seconds", 20.0))),
        denoise=bool(saved.get("denoise", False)),
        legacy_enhance=bool(saved.get("legacy_enhance", True)),
        draw_masks=bool(saved.get("draw_masks", False)),
        draw_skeleton=bool(saved.get("draw_skeleton", True)),
        strict_three_stage=bool(saved.get("strict_three_stage", False)),
        use_fsm_gating=bool(saved.get("use_fsm_gating", True)),
        adaptive_threshold=bool(saved.get("adaptive_threshold", False)),
        dual_stream_hand_crop=bool(saved.get("dual_stream_hand_crop", False)),
        dynamic_frame_skip=bool(saved.get("dynamic_frame_skip", True)),
        smoothing_votes=int(saved.get("smoothing_votes", 3)),
        active_learning_enabled=bool(saved.get("active_learning_enabled", False)),
        clip_pre_seconds=int(saved.get("clip_pre_seconds", 5)),
        clip_post_seconds=int(saved.get("clip_post_seconds", 5)),
        clip_fps=int(saved.get("clip_fps", 8)),
        jpeg_quality=60,
        save_face_crops=bool(saved.get("save_face_crops", False)),
        telegram_bot_token=str(saved.get("telegram_bot_token", "")),
        telegram_chat_id=str(saved.get("telegram_chat_id", "")),
        alerts_dir=alerts_dir,
        extra_cameras=str(saved.get("extra_cameras", "")),
        performance_profile=str(saved.get("performance_profile", "balanced")),
        focus_zoom_enabled=bool(saved.get("focus_zoom_enabled", True)),
        fall_detection_enabled=bool(saved.get("fall_detection_enabled", True)),
        heatmap_enabled=bool(saved.get("heatmap_enabled", False)),
    )


def _check_admin_token(provided: Optional[str]) -> bool:
    if not _api_token or not provided:
        return False
    return secrets.compare_digest(str(provided).strip(), _api_token)


def _check_device_token(provided: Optional[str]) -> Optional[Dict[str, Any]]:
    if device_mgr is None or not provided:
        return None
    return device_mgr.verify_device_token(provided)


def _current_pair_info() -> Dict[str, Any]:
    if device_mgr is None:
        return {"devices": [], "device_count": 0}
    t_url = tunnel_mgr.public_url if (tunnel_mgr and tunnel_mgr.running) else ""
    return device_mgr.get_pair_info(_active_port, tunnel_url=t_url, store_id=get_hardware_id())


def broadcast_alert_sync(event: Dict[str, Any]) -> None:
    if loop_ref is not None:
        asyncio.run_coroutine_threadsafe(_broadcast_all({"type": "alert", "data": event}), loop_ref)
    if firebase_bridge is not None and firebase_bridge.configured and device_mgr is not None:
        lan_url = f"http://{get_local_lan_ip()}:{_active_port}"
        t_url = tunnel_mgr.public_url if (tunnel_mgr and tunnel_mgr.running) else ""
        sname = config_store.load().get("store_name", "Mağaza") if config_store else "Mağaza"
        firebase_bridge.send_alert_async(
            fcm_tokens=device_mgr.get_all_fcm_tokens(),
            store_id=get_hardware_id(),
            store_name=sname,
            alert=event,
            lan_url=lan_url,
            tunnel_url=t_url,
        )


def broadcast_video_ready_sync(event: Dict[str, Any]) -> None:
    if loop_ref is None:
        return
    asyncio.run_coroutine_threadsafe(
        _broadcast_all(
            {
                "type": "video_ready",
                "id": str(event.get("id", "")),
                "video_status": str(event.get("video_status", "ready")),
                "video_duration_sec": float(event.get("video_duration_sec", 0.0)),
            }
        ),
        loop_ref,
    )


def broadcast_devices_sync() -> None:
    if loop_ref is None or device_mgr is None:
        return
    info = _current_pair_info()
    asyncio.run_coroutine_threadsafe(_broadcast_admin({"type": "devices", "data": info}), loop_ref)


async def _broadcast_admin(payload: Dict[str, Any]) -> None:
    dead: List[WebSocket] = []
    text = json.dumps(payload, ensure_ascii=False)
    for ws in list(ws_clients):
        try:
            await ws.send_text(text)
        except Exception:
            dead.append(ws)
    for ws in dead:
        ws_clients.discard(ws)


async def _broadcast_all(payload: Dict[str, Any]) -> None:
    await _broadcast_admin(payload)
    dead_m: List[WebSocket] = []
    text = json.dumps(payload, ensure_ascii=False)
    for ws in list(mobile_ws_clients.keys()):
        try:
            await ws.send_text(text)
        except Exception:
            dead_m.append(ws)
    for ws in dead_m:
        dev_id = mobile_ws_clients.pop(ws, None)
        if dev_id and device_mgr is not None:
            device_mgr.set_online(dev_id, False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global loop_ref, detector, config_store, device_mgr, ops_scheduler, tunnel_mgr, firebase_bridge, _api_token, _hw_profile_cache
    loop_ref = asyncio.get_running_loop()
    dirs = ensure_data_dirs()
    logger = get_engine_logger()
    _api_token = load_or_create_api_token()
    config_store = ConfigStore()
    device_mgr = PairedDeviceManager(dirs["config"])
    tunnel_mgr = CloudflareTunnelManager(logger=logger)
    firebase_bridge = FirebasePushBridge(dirs["config"], logger=logger)
    _hw_profile_cache = profile_hardware()
    saved = config_store.load()
    if saved.get("cloudflare_tunnel_enabled", False):
        tunnel_mgr.start(_active_port, str(saved.get("cloudflare_tunnel_token", "")), str(saved.get("cloudflare_custom_url", "")))

    no_auto = os.environ.get("GHOST_NO_AUTOSTART", "0").strip() == "1"
    if not config_store.path.is_file():
        rec = _hw_profile_cache.get("recommended_profile", "balanced")
        saved = config_store.merge_partial({"performance_profile": rec})
        logger.info("Ilk kurulum donanim testi: %s -> profil=%s", _hw_profile_cache.get("cpu_name"), rec)

    if not no_auto and not saved.get("cameras_discovered", False):
        found = discover_local_cameras(max_index=8, timeout_sec=1.5)
        if found:
            saved["source"] = found[0]["source"]
            saved["camera_name"] = found[0]["name"]
            if len(found) > 1:
                saved["extra_cameras"] = "\n".join(f"{c['name']} | {c['source']}" for c in found[1:])
            logger.info("Otomatik kamera taramasi: %d kamera bulundu", len(found))
        saved["cameras_discovered"] = True
        saved["first_run_done"] = True
        config_store.save(saved)

    cfg = _build_detector_config(saved, alerts_dir=str(dirs["alerts"]))
    logger.info("Ghost Detection Pro v%s baslatiliyor (port=%d, profil=%s)", APP_VERSION, _active_port, cfg.performance_profile)
    detector = ShopliftingDetector(cfg, on_alert=broadcast_alert_sync)
    detector.on_video_ready = broadcast_video_ready_sync
    if not no_auto:
        detector.start()
    ops_scheduler = EdgeOpsScheduler(
        get_config=lambda: config_store.load() if config_store else {},
        get_stats=lambda: dict(detector.stats) if detector else {},
        get_alerts=lambda: list(detector.alerts_history) if detector else [],
        is_protected_fn=lambda aid, st: detector.incidents.is_protected(aid, st) if detector else False,
        get_hwid=get_hardware_id,
        models_dir=Path(__file__).resolve().parent,
        alerts_dir=Path(dirs["alerts"]),
        on_model_updated=lambda: detector._load_aux_brains() if detector else None,
        on_heartbeat=lambda p: firebase_bridge.sync_heartbeat(str(p.get("hwid", "")), p) if (firebase_bridge and firebase_bridge.configured) else None,
        logger=logger,
    )
    ops_scheduler.start()
    yield
    if ops_scheduler is not None:
        ops_scheduler.stop()
    if tunnel_mgr is not None:
        tunnel_mgr.stop()
    if detector is not None:
        detector.stop()
    logger.info("Sunucu kapandi (v%s).", APP_VERSION)


app = FastAPI(title="Ghost Detection Pro Edge Server", version=APP_VERSION, lifespan=lifespan)

_MOBILE_ALLOWED_PREFIXES = ("/mobile", "/api/mobile/", "/media/alert/", "/clips/", "/alerts", "/api/cases")


@app.middleware("http")
async def edge_auth_middleware(request: Request, call_next):
    path = request.url.path
    is_local = _is_loopback(request)

    if path in ("/health", "/mobile", "/manifest.json", "/api/mobile/pair") or path.startswith("/web_assets/"):
        return await call_next(request)

    if path in ("/", "/setup"):
        if not is_local:
            return HTMLResponse(
                "<h3>Yetkisiz Erisim</h3><p>Yonetim paneline yalnizca magaza bilgisayarindan (localhost) erisilebilir. Personel bildirimi icin <a href='/mobile'>/mobile</a> adresini kullanin.</p>",
                status_code=403,
            )
        resp = await call_next(request)
        resp.set_cookie(
            key="ghost_admin",
            value=_api_token,
            httponly=True,
            samesite="strict",
            path="/",
        )
        return resp

    admin_tok = (
        request.headers.get("X-Ghost-Token")
        or request.query_params.get("token")
        or (request.cookies.get("ghost_admin") if is_local else None)
    )
    if _check_admin_token(admin_tok):
        return await call_next(request)

    dev_tok = (
        request.headers.get("X-Device-Token")
        or request.query_params.get("device_token")
        or request.cookies.get("ghost_device")
    )
    if dev_tok and any(path.startswith(pref) for pref in _MOBILE_ALLOWED_PREFIXES):
        if _check_device_token(dev_tok) is not None:
            return await call_next(request)

    return JSONResponse({"ok": False, "error": "Yetkisiz istek"}, status_code=401)


class ShelfPayload(BaseModel):
    camera_name: str = "Kamera 1"
    x1: Optional[float] = None
    y1: Optional[float] = None
    x2: Optional[float] = None
    y2: Optional[float] = None
    points: Optional[List[List[float]]] = None


class ZonePayload(BaseModel):
    camera_name: str = "Kamera 1"
    kind: str = "exclude"
    polygons: List[List[List[float]]] = []


class FeedbackPayload(BaseModel):
    verdict: str
    reason: str = ""


class ClaimPayload(BaseModel):
    staff_name: str = ""


class CameraProbePayload(BaseModel):
    source: str
    camera_name: Optional[str] = None
    save_if_ok: bool = False


class CameraRetryPayload(BaseModel):
    camera_name: str = ""


class SetupActivatePayload(BaseModel):
    store_name: str = "Mağaza 1"
    sector: str = "market"
    license_key: str = ""
    performance_profile: Optional[str] = None


class NvrProbePayload(BaseModel):
    ip: str
    port: int = 554
    brand: str = "Hikvision"
    username: str = "admin"
    password: str = ""
    max_channels: int = 8


class SelectedCameraItem(BaseModel):
    name: str
    source: str


class ApplyCamerasPayload(BaseModel):
    cameras: List[SelectedCameraItem]


class MobilePairPayload(BaseModel):
    pair_code: str
    device_name: str = ""
    fcm_token: str = ""


class FcmTokenPayload(BaseModel):
    fcm_token: str


class TunnelStartPayload(BaseModel):
    tunnel_token: str = ""
    custom_url: str = ""


class FirebaseJsonPayload(BaseModel):
    service_account_json: str


class PartialConfigPayload(BaseModel):
    first_run_done: Optional[bool] = None
    setup_completed: Optional[bool] = None
    cameras_discovered: Optional[bool] = None
    store_name: Optional[str] = None
    sector: Optional[str] = None
    source: Optional[str] = None
    camera_name: Optional[str] = None
    model_path: Optional[str] = None
    mode: Optional[str] = None
    sensitivity: Optional[float] = None
    sensitivity_tier: Optional[str] = None
    sound_enabled: Optional[bool] = None
    save_face_crops: Optional[bool] = None
    conf_threshold: Optional[float] = None
    nms_iou: Optional[float] = None
    agnostic_nms: Optional[bool] = None
    tta_mode: Optional[str] = None
    imgsz: Optional[int] = None
    process_every_n: Optional[int] = None
    cooldown_seconds: Optional[float] = None
    denoise: Optional[bool] = None
    legacy_enhance: Optional[bool] = None
    draw_masks: Optional[bool] = None
    draw_skeleton: Optional[bool] = None
    strict_three_stage: Optional[bool] = None
    use_fsm_gating: Optional[bool] = None
    adaptive_threshold: Optional[bool] = None
    dual_stream_hand_crop: Optional[bool] = None
    dynamic_frame_skip: Optional[bool] = None
    smoothing_votes: Optional[int] = None
    active_learning_enabled: Optional[bool] = None
    extra_cameras: Optional[str] = None
    telegram_bot_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None
    performance_profile: Optional[str] = None
    focus_zoom_enabled: Optional[bool] = None
    fall_detection_enabled: Optional[bool] = None
    heatmap_enabled: Optional[bool] = None
    retention_hours: Optional[int] = None
    heartbeat_url: Optional[str] = None
    update_manifest_url: Optional[str] = None
    clip_pre_seconds: Optional[int] = None
    clip_post_seconds: Optional[int] = None


@app.get("/")
async def web_root():
    if config_store is not None:
        cfg = config_store.load()
        if not cfg.get("setup_completed", False):
            return RedirectResponse(url="/setup", status_code=302)
    idx = WEB_UI_DIR / "index.html"
    if idx.is_file():
        return FileResponse(str(idx), media_type="text/html; charset=utf-8")
    return HTMLResponse("<h2>Ghost Detection Pro AI Engine Aktif</h2>")


@app.get("/setup")
async def web_setup():
    p = WEB_UI_DIR / "setup.html"
    if p.is_file():
        return FileResponse(str(p), media_type="text/html; charset=utf-8")
    return HTMLResponse("<h2>Kurulum Sihirbazi Yukleniyor...</h2>")


@app.get("/mobile")
async def web_mobile():
    p = WEB_UI_DIR / "mobile.html"
    if p.is_file():
        return FileResponse(str(p), media_type="text/html; charset=utf-8")
    return HTMLResponse("<h2>Ghost Detection Personel Bildirim Ekrani</h2>")


@app.get("/manifest.json")
async def web_manifest():
    p = WEB_UI_DIR / "manifest.json"
    if p.is_file():
        return FileResponse(str(p), media_type="application/manifest+json")
    return JSONResponse({"name": "Ghost Detection Pro"}, status_code=200)


@app.get("/web_assets/{filename}")
async def web_asset(filename: str):
    safe = Path(filename).name
    p = WEB_UI_DIR / safe
    if not p.is_file():
        return JSONResponse({"ok": False, "error": "Dosya bulunamadi"}, status_code=404)
    media = "application/javascript" if safe.endswith(".js") else ("text/css" if safe.endswith(".css") else "application/octet-stream")
    return FileResponse(str(p), media_type=media)


@app.get("/health")
async def health():
    err = None
    st: Dict[str, Any] = {}
    if detector is not None:
        st = dict(detector.stats)
        err = st.get("error")
        if not err and not st.get("model_loaded") and not detector._model_loading:
            err = "AI modeli yuklenmedi."
        elif not err and st.get("running") and not st.get("camera_connected"):
            cam_err = next((s.camera.error for s in detector.slots if s.camera.error), None)
            if cam_err:
                err = cam_err
    else:
        err = "Yapay zeka motoru henuz hazir degil."
    return {
        "ok": True,
        "version": APP_VERSION,
        "error": err,
        "model_loaded": bool(st.get("model_loaded", False)),
        "camera_connected": bool(st.get("camera_connected", False)),
        "setup_completed": bool(config_store.load().get("setup_completed", False)) if config_store else False,
    }


@app.get("/api/system/profile")
async def get_system_profile():
    global _hw_profile_cache
    if _hw_profile_cache is None:
        _hw_profile_cache = profile_hardware()
    cfg = ConfigStore.public_view(config_store.load()) if config_store else {}
    return {
        "version": APP_VERSION,
        "hwid": get_hardware_id(),
        "hardware": _hw_profile_cache,
        "sectors": SECTOR_PRESETS,
        "config": cfg,
        "devices": device_mgr.get_pair_info(_active_port) if device_mgr else {},
        "calibration": detector.calibrator.summary() if detector else {},
    }


@app.post("/api/setup/activate")
async def setup_activate(payload: SetupActivatePayload):
    if config_store is None:
        return JSONResponse({"ok": False, "error": "Config store hazir degil"}, status_code=503)
    hwid = get_hardware_id()
    lic = validate_license_key(payload.license_key, hwid)
    if not lic.get("ok"):
        return JSONResponse(lic, status_code=400)
    sec_key = payload.sector if payload.sector in SECTOR_PRESETS else "market"
    sec = SECTOR_PRESETS[sec_key]
    patch: Dict[str, Any] = {
        "store_name": (payload.store_name or "Mağaza 1").strip()[:64],
        "sector": sec_key,
        "sensitivity": sec["sensitivity"],
        "cooldown_seconds": sec["cooldown_seconds"],
        "license_edition": lic["edition"],
        "license_key_masked": lic["key_masked"],
    }
    if payload.performance_profile:
        patch["performance_profile"] = payload.performance_profile
    elif _hw_profile_cache:
        patch["performance_profile"] = _hw_profile_cache.get("recommended_profile", "balanced")
    merged = config_store.merge_partial(patch)
    if detector is not None:
        detector.update_config(_build_detector_config(merged, alerts_dir=detector.config.alerts_dir))
    return {"ok": True, "license": lic, "config": ConfigStore.public_view(merged)}


@app.post("/api/setup/complete")
async def setup_complete():
    if config_store is None:
        return JSONResponse({"ok": False}, status_code=503)
    merged = config_store.merge_partial({"setup_completed": True, "first_run_done": True})
    return {"ok": True, "config": ConfigStore.public_view(merged)}


@app.post("/api/discovery/network")
async def api_discover_network():
    loop = asyncio.get_running_loop()
    net_devs, usb_cams = await asyncio.gather(
        loop.run_in_executor(None, lambda: discover_network_cameras(timeout_sec=2.6)),
        loop.run_in_executor(None, lambda: discover_local_cameras(max_index=6, timeout_sec=1.2)),
    )
    return {"ok": True, "network_devices": net_devs, "usb_cameras": usb_cams}


@app.post("/api/discovery/nvr-channels")
async def api_probe_nvr_channels(payload: NvrProbePayload):
    loop = asyncio.get_running_loop()
    channels = await loop.run_in_executor(
        None,
        lambda: probe_nvr_channels(
            ip=payload.ip.strip(),
            port=payload.port,
            brand=payload.brand,
            username=payload.username,
            password=payload.password,
            max_channels=max(1, min(16, int(payload.max_channels))),
        ),
    )
    return {"ok": True, "channels": channels}


@app.post("/api/cameras/apply-selection")
async def api_apply_camera_selection(payload: ApplyCamerasPayload):
    if detector is None or config_store is None:
        return JSONResponse({"ok": False, "error": "Detector hazir degil"}, status_code=503)
    valid = [(c.name.strip() or f"Kamera {i+1}", c.source.strip()) for i, c in enumerate(payload.cameras) if c.source.strip()]
    if not valid:
        return JSONResponse({"ok": False, "error": "En az 1 kamera secmelisiniz."}, status_code=400)
    cur = config_store.load()
    cur["camera_name"], cur["source"] = valid[0][0], valid[0][1]
    cur["extra_cameras"] = "\n".join(f"{nm} | {src}" for nm, src in valid[1:])
    cur["cameras_discovered"] = True
    merged = config_store.save(cur)
    detector.update_config(_build_detector_config(merged, alerts_dir=detector.config.alerts_dir))
    return {"ok": True, "cameras": detector.get_camera_statuses()}


@app.post("/api/video/upload")
async def api_upload_video(file: UploadFile = File(...), camera_name: str = Query(default="")):
    if detector is None or config_store is None:
        return JSONResponse({"ok": False, "error": "Motor hazir degil"}, status_code=503)
    dirs = ensure_data_dirs()
    up_dir = dirs["root"] / "uploads"
    up_dir.mkdir(parents=True, exist_ok=True)
    orig = Path(file.filename or "video.mp4").name
    safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in orig)
    dst = up_dir / f"{int(time.time())}_{safe}"
    data = await file.read()
    dst.write_bytes(data)

    label = (camera_name or "").strip() or f"Video - {Path(orig).stem[:22]}"
    if not label.startswith("Video - "):
        label = f"Video - {label}"
    cur = config_store.load()
    lines = [ln.strip() for ln in str(cur.get("extra_cameras", "")).splitlines() if ln.strip()]
    lines.append(f"{label} | {dst.resolve()}")
    cur["extra_cameras"] = "\n".join(lines)
    merged = config_store.save(cur)
    detector.update_config(_build_detector_config(merged, alerts_dir=detector.config.alerts_dir))
    return {"ok": True, "camera_name": label, "path": str(dst.resolve())}


@app.get("/api/devices")
async def api_list_devices():
    out = _current_pair_info()
    out["tunnel"] = tunnel_mgr.status() if tunnel_mgr else {}
    out["firebase"] = firebase_bridge.status() if firebase_bridge else {}
    return out


@app.post("/api/tunnel/start")
async def api_tunnel_start(payload: TunnelStartPayload):
    if tunnel_mgr is None or config_store is None:
        return JSONResponse({"ok": False}, status_code=503)
    st = tunnel_mgr.start(_active_port, payload.tunnel_token, payload.custom_url)
    patch: Dict[str, Any] = {"cloudflare_tunnel_enabled": bool(st.get("running"))}
    if payload.tunnel_token.strip():
        patch["cloudflare_tunnel_token"] = payload.tunnel_token.strip()
    if payload.custom_url.strip():
        patch["cloudflare_custom_url"] = payload.custom_url.strip()
    config_store.merge_partial(patch)
    broadcast_devices_sync()
    return {"ok": bool(st.get("running")), "tunnel": st}


@app.post("/api/tunnel/stop")
async def api_tunnel_stop():
    if tunnel_mgr is None or config_store is None:
        return JSONResponse({"ok": False}, status_code=503)
    tunnel_mgr.stop()
    config_store.merge_partial({"cloudflare_tunnel_enabled": False})
    broadcast_devices_sync()
    return {"ok": True, "tunnel": tunnel_mgr.status()}


@app.post("/api/firebase/upload")
async def api_firebase_upload(payload: FirebaseJsonPayload):
    if firebase_bridge is None:
        return JSONResponse({"ok": False}, status_code=503)
    res = firebase_bridge.save_service_account_json(payload.service_account_json)
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@app.post("/api/devices/rotate")
async def api_rotate_pair_code():
    if device_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    device_mgr.rotate_pair_code()
    broadcast_devices_sync()
    return device_mgr.get_pair_info(_active_port)


@app.delete("/api/devices/{dev_id}")
async def api_remove_device(dev_id: str):
    if device_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    ok = device_mgr.remove_device(dev_id)
    broadcast_devices_sync()
    return {"ok": ok, **device_mgr.get_pair_info(_active_port)}


@app.post("/api/mobile/pair")
async def api_mobile_pair(payload: MobilePairPayload, request: Request):
    if device_mgr is None:
        return JSONResponse({"ok": False, "error": "Servis hazir degil"}, status_code=503)
    client_ip = request.client.host if request.client else ""
    ua = request.headers.get("user-agent", "")
    dev = device_mgr.pair_device(payload.pair_code, payload.device_name, client_ip, ua, fcm_token=payload.fcm_token)
    if dev is None:
        return JSONResponse({"ok": False, "error": "Gecersiz veya suresi dolmus QR eslestirme kodu."}, status_code=403)
    broadcast_devices_sync()
    store_name = config_store.load().get("store_name", "Ghost Detection Pro") if config_store else "Ghost Detection Pro"
    resp = JSONResponse({
        "ok": True,
        "device": dev,
        "store_id": get_hardware_id(),
        "store_name": store_name,
        "lan_url": f"http://{get_local_lan_ip()}:{_active_port}",
        "tunnel_url": tunnel_mgr.public_url if (tunnel_mgr and tunnel_mgr.running) else "",
    })
    resp.set_cookie(key="ghost_device", value=dev["token"], httponly=True, samesite="lax", max_age=86400 * 180, path="/")
    return resp


@app.post("/api/mobile/fcm-token")
async def api_mobile_fcm_token(payload: FcmTokenPayload, request: Request):
    if device_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    tok = request.headers.get("X-Device-Token") or request.query_params.get("device_token") or request.cookies.get("ghost_device") or ""
    ok = device_mgr.update_fcm_token(tok, payload.fcm_token)
    if ok:
        broadcast_devices_sync()
    return {"ok": ok}


@app.websocket("/ws/mobile")
async def ws_mobile(websocket: WebSocket):
    tok = websocket.headers.get("x-device-token") or websocket.query_params.get("device_token") or websocket.cookies.get("ghost_device")
    dev = _check_device_token(tok)
    if dev is None:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    dev_id = dev["id"]
    mobile_ws_clients[websocket] = dev_id
    if device_mgr is not None:
        device_mgr.set_online(dev_id, True)
        broadcast_devices_sync()
    try:
        store_name = config_store.load().get("store_name", "Mağaza") if config_store else "Mağaza"
        await websocket.send_text(
            json.dumps(
                {
                    "type": "init",
                    "store_name": store_name,
                    "device_name": dev["name"],
                    "alerts": detector.alerts_history[:30] if detector else [],
                },
                ensure_ascii=False,
            )
        )
        while True:
            await asyncio.sleep(15.0)
            await websocket.send_text(json.dumps({"type": "ping"}))
    except WebSocketDisconnect:
        pass
    finally:
        mobile_ws_clients.pop(websocket, None)
        if device_mgr is not None:
            device_mgr.set_online(dev_id, False)
            broadcast_devices_sync()


@app.get("/api/calibration")
async def api_get_calibration():
    if detector is None:
        return {}
    return detector.calibrator.summary()


@app.post("/api/calibration/run")
async def api_run_calibration():
    if detector is None:
        return JSONResponse({"ok": False}, status_code=503)
    res = detector.calibrator.recalibrate()
    detector.stats["calibration"] = res
    return {"ok": True, "calibration": res}


@app.post("/api/calibration/reset")
async def api_reset_calibration():
    if detector is None:
        return JSONResponse({"ok": False}, status_code=503)
    res = detector.calibrator.reset()
    detector.stats["calibration"] = res
    return {"ok": True, "calibration": res}


def _find_alert(alert_id: str) -> Optional[Dict[str, Any]]:
    if detector is None:
        return None
    for a in detector.alerts_history:
        if str(a.get("id", "")) == str(alert_id):
            return a
    return None


@app.get("/media/alert/{alert_id}/body.jpg")
async def media_alert_body(alert_id: str):
    al = _find_alert(alert_id)
    if not al:
        return JSONResponse({"ok": False}, status_code=404)
    p = Path(str(al.get("suspect_image_path", "")))
    if p.is_file():
        return FileResponse(str(p), media_type="image/jpeg")
    return JSONResponse({"ok": False}, status_code=404)


@app.get("/media/alert/{alert_id}/face.jpg")
async def media_alert_face(alert_id: str):
    al = _find_alert(alert_id)
    if not al:
        return JSONResponse({"ok": False}, status_code=404)
    p = Path(str(al.get("face_image_path", "")))
    if p.is_file():
        return FileResponse(str(p), media_type="image/jpeg")
    return JSONResponse({"ok": False}, status_code=404)


@app.get("/clips/{alert_id}.mp4")
@app.get("/media/alert/{alert_id}/video.mp4")
async def media_alert_video(alert_id: str):
    al = _find_alert(alert_id)
    if not al:
        return JSONResponse({"ok": False}, status_code=404)
    p = Path(str(al.get("video_path", "")))
    if p.is_file():
        return FileResponse(str(p), media_type="video/mp4")
    return JSONResponse({"ok": False, "error": "Video henuz hazir degil"}, status_code=404)


@app.get("/stats")
async def get_stats():
    if detector is None:
        return {"version": APP_VERSION}
    out = dict(detector.stats)
    out["version"] = APP_VERSION
    out["camera_names"] = detector.get_camera_names()
    out["camera_statuses"] = detector.get_camera_statuses()
    out["devices"] = device_mgr.get_pair_info(_active_port) if device_mgr else {}
    return out


@app.get("/cameras")
async def list_cameras():
    if detector is None:
        return {"cameras": []}
    return {"cameras": detector.get_camera_statuses()}


@app.post("/cameras/discover")
async def rediscover_cameras():
    if detector is None or config_store is None:
        return JSONResponse({"ok": False, "error": "Detector not initialized"}, status_code=503)
    found = discover_local_cameras(max_index=8, timeout_sec=1.5)
    if not found:
        return {"ok": True, "found": [], "cameras": detector.get_camera_statuses()}
    cur = config_store.load()
    existing_sources = {s.source for s in detector.slots}
    extra_lines = [ln.strip() for ln in str(cur.get("extra_cameras", "")).splitlines() if ln.strip()]
    changed = False
    for cam in found:
        if cam["source"] in existing_sources:
            continue
        if not existing_sources:
            cur["source"] = cam["source"]
            cur["camera_name"] = cam["name"]
            existing_sources.add(cam["source"])
        else:
            new_idx = len(existing_sources) + 1
            extra_lines.append(f"Kamera {new_idx} | {cam['source']}")
            existing_sources.add(cam["source"])
        changed = True
    if changed:
        cur["extra_cameras"] = "\n".join(extra_lines)
        cur["cameras_discovered"] = True
        merged = config_store.save(cur)
        detector.update_config(_build_detector_config(merged, alerts_dir=detector.config.alerts_dir))
    return {"ok": True, "found": found, "cameras": detector.get_camera_statuses()}


@app.post("/cameras/probe")
async def probe_camera_address(payload: CameraProbePayload):
    res = probe_source(payload.source, timeout_sec=3.0)
    if not res.get("ok"):
        return {"ok": False, "error": "Goruntu gelmedi"}
    if payload.save_if_ok and detector is not None and config_store is not None:
        cur = config_store.load()
        src = payload.source.strip()
        cname = (payload.camera_name or "").strip()
        prim_offline = bool(detector.slots) and (not detector.slots[0].camera.connected)
        if prim_offline and (not cname or cname == detector.slots[0].name):
            cur["source"] = src
            if cname:
                cur["camera_name"] = cname
        else:
            lines = [ln.strip() for ln in str(cur.get("extra_cameras", "")).splitlines() if ln.strip()]
            new_name = cname or f"Kamera {len(detector.slots) + 1}"
            lines.append(f"{new_name} | {src}")
            cur["extra_cameras"] = "\n".join(lines)
        merged = config_store.save(cur)
        detector.update_config(_build_detector_config(merged, alerts_dir=detector.config.alerts_dir))
    return res


@app.post("/cameras/retry")
async def retry_camera(payload: CameraRetryPayload):
    if detector is None:
        return {"ok": False}
    ok = detector.retry_camera(payload.camera_name)
    return {"ok": ok, "cameras": detector.get_camera_statuses()}


@app.post("/cameras/remove")
async def remove_camera(payload: CameraRetryPayload):
    if detector is None or config_store is None:
        return JSONResponse({"ok": False, "error": "Detector not initialized"}, status_code=503)
    target = (payload.camera_name or "").strip()
    if not target:
        return {"ok": False, "error": "Kamera adi gerekli"}
    cur = config_store.load()
    probe_cfg = _build_detector_config(cur, alerts_dir=detector.config.alerts_dir)
    entries = probe_cfg.camera_entries()
    remaining = [(src, name) for src, name in entries if name != target]
    if len(remaining) == len(entries):
        return {"ok": False, "error": "Kamera bulunamadi"}
    if not remaining:
        return {"ok": False, "error": "Son kamera kaldirilamaz; once yeni bir kamera ekleyin."}
    cur["source"], cur["camera_name"] = remaining[0][0], remaining[0][1]
    cur["extra_cameras"] = "\n".join(f"{name} | {src}" for src, name in remaining[1:])
    merged = config_store.save(cur)
    detector.update_config(_build_detector_config(merged, alerts_dir=detector.config.alerts_dir))
    return {"ok": True, "cameras": detector.get_camera_statuses()}


@app.get("/config")
async def get_config():
    if config_store is None:
        return {}
    return ConfigStore.public_view(config_store.load())


@app.post("/config")
async def update_config(payload: PartialConfigPayload):
    if detector is None or config_store is None:
        return JSONResponse({"ok": False, "error": "Detector not initialized"}, status_code=503)
    patch = {k: v for k, v in payload.model_dump(exclude_unset=True).items() if v is not None}
    merged = config_store.merge_partial(patch)
    new_cfg = _build_detector_config(merged, alerts_dir=detector.config.alerts_dir)
    ok = detector.update_config(new_cfg)
    return {"ok": ok, "config": ConfigStore.public_view(merged), "stats": detector.stats}


@app.get("/telemetry")
async def get_telemetry():
    if detector is None:
        return {}
    return {
        "version": APP_VERSION,
        "hardware": detector.load_balancer.sample(),
        "host_profile": _hw_profile_cache or profile_hardware(),
        "watchdog": detector.watchdog.summary(),
        "event_bus": detector.event_bus.info(),
        "stage_ms": detector.stats.get("stage_ms", {}),
        "clip_queue": {
            "active": detector.clip_queue.active_count,
            "pending": detector.clip_queue.pending_count,
        },
        "native_cpp_dll": detector.stats.get("native_cpp_dll", False),
        "calibration": detector.calibrator.summary(),
    }


@app.get("/fsm")
async def get_fsm_states():
    if detector is None:
        return {"tracks": {}}
    return {
        "tracks": {
            str(tid): {
                "state": st.intake.last_zone_label,
                "source": st.intake.source,
                "outside_sec": round(st.intake.outside_duration, 2),
            }
            for tid, st in detector.tracks.items()
        }
    }


@app.get("/alerts")
async def get_alerts():
    return {"alerts": detector.alerts_history if detector else []}


@app.post("/alerts/{alert_id}/claim")
async def alert_claim(alert_id: str, payload: ClaimPayload, request: Request):
    """Team coordination ('Ben Ilgileniyorum') — live synced across all staff phones & panel."""
    if detector is None:
        return {"ok": False, "error": "Detector not initialized"}
    staff = (payload.staff_name or "").strip()
    if not staff:
        dev_tok = request.headers.get("X-Device-Token") or request.query_params.get("device_token") or request.cookies.get("ghost_device")
        dev = _check_device_token(dev_tok)
        staff = dev["name"] if dev else "Kasa / Yönetim Paneli"
    claim = detector.incidents.claim_alert(alert_id, staff)
    for item in detector.alerts_history:
        if str(item.get("id", "")) == str(alert_id) or (claim.get("case_id") and item.get("case_id") == claim["case_id"]):
            item["claimed_by"] = claim["claimed_by"]
            item["claimed_at"] = claim["claimed_at"]
    await _broadcast_all({"type": "claim", "data": claim})
    if firebase_bridge is not None and firebase_bridge.configured:
        firebase_bridge.sync_claim_async(get_hardware_id(), alert_id, claim["claimed_by"], claim["claimed_at"])
    return {"ok": True, "claim": claim}


@app.post("/alerts/{alert_id}/feedback")
async def alert_feedback(alert_id: str, payload: FeedbackPayload):
    if detector is None:
        return {"ok": False, "error": "Detector not initialized"}
    res = detector.record_alert_feedback(alert_id, payload.verdict, false_alarm_reason=payload.reason)
    if res is None:
        return {"ok": False, "error": "Alert bulunamadi veya gecersiz verdict"}
    await _broadcast_all(
        {
            "type": "feedback",
            "id": alert_id,
            "status": res.get("status", ""),
            "false_alarm_reason": payload.reason,
        }
    )
    return {"ok": True, "feedback": res, "calibration": detector.calibrator.summary()}


@app.get("/api/cases")
async def api_list_cases():
    if detector is None:
        return {"cases": [], "false_alarm_reasons": list(FALSE_ALARM_REASONS)}
    return {
        "cases": detector.incidents.list_cases(detector.alerts_history),
        "false_alarm_reasons": list(FALSE_ALARM_REASONS),
    }


@app.get("/api/cases/{case_id}/export.zip")
async def api_export_case_zip(case_id: str):
    if detector is None:
        return JSONResponse({"ok": False}, status_code=503)
    store_name = config_store.load().get("store_name", "Mağaza") if config_store else "Mağaza"
    zbytes = detector.incidents.build_case_zip(case_id, detector.alerts_history, store_name=store_name)
    if not zbytes:
        return JSONResponse({"ok": False, "error": "Vaka bulunamadi"}, status_code=404)
    return Response(
        content=zbytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{case_id}_kanit_dosyasi.zip"'},
    )


@app.get("/api/reports/daily")
async def api_daily_report(date: Optional[str] = Query(default=None)):
    if ops_scheduler is None or detector is None:
        return {}
    cases = detector.incidents.list_cases(detector.alerts_history)
    return ops_scheduler.generate_daily_summary(date_ddmmyyyy=date, cases=cases)


@app.get("/api/reports/shrinkage")
async def api_shrinkage_report():
    """Hourly, daily, and per-aisle/camera shrinkage & heatmap analytics for store managers."""
    if detector is None:
        return {}
    hourly: Dict[str, int] = {f"{h:02d}": 0 for h in range(24)}
    daily: Dict[str, int] = {}
    by_aisle: Dict[str, Dict[str, int]] = {}
    confirmed = 0
    false_alarms = 0

    for a in detector.alerts_history:
        ts = str(a.get("timestamp") or "")
        cam = str(a.get("camera_name") or "Kamera 1")
        st = str(a.get("status") or "pending")
        # timestamp formats: "DD.MM.YYYY HH:MM:SS" or "YYYY-MM-DD HH:MM:SS"
        parts = ts.split()
        if len(parts) >= 2:
            day_k = parts[0]
            hr_k = parts[1].split(":")[0].zfill(2)
            daily[day_k] = daily.get(day_k, 0) + 1
            if hr_k in hourly:
                hourly[hr_k] += 1
        bucket = by_aisle.setdefault(cam, {"total": 0, "confirmed": 0, "false_alarm": 0, "pending": 0})
        bucket["total"] += 1
        if st in ("caught", "confirmed", "keep_evidence"):
            bucket["confirmed"] += 1
            confirmed += 1
        elif st == "false_alarm":
            bucket["false_alarm"] += 1
            false_alarms += 1
        else:
            bucket["pending"] += 1

    labeled = confirmed + false_alarms
    prec_pct = round((confirmed / labeled) * 100.0, 1) if labeled > 0 else None
    peak_hour = max(hourly.items(), key=lambda kv: kv[1])[0] if any(hourly.values()) else None
    peak_aisle = max(by_aisle.items(), key=lambda kv: kv[1]["total"])[0] if by_aisle else None
    hm_samples = sum(int(getattr(s.heatmap, "total_samples", 0)) for s in getattr(detector, "slots", []))

    return {
        "total_alerts": len(detector.alerts_history),
        "confirmed": confirmed,
        "false_alarms": false_alarms,
        "pilot_precision_pct": prec_pct,
        "peak_hour": peak_hour,
        "peak_aisle": peak_aisle,
        "hourly": hourly,
        "daily": daily,
        "by_aisle": by_aisle,
        "heatmap_samples": hm_samples,
        "privacy_guarantee": {
            "cloud_upload": False,
            "biometric_face_recognition": False,
            "offline_capable": True,
            "face_crops_enabled": bool(detector.config.save_face_crops),
        },
    }


@app.get("/api/ops/status")
async def api_ops_status():
    if ops_scheduler is None:
        return {}
    return ops_scheduler.summary()


@app.post("/api/ops/cleanup-now")
async def api_ops_cleanup_now():
    if ops_scheduler is None:
        return {"ok": False}
    return {"ok": True, **ops_scheduler.run_kvkk_cleanup()}


@app.post("/api/ops/heartbeat-now")
async def api_ops_heartbeat_now():
    if ops_scheduler is None:
        return {"ok": False}
    return {"ok": True, **ops_scheduler.send_heartbeat()}


@app.post("/api/ops/check-update")
async def api_ops_check_update():
    if ops_scheduler is None:
        return {"ok": False}
    return ops_scheduler.check_silent_update()


@app.post("/shelf")
async def set_shelf(payload: ShelfPayload):
    if detector is None:
        return {"ok": False, "error": "Detector not initialized"}
    if payload.points and len(payload.points) >= 3:
        pts = [(float(p[0]), float(p[1])) for p in payload.points if len(p) >= 2]
        detector.set_shelf_polygon(payload.camera_name, pts)
        return {"ok": True, "kind": "polygon", "shelves": detector.shelves}
    if None not in (payload.x1, payload.y1, payload.x2, payload.y2):
        detector.set_shelf(payload.camera_name, (float(payload.x1), float(payload.y1), float(payload.x2), float(payload.y2)))
        return {"ok": True, "kind": "rect", "shelves": detector.shelves}
    return {"ok": False, "error": "x1..y2 veya en az 3 noktali points gerekli"}


@app.post("/shelf/clear")
async def clear_shelf(payload: CameraRetryPayload):
    if detector is None:
        return {"ok": False, "error": "Detector not initialized"}
    name = (payload.camera_name or "").strip() or detector.config.camera_name
    if name in detector.shelves:
        detector.shelves.pop(name, None)
        detector._save_shelves()
    detector.stats["shelf_ready"] = bool(detector.shelves)
    return {"ok": True, "shelves": detector.shelves}


@app.get("/shelf")
async def get_shelf():
    if detector is None:
        return {"cameras": {}}
    return {"cameras": detector.shelves}


@app.post("/zones")
async def set_zones(payload: ZonePayload):
    if detector is None:
        return {"ok": False, "error": "Detector not initialized"}
    detector.zone_manager.set_zone(payload.camera_name, payload.kind, payload.polygons)
    return {"ok": True, "zones": detector.zone_manager.zones}


@app.get("/zones")
async def get_zones():
    if detector is None:
        return {"cameras": {}}
    return {"cameras": detector.zone_manager.zones}


@app.post("/heatmap/reset")
async def reset_heatmap(payload: CameraRetryPayload):
    if detector is None:
        return {"ok": False, "error": "Detector not initialized"}
    cam = (payload.camera_name or "").strip() or None
    detector.heatmap.reset(cam)
    return {"ok": True}


@app.post("/test-alert")
async def test_alert():
    if detector is None:
        return {"ok": False}
    event = detector.trigger_test_alert()
    return {"ok": True, "event": event}


@app.post("/shutdown")
async def shutdown_engine():
    logger = get_engine_logger()
    logger.info("Arayuzden duzgun kapatma (/shutdown) istegi alindi.")

    def _deferred_exit() -> None:
        time.sleep(0.15)
        if detector is not None:
            try:
                detector.stop()
            except Exception:
                pass
        if _uvicorn_server is not None:
            _uvicorn_server.should_exit = True
        else:
            os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=_deferred_exit, daemon=True).start()
    return {"ok": True, "status": "shutting_down"}


@app.get("/video_feed")
async def video_feed(camera: Optional[str] = Query(default=None)):
    async def frame_generator():
        while True:
            if detector is not None:
                jpg = detector.get_latest_jpeg(camera)
                if jpg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
            await asyncio.sleep(0.10)

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/snapshot.jpg")
async def snapshot(camera: Optional[str] = Query(default=None)):
    jpg = detector.get_latest_jpeg(camera) if detector else None
    if not jpg:
        return StreamingResponse(iter([b""]), media_type="image/jpeg")
    return StreamingResponse(iter([jpg]), media_type="image/jpeg")


@app.websocket("/ws/alerts")
async def ws_alerts(websocket: WebSocket):
    is_local = _is_loopback(websocket)
    provided = (
        websocket.headers.get("x-ghost-token")
        or websocket.query_params.get("token")
        or (websocket.cookies.get("ghost_admin") if is_local else None)
    )
    if not _check_admin_token(provided):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    ws_clients.add(websocket)
    try:
        if detector is not None:
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "init",
                        "alerts": detector.alerts_history,
                        "devices": device_mgr.get_pair_info(_active_port) if device_mgr else {},
                        "stats": {
                            **detector.stats,
                            "version": APP_VERSION,
                            "camera_names": detector.get_camera_names(),
                            "camera_statuses": detector.get_camera_statuses(),
                        },
                    },
                    ensure_ascii=False,
                )
            )
        while True:
            await asyncio.sleep(0.8)
            if detector is not None:
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "stats",
                            "data": {
                                **detector.stats,
                                "version": APP_VERSION,
                                "camera_names": detector.get_camera_names(),
                                "camera_statuses": detector.get_camera_statuses(),
                            },
                        },
                        ensure_ascii=False,
                    )
                )
    except WebSocketDisconnect:
        pass
    finally:
        ws_clients.discard(websocket)


if __name__ == "__main__":
    _active_port = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("GHOST_PORT", "8080"))
    bind_host = os.environ.get("GHOST_BIND_HOST", "0.0.0.0")
    cfg_u = uvicorn.Config(app, host=bind_host, port=_active_port, log_level="warning")
    _uvicorn_server = uvicorn.Server(cfg_u)
    _uvicorn_server.run()
