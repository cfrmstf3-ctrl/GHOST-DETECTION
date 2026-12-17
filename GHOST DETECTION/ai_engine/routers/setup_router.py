"""Setup, Cameras, Zones, Remote Tunnel & Mobile Pairing Router."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app_storage import ConfigStore, send_test_email
from camera_discovery import discover_local_cameras, probe_source
from server_state import state
from system_setup import (
    SECTOR_PRESETS,
    discover_network_cameras,
    get_hardware_id,
    get_local_lan_ip,
    probe_nvr_channels,
    profile_hardware,
    validate_license_key,
)
from version import APP_VERSION

router = APIRouter()


class ShelfPayload(BaseModel):
    camera_name: str = "Kamera 1"
    x1: Optional[float] = None
    y1: Optional[float] = None
    x2: Optional[float] = None
    y2: Optional[float] = None
    points: Optional[List[List[float]]] = None
    # True: add this polygon as one more shelf run on the camera instead of replacing what is drawn.
    append: bool = False


class ZonePayload(BaseModel):
    camera_name: str = "Kamera 1"
    kind: str = "exclude"
    polygons: List[List[List[float]]] = []
    append: bool = False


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
    notify_from: Optional[str] = None
    notify_until: Optional[str] = None
    email_sender: Optional[str] = None
    email_password: Optional[str] = None
    email_receiver: Optional[str] = None
    smtp_server: Optional[str] = None
    smtp_port: Optional[int] = None
    loiter_seconds: Optional[float] = None
    performance_profile: Optional[str] = None
    focus_zoom_enabled: Optional[bool] = None
    fall_detection_enabled: Optional[bool] = None
    heatmap_enabled: Optional[bool] = None
    retention_hours: Optional[int] = None
    heartbeat_url: Optional[str] = None
    update_manifest_url: Optional[str] = None
    clip_pre_seconds: Optional[int] = None
    clip_post_seconds: Optional[int] = None


@router.get("/api/system/profile")
async def get_system_profile():
    if state.hw_profile_cache is None:
        state.hw_profile_cache = profile_hardware()
    cfg = ConfigStore.public_view(state.config_store.load()) if state.config_store else {}
    return {
        "version": APP_VERSION,
        "hwid": get_hardware_id(),
        "hardware": state.hw_profile_cache,
        "sectors": SECTOR_PRESETS,
        "config": cfg,
        "devices": state.current_pair_info(),
        "tunnel": state.tunnel_mgr.status() if state.tunnel_mgr else {},
        "calibration": state.detector.calibrator.summary() if state.detector else {},
    }


@router.post("/api/setup/activate")
async def setup_activate(payload: SetupActivatePayload, request: Request):
    if state.config_store is None:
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
    elif state.hw_profile_cache:
        patch["performance_profile"] = state.hw_profile_cache.get("recommended_profile", "balanced")
    merged = state.config_store.merge_partial(patch)
    if state.detector is not None:
        state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
    state.audit(request, "setup.activate", target=patch["store_name"], summary=f"Lisans aktive edildi: {lic['edition']}")
    return {"ok": True, "license": lic, "config": ConfigStore.public_view(merged)}


@router.post("/api/setup/complete")
async def setup_complete(request: Request):
    if state.config_store is None:
        return JSONResponse({"ok": False}, status_code=503)
    merged = state.config_store.merge_partial({"setup_completed": True, "first_run_done": True})
    state.audit(request, "setup.complete", summary="Kurulum sihirbazi tamamlandi")
    return {"ok": True, "config": ConfigStore.public_view(merged)}


@router.post("/api/discovery/network")
async def api_discover_network():
    loop = asyncio.get_running_loop()
    net_devs, usb_cams = await asyncio.gather(
        loop.run_in_executor(None, lambda: discover_network_cameras(timeout_sec=2.6)),
        loop.run_in_executor(None, lambda: discover_local_cameras(max_index=6, timeout_sec=1.2)),
    )
    return {"ok": True, "network_devices": net_devs, "usb_cameras": usb_cams}


@router.post("/api/discovery/nvr-channels")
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


class TelegramTestPayload(BaseModel):
    bot_token: str = ""
    chat_id: str = ""


@router.post("/api/telegram/save")
async def api_telegram_save(payload: TelegramTestPayload, request: Request):
    if state.config_store is None:
        return JSONResponse({"ok": False}, status_code=503)
    patch: Dict[str, Any] = {}
    if payload.bot_token.strip():
        patch["telegram_bot_token"] = payload.bot_token.strip()
    if payload.chat_id.strip():
        patch["telegram_chat_id"] = payload.chat_id.strip()
    if not patch:
        return JSONResponse({"ok": False, "error": "Bot anahtarı ve sohbet numarası gerekli."}, status_code=400)
    merged = state.config_store.merge_partial(patch)
    if state.detector is not None:
        state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
    state.audit(request, "telegram.save", summary="Telegram bildirim hedefi kaydedildi")
    return {"ok": True, "telegram_configured": bool(merged.get("telegram_bot_token") and merged.get("telegram_chat_id"))}


@router.post("/api/telegram/test")
async def api_telegram_test(request: Request):
    if state.config_store is None:
        return JSONResponse({"ok": False}, status_code=503)
    cfg = state.config_store.load()
    tok = str(cfg.get("telegram_bot_token") or "").strip()
    cid = str(cfg.get("telegram_chat_id") or "").strip()
    if not tok or not cid:
        return JSONResponse({"ok": False, "error": "Önce bot anahtarını ve sohbet numarasını kaydedin."}, status_code=400)
    from app_storage import send_telegram_alert_async

    send_telegram_alert_async(
        tok,
        cid,
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "camera_name": "Kurulum testi",
            "confidence": 100,
            "reason": "Test bildirimi. Kurulum tamam.",
        },
        logger=state.logger,
    )
    state.audit(request, "telegram.test", summary="Telegram test bildirimi gonderildi")
    return {"ok": True}


@router.post("/api/cameras/apply-selection")
async def api_apply_camera_selection(payload: ApplyCamerasPayload, request: Request):
    if state.detector is None or state.config_store is None:
        return JSONResponse({"ok": False, "error": "Detector hazir degil"}, status_code=503)
    valid = [(c.name.strip() or f"Kamera {i+1}", c.source.strip()) for i, c in enumerate(payload.cameras) if c.source.strip()]
    if not valid:
        return JSONResponse({"ok": False, "error": "En az 1 kamera secmelisiniz."}, status_code=400)
    cur = state.config_store.load()
    cur["camera_name"], cur["source"] = valid[0][0], valid[0][1]
    cur["extra_cameras"] = "\n".join(f"{nm} | {src}" for nm, src in valid[1:])
    cur["cameras_discovered"] = True
    merged = state.config_store.save(cur)
    state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
    state.audit(request, "cameras.apply", summary=f"{len(valid)} kamera kaydedildi")
    return {"ok": True, "cameras": state.detector.get_camera_statuses()}


@router.post("/api/video/upload")
async def api_upload_video(request: Request, file: UploadFile = File(...), camera_name: str = Query(default="")):
    if state.detector is None or state.config_store is None:
        return JSONResponse({"ok": False, "error": "Motor hazir degil"}, status_code=503)
    up_dir = state.data_dirs["root"] / "uploads"
    up_dir.mkdir(parents=True, exist_ok=True)
    orig = Path(file.filename or "video.mp4").name
    safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in orig)
    dst = up_dir / f"{int(time.time())}_{safe}"
    dst.write_bytes(await file.read())

    label = (camera_name or "").strip() or f"Video - {Path(orig).stem[:22]}"
    if not label.startswith("Video - "):
        label = f"Video - {label}"
    cur = state.config_store.load()
    lines = [ln.strip() for ln in str(cur.get("extra_cameras", "")).splitlines() if ln.strip()]
    lines.append(f"{label} | {dst.resolve()}")
    cur["extra_cameras"] = "\n".join(lines)
    merged = state.config_store.save(cur)
    state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
    state.audit(request, "camera.upload_video", target=label, summary=f"Video kaynagi eklendi: {orig}")
    return {"ok": True, "camera_name": label, "path": str(dst.resolve())}


@router.get("/api/devices")
async def api_list_devices():
    out = state.current_pair_info()
    out["tunnel"] = state.tunnel_mgr.status() if state.tunnel_mgr else {}
    out["firebase"] = state.firebase_bridge.status() if state.firebase_bridge else {}
    return out


@router.post("/api/tunnel/start")
async def api_tunnel_start(payload: TunnelStartPayload, request: Request):
    if state.tunnel_mgr is None or state.config_store is None:
        return JSONResponse({"ok": False}, status_code=503)
    st = state.tunnel_mgr.start(state.active_port, payload.tunnel_token, payload.custom_url)
    patch: Dict[str, Any] = {"cloudflare_tunnel_enabled": bool(st.get("running"))}
    if payload.tunnel_token.strip():
        patch["cloudflare_tunnel_token"] = payload.tunnel_token.strip()
    if payload.custom_url.strip():
        patch["cloudflare_custom_url"] = payload.custom_url.strip()
    state.config_store.merge_partial(patch)
    state.broadcast_devices_sync()
    state.audit(request, "tunnel.start", summary=f"Uzaktan erisim tuneli baslatildi (mod={st.get('mode')})")
    return {"ok": bool(st.get("running")), "tunnel": st}


@router.post("/api/tunnel/stop")
async def api_tunnel_stop(request: Request):
    if state.tunnel_mgr is None or state.config_store is None:
        return JSONResponse({"ok": False}, status_code=503)
    state.tunnel_mgr.stop()
    state.config_store.merge_partial({"cloudflare_tunnel_enabled": False})
    state.broadcast_devices_sync()
    state.audit(request, "tunnel.stop", summary="Uzaktan erisim tuneli durduruldu")
    return {"ok": True, "tunnel": state.tunnel_mgr.status()}


@router.post("/api/firebase/upload")
async def api_firebase_upload(payload: FirebaseJsonPayload, request: Request):
    if state.firebase_bridge is None:
        return JSONResponse({"ok": False}, status_code=503)
    res = state.firebase_bridge.save_service_account_json(payload.service_account_json)
    if res.get("ok"):
        state.audit(request, "firebase.upload", target=str(res.get("project_id", "")), summary="Firebase Push anahtari kaydedildi")
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@router.post("/api/devices/rotate")
async def api_rotate_pair_code(request: Request):
    if state.device_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    state.device_mgr.rotate_pair_code()
    state.broadcast_devices_sync()
    state.audit(request, "devices.rotate_code", summary="Mobil QR eslestirme kodu yenilendi")
    return state.current_pair_info()


@router.delete("/api/devices/{dev_id}")
async def api_remove_device(dev_id: str, request: Request):
    if state.device_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    ok = state.device_mgr.remove_device(dev_id)
    state.broadcast_devices_sync()
    state.audit(request, "devices.remove", target=dev_id, summary="Eslesmis telefon kaldirildi")
    return {"ok": ok, **state.current_pair_info()}


@router.post("/api/mobile/pair")
async def api_mobile_pair(payload: MobilePairPayload, request: Request):
    if state.device_mgr is None:
        return JSONResponse({"ok": False, "error": "Servis hazir degil"}, status_code=503)
    client_ip = request.client.host if request.client else ""
    ua = request.headers.get("user-agent", "")
    dev = state.device_mgr.pair_device(payload.pair_code, payload.device_name, client_ip, ua, fcm_token=payload.fcm_token)
    if dev is None:
        return JSONResponse({"ok": False, "error": "Gecersiz veya suresi dolmus QR eslestirme kodu."}, status_code=403)
    state.broadcast_devices_sync()
    store_name = state.config_store.load().get("store_name", "Ghost Detection Pro") if state.config_store else "Ghost Detection Pro"
    if state.rbac:
        state.rbac.record_audit(dev["name"], "staff", "mobile.pair", target=dev["id"], summary="Personel telefonu eslesti")
    resp = JSONResponse({
        "ok": True,
        "device": dev,
        "store_id": get_hardware_id(),
        "feed_key": state.device_mgr.feed_key,
        "store_name": store_name,
        "lan_url": f"http://{get_local_lan_ip()}:{state.active_port}",
        "tunnel_url": state.tunnel_mgr.public_url if (state.tunnel_mgr and state.tunnel_mgr.running) else "",
    })
    resp.set_cookie(key="ghost_device", value=dev["token"], httponly=True, samesite="lax", max_age=86400 * 180, path="/")
    return resp


@router.get("/api/mobile/feed-key")
async def api_mobile_feed_key(request: Request):
    """Lets phones paired before v2.3.1 fetch the secret Firestore feed key (device token required)."""
    if state.device_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    tok = request.headers.get("X-Device-Token") or request.query_params.get("device_token") or request.cookies.get("ghost_device") or ""
    if state.device_mgr.verify_device_token(tok) is None:
        return JSONResponse({"ok": False, "error": "Yetkisiz"}, status_code=401)
    return {"ok": True, "feed_key": state.device_mgr.feed_key}


@router.post("/api/mobile/fcm-token")
async def api_mobile_fcm_token(payload: FcmTokenPayload, request: Request):
    if state.device_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    tok = request.headers.get("X-Device-Token") or request.query_params.get("device_token") or request.cookies.get("ghost_device") or ""
    ok = state.device_mgr.update_fcm_token(tok, payload.fcm_token)
    if ok:
        state.broadcast_devices_sync()
    return {"ok": ok}


@router.get("/cameras")
async def list_cameras():
    return {"cameras": state.detector.get_camera_statuses() if state.detector else []}


@router.post("/cameras/discover")
async def rediscover_cameras(request: Request):
    if state.detector is None or state.config_store is None:
        return JSONResponse({"ok": False, "error": "Detector not initialized"}, status_code=503)
    found = discover_local_cameras(max_index=8, timeout_sec=1.5)
    if not found:
        return {"ok": True, "found": [], "cameras": state.detector.get_camera_statuses()}
    cur = state.config_store.load()
    existing_sources = {s.source for s in state.detector.slots}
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
            extra_lines.append(f"Kamera {len(existing_sources) + 1} | {cam['source']}")
            existing_sources.add(cam["source"])
        changed = True
    if changed:
        cur["extra_cameras"] = "\n".join(extra_lines)
        cur["cameras_discovered"] = True
        merged = state.config_store.save(cur)
        state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
        state.audit(request, "cameras.discover", summary=f"{len(found)} yerel kamera eklendi")
    return {"ok": True, "found": found, "cameras": state.detector.get_camera_statuses()}


@router.post("/cameras/probe")
async def probe_camera_address(payload: CameraProbePayload, request: Request):
    res = probe_source(payload.source, timeout_sec=3.0)
    if not res.get("ok"):
        return {"ok": False, "error": "Goruntu gelmedi"}
    if payload.save_if_ok and state.detector is not None and state.config_store is not None:
        cur = state.config_store.load()
        src = payload.source.strip()
        cname = (payload.camera_name or "").strip()
        prim_offline = bool(state.detector.slots) and (not state.detector.slots[0].camera.connected)
        if prim_offline and (not cname or cname == state.detector.slots[0].name):
            cur["source"] = src
            if cname:
                cur["camera_name"] = cname
        else:
            lines = [ln.strip() for ln in str(cur.get("extra_cameras", "")).splitlines() if ln.strip()]
            new_name = cname or f"Kamera {len(state.detector.slots) + 1}"
            lines.append(f"{new_name} | {src}")
            cur["extra_cameras"] = "\n".join(lines)
        merged = state.config_store.save(cur)
        state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
        state.audit(request, "cameras.add", target=cname or "Kamera", summary="Yeni kamera kaynagi dogrulanip eklendi")
    return res


@router.post("/cameras/retry")
async def retry_camera(payload: CameraRetryPayload, request: Request):
    if state.detector is None:
        return {"ok": False}
    ok = state.detector.retry_camera(payload.camera_name)
    state.audit(request, "cameras.retry", target=payload.camera_name or "tumu", summary="Kamera yeniden baglanma denendi")
    return {"ok": ok, "cameras": state.detector.get_camera_statuses()}


@router.post("/cameras/remove")
async def remove_camera(payload: CameraRetryPayload, request: Request):
    if state.detector is None or state.config_store is None:
        return JSONResponse({"ok": False, "error": "Detector not initialized"}, status_code=503)
    target = (payload.camera_name or "").strip()
    if not target:
        return {"ok": False, "error": "Kamera adi gerekli"}
    cur = state.config_store.load()
    probe_cfg = state.build_detector_config(cur, alerts_dir=state.detector.config.alerts_dir)
    entries = probe_cfg.camera_entries()
    remaining = [(src, name) for src, name in entries if name != target]
    if len(remaining) == len(entries):
        return {"ok": False, "error": "Kamera bulunamadi"}
    if not remaining:
        return {"ok": False, "error": "Son kamera kaldirilamaz; once yeni bir kamera ekleyin."}
    cur["source"], cur["camera_name"] = remaining[0][0], remaining[0][1]
    cur["extra_cameras"] = "\n".join(f"{name} | {src}" for src, name in remaining[1:])
    merged = state.config_store.save(cur)
    state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
    state.audit(request, "cameras.remove", target=target, summary="Kamera kaldirildi")
    return {"ok": True, "cameras": state.detector.get_camera_statuses()}


@router.get("/config")
async def get_config():
    if state.config_store is None:
        return {}
    return ConfigStore.public_view(state.config_store.load())


@router.post("/config")
async def update_config(payload: PartialConfigPayload, request: Request):
    if state.detector is None or state.config_store is None:
        return JSONResponse({"ok": False, "error": "Detector not initialized"}, status_code=503)
    patch = {k: v for k, v in payload.model_dump(exclude_unset=True).items() if v is not None}
    merged = state.config_store.merge_partial(patch)
    new_cfg = state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir)
    ok = state.detector.update_config(new_cfg)
    safe_keys = [k for k in patch.keys() if "token" not in k and "source" not in k]
    state.audit(request, "config.update", target="settings.json", summary=f"Ayarlar guncellendi: {', '.join(safe_keys) or 'gizli alan'}")
    return {"ok": ok, "config": ConfigStore.public_view(merged), "stats": state.detector.stats}


@router.post("/config/test-email")
async def test_email(request: Request):
    """Send one test mail with the saved settings, so that a wrong password shows at once."""
    if state.config_store is None:
        return JSONResponse({"ok": False, "error": "Motor hazir degil"}, status_code=503)
    cfg = state.config_store.load()
    err = await asyncio.get_running_loop().run_in_executor(None, lambda: send_test_email(cfg))
    state.audit(request, "config.test_email", summary="Deneme e-postasi " + ("basarisiz" if err else "gonderildi"))
    return {"ok": not err, "error": err}


@router.post("/shelf")
async def set_shelf(payload: ShelfPayload, request: Request):
    if state.detector is None:
        return {"ok": False, "error": "Detector not initialized"}
    if payload.points and len(payload.points) >= 3:
        pts = [(float(p[0]), float(p[1])) for p in payload.points if len(p) >= 2]
        if payload.append:
            runs = state.detector.add_shelf_polygon(payload.camera_name, pts)
            state.audit(request, "shelf.add", target=payload.camera_name, summary=f"Raf alani eklendi ({len(pts)} nokta, toplam {runs})")
            return {"ok": True, "kind": "polygon", "runs": runs, "shelves": state.detector.shelves}
        state.detector.set_shelf_polygon(payload.camera_name, pts)
        state.audit(request, "shelf.set", target=payload.camera_name, summary=f"Raf cokgeni kaydedildi ({len(pts)} nokta)")
        return {"ok": True, "kind": "polygon", "runs": 1, "shelves": state.detector.shelves}
    if None not in (payload.x1, payload.y1, payload.x2, payload.y2):
        state.detector.set_shelf(payload.camera_name, (float(payload.x1), float(payload.y1), float(payload.x2), float(payload.y2)))
        state.audit(request, "shelf.set", target=payload.camera_name, summary="Raf dikdortgeni kaydedildi")
        return {"ok": True, "kind": "rect", "shelves": state.detector.shelves}
    return {"ok": False, "error": "x1..y2 veya en az 3 noktali points gerekli"}


@router.post("/shelf/clear")
async def clear_shelf(payload: CameraRetryPayload, request: Request):
    if state.detector is None:
        return {"ok": False, "error": "Detector not initialized"}
    name = (payload.camera_name or "").strip() or state.detector.config.camera_name
    if name in state.detector.shelves:
        state.detector.shelves.pop(name, None)
        state.detector._save_shelves()
    state.detector.stats["shelf_ready"] = bool(state.detector.shelves)
    state.audit(request, "shelf.clear", target=name, summary="Raf cizimi temizlendi")
    return {"ok": True, "shelves": state.detector.shelves}


@router.get("/shelf")
async def get_shelf():
    return {"cameras": state.detector.shelves if state.detector else {}}


@router.post("/zones")
async def set_zones(payload: ZonePayload, request: Request):
    if state.detector is None:
        return {"ok": False, "error": "Detector not initialized"}
    state.detector.zone_manager.set_zone(payload.camera_name, payload.kind, payload.polygons, append=payload.append)
    state.audit(request, "zones.set", target=payload.camera_name, summary=f"Bolge guncellendi ({payload.kind})")
    return {"ok": True, "zones": state.detector.zone_manager.zones}


@router.get("/zones")
async def get_zones():
    return {"cameras": state.detector.zone_manager.zones if state.detector else {}}


@router.post("/heatmap/reset")
async def reset_heatmap(payload: CameraRetryPayload, request: Request):
    if state.detector is None:
        return {"ok": False, "error": "Detector not initialized"}
    cam = (payload.camera_name or "").strip() or None
    state.detector.heatmap.reset(cam)
    state.audit(request, "heatmap.reset", target=cam or "tumu", summary="Isi haritasi sifirlandi")
    return {"ok": True}
