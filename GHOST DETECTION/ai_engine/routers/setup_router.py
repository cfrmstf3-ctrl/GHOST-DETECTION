"""Setup, Cameras, Zones, Remote Tunnel & Mobile Pairing Router."""

from __future__ import annotations

import asyncio
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import time
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, File, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app_storage import ConfigStore, send_test_email, send_test_telegram
from auth_rbac import DEFAULT_ADMIN_USER, read_initial_credentials
from camera_autoconnect import find_all_cameras, merge_into_config
from camera_discovery import discover_local_cameras, discover_onvif_cameras, probe_source
from gpu_twin import graphics
from license_manager import REVOKED_REFUSAL, evaluate_license_state, revocation
from safety_monitor import valid_clock_time
from server_state import state
from telegram_bot import (
    build_telegram_qr_links,
    discover_telegram_chat_id,
    get_or_create_group_invite_link,
    get_telegram_bot_username,
    make_license_pair_token,
    poll_telegram_qr_pair,
)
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


class CameraMirrorPayload(BaseModel):
    camera_name: str
    mirror: bool


class SetupActivatePayload(BaseModel):
    store_name: str = "Mağaza 1"
    sector: str = "market"
    license_key: str = ""
    performance_profile: Optional[str] = None


class SetupAdminPasswordPayload(BaseModel):
    new_password: str
    staff_password: str = ""


class CameraScanPayload(BaseModel):
    username: str = ""
    password: str = ""
    max_channels: int = 16
    connect: bool = False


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
    firebase_uid: str = ""


class FcmTokenPayload(BaseModel):
    fcm_token: str = ""
    firebase_uid: str = ""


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
    panel_login: Optional[bool] = None
    graphics_boost: Optional[bool] = None
    kvkk_blur_faces: Optional[bool] = None
    tamper_alert_enabled: Optional[bool] = None
    auto_low_light: Optional[bool] = None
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
    clip_ai_enabled: Optional[bool] = None
    vlm_check_enabled: Optional[bool] = None
    vlm_consent: Optional[Literal["yes", "no"]] = None
    daily_summary_enabled: Optional[bool] = None
    camera_offline_alert_minutes: Optional[int] = None
    extra_cameras: Optional[str] = None
    cluster_node_index: Optional[int] = None
    cluster_node_total: Optional[int] = None
    telegram_bot_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None
    telegram_staff_chat_ids: Optional[str] = None
    notify_suspects: Optional[bool] = None
    telegram_video: Optional[bool] = None
    staff_uniform_enabled: Optional[bool] = None
    staff_uniform_color: Optional[str] = None
    basket_filter_enabled: Optional[bool] = None
    basket_color: Optional[str] = None
    avg_item_value_tl: Optional[float] = None
    notify_from: Optional[str] = None
    notify_until: Optional[str] = None
    email_sender: Optional[str] = None
    email_password: Optional[str] = None
    email_receiver: Optional[str] = None
    smtp_server: Optional[str] = None
    smtp_port: Optional[int] = None
    loiter_seconds: Optional[float] = None
    loitering_seconds: Optional[float] = None
    fire_alert_enabled: Optional[bool] = None
    after_hours_alert_enabled: Optional[bool] = None
    opening_time: Optional[str] = None
    closing_time: Optional[str] = None
    performance_profile: Optional[str] = None
    focus_zoom_enabled: Optional[bool] = None
    overlay_style: Optional[Literal["sade", "detayli"]] = None
    fall_detection_enabled: Optional[bool] = None
    heatmap_enabled: Optional[bool] = None
    retention_hours: Optional[int] = None
    confirmed_retention_days: Optional[int] = None
    hub_evidence_backup: Optional[bool] = None
    heartbeat_url: Optional[str] = None
    heartbeat_token: Optional[str] = None
    update_manifest_url: Optional[str] = None
    clip_pre_seconds: Optional[int] = None
    clip_post_seconds: Optional[int] = None
    ad_feed_url: Optional[str] = None
    ad_iframe_url: Optional[str] = None
    ad_telegram_footer: Optional[str] = None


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
        "license": evaluate_license_state(state.config_store.load()) if state.config_store else {},
        "setup_password_pending": state.admin_password_pending(),
    }


@router.post("/api/setup/activate")
async def setup_activate(payload: SetupActivatePayload, request: Request):
    if state.config_store is None:
        return JSONResponse({"ok": False, "error": "Config store hazir degil"}, status_code=503)
    hwid = get_hardware_id()
    if state.license_ledger and state.license_ledger.is_revoked(payload.license_key):
        return JSONResponse({"ok": False, "error": "Bu lisans anahtarı iptal edilmiştir."}, status_code=403)
    lic = validate_license_key(payload.license_key, hwid)
    if not lic.get("ok"):
        return JSONResponse(lic, status_code=400)
    current = state.config_store.load()
    if revocation(current, str(lic.get("license_id") or "")) == "closed":
        return JSONResponse({"ok": False, "error": REVOKED_REFUSAL}, status_code=403)
    if not lic.get("signed"):
        # Trial: the 14 days run from the FIRST trial activation; re-entering TRIAL never resets it.
        started = str(current.get("trial_started_ymd") or "") or datetime.now(timezone.utc).strftime("%Y%m%d")
        exp = datetime.strptime(started, "%Y%m%d") + timedelta(days=14)
        lic["expires_ymd"] = exp.strftime("%Y%m%d")
        if exp.date() < datetime.now(timezone.utc).date():
            return JSONResponse({"ok": False, "error": "Deneme süresi bu bilgisayarda daha önce kullanılmış ve sona ermiş. Lütfen lisans anahtarı girin."}, status_code=400)
    sec_key = payload.sector if payload.sector in SECTOR_PRESETS else "market"
    sec = SECTOR_PRESETS[sec_key]
    patch: Dict[str, Any] = {
        "store_name": (payload.store_name or "Mağaza 1").strip()[:64],
        "sector": sec_key,
        "sensitivity": sec["sensitivity"],
        "cooldown_seconds": sec["cooldown_seconds"],
        "license_edition": lic["edition"],
        "license_key": "".join(str(payload.license_key or "").split()).upper() if lic.get("signed") else "",
        "license_key_masked": lic["key_masked"],
        "license_id": str(lic.get("license_id") or ""),
        "license_tier": lic.get("tier", ""),
        "license_max_cameras": int(lic.get("max_cameras") or 0),
        "license_expires_ymd": str(lic.get("expires_ymd") or ""),
    }
    if not lic.get("signed"):
        patch["trial_started_ymd"] = str(current.get("trial_started_ymd") or "") or time.strftime("%Y%m%d", time.gmtime())
    if payload.performance_profile:
        patch["performance_profile"] = payload.performance_profile
    elif state.hw_profile_cache:
        patch["performance_profile"] = state.hw_profile_cache.get("recommended_profile", "balanced")
    merged = state.config_store.merge_partial(patch)
    if state.detector is not None:
        state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
        state.apply_license_state()
    state.audit(request, "setup.activate", target=patch["store_name"], summary=f"Lisans aktive edildi: {lic['edition']}")
    return {"ok": True, "license": lic, "config": ConfigStore.public_view(merged)}


@router.get("/api/license/status")
async def api_license_status():
    cfg = state.config_store.load() if state.config_store else {}
    return {"ok": True, **evaluate_license_state(cfg)}


@router.post("/api/setup/admin-password")
async def setup_admin_password(payload: SetupAdminPasswordPayload, request: Request):
    """Wizard step: the owner chooses the admin (and optionally staff) password on this PC.

    Only allowed locally and only while the generated first-run admin password is still
    pending, so it can never be used to take over an already configured installation.
    """
    if not state.is_local_request(request) or state.rbac is None:
        return JSONResponse({"ok": False, "error": "Yalnızca mağaza bilgisayarından yapılabilir."}, status_code=403)
    creds = read_initial_credentials(state.rbac.config_dir) or {}
    if DEFAULT_ADMIN_USER not in creds:
        return JSONResponse({"ok": False, "error": "Yönetici şifresi zaten belirlenmiş. Yönetici panelinden değiştirebilirsiniz."}, status_code=409)
    res = state.rbac.change_password(DEFAULT_ADMIN_USER, creds[DEFAULT_ADMIN_USER], payload.new_password)
    if not res.get("ok"):
        return JSONResponse(res, status_code=400)
    staff_pw = (payload.staff_password or "").strip()
    if staff_pw and "personel" in creds:
        st = state.rbac.change_password("personel", creds["personel"], staff_pw)
        if not st.get("ok"):
            return JSONResponse({"ok": False, "error": f"Yönetici şifresi kaydedildi; personel şifresi: {st.get('error')}"}, status_code=400)
    return {"ok": True, "staff_password_set": bool(staff_pw)}


@router.post("/api/setup/complete")
async def setup_complete(request: Request):
    if state.config_store is None:
        return JSONResponse({"ok": False}, status_code=503)
    if not state.config_store.load().get("vlm_consent"):
        return JSONResponse(
            {"ok": False, "code": "vlm_consent", "error": "Önce ikinci kontrol sorusunu yanıtlayın: internetteki yapay zekâ kullanılsın mı?"},
            status_code=400,
        )
    merged = state.config_store.merge_partial({"setup_completed": True, "first_run_done": True})
    state.audit(request, "setup.complete", summary="Kurulum sihirbazi tamamlandi")
    tunnel_started = state.maybe_start_tunnel() if not os.environ.get("GHOST_NO_AUTOSTART") == "1" else False
    return {"ok": True, "tunnel_started": tunnel_started, "config": ConfigStore.public_view(merged)}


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
    """Upload a video for the Test Lab only.

    Important: uploaded files are NEVER added to live camera configuration.
    Mixing test videos into live camera slots caused stale/looping "live" playback.
    """
    if state.video_lab is None:
        return JSONResponse({"ok": False, "error": "Depolama hazir degil"}, status_code=503)
    orig = Path(file.filename or "video.mp4").name
    raw = await file.read()
    if not raw:
        return JSONResponse({"ok": False, "error": "Video dosyasi bos."}, status_code=400)
    # Guardrail: avoid huge accidental uploads on weak PCs.
    if len(raw) > 1024 * 1024 * 1024:
        return JSONResponse({"ok": False, "error": "Video cok buyuk (maks. 1 GB)."}, status_code=413)
    dst = state.video_lab.save_upload(raw, orig)
    label = (camera_name or "").strip() or Path(orig).stem[:40] or "Test Videosu"
    state.audit(request, "video_lab.upload", target=label, summary=f"Test videosu yuklendi (canliya eklenmedi): {orig}")
    return {
        "ok": True,
        "filename": orig,
        "stored_path": str(dst.resolve()),
        "camera_name": label,
        "live_added": False,
        "message": "Video yalnizca Test Laboratuvari icin kaydedildi. Canli kameralar degistirilmedi.",
    }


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
    if state.admin_password_pending():
        return JSONResponse({"ok": False, "error": "Önce yönetici şifrenizi belirleyin (Yönetim sayfası)."}, status_code=400)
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
    removed = state.device_mgr.get_device(dev_id)
    ok = state.device_mgr.remove_device(dev_id)
    if ok and removed and removed.get("firebase_uid") and state.firebase_bridge is not None:
        state.firebase_bridge.set_member_async(get_hardware_id(), removed["firebase_uid"], dev_id, present=False)
    state.broadcast_devices_sync()
    state.audit(request, "devices.remove", target=dev_id, summary="Eslesmis telefon kaldirildi")
    return {"ok": ok, **state.current_pair_info()}


@router.post("/api/mobile/pair")
async def api_mobile_pair(payload: MobilePairPayload, request: Request):
    if state.device_mgr is None:
        return JSONResponse({"ok": False, "error": "Servis hazir degil"}, status_code=503)
    client_ip = state.client_ip(request)
    ua = request.headers.get("user-agent", "")
    dev = state.device_mgr.pair_device(
        payload.pair_code, payload.device_name, client_ip, ua, fcm_token=payload.fcm_token, firebase_uid=payload.firebase_uid
    )
    if dev is None:
        return JSONResponse({"ok": False, "error": "Geçersiz veya süresi dolmuş QR eşleştirme kodu."}, status_code=403)
    if state.firebase_bridge is not None and dev.get("firebase_uid"):
        state.firebase_bridge.set_member_async(get_hardware_id(), dev["firebase_uid"], dev["id"], present=True)
    state.broadcast_devices_sync()
    store_name = state.config_store.load().get("store_name", "Ghost Detection Pro") if state.config_store else "Ghost Detection Pro"
    if state.rbac:
        state.rbac.record_audit(dev["name"], "staff", "mobile.pair", target=dev["id"], summary="Personel telefonu eslesti")
    resp = JSONResponse({
        "ok": True,
        "device": dev,
        "store_id": get_hardware_id(),
        "store_name": store_name,
        "lan_url": f"http://{get_local_lan_ip()}:{state.active_port}",
        "tunnel_url": state.tunnel_mgr.public_url if (state.tunnel_mgr and state.tunnel_mgr.running) else "",
    })
    resp.set_cookie(key="ghost_device", value=dev["token"], httponly=True, samesite="lax", max_age=86400 * 180, path="/")
    return resp


@router.post("/api/mobile/fcm-token")
async def api_mobile_fcm_token(payload: FcmTokenPayload, request: Request):
    if state.device_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    tok = request.headers.get("X-Device-Token") or request.cookies.get("ghost_device") or ""
    dev = state.device_mgr.update_fcm_token(tok, payload.fcm_token, firebase_uid=payload.firebase_uid)
    if dev is not None:
        state.broadcast_devices_sync()
        if state.firebase_bridge is not None and payload.firebase_uid:
            state.firebase_bridge.set_member_async(get_hardware_id(), payload.firebase_uid, dev["id"], present=True)
    return {"ok": dev is not None}


@router.get("/api/setup/initial-credentials")
async def api_initial_credentials(request: Request):
    """One-time generated first-run passwords; shown only on this PC's own screen."""
    if not state.is_local_request(request) or state.rbac is None:
        return JSONResponse({"ok": False, "error": "Yalnızca mağaza bilgisayarından görüntülenebilir."}, status_code=403)
    creds = read_initial_credentials(state.rbac.config_dir) or {}
    return {"ok": True, "credentials": creds}


@router.post("/api/mobile/ticket")
async def api_mobile_media_ticket(request: Request):
    """Short-lived (10 min) device-scoped ticket for <video>/<img>/WebSocket URLs."""
    if state.device_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    tok = request.headers.get("X-Device-Token") or request.cookies.get("ghost_device") or ""
    res = state.device_mgr.issue_media_ticket(tok)
    if res is None:
        return JSONResponse({"ok": False, "error": "Cihaz eşleşmesi geçersiz."}, status_code=401)
    return {"ok": True, **res}


@router.get("/cameras")
async def list_cameras():
    return {"cameras": state.detector.get_camera_statuses() if state.detector else []}


@router.post("/cameras/discover")
async def rediscover_cameras(request: Request):
    if state.detector is None or state.config_store is None:
        return JSONResponse({"ok": False, "error": "Detector not initialized"}, status_code=503)
    found = await asyncio.get_running_loop().run_in_executor(None, lambda: discover_local_cameras(max_index=10, timeout_sec=1.2))
    if not found:
        return {"ok": True, "found": [], "cameras": state.detector.get_camera_statuses()}
    cur = state.config_store.load()
    existing_sources = {s.source for s in state.detector.slots}
    extra_lines = [ln.strip() for ln in str(cur.get("extra_cameras", "")).splitlines() if ln.strip()]
    changed = False
    for cam in found:
        src = str(cam.get("source", "")).strip()
        if not src or src in existing_sources:
            continue
        name = str(cam.get("name") or f"Kamera {len(existing_sources) + 1}").strip()
        if not existing_sources:
            cur["source"] = src
            cur["camera_name"] = name
            existing_sources.add(src)
        else:
            extra_lines.append(f"{name} | {src}")
            existing_sources.add(src)
        changed = True
    if changed:
        cur["extra_cameras"] = "\n".join(extra_lines)
        cur["cameras_discovered"] = True
        merged = state.config_store.save(cur)
        state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
        state.audit(request, "cameras.discover", summary=f"{len(found)} yerel kamera eklendi")
    return {"ok": True, "found": found, "cameras": state.detector.get_camera_statuses()}


def _prefer_main_stream() -> bool:
    """Full-resolution main stream unless this PC runs the eco (low-end) profile."""
    cfg = state.config_store.load() if state.config_store else {}
    prof = str(cfg.get("performance_profile") or (state.hw_profile_cache or {}).get("recommended_profile") or "balanced")
    return prof != "eco"


@router.post("/cameras/scan")
async def scan_all_cameras(payload: CameraScanPayload, request: Request):
    """Find every USB + network camera/NVR channel; optionally connect all of them at once."""
    if state.detector is None or state.config_store is None:
        return JSONResponse({"ok": False, "error": "Motor hazır değil"}, status_code=503)
    loop = asyncio.get_running_loop()
    res = await loop.run_in_executor(
        None,
        lambda: find_all_cameras(
            payload.username, payload.password, max_channels=payload.max_channels, prefer_main=_prefer_main_stream()
        ),
    )
    added = 0
    if payload.connect and res["cameras"]:
        cfg, added = merge_into_config(state.config_store.load(), res["cameras"])
        merged = state.config_store.save(cfg)
        state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
        state.audit(request, "cameras.scan_connect", summary=f"{added} kamera bağlandı (bulunan={len(res['cameras'])})")
    return {
        "ok": True,
        "found": res["cameras"],
        "unreachable": res["unreachable"],
        "network_device_count": len(res["network_devices"]),
        "added": added,
        "license": evaluate_license_state(state.config_store.load()),
        "cameras": state.detector.get_camera_statuses(),
    }


@router.post("/cameras/auto-connect")
async def auto_connect_cameras(request: Request):
    """Backwards-compatible: scan without credentials and connect everything reachable."""
    return await scan_all_cameras(CameraScanPayload(connect=True), request)


@router.post("/cameras/probe")
async def probe_camera_address(payload: CameraProbePayload, request: Request):
    res = await asyncio.get_running_loop().run_in_executor(None, lambda: probe_source(payload.source, timeout_sec=3.0))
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


@router.post("/cameras/mirror")
async def mirror_camera(payload: CameraMirrorPayload, request: Request):
    """Show one camera flipped left-right (selfie view). Drawn zones are flipped with it."""
    if state.detector is None or state.config_store is None:
        return JSONResponse({"ok": False, "error": "Detector not initialized"}, status_code=503)
    name = payload.camera_name.strip()
    if name not in state.detector.get_camera_names():
        return JSONResponse({"ok": False, "error": "Kamera bulunamadi"}, status_code=404)
    names = state.detector.config.mirror_names()
    if payload.mirror != (name in names):
        names ^= {name}
        merged = state.config_store.merge_partial({"mirror_cameras": "\n".join(sorted(names))})
        state.detector.mirror_zones(name)
        state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
        state.audit(request, "cameras.mirror", target=name, summary="Goruntu aynalama " + ("acildi" if payload.mirror else "kapatildi"))
    return {"ok": True, "mirror": payload.mirror}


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


def _note_vlm_choice(patch: Dict[str, Any], request: Request) -> None:
    """The shop's answer whether an AI on the internet may look at pictures of alerts: the switch, who said it and when."""
    if "vlm_consent" in patch:
        patch["vlm_check_enabled"] = patch["vlm_consent"] == "yes"
    elif "vlm_check_enabled" in patch:
        patch["vlm_consent"] = "yes" if patch["vlm_check_enabled"] else "no"
    else:
        return
    patch["vlm_consent_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    patch["vlm_consent_by"] = state.actor_info(request)[0]
    said = "izin verildi" if patch["vlm_check_enabled"] else "izin verilmedi"
    state.audit(request, "privacy.second_check", target="vlm_check_enabled", summary=f"Internetteki ikinci kontrol: {said}")


@router.post("/config")
async def update_config(payload: PartialConfigPayload, request: Request):
    if state.detector is None or state.config_store is None:
        return JSONResponse({"ok": False, "error": "Detector not initialized"}, status_code=503)
    patch = {k: v for k, v in payload.model_dump(exclude_unset=True).items() if v is not None}
    for tkey in ("opening_time", "closing_time"):
        if tkey in patch and not valid_clock_time(str(patch[tkey])):
            return JSONResponse({"ok": False, "error": f"Geçersiz saat biçimi ({tkey}): SS:DD olmalıdır."}, status_code=400)
    if patch.get("panel_login") and state.admin_password_pending():
        return JSONResponse({"ok": False, "error": "Önce yönetici şifrenizi belirleyin (Yönetim sayfası)."}, status_code=400)
    _note_vlm_choice(patch, request)
    merged = state.config_store.merge_partial(patch)
    new_cfg = state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir)
    graphics.allow(bool(merged.get("graphics_boost", True)))
    ok = state.detector.update_config(new_cfg)
    safe_keys = [k for k in patch.keys() if "token" not in k and "source" not in k and "password" not in k]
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


class TelegramSavePayload(BaseModel):
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    kvkk_blur_faces: Optional[bool] = None


class TelegramDiscoverPayload(BaseModel):
    telegram_bot_token: str = ""


class TelegramMutePayload(BaseModel):
    minutes: int = 30


class TelegramQrPairStartPayload(BaseModel):
    telegram_bot_token: str = ""
    rotate: bool = False


class TelegramQrPairPollPayload(BaseModel):
    telegram_bot_token: str = ""


class TelegramGroupInvitePayload(BaseModel):
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    manual_invite_url: str = ""


@router.post("/api/telegram/qr-pair/start")
async def api_telegram_qr_pair_start(payload: TelegramQrPairStartPayload, request: Request):
    """Prepare a per-license isolated Telegram QR deep-link (store group with invite admin + private DM)."""
    if state.config_store is None:
        return JSONResponse({"ok": False, "error": "Motor hazir degil"}, status_code=503)
    if state.telegram_bot is not None and hasattr(state.telegram_bot, "pause_polling"):
        state.telegram_bot.pause_polling(18.0)
    cur = state.config_store.load()
    tok = (
        payload.telegram_bot_token.strip()
        or str(cur.get("telegram_bot_token") or "").strip()
        or os.environ.get("GHOST_DEFAULT_TELEGRAM_BOT_TOKEN", "").strip()
    )
    lic_info = evaluate_license_state(cur)
    lic_id = str(lic_info.get("license_id") or "").strip().upper()
    hwid = str(cur.get("hwid") or "").strip().upper()
    pair_tok = str(cur.get("telegram_pair_token") or "").strip().upper()
    patch: Dict[str, Any] = {}
    if payload.rotate or not pair_tok:
        pair_tok = make_license_pair_token(lic_id, hwid)
        patch["telegram_pair_token"] = pair_tok
    if payload.telegram_bot_token.strip() and payload.telegram_bot_token.strip() != str(cur.get("telegram_bot_token") or "").strip():
        patch["telegram_bot_token"] = payload.telegram_bot_token.strip()
    if patch:
        cur = state.config_store.merge_partial(patch)
    if not tok:
        return {
            "ok": False,
            "needs_token": True,
            "pair_token": pair_tok,
            "license_id": lic_id,
            "error": "Önce BotFather'dan aldığınız Telegram Bot Token'ı girin; QR kodu anında oluşacak.",
        }
    info = await asyncio.get_running_loop().run_in_executor(None, lambda: get_telegram_bot_username(tok))
    if not info.get("ok"):
        return {
            "ok": False,
            "pair_token": pair_tok,
            "license_id": lic_id,
            "error": info.get("error") or "Bot doğrulanamadı.",
        }
    links = build_telegram_qr_links(str(info["bot_username"]), pair_tok)
    cid_cur = str(cur.get("telegram_chat_id") or "").strip()
    state.audit(request, "telegram.qr_start", summary=f"Lisansa ozel Telegram QR hazirlandi (@{info['bot_username']})")
    return {
        "ok": True,
        "bot_username": info["bot_username"],
        "pair_token": pair_tok,
        "license_id": lic_id,
        "private_url": links["private_url"],
        "group_url": links["group_url"],
        "group_admin_url": links["group_admin_url"],
        "configured": bool(cid_cur),
        "chat_id": cid_cur,
        "chat_title": str(cur.get("telegram_chat_title") or ""),
        "is_group": cid_cur.startswith("-"),
        "invite_link": str(cur.get("telegram_group_invite_url") or ""),
    }


@router.post("/api/telegram/qr-pair/poll")
async def api_telegram_qr_pair_poll(payload: TelegramQrPairPollPayload, request: Request):
    """Poll Telegram for THIS license's unique QR token and auto-bind its isolated store group + staff invite QR."""
    if state.config_store is None:
        return JSONResponse({"ok": False, "error": "Motor hazir degil"}, status_code=503)
    if state.telegram_bot is not None and hasattr(state.telegram_bot, "pause_polling"):
        state.telegram_bot.pause_polling(10.0)
    cur = state.config_store.load()
    tok = (
        payload.telegram_bot_token.strip()
        or str(cur.get("telegram_bot_token") or "").strip()
        or os.environ.get("GHOST_DEFAULT_TELEGRAM_BOT_TOKEN", "").strip()
    )
    pair_tok = str(cur.get("telegram_pair_token") or "").strip().upper()
    if not tok or not pair_tok:
        return {"ok": False, "paired": False, "error": "Önce QR kodunu oluşturun."}
    lic_info = evaluate_license_state(cur)
    lic_id = str(lic_info.get("license_id") or "").strip().upper()
    store_name = str(cur.get("store_name") or "Mağaza 1").strip()
    res = await asyncio.get_running_loop().run_in_executor(
        None,
        lambda: poll_telegram_qr_pair(tok, pair_tok, store_name=store_name, license_id=lic_id),
    )
    if res.get("paired") and res.get("chat_id"):
        cid_new = str(res["chat_id"]).strip()
        is_grp = cid_new.startswith("-") or str(res.get("chat_type") or "") in ("group", "supergroup")
        invite_link = ""
        invite_hint = ""
        if is_grp:
            inv_res = await asyncio.get_running_loop().run_in_executor(
                None,
                lambda: get_or_create_group_invite_link(tok, cid_new, store_name=store_name),
            )
            if inv_res.get("ok") and inv_res.get("invite_link"):
                invite_link = str(inv_res["invite_link"])
            else:
                invite_hint = str(inv_res.get("error") or "")
        patch_pair: Dict[str, Any] = {
            "telegram_bot_token": tok,
            "telegram_chat_id": cid_new,
            "telegram_chat_title": str(res.get("chat_title") or ""),
        }
        if invite_link:
            patch_pair["telegram_group_invite_url"] = invite_link
        elif not is_grp:
            patch_pair["telegram_group_invite_url"] = ""
        merged = state.config_store.merge_partial(patch_pair)
        if state.detector is not None:
            state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
        if state.telegram_bot is not None and os.environ.get("GHOST_NO_AUTOSTART") != "1":
            state.telegram_bot.start()
        state.audit(request, "telegram.qr_paired", summary=f"Telegram QR ile baglandi: {res.get('chat_title') or cid_new}")
        return {
            "ok": True,
            "paired": True,
            "chat_id": cid_new,
            "chat_title": str(res.get("chat_title") or ""),
            "chat_type": str(res.get("chat_type") or ("group" if is_grp else "private")),
            "is_group": is_grp,
            "invite_link": invite_link,
            "invite_hint": invite_hint,
        }
    return {
        "ok": bool(res.get("ok", True)),
        "paired": False,
        "error": str(res.get("error") or ""),
    }


@router.post("/api/telegram/group-invite")
async def api_telegram_group_invite(payload: TelegramGroupInvitePayload, request: Request):
    """Fetch, generate, or save the store's single Telegram group invite link for unlimited staff QR onboarding."""
    if state.config_store is None:
        return JSONResponse({"ok": False, "error": "Motor hazir degil"}, status_code=503)
    cur = state.config_store.load()
    manual = payload.manual_invite_url.strip()
    if manual:
        if not manual.startswith(("https://t.me/", "http://t.me/")):
            return JSONResponse(
                {"ok": False, "error": "Geçerli bir Telegram grup davet linki girin (https://t.me/+... ile başlamalı)."},
                status_code=400,
            )
        manual_clean = manual.replace("http://", "https://", 1)
        state.config_store.merge_partial({"telegram_group_invite_url": manual_clean})
        state.audit(request, "telegram.group_invite_manual", summary="Personel grup davet QR linki kaydedildi")
        return {
            "ok": True,
            "invite_link": manual_clean,
            "chat_id": str(cur.get("telegram_chat_id") or ""),
            "chat_title": str(cur.get("telegram_chat_title") or ""),
            "source": "manual",
        }

    tok = (
        payload.telegram_bot_token.strip()
        or str(cur.get("telegram_bot_token") or "").strip()
        or os.environ.get("GHOST_DEFAULT_TELEGRAM_BOT_TOKEN", "").strip()
    )
    cid = payload.telegram_chat_id.strip() or str(cur.get("telegram_chat_id") or "").strip()
    store_name = str(cur.get("store_name") or "Mağaza 1").strip()
    res = await asyncio.get_running_loop().run_in_executor(
        None,
        lambda: get_or_create_group_invite_link(tok, cid, store_name=store_name),
    )
    if res.get("ok") and res.get("invite_link"):
        patch_inv: Dict[str, Any] = {"telegram_group_invite_url": str(res["invite_link"])}
        if res.get("chat_title"):
            patch_inv["telegram_chat_title"] = str(res["chat_title"])
        state.config_store.merge_partial(patch_inv)
        state.audit(request, "telegram.group_invite_auto", summary=f"Personel grup davet QR uretildi ({cid})")
        return {
            "ok": True,
            "invite_link": str(res["invite_link"]),
            "chat_id": cid,
            "chat_title": str(res.get("chat_title") or cur.get("telegram_chat_title") or ""),
            "source": str(res.get("source") or "telegram"),
        }
    return {
        "ok": False,
        "invite_link": str(cur.get("telegram_group_invite_url") or ""),
        "chat_id": cid,
        "chat_title": str(cur.get("telegram_chat_title") or ""),
        "needs_admin": bool(res.get("needs_admin")),
        "is_private": bool(res.get("is_private")),
        "error": str(res.get("error") or "Grup davet linki oluşturulamadı."),
    }


@router.post("/api/telegram/discover-chat")
async def api_telegram_discover_chat(payload: TelegramDiscoverPayload):
    """Auto-discover Telegram Chat ID from recent /start or group messages."""
    tok = payload.telegram_bot_token.strip()
    if not tok and state.config_store is not None:
        tok = str(state.config_store.load().get("telegram_bot_token") or "").strip()
    res = await asyncio.get_running_loop().run_in_executor(None, lambda: discover_telegram_chat_id(tok))
    return res


@router.get("/api/telegram/status")
async def api_telegram_status():
    if state.telegram_bot is not None:
        return {"ok": True, **state.telegram_bot.status()}
    cfg = state.config_store.load() if state.config_store else {}
    tok = str(cfg.get("telegram_bot_token") or "").strip()
    cid = str(cfg.get("telegram_chat_id") or "").strip()
    return {
        "ok": True,
        "configured": bool(tok and cid),
        "running": False,
        "muted": False,
        "mute_remaining_sec": 0,
        "kvkk_blur_faces": bool(cfg.get("kvkk_blur_faces", True)),
        "chat_id": cid,
        "chat_title": str(cfg.get("telegram_chat_title") or ""),
        "is_group": cid.startswith("-"),
        "invite_link": str(cfg.get("telegram_group_invite_url") or ""),
    }


@router.post("/api/telegram/mute")
async def api_telegram_mute(payload: TelegramMutePayload, request: Request):
    mins = max(0, min(480, int(payload.minutes)))
    until = 0.0
    if state.telegram_bot is not None:
        until = state.telegram_bot.set_mute_minutes(mins)
    elif state.detector is not None and hasattr(state.detector, "set_telegram_muted_until"):
        until = (time.time() + mins * 60.0) if mins > 0 else 0.0
        state.detector.set_telegram_muted_until(until)
    state.audit(request, "telegram.mute", summary=f"Telegram bildirim susturma: {mins} dk")
    return {"ok": True, "muted": mins > 0, "minutes": mins, "muted_until": until}


@router.post("/api/telegram/save")
async def api_telegram_save(payload: TelegramSavePayload, request: Request):
    if state.config_store is None:
        return JSONResponse({"ok": False, "error": "Motor hazir degil"}, status_code=503)
    cur = state.config_store.load()
    tok = payload.telegram_bot_token.strip() or str(cur.get("telegram_bot_token") or "").strip()
    patch: Dict[str, Any] = {
        "telegram_bot_token": tok,
        "telegram_chat_id": payload.telegram_chat_id.strip(),
    }
    if payload.kvkk_blur_faces is not None:
        patch["kvkk_blur_faces"] = bool(payload.kvkk_blur_faces)
    merged = state.config_store.merge_partial(patch)
    if state.detector is not None:
        state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
    if state.telegram_bot is not None and tok and patch["telegram_chat_id"] and not os.environ.get("GHOST_NO_AUTOSTART") == "1":
        state.telegram_bot.start()
    state.audit(request, "telegram.save", summary="Telegram bildirim ayarlari kaydedildi")
    return {"ok": True, "config": ConfigStore.public_view(merged)}


@router.post("/config/test-telegram")
@router.post("/api/telegram/test")
async def test_telegram(request: Request):
    """Send one test Telegram message with the saved bot token & chat ID."""
    if state.config_store is None:
        return JSONResponse({"ok": False, "error": "Motor hazir degil"}, status_code=503)
    cfg = state.config_store.load()
    err = await asyncio.get_running_loop().run_in_executor(None, lambda: send_test_telegram(cfg))
    state.audit(request, "config.test_telegram", summary="Deneme Telegram bildirimi " + ("basarisiz" if err else "gonderildi"))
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


class OnvifDiscoverPayload(BaseModel):
    username: str = ""
    password: str = ""
    timeout_sec: float = 2.5


@router.post("/api/cameras/discover-onvif")
async def api_discover_onvif(payload: OnvifDiscoverPayload):
    cams = await asyncio.to_thread(
        discover_onvif_cameras,
        payload.username.strip(),
        payload.password,
        float(payload.timeout_sec or 2.5),
    )
    return {"ok": True, "count": len(cams), "cameras": cams}


# ---------------------------------------------------------------------------
# Firebase Web SDK Config (`ghost-detection-2413b`), Google Sign-In & Ad Config
# ---------------------------------------------------------------------------
_FIREBASE_WEB_CONFIG: Dict[str, str] = {
    "apiKey": "AIzaSyAAd1m1ZbMaOfKq1jaYres4Nk0qSVXkwnw",
    "authDomain": "ghost-detection-2413b.firebaseapp.com",
    "projectId": "ghost-detection-2413b",
    "storageBucket": "ghost-detection-2413b.firebasestorage.app",
    "messagingSenderId": "163181667243",
    "appId": "1:163181667243:web:1748b4ef2f748dfe4328ee",
}


class GoogleProfilePayload(BaseModel):
    uid: str = ""
    email: str = ""
    display_name: str = ""


@router.get("/api/firebase/web-config")
async def api_firebase_web_config():
    """Return Firebase Web SDK config (`ghost-detection-2413b`), Google account status & ad settings.

    Every store sees the advertisement bar, whatever its licence."""
    cfg = state.config_store.load() if state.config_store else {}
    return {
        "ok": True,
        "firebase": dict(_FIREBASE_WEB_CONFIG),
        "google_auth_enabled": True,
        "google_account": {
            "uid": str(cfg.get("google_account_uid", "") or ""),
            "email": str(cfg.get("google_account_email", "") or ""),
            "display_name": str(cfg.get("google_account_name", "") or ""),
        },
        "ads": {
            "enabled": True,
            "ad_feed_url": str(cfg.get("ad_feed_url", "") or ""),
            "ad_iframe_url": str(cfg.get("ad_iframe_url", "") or ""),
        },
    }


@router.post("/api/auth/google-profile")
async def api_save_google_profile(payload: GoogleProfilePayload, request: Request):
    """Persist linked Google Sign-In profile metadata on the local store PC."""
    if state.config_store is None:
        return JSONResponse({"ok": False}, status_code=503)
    patch = {
        "google_account_uid": payload.uid.strip()[:128],
        "google_account_email": payload.email.strip()[:128],
        "google_account_name": payload.display_name.strip()[:128],
    }
    state.config_store.merge_partial(patch)
    state.audit(
        request,
        "auth.google_signin",
        target=patch["google_account_email"] or patch["google_account_uid"],
        summary=f"Google ile giris yapildi: {patch['google_account_email'] or patch['google_account_name']}",
    )
    return {"ok": True, "google_account": patch}


@router.post("/api/auth/google-logout")
async def api_clear_google_profile(request: Request):
    if state.config_store is None:
        return JSONResponse({"ok": False}, status_code=503)
    state.config_store.merge_partial({
        "google_account_uid": "",
        "google_account_email": "",
        "google_account_name": "",
    })
    state.audit(request, "auth.google_signout", summary="Google oturumu kapatildi")
    return {"ok": True}


class StaffUniformPayload(BaseModel):
    enabled: Optional[bool] = None
    preset_color: Optional[str] = None
    clear_enrolled: bool = False


@router.get("/api/pilot/staff-uniforms")
async def api_get_staff_uniforms():
    det = state.detector
    sf = getattr(det, "staff_filter", None) if det is not None else None
    if sf is None:
        return {"ok": False, "enabled": False, "preset_color": "", "enrolled_count": 0}
    return {"ok": True, **sf.status()}


@router.post("/api/pilot/staff-uniforms")
async def api_set_staff_uniforms(payload: StaffUniformPayload, request: Request):
    det = state.detector
    sf = getattr(det, "staff_filter", None) if det is not None else None
    if sf is None:
        return JSONResponse({"ok": False, "error": "Motor hazir degil"}, status_code=503)
    res = sf.configure(
        enabled=payload.enabled,
        preset_color=payload.preset_color,
        clear_enrolled=bool(payload.clear_enrolled),
    )
    if state.config_store is not None:
        state.config_store.merge_partial({
            "staff_uniform_enabled": res["enabled"],
            "staff_uniform_color": res["preset_color"],
        })
    state.audit(request, "pilot.staff_uniform", summary=f"Personel uniforma filtresi: enabled={res['enabled']} color={res['preset_color']}")
    return {"ok": True, **res}


@router.post("/api/pilot/staff-uniforms/enroll-alert/{alert_id}")
async def api_enroll_staff_from_alert(alert_id: str, request: Request):
    """1-click 'Bu kişi personel': learns torso uniform HSV histogram (KVKK-safe) & marks alert false_alarm."""
    import cv2

    det = state.detector
    sf = getattr(det, "staff_filter", None) if det is not None else None
    if det is None or sf is None:
        return JSONResponse({"ok": False, "error": "Motor hazir degil"}, status_code=503)
    al = next((a for a in det.alerts_history if str(a.get("id", "")) == str(alert_id)), None)
    if al is None:
        return JSONResponse({"ok": False, "error": "Olay bulunamadi"}, status_code=404)
    img_p = Path(str(al.get("suspect_image_path") or ""))
    if not img_p.is_file():
        return JSONResponse({"ok": False, "error": "Olay gorseli bulunamadi"}, status_code=404)
    img = cv2.imread(str(img_p))
    if img is None or img.size == 0:
        return JSONResponse({"ok": False, "error": "Gorsel okunamadi"}, status_code=400)
    ok = sf.enroll_from_image(img, label=f"Personel ({al.get('camera_name', 'Kamera')})")
    if not ok:
        return JSONResponse({"ok": False, "error": "Govde renk imzasi cikarilamadi"}, status_code=400)
    if state.config_store is not None:
        state.config_store.merge_partial({"staff_uniform_enabled": True})
    det.record_alert_feedback(alert_id, "false_alarm", false_alarm_reason="personel_uniformasi")
    state.audit(request, "pilot.staff_enroll", target=str(alert_id), summary="Olaydan personel uniforma renk imzasi kaydedildi")
    return {"ok": True, **sf.status()}
