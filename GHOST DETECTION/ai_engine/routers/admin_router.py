"""Admin Panel Router: Auth/RBAC, Audit Log, Live Video Theft Lab, License Generator,
Backup/Restore, Versioned Update/Rollback, and Multi-Store Fleet Management.
"""

from __future__ import annotations

import asyncio
import ipaddress
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from auth_rbac import DEFAULT_ADMIN_USER
from license_manager import verify_signed_license_key
from server_state import client_ip_of, is_loopback_request, state
from system_setup import get_hardware_id

router = APIRouter()


class LoginPayload(BaseModel):
    username: str = "admin"
    password: str


class UpsertUserPayload(BaseModel):
    username: str
    display_name: str = ""
    role: str = "staff"
    password: Optional[str] = None
    active: bool = True


class VerifyLicensePayload(BaseModel):
    license_key: str
    hwid: str = ""


class UpdateManifestPayload(BaseModel):
    manifest: Dict[str, Any]


class RollbackPayload(BaseModel):
    snapshot_id: Optional[str] = None


class RegisterStorePayload(BaseModel):
    store_id: str
    store_name: str
    location: str = ""


class StoreConfigPushPayload(BaseModel):
    patch: Dict[str, Any]


class FleetHeartbeatPayload(BaseModel):
    store_id: str
    payload: Dict[str, Any]


# ---------------------------------------------------------------------------
# 1. Authentication & Role Sessions
# ---------------------------------------------------------------------------
def _session_response(sess: Dict[str, Any]) -> JSONResponse:
    resp = JSONResponse({"ok": True, "session": sess})
    resp.set_cookie(
        key="ghost_rbac",
        value=sess["token"],
        httponly=True,
        samesite="lax",
        max_age=86400,
        path="/",
    )
    return resp


def _locked_response(retry_after: float) -> JSONResponse:
    mins = max(1, int(retry_after // 60) + 1)
    return JSONResponse(
        {"ok": False, "error": f"Çok fazla hatalı deneme. Lütfen yaklaşık {mins} dakika sonra tekrar deneyin."},
        status_code=429,
        headers={"Retry-After": str(int(retry_after) + 1)},
    )


@router.post("/api/auth/login")
async def api_auth_login(payload: LoginPayload, request: Request):
    if state.rbac is None:
        return JSONResponse({"ok": False, "error": "RBAC hazır değil"}, status_code=503)
    client_ip = client_ip_of(request)
    wait = state.rbac.login_retry_after(payload.username, client_ip)
    if wait > 0:
        return _locked_response(wait)
    if state.rbac.is_bootstrap_required() and str(payload.username or "").strip().lower() == DEFAULT_ADMIN_USER:
        return JSONResponse(
            {"ok": False, "bootstrap_required": True,
             "error": "Yönetici şifresi henüz belirlenmemiş. Mağaza bilgisayarında http://localhost:8080 adresini açıp yeni şifre belirleyin."},
            status_code=409,
        )
    sess = state.rbac.authenticate(payload.username, payload.password, client_ip=client_ip)
    if sess is None:
        wait = state.rbac.login_retry_after(payload.username, client_ip)
        if wait > 0:
            return _locked_response(wait)
        return JSONResponse({"ok": False, "error": "Kullanıcı adı veya şifre hatalı."}, status_code=401)
    return _session_response(sess)


class BootstrapPayload(BaseModel):
    password: str


@router.post("/api/auth/bootstrap")
async def api_auth_bootstrap(payload: BootstrapPayload, request: Request):
    """First admin password. Allowed only from the store PC itself and only once."""
    if state.rbac is None:
        return JSONResponse({"ok": False, "error": "RBAC hazır değil"}, status_code=503)
    if not is_loopback_request(request):
        return JSONResponse(
            {"ok": False, "error": "İlk yönetici şifresi yalnızca mağaza bilgisayarının kendisinden belirlenebilir."},
            status_code=403,
        )
    res = state.rbac.bootstrap_admin(payload.password)
    if not res.get("ok"):
        return JSONResponse(res, status_code=400)
    sess = state.rbac.authenticate(DEFAULT_ADMIN_USER, payload.password, client_ip=client_ip_of(request))
    return _session_response(sess) if sess else JSONResponse({"ok": True})


class ChangePasswordPayload(BaseModel):
    old_password: str
    new_password: str


@router.post("/api/auth/change-password")
async def api_auth_change_password(payload: ChangePasswordPayload, request: Request):
    if state.rbac is None:
        return JSONResponse({"ok": False, "error": "RBAC hazır değil"}, status_code=503)
    sess = state.get_raw_rbac_session(request)
    client_ip = client_ip_of(request)
    if sess is not None:
        wait = state.rbac.login_retry_after(sess["username"], client_ip)
        if wait > 0:
            return _locked_response(wait)
    res = state.rbac.change_password(state.rbac_token_from(request), payload.old_password, payload.new_password)
    status = int(res.pop("status", 200 if res.get("ok") else 400))
    if not res.get("ok") and sess is not None and status == 400 and "Mevcut şifre" in str(res.get("error", "")):
        state.rbac.throttle.record_failure(sess["username"], client_ip)
    return JSONResponse(res, status_code=200 if res.get("ok") else status)


@router.post("/api/auth/logout")
async def api_auth_logout(request: Request):
    if state.rbac is not None:
        tok = request.headers.get("X-RBAC-Token") or request.cookies.get("ghost_rbac")
        state.rbac.logout(tok)
    resp = JSONResponse({"ok": True})
    resp.delete_cookie("ghost_rbac", path="/")
    return resp


@router.get("/api/auth/me")
async def api_auth_me(request: Request):
    sess = state.get_raw_rbac_session(request)
    pending_change = bool(sess and sess.get("must_change"))
    return {
        "authenticated": sess is not None and not pending_change,
        "session": None if pending_change else sess,
        "password_change_required": pending_change,
        "bootstrap_required": bool(state.rbac and state.rbac.is_bootstrap_required()),
        "is_local": is_loopback_request(request),
    }


# ---------------------------------------------------------------------------
# 2. Users & Audit Log (Admin Only)
# ---------------------------------------------------------------------------
@router.get("/api/admin/users")
async def api_admin_list_users(request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    return {"ok": True, "users": state.rbac.list_users() if state.rbac else []}


@router.post("/api/admin/users")
async def api_admin_upsert_user(payload: UpsertUserPayload, request: Request):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    res = state.rbac.upsert_user(
        username=payload.username,
        display_name=payload.display_name,
        role=payload.role,
        password=payload.password,
        active=payload.active,
        actor=sess["username"],
    )
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@router.delete("/api/admin/users/{username}")
async def api_admin_delete_user(username: str, request: Request):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    res = state.rbac.delete_user(username, actor=sess["username"])
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@router.get("/api/admin/audit")
async def api_admin_audit_log(
    request: Request,
    limit: int = Query(default=100),
    action: str = Query(default=""),
    actor: str = Query(default=""),
):
    _, err = state.require_admin_session(request)
    if err:
        return err
    return {"ok": True, "entries": state.rbac.list_audit(limit=limit, action_prefix=action, actor=actor) if state.rbac else []}


# ---------------------------------------------------------------------------
# 3. Live Visual Theft Video Test Lab (Admin Only)
# ---------------------------------------------------------------------------
@router.get("/api/admin/video-lab/samples")
async def api_video_lab_samples(request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    samples = []
    seen = set()
    app_root = Path(__file__).resolve().parent.parent.parent
    # Installed app: <app>/test_videolar/kisa_klipler/...; source checkout: test_videolar one level up.
    bases = [app_root / "test_videolar" / "kisa_klipler", app_root.parent / "test_videolar" / "kisa_klipler",
             app_root.parent / "test_videolar" / "paket_5000" / "kisa_klipler"]
    for base in bases:
        for sub in ("hirsizlik", "shoplifting", "normal"):
            folder = base / sub
            if not folder.is_dir():
                continue
            label = "Normal Örnek" if sub == "normal" else "Hırsızlık Örneği"
            for f in sorted(folder.glob("*.mp4"))[:10]:
                key = (sub, f.name)
                if key in seen:
                    continue
                seen.add(key)
                samples.append({"name": f"{label} — {f.name}", "path": str(f.resolve()), "category": sub})
    return {"ok": True, "samples": samples}


@router.post("/api/admin/video-lab/start")
async def api_video_lab_start(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    sample_path: str = Form(default=""),
    playback_speed: float = Form(default=1.0),
    sensitivity: float = Form(default=0.65),
):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    if state.video_lab is None:
        return JSONResponse({"ok": False, "error": "Video Test Laboratuvarı hazır değil"}, status_code=503)

    if file is not None and file.filename:
        raw = await file.read()
        if not raw:
            return JSONResponse({"ok": False, "error": "Yüklenen video dosyası boş."}, status_code=400)
        job = state.video_lab.start_job(
            video_bytes=raw,
            filename=file.filename,
            playback_speed=playback_speed,
            sensitivity=sensitivity,
        )
    elif sample_path.strip():
        sp = Path(sample_path.strip())
        if not sp.is_file():
            return JSONResponse({"ok": False, "error": "Seçilen örnek video bulunamadı."}, status_code=404)
        job = state.video_lab.start_job(
            existing_path=sp,
            playback_speed=playback_speed,
            sensitivity=sensitivity,
        )
    else:
        return JSONResponse({"ok": False, "error": "Lütfen bir video dosyası yükleyin veya örnek video seçin."}, status_code=400)

    state.rbac.record_audit(
        sess["username"],
        "admin",
        "video_lab.start",
        target=job.job_id,
        summary=f"Canli video testi baslatildi: {job.filename}",
    )
    return {"ok": True, "job": job.snapshot_status()}


def _own_camera_source(url: str) -> bool:
    """A test may open this PC's camera or a private-network RTSP address, nothing on the public internet."""
    raw = str(url or "").strip()
    if raw.isdigit():
        return 0 <= int(raw) <= 8
    parsed = urlparse(raw)
    if parsed.scheme not in ("rtsp", "rtsps"):
        return False
    host = parsed.hostname or ""
    try:
        return bool(ipaddress.ip_address(host).is_private)
    except ValueError:
        return False


class CameraChannelPayload(BaseModel):
    ip: str
    port: int = 554
    brand: str = "Hikvision"
    username: str = "admin"
    password: str = ""
    max_channels: int = 8


class CameraTestPayload(BaseModel):
    stream_url: str
    name: str = "Kamera"
    sensitivity: float = 0.65


@router.post("/api/admin/video-lab/cameras/scan")
async def api_video_lab_camera_scan(request: Request):
    """List this store's own cameras: the ones already saved, plus recorders found on the local network."""
    _, err = state.require_admin_session(request)
    if err:
        return err
    from camera_discovery import discover_local_cameras
    from system_setup import discover_network_cameras

    loop = asyncio.get_running_loop()
    net_devs, usb_cams = await asyncio.gather(
        loop.run_in_executor(None, lambda: discover_network_cameras(timeout_sec=2.4)),
        loop.run_in_executor(None, lambda: discover_local_cameras(max_index=4, timeout_sec=1.0)),
    )
    saved = []
    if state.config_store is not None:
        cfg = state.config_store.load()
        first = str(cfg.get("source") or "").strip()
        if first:
            saved.append({"name": str(cfg.get("camera_name") or "Kamera 1"), "source": first})
        for line in str(cfg.get("extra_cameras") or "").splitlines():
            line = line.strip()
            if not line or "|" not in line:
                continue
            name, source = line.split("|", 1)
            source = source.strip()
            if source:
                saved.append({"name": name.strip() or "Kamera", "source": source})
    return {"ok": True, "saved": saved, "network": net_devs, "usb": usb_cams}


@router.post("/api/admin/video-lab/cameras/channels")
async def api_video_lab_camera_channels(payload: CameraChannelPayload, request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    try:
        ip = ipaddress.ip_address(payload.ip.strip())
    except ValueError:
        return JSONResponse({"ok": False, "error": "Geçerli bir yerel IP yazın."}, status_code=400)
    if not ip.is_private:
        return JSONResponse({"ok": False, "error": "Yalnızca bu ağdaki kendi kayıt cihazınız seçilebilir."}, status_code=400)
    from system_setup import probe_nvr_channels

    loop = asyncio.get_running_loop()
    channels = await loop.run_in_executor(
        None,
        lambda: probe_nvr_channels(
            ip=str(ip),
            port=int(payload.port or 554),
            brand=payload.brand or "Hikvision",
            username=payload.username or "admin",
            password=payload.password or "",
            max_channels=max(1, min(16, int(payload.max_channels or 8))),
        ),
    )
    # Thumbnails stay; the stream address is what the test opens. Do not write the password to the audit log.
    return {"ok": True, "channels": channels}


@router.post("/api/admin/video-lab/cameras/start")
async def api_video_lab_camera_start(payload: CameraTestPayload, request: Request):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    if state.video_lab is None:
        return JSONResponse({"ok": False, "error": "Video Test Laboratuvarı hazır değil"}, status_code=503)
    url = payload.stream_url.strip()
    if not _own_camera_source(url):
        return JSONResponse(
            {"ok": False, "error": "Test yalnızca bu bilgisayarın kamerasını veya yerel ağdaki kendi kaydınızı açar."},
            status_code=400,
        )
    name = (payload.name or "Kamera").strip()[:60] or "Kamera"
    job = state.video_lab.start_live(url, name, sensitivity=float(payload.sensitivity or 0.65))
    state.rbac.record_audit(
        sess["username"],
        "admin",
        "video_lab.camera_start",
        target=job.job_id,
        summary=f"Yerel kamera testi baslatildi: {name}",
    )
    return {"ok": True, "job": job.snapshot_status()}


@router.get("/api/admin/video-lab/jobs")
async def api_video_lab_jobs(request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    return {"ok": True, "jobs": state.video_lab.list_jobs() if state.video_lab else []}


# --- Multi-camera test: up to 8 videos as 8 live cameras through one engine -------------------
_VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


@router.post("/api/admin/video-lab/multi/start")
async def api_video_lab_multi_start(request: Request):
    """Form: count (1-8), sensitivity, and per window i either file_i (upload) or sample_i (path)."""
    sess, err = state.require_admin_session(request)
    if err:
        return err
    if state.video_lab is None:
        return JSONResponse({"ok": False, "error": "Video Test Laboratuvarı hazır değil"}, status_code=503)
    from video_lab import MULTI_CAM_MAX

    form = await request.form()
    try:
        count = int(form.get("count") or 0)
        sensitivity = float(form.get("sensitivity") or 0.65)
    except (TypeError, ValueError):
        return JSONResponse({"ok": False, "error": "Geçersiz pencere sayısı."}, status_code=400)
    if not 1 <= count <= MULTI_CAM_MAX:
        return JSONResponse({"ok": False, "error": f"Pencere sayısı 1-{MULTI_CAM_MAX} olmalı."}, status_code=400)

    videos = []
    for i in range(count):
        up = form.get(f"file_{i}")
        sp = str(form.get(f"sample_{i}") or "").strip()
        if up is not None and getattr(up, "filename", ""):
            raw = await up.read()
            if not raw:
                return JSONResponse({"ok": False, "error": f"Pencere {i + 1}: yüklenen video boş."}, status_code=400)
            videos.append((state.video_lab.save_upload(raw, up.filename), Path(up.filename).name))
        elif sp:
            p = Path(sp)
            if not p.is_file() or p.suffix.lower() not in _VIDEO_EXTS:
                return JSONResponse({"ok": False, "error": f"Pencere {i + 1}: örnek video bulunamadı."}, status_code=404)
            videos.append((p, p.name))
        else:
            return JSONResponse({"ok": False, "error": f"Pencere {i + 1} için video seçilmedi."}, status_code=400)

    session = await asyncio.to_thread(state.video_lab.start_multi, videos, sensitivity)
    state.rbac.record_audit(
        sess["username"],
        "admin",
        "video_lab.multi_start",
        target=session.session_id,
        summary=f"Coklu kamera testi baslatildi: {count} kamera",
    )
    return {"ok": True, "session": session.snapshot_status()}


@router.get("/api/admin/video-lab/multi/status")
async def api_video_lab_multi_status(request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    session = state.video_lab.get_multi() if state.video_lab else None
    return {"ok": True, "session": session.snapshot_status() if session else None}


@router.post("/api/admin/video-lab/multi/stop")
async def api_video_lab_multi_stop(request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    ok = await asyncio.to_thread(state.video_lab.stop_multi) if state.video_lab else False
    return {"ok": ok}


@router.get("/api/admin/video-lab/multi/cam/{index}/frame.jpg")
async def api_video_lab_multi_frame(index: int, request: Request):
    """Latest drawn frame of one test camera. Windows fetch frames one after another instead of
    holding an MJPEG stream each: a browser keeps at most 6 connections per server, so 8 open
    streams would starve the last windows and every status request."""
    _, err = state.require_admin_session(request)
    if err:
        return err
    session = state.video_lab.get_multi() if state.video_lab else None
    if session is None:
        return JSONResponse({"ok": False, "error": "Çoklu kamera testi yok"}, status_code=404)
    try:
        after = int(request.query_params.get("after", "-1"))
    except ValueError:
        after = -1
    # Wait briefly for a newer frame than the one the window already shows (keeps ~12 fps, no busy loop).
    jpg, seq = None, -1
    for _ in range(25):
        if session.status not in ("starting", "running"):
            break
        jpg, seq = await asyncio.to_thread(session.get_camera_jpeg, index)
        if jpg and seq != after:
            break
        await asyncio.sleep(0.04)
    if not jpg:
        return Response(status_code=204)
    return Response(content=jpg, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store", "X-Frame-Seq": str(seq)})


@router.get("/api/admin/video-lab/{job_id}/status")
async def api_video_lab_status(job_id: str, request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    job = state.video_lab.get_job(job_id) if state.video_lab else None
    if job is None:
        return JSONResponse({"ok": False, "error": "Test görevi bulunamadı"}, status_code=404)
    return {"ok": True, "job": job.snapshot_status()}


@router.post("/api/admin/video-lab/{job_id}/stop")
async def api_video_lab_stop(job_id: str, request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    ok = state.video_lab.stop_job(job_id) if state.video_lab else False
    return {"ok": ok}


@router.get("/api/admin/video-lab/{job_id}/stream")
async def api_video_lab_stream(job_id: str, request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    job = state.video_lab.get_job(job_id) if state.video_lab else None
    if job is None:
        return JSONResponse({"ok": False, "error": "Test görevi bulunamadı"}, status_code=404)

    async def _mjpeg():
        last_seq = -1
        idle_ticks = 0
        while idle_ticks < 200:
            jpg = job.get_latest_jpeg()
            if jpg and job.frame_seq != last_seq:
                last_seq = job.frame_seq
                idle_ticks = 0
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                    + jpg
                    + b"\r\n"
                )
            elif job.status in ("completed", "stopped", "error") and last_seq >= 0:
                if jpg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
                break
            else:
                idle_ticks += 1
            await asyncio.sleep(0.05)

    return StreamingResponse(_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


# ---------------------------------------------------------------------------
# 4. License Verification (Admin Only)
#    Keys are issued only by the vendor tool (vendor_tools/license_issuer.py) with a private
#    key that never ships; customer installs can verify but never create licenses.
# ---------------------------------------------------------------------------
@router.post("/api/admin/licenses/verify")
async def api_admin_verify_license(payload: VerifyLicensePayload, request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    return verify_signed_license_key(payload.license_key, hwid=payload.hwid or get_hardware_id())


# ---------------------------------------------------------------------------
# 5. Verified Backup & Cross-PC Atomic Restore (Admin Only)
# ---------------------------------------------------------------------------
@router.get("/api/admin/backups")
async def api_admin_list_backups(request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    return {"ok": True, "backups": state.backup_mgr.list_backups() if state.backup_mgr else []}


@router.post("/api/admin/backups/create")
async def api_admin_create_backup(request: Request, include_media: bool = Query(default=False)):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    if state.backup_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    res = state.backup_mgr.create_backup_bytes(include_media=include_media, source_hwid=get_hardware_id())
    state.rbac.record_audit(sess["username"], "admin", "backup.create", target=res["filename"], summary=f"Yedek olusturuldu ({res['manifest']['file_count']} dosya)")
    return Response(
        content=res["bytes"],
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{res["filename"]}"'},
    )


@router.post("/api/admin/backups/restore")
async def api_admin_restore_backup(request: Request, file: UploadFile = File(...)):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    if state.backup_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    raw = await file.read()
    res = state.backup_mgr.restore_backup_zip(raw, create_safety_backup=True)
    if res.get("ok") and state.config_store and state.detector:
        merged = state.config_store.load()
        state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
        state.detector.shelves = state.detector._load_shelves()
        state.detector.calibrator._calibration = state.detector.calibrator._load_calibration()
    state.rbac.record_audit(
        sess["username"],
        "admin",
        "backup.restore",
        target=file.filename or "backup.zip",
        summary=f"Yedek geri yukleme: ok={res.get('ok')} ({res.get('restored_count', 0)} dosya)",
    )
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


# ---------------------------------------------------------------------------
# 6. Coordinated Update & Atomic Rollback (Admin Only)
# ---------------------------------------------------------------------------
@router.get("/api/admin/updates/status")
async def api_admin_update_status(request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    return {"ok": True, "updates": state.update_mgr.status() if state.update_mgr else {}}


@router.post("/api/admin/updates/snapshot")
async def api_admin_create_snapshot(request: Request):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    if state.update_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    snap = state.update_mgr.create_snapshot(label="manual")
    state.rbac.record_audit(sess["username"], "admin", "update.snapshot", target=snap["snapshot_id"], summary="Geri alma anlik goruntusu olusturuldu")
    return {"ok": True, "snapshot": snap}


@router.post("/api/admin/updates/apply")
async def api_admin_apply_update(payload: UpdateManifestPayload, request: Request):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    if state.update_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    res = state.update_mgr.apply_manifest(payload.manifest)
    state.rbac.record_audit(
        sess["username"],
        "admin",
        "update.apply",
        target=str(res.get("snapshot_id", "")),
        summary=f"Guncelleme: ok={res.get('ok')} rollback={res.get('rolled_back')}",
    )
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@router.post("/api/admin/updates/rollback")
async def api_admin_rollback_update(request: Request, payload: Optional[RollbackPayload] = None):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    if state.update_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    sid = payload.snapshot_id if payload else None
    res = state.update_mgr.rollback(snapshot_id=sid)
    if res.get("ok"):
        state.rbac.record_audit(sess["username"], "admin", "update.rollback", target=str(res.get("snapshot_id", "")), summary="Onceki surum anlik goruntusune donuldu")
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


# ---------------------------------------------------------------------------
# 7. Multi-Store Central Fleet Management (Metadata & Config Only, No Video)
# ---------------------------------------------------------------------------
@router.get("/api/admin/fleet/stores")
async def api_admin_fleet_stores(request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    if state.fleet_mgr is not None and state.ops_scheduler is not None:
        # Refresh local store telemetry in registry automatically
        hb = state.ops_scheduler.build_heartbeat_payload()
        hb["tunnel_url"] = state.tunnel_mgr.public_url if (state.tunnel_mgr and state.tunnel_mgr.running) else ""
        state.fleet_mgr.ingest_heartbeat(hb["hwid"], hb, is_local=True)
    return {"ok": True, "stores": state.fleet_mgr.list_stores() if state.fleet_mgr else []}


@router.post("/api/admin/fleet/stores")
async def api_admin_fleet_register(payload: RegisterStorePayload, request: Request):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    if state.fleet_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    res = state.fleet_mgr.register_store(payload.store_id, payload.store_name, payload.location)
    if res.get("ok"):
        state.rbac.record_audit(sess["username"], "admin", "fleet.register", target=payload.store_id, summary=f"Magaza eklendi: {payload.store_name}")
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@router.post("/api/admin/fleet/stores/{store_id}/config")
async def api_admin_fleet_push_config(store_id: str, payload: StoreConfigPushPayload, request: Request):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    if state.fleet_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    res = state.fleet_mgr.push_store_config(store_id, payload.patch)
    if res.get("ok"):
        # If target is THIS local store, apply immediately too!
        if store_id == get_hardware_id() and state.config_store and state.detector:
            merged = state.config_store.merge_partial(res["desired_config"])
            state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
            state.fleet_mgr.ingest_heartbeat(store_id, {"applied_config_rev": res["desired_config_rev"]}, is_local=True)
        state.rbac.record_audit(sess["username"], "admin", "fleet.push_config", target=store_id, summary=f"Magaza ayari gonderildi (rev={res['desired_config_rev']})")
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@router.delete("/api/admin/fleet/stores/{store_id}")
async def api_admin_fleet_remove(store_id: str, request: Request):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    ok = state.fleet_mgr.remove_store(store_id) if state.fleet_mgr else False
    if ok:
        state.rbac.record_audit(sess["username"], "admin", "fleet.remove", target=store_id, summary="Magaza kaydi silindi")
    return {"ok": ok}


@router.post("/api/admin/fleet/heartbeat")
async def api_fleet_ingest_heartbeat(payload: FleetHeartbeatPayload):
    """Lightweight text-only heartbeat intake from remote store PCs (never receives video)."""
    if state.fleet_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    return state.fleet_mgr.ingest_heartbeat(payload.store_id, payload.payload, is_local=False)
