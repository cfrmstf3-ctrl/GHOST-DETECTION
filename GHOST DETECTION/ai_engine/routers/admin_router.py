"""Admin Panel Router: Auth/RBAC, Audit Log, Live Video Theft Lab, License Generator,
Backup/Restore, Versioned Update/Rollback, and Multi-Store Fleet Management.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from backup_restore import MIN_PASSWORD_LEN
from license_manager import LICENSE_TIERS, verify_signed_license_key
from server_state import state
from store_calibrator import VerdictMemory
from system_setup import get_hardware_id
import vendor_signing

router = APIRouter()
_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class LoginPayload(BaseModel):
    username: str = "admin"
    password: str


class ChangePasswordPayload(BaseModel):
    old_password: str
    new_password: str


class UpsertUserPayload(BaseModel):
    username: str
    display_name: str = ""
    role: str = "staff"
    password: Optional[str] = None
    active: bool = True


class IssueLicensePayload(BaseModel):
    customer_name: str
    store_name: str = "Mağaza 1"
    tier: str = "PRO"
    days: int = 365
    max_cameras: Optional[int] = None
    hwid_bind: str = ""
    notes: str = ""


class VerifyLicensePayload(BaseModel):
    license_key: str
    hwid: str = ""


class UpdateManifestPayload(BaseModel):
    manifest: Dict[str, Any]


class RollbackPayload(BaseModel):
    snapshot_id: Optional[str] = None


class BackupPayload(BaseModel):
    password: str
    include_media: bool = False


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
@router.post("/api/auth/login")
async def api_auth_login(payload: LoginPayload, request: Request):
    if state.rbac is None:
        return JSONResponse({"ok": False, "error": "RBAC hazır değil"}, status_code=503)
    ip = state.client_ip(request)
    wait = state.rbac.lockout_remaining(payload.username, ip)
    if wait > 0:
        return JSONResponse(
            {"ok": False, "error": f"Çok fazla hatalı deneme. {wait // 60 + 1} dakika sonra tekrar deneyin."},
            status_code=429,
            headers={"Retry-After": str(wait)},
        )
    sess = state.rbac.authenticate(payload.username, payload.password, client_ip=ip)
    if sess is None:
        return JSONResponse({"ok": False, "error": "Kullanıcı adı veya şifre hatalı."}, status_code=401)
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


@router.post("/api/auth/change-password")
async def api_auth_change_password(payload: ChangePasswordPayload, request: Request):
    if state.rbac is None:
        return JSONResponse({"ok": False, "error": "RBAC hazır değil"}, status_code=503)
    sess = state.get_rbac_session(request)
    if sess is None:
        return JSONResponse({"ok": False, "error": "Oturum gereklidir."}, status_code=401)
    res = state.rbac.change_password(sess["username"], payload.old_password, payload.new_password)
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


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
    sess = state.get_rbac_session(request)
    return {"authenticated": sess is not None, "session": {k: v for k, v in sess.items() if k != "token"} if sess else None}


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
    app_root = Path(__file__).resolve().parent.parent.parent
    for folder in (app_root / "test_videolar" / "kisa_klipler" / "hirsizlik", app_root / "test_videolar" / "kisa_klipler" / "normal"):
        if folder.is_dir():
            label = "Gizleme Örneği" if folder.name == "hirsizlik" else "Normal Örnek"
            for f in sorted(folder.glob("*.mp4"))[:10]:
                samples.append({"name": f"{label} — {f.name}", "path": str(f.resolve()), "category": folder.name})
    return {"ok": True, "samples": samples}


@router.post("/api/admin/video-lab/start")
async def api_video_lab_start(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    sample_path: str = Form(default=""),
    playback_speed: float = Form(default=1.0),
    sensitivity: float = Form(default=0.65),
    camera_name: str = Form(default=""),
):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    if state.video_lab is None:
        return JSONResponse({"ok": False, "error": "Video Test Laboratuvarı hazır değil"}, status_code=503)
    live_cfg = state.build_detector_config(state.config_store.load() if state.config_store else {}, alerts_dir="")
    live_settings = {"vlm_check_enabled": live_cfg.vlm_check_enabled}  # pictures go to the internet only if the shop allows it
    if camera_name.strip():
        # Same configuration the live engine uses for this camera (zones/calibration are keyed by name).
        live_settings |= {
            "camera_name": camera_name.strip(),
            "sensitivity": live_cfg.sensitivity,
            "cooldown_seconds": live_cfg.cooldown_seconds,
            "performance_profile": live_cfg.performance_profile,
            "imgsz": live_cfg.imgsz,
            "process_every_n": live_cfg.process_every_n,
        }

    if file is not None and file.filename:
        raw = await file.read()
        if not raw:
            return JSONResponse({"ok": False, "error": "Yüklenen video dosyası boş."}, status_code=400)
        job = state.video_lab.start_job(
            video_bytes=raw,
            filename=file.filename,
            playback_speed=playback_speed,
            sensitivity=sensitivity,
            live_settings=live_settings,
        )
    elif sample_path.strip():
        sp = Path(sample_path.strip())
        if not sp.is_file():
            return JSONResponse({"ok": False, "error": "Seçilen örnek video bulunamadı."}, status_code=404)
        job = state.video_lab.start_job(
            existing_path=sp,
            playback_speed=playback_speed,
            sensitivity=sensitivity,
            live_settings=live_settings,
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


@router.get("/api/admin/video-lab/jobs")
async def api_video_lab_jobs(request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    return {"ok": True, "jobs": state.video_lab.list_jobs() if state.video_lab else []}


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

    vlm = bool(state.config_store.load().get("vlm_check_enabled")) if state.config_store else False
    session = await asyncio.to_thread(state.video_lab.start_multi, videos, sensitivity, vlm)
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
    """Latest drawn frame of one test camera (avoids browser 6-connection MJPEG limit)."""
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
    return Response(
        content=jpg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store", "X-Frame-Seq": str(seq)},
    )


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
            await asyncio.sleep(0.008)

    return StreamingResponse(_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


# ---------------------------------------------------------------------------
# 4. Customer License Key Generator & Ledger (Admin Only)
# ---------------------------------------------------------------------------
@router.get("/api/admin/licenses")
async def api_admin_list_licenses(request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    return {
        "ok": True,
        "tiers": LICENSE_TIERS,
        "licenses": state.license_ledger.list_licenses() if state.license_ledger else [],
    }


@router.post("/api/admin/licenses/issue")
async def api_admin_issue_license(payload: IssueLicensePayload, request: Request):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    if state.license_ledger is None:
        return JSONResponse({"ok": False}, status_code=503)
    rec = state.license_ledger.issue_license(
        customer_name=payload.customer_name,
        store_name=payload.store_name,
        tier=payload.tier,
        days=payload.days,
        max_cameras=payload.max_cameras,
        hwid_bind=payload.hwid_bind,
        notes=payload.notes,
        created_by=sess["username"],
    )
    if rec.get("ok") is False:
        return JSONResponse(rec, status_code=403)
    state.rbac.record_audit(
        sess["username"],
        "admin",
        "license.issue",
        target=rec["license_id"],
        summary=f"Lisans uretildi: {rec['customer_name']} ({rec['tier']}, {rec['max_cameras']} cam)",
    )
    return {"ok": True, "license": rec}


class SigningKeyPayload(BaseModel):
    private_key: str


@router.get("/api/admin/licenses/signing-status")
async def api_admin_signing_status(request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    return {"ok": True, **vendor_signing.signing_status()}


@router.post("/api/admin/licenses/signing-key")
async def api_admin_install_signing_key(payload: SigningKeyPayload, request: Request):
    """Vendor imports the Ed25519 signing key once; from then on licenses are issued in the panel."""
    sess, err = state.require_admin_session(request)
    if err:
        return err
    if not state.is_local_request(request):
        return JSONResponse({"ok": False, "error": "İmza anahtarı yalnızca bu bilgisayarın kendi ekranından yüklenebilir."}, status_code=403)
    res = vendor_signing.install_panel_key(payload.private_key)
    if res.get("ok"):
        state.rbac.record_audit(sess["username"], "admin", "license.signing_key_installed", summary="Satici imza anahtari panele yuklendi")
    return JSONResponse({**res, **vendor_signing.signing_status()}, status_code=200 if res.get("ok") else 400)


@router.delete("/api/admin/licenses/signing-key")
async def api_admin_remove_signing_key(request: Request):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    removed = vendor_signing.remove_panel_key()
    if removed:
        state.rbac.record_audit(sess["username"], "admin", "license.signing_key_removed", summary="Satici imza anahtari panelden kaldirildi")
    return {"ok": True, "removed": removed, **vendor_signing.signing_status()}


@router.post("/api/admin/licenses/{license_id}/revoke")
async def api_admin_revoke_license(license_id: str, request: Request):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    ok = state.license_ledger.revoke_license(license_id) if state.license_ledger else False
    if ok:
        state.rbac.record_audit(sess["username"], "admin", "license.revoke", target=license_id, summary="Lisans iptal edildi")
    return {"ok": ok}


@router.post("/api/admin/licenses/verify")
async def api_admin_verify_license(payload: VerifyLicensePayload, request: Request):
    _, err = state.require_admin_session(request)
    if err:
        return err
    if state.license_ledger and state.license_ledger.is_revoked(payload.license_key):
        return {"ok": False, "error": "Lisans iptal edilmiş (revoked)."}
    return verify_signed_license_key(payload.license_key, hwid=payload.hwid)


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
async def api_admin_create_backup(payload: BackupPayload, request: Request):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    if state.backup_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    if len(payload.password) < MIN_PASSWORD_LEN:
        return JSONResponse({"ok": False, "error": f"Yedek şifresi en az {MIN_PASSWORD_LEN} karakter olmalı."}, status_code=400)
    res = await asyncio.to_thread(
        state.backup_mgr.create_backup_bytes,
        include_media=payload.include_media, source_hwid=get_hardware_id(), password=payload.password,
    )
    state.rbac.record_audit(sess["username"], "admin", "backup.create", target=res["filename"], summary=f"Yedek olusturuldu ({res['manifest']['file_count']} dosya)")
    return Response(
        content=res["bytes"],
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{res["filename"]}"'},
    )


_TRAINING_README = """Ghost Detection - egitim paketi

confirmed/<olay>/   personelin "Onayla" dedigi uyarilar
false_alarm/<olay>/ personelin "Yanlis" dedigi uyarilar (sistemin yanildigi normal hareketler)
  clip_*.mp4  olay klibi (once / sonra saniyeleri dahil)
  frame_*.jpg tam kare, body_*.jpg kisi kirpintisi, meta.json olay bilgisi
missed_events.json  personelin bildirdigi, sistemin kacirdigi olaylar (kamera ve saat)

DIKKAT: Bu paket kisilerin goruntulerini, yani kisisel veri icerir. Magazanin guvenlik kaydi baska bir amacla (model
egitimi) kullanilacaksa KVKK geregi ayri bir hukuki dayanak gerekir: goruntudeki kisilerin acik rizasi ya da kisilerin
hicbir sekilde taninamayacagi goruntuler. Bu saglanmadan paketi kimseye vermeyin.
"""


@router.get("/api/admin/training-package")
async def api_admin_training_package(request: Request):
    """Staff-labelled clips (confirmed thefts + false alarms) as one zip for model retraining."""
    sess, err = state.require_admin_session(request)
    if err:
        return err
    store = state.detector.alert_store if state.detector is not None else None
    if store is None:
        return JSONResponse({"ok": False, "error": "Olay kaydi hazir degil"}, status_code=503)
    missed = state.missed_store.list_events() if state.missed_store is not None else []
    extra = {
        "README.txt": _TRAINING_README.encode("utf-8"),
        "missed_events.json": json.dumps(missed, ensure_ascii=False, indent=1).encode("utf-8"),
    }
    fd, tmp = tempfile.mkstemp(prefix="ghost_egitim_", suffix=".zip")
    os.close(fd)
    counts = await asyncio.to_thread(store.build_training_package, Path(tmp), extra)
    name = f"ghost_egitim_paketi_{time.strftime('%Y%m%d_%H%M')}.zip"
    state.rbac.record_audit(
        sess["username"], "admin", "training.export", target=name,
        summary=f"Egitim paketi: {counts['confirmed']} onayli, {counts['false_alarm']} yanlis alarm, {counts['clips']} klip",
    )
    return FileResponse(tmp, media_type="application/zip", filename=name, background=BackgroundTask(os.unlink, tmp))


@router.post("/api/admin/backups/restore")
async def api_admin_restore_backup(request: Request, file: UploadFile = File(...), password: str = Form(default="")):
    sess, err = state.require_admin_session(request)
    if err:
        return err
    if state.backup_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    raw = await file.read()
    res = await asyncio.to_thread(state.backup_mgr.restore_backup_zip, raw, True, password)
    if res.get("ok") and state.config_store and state.detector:
        merged = state.config_store.load()
        state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
        state.detector.shelves = state.detector._load_shelves()
        state.detector.calibrator._calibration = state.detector.calibrator._load_calibration()
        state.detector.calibrator.memory = VerdictMemory(state.detector.calibrator.memory.path)
    state.rbac.record_audit(
        sess["username"],
        "admin",
        "backup.restore",
        target=file.filename or "yedek",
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
async def api_fleet_ingest_heartbeat(payload: FleetHeartbeatPayload, request: Request):
    """Lightweight text-only heartbeat intake from remote store PCs (never receives video).

    Requires the per-store `X-Fleet-Token` issued when the admin registered the store.
    """
    if state.fleet_mgr is None:
        return JSONResponse({"ok": False}, status_code=503)
    res = state.fleet_mgr.ingest_heartbeat(
        payload.store_id, payload.payload, is_local=False, fleet_token=request.headers.get("X-Fleet-Token", "")
    )
    if res.get("unauthorized"):
        return JSONResponse({"ok": False, "error": res["error"]}, status_code=401)
    return res
