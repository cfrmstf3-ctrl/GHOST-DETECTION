"""Ghost Detection Pro — Modular Local & Remote Edge Service (FastAPI + WebSocket + MJPEG).

Architecture (v2.3.0):
  - Shared typed runtime state: `server_state.py`
  - Routers (`ai_engine/routers/`):
      * `health_router.py`:    /health, /api/health/detailed, /api/diagnostics, /stats, /telemetry, /api/ops/*, /shutdown
      * `setup_router.py`:     /api/setup/*, /api/discovery/*, /cameras/*, /config, /api/devices*, /api/tunnel/*, /shelf, /zones
      * `incidents_router.py`: /alerts*, /api/cases*, /api/calibration/*, /api/reports/*, /api/missed-events, /media/*, /clips/*
      * `admin_router.py`:     /api/auth/*, /api/admin/users, /api/admin/audit, /api/admin/video-lab/*,
                               /api/admin/licenses/*, /api/admin/backups/*, /api/admin/updates/*, /api/admin/fleet/*
  - Security:
      * Local desktop/browser panel uses HttpOnly `ghost_admin` cookie or DPAPI `X-Ghost-Token`.
      * Admin Panel (`/api/admin/*`) enforces RBAC `admin` session (PBKDF2-SHA256 authenticated).
      * Paired phones use per-device tokens (`X-Device-Token` / `ghost_device`) restricted to mobile alert/clip endpoints.
      * From outside the shop nothing can be reached unless somebody sets up a Cloudflare tunnel.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
from typing import Optional

import uvicorn
from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse

from app_storage import ConfigStore, close_data_root, ensure_data_dirs, get_engine_logger, load_or_create_api_token
from auth_rbac import RBACAuditManager
from backup_restore import BackupRestoreManager
from calibration_advisor import CalibrationAdvisor
from camera_autoconnect import find_all_cameras, merge_into_config
from camera_discovery import discover_local_cameras
from detector import ShopliftingDetector
from fleet_manager import MultiStoreFleetManager
from gpu_twin import graphics
from health_monitor import MissedEventStore
from license_manager import LicenseLedger
from mobile_bridge import CloudflareTunnelManager, FirebasePushBridge
from ops_scheduler import EdgeOpsScheduler
from routers import admin_router, billing_router, health_router, incidents_router, setup_router
from server_state import state
from system_setup import PairedDeviceManager, get_hardware_id, profile_hardware, run_at_full_speed
from telegram_bot import TelegramCommandBot
from update_manager import UpdateRollbackManager
from version import APP_VERSION
from video_lab import VideoLabManager

WEB_UI_DIR = Path(__file__).resolve().parent / "web_ui"
DOCS_DIR = WEB_UI_DIR.parents[1] / "docs"  # notices and forms for the shop, to be printed

_MOBILE_ALLOWED_PREFIXES = (
    "/mobile",
    "/kasa",
    "/api/mobile/",
    "/media/alert/",
    "/clips/",
    "/alerts",
    "/api/cases",
    "/api/pilot/staff-uniforms/enroll-alert/",
)

_MEDIA_TICKET_PREFIXES = ("/media/alert/", "/clips/")

# What a shop worker's account may do (ROLE_PERMISSIONS["staff"]): watch, take over and judge alerts, reconnect a camera.
_STAFF_MAY_SEE = (
    "/kasa",
    "/alerts",
    "/api/cases",
    "/clips/",
    "/media/alert/",
    "/video_feed",
    "/snapshot.jpg",
    "/camera_tile.jpg",
    "/cameras",
    "/stats",
    "/telemetry",
    "/api/health/",
    "/api/reports/",
    "/belgeler/",
)
_STAFF_MAY_CHANGE = ("/alerts/", "/cameras/retry", "/api/pilot/staff-uniforms/enroll-alert/")

_PUBLIC_PATHS = (
    "/health",
    "/mobile",
    "/manifest.json",
    "/api/mobile/pair",
    "/api/auth/login",
    "/api/auth/logout",
    "/api/auth/me",
    "/api/auth/change-password",
    "/api/admin/fleet/heartbeat",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.started_ts = time.time()
    state.loop_ref = asyncio.get_running_loop()
    state.data_dirs = ensure_data_dirs()
    state.logger = get_engine_logger()
    threading.Thread(target=close_data_root, args=(state.data_dirs["root"],), daemon=True, name="close-data-folder").start()
    state.api_token = load_or_create_api_token()
    state.config_store = ConfigStore()
    if state.config_store.encrypt_old_secrets():
        state.logger.info("Ayar dosyasindaki acik anahtarlar sifrelendi.")
    state.device_mgr = PairedDeviceManager(state.data_dirs["config"])
    state.rbac = RBACAuditManager(state.data_dirs["config"], logger=state.logger)
    state.license_ledger = LicenseLedger(state.data_dirs["config"], logger=state.logger)
    state.backup_mgr = BackupRestoreManager(data_root=state.data_dirs["root"], logger=state.logger)
    state.missed_store = MissedEventStore(state.data_dirs["config"])
    state.fleet_mgr = MultiStoreFleetManager(state.data_dirs["config"], logger=state.logger)
    state.video_lab = VideoLabManager(state.data_dirs["root"], logger=state.logger)
    state.tunnel_mgr = CloudflareTunnelManager(logger=state.logger, on_url_ready=state.on_tunnel_url_ready)
    state.firebase_bridge = FirebasePushBridge(state.data_dirs["config"], logger=state.logger)
    state.hw_profile_cache = profile_hardware()

    saved = state.config_store.load()
    no_auto = os.environ.get("GHOST_NO_AUTOSTART", "0").strip() == "1"

    if not no_auto:
        # Remote tunnel is opened only once setup is complete and the admin password is set.
        if not state.maybe_start_tunnel():
            state.logger.info("Uzaktan erisim tuneli baslatilmadi (kurulum tamamlanmadi veya kapali).")

    if not state.config_store.path.is_file():
        rec = state.hw_profile_cache.get("recommended_profile", "balanced")
        saved = state.config_store.merge_partial({"performance_profile": rec})
        state.logger.info("Ilk kurulum donanim testi: %s -> profil=%s", state.hw_profile_cache.get("cpu_name"), rec)

    first_scan_pending = not no_auto and not saved.get("cameras_discovered", False)
    if first_scan_pending:
        found = discover_local_cameras(max_index=8, timeout_sec=1.5)
        if found:
            saved, _ = merge_into_config(saved, found, replace=True)
            state.logger.info("Otomatik kamera taramasi: %d yerel kamera bulundu", len(found))
        saved["cameras_discovered"] = True
        saved["first_run_done"] = True
        state.config_store.save(saved)

    # Enterprise Multi-Process Sharding hook (`fleet_worker.py`): pin this OS worker to its assigned cameras
    shard_src = os.environ.get("GHOST_SHARD_SOURCE", "").strip()
    if shard_src:
        saved = dict(saved)
        saved["source"] = shard_src
        saved["camera_name"] = os.environ.get("GHOST_SHARD_CAMERA_NAME", "Kamera 1").strip() or "Kamera 1"
        saved["extra_cameras"] = os.environ.get("GHOST_SHARD_EXTRA_CAMERAS", "")
        saved["cameras_discovered"] = True
        saved["first_run_done"] = True

    cfg = state.build_detector_config(saved, alerts_dir=str(state.data_dirs["alerts"]))
    shard_max = os.environ.get("GHOST_SHARD_MAX_CAMERAS", "").strip()
    if shard_max.isdigit() and int(shard_max) > 0:
        cfg.max_cameras = int(shard_max)
    graphics.allow(bool(saved.get("graphics_boost", True)))
    state.logger.info("Ghost Detection Pro v%s baslatiliyor (port=%d, profil=%s)", APP_VERSION, state.active_port, cfg.performance_profile)
    def _on_alert_all(ev: dict) -> None:
        state.broadcast_alert_sync(ev)
        try:
            from alert_channels import dispatch_extra_channels_async

            cfg_now = state.config_store.load() if state.config_store else {}
            dispatch_extra_channels_async(cfg_now, ev, logger=state.logger)
        except Exception as exc:  # noqa: BLE001
            state.logger.warning("Ek bildirim kanali hatasi: %s", exc)

    state.detector = ShopliftingDetector(cfg, on_alert=_on_alert_all)
    state.detector.on_video_ready = state.broadcast_video_ready_sync
    state.detector.on_verdict = state.on_verdict
    state.detector.on_alerts_gone = state.on_alerts_gone
    state.detector.on_new_picture = state.new_picture_sync
    state.calibration_advisor = CalibrationAdvisor(state.detector.calibrator, state.data_dirs["config"])
    state.update_mgr = UpdateRollbackManager(
        models_dir=Path(__file__).resolve().parent,
        data_root=state.data_dirs["root"],
        on_reload=lambda: state.detector._load_aux_brains() if state.detector else None,
        logger=state.logger,
    )

    state.autostart_enabled = not no_auto
    lic_state = state.apply_license_state()
    if not no_auto and lic_state["active"]:
        state.detector.start()
    elif not lic_state["active"]:
        state.logger.warning("Lisans aktif degil (%s); analiz baslatilmadi.", lic_state["reason"])

    if first_scan_pending:
        # Network cameras/NVRs that stream without a password are connected in the background so
        # the service boots instantly; password-protected ones are added in the setup wizard.
        def _first_run_network_scan() -> None:
            try:
                res = find_all_cameras(include_local=False)
                if res["cameras"] and state.config_store is not None and state.detector is not None:
                    cfg, added = merge_into_config(state.config_store.load(), res["cameras"])
                    merged = state.config_store.save(cfg)
                    state.detector.update_config(state.build_detector_config(merged, alerts_dir=state.detector.config.alerts_dir))
                    state.logger.info("Ilk acilis ag taramasi: %d kamera eklendi", added)
            except Exception as exc:  # noqa: BLE001 - background best-effort; never blocks boot
                state.logger.warning("Ilk acilis ag kamera taramasi basarisiz: %s", exc)

        threading.Thread(target=_first_run_network_scan, daemon=True, name="first-run-camera-scan").start()

    async def _license_watchdog() -> None:
        wait = 300.0  # the first time once the start is over: a shop may switch its computer off every evening
        while True:
            await asyncio.sleep(wait)
            wait = 3600.0
            try:
                state.apply_license_state()
                if billing_router.licence_question_due(state.config_store.load()):
                    await asyncio.to_thread(billing_router.ask_about_licence)
            except Exception as exc:  # noqa: BLE001 - saatlik kontrol; hata bir sonraki turda yeniden denenir
                state.logger.warning("Lisans kontrolu yapilamadi: %s", exc)

    license_task = asyncio.create_task(_license_watchdog())

    def _on_heartbeat(payload: dict) -> Optional[bool]:
        payload["tunnel_url"] = state.tunnel_mgr.public_url if (state.tunnel_mgr and state.tunnel_mgr.running) else ""
        if state.fleet_mgr is not None:
            state.fleet_mgr.ingest_heartbeat(str(payload.get("hwid", "")), payload, is_local=True)
        if state.firebase_bridge and state.firebase_bridge.configured:
            return state.firebase_bridge.sync_heartbeat(str(payload.get("hwid", "")), payload)
        return None

    def _on_remote_command(cmd: dict) -> None:
        name = str(cmd.get("command") or "")
        pl = cmd.get("payload") if isinstance(cmd.get("payload"), dict) else {}
        if state.detector is None:
            return
        if name == "set_sensitivity":
            try:
                val = max(0.35, min(0.95, float(pl.get("sensitivity", 0.65))))
                state.detector.config.sensitivity = val
                if state.config_store:
                    cur = state.config_store.load()
                    cur["sensitivity"] = val
                    state.config_store.save(cur)
                state.logger.info("Hub uzaktan komut: hassasiyet %.2f yapildi", val)
            except Exception as exc:  # noqa: BLE001 - hatali uzak komut servisi durdurmamali
                state.logger.warning("Hub hassasiyet komutu uygulanamadi: %s", exc)
        elif name == "mute_alerts":
            mins = max(1, min(720, int(pl.get("minutes", 60))))
            state.detector.set_telegram_muted_until(time.time() + mins * 60.0)
            state.logger.info("Hub uzaktan komut: bildirimler %d dk susturuldu", mins)
        elif name == "unmute_alerts":
            state.detector.set_telegram_muted_until(0.0)
            state.logger.info("Hub uzaktan komut: bildirimler tekrar aktif")
        elif name == "request_summary" and state.ops_scheduler is not None:
            txt = state.ops_scheduler.build_boss_summary_text()
            state.ops_scheduler._send_telegram_ops(txt)
        elif name == "push_pilot_report" and state.ops_scheduler is not None:
            threading.Thread(target=state.ops_scheduler.send_heartbeat, daemon=True, name="ghost-pilot-push").start()
            state.logger.info("Hub uzaktan komut: canli pilot raporu gonderiliyor")
        elif name == "pull_logs" and state.ops_scheduler is not None:
            max_ln = max(20, min(400, int(pl.get("max_lines", 260) or 260)))
            def _push_diag() -> None:
                state.ops_scheduler.push_diagnostic_logs(max_lines=max_ln)
                if pl.get("include_problems"):
                    state.ops_scheduler.send_heartbeat()
            threading.Thread(target=_push_diag, daemon=True, name="ghost-logs-push").start()
            state.logger.info("Hub uzaktan komut: anonim tani logu & sorun raporu gonderiliyor (%d satir)", max_ln)
        elif name == "extend_trial" and state.config_store is not None:
            try:
                from datetime import datetime, timedelta, timezone
                cur = state.config_store.load()
                new_exp = str(pl.get("expires_ymd") or "").strip()
                add_days = int(pl.get("days") or 0)
                if (len(new_exp) != 8 or not new_exp.isdigit()) and add_days > 0:
                    base_dt = datetime.now(timezone.utc)
                    cur_exp = str(cur.get("license_expires_ymd") or "").strip()
                    if len(cur_exp) == 8 and cur_exp.isdigit() and cur_exp != "20991231":
                        try:
                            parsed = datetime.strptime(cur_exp, "%Y%m%d").replace(tzinfo=timezone.utc)
                            if parsed > base_dt:
                                base_dt = parsed
                        except ValueError:
                            pass
                    new_exp = "20991231" if add_days >= 30000 else (base_dt + timedelta(days=min(36500, add_days))).strftime("%Y%m%d")
                changed = False
                if len(new_exp) == 8 and new_exp.isdigit() and new_exp != str(cur.get("license_expires_ymd") or ""):
                    cur["license_expires_ymd"] = new_exp
                    if not cur.get("license_edition"):
                        cur["license_edition"] = "Ghost Detection Pro (Uzaktan Pilot / Deneme)"
                    if not cur.get("license_tier"):
                        cur["license_tier"] = str(pl.get("tier") or "TRL").upper()
                    cur["license_revoked"] = False
                    changed = True
                new_cams = int(pl.get("max_cameras") or 0)
                if new_cams > 0 and new_cams != int(cur.get("license_max_cameras") or 0):
                    cur["license_max_cameras"] = min(99, new_cams)
                    changed = True
                if changed:
                    saved_cfg = state.config_store.save(cur)
                    state.apply_license_state()
                    if state.detector is not None and new_cams > 0 and state.detector.config.max_cameras != int(saved_cfg.get("license_max_cameras") or 0):
                        state.detector.update_config(state.build_detector_config(saved_cfg, alerts_dir=state.detector.config.alerts_dir))
                    state.logger.info("Hub uzaktan deneme/lisans guncellendi: bitis=%s, maks_kamera=%s", saved_cfg.get("license_expires_ymd"), saved_cfg.get("license_max_cameras"))
            except Exception as exc:  # noqa: BLE001
                state.logger.warning("Hub extend_trial komutu uygulanamadi: %s", exc)
        elif name == "ota_check" and state.ops_scheduler is not None:
            def _run_ota() -> None:
                res = state.ops_scheduler.check_silent_update(update_mgr=state.update_mgr, allow_hub_default=True)
                state.logger.info("Hub OTA guncelleme sonucu: %s", res.get("message"))
                if res.get("restart_required"):
                    from camera_adapter import restart_engine
                    time.sleep(1.5)
                    restart_engine()
            threading.Thread(target=_run_ota, daemon=True, name="ghost-ota-check").start()
        elif name == "run_finetune":
            def _run_ft() -> None:
                try:
                    from pilot_finetune import run_store_domain_finetune

                    alerts = list(state.detector.alerts_history) if state.detector else []
                    res = run_store_domain_finetune(alerts, Path(__file__).resolve().parent, update_mgr=state.update_mgr, apply=True)
                    state.logger.info("Hub uzaktan ince ayar sonucu: %s", res.get("message"))
                    if res.get("applied") and state.detector is not None and hasattr(state.detector, "_load_aux_brains"):
                        state.detector._load_aux_brains()
                except Exception as exc:  # noqa: BLE001
                    state.logger.warning("Hub uzaktan ince ayar hatasi: %s", exc)
            threading.Thread(target=_run_ft, daemon=True, name="ghost-remote-finetune").start()
        elif name == "restart_service":
            state.logger.info("Hub uzaktan komut: servis yeniden baslatiliyor")
            def _delayed_restart() -> None:
                from camera_adapter import restart_engine
                time.sleep(1.5)
                restart_engine()
            threading.Thread(target=_delayed_restart, daemon=True, name="ghost-remote-restart").start()

    def _clean_records() -> int:
        """What has been kept long enough: alerts, uploaded test videos, backups, the log of who did what."""
        removed = state.detector.clean_records()["removed_files"] if state.detector else 0
        for clean in (state.video_lab.clean, state.backup_mgr.clean, state.rbac.clean_audit):
            try:
                removed += clean()
            except (OSError, sqlite3.Error) as exc:
                state.logger.warning("Eski kayitlar silinemedi: %s", exc)
        return removed

    state.ops_scheduler = EdgeOpsScheduler(
        get_config=lambda: state.config_store.load() if state.config_store else {},
        get_stats=lambda: dict(state.detector.stats) if state.detector else {},
        get_alerts=lambda: list(state.detector.alerts_history) if state.detector else [],
        clean_records=_clean_records,
        get_hwid=get_hardware_id,
        models_dir=Path(__file__).resolve().parent,
        alerts_dir=Path(state.data_dirs["alerts"]),
        config_dir=Path(state.data_dirs["config"]),
        on_model_updated=lambda: state.detector._load_aux_brains() if state.detector else None,
        on_heartbeat=_on_heartbeat,
        on_remote_command=_on_remote_command,
        logger=state.logger,
        notify_lifecycle=not no_auto,
    )
    state.ops_scheduler.start()

    def _tg_claim(alert_id: str, actor: str) -> dict:
        if state.detector is None:
            return {}
        claim = state.detector.incidents.claim_alert(alert_id, actor)
        for item in state.detector.alerts_history:
            if str(item.get("id", "")) == str(alert_id) or (claim.get("case_id") and item.get("case_id") == claim["case_id"]):
                item["claimed_by"] = claim["claimed_by"]
                item["claimed_at"] = claim["claimed_at"]
        if state.loop_ref is not None:
            asyncio.run_coroutine_threadsafe(state.broadcast_all({"type": "claim", "data": claim}), state.loop_ref)
        return claim

    def _tg_feedback(alert_id: str, verdict: str, reason: str = "") -> Optional[dict]:
        if state.detector is None:
            return None
        res = state.detector.record_alert_feedback(alert_id, verdict, false_alarm_reason=reason)
        if res is not None:
            if state.loop_ref is not None:
                asyncio.run_coroutine_threadsafe(
                    state.broadcast_all({"type": "feedback", "id": alert_id, "status": res.get("status", ""), "false_alarm_reason": reason}),
                    state.loop_ref,
                )
            state.auto_calibrate()
        return res

    state.telegram_bot = TelegramCommandBot(
        get_config=lambda: state.config_store.load() if state.config_store else {},
        get_detector=lambda: state.detector,
        on_claim=_tg_claim,
        on_feedback=_tg_feedback,
        logger=state.logger,
    )
    if not no_auto:
        state.telegram_bot.start()

    yield
    license_task.cancel()
    if state.telegram_bot is not None:
        state.telegram_bot.stop()
    if state.ops_scheduler is not None:
        state.ops_scheduler.stop()
    if state.tunnel_mgr is not None:
        state.tunnel_mgr.stop()
    if state.detector is not None:
        state.detector.stop()
    state.logger.info("Sunucu kapandi (v%s).", APP_VERSION)


app = FastAPI(title="Ghost Detection Pro Edge Server", version=APP_VERSION, lifespan=lifespan)


@app.middleware("http")
async def edge_auth_middleware(request: Request, call_next):
    resp = await _let_in(request, call_next)
    if not request.url.path.startswith("/web_assets/"):
        # Nobody on the way may keep a copy: Cloudflare's tunnel holds every .jpg for two hours and gives it to whoever has its address
        resp.headers.setdefault("Cache-Control", "private")
    return resp


async def _let_in(request: Request, call_next):
    path = request.url.path
    is_local = state.is_local_request(request)

    if path in _PUBLIC_PATHS or path.startswith("/web_assets/"):
        return await call_next(request)

    trusted = is_local and not state.panel_locked()  # this computer's own browser, and the owner wants no password there
    if path in ("/", "/setup", "/kasa"):
        if trusted:
            resp = await call_next(request)
            resp.set_cookie(key="ghost_admin", value=state.api_token, httponly=True, samesite="strict", path="/")
            return resp
        rbac_sess = state.get_rbac_session(request) or {}
        role = "" if rbac_sess.get("must_change_password") else rbac_sess.get("role")
        if role == "admin" or (role == "staff" and path == "/kasa"):
            return await call_next(request)
        if is_local:
            resp = FileResponse(str(WEB_UI_DIR / "giris.html"), media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})
            resp.delete_cookie("ghost_admin", path="/")
            return resp
        if path != "/kasa":  # a paired phone may open the till screen: looked at below
            return HTMLResponse(
                "<h3>Yönetim Paneli</h3>"
                "<p>Personel mobil bildirim ekranı için <a href='/mobile'>/mobile</a> adresini açın. "
                "Uzaktan yönetici erişimi için önce yerel panelde oturum açın.</p>",
                status_code=403,
            )

    # Admin RBAC endpoints enforce their own role check in admin_router (require_admin_session)
    if path.startswith("/api/admin/"):
        return await call_next(request)

    admin_tok = (
        request.headers.get("X-Ghost-Token")
        or (request.cookies.get("ghost_admin") if trusted else None)
    )
    if state.check_admin_token(admin_tok):
        return await call_next(request)

    rbac_sess = state.get_rbac_session(request)
    if rbac_sess is not None and not rbac_sess.get("must_change_password"):
        if rbac_sess.get("role") == "admin" or path.startswith(_STAFF_MAY_SEE if request.method in ("GET", "HEAD") else _STAFF_MAY_CHANGE):
            return await call_next(request)

    dev_tok = request.headers.get("X-Device-Token") or request.cookies.get("ghost_device")
    if dev_tok and any(path.startswith(pref) for pref in _MOBILE_ALLOWED_PREFIXES):
        if state.check_device_token(dev_tok) is not None:
            return await call_next(request)

    # <video>/<img> tags cannot send headers: they use a short-lived, device-scoped ticket instead
    # of the long-lived device token, so proxy/history logs never capture a reusable credential.
    ticket = request.query_params.get("ticket")
    if ticket and request.method == "GET" and any(path.startswith(pref) for pref in _MEDIA_TICKET_PREFIXES):
        if state.device_mgr is not None and state.device_mgr.verify_media_ticket(ticket) is not None:
            return await call_next(request)

    if rbac_sess is not None and not rbac_sess.get("must_change_password"):
        return JSONResponse({"ok": False, "error": "Bu işlem için yönetici hesabı gerekir."}, status_code=403)
    return JSONResponse({"ok": False, "error": "Yetkisiz istek"}, status_code=401)


# Mount modular domain routers
app.include_router(health_router.router)
app.include_router(setup_router.router)
app.include_router(incidents_router.router)
app.include_router(admin_router.router)
app.include_router(billing_router.router)


@app.get("/")
async def web_root():
    if state.config_store is not None:
        cfg = state.config_store.load()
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
    return HTMLResponse("<h2>Kurulum Sihirbazı Yükleniyor...</h2>")


@app.get("/mobile")
async def web_mobile():
    p = WEB_UI_DIR / "mobile.html"
    if p.is_file():
        return FileResponse(str(p), media_type="text/html; charset=utf-8")
    return HTMLResponse("<h2>Ghost Detection Personel Bildirim Ekranı</h2>")


@app.get("/kasa")
async def web_kasa():
    p = WEB_UI_DIR / "kasa.html"
    if p.is_file():
        return FileResponse(str(p), media_type="text/html; charset=utf-8")
    return HTMLResponse("<h2>Ghost Detection Kasa Müdahale Ekranı</h2>")


@app.get("/belgeler/{filename}")
async def web_document(filename: str):
    p = DOCS_DIR / Path(filename).name
    if p.suffix != ".html" or not p.is_file():
        return JSONResponse({"ok": False, "error": "Belge bulunamadı"}, status_code=404)
    return FileResponse(str(p), media_type="text/html; charset=utf-8")


@app.get("/manifest.json")
async def web_manifest():
    p = WEB_UI_DIR / "manifest.json"
    if p.is_file():
        return FileResponse(str(p), media_type="application/manifest+json")
    return JSONResponse({"name": "Ghost Detection Pro"}, status_code=200)


@app.get("/sw.js")
async def web_service_worker():
    p = WEB_UI_DIR / "sw.js"
    if p.is_file():
        return FileResponse(str(p), media_type="application/javascript", headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"})
    return JSONResponse({"ok": False}, status_code=404)


@app.get("/web_assets/{filename}")
async def web_asset(filename: str):
    safe = Path(filename).name
    p = WEB_UI_DIR / safe
    if not p.is_file():
        return JSONResponse({"ok": False, "error": "Dosya bulunamadi"}, status_code=404)
    media = (
        "application/javascript" if safe.endswith(".js")
        else "text/css" if safe.endswith(".css")
        else "image/png" if safe.endswith(".png")
        else "image/x-icon" if safe.endswith(".ico")
        else "application/octet-stream"
    )
    # Revalidate on every load (ETag, 304): after an update the browser must not mix the new page with old scripts.
    return FileResponse(str(p), media_type=media, headers={"Cache-Control": "no-cache"})


@app.get("/video_feed")
async def video_feed(camera: Optional[str] = Query(default=None)):
    async def frame_generator():
        # Push every new JPEG once as soon as it exists (smooth camera FPS, up to 60 FPS).
        # Unchanged frames are re-sent every 2 s only as keep-alive for reverse proxies.
        boundary = b"frame"
        last = None
        last_sent = 0.0
        while True:
            fresh = state.next_picture  # taken before looking, so a picture that arrives meanwhile is not missed
            jpg = state.detector.get_latest_jpeg(camera) if state.detector is not None else None
            now = time.monotonic()
            if jpg and (jpg is not last or (now - last_sent) >= 2.0):
                last = jpg
                last_sent = now
                yield (
                    b"--" + boundary + b"\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Cache-Control: no-cache\r\n"
                    b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                    + jpg
                    + b"\r\n"
                )
            # Looking every 3 ms instead lost pictures of fast cameras: a short sleep takes about 16 ms on Windows.
            try:
                await asyncio.wait_for(fresh.wait(), 0.5)
            except asyncio.TimeoutError:
                pass

    headers = {"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0", "Pragma": "no-cache"}
    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame", headers=headers)


@app.get("/snapshot.jpg")
async def snapshot(camera: Optional[str] = Query(default=None), clean: int = Query(default=0)):
    """`clean=1`: the camera picture itself, without zones and skeletons drawn into it (for the zone editor)."""
    jpg = None
    if state.detector is not None:
        jpg = (state.detector.get_clean_jpeg(camera) if clean else None) or state.detector.get_latest_jpeg(camera)
    headers = {"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0", "Pragma": "no-cache"}
    if not jpg:
        return StreamingResponse(iter([b""]), media_type="image/jpeg", headers=headers)
    return StreamingResponse(iter([jpg]), media_type="image/jpeg", headers=headers)


@app.get("/camera_tile.jpg")
async def camera_tile(camera: str = Query(...), since: int = Query(default=-1)):
    """Small live picture of one camera for the grid view; 204 while nothing newer than `since` was drawn."""
    det = state.detector
    names = det.get_camera_names() if det is not None else []
    jpg, seq = det.get_camera_view_jpeg(names.index(camera)) if camera in names else (None, -1)
    if jpg is None or seq == since:
        return Response(status_code=204)
    return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Frame-Seq": str(seq)})


@app.websocket("/ws/mobile")
async def ws_mobile(websocket: WebSocket):
    tok = websocket.headers.get("x-device-token") or websocket.cookies.get("ghost_device")
    dev = state.check_device_token(tok)
    if dev is None and state.device_mgr is not None:
        # Browsers cannot set WebSocket headers -> short-lived ticket from POST /api/mobile/ticket.
        dev = state.device_mgr.verify_media_ticket(websocket.query_params.get("ticket"))
    if dev is None:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    dev_id = dev["id"]
    state.mobile_ws_clients[websocket] = dev_id
    if state.device_mgr is not None:
        state.device_mgr.set_online(dev_id, True)
        state.broadcast_devices_sync()
    try:
        store_name = state.config_store.load().get("store_name", "Mağaza") if state.config_store else "Mağaza"
        await websocket.send_text(
            json.dumps(
                {
                    "type": "init",
                    "store_name": store_name,
                    "device_name": dev["name"],
                    "alerts": [a for a in state.detector.alerts_history if a.get("level", "alarm") != "suspect"][:30]
                    if state.detector else [],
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
        state.mobile_ws_clients.pop(websocket, None)
        if state.device_mgr is not None:
            state.device_mgr.set_online(dev_id, False)
            state.broadcast_devices_sync()


@app.websocket("/ws/alerts")
async def ws_alerts(websocket: WebSocket):
    is_local = state.is_local_request(websocket)
    provided = (
        websocket.headers.get("x-ghost-token")
        or (websocket.cookies.get("ghost_admin") if is_local and not state.panel_locked() else None)
    )
    rbac_tok = websocket.headers.get("x-rbac-token") or websocket.cookies.get("ghost_rbac")
    rbac_sess = state.rbac.verify_session(rbac_tok) if state.rbac is not None else None
    is_admin = state.check_admin_token(provided)
    authed = is_admin or (rbac_sess is not None and not rbac_sess.get("must_change_password"))
    if not authed:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    state.ws_clients.add(websocket)
    try:
        if state.detector is not None:
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "init",
                        "alerts": state.detector.alerts_history,
                        "devices": state.current_pair_info() if is_admin or rbac_sess.get("role") == "admin" else {},
                        "stats": {
                            **state.detector.stats,
                            "version": APP_VERSION,
                            "camera_names": state.detector.get_camera_names(),
                            "camera_statuses": state.detector.get_camera_statuses(),
                        },
                    },
                    ensure_ascii=False,
                )
            )
        while True:
            await asyncio.sleep(0.8)
            if state.detector is not None:
                cached_statuses = state.detector.stats.get("camera_statuses")
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "stats",
                            "data": {
                                **state.detector.stats,
                                "version": APP_VERSION,
                                "camera_names": state.detector.get_camera_names(),
                                "camera_statuses": cached_statuses if cached_statuses is not None else state.detector.get_camera_statuses(),
                            },
                        },
                        ensure_ascii=False,
                    )
                )
    except WebSocketDisconnect:
        pass
    finally:
        state.ws_clients.discard(websocket)


if __name__ == "__main__":
    state.active_port = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("GHOST_PORT", "8080"))
    bind_host = os.environ.get("GHOST_BIND_HOST", "0.0.0.0")
    run_at_full_speed()
    # Threads take turns every 0.5 ms instead of 5: the live view does not have to wait for the analysis at every step.
    sys.setswitchinterval(0.0005)
    # An open panel holds a picture stream and a websocket: without a limit the server would wait for them for ever.
    cfg_u = uvicorn.Config(app, host=bind_host, port=state.active_port, log_level="warning", timeout_graceful_shutdown=1)
    state.uvicorn_server = uvicorn.Server(cfg_u)
    state.uvicorn_server.run()
    # The server has shut down cleanly. Exit without interpreter finalization: OpenVINO / ONNX Runtime worker
    # threads still alive at that point can abort the process (SIGABRT, seen on Linux / Python 3.12), which
    # the Windows service supervisor would report as a crash.
    graphics.leaving()
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(state.exit_code)
