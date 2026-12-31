"""Health, Diagnostics, Telemetry & Operations Router."""

from __future__ import annotations

import asyncio
import os
import signal
import threading
import time
from typing import Any, Dict

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from camera_trial import ANSWER_SEC, ENOUGH, TRIES
from clip_ai import WAIT_SEC as CLIP_WAIT_SEC
from health_monitor import build_service_health, run_step_by_step_diagnostics
from server_state import state
from system_setup import profile_hardware
from version import APP_VERSION

router = APIRouter()


@router.get("/health")
async def health():
    err = None
    st: Dict[str, Any] = {}
    det = state.detector
    if det is not None:
        st = dict(det.stats)
        err = st.get("error")
        if not err and not st.get("model_loaded") and not det._model_loading:
            err = "AI modeli yuklenmedi."
        elif not err and st.get("running") and not st.get("camera_connected"):
            cam_err = next((s.camera.error for s in det.slots if s.camera.error), None)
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
        "setup_completed": bool(state.config_store.load().get("setup_completed", False)) if state.config_store else False,
    }


@router.get("/api/health/detailed")
async def api_health_detailed():
    cfg = state.config_store.load() if state.config_store else {}
    return build_service_health(
        detector=state.detector,
        config=cfg,
        data_root=state.data_dirs.get("root", os.getcwd()),
        tunnel_status=state.tunnel_mgr.status() if state.tunnel_mgr else {},
        firebase_status=state.firebase_bridge.status() if state.firebase_bridge else {},
        started_ts=state.started_ts,
    )


@router.get("/api/diagnostics")
async def api_diagnostics():
    cfg = state.config_store.load() if state.config_store else {}
    return run_step_by_step_diagnostics(
        detector=state.detector,
        config=cfg,
        data_root=state.data_dirs.get("root", os.getcwd()),
        tunnel_status=state.tunnel_mgr.status() if state.tunnel_mgr else {},
        port=state.active_port,
    )


@router.get("/stats")
async def get_stats():
    det = state.detector
    if det is None:
        return {"version": APP_VERSION}
    out = dict(det.stats)
    out["version"] = APP_VERSION
    out["camera_names"] = det.get_camera_names()
    out["camera_statuses"] = det.get_camera_statuses()
    out["devices"] = state.current_pair_info()
    return out


@router.get("/telemetry")
async def get_telemetry():
    det = state.detector
    if det is None:
        return {}
    return {
        "version": APP_VERSION,
        "hardware": det.load_balancer.sample(),
        "host_profile": state.hw_profile_cache or profile_hardware(),
        "watchdog": det.watchdog.summary(),
        "event_bus": det.event_bus.info(),
        "stage_ms": det.stats.get("stage_ms", {}),
        "clip_queue": {
            "active": det.clip_queue.active_count,
            "pending": det.clip_queue.pending_count,
        },
        "native_cpp_dll": det.stats.get("native_cpp_dll", False),
        "calibration": det.calibrator.summary(),
    }


@router.get("/fsm")
async def get_fsm_states():
    det = state.detector
    if det is None:
        return {"tracks": {}}
    return {
        "tracks": {
            str(tid): {
                "state": st.intake.last_zone_label,
                "source": st.intake.source,
                "outside_sec": round(st.intake.outside_duration, 2),
            }
            for tid, st in det.tracks.items()
        }
    }


@router.get("/api/ops/status")
async def api_ops_status():
    return state.ops_scheduler.summary() if state.ops_scheduler else {}


@router.post("/api/ops/cleanup-now")
async def api_ops_cleanup_now(request: Request):
    if state.ops_scheduler is None:
        return {"ok": False}
    res = await asyncio.to_thread(state.ops_scheduler.run_kvkk_cleanup)
    state.audit(request, "ops.kvkk_cleanup", summary=f"KVKK temizligi: {res.get('deleted_files', 0)} dosya")
    return {"ok": True, **res}


@router.post("/api/ops/heartbeat-now")
async def api_ops_heartbeat_now():
    if state.ops_scheduler is None:
        return {"ok": False}
    return {"ok": True, **await asyncio.to_thread(state.ops_scheduler.send_heartbeat)}


@router.post("/api/ops/check-update")
async def api_ops_check_update():
    if state.ops_scheduler is None:
        return {"ok": False}
    return await asyncio.to_thread(state.ops_scheduler.check_silent_update)


@router.get("/api/pilot/preflight")
@router.post("/api/pilot/preflight")
async def api_pilot_preflight(check_network: bool = True):
    """1-click 5-second pilot store site readiness audit (cameras, AI speed, VLM Hub, Telegram roles, KVKK)."""
    from pilot_store_features import run_pilot_preflight_diagnostics

    cfg = state.config_store.load() if state.config_store else {}
    return await asyncio.to_thread(
        run_pilot_preflight_diagnostics,
        detector=state.detector,
        config=cfg,
        check_network=bool(check_network),
    )


class CameraTrialPayload(BaseModel):
    camera_name: str
    caught: int = Field(ge=0, le=TRIES)


@router.get("/api/camera-trial")
async def api_camera_trials():
    det = state.detector
    return {
        "now": time.time(),
        "tries": TRIES,
        "wait": ANSWER_SEC + (CLIP_WAIT_SEC if det is not None and det.clip_checks.open else 0.0),
        "results": det.camera_trials.results() if det is not None else {},
    }


@router.get("/api/camera-trial/noticed")
async def api_camera_trial_noticed(camera: str, since: float):
    """What the staff has been told about this camera since then, as (when it happened, level)."""
    det = state.detector
    return {"now": time.time(), "noticed": det.camera_trials.since(camera, since) if det is not None else []}


@router.post("/api/camera-trial")
async def api_camera_trial_save(payload: CameraTrialPayload, request: Request):
    det = state.detector
    if det is None or payload.camera_name not in det.get_camera_names():
        return JSONResponse({"ok": False, "error": "Deneme kaydedilemedi."}, status_code=400)
    det.camera_trials.save(payload.camera_name, payload.caught)
    state.audit(request, "camera.trial", summary=f"Kamera denemesi {payload.camera_name}: {payload.caught}/{TRIES}")
    return {"ok": True, "enough": payload.caught >= ENOUGH}


# With this exit code the Windows service (service_host.cpp) stops too; after any other end it starts the engine again.
EXIT_CLOSED_BY_USER = 64


def _leave(exit_code: int) -> None:
    """Let go of the cameras, then end the server. A camera driver that never answers gets ten seconds."""
    state.exit_code = exit_code

    def _deferred_exit() -> None:
        time.sleep(0.15)  # the answer to this request goes out first
        limit = threading.Timer(10.0, os._exit, args=(exit_code,))
        limit.daemon = True
        limit.start()
        if state.detector is not None:
            try:
                state.detector.stop()
            except (OSError, RuntimeError):
                pass
        if state.uvicorn_server is not None:
            state.uvicorn_server.should_exit = True
        else:
            os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=_deferred_exit, daemon=True).start()


@router.post("/shutdown")
async def shutdown_engine(request: Request):
    state.audit(request, "engine.shutdown", summary="Duzgun kapatma istegi")
    if state.logger:
        state.logger.info("Arayuzden duzgun kapatma (/shutdown) istegi alindi.")
    _leave(0)
    return {"ok": True, "status": "shutting_down"}


@router.post("/api/app/close")
async def close_app(request: Request):
    """"Programi kapat" in the settings. The desktop icon or the next start of Windows opens it again."""
    if not state.is_local_request(request):
        return JSONResponse({"ok": False, "error": "Program yalnızca kurulu olduğu bilgisayardan kapatılabilir."}, status_code=403)
    state.audit(request, "app.close", summary="Program panelden kapatildi")
    if state.logger:
        state.logger.info("Program panelden kapatildi.")
    _leave(EXIT_CLOSED_BY_USER)
    return {"ok": True}
