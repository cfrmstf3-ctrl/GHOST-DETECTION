"""
Ghost Detection v2.1.0 - Local FastAPI + WebSocket + MJPEG AI Server
Binds strictly to 127.0.0.1:8765 and serves the native Win32 C++ desktop UI.
Security:
  - No wildcard CORS (local desktop client only).
  - 32-byte random API token stored DPAPI-encrypted under %ProgramData%\\Ghost Detection\\config\\.
  - Every endpoint except /health requires header `X-Ghost-Token` (HTTP 401 otherwise).
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
import secrets
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set

import uvicorn
from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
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

loop_ref: asyncio.AbstractEventLoop | None = None
ws_clients: Set[WebSocket] = set()
detector: ShopliftingDetector | None = None
config_store: ConfigStore | None = None
_api_token: str = ""
_uvicorn_server: Any = None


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
        clip_pre_seconds=15,
        clip_post_seconds=15,
        clip_fps=8,
        jpeg_quality=60,
        save_face_crops=bool(saved.get("save_face_crops", False)),
        telegram_bot_token=str(saved.get("telegram_bot_token", "")),
        telegram_chat_id=str(saved.get("telegram_chat_id", "")),
        alerts_dir=alerts_dir,
        extra_cameras=str(saved.get("extra_cameras", "")),
    )


def _check_token(provided: Optional[str]) -> bool:
    if not _api_token or not provided:
        return False
    return secrets.compare_digest(str(provided).strip(), _api_token)


def broadcast_alert_sync(event: Dict[str, Any]) -> None:
    if loop_ref is None:
        return
    asyncio.run_coroutine_threadsafe(_broadcast({"type": "alert", "data": event}), loop_ref)


async def _broadcast(payload: Dict[str, Any]) -> None:
    dead: List[WebSocket] = []
    text = json.dumps(payload, ensure_ascii=False)
    for ws in list(ws_clients):
        try:
            await ws.send_text(text)
        except Exception:
            dead.append(ws)
    for ws in dead:
        ws_clients.discard(ws)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global loop_ref, detector, config_store, _api_token
    loop_ref = asyncio.get_running_loop()
    dirs = ensure_data_dirs()
    logger = get_engine_logger()
    _api_token = load_or_create_api_token()
    config_store = ConfigStore()
    saved = config_store.load()

    # Auto-discover DirectShow 0..7 webcams in parallel on first run (never asks RTSP/model on first launch!)
    no_auto = os.environ.get("GHOST_NO_AUTOSTART", "0").strip() == "1"
    if not no_auto and not saved.get("cameras_discovered", False):
        found = discover_local_cameras(max_index=8, timeout_sec=1.5)
        if found:
            saved["source"] = found[0]["source"]
            saved["camera_name"] = found[0]["name"]
            if len(found) > 1:
                saved["extra_cameras"] = "\n".join(f"{c['name']} | {c['source']}" for c in found[1:])
            logger.info("Otomatik kamera taramasi: %d kamera bulundu (%s)", len(found), [c["name"] for c in found])
        else:
            logger.info("Otomatik kamera taramasi: takili USB kamera bulunamadi, varsayilan kaynak korunuyor.")
        saved["cameras_discovered"] = True
        saved["first_run_done"] = True
        config_store.save(saved)
    elif not config_store.path.is_file():
        config_store.save(saved)

    cfg = _build_detector_config(saved, alerts_dir=str(dirs["alerts"]))
    logger.info("Sunucu baslatiliyor (v%s, 127.0.0.1, tek-ag=%s, imgsz=%d)", APP_VERSION, cfg.model_path, cfg.imgsz)
    detector = ShopliftingDetector(cfg, on_alert=broadcast_alert_sync)
    if not no_auto:
        detector.start()
    yield
    if detector is not None:
        detector.stop()
    logger.info("Sunucu kapandi (v%s).", APP_VERSION)


app = FastAPI(title="Ghost Detection AI Engine", version=APP_VERSION, lifespan=lifespan)


@app.middleware("http")
async def local_token_auth_middleware(request: Request, call_next):
    if request.url.path == "/health":
        return await call_next(request)
    provided = request.headers.get("X-Ghost-Token") or request.query_params.get("token")
    if not _check_token(provided):
        return JSONResponse({"ok": False, "error": "Yetkisiz istek (gecersiz veya eksik X-Ghost-Token)"}, status_code=401)
    return await call_next(request)


class ShelfPayload(BaseModel):
    camera_name: str = "Kamera 1"
    x1: Optional[float] = None
    y1: Optional[float] = None
    x2: Optional[float] = None
    y2: Optional[float] = None
    points: Optional[List[List[float]]] = None


class ZonePayload(BaseModel):
    camera_name: str = "Kamera 1"
    kind: str = "exclude"  # "exclude" | "cashier" | "aisle"
    polygons: List[List[List[float]]] = []


class FeedbackPayload(BaseModel):
    verdict: str  # "confirmed" | "caught" | "false_alarm"


class CameraProbePayload(BaseModel):
    source: str
    camera_name: Optional[str] = None
    save_if_ok: bool = False


class CameraRetryPayload(BaseModel):
    camera_name: str = ""


class PartialConfigPayload(BaseModel):
    """Partial update payload: only non-None fields are merged into persistent config."""

    first_run_done: Optional[bool] = None
    cameras_discovered: Optional[bool] = None
    source: Optional[str] = None
    camera_name: Optional[str] = None
    model_path: Optional[str] = None
    mode: Optional[str] = None
    sensitivity: Optional[float] = None
    sensitivity_tier: Optional[str] = None  # "low" | "medium" | "high"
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
    }


@app.get("/stats")
async def get_stats():
    if detector is None:
        return {"version": APP_VERSION}
    out = dict(detector.stats)
    out["version"] = APP_VERSION
    out["camera_names"] = detector.get_camera_names()
    out["camera_statuses"] = detector.get_camera_statuses()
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
    """Test a single pasted address (0, rtsp://..., video file) for up to 3s without touching active streams."""
    res = probe_source(payload.source, timeout_sec=3.0)
    if not res.get("ok"):
        return {"ok": False, "error": "Goruntu gelmedi"}
    if payload.save_if_ok and detector is not None and config_store is not None:
        cur = config_store.load()
        src = payload.source.strip()
        cname = (payload.camera_name or "").strip()
        # Replace offline primary or append as next camera without dropping healthy ones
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
    return {
        "ok": ok,
        "config": ConfigStore.public_view(merged),
        "stats": detector.stats,
    }


@app.get("/telemetry")
async def get_telemetry():
    if detector is None:
        return {}
    return {
        "version": APP_VERSION,
        "hardware": detector.load_balancer.sample(),
        "watchdog": detector.watchdog.summary(),
        "event_bus": detector.event_bus.info(),
        "stage_ms": detector.stats.get("stage_ms", {}),
        "clip_queue": {
            "active": detector.clip_queue.active_count,
            "pending": detector.clip_queue.pending_count,
        },
        "native_cpp_dll": detector.stats.get("native_cpp_dll", False),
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


@app.post("/alerts/{alert_id}/feedback")
async def alert_feedback(alert_id: str, payload: FeedbackPayload):
    if detector is None:
        return {"ok": False, "error": "Detector not initialized"}
    res = detector.record_alert_feedback(alert_id, payload.verdict)
    if res is None:
        return {"ok": False, "error": "Alert bulunamadi veya gecersiz verdict"}
    return {"ok": True, "feedback": res}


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


@app.post("/test-alert")
async def test_alert():
    if detector is None:
        return {"ok": False}
    event = detector.trigger_test_alert()
    return {"ok": True, "event": event}


@app.post("/shutdown")
async def shutdown_engine():
    """Graceful token-authenticated shutdown invoked by the Win32 UI on exit."""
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
            await asyncio.sleep(0.10)  # Matches <=10 JPEG/s preview render cap

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/snapshot.jpg")
async def snapshot(camera: Optional[str] = Query(default=None)):
    jpg = detector.get_latest_jpeg(camera) if detector else None
    if not jpg:
        return StreamingResponse(iter([b""]), media_type="image/jpeg")
    return StreamingResponse(iter([jpg]), media_type="image/jpeg")


@app.websocket("/ws/alerts")
async def ws_alerts(websocket: WebSocket):
    provided = websocket.headers.get("x-ghost-token") or websocket.query_params.get("token")
    if not _check_token(provided):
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
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    cfg_u = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    _uvicorn_server = uvicorn.Server(cfg_u)
    _uvicorn_server.run()
