"""Shared Typed Server Runtime State & RBAC/Broadcast Helpers for FastAPI Routers."""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import Request, WebSocket
from fastapi.responses import JSONResponse

from app_storage import ConfigStore
from auth_rbac import LOOPBACK_CLIENT, RBACAuditManager
from backup_restore import BackupRestoreManager
from calibration_advisor import CalibrationAdvisor
from detector import DetectorConfig, ShopliftingDetector
from detector_models import migrate_model_path
from fleet_manager import MultiStoreFleetManager
from health_monitor import MissedEventStore
from mobile_bridge import CloudflareTunnelManager, FirebasePushBridge
from ops_scheduler import EdgeOpsScheduler
from system_setup import PairedDeviceManager, get_hardware_id, get_local_lan_ip
from update_manager import UpdateRollbackManager
from video_lab import VideoLabManager


_LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1")


def is_loopback_request(request_or_ws: Any) -> bool:
    """True only for requests made on the store PC itself (not via LAN or Cloudflare tunnel)."""
    try:
        host = request_or_ws.client.host if request_or_ws.client else ""
    except AttributeError:
        host = ""
    # cloudflared connects from 127.0.0.1, so tunnel traffic is recognised by Cloudflare headers.
    try:
        hdrs = request_or_ws.headers
        if hdrs.get("cf-connecting-ip") or hdrs.get("cf-ray"):
            return False
    except AttributeError:
        pass
    return host in _LOOPBACK_HOSTS


def client_ip_of(request: Request) -> str:
    """Best-effort client identity for login throttling."""
    if is_loopback_request(request):
        return LOOPBACK_CLIENT
    cf_ip = request.headers.get("cf-connecting-ip", "").strip()
    if cf_ip:
        return cf_ip
    return request.client.host if request.client else "unknown"


class ServerRuntimeState:
    """Centralized dependency container shared across all modular FastAPI routers."""

    def __init__(self) -> None:
        self.started_ts: float = time.time()
        self.loop_ref: Optional[asyncio.AbstractEventLoop] = None
        self.ws_clients: Set[WebSocket] = set()
        self.mobile_ws_clients: Dict[WebSocket, str] = {}
        self.detector: Optional[ShopliftingDetector] = None
        self.config_store: Optional[ConfigStore] = None
        self.device_mgr: Optional[PairedDeviceManager] = None
        self.ops_scheduler: Optional[EdgeOpsScheduler] = None
        self.tunnel_mgr: Optional[CloudflareTunnelManager] = None
        self.firebase_bridge: Optional[FirebasePushBridge] = None
        self.rbac: Optional[RBACAuditManager] = None
        self.backup_mgr: Optional[BackupRestoreManager] = None
        self.update_mgr: Optional[UpdateRollbackManager] = None
        self.calibration_advisor: Optional[CalibrationAdvisor] = None
        self.missed_store: Optional[MissedEventStore] = None
        self.video_lab: Optional[VideoLabManager] = None
        self.fleet_mgr: Optional[MultiStoreFleetManager] = None
        self.data_dirs: Dict[str, Path] = {}
        self.api_token: str = ""
        self.uvicorn_server: Any = None
        self.active_port: int = 8080
        self.hw_profile_cache: Optional[Dict[str, Any]] = None
        self.logger: Any = None

    def check_admin_token(self, provided: Optional[str]) -> bool:
        if not self.api_token or not provided:
            return False
        return secrets.compare_digest(str(provided).strip(), self.api_token)

    def check_device_token(self, provided: Optional[str]) -> Optional[Dict[str, Any]]:
        if self.device_mgr is None or not provided:
            return None
        return self.device_mgr.verify_device_token(provided)

    @staticmethod
    def rbac_token_from(request: Request) -> Optional[str]:
        return (
            request.headers.get("X-RBAC-Token")
            or request.cookies.get("ghost_rbac")
            or request.query_params.get("rbac_token")
        )

    def get_raw_rbac_session(self, request: Request) -> Optional[Dict[str, Any]]:
        """Session even if a password change is pending (only for /api/auth/* endpoints)."""
        if self.rbac is None:
            return None
        return self.rbac.verify_session(self.rbac_token_from(request))

    def get_rbac_session(self, request: Request) -> Optional[Dict[str, Any]]:
        """Session usable for access control: refused while a password change is pending."""
        sess = self.get_raw_rbac_session(request)
        if sess is None or sess.get("must_change"):
            return None
        return sess

    def require_admin_session(self, request: Request) -> tuple[Optional[Dict[str, Any]], Optional[JSONResponse]]:
        sess = self.get_rbac_session(request)
        if sess is None:
            return None, JSONResponse({"ok": False, "error": "Yönetici oturumu gereklidir."}, status_code=401)
        if sess.get("role") != "admin":
            return None, JSONResponse({"ok": False, "error": "Bu işlem için Yönetici (admin) yetkisi gereklidir."}, status_code=403)
        return sess, None

    def actor_info(self, request: Request) -> tuple[str, str]:
        sess = self.get_rbac_session(request)
        if sess is not None:
            return str(sess["username"]), str(sess["role"])
        dev_tok = (
            request.headers.get("X-Device-Token")
            or request.query_params.get("device_token")
            or request.cookies.get("ghost_device")
        )
        dev = self.check_device_token(dev_tok)
        if dev is not None:
            return str(dev.get("name") or "Mobil Personel"), "staff"
        return "yerel_konsol", "local"

    def audit(self, request: Request, action: str, target: str = "", summary: str = "", details: Optional[Dict[str, Any]] = None) -> None:
        if self.rbac is None:
            return
        actor, role = self.actor_info(request)
        self.rbac.record_audit(actor=actor, role=role, action=action, target=target, summary=summary, details=details)

    @staticmethod
    def build_detector_config(saved: Dict[str, Any], alerts_dir: str) -> DetectorConfig:
        return DetectorConfig(
            source=str(saved.get("source", "0")),
            camera_name=str(saved.get("camera_name", "Kamera 1")),
            model_path=migrate_model_path(saved.get("model_path")),
            mode=str(saved.get("mode", "pose")),
            sensitivity=float(saved.get("sensitivity", 0.65)),
            conf_threshold=float(saved.get("conf_threshold", 0.30)),
            nms_iou=float(saved.get("nms_iou", 0.50)),
            agnostic_nms=bool(saved.get("agnostic_nms", True)),
            tta_mode=str(saved.get("tta_mode", "off")),
            imgsz=int(saved.get("imgsz", 448)),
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
            notify_from=str(saved.get("notify_from", "09:00")),
            notify_until=str(saved.get("notify_until", "22:00")),
            email_sender=str(saved.get("email_sender", "")),
            email_password=str(saved.get("email_password", "")),
            email_receiver=str(saved.get("email_receiver", "")),
            smtp_server=str(saved.get("smtp_server", "")),
            smtp_port=int(saved.get("smtp_port", 587)),
            loiter_seconds=max(5.0, float(saved.get("loiter_seconds", 60.0))),
            alerts_dir=alerts_dir,
            extra_cameras=str(saved.get("extra_cameras", "")),
            performance_profile=str(saved.get("performance_profile", "balanced")),
            focus_zoom_enabled=bool(saved.get("focus_zoom_enabled", True)),
            fall_detection_enabled=bool(saved.get("fall_detection_enabled", True)),
            heatmap_enabled=bool(saved.get("heatmap_enabled", False)),
        )

    def current_pair_info(self) -> Dict[str, Any]:
        if self.device_mgr is None:
            return {"devices": [], "device_count": 0}
        t_url = self.tunnel_mgr.public_url if (self.tunnel_mgr and self.tunnel_mgr.running) else ""
        return self.device_mgr.get_pair_info(self.active_port, tunnel_url=t_url, store_id=get_hardware_id())

    async def broadcast_admin(self, payload: Dict[str, Any]) -> None:
        dead: List[WebSocket] = []
        text = json.dumps(payload, ensure_ascii=False)
        for ws in list(self.ws_clients):
            try:
                await ws.send_text(text)
            except (RuntimeError, OSError):
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)

    async def broadcast_all(self, payload: Dict[str, Any]) -> None:
        await self.broadcast_admin(payload)
        dead_m: List[WebSocket] = []
        text = json.dumps(payload, ensure_ascii=False)
        for ws in list(self.mobile_ws_clients.keys()):
            try:
                await ws.send_text(text)
            except (RuntimeError, OSError):
                dead_m.append(ws)
        for ws in dead_m:
            dev_id = self.mobile_ws_clients.pop(ws, None)
            if dev_id and self.device_mgr is not None:
                self.device_mgr.set_online(dev_id, False)

    def broadcast_alert_sync(self, event: Dict[str, Any]) -> None:
        if self.loop_ref is not None:
            asyncio.run_coroutine_threadsafe(self.broadcast_all({"type": "alert", "data": event}), self.loop_ref)
        if self.firebase_bridge is not None and self.firebase_bridge.configured and self.device_mgr is not None:
            lan_url = f"http://{get_local_lan_ip()}:{self.active_port}"
            t_url = self.tunnel_mgr.public_url if (self.tunnel_mgr and self.tunnel_mgr.running) else ""
            sname = self.config_store.load().get("store_name", "Mağaza") if self.config_store else "Mağaza"
            self.firebase_bridge.send_alert_async(
                fcm_tokens=self.device_mgr.get_all_fcm_tokens(),
                store_id=get_hardware_id(),
                store_name=sname,
                alert=event,
                lan_url=lan_url,
                tunnel_url=t_url,
                feed_key=self.device_mgr.feed_key,
            )

    def broadcast_video_ready_sync(self, event: Dict[str, Any]) -> None:
        # Phones on the local websocket get the live update...
        if self.loop_ref is not None:
            asyncio.run_coroutine_threadsafe(
                self.broadcast_all(
                    {
                        "type": "video_ready",
                        "id": str(event.get("id", "")),
                        "video_status": str(event.get("video_status", "ready")),
                        "video_duration_sec": float(event.get("video_duration_sec", 0.0)),
                    }
                ),
                self.loop_ref,
            )
        # ...and locked phones on 4G/5G get a silent FCM data push so the finished 10s clip downloads.
        if self.firebase_bridge is not None and self.firebase_bridge.configured and self.device_mgr is not None:
            self.firebase_bridge.send_clip_ready_async(
                fcm_tokens=self.device_mgr.get_all_fcm_tokens(),
                store_id=get_hardware_id(),
                event=event,
                feed_key=self.device_mgr.feed_key,
            )

    def broadcast_devices_sync(self) -> None:
        if self.loop_ref is None or self.device_mgr is None:
            return
        info = self.current_pair_info()
        asyncio.run_coroutine_threadsafe(self.broadcast_admin({"type": "devices", "data": info}), self.loop_ref)

    def on_tunnel_url_ready(self, public_url: str) -> None:
        self.broadcast_devices_sync()
        if self.firebase_bridge is not None and self.firebase_bridge.configured and self.device_mgr is not None:
            sname = self.config_store.load().get("store_name", "Mağaza") if self.config_store else "Mağaza"
            self.firebase_bridge.sync_tunnel_url_async(self.device_mgr.feed_key, public_url, store_name=sname)


state = ServerRuntimeState()
