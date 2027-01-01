"""Shared Typed Server Runtime State & RBAC/Broadcast Helpers for FastAPI Routers."""

from __future__ import annotations

import asyncio
import json
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import Request, WebSocket
from fastapi.responses import JSONResponse

from app_storage import ConfigStore
from auth_rbac import DEFAULT_ADMIN_USER, INITIAL_CREDENTIALS_FILE, RBACAuditManager, read_initial_credentials
from backup_restore import BackupRestoreManager
from calibration_advisor import CalibrationAdvisor
from detector import DetectorConfig, ShopliftingDetector
from smart_analytics import resolve_performance_profile
from fleet_manager import MultiStoreFleetManager
from health_monitor import MissedEventStore
from license_manager import LicenseLedger, evaluate_license_state
from mobile_bridge import CloudflareTunnelManager, FirebasePushBridge
from ops_scheduler import EdgeOpsScheduler, tell_hub_about_evidence, upload_evidence_to_hub_async
from system_setup import PairedDeviceManager, get_hardware_id, get_local_lan_ip
from update_manager import UpdateRollbackManager
from video_lab import VideoLabManager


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
        self.telegram_bot: Any = None
        self.rbac: Optional[RBACAuditManager] = None
        self.license_ledger: Optional[LicenseLedger] = None
        self.backup_mgr: Optional[BackupRestoreManager] = None
        self.update_mgr: Optional[UpdateRollbackManager] = None
        self.calibration_advisor: Optional[CalibrationAdvisor] = None
        self.missed_store: Optional[MissedEventStore] = None
        self.video_lab: Optional[VideoLabManager] = None
        self.fleet_mgr: Optional[MultiStoreFleetManager] = None
        self.data_dirs: Dict[str, Path] = {}
        self.api_token: str = ""
        self.uvicorn_server: Any = None
        self.exit_code: int = 0
        self.active_port: int = 8080
        self.hw_profile_cache: Optional[Dict[str, Any]] = None
        self.logger: Any = None
        self.license_state: Dict[str, Any] = {}
        self._license_lock = threading.Lock()
        self.autostart_enabled: bool = True
        self.next_picture = asyncio.Event()  # set when the next live picture is ready; every picture gets a new one
        self._lock_seen: tuple[Any, bool] = (None, False)  # state of the two files `panel_locked` depends on, and its answer
        self._views: Dict[tuple[str, str], float] = {}

    def new_picture_sync(self) -> None:
        """The engine has a new live picture: wake the open streams."""
        if self.loop_ref is not None:
            try:
                self.loop_ref.call_soon_threadsafe(self._wake_streams)
            except RuntimeError:  # the server is closing
                pass

    def _wake_streams(self) -> None:
        ready, self.next_picture = self.next_picture, asyncio.Event()
        ready.set()

    def check_admin_token(self, provided: Optional[str]) -> bool:
        if not self.api_token or not provided:
            return False
        return secrets.compare_digest(str(provided).strip(), self.api_token)

    def check_device_token(self, provided: Optional[str]) -> Optional[Dict[str, Any]]:
        if self.device_mgr is None or not provided:
            return None
        return self.device_mgr.verify_device_token(provided)

    def get_rbac_session(self, request: Request) -> Optional[Dict[str, Any]]:
        if self.rbac is None:
            return None
        # Session tokens are accepted only from headers/cookies, never the URL (proxy/history logs).
        tok = request.headers.get("X-RBAC-Token") or request.cookies.get("ghost_rbac")
        return self.rbac.verify_session(tok)

    @staticmethod
    def is_local_request(request: Request | WebSocket) -> bool:
        """True only for what this PC asks itself: not through the cloudflared tunnel, and by an address of its own. A page on
        the internet can let its name lead to 127.0.0.1, and the shop's browser would open the panel to it ("DNS rebinding")."""
        if request.headers.get("cf-connecting-ip") or request.headers.get("cf-ray"):
            return False
        here = ("127.0.0.1", "::1", "localhost")
        host = request.client.host if request.client else ""
        return host in (*here, "::ffff:127.0.0.1") and request.url.hostname in here

    @staticmethod
    def client_ip(request: Request) -> str:
        """Real client IP; trusts CF-Connecting-IP only when the hop is the local cloudflared process."""
        host = request.client.host if request.client else ""
        if host in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            fwd = request.headers.get("cf-connecting-ip", "").strip()
            if fwd:
                return fwd[:64]
        return host

    def require_admin_session(self, request: Request) -> tuple[Optional[Dict[str, Any]], Optional[JSONResponse]]:
        sess = self.get_rbac_session(request)
        if sess is None:
            return None, JSONResponse({"ok": False, "error": "Yönetici oturumu gereklidir."}, status_code=401)
        if sess.get("role") != "admin":
            return None, JSONResponse({"ok": False, "error": "Bu işlem için Yönetici (admin) yetkisi gereklidir."}, status_code=403)
        if sess.get("must_change_password"):
            return None, JSONResponse(
                {"ok": False, "error": "Devam etmeden önce şifrenizi değiştirmelisiniz.", "code": "must_change_password"},
                status_code=403,
            )
        return sess, None

    def admin_password_pending(self) -> bool:
        """Nobody has chosen the administrator's password yet: the one-time password of the installation still holds."""
        return self.rbac is not None and DEFAULT_ADMIN_USER in (read_initial_credentials(self.rbac.config_dir) or {})

    def panel_locked(self) -> bool:
        """The panel asks for a password on the shop's own computer too ("panel_login"). Not before the set-up is over and an
        administrator's password has been chosen: nobody could get in. Asked at every request, so the files are read only when they change."""
        if self.config_store is None or self.rbac is None:
            return False
        try:
            seen = [p.stat().st_mtime_ns if p.is_file() else 0 for p in (self.config_store.path, self.rbac.config_dir / INITIAL_CREDENTIALS_FILE)]
        except OSError:  # being replaced at this moment
            return self._lock_seen[1]
        if seen != self._lock_seen[0]:
            cfg = self.config_store.load()
            self._lock_seen = (seen, bool(cfg.get("panel_login") and cfg.get("setup_completed")) and not self.admin_password_pending())
        return self._lock_seen[1]

    def is_admin_request(self, request: Request) -> bool:
        """The panel on the shop's computer (unless it asks for a password) or a signed-in administrator; no phone and no staff account."""
        sess = self.get_rbac_session(request)
        if sess is not None:
            return sess.get("role") == "admin" and not sess.get("must_change_password")
        cookie = request.cookies.get("ghost_admin") if self.is_local_request(request) and not self.panel_locked() else None
        return self.check_admin_token(request.headers.get("X-Ghost-Token") or cookie)

    def actor_info(self, request: Request) -> tuple[str, str]:
        sess = self.get_rbac_session(request)
        if sess is not None:
            return str(sess["username"]), str(sess["role"])
        dev_tok = request.headers.get("X-Device-Token") or request.cookies.get("ghost_device")
        dev = self.check_device_token(dev_tok)
        if dev is not None:
            return str(dev.get("name") or "Mobil Personel"), "staff"
        return "yerel_konsol", "local"

    def note_view(self, request: Request, alert_id: str) -> None:
        """Who watched the video of an alert. A player asks for a video piece by piece: one line per person and quarter of an hour."""
        who, now = (self.actor_info(request)[0], alert_id), time.time()
        if now - self._views.get(who, 0.0) < 900.0:
            return
        self._views = {seen: at for seen, at in self._views.items() if now - at < 900.0}
        self._views[who] = now
        self.audit(request, "evidence.view", target=alert_id, summary="Uyarinin videosu izlendi")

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
            max_cameras=int(saved.get("license_max_cameras", 0) or 0),
            model_path=str(saved.get("model_path", "yolo26n-pose.pt")),
            mode=str(saved.get("mode", "pose")),
            sensitivity=float(saved.get("sensitivity", 0.65)),
            conf_threshold=float(saved.get("conf_threshold", 0.30)),
            nms_iou=float(saved.get("nms_iou", 0.50)),
            agnostic_nms=bool(saved.get("agnostic_nms", True)),
            tta_mode=str(saved.get("tta_mode", "off")),
            imgsz=int(saved.get("imgsz", 320)),
            # Cadence comes from the performance profile so existing installs pick up profile changes.
            process_every_n=int(resolve_performance_profile(str(saved.get("performance_profile", "balanced")))[1]["process_every_n"]),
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
            clip_ai_enabled=bool(saved.get("clip_ai_enabled", True)),
            vlm_check_enabled=bool(saved.get("vlm_check_enabled", False)),
            cloud_vlm_url=str(saved.get("cloud_vlm_url", "") or ""),
            license_key=str(saved.get("license_key", "") or ""),
            license_id=str(saved.get("license_id", "") or ""),
            hwid=str(get_hardware_id() or ""),
            clip_pre_seconds=(9 if (int(saved.get("clip_pre_seconds", 9)) == 5 and int(saved.get("clip_post_seconds", 6)) == 5) else int(saved.get("clip_pre_seconds", 9))),
            clip_post_seconds=(6 if (int(saved.get("clip_pre_seconds", 9)) == 5 and int(saved.get("clip_post_seconds", 6)) == 5) else int(saved.get("clip_post_seconds", 6))),
            clip_fps=int(saved.get("clip_fps", 8)),
            jpeg_quality=60,
            kvkk_blur_faces=bool(saved.get("kvkk_blur_faces", True)),
            retention_hours=float(saved.get("retention_hours", 48) or 48),
            confirmed_retention_days=float(saved.get("confirmed_retention_days", 180) or 180),
            tamper_alert_enabled=bool(saved.get("tamper_alert_enabled", False)),
            auto_low_light=bool(saved.get("auto_low_light", True)),
            telegram_bot_token=str(saved.get("telegram_bot_token", "")),
            telegram_chat_id=str(saved.get("telegram_chat_id", "")),
            telegram_staff_chat_ids=str(saved.get("telegram_staff_chat_ids", "") or ""),
            notify_suspects=bool(saved.get("notify_suspects", True)),
            telegram_video=bool(saved.get("telegram_video", True)),
            ad_telegram_footer=str(saved.get("ad_telegram_footer", "") or ""),
            staff_uniform_enabled=bool(saved.get("staff_uniform_enabled", False)),
            staff_uniform_color=str(saved.get("staff_uniform_color", "") or ""),
            basket_filter_enabled=bool(saved.get("basket_filter_enabled", True)),
            basket_color=str(saved.get("basket_color", "auto") or "auto"),
            avg_item_value_tl=float(saved.get("avg_item_value_tl", 350.0) or 350.0),
            alerts_dir=alerts_dir,
            extra_cameras=str(saved.get("extra_cameras", "")),
            cluster_node_index=max(0, int(saved.get("cluster_node_index", 0) or 0)),
            cluster_node_total=max(1, min(16, int(saved.get("cluster_node_total", 1) or 1))),
            mirror_cameras=str(saved.get("mirror_cameras", "") or ""),
            performance_profile=str(saved.get("performance_profile", "balanced")),
            focus_zoom_enabled=bool(saved.get("focus_zoom_enabled", True)),
            overlay_style=str(saved.get("overlay_style", "sade") or "sade"),
            fall_detection_enabled=bool(saved.get("fall_detection_enabled", True)),
            heatmap_enabled=bool(saved.get("heatmap_enabled", False)),
            fire_alert_enabled=bool(saved.get("fire_alert_enabled", False)),
            after_hours_alert_enabled=bool(saved.get("after_hours_alert_enabled", False)),
            opening_time=str(saved.get("opening_time", "08:00") or "08:00"),
            closing_time=str(saved.get("closing_time", "22:00") or "22:00"),
            loitering_seconds=float(saved.get("loitering_seconds", 45.0)),
            loiter_seconds=float(saved.get("loiter_seconds", 60.0)),
            email_sender=str(saved.get("email_sender", "") or ""),
            email_password=str(saved.get("email_password", "") or ""),
            email_receiver=str(saved.get("email_receiver", "") or ""),
            smtp_server=str(saved.get("smtp_server", "") or ""),
            smtp_port=int(saved.get("smtp_port", 587) or 587),
        )

    def remote_access_allowed(self, cfg: Optional[Dict[str, Any]] = None) -> bool:
        """Automatic remote tunnel only after setup is finished and the admin chose a password.

        A fresh install must never be reachable from the internet before its owner has secured it.
        """
        c = cfg if cfg is not None else (self.config_store.load() if self.config_store else {})
        if not c.get("setup_completed") or not c.get("cloudflare_tunnel_enabled", False):
            return False
        return not self.admin_password_pending()

    def maybe_start_tunnel(self) -> bool:
        if self.tunnel_mgr is None or self.tunnel_mgr.running or not self.remote_access_allowed():
            return False
        if not self.tunnel_mgr.find_binary():
            return False
        saved = self.config_store.load() if self.config_store else {}
        self.tunnel_mgr.start(
            self.active_port,
            str(saved.get("cloudflare_tunnel_token", "")),
            str(saved.get("cloudflare_custom_url", "")),
        )
        return True

    def auto_calibrate(self) -> Dict[str, Any]:
        """Bounded per-camera threshold update from staff feedback + reported missed thefts (14 days)."""
        if self.calibration_advisor is None or self.config_store is None:
            return {"applied": False}
        if not self.config_store.load().get("auto_calibration_enabled", True):
            return {"applied": False, "reason": "disabled"}
        missed: Dict[str, int] = {}
        if self.missed_store is not None:
            cutoff = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 14 * 86400))
            for ev in self.missed_store.list_events():
                if str(ev.get("utc", "")) >= cutoff:
                    cam = str(ev.get("camera_name") or "Kamera 1")
                    missed[cam] = missed.get(cam, 0) + 1
        res = self.calibration_advisor.auto_apply(missed)
        if res.get("applied") and self.rbac is not None:
            self.rbac.record_audit("otomatik", "system", "calibration.auto_apply", target=str(res.get("revision_id", "")),
                                   summary="Kamera eşikleri personel geri bildirimine göre sınırlı adımla güncellendi")
        return res

    def apply_license_state(self) -> Dict[str, Any]:
        """Re-evaluate the license; stop analysis when expired or revoked, (re)start it once valid again."""
        with self._license_lock:
            cfg = self.config_store.load() if self.config_store else {}
            st = evaluate_license_state(cfg)
            prev_active = self.license_state.get("active")
            self.license_state = st
            if self.detector is not None:
                if not st["active"] and self.detector.running:
                    if self.logger:
                        self.logger.warning("Lisans gecersiz (%s): analiz durduruldu.", st["reason"])
                    self.detector.stop()
                    why = {"revoked": "Satıcınız lisansınızı iptal etti", "expired": "Lisansınızın süresi doldu"}.get(st["reason"], "Geçerli bir lisans yok")
                    self.tell_owner(f"{why}. Ghost Detection artık kameraları izlemiyor. Yeni anahtarı panelden girin: Ayarlar > Lisans gir.")
                elif st["active"] and not self.detector.running and self.autostart_enabled and prev_active is False:
                    if self.logger:
                        self.logger.info("Lisans gecerli: analiz yeniden baslatiliyor.")
                    self.detector.start()
                    self.tell_owner("Lisansınız geçerli. Ghost Detection kameraları yeniden izliyor.")
        return st

    def tell_owner(self, text: str) -> None:
        """A message to the owner's Telegram; nobody waits for it."""
        if self.ops_scheduler is not None:
            threading.Thread(target=self.ops_scheduler._send_telegram_ops, args=(text,), daemon=True, name="tell-owner").start()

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
        # "suspect" level (single-cue) events are listed on the admin panel only: no phone push.
        is_alarm = str(event.get("level", "alarm")) != "suspect"
        if self.loop_ref is not None:
            send = self.broadcast_all if is_alarm else self.broadcast_admin
            asyncio.run_coroutine_threadsafe(send({"type": "alert", "data": event}), self.loop_ref)
        if is_alarm and self.firebase_bridge is not None and self.firebase_bridge.configured and self.device_mgr is not None:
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
            )

    def broadcast_video_ready_sync(self, event: Dict[str, Any]) -> None:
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
        is_alarm = str(event.get("level", "alarm")) != "suspect"
        if is_alarm and self.firebase_bridge is not None and self.firebase_bridge.configured and self.device_mgr is not None:
            self.firebase_bridge.send_clip_ready_async(
                fcm_tokens=self.device_mgr.get_all_fcm_tokens(),
                store_id=get_hardware_id(),
                event=event,
            )
        cfg = self.config_store.load() if self.config_store else {}
        if is_alarm and cfg.get("hub_evidence_backup"):
            upload_evidence_to_hub_async(
                event=event,
                hwid=get_hardware_id(),
                store_name=str(cfg.get("store_name") or "Magaza 1"),
                license_key=str(cfg.get("license_key") or ""),
                hub_url=str(cfg.get("hub_evidence_url") or ""),
                keep_hours=float(cfg.get("retention_hours", 48) or 48),
                logger=self.logger,
            )

    def _tell_hub(self, action: str, alert_id: str) -> Optional[bool]:
        """See `tell_hub_about_evidence`. A shop without a licence key never had a copy there."""
        cfg = self.config_store.load() if self.config_store else {}
        key = str(cfg.get("license_key") or "")
        if not key:
            return False
        return tell_hub_about_evidence(
            action, alert_id, hwid=get_hardware_id(), license_key=key, hub_url=str(cfg.get("hub_evidence_url") or "")
        )

    def on_verdict(self, alert_id: str, status: str) -> None:
        """Staff judged an alert: the copy at the server is kept as evidence or goes at once."""
        if self.config_store is not None and self.config_store.load().get("hub_evidence_backup"):
            action = "keep" if status in ("caught", "keep_evidence") else "delete"
            threading.Thread(target=self._tell_hub, args=(action, alert_id), daemon=True, name="hub-evidence").start()

    def on_alerts_gone(self, alert_ids: List[str], by_hand: bool) -> None:
        """Pictures of alerts were deleted here: the phones' list on the internet forgets them as well."""
        if self.firebase_bridge is not None and self.firebase_bridge.configured:
            self.firebase_bridge.forget_alerts_async(get_hardware_id(), alert_ids)

    def delete_alert(self, alert_id: str) -> Optional[Dict[str, Any]]:
        """Everything about one alert, here and at the server. None: unknown. OSError: a file is in use.

        `server_copy`: "deleted", "none", or "unreachable" (then it goes by itself, the server keeps nothing over 30 days).
        """
        if self.detector is None or not self.detector.delete_alert(alert_id):
            return None
        gone = self._tell_hub("delete", alert_id)
        if self.loop_ref is not None:
            asyncio.run_coroutine_threadsafe(self.broadcast_all({"type": "alert_deleted", "id": alert_id}), self.loop_ref)
        return {"server_copy": "unreachable" if gone is None else ("deleted" if gone else "none")}

    def broadcast_devices_sync(self) -> None:
        if self.loop_ref is None or self.device_mgr is None:
            return
        info = self.current_pair_info()
        asyncio.run_coroutine_threadsafe(self.broadcast_admin({"type": "devices", "data": info}), self.loop_ref)

    def on_tunnel_url_ready(self, public_url: str) -> None:
        self.broadcast_devices_sync()
        if self.firebase_bridge is not None and self.firebase_bridge.configured:
            sname = self.config_store.load().get("store_name", "Mağaza") if self.config_store else "Mağaza"
            self.firebase_bridge.sync_tunnel_url_async(get_hardware_id(), public_url, store_name=sname)


state = ServerRuntimeState()
