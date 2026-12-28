"""24/7 Edge Operations Scheduler for Ghost Detection Pro:
  1) Nightly KVKK Auto-Purge: permanently deletes unconfirmed routine alert media older
     than `retention_hours` (24–72h) while ALWAYS preserving 'confirmed' / 'keep_evidence' clips.
  2) Daily Store Executive Summary Report (total reviewed, prevented cases, false alarms, peak 2-hour window).
  3) 5-Minute Remote Health Heartbeat (text-only JSON telemetry: CPU, RAM, active cameras, license — ZERO media).
  4) Silent Off-Hours Model Updater (downloads SHA-256 verified model weights at night & hot-swaps).
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import urllib.error
import urllib.request

import vendor_signing
from app_storage import send_telegram_text
from store_watchdog import CameraHealthWatchdog, DailyBossReporter, PowerOutageWatchdog
from version import APP_VERSION


class EdgeOpsScheduler:
    """Lightweight background scheduler (1 daemon thread, <0.01% CPU)."""

    def __init__(
        self,
        get_config: Callable[[], Dict[str, Any]],
        get_stats: Callable[[], Dict[str, Any]],
        get_alerts: Callable[[], List[Dict[str, Any]]],
        is_protected_fn: Callable[[str, str], bool],
        get_hwid: Callable[[], str],
        models_dir: Path,
        alerts_dir: Path,
        on_model_updated: Optional[Callable[[], None]] = None,
        on_heartbeat: Optional[Callable[[Dict[str, Any]], Optional[bool]]] = None,
        on_remote_command: Optional[Callable[[Dict[str, Any]], None]] = None,
        logger: Any = None,
        config_dir: Optional[Path] = None,
        notify_lifecycle: bool = False,
    ) -> None:
        self._get_config = get_config
        self._get_stats = get_stats
        self._get_alerts = get_alerts
        self._is_protected = is_protected_fn
        self._get_hwid = get_hwid
        self._models_dir = Path(models_dir)
        self._alerts_dir = Path(alerts_dir)
        self._config_dir = Path(config_dir) if config_dir is not None else self._alerts_dir.parent / "config"
        self._on_model_updated = on_model_updated
        self._on_heartbeat = on_heartbeat
        self._on_remote_command = on_remote_command
        self._logger = logger
        self._notify_lifecycle = bool(notify_lifecycle)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started_at = time.time()
        self._last_heartbeat_ts = 0.0
        self._last_cleanup_ts = 0.0
        self._last_alive_touch_ts = 0.0
        self._last_update_day = ""
        self._last_weekly_summary_week = ""
        self._lock = threading.Lock()
        self.camera_watchdog = CameraHealthWatchdog(self._send_telegram_ops, offline_minutes=3.0)
        self.power_watchdog = PowerOutageWatchdog(self._config_dir / "last_alive.json", self._send_telegram_ops, outage_minutes=3.0)
        self.boss_reporter = DailyBossReporter(self._config_dir / "daily_metrics.json", self._send_telegram_ops)
        self.status: Dict[str, Any] = {
            "last_heartbeat_utc": "",
            "last_heartbeat_ok": None,
            "last_heartbeat_payload": {},
            "last_cleanup_utc": "",
            "last_cleanup_deleted": 0,
            "last_update_check_utc": "",
            "last_update_result": "Güncel",
            "last_boss_summary_day": "",
            "camera_watchdog_events": 0,
        }

    def _send_telegram_ops(self, text: str) -> bool:
        cfg = self._get_config() or {}
        tok = str(cfg.get("telegram_bot_token") or "").strip()
        cid = str(cfg.get("telegram_chat_id") or "").strip()
        if not tok or not cid:
            return False
        return send_telegram_text(tok, cid, text, timeout=8.0, logger=self._logger)

    def build_boss_summary_text(self) -> str:
        cfg = self._get_config() or {}
        return self.boss_reporter.build_report_text(
            store_name=str(cfg.get("store_name") or "Mağaza 1"),
            alerts=self._get_alerts() or [],
            stats=self._get_stats() or {},
        )

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        if self._notify_lifecycle:
            try:
                cfg = self._get_config() or {}
                self.power_watchdog.on_startup(store_name=str(cfg.get("store_name") or "Mağaza 1"))
            except Exception as exc:
                if self._logger:
                    self._logger.warning("Baslangic kesinti kontrolu hatasi: %s", exc)
        self._thread = threading.Thread(target=self._loop, daemon=True, name="ghost-ops-scheduler")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._notify_lifecycle:
            try:
                cfg = self._get_config() or {}
                self.power_watchdog.on_shutdown(store_name=str(cfg.get("store_name") or "Mağaza 1"))
            except Exception as exc:
                if self._logger:
                    self._logger.warning("Kapanis Telegram bildirimi hatasi: %s", exc)

    def _loop(self) -> None:
        # Run initial KVKK cleanup shortly after boot, then loop every 30s
        if not self._stop.wait(10.0):
            try:
                self.run_kvkk_cleanup()
            except (OSError, ValueError) as exc:
                if self._logger:
                    self._logger.warning("Baslangic KVKK temizligi hatasi: %s", exc)
        while not self._stop.is_set():
            now = time.time()
            # 1) 60-second text-only fleet health heartbeat to Ghost Central Hub (ZERO media)
            if now - self._last_heartbeat_ts >= 60.0:
                self._last_heartbeat_ts = now
                try:
                    self.send_heartbeat()
                except (OSError, urllib.error.URLError, ValueError) as exc:
                    if self._logger:
                        self._logger.warning("Periyodik heartbeat hatasi: %s", exc)
            # 2) KVKK cleanup every 4 hours (and at 03:00 night window)
            if now - self._last_cleanup_ts >= 14400.0:
                self._last_cleanup_ts = now
                try:
                    self.run_kvkk_cleanup()
                except (OSError, ValueError) as exc:
                    if self._logger:
                        self._logger.warning("Periyodik KVKK temizligi hatasi: %s", exc)
            # 3) Live Camera Disconnect/Freeze Watchdog (3 min) + Daily Boss Telegram Summary + Alive Touch
            try:
                cfg = self._get_config() or {}
                st = self._get_stats() or {}
                store_name = str(cfg.get("store_name") or "Mağaza 1")
                if now - self._last_alive_touch_ts >= 60.0:
                    self._last_alive_touch_ts = now
                    self.power_watchdog.touch(now)
                cams = st.get("camera_statuses") or []
                if cams:
                    evs = self.camera_watchdog.check(
                        cams,
                        store_name=store_name,
                        now=now,
                        offline_minutes=float(cfg.get("camera_offline_alert_minutes", 3) or 3),
                    )
                    if evs:
                        with self._lock:
                            self.status["camera_watchdog_events"] = int(self.status.get("camera_watchdog_events", 0)) + len(evs)
                self.boss_reporter.record_sample(st)
                sent_ev = self.boss_reporter.maybe_send_evening_summary(
                    cfg=cfg,
                    alerts=self._get_alerts() or [],
                    stats=st,
                )
                if sent_ev and sent_ev.get("sent"):
                    with self._lock:
                        self.status["last_boss_summary_day"] = str(sent_ev.get("day") or "")
                    # Automatic Sunday evening weekly loss-prevention summary to Patron (owner Chat IDs ONLY)
                    dt_now = datetime.now()
                    iso_wk = f"{dt_now.isocalendar()[0]}-W{dt_now.isocalendar()[1]:02d}"
                    if dt_now.weekday() == 6 and self._last_weekly_summary_week != iso_wk:
                        self._last_weekly_summary_week = iso_wk
                        try:
                            from pilot_store_features import build_weekly_executive_summary_text, compute_executive_metrics

                            wk_m = compute_executive_metrics(
                                self._get_alerts() or [],
                                store_name=store_name,
                                days=7,
                                avg_item_tl=float(cfg.get("avg_item_value_tl", 350.0) or 350.0),
                                stats=st,
                            )
                            self._send_telegram_ops(build_weekly_executive_summary_text(wk_m))
                        except Exception as wk_exc:
                            if self._logger:
                                self._logger.warning("Haftalik patron raporu gonderilemedi: %s", wk_exc)
            except Exception as exc:
                if self._logger:
                    self._logger.warning("Saglik/ozet zamanlayici hatasi: %s", exc)
            # 4) Silent off-hours model update check around 03:30 local time
            lt = datetime.now()
            day_key = lt.strftime("%Y-%m-%d")
            if lt.hour == 3 and lt.minute >= 30 and self._last_update_day != day_key:
                self._last_update_day = day_key
                try:
                    self.check_silent_update()
                except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError) as exc:
                    if self._logger:
                        self._logger.warning("Gece guncelleme kontrol hatasi: %s", exc)
            self._stop.wait(30.0)

    # ------------------------------------------------------------------
    # 1. Nightly KVKK Auto-Purge (24-72h routine alerts, keep confirmed)
    # ------------------------------------------------------------------
    def run_kvkk_cleanup(self) -> Dict[str, Any]:
        cfg = self._get_config() or {}
        retention_h = max(24.0, min(168.0, float(cfg.get("retention_hours", 48.0))))
        cutoff = time.time() - retention_h * 3600.0
        deleted_files = 0
        alerts = self._get_alerts() or []
        protected_paths = set()
        for a in alerts:
            aid = str(a.get("id", ""))
            if self._is_protected(aid, str(a.get("status", ""))):
                for k in ("suspect_image_path", "face_image_path", "full_frame_path", "video_path"):
                    pv = str(a.get(k, "") or "").strip()
                    if pv:
                        try:
                            protected_paths.add(str(Path(pv).resolve()))
                        except OSError as exc:
                            if self._logger:
                                self._logger.debug("Korunmus dosya yolu cozulemedi (%s): %s", pv, exc)

        if self._alerts_dir.is_dir():
            for p in self._alerts_dir.iterdir():
                if not p.is_file():
                    continue
                if p.suffix.lower() not in (".mp4", ".jpg", ".jpeg"):
                    continue
                try:
                    if str(p.resolve()) in protected_paths:
                        continue
                    if p.stat().st_mtime < cutoff:
                        p.unlink(missing_ok=True)
                        deleted_files += 1
                except OSError as exc:
                    if self._logger:
                        self._logger.warning("KVKK dosyasi silinemedi (%s): %s", p.name, exc)

        utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock:
            self.status["last_cleanup_utc"] = utc_now
            self.status["last_cleanup_deleted"] = deleted_files
        if self._logger and deleted_files:
            self._logger.info("KVKK otomatik temizlik: %d rutin kanit dosyasi (>%.0f saat) silindi.", deleted_files, retention_h)
        return {"deleted_files": deleted_files, "retention_hours": retention_h, "utc": utc_now}

    # ------------------------------------------------------------------
    # 2. Daily Executive Summary Report
    # ------------------------------------------------------------------
    def generate_daily_summary(self, date_ddmmyyyy: Optional[str] = None, cases: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        target_day = date_ddmmyyyy or datetime.now().strftime("%d.%m.%Y")
        alerts = self._get_alerts() or []
        day_alerts = [a for a in alerts if str(a.get("timestamp", "")).startswith(target_day)]

        total = len(day_alerts)
        confirmed = sum(1 for a in day_alerts if str(a.get("status", "")) in ("caught", "confirmed"))
        false_alarms = sum(1 for a in day_alerts if str(a.get("status", "")) == "false_alarm")
        pending = sum(1 for a in day_alerts if str(a.get("status", "")) == "pending")
        fall_events = sum(1 for a in day_alerts if "dusme" in str(a.get("reason", "")).lower() or "bayilma" in str(a.get("reason", "")).lower())

        hourly = [0] * 24
        by_cam: Dict[str, int] = {}
        reasons: Dict[str, int] = {}
        for a in day_alerts:
            cam = str(a.get("camera_name", "Kamera 1"))
            by_cam[cam] = by_cam.get(cam, 0) + 1
            ts = str(a.get("timestamp", ""))
            if len(ts) >= 13:
                try:
                    hr = int(ts[11:13])
                    if 0 <= hr < 24:
                        hourly[hr] += 1
                except ValueError:
                    pass
            fr = str(a.get("false_alarm_reason", "") or "").strip()
            if fr:
                reasons[fr] = reasons.get(fr, 0) + 1

        # Find busiest 2-hour window (prefer window starting on the peak hour on ties)
        peak_window = "Veri yok"
        if total > 0:
            best_h = max(range(23), key=lambda h: (hourly[h] + hourly[h + 1], hourly[h]))
            peak_window = f"{best_h:02d}:00–{best_h + 2:02d}:00"

        day_cases = [c for c in (cases or []) if str(c.get("created_str", "")).startswith(target_day)]
        headline = (
            f"Bugün {total} uyarı geldi, {confirmed} vaka doğrulandı"
            + (f", {false_alarms} yanlış alarm" if false_alarms else "")
            + (f", {pending} tanesi hâlâ bekliyor" if pending else "")
            + (f", en yoğun saat {peak_window}." if total > 0 else ".")
        )
        return {
            "date": target_day,
            "headline": headline,
            "total_alerts": total,
            "confirmed_cases": confirmed,
            "false_alarms": false_alarms,
            "pending_alerts": pending,
            "fall_events": fall_events,
            "incident_cases_count": len(day_cases),
            "peak_window": peak_window,
            "hourly_counts": hourly,
            "by_camera": by_cam,
            "false_alarm_reasons": reasons,
        }

    # ------------------------------------------------------------------
    # 3. 5-Minute Text-Only Remote Health Heartbeat (ZERO media!)
    # ------------------------------------------------------------------
    def build_heartbeat_payload(self) -> Dict[str, Any]:
        cfg = self._get_config() or {}
        st = self._get_stats() or {}
        hw = st.get("hardware_telemetry") or {}
        cams = st.get("camera_statuses") or []
        online = sum(1 for c in cams if c.get("connected"))
        ram_gb = 0.0
        try:
            import psutil
            ram_gb = round(psutil.Process().memory_info().rss / (1024.0 ** 3), 2)
        except (ImportError, OSError):
            pass
        disk_free_gb = 0.0
        try:
            disk_free_gb = round(shutil.disk_usage(str(self._alerts_dir)).free / (1024.0 ** 3), 1)
        except OSError:
            pass
        today_str = datetime.now().strftime("%d.%m.%Y")
        alerts_today = sum(1 for a in (self._get_alerts() or []) if str(a.get("timestamp", "")).startswith(today_str))
        return {
            "hwid": self._get_hwid(),
            "store_name": str(cfg.get("store_name", "Mağaza 1")),
            "license_id": str(cfg.get("license_id", "") or "").strip().upper(),
            "tier": str(cfg.get("license_tier") or cfg.get("license_edition") or "TRL").strip().upper(),
            "version": str(st.get("version", APP_VERSION)),
            "profile": str(st.get("performance_profile", "balanced")),
            "cpu_pct": float(hw.get("cpu_pct", 0.0)),
            "ram_pct": float(hw.get("ram_pct", 0.0)),
            "disk_free_gb": disk_free_gb,
            "engine_ram_gb": ram_gb,
            "cameras_online": online,
            "cameras_total": len(cams),
            "analyze_fps": float(st.get("analyze_fps", 0.0)),
            "alerts_today": alerts_today,
            "visitors_today": int(st.get("visitors_today", 0) or 0),
            "license_status": "valid" if cfg.get("license_edition") else "trial",
            "uptime_sec": int(time.time() - self._started_at),
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    def send_heartbeat(self) -> Dict[str, Any]:
        cfg = self._get_config() or {}
        payload = self.build_heartbeat_payload()
        default_hub = os.environ.get("GHOST_HUB_HEARTBEAT_URL", "http://93.177.102.28/api/heartbeat").strip()
        url = str(cfg.get("heartbeat_url", "") or default_hub).strip()
        ok: Optional[bool] = None
        fb_ok: Optional[bool] = None
        if url.startswith(("http://", "https://")):
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps({"store_id": payload.get("hwid", ""), "payload": payload}).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "User-Agent": f"GhostDetection-Heartbeat/{APP_VERSION}",
                        "X-Fleet-Token": str(cfg.get("heartbeat_token", "") or ""),
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=4.0) as resp:
                    ok = 200 <= resp.status < 300
                    if ok and self._on_remote_command is not None:
                        try:
                            resp_data = json.loads(resp.read().decode("utf-8", "ignore"))
                            for cmd in (resp_data.get("commands") or []):
                                if isinstance(cmd, dict) and cmd.get("command"):
                                    self._on_remote_command(cmd)
                        except Exception as exc:
                            if self._logger:
                                self._logger.warning("Uzaktan Hub komutu islenemedi: %s", exc)
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                ok = False
                if self._logger:
                    self._logger.warning("Heartbeat gonderimi basarisiz: %s", exc)
        if self._on_heartbeat is not None:
            try:
                fb_ok = self._on_heartbeat(payload)
            except (OSError, urllib.error.URLError, ValueError, RuntimeError) as exc:
                fb_ok = False
                if self._logger:
                    self._logger.warning("Firebase heartbeat callback hatasi: %s", exc)
        combined_ok = ok if ok is not None else fb_ok
        with self._lock:
            self.status["last_heartbeat_utc"] = payload["utc"]
            self.status["last_heartbeat_ok"] = combined_ok
            self.status["last_heartbeat_firebase_ok"] = fb_ok
            self.status["last_heartbeat_payload"] = payload
        return {"sent": bool(url) or (fb_ok is not None), "ok": combined_ok, "firebase_ok": fb_ok, "payload": payload}

    # ------------------------------------------------------------------
    # 4. Silent Off-Hours Model Updater (SHA-256 verified hot-swap)
    # ------------------------------------------------------------------
    def check_silent_update(self) -> Dict[str, Any]:
        cfg = self._get_config() or {}
        url = str(cfg.get("update_manifest_url", "") or "").strip()
        utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if not url.startswith("https://"):
            with self._lock:
                self.status["last_update_check_utc"] = utc_now
                self.status["last_update_result"] = (
                    "Güncelleme sunucusu tanımlı değil (yerel mod)" if not url else "Güncelleme adresi HTTPS olmalıdır; kontrol atlandı."
                )
            return {"ok": True, "updated": [], "message": self.status["last_update_result"]}

        allowed_targets = {
            "temporal_action_model_int8.onnx",
            "temporal_action_model_v3_int8.onnx",
            "multimodal_ensemble.joblib",
            "multimodal_head_meta.json",
            "skeleton_stgcn_action.onnx",
            "fusion_weights.json",
        }
        updated: List[str] = []
        try:
            with urllib.request.urlopen(url, timeout=6.0) as resp:
                manifest = json.loads(resp.read().decode("utf-8"))
            if not vendor_signing.verify_manifest(manifest):
                raise ValueError("model manifest satıcı imzası geçersiz")
            for item in manifest.get("models", []):
                fname = Path(str(item.get("filename", ""))).name
                dl_url = str(item.get("url", ""))
                want_sha = str(item.get("sha256", "")).lower().strip()
                if fname not in allowed_targets or not dl_url.startswith("https://") or len(want_sha) != 64:
                    continue
                dst = self._models_dir / fname
                if dst.is_file() and hashlib.sha256(dst.read_bytes()).hexdigest().lower() == want_sha:
                    continue
                tmp = dst.with_suffix(dst.suffix + ".download")
                with urllib.request.urlopen(dl_url, timeout=45.0) as r2:
                    data = r2.read()
                got_sha = hashlib.sha256(data).hexdigest().lower()
                if got_sha != want_sha:
                    continue
                tmp.write_bytes(data)
                tmp.replace(dst)
                updated.append(fname)
            msg = f"{len(updated)} model sessizce güncellendi: {', '.join(updated)}" if updated else "Tüm modeller güncel."
            if updated and self._on_model_updated:
                self._on_model_updated()
        except (urllib.error.URLError, OSError, json.JSONDecodeError, ValueError, TimeoutError) as exc:
            msg = f"Güncelleme kontrolü başarısız: {exc}"
            if self._logger:
                self._logger.warning("%s", msg)
        with self._lock:
            self.status["last_update_check_utc"] = utc_now
            self.status["last_update_result"] = msg
        return {"ok": True, "updated": updated, "message": msg}

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.status)


def upload_evidence_to_hub_async(
    *,
    event: Dict[str, Any],
    hwid: str,
    store_name: str,
    license_id: str = "",
    license_key: str = "",
    hub_url: str = "",
    logger: Any = None,
) -> None:
    """Asynchronously back up a red-alarm KVKK evidence MP4 + thumbnail JPEG to Ghost Central Hub VDS."""
    target = (hub_url or os.environ.get("GHOST_HUB_EVIDENCE_URL") or "http://93.177.102.28/api/evidence/upload").strip()
    if not target.startswith(("http://", "https://")):
        return
    video_path = str(event.get("video_path") or "").strip()
    thumb_path = str(event.get("suspect_image_path") or event.get("full_frame_path") or "").strip()
    if not video_path and not thumb_path:
        return

    def _worker() -> None:
        try:
            v_b64, t_b64 = "", ""
            if video_path and Path(video_path).is_file():
                raw_v = Path(video_path).read_bytes()
                if 0 < len(raw_v) <= 11 * 1024 * 1024:
                    v_b64 = base64.b64encode(raw_v).decode("ascii")
            if thumb_path and Path(thumb_path).is_file():
                raw_t = Path(thumb_path).read_bytes()
                if 0 < len(raw_t) <= 950 * 1024:
                    t_b64 = base64.b64encode(raw_t).decode("ascii")
            if not v_b64 and not t_b64:
                return
            body = json.dumps({
                "clip_id": str(event.get("id") or ""),
                "hwid": str(hwid or "").strip().upper(),
                "store_name": str(store_name or "Magaza"),
                "license_id": str(license_id or "").strip().upper(),
                "license_key": str(license_key or "").strip(),
                "camera_name": str(event.get("camera_name") or "Kamera 1"),
                "reason": str(event.get("reason") or "Supheli gizleme"),
                "confidence": float(event.get("confidence") or 0.0),
                "level": str(event.get("level") or "alarm"),
                "video_b64": v_b64,
                "thumb_b64": t_b64,
            }).encode("utf-8")
            headers = {
                "Content-Type": "application/json",
                "User-Agent": f"GhostDetection-Evidence/{APP_VERSION}",
                "X-Ghost-HWID": str(hwid or "").strip().upper(),
            }
            if license_key:
                headers["X-Ghost-License-Key"] = str(license_key).strip()
            req = urllib.request.Request(target, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=15.0):
                pass
        except Exception as exc:
            if logger:
                logger.debug("Bulut kanit yedekleme atlandi: %s", exc)

    threading.Thread(target=_worker, name="hub-evidence-upload", daemon=True).start()
