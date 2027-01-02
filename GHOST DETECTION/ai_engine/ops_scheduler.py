"""24/7 Edge Operations Scheduler for Ghost Detection Pro:
  1) Deletes every 4 hours what has been kept long enough (`clean_records`; the rule for alerts is in alert_store.py).
  2) Daily Store Executive Summary Report (total reviewed, prevented cases, false alarms, peak 2-hour window).
  3) 5-Minute Remote Health Heartbeat (text-only JSON telemetry: CPU, RAM, active cameras, license — ZERO media).
  4) Silent Off-Hours Model Updater (downloads SHA-256 verified model weights at night & hot-swaps).
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import urllib.error
import urllib.request

import hub_link
import vendor_signing
from app_storage import redact_secrets, send_telegram_text
from store_watchdog import CameraHealthWatchdog, DailyBossReporter, PowerOutageWatchdog
from version import APP_VERSION

_LOG_SECRET_RE = re.compile(
    r"(\b\d{7,}:[A-Za-z0-9_-]{20,}\b|\bAIza[A-Za-z0-9_-]{20,}\b|\bAQ\.[A-Za-z0-9_-]{18,}\b|\bGP2?-[A-Z0-9]{2,4}-\d{8}-\d{2}C-[A-Z0-9]{6}-[A-Z2-7]{20,}\b)"
)


def _scrub_log_line(line: str) -> str:
    return _LOG_SECRET_RE.sub("[REDACTED]", redact_secrets(str(line or "")))[:400]


class EdgeOpsScheduler:
    """Lightweight background scheduler (1 daemon thread, <0.01% CPU)."""

    def __init__(
        self,
        get_config: Callable[[], Dict[str, Any]],
        get_stats: Callable[[], Dict[str, Any]],
        get_alerts: Callable[[], List[Dict[str, Any]]],
        clean_records: Callable[[], int],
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
        self._clean_records = clean_records  # deletes, returns how many files went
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
        self._stop.wait(10.0)
        while not self._stop.is_set():
            now = time.time()
            # 1) 60-second text-only fleet health heartbeat to Ghost Central Hub (ZERO media)
            if now - self._last_heartbeat_ts >= 60.0:
                self._last_heartbeat_ts = now
                try:
                    self.send_heartbeat()
                except Exception as exc:  # noqa: BLE001 - one duty that fails must not end the others
                    if self._logger:
                        self._logger.warning("Periyodik heartbeat hatasi: %s", exc)
            # 2) What has been kept long enough is deleted: shortly after the start and every 4 hours
            if now - self._last_cleanup_ts >= 14400.0:
                self._last_cleanup_ts = now
                try:
                    self.run_kvkk_cleanup()
                except Exception as exc:  # noqa: BLE001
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
    # 1. Deletes what has been kept long enough
    # ------------------------------------------------------------------
    def run_kvkk_cleanup(self) -> Dict[str, Any]:
        deleted_files = int(self._clean_records())
        utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock:
            self.status["last_cleanup_utc"] = utc_now
            self.status["last_cleanup_deleted"] = deleted_files
        return {
            "deleted_files": deleted_files,
            "retention_hours": float((self._get_config() or {}).get("retention_hours", 48.0)),
            "utc": utc_now,
        }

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

    def build_pilot_report(self) -> Dict[str, Any]:
        """Build compact KVKK-safe pilot telemetry (ZERO images/faces/PII) for instant remote Central Hub analytics."""
        cfg = self._get_config() or {}
        st = self._get_stats() or {}
        alerts = self._get_alerts() or []
        cams = st.get("camera_statuses") or []
        avg_tl = float(cfg.get("avg_item_value_tl", 350.0) or 350.0)

        now_dt = datetime.now()
        today_str = now_dt.strftime("%d.%m.%Y")
        day_keys = [(now_dt - timedelta(days=i)).strftime("%d.%m.%Y") for i in range(6, -1, -1)]
        day_set = set(day_keys)

        def _parse_day(ts_s: str) -> str:
            return ts_s[:10] if len(ts_s) >= 10 else ""

        def _parse_hour(ts_s: str) -> int:
            if len(ts_s) >= 13:
                try:
                    hr = int(ts_s[11:13])
                    if 0 <= hr < 24:
                        return hr
                except ValueError:
                    pass
            return -1

        hourly_today = [0] * 24
        hourly_7d = [0] * 24
        daily_map: Dict[str, Dict[str, int]] = {d: {"total": 0, "confirmed": 0, "false_alarms": 0} for d in day_keys}
        cam_alerts: Dict[str, Dict[str, int]] = {}
        fa_reasons: Dict[str, int] = {}

        t_tot = t_conf = t_fa = t_pend = 0
        w_tot = w_conf = w_fa = w_pend = 0
        conf_scores: List[float] = []

        for a in alerts:
            if str(a.get("event_type") or "theft").lower() == "fall":
                continue
            ts_s = str(a.get("timestamp") or "")
            d_key = _parse_day(ts_s)
            hr = _parse_hour(ts_s)
            status = str(a.get("status") or "pending").lower()
            is_conf = status in ("caught", "confirmed")
            is_fa = status == "false_alarm"
            is_pend = not (is_conf or is_fa)
            cam = str(a.get("camera_name") or "Kamera 1")[:48]

            if d_key == today_str:
                t_tot += 1
                t_conf += int(is_conf)
                t_fa += int(is_fa)
                t_pend += int(is_pend)
                if hr >= 0:
                    hourly_today[hr] += 1

            if d_key in day_set:
                w_tot += 1
                w_conf += int(is_conf)
                w_fa += int(is_fa)
                w_pend += int(is_pend)
                if hr >= 0:
                    hourly_7d[hr] += 1
                dm = daily_map[d_key]
                dm["total"] += 1
                dm["confirmed"] += int(is_conf)
                dm["false_alarms"] += int(is_fa)
                ca = cam_alerts.setdefault(cam, {"alerts_7d": 0, "confirmed_7d": 0, "false_7d": 0})
                ca["alerts_7d"] += 1
                ca["confirmed_7d"] += int(is_conf)
                ca["false_7d"] += int(is_fa)
                try:
                    cval = float(a.get("confidence") or 0.0)
                    if cval > 0.0:
                        conf_scores.append(cval if cval > 1.0 else cval * 100.0)
                except (TypeError, ValueError):
                    pass
                if is_fa:
                    fr = str(a.get("false_alarm_reason") or "Belirtilmedi").strip()[:64]
                    fa_reasons[fr] = fa_reasons.get(fr, 0) + 1

        def _prec(c_cnt: int, f_cnt: int) -> Optional[float]:
            rev = c_cnt + f_cnt
            return round(100.0 * c_cnt / float(rev), 1) if rev > 0 else None

        def _peak(h_arr: List[int]) -> str:
            if sum(h_arr) <= 0:
                return "Veri yok"
            best_h = max(range(23), key=lambda h: (h_arr[h] + h_arr[h + 1], h_arr[h]))
            return f"{best_h:02d}:00-{best_h + 2:02d}:00"

        by_camera: List[Dict[str, Any]] = []
        seen_cams = set()
        for c in cams[:100]:
            cname = str(c.get("name") or "Kamera 1")[:48]
            seen_cams.add(cname)
            ca = cam_alerts.get(cname) or {}
            by_camera.append({
                "name": cname,
                "connected": bool(c.get("connected")),
                "fps": round(float(c.get("measured_fps") or c.get("fps") or 0.0), 1),
                "reconnects": int(c.get("reconnect_count") or 0),
                "downtime_sec": round(float(c.get("downtime_sec") or 0.0), 1),
                "error": _scrub_log_line(str(c.get("error") or ""))[:140] if c.get("error") else "",
                "alerts_7d": int(ca.get("alerts_7d", 0)),
                "confirmed_7d": int(ca.get("confirmed_7d", 0)),
                "false_7d": int(ca.get("false_7d", 0)),
            })
        for cname, ca in cam_alerts.items():
            if cname not in seen_cams and len(by_camera) < 100:
                by_camera.append({
                    "name": cname, "connected": False, "fps": 0.0, "reconnects": 0, "downtime_sec": 0.0, "error": "",
                    "alerts_7d": ca["alerts_7d"], "confirmed_7d": ca["confirmed_7d"], "false_7d": ca["false_7d"],
                })

        top_fa = sorted(fa_reasons.items(), key=lambda x: x[1], reverse=True)[:8]
        cal = st.get("calibration") if isinstance(st.get("calibration"), dict) else {}
        problems = self.detect_store_problems(cfg=cfg, st=st)
        return {
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "problems": problems,
            "today": {
                "date": today_str,
                "total": t_tot,
                "confirmed": t_conf,
                "false_alarms": t_fa,
                "pending": t_pend,
                "precision_pct": _prec(t_conf, t_fa),
                "peak_window": _peak(hourly_today),
                "est_saved_tl": round(t_conf * avg_tl, 0),
                "hourly": hourly_today,
            },
            "last_7d": {
                "total": w_tot,
                "confirmed": w_conf,
                "false_alarms": w_fa,
                "pending": w_pend,
                "precision_pct": _prec(w_conf, w_fa),
                "peak_window": _peak(hourly_7d),
                "est_saved_tl": round(w_conf * avg_tl, 0),
                "avg_conf_pct": round(sum(conf_scores) / len(conf_scores), 1) if conf_scores else 0.0,
                "hourly": hourly_7d,
                "daily_trend": [
                    {"day": d[:5], "total": daily_map[d]["total"], "confirmed": daily_map[d]["confirmed"], "false_alarms": daily_map[d]["false_alarms"]}
                    for d in day_keys
                ],
            },
            "false_alarm_causes": [{"cause": r, "count": cnt} for r, cnt in top_fa],
            "by_camera": by_camera,
            "system_health": {
                "backend": str(st.get("backend") or st.get("inference_backend") or "openvino")[:32],
                "latency_ms": round(float(st.get("latency_ms") or 0.0), 1),
                "fps": round(float(st.get("fps") or 0.0), 1),
                "analyze_fps": round(float(st.get("analyze_fps") or 0.0), 1),
                "too_slow": bool(st.get("too_slow", False)),
                "clip_ai": str(st.get("clip_ai") or "off")[:24],
                "vlm_enabled": bool(cfg.get("vlm_check_enabled", False)),
                "kvkk_blur": bool(cfg.get("kvkk_blur_faces", True)),
                "telegram_ok": bool(cfg.get("telegram_bot_token") and cfg.get("telegram_chat_id")),
                "staff_uniform": bool(cfg.get("staff_uniform_enabled", False)),
                "basket_filter": bool(cfg.get("basket_filter_enabled", True)),
                "sensitivity": round(float(cfg.get("sensitivity", 0.65) or 0.65), 2),
                "profile": str(st.get("performance_profile") or cfg.get("performance_profile") or "balanced"),
                "avg_item_tl": round(avg_tl, 0),
                "sector": str(cfg.get("sector") or "market")[:24],
                "uptime_hours": round((time.time() - self._started_at) / 3600.0, 1),
                "cal_offset": round(float(cal.get("threshold_offset") or 0.0), 3) if cal else 0.0,
                "license_expires_ymd": str(cfg.get("license_expires_ymd") or ""),
                "license_max_cameras": int(cfg.get("license_max_cameras") or 0),
                "ring_buffer_mb": round(float(st.get("ring_buffer_mb") or 0.0), 1),
                "active_tracks": int(st.get("active_tracks_total") or 0),
                "vlm_no_answer": str(st.get("vlm_no_answer") or "")[:90],
            },
        }

    def detect_store_problems(
        self,
        *,
        cfg: Optional[Dict[str, Any]] = None,
        st: Optional[Dict[str, Any]] = None,
        log_err_cnt: int = 0,
    ) -> Dict[str, Any]:
        """Automatic zero-cost (<1 ms) pilot store health & problem scanner (ZERO PII/media)."""
        cfg = cfg if cfg is not None else (self._get_config() or {})
        st = st if st is not None else (self._get_stats() or {})
        hw = st.get("hardware_telemetry") or {}
        cams = st.get("camera_statuses") or []
        items: List[Dict[str, str]] = []

        # 1) Disconnected cameras
        offline_cams = [c for c in cams if not c.get("connected")]
        if offline_cams:
            sample = ", ".join(
                f"{str(c.get('name') or 'Kam')[:24]}" + (f" ({_scrub_log_line(str(c.get('error') or ''))[:40]})" if c.get("error") else "")
                for c in offline_cams[:5]
            )
            more = f" (+{len(offline_cams) - 5} kamera daha)" if len(offline_cams) > 5 else ""
            items.append({
                "severity": "critical",
                "code": "camera_offline",
                "title": f"{len(offline_cams)}/{len(cams)} kamera bağlantısı kopuk",
                "detail": f"{sample}{more}",
            })

        # 2) Freezing / ultra-low FPS cameras
        slow_cams = [c for c in cams if c.get("connected") and 0.0 < float(c.get("measured_fps") or c.get("fps") or 0.0) < 2.0]
        if slow_cams:
            names = ", ".join(f"{str(c.get('name') or 'Kam')[:24]} ({float(c.get('measured_fps') or c.get('fps') or 0.0):.1f} FPS)" for c in slow_cams[:5])
            items.append({
                "severity": "warning",
                "code": "camera_low_fps",
                "title": f"{len(slow_cams)} kamerada düşük FPS / donma",
                "detail": names,
            })

        # 3) Camera reconnect storms
        flaky_cams = [c for c in cams if int(c.get("reconnect_count") or 0) >= 5]
        if flaky_cams:
            names = ", ".join(f"{str(c.get('name') or 'Kam')[:24]} ({int(c.get('reconnect_count') or 0)}x)" for c in flaky_cams[:5])
            items.append({
                "severity": "warning",
                "code": "camera_reconnects",
                "title": f"{len(flaky_cams)} kamerada sık kopma/yeniden bağlanma",
                "detail": names,
            })

        # 4) Slow AI analysis / frame drops
        afps = float(st.get("analyze_fps") or 0.0)
        if bool(st.get("too_slow")) or (cams and any(c.get("connected") for c in cams) and 0.0 < afps < 1.5 and (time.time() - self._started_at) > 45.0):
            items.append({
                "severity": "warning",
                "code": "engine_slow",
                "title": "AI analiz hızı düşük (donanım yükü yüksek)",
                "detail": f"Analiz: {afps:.1f} FPS • Gecikme: {float(st.get('latency_ms') or 0.0):.0f} ms • Kamera: {len(cams)}",
            })

        # 5) High RAM / CPU / Low Disk
        ram_pct = float(hw.get("ram_pct") or 0.0)
        cpu_pct = float(hw.get("cpu_pct") or 0.0)
        if ram_pct >= 85.0:
            items.append({
                "severity": "critical" if ram_pct >= 93.0 else "warning",
                "code": "high_ram",
                "title": f"Yüksek RAM kullanımı (%{ram_pct:.0f})",
                "detail": f"Ring tamponu: {float(st.get('ring_buffer_mb') or 0.0):.1f} MB • Aktif takip: {int(st.get('active_tracks_total') or 0)}",
            })
        if cpu_pct >= 92.0:
            items.append({
                "severity": "warning",
                "code": "high_cpu",
                "title": f"Yüksek CPU yükü (%{cpu_pct:.0f})",
                "detail": f"Profil: {st.get('performance_profile', 'balanced')} • {len(cams)} kamera",
            })
        try:
            disk_gb = round(shutil.disk_usage(str(self._alerts_dir)).free / (1024.0 ** 3), 1)
            if disk_gb < 10.0:
                items.append({
                    "severity": "critical" if disk_gb < 3.0 else "warning",
                    "code": "low_disk",
                    "title": f"Disk alanı azaldı ({disk_gb:.1f} GB boş)",
                    "detail": "KVKK otomatik temizlik süresini kısaltmanız önerilir.",
                })
        except OSError:
            pass

        # 6) Cloud Gemini VLM error / quota block
        vlm_err = str(st.get("vlm_no_answer") or "").strip()
        if vlm_err:
            items.append({
                "severity": "warning",
                "code": "vlm_unavailable",
                "title": "Bulut Gemini VLM geçici olarak yanıt vermiyor",
                "detail": _scrub_log_line(vlm_err)[:140],
            })

        # 7) Missing Telegram setup
        if not (cfg.get("telegram_bot_token") and cfg.get("telegram_chat_id")):
            items.append({
                "severity": "warning",
                "code": "telegram_missing",
                "title": "Telegram bildirimi bağlı değil",
                "detail": "Lisanslar sekmesinden QR ile mağazaya özel Telegram grubu bağlayın.",
            })

        # 8) Recent runtime errors in log
        err_tot = max(int(log_err_cnt), int(st.get("analyze_errors") or 0))
        if err_tot >= 3:
            items.append({
                "severity": "warning",
                "code": "runtime_errors",
                "title": f"Motor logunda {err_tot} hata kaydı tespit edildi",
                "detail": "Canlı log çekerek ayrıntılı traceback satırlarını inceleyin.",
            })

        crit = sum(1 for x in items if x["severity"] == "critical")
        warn = sum(1 for x in items if x["severity"] == "warning")
        return {"count": len(items), "critical": crit, "warning": warn, "items": items[:15]}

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
            "pilot_report": self.build_pilot_report(),
        }

    def _hub_api_url(self, path_suffix: str) -> str:
        cfg = self._get_config() or {}
        hb = str(cfg.get("heartbeat_url") or os.environ.get("GHOST_HUB_HEARTBEAT_URL") or "").strip()
        if hb.startswith(("http://", "https://")) and "/api/" in hb:
            origin = hb.split("/api/", 1)[0].rstrip("/")
        else:
            origin = hub_link.default_hub_origin()
        return f"{origin}/{path_suffix.lstrip('/')}"

    def collect_diagnostic_logs(self, max_lines: int = 160) -> Dict[str, Any]:
        """Collect secret-scrubbed, KVKK-safe technical log tail & camera/engine diagnostics (ZERO PII/images)."""
        cfg = self._get_config() or {}
        st = self._get_stats() or {}
        cams = st.get("camera_statuses") or []
        lim = max(20, min(400, int(max_lines or 160)))
        log_path = self._alerts_dir.parent / "logs" / "ghost_engine.log"
        tail_lines: List[str] = []
        err_cnt = warn_cnt = 0
        if log_path.is_file():
            try:
                raw_text = log_path.read_text(encoding="utf-8", errors="replace")
                raw_lines = raw_text.splitlines()[-lim:]
                for ln in raw_lines:
                    clean = _scrub_log_line(ln)
                    tail_lines.append(clean)
                    up = clean.upper()
                    if "ERROR" in up or "CRITICAL" in up or "TRACEBACK" in up:
                        err_cnt += 1
                    elif "WARN" in up:
                        warn_cnt += 1
            except OSError as exc:
                tail_lines = [f"[log read error: {exc}]"]
        problems = self.detect_store_problems(cfg=cfg, st=st, log_err_cnt=err_cnt)
        return {
            "collected_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "app_version": APP_VERSION,
            "python_version": sys.version.split()[0],
            "platform": platform.platform()[:80],
            "uptime_hours": round((time.time() - self._started_at) / 3600.0, 2),
            "backend": str(st.get("backend") or st.get("inference_backend") or "unknown")[:32],
            "latency_ms": round(float(st.get("latency_ms") or 0.0), 1),
            "analyze_fps": round(float(st.get("analyze_fps") or 0.0), 1),
            "ring_buffer_mb": round(float(st.get("ring_buffer_mb") or 0.0), 1),
            "active_tracks": int(st.get("active_tracks_total") or 0),
            "vlm_calls_today": int(st.get("vlm_calls_today") or 0),
            "vlm_no_answer": str(st.get("vlm_no_answer") or "")[:120],
            "license_expires_ymd": str(cfg.get("license_expires_ymd") or ""),
            "license_max_cameras": int(cfg.get("license_max_cameras") or 0),
            "error_count": err_cnt,
            "warn_count": warn_cnt,
            "problems": problems,
            "cameras": [
                {
                    "name": str(c.get("name") or "Kamera")[:48],
                    "connected": bool(c.get("connected")),
                    "backend": str(c.get("backend") or ""),
                    "dual_stream": bool(c.get("dual_stream_active")),
                    "hw_decode": bool(c.get("hw_decode_active")),
                    "fps": round(float(c.get("measured_fps") or c.get("fps") or 0.0), 1),
                    "reconnects": int(c.get("reconnect_count") or 0),
                    "error": _scrub_log_line(str(c.get("error") or "")) if c.get("error") else "",
                }
                for c in cams[:100]
            ],
            "lines": tail_lines,
        }

    def push_diagnostic_logs(self, max_lines: int = 160) -> Dict[str, Any]:
        """Push secret-scrubbed technical logs to Central Hub strictly over TLS (`private=True`)."""
        cfg = self._get_config() or {}
        logs = self.collect_diagnostic_logs(max_lines=max_lines)
        target = self._hub_api_url("/api/store/logs")
        body = {
            "hwid": str(self._get_hwid() or "").strip().upper(),
            "store_name": str(cfg.get("store_name") or "Magaza")[:80],
            "license_key": str(cfg.get("license_key") or "").strip(),
            "logs": logs,
        }
        try:
            req = urllib.request.Request(
                target,
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": f"GhostDetection-Logs/{APP_VERSION}",
                    "X-Ghost-HWID": body["hwid"],
                    "X-Ghost-License-Key": body["license_key"],
                },
                method="POST",
            )
            with hub_link.urlopen(req, timeout=10.0, private=True) as resp:
                ok = 200 <= resp.status < 300
            return {"ok": ok, "lines": len(logs.get("lines") or [])}
        except Exception as exc:
            if self._logger:
                self._logger.warning("Uzaktan tani logu gonderilemedi: %s", exc)
            return {"ok": False, "error": str(exc)}

    def send_heartbeat(self) -> Dict[str, Any]:
        cfg = self._get_config() or {}
        payload = self.build_heartbeat_payload()
        explicit_url = str(cfg.get("heartbeat_url", "") or "").strip()
        in_test_env = bool(
            os.environ.get("PYTEST_CURRENT_TEST")
            or os.environ.get("GITHUB_ACTIONS")
            or os.environ.get("GHOST_NO_AUTOSTART", "0").strip() == "1"
        )
        default_hub = "" if (in_test_env and not explicit_url) else os.environ.get("GHOST_HUB_HEARTBEAT_URL", hub_link.default_hub_origin() + "/api/heartbeat").strip()
        url = explicit_url or default_hub
        ok: Optional[bool] = None
        fb_ok: Optional[bool] = None
        if url.startswith(("http://", "https://")):
            # A hub that is not encrypted yet only hears that the shop is alive. Anybody on the way could read more, and
            # could answer in its place.
            safe = hub_link.HUB.is_safe(url)
            wire_payload = payload if safe else {k: v for k, v in payload.items() if k != "pilot_report"}
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps({"store_id": payload.get("hwid", ""), "payload": wire_payload}).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "User-Agent": f"GhostDetection-Heartbeat/{APP_VERSION}",
                        "X-Fleet-Token": str(cfg.get("heartbeat_token", "") or "") if safe else "",
                    },
                    method="POST",
                )
                with hub_link.urlopen(req, timeout=4.0) as resp:
                    ok = 200 <= resp.status < 300
                    if ok and safe and self._on_remote_command is not None:
                        try:
                            resp_data = json.loads(resp.read().decode("utf-8", "ignore"))
                            # Automatic remote trial/license extension sync over TLS-verified Hub heartbeat
                            hub_exp = str(resp_data.get("license_expires_ymd") or "").strip()
                            hub_cams = int(resp_data.get("license_max_cameras") or 0)
                            hub_status = str(resp_data.get("license_status") or "").strip().lower()
                            cur_exp = str(cfg.get("license_expires_ymd") or "").strip()
                            cur_cams = int(cfg.get("license_max_cameras") or 0)
                            if hub_status == "active" and (
                                (len(hub_exp) == 8 and hub_exp.isdigit() and (not cur_exp or hub_exp > cur_exp))
                                or (hub_cams > 0 and hub_cams != cur_cams and hub_cams > cur_cams)
                            ):
                                self._on_remote_command({
                                    "command": "extend_trial",
                                    "payload": {
                                        "expires_ymd": hub_exp if len(hub_exp) == 8 else "",
                                        "max_cameras": hub_cams if hub_cams > 0 else 0,
                                        "tier": str(resp_data.get("license_tier") or ""),
                                    },
                                })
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
    # 4. Silent Off-Hours OTA Code + Model Updater (Ed25519 + SHA-256 + Rollback)
    # ------------------------------------------------------------------
    def check_silent_update(self, *, update_mgr: Any = None, allow_hub_default: bool = True) -> Dict[str, Any]:
        cfg = self._get_config() or {}
        explicit_url = str(cfg.get("update_manifest_url", "") or "").strip()
        utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        use_hub = False
        url = explicit_url
        if not url and allow_hub_default:
            cand = self._hub_api_url("/api/ota/manifest")
            if hub_link.HUB.is_safe(cand):
                url = cand
                use_hub = True
        if not url or (not use_hub and not url.startswith("https://")):
            with self._lock:
                self.status["last_update_check_utc"] = utc_now
                self.status["last_update_result"] = (
                    "Güncelleme sunucusu tanımlı değil (yerel mod)" if not explicit_url else "Güncelleme adresi HTTPS olmalıdır; kontrol atlandı."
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
        restart_required = False
        try:
            req = urllib.request.Request(url, headers={"User-Agent": f"GhostDetection-OTA/{APP_VERSION}"})
            if use_hub:
                with hub_link.urlopen(req, timeout=8.0, private=True) as resp:
                    manifest = json.loads(resp.read().decode("utf-8"))
            else:
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    manifest = json.loads(resp.read().decode("utf-8"))

            if not isinstance(manifest, dict) or manifest.get("available") is False:
                msg = "Yayınlanmış yeni OTA güncellemesi yok."
            else:
                if not vendor_signing.verify_manifest(manifest):
                    raise ValueError("OTA manifest Ed25519 satıcı imzası geçersiz")
                # Prefer UpdateRollbackManager when present (supports BOTH signed code ZIP bundles + models + auto-rollback!)
                if update_mgr is not None and (manifest.get("bundle") or manifest.get("models")):
                    res = update_mgr.apply_manifest(manifest)
                    if not res.get("ok"):
                        raise ValueError(str(res.get("error") or "OTA uygulanamadi (geri alindi)"))
                    updated = list(res.get("updated_files") or [])
                    restart_required = bool(res.get("restart_required"))
                else:
                    for item in manifest.get("models", []):
                        fname = Path(str(item.get("filename", ""))).name
                        dl_url = str(item.get("url", ""))
                        want_sha = str(item.get("sha256", "")).lower().strip()
                        if fname not in allowed_targets or len(want_sha) != 64:
                            continue
                        if not (dl_url.startswith("https://") or (use_hub and hub_link.HUB.is_safe(dl_url))):
                            continue
                        dst = self._models_dir / fname
                        if dst.is_file() and hashlib.sha256(dst.read_bytes()).hexdigest().lower() == want_sha:
                            continue
                        tmp = dst.with_suffix(dst.suffix + ".download")
                        dl_req = urllib.request.Request(dl_url, headers={"User-Agent": f"GhostDetection-OTA/{APP_VERSION}"})
                        if use_hub:
                            with hub_link.urlopen(dl_req, timeout=45.0, private=True) as r2:
                                data = r2.read()
                        else:
                            with urllib.request.urlopen(dl_req, timeout=45.0) as r2:
                                data = r2.read()
                        if hashlib.sha256(data).hexdigest().lower() != want_sha:
                            continue
                        tmp.write_bytes(data)
                        tmp.replace(dst)
                        updated.append(fname)
                msg = f"{len(updated)} dosya Ed25519 doğrulamasıyla güncellendi: {', '.join(updated[:5])}" if updated else "Tüm sürüm ve modeller güncel."
                if updated and self._on_model_updated and not restart_required:
                    self._on_model_updated()
        except (urllib.error.URLError, OSError, json.JSONDecodeError, ValueError, TimeoutError) as exc:
            msg = f"Güncelleme kontrolü başarısız: {exc}"
            if self._logger:
                self._logger.warning("%s", msg)
        with self._lock:
            self.status["last_update_check_utc"] = utc_now
            self.status["last_update_result"] = msg
        return {"ok": True, "updated": updated, "restart_required": restart_required, "message": msg}

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.status)


def _evidence_url(hub_url: str, action: str) -> str:
    target = (hub_url or os.environ.get("GHOST_HUB_EVIDENCE_URL") or (hub_link.default_hub_origin() + "/api/evidence/upload")).strip()
    return f"{target.rsplit('/', 1)[0]}/{action}" if target.startswith(("http://", "https://")) else ""


def _evidence_request(url: str, body: Dict[str, Any], hwid: str, license_key: str) -> urllib.request.Request:
    who = {"hwid": str(hwid or "").strip().upper(), "license_key": str(license_key or "").strip()}
    return urllib.request.Request(
        url,
        data=json.dumps({**body, **who}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": f"GhostDetection-Evidence/{APP_VERSION}",
            "X-Ghost-HWID": who["hwid"],
            "X-Ghost-License-Key": who["license_key"],
        },
        method="POST",
    )


def upload_evidence_to_hub_async(
    *,
    event: Dict[str, Any],
    hwid: str,
    store_name: str,
    license_key: str = "",
    hub_url: str = "",
    keep_hours: float = 48.0,
    logger: Any = None,
) -> None:
    """The hub keeps a copy of a certain alarm (video and picture, heads hidden) for a shop that has switched that on.

    It deletes it after `keep_hours`, like the shop itself, unless `tell_hub_about_evidence` says to keep it."""
    target = _evidence_url(hub_url, "upload")
    video_path = str(event.get("video_path") or "").strip()
    thumb_path = str(event.get("suspect_image_path") or event.get("full_frame_path") or "").strip()
    if not target or not (video_path or thumb_path):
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
            body = {
                "clip_id": str(event.get("id") or ""),
                "store_name": str(store_name or "Magaza"),
                "camera_name": str(event.get("camera_name") or "Kamera 1"),
                "reason": str(event.get("reason") or "Supheli gizleme"),
                "confidence": float(event.get("confidence") or 0.0),
                "level": str(event.get("level") or "alarm"),
                "video_b64": v_b64,
                "thumb_b64": t_b64,
                "keep_hours": float(keep_hours),
            }
            with hub_link.urlopen(_evidence_request(target, body, hwid, license_key), timeout=15.0, private=True):
                pass
        except Exception as exc:
            if logger:
                logger.warning("Sunucu yedegi alinamadi (id=%s): %s", event.get("id", ""), exc)

    threading.Thread(target=_worker, name="hub-evidence-upload", daemon=True).start()


def tell_hub_about_evidence(action: str, alert_id: str, *, hwid: str, license_key: str, hub_url: str = "") -> Optional[bool]:
    """`keep` a copy as evidence, or `delete` it. Whether there was one; None: the hub could not be asked."""
    try:
        request = _evidence_request(_evidence_url(hub_url, action), {"clip_id": str(alert_id)}, hwid, license_key)
        with hub_link.urlopen(request, timeout=6.0, private=True) as resp:
            answer = json.loads(resp.read().decode("utf-8", "ignore"))
        return bool(answer.get("deleted") or answer.get("kept"))
    except (OSError, ValueError, AttributeError):
        return None
