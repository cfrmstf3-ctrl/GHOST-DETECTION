"""Store Health Watchdog & Evening Boss Telegram Reporter.

Provides 3 zero-cost commercial reliability features:
  1. Camera Disconnect / Freeze Watchdog (`CameraHealthWatchdog`):
     Monitors every camera slot; if any camera disconnects or stops producing fresh frames
     for >= `offline_minutes` (default 3 min), sends an immediate Turkish Telegram warning
     and later sends a recovery notice with exact downtime duration.
  2. PC / Service Power-Outage & Shutdown Watchdog (`PowerOutageWatchdog`):
     Persists a 60s heartbeat file (`last_alive.json`). On graceful stop, notifies Telegram;
     on boot after an unexpected power cut / crash (>= 3 min offline), immediately notifies
     the boss how long the PC stayed offline.
  3. Automatic Evening Boss Telegram Summary (`DailyBossReporter`):
     Tracks real hourly visitor traffic, camera uptime percentage, today's red alarms
     (confirmed / false / pending), and Gemini AI clips reviewed. Automatically sends one
     crisp executive report at `closing_time` (e.g. 22:00) and powers `/ozet`.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


def _parse_hhmm(value: str, default_h: int = 22, default_m: int = 0) -> Tuple[int, int]:
    raw = str(value or "").strip()
    if ":" in raw:
        parts = raw.split(":", 1)
        try:
            h = max(0, min(23, int(parts[0])))
            m = max(0, min(59, int(parts[1])))
            return h, m
        except ValueError:
            pass
    return default_h, default_m


class CameraHealthWatchdog:
    """Watches every camera for disconnects or frozen streams (>= offline_minutes) and notifies Telegram."""

    def __init__(self, send_fn: Callable[[str], bool], offline_minutes: float = 3.0) -> None:
        self._send = send_fn
        self.offline_minutes = max(1.0, float(offline_minutes))
        self._lock = threading.Lock()
        # cam_name -> first offline/frozen epoch timestamp
        self._down_since: Dict[str, float] = {}
        # cam_name -> whether offline alert was already sent for this outage
        self._alerted: Dict[str, bool] = {}

    def check(
        self,
        camera_statuses: List[Dict[str, Any]],
        store_name: str = "Mağaza 1",
        now: Optional[float] = None,
        offline_minutes: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Evaluate camera statuses and fire disconnect/recovery Telegram notifications."""
        t = time.time() if now is None else float(now)
        thr_sec = max(60.0, float(offline_minutes if offline_minutes is not None else self.offline_minutes) * 60.0)
        events: List[Dict[str, Any]] = []

        with self._lock:
            for cs in camera_statuses or []:
                cam = str(cs.get("name") or cs.get("camera_name") or "Kamera 1")
                connected = bool(cs.get("connected", False))
                age_sec = cs.get("last_frame_age_sec")
                stale = age_sec is not None and float(age_sec) >= thr_sec
                is_down = (not connected) or stale

                if is_down:
                    since = self._down_since.setdefault(cam, t)
                    if t < since:
                        self._down_since[cam] = since = t
                    down_sec = t - since
                    # If the stream already reports a frame age >= threshold, honor that immediately
                    if stale and age_sec is not None:
                        down_sec = max(down_sec, float(age_sec))
                    if down_sec >= thr_sec and not self._alerted.get(cam, False):
                        mins = max(1, int(round(down_sec / 60.0)))
                        err_txt = str(cs.get("error") or "").strip()
                        reason = f"Akış alınamıyor ({err_txt})" if err_txt else "Kamera görüntüsü dondu veya bağlantı koptu"
                        msg = (
                            f"⚠️ KAMERA KOPMA UYARISI — {store_name}\n"
                            f"📹 {cam} kamerası {mins} dk'dır kapalı/donuk!\n"
                            f"Sebep: {reason}. Kablo, güç veya ağ bağlantısını kontrol edin."
                        )
                        sent = bool(self._send(msg))
                        self._alerted[cam] = True
                        events.append({"type": "offline", "camera": cam, "down_min": mins, "sent": sent, "text": msg})
                else:
                    if cam in self._down_since:
                        since = self._down_since.pop(cam)
                        was_alerted = self._alerted.pop(cam, False)
                        if was_alerted:
                            mins = max(1, int(round(max(0.0, t - since) / 60.0)))
                            msg = (
                                f"✅ KAMERA GERİ GELDİ — {store_name}\n"
                                f"📹 {cam} kamerası tekrar çevrimiçi (kesinti: {mins} dk)."
                            )
                            sent = bool(self._send(msg))
                            events.append({"type": "recovered", "camera": cam, "down_min": mins, "sent": sent, "text": msg})
        return events


class PowerOutageWatchdog:
    """Detects unexpected store PC power cuts / crashes via persistent `last_alive.json`."""

    def __init__(self, state_path: Path, send_fn: Callable[[str], bool], outage_minutes: float = 3.0) -> None:
        self.path = Path(state_path)
        self._send = send_fn
        self.outage_sec = max(60.0, float(outage_minutes) * 60.0)

    def _read(self) -> Optional[Dict[str, Any]]:
        try:
            if self.path.is_file():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except (OSError, json.JSONDecodeError, ValueError):
            pass
        return None

    def _write(self, ts: float, clean_shutdown: bool) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"ts": float(ts), "clean_shutdown": bool(clean_shutdown)}), encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            pass

    def on_startup(self, store_name: str = "Mağaza 1", now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        t = time.time() if now is None else float(now)
        prev = self._read()
        self._write(t, clean_shutdown=False)
        if not prev or "ts" not in prev:
            return None
        gap = max(0.0, t - float(prev.get("ts") or t))
        if gap < self.outage_sec:
            return None
        mins = max(1, int(round(gap / 60.0)))
        clean = bool(prev.get("clean_shutdown", False))
        if not clean:
            msg = (
                f"⚡ ELEKTRİK / SİSTEM KESİNTİSİ — {store_name}\n"
                f"Mağaza bilgisayarı yaklaşık {mins} dk kapalı kaldı ve şimdi tekrar aktif!\n"
                f"Kameralar ve yapay zeka izlemesi otomatik yeniden başlatıldı."
            )
            sent = bool(self._send(msg))
            return {"type": "unexpected_outage", "down_min": mins, "sent": sent, "text": msg}
        msg = f"🟢 SERVİS AKTİF — {store_name}\nGhost Detection Pro yeniden başlatıldı ({mins} dk aradan sonra çevrimiçi)."
        sent = bool(self._send(msg))
        return {"type": "restart_online", "down_min": mins, "sent": sent, "text": msg}

    def touch(self, now: Optional[float] = None) -> None:
        self._write(time.time() if now is None else float(now), clean_shutdown=False)

    def on_shutdown(self, store_name: str = "Mağaza 1", now: Optional[float] = None) -> Dict[str, Any]:
        t = time.time() if now is None else float(now)
        self._write(t, clean_shutdown=True)
        msg = f"🔴 SERVİS KAPATILDI — {store_name}\nMağaza bilgisayarı veya Ghost Detection servisi kapatılıyor."
        sent = bool(self._send(msg))
        return {"type": "clean_shutdown", "sent": sent, "text": msg}


class DailyBossReporter:
    """Accumulates real daily store telemetry & sends the evening executive summary to Telegram."""

    def __init__(self, state_path: Path, send_fn: Callable[[str], bool]) -> None:
        self.path = Path(state_path)
        self._send = send_fn
        self._lock = threading.Lock()
        self._data: Dict[str, Any] = self._load_or_init()

    @staticmethod
    def _empty_day(day_iso: str) -> Dict[str, Any]:
        return {
            "day": day_iso,
            "hourly_visitors": [0] * 24,
            "visitors_total": 0,
            "last_seen_visitors_counter": 0,
            "cam_online_samples": 0,
            "cam_total_samples": 0,
            "last_sent_day": "",
        }

    def _load_or_init(self) -> Dict[str, Any]:
        today = datetime.now().strftime("%Y-%m-%d")
        try:
            if self.path.is_file():
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    if raw.get("day") == today:
                        return raw
                    # Preserve last_sent_day across midnight rollover
                    d = self._empty_day(today)
                    d["last_sent_day"] = str(raw.get("last_sent_day") or "")
                    return d
        except (OSError, json.JSONDecodeError, ValueError):
            pass
        return self._empty_day(today)

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            pass

    def _ensure_day(self, dt: datetime) -> None:
        day_iso = dt.strftime("%Y-%m-%d")
        if self._data.get("day") != day_iso:
            prev_sent = str(self._data.get("last_sent_day") or "")
            self._data = self._empty_day(day_iso)
            self._data["last_sent_day"] = prev_sent

    def record_sample(self, stats: Dict[str, Any], dt: Optional[datetime] = None) -> None:
        """Called every ~30s to accumulate visitor delta, busiest hour, and camera uptime."""
        now_dt = dt or datetime.now()
        with self._lock:
            self._ensure_day(now_dt)
            cams = stats.get("camera_statuses") or []
            if cams:
                online = sum(1 for c in cams if c.get("connected"))
                self._data["cam_online_samples"] = int(self._data.get("cam_online_samples", 0)) + online
                self._data["cam_total_samples"] = int(self._data.get("cam_total_samples", 0)) + len(cams)

            cur_vis = int(stats.get("visitors_today", 0) or 0)
            prev_vis = int(self._data.get("last_seen_visitors_counter", 0) or 0)
            delta = cur_vis - prev_vis if cur_vis >= prev_vis else cur_vis
            if delta > 0:
                self._data["visitors_total"] = int(self._data.get("visitors_total", 0)) + delta
                hv = list(self._data.get("hourly_visitors") or [0] * 24)
                hv[now_dt.hour] = int(hv[now_dt.hour]) + delta
                self._data["hourly_visitors"] = hv
            self._data["last_seen_visitors_counter"] = cur_vis
            self._save()

    def build_report_text(
        self,
        *,
        store_name: str,
        alerts: List[Dict[str, Any]],
        stats: Dict[str, Any],
        dt: Optional[datetime] = None,
    ) -> str:
        now_dt = dt or datetime.now()
        day_tr = now_dt.strftime("%d.%m.%Y")
        day_alerts = [a for a in (alerts or []) if str(a.get("timestamp", "")).startswith(day_tr)]

        red_alarms = [a for a in day_alerts if str(a.get("level", "alarm")).lower() == "alarm"]
        suspects = [a for a in day_alerts if str(a.get("level", "alarm")).lower() != "alarm"]
        confirmed = sum(1 for a in day_alerts if str(a.get("status", "")).lower() in ("caught", "confirmed"))
        false_a = sum(1 for a in day_alerts if str(a.get("status", "")).lower() == "false_alarm")
        pending = max(0, len(day_alerts) - confirmed - false_a)

        with self._lock:
            self._ensure_day(now_dt)
            visitors = int(self._data.get("visitors_total", 0) or 0)
            hv = list(self._data.get("hourly_visitors") or [0] * 24)
            on_s = int(self._data.get("cam_online_samples", 0) or 0)
            tot_s = int(self._data.get("cam_total_samples", 0) or 0)

        if sum(hv) > 0:
            best_h = max(range(24), key=lambda h: hv[h])
            peak_str = f"{best_h:02d}:00–{(best_h + 1) % 24:02d}:00"
        else:
            peak_str = "Veri yok"

        cams = stats.get("camera_statuses") or []
        cam_total = len(cams) or int(stats.get("camera_count", 1) or 1)
        cam_online = sum(1 for c in cams if c.get("connected")) if cams else int(stats.get("connected_cameras", 0) or 0)
        uptime_pct = (100.0 * on_s / float(tot_s)) if tot_s > 0 else (100.0 if cam_online >= cam_total else 0.0)
        vlm_calls = int(stats.get("vlm_calls_today", 0) or 0)

        verdict_bits: List[str] = []
        if confirmed:
            verdict_bits.append(f"{confirmed} onaylı")
        if false_a:
            verdict_bits.append(f"{false_a} yanlış")
        if pending:
            verdict_bits.append(f"{pending} bekleyen")
        verdict_detail = f" ({', '.join(verdict_bits)})" if verdict_bits else ""

        lines = [
            f"📊 Günlük Mağaza Özeti — {store_name} ({day_tr})",
            f"👥 Müşteri Trafiği: {visitors} kişi · En yoğun saat: {peak_str}",
            f"🚨 Kırmızı Alarm: {len(red_alarms)}{verdict_detail}" + (f" · Panel Notu: {len(suspects)}" if suspects else ""),
            f"📹 Kamera Sağlığı: {cam_online}/{cam_total} kamera (%{uptime_pct:.1f} aktif)",
            f"🧠 Gemini AI Doğrulama: {vlm_calls} klip incelendi",
            "🛡️ Sistem 7/24 kesintisiz izlemede.",
        ]
        return "\n".join(lines)

    def maybe_send_evening_summary(
        self,
        *,
        cfg: Dict[str, Any],
        alerts: List[Dict[str, Any]],
        stats: Dict[str, Any],
        dt: Optional[datetime] = None,
        force: bool = False,
    ) -> Optional[Dict[str, Any]]:
        now_dt = dt or datetime.now()
        if not force and not bool(cfg.get("daily_summary_enabled", True)):
            return None
        day_iso = now_dt.strftime("%Y-%m-%d")
        ch, cm = _parse_hhmm(str(cfg.get("closing_time", "22:00") or "22:00"))
        now_mins = now_dt.hour * 60 + now_dt.minute
        close_mins = ch * 60 + cm

        with self._lock:
            self._ensure_day(now_dt)
            if not force:
                if self._data.get("last_sent_day") == day_iso:
                    return None
                # Fire once local clock crosses closing_time (within a 2-hour delivery window)
                if not (close_mins <= now_mins <= close_mins + 120):
                    return None

        store = str(cfg.get("store_name") or "Mağaza 1")
        text = self.build_report_text(store_name=store, alerts=alerts, stats=stats, dt=now_dt)
        sent = bool(self._send(text))
        if sent:
            with self._lock:
                self._data["last_sent_day"] = day_iso
                self._save()
        return {"sent": sent, "day": day_iso, "text": text}
