"""Service & Camera Health Monitor, Step-by-Step Diagnostics, and Performance Reports.

Provides:
  1) Real-time service health: per-camera connectivity, last frame age, measured FPS,
     reconnect count, downtime, disk free space, model status, and actionable warnings.
  2) Step-by-step connection diagnostics for operators troubleshooting cameras, network, or remote mobile access.
  3) Per-store and per-camera performance report: false alarms, operator-reported missed events,
     camera downtime, and average alert detection latency.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Dict, List, Optional

from gpu_twin import graphics
from system_setup import get_local_lan_ip
from version import APP_VERSION


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class MissedEventStore:
    """Stores operator-logged missed theft events per camera for honest recall/performance reporting."""

    def __init__(self, config_dir: Path) -> None:
        self.path = Path(config_dir) / "missed_events.json"
        self._lock = threading.Lock()

    def list_events(self) -> List[Dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return list(raw) if isinstance(raw, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def add_event(self, camera_name: str, note: str = "", actor: str = "staff", occurred_at: str = "") -> Dict[str, Any]:
        entry = {
            "id": f"miss_{int(time.time() * 1000)}",
            "utc": _utc_now(),
            "occurred_at": (occurred_at or datetime.now().strftime("%d.%m.%Y %H:%M")).strip()[:40],
            "camera_name": (camera_name or "Kamera 1").strip()[:64],
            "note": (note or "").strip()[:240],
            "actor": (actor or "staff").strip()[:64],
        }
        with self._lock:
            items = self.list_events()
            items.insert(0, entry)
            items = items[:300]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.path)
        return entry


def build_service_health(
    detector: Any,
    config: Dict[str, Any],
    data_root: Path,
    tunnel_status: Optional[Dict[str, Any]] = None,
    firebase_status: Optional[Dict[str, Any]] = None,
    started_ts: float = 0.0,
) -> Dict[str, Any]:
    """Build complete service & per-camera health snapshot with actionable Turkish warnings."""
    disk = {"free_gb": 0.0, "total_gb": 0.0, "used_pct": 0.0, "ok": True}
    try:
        du = shutil.disk_usage(str(data_root))
        free_gb = round(du.free / (1024.0 ** 3), 2)
        total_gb = round(du.total / (1024.0 ** 3), 2)
        used_pct = round((du.used / max(1, du.total)) * 100.0, 1)
        disk = {"free_gb": free_gb, "total_gb": total_gb, "used_pct": used_pct, "ok": free_gb >= 2.0}
    except OSError:
        disk["ok"] = False

    cams = detector.get_camera_statuses() if detector is not None else []
    st = dict(detector.stats) if detector is not None else {}
    warnings: List[Dict[str, str]] = []

    model_loaded = bool(st.get("model_loaded", False))
    if not model_loaded:
        warnings.append({
            "severity": "error",
            "component": "model",
            "title": "Yapay zeka modeli yüklü değil",
            "cause": str(st.get("error") or "Model dosyaları yükleniyor veya eksik."),
            "remedy": "Sağlık sayfasında birkaç saniye bekleyin; devam ederse kurulum klasöründeki model dosyalarını doğrulayın.",
        })

    if not cams:
        warnings.append({
            "severity": "warn",
            "component": "camera",
            "title": "Kayıtlı kamera yok",
            "cause": "Henüz USB veya IP/RTSP kamera eklenmemiş.",
            "remedy": "Kurulum Sihirbazı > Kamera Bul adımından otomatik tarama yapın veya RTSP adresi girin.",
        })

    enriched_cams: List[Dict[str, Any]] = []
    for c in cams:
        connected = bool(c.get("connected", False))
        age = c.get("last_frame_age_sec")
        stale = connected and age is not None and float(age) > 5.0
        level = "ok"
        if not connected:
            level = "error"
            warnings.append({
                "severity": "error",
                "component": f"camera:{c.get('name', '')}",
                "title": f"{c.get('name', 'Kamera')} bağlantısı yok",
                "cause": str(c.get("error") or "Kameradan görüntü akışı alınamıyor."),
                "remedy": "Kablo/Wi-Fi bağlantısını ve RTSP kullanıcı/şifresini kontrol edip 'Tekrar Bağlan' butonuna basın.",
            })
        elif stale:
            level = "warn"
            warnings.append({
                "severity": "warn",
                "component": f"camera:{c.get('name', '')}",
                "title": f"{c.get('name', 'Kamera')} akışı dondu ({age} sn)",
                "cause": "Son kareden bu yana 5 saniyeden fazla geçti.",
                "remedy": "Kamera yeniden bağlanmayı deniyor; sorun sürerse NVR ağ trafiğini kontrol edin.",
            })
        enriched_cams.append({**c, "health_level": level, "stale": stale})

    if not disk["ok"]:
        warnings.append({
            "severity": "error",
            "component": "disk",
            "title": f"Disk alanı kritik ({disk['free_gb']} GB boş)",
            "cause": "Kanıt klipleri için yeterli boş disk alanı kalmadı.",
            "remedy": "Eski klipleri temizleyin (KVKK Temizlik) veya diskte en az 5 GB yer açın.",
        })

    if st.get("too_slow"):
        hw = st.get("hardware_telemetry") or {}
        warnings.append({
            "severity": "warn",
            "component": "speed",
            "title": "Bilgisayar yetişemiyor",
            "cause": "Yapay zekâ görüntüye yeterince sık bakamıyor, hırsızlık kaçabilir. "
                     f"İşlemci %{float(hw.get('cpu_pct') or 0):.0f}, bellek %{float(hw.get('ram_pct') or 0):.0f} dolu.",
            "remedy": "Açık oyunları ve ağır programları kapatın. Sürerse kamera sayısını azaltın.",
        })

    t_st = tunnel_status or {}
    if config.get("cloudflare_tunnel_enabled", True) and not t_st.get("running"):
        warnings.append({
            "severity": "warn",
            "component": "remote_tunnel",
            "title": "Uzaktan Mobil Erişim Tüneli kapalı",
            "cause": str(t_st.get("error") or "Cloudflare Tüneli henüz başlatılmadı."),
            "remedy": "Telefonun mağaza Wi-Fi dışında da (4G/5G) bağlanabilmesi için Kurulum > Mobil sekmesinden 'Uzaktan Erişimi Başlat' butonuna basın.",
        })

    overall = "ok"
    if any(w["severity"] == "error" for w in warnings):
        overall = "error"
    elif warnings:
        overall = "warn"

    return {
        "ok": overall != "error",
        "overall_status": overall,
        "version": APP_VERSION,
        "utc": _utc_now(),
        "uptime_sec": int(max(0.0, time.time() - started_ts)) if started_ts > 0 else 0,
        "model": {
            "loaded": model_loaded,
            "backend": str(st.get("infer_backend", "")),
            "graphics_chip": graphics.in_use(),
            "model_name": str(st.get("model_name", "")),
            "stgcn_backend": str(st.get("stgcn_backend", "")),
            "temporal_backend": str(st.get("temporal_backend", "")),
            "multimodal_loaded": bool(st.get("multimodal_loaded", False)),
            "preview_fps": float(st.get("fps", 0.0)),
            "analyze_fps": float(st.get("analyze_fps", 0.0)),
            "latency_ms": float(st.get("latency_ms", 0.0)),
            "stage_ms": dict(st.get("stage_ms", {})),
        },
        "disk": disk,
        "cameras": enriched_cams,
        "cameras_online": sum(1 for c in enriched_cams if c["connected"]),
        "cameras_total": len(enriched_cams),
        "tunnel": t_st,
        "firebase": firebase_status or {},
        "warnings": warnings,
    }


def run_step_by_step_diagnostics(
    detector: Any,
    config: Dict[str, Any],
    data_root: Path,
    tunnel_status: Optional[Dict[str, Any]] = None,
    firebase_status: Optional[Dict[str, Any]] = None,
    port: int = 8080,
) -> Dict[str, Any]:
    """Run an operator-friendly 6-step diagnostic checklist for connection & setup issues."""
    steps: List[Dict[str, Any]] = []

    # 1. Engine & Models (all 4 AI brains)
    model_ok = bool(detector and detector.stats.get("model_loaded"))
    layers = []
    if model_ok:
        st_m = detector.stats
        layers.append(f"YOLO ({st_m.get('infer_backend', 'openvino')})")
        if st_m.get("stgcn_loaded"):
            layers.append(f"ST-GCN ({st_m.get('stgcn_backend', 'onnx+graph')})")
        if st_m.get("temporal_loaded"):
            layers.append(f"R(2+1)D ({st_m.get('temporal_backend', 'onnx-int8')})")
        if st_m.get("multimodal_loaded"):
            layers.append("Multimodal Ensemble")
    steps.append({
        "step": 1,
        "title": "Yapay Zeka Motoru ve 4 Katmanlı Modeller",
        "status": "pass" if model_ok else "fail",
        "detail": (f"{len(layers)}/4 yapay zekâ katmanı aktif: " + " + ".join(layers)) if model_ok else "AI modeli henüz yüklenmedi.",
        "fix": "İşlem gerekmiyor." if model_ok else "Sunucuyu yeniden başlatın veya kurulum klasöründeki OpenVINO/ONNX modellerini kontrol edin.",
    })

    # 2. Writable Data Directory & Disk
    write_ok = False
    free_gb = 0.0
    try:
        probe = data_root / ".diag_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        write_ok = True
        free_gb = round(shutil.disk_usage(str(data_root)).free / (1024.0 ** 3), 2)
    except OSError:
        write_ok = False
    steps.append({
        "step": 2,
        "title": "Veri Klasörü ve Disk Alanı",
        "status": "pass" if (write_ok and free_gb >= 2.0) else ("warn" if write_ok else "fail"),
        "detail": f"Yazma izni açık, boş alan: {free_gb} GB ({data_root})" if write_ok else f"Veri klasörüne yazılamıyor: {data_root}",
        "fix": "İşlem gerekmiyor." if (write_ok and free_gb >= 2.0) else "Diskte yer açın veya ProgramData klasör yazma izinlerini kontrol edin.",
    })

    # 3. Camera Connectivity
    cams = detector.get_camera_statuses() if detector else []
    online = sum(1 for c in cams if c.get("connected"))
    cam_status = "pass" if (cams and online == len(cams)) else ("warn" if online > 0 else "fail")
    steps.append({
        "step": 3,
        "title": "Kamera Bağlantısı",
        "status": cam_status,
        "detail": f"{online}/{len(cams)} kamera aktif görüntü veriyor." if cams else "Hiç kamera tanımlı değil.",
        "fix": "İşlem gerekmiyor." if cam_status == "pass" else "USB kameranın başka uygulama (Zoom/OBS) tarafından kullanılmadığını veya RTSP IP/şifresini doğrulayın.",
    })

    # 4. Local Network (LAN)
    lan_ip = get_local_lan_ip()
    lan_ok = bool(lan_ip and not lan_ip.startswith("127."))
    steps.append({
        "step": 4,
        "title": "Mağaza İçi Yerel Ağ (LAN)",
        "status": "pass" if lan_ok else "warn",
        "detail": f"Yerel adres: http://{lan_ip}:{port}" if lan_ok else "Yalnızca localhost (127.0.0.1) tespit edildi.",
        "fix": "İşlem gerekmiyor." if lan_ok else "Bilgisayarı mağaza modemine/Wi-Fi ağına bağlayın.",
    })

    # 5. Remote Mobile Access (Outside Wi-Fi / 4G-5G)
    t_st = tunnel_status or {}
    t_url = str(t_st.get("public_url") or "")
    t_ok = bool(t_st.get("running") and t_url)
    steps.append({
        "step": 5,
        "title": "İnternet Üzerinden Uzaktan Mobil Erişim (4G/5G)",
        "status": "pass" if t_ok else "warn",
        "detail": f"Aktif uzaktan adres: {t_url}" if t_ok else (str(t_st.get("error") or "Cloudflare Tüneli kapalı — telefon şu an sadece aynı Wi-Fi'de bağlanabilir.")),
        "fix": "Telefon farklı ağda veya mobil verideyken bile anında bağlanır." if t_ok else "Kurulum > Mobil sekmesinden 'Uzaktan Erişimi Başlat' butonuna tıklayın (ücretsiz, port açma gerektirmez).",
    })

    # 6. Push Notifications (Firebase)
    fb_st = firebase_status or {}
    fb_ok = bool(fb_st.get("configured"))
    steps.append({
        "step": 6,
        "title": "Arka Plan Telefon Bildirimi (FCM Push)",
        "status": "pass" if fb_ok else "warn",
        "detail": f"Firebase bağlı (Proje: {fb_st.get('project_id', '')})" if fb_ok else "Firebase Service Account henüz yüklenmedi (canlı WebSocket bildirimi aktif).",
        "fix": "Kilitli telefon ekranında bile anlık uyarı düşer." if fb_ok else "İsteğe bağlı: Kilitli ekran push için Firebase JSON dosyasını Kurulum > Mobil bölümünden yükleyin.",
    })

    return {
        "ok": all(s["status"] != "fail" for s in steps),
        "utc": _utc_now(),
        "steps": steps,
    }


def build_store_camera_performance_report(
    detector: Any,
    store_name: str,
    missed_store: Optional[MissedEventStore] = None,
) -> Dict[str, Any]:
    """Per-store and per-camera report: false alarms, missed events, downtime, avg alert latency."""
    alerts = list(detector.alerts_history) if detector is not None else []
    cam_statuses = {c["name"]: c for c in (detector.get_camera_statuses() if detector is not None else [])}
    missed = missed_store.list_events() if missed_store is not None else []

    by_cam: Dict[str, Dict[str, Any]] = {}
    for cname, cs in cam_statuses.items():
        by_cam[cname] = {
            "camera_name": cname,
            "connected": bool(cs.get("connected", False)),
            "measured_fps": float(cs.get("measured_fps", 0.0)),
            "downtime_sec": float(cs.get("downtime_sec", 0.0)),
            "reconnect_count": int(cs.get("reconnect_count", 0)),
            "total_alerts": 0,
            "confirmed": 0,
            "false_alarms": 0,
            "pending": 0,
            "missed_events": 0,
            "latencies_ms": [],
        }

    for a in alerts:
        cname = str(a.get("camera_name") or "Kamera 1")
        row = by_cam.setdefault(
            cname,
            {
                "camera_name": cname,
                "connected": False,
                "measured_fps": 0.0,
                "downtime_sec": 0.0,
                "reconnect_count": 0,
                "total_alerts": 0,
                "confirmed": 0,
                "false_alarms": 0,
                "pending": 0,
                "missed_events": 0,
                "latencies_ms": [],
            },
        )
        row["total_alerts"] += 1
        st = str(a.get("status") or "pending").lower()
        if st in ("caught", "confirmed", "keep_evidence"):
            row["confirmed"] += 1
        elif st == "false_alarm":
            row["false_alarms"] += 1
        else:
            row["pending"] += 1
        lat = float(a.get("detect_latency_ms") or 0.0)
        if lat > 0:
            row["latencies_ms"].append(lat)

    for m in missed:
        cname = str(m.get("camera_name") or "Kamera 1")
        row = by_cam.setdefault(
            cname,
            {
                "camera_name": cname,
                "connected": False,
                "measured_fps": 0.0,
                "downtime_sec": 0.0,
                "reconnect_count": 0,
                "total_alerts": 0,
                "confirmed": 0,
                "false_alarms": 0,
                "pending": 0,
                "missed_events": 0,
                "latencies_ms": [],
            },
        )
        row["missed_events"] += 1

    cameras_out: List[Dict[str, Any]] = []
    tot_alerts = tot_conf = tot_fp = tot_missed = 0
    tot_downtime = 0.0
    all_lats: List[float] = []

    for row in by_cam.values():
        labeled = row["confirmed"] + row["false_alarms"]
        prec = round((row["confirmed"] / labeled) * 100.0, 1) if labeled > 0 else None
        fpr = round((row["false_alarms"] / labeled) * 100.0, 1) if labeled > 0 else None
        rec_denom = row["confirmed"] + row["missed_events"]
        recall_est = round((row["confirmed"] / rec_denom) * 100.0, 1) if rec_denom > 0 else None
        avg_lat = round(sum(row["latencies_ms"]) / len(row["latencies_ms"]), 1) if row["latencies_ms"] else float(
            (detector.stats.get("latency_ms", 0.0) if detector else 0.0)
        )
        all_lats.extend(row["latencies_ms"])
        tot_alerts += row["total_alerts"]
        tot_conf += row["confirmed"]
        tot_fp += row["false_alarms"]
        tot_missed += row["missed_events"]
        tot_downtime += row["downtime_sec"]
        cameras_out.append({
            "camera_name": row["camera_name"],
            "connected": row["connected"],
            "measured_fps": row["measured_fps"],
            "total_alerts": row["total_alerts"],
            "confirmed": row["confirmed"],
            "false_alarms": row["false_alarms"],
            "pending": row["pending"],
            "missed_events": row["missed_events"],
            "precision_pct": prec,
            "false_alarm_rate_pct": fpr,
            "estimated_recall_pct": recall_est,
            "downtime_sec": round(row["downtime_sec"], 1),
            "reconnect_count": row["reconnect_count"],
            "avg_alert_latency_ms": avg_lat,
        })

    tot_labeled = tot_conf + tot_fp
    store_summary = {
        "store_name": store_name,
        "utc": _utc_now(),
        "total_alerts": tot_alerts,
        "confirmed": tot_conf,
        "false_alarms": tot_fp,
        "missed_events": tot_missed,
        "precision_pct": round((tot_conf / tot_labeled) * 100.0, 1) if tot_labeled > 0 else None,
        "false_alarm_rate_pct": round((tot_fp / tot_labeled) * 100.0, 1) if tot_labeled > 0 else None,
        "total_downtime_sec": round(tot_downtime, 1),
        "avg_alert_latency_ms": round(sum(all_lats) / len(all_lats), 1) if all_lats else float(
            (detector.stats.get("latency_ms", 0.0) if detector else 0.0)
        ),
    }
    return {
        "store": store_summary,
        "cameras": cameras_out,
        "recent_missed_events": missed[:25],
    }
