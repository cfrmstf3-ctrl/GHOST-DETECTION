"""Incidents, Alerts, Evidence Media, Reports & Reviewable Calibration Router."""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timezone
import hashlib
import html as _html
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

from health_monitor import build_store_camera_performance_report
from incident_manager import FALSE_ALARM_REASONS, HASH_NOTE, REPORT_NOTE, VERDICT_TR
from ops_runtime import ensure_browser_mp4
from server_state import state
from system_setup import get_hardware_id

router = APIRouter()


class FeedbackPayload(BaseModel):
    verdict: str
    reason: str = ""


class ClaimPayload(BaseModel):
    staff_name: str = ""


class MissedEventPayload(BaseModel):
    camera_name: str = "Kamera 1"
    note: str = ""
    occurred_at: str = ""


class CalibrationActionPayload(BaseModel):
    revision_id: Optional[str] = None
    reason: str = ""


def _find_alert(alert_id: str) -> Optional[Dict[str, Any]]:
    """Also one that is no longer among the latest hundred: confirmed incidents are kept for months."""
    det = state.detector
    if det is None:
        return None
    for a in det.alerts_history:
        if str(a.get("id", "")) == str(alert_id):
            return a
    old = det.alert_store.find(alert_id) if det.alert_store is not None else None
    return det.incidents.enrich_alert(old) if old is not None else None


def _kept_alerts() -> List[Dict[str, Any]]:
    det = state.detector
    kept = det.alert_store.load_confirmed() if det is not None and det.alert_store is not None else []
    return [{**det.incidents.enrich_alert(a), "suspect_image_base64": ""} for a in kept]


def _case_alerts(case_id: str) -> List[Dict[str, Any]]:
    """The alerts of a case, the older ones too."""
    if state.detector is None:
        return []
    ids = state.detector.incidents.alert_ids(case_id) or [case_id]
    return [a for a in map(_find_alert, ids) if a is not None]


@router.get("/alerts")
async def get_alerts(request: Request, kept: bool = Query(default=False)):
    """The latest hundred. `kept`: confirmed incidents and those kept on purpose, however old."""
    if kept:
        return {"alerts": await asyncio.to_thread(_kept_alerts)}
    alerts = state.detector.alerts_history if state.detector else []
    if request.headers.get("X-Device-Token"):
        # Phones get alarm-level events only; single-cue "suspect" events stay on the admin panel.
        alerts = [a for a in alerts if a.get("level", "alarm") != "suspect"]
    return {"alerts": alerts}


@router.get("/alerts/{alert_id}")
async def get_alert_detail(alert_id: str):
    al = _find_alert(alert_id)
    if al is None:
        return JSONResponse({"ok": False, "error": "Olay bulunamadı"}, status_code=404)
    return {"ok": True, "alert": al}


@router.delete("/alerts/{alert_id}")
async def delete_alert(alert_id: str, request: Request):
    """Everything about one alert, for good: somebody asked for it (KVKK art. 7 and 11), or it is not needed any more."""
    if not state.is_admin_request(request):
        return JSONResponse({"ok": False, "error": "Kaydı yalnızca yönetici silebilir."}, status_code=403)
    try:
        done = await asyncio.to_thread(state.delete_alert, alert_id)
    except OSError:
        return JSONResponse(
            {"ok": False, "error": "Video şu anda izleniyor veya kaydediliyor. Videoyu kapatıp biraz sonra yeniden deneyin."},
            status_code=409,
        )
    if done is None:
        return JSONResponse({"ok": False, "error": "Olay bulunamadı"}, status_code=404)
    state.audit(request, "alert.delete", target=alert_id, summary=f"Olay kaydi, resimleri ve videosu silindi (sunucudaki kopya: {done['server_copy']})")
    return {"ok": True, **done}


def _admin_only() -> JSONResponse:
    """What leaves the program as a file is handed out by an administrator, not by a phone or a shop worker's account."""
    return JSONResponse({"ok": False, "error": "Bu belgeyi yalnızca yönetici alabilir."}, status_code=403)


def _privacy_state() -> Dict[str, Any]:
    store = state.detector.alert_store if state.detector is not None else None
    if store is None:
        return {"training": {"enabled": False, "clips": 0, "mb": 0.0, "deleted_on": ""}, "held": {"count": 0, "oldest_days": 0}}
    return {"training": store.archive_state(), "held": store.held()}


@router.get("/api/privacy")
async def api_privacy():
    """What is stored longer than the settings say: the copies for training, and what somebody has kept on purpose."""
    return {"ok": True, **await asyncio.to_thread(_privacy_state)}


@router.post("/api/privacy/training-copies/delete")
async def api_delete_training_copies(request: Request):
    if not state.is_admin_request(request):
        return JSONResponse({"ok": False, "error": "Kopyaları yalnızca yönetici silebilir."}, status_code=403)
    if state.detector is None or state.detector.alert_store is None:
        return JSONResponse({"ok": False, "error": "Motor hazır değil"}, status_code=503)
    gone = await asyncio.to_thread(state.detector.alert_store.delete_archive)
    state.audit(request, "privacy.training_copies_delete", summary=f"Egitim icin saklanan kopyalar silindi ({gone} dosya)")
    return {"ok": True, "deleted_files": gone, **await asyncio.to_thread(_privacy_state)}


@router.get("/alerts/{alert_id}/export.zip")
async def api_export_alert_zip(alert_id: str, request: Request):
    """The report and the files of an alert as one ZIP."""
    if not state.is_admin_request(request):
        return _admin_only()
    al = _find_alert(alert_id)
    if al is None:
        return JSONResponse({"ok": False, "error": "Olay bulunamadı"}, status_code=404)
    store_name = state.config_store.load().get("store_name", "Mağaza") if state.config_store else "Mağaza"
    others = _case_alerts(str(al.get("case_id") or alert_id))
    zbytes = await asyncio.to_thread(state.detector.incidents.build_alert_zip, alert_id, others or [al], store_name)
    state.audit(request, "alert.export_zip", target=alert_id, summary="Olay dosyasi (ZIP) indirildi")
    return Response(
        content=zbytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="olay_{alert_id}_tutanak_kanit.zip"'},
    )


@router.post("/alerts/{alert_id}/claim")
async def alert_claim(alert_id: str, payload: ClaimPayload, request: Request):
    if state.detector is None:
        return {"ok": False, "error": "Detector not initialized"}
    staff = (payload.staff_name or "").strip()
    if not staff:
        actor, _ = state.actor_info(request)
        staff = actor if actor != "yerel_konsol" else "Kasa / Yönetim Paneli"
    claim = state.detector.incidents.claim_alert(alert_id, staff)
    for item in state.detector.alerts_history:
        if str(item.get("id", "")) == str(alert_id) or (claim.get("case_id") and item.get("case_id") == claim["case_id"]):
            item["claimed_by"] = claim["claimed_by"]
            item["claimed_at"] = claim["claimed_at"]
    await state.broadcast_all({"type": "claim", "data": claim})
    if state.firebase_bridge is not None and state.firebase_bridge.configured:
        state.firebase_bridge.sync_claim_async(get_hardware_id(), alert_id, claim["claimed_by"], claim["claimed_at"])
    state.audit(request, "alert.claim", target=alert_id, summary=f"Vaka ustlenildi: {claim['claimed_by']}")
    return {"ok": True, "claim": claim}


@router.post("/alerts/{alert_id}/feedback")
async def alert_feedback(alert_id: str, payload: FeedbackPayload, request: Request):
    if state.detector is None:
        return {"ok": False, "error": "Detector not initialized"}
    res = state.detector.record_alert_feedback(alert_id, payload.verdict, false_alarm_reason=payload.reason)
    if res is None:
        return {"ok": False, "error": "Uyarı bulunamadı veya karar geçersiz"}
    await state.broadcast_all(
        {
            "type": "feedback",
            "id": alert_id,
            "status": res.get("status", ""),
            "false_alarm_reason": payload.reason,
        }
    )
    state.audit(
        request,
        "alert.feedback",
        target=alert_id,
        summary=f"Vaka karari: {payload.verdict}" + (f" ({payload.reason})" if payload.reason else ""),
    )
    auto = state.auto_calibrate()
    proposal = state.calibration_advisor.build_proposal() if state.calibration_advisor else {}
    return {"ok": True, "auto_calibration": auto, "feedback": res, "learned": res.get("learned") or {}, "calibration": state.detector.calibrator.summary(), "calibration_proposal": proposal}


@router.get("/api/cases")
async def api_list_cases():
    if state.detector is None:
        return {"cases": [], "false_alarm_reasons": list(FALSE_ALARM_REASONS)}
    return {
        "cases": state.detector.incidents.list_cases(state.detector.alerts_history),
        "false_alarm_reasons": list(FALSE_ALARM_REASONS),
    }


@router.get("/api/cases/{case_id}/export.zip")
async def api_export_case_zip(case_id: str, request: Request):
    if not state.is_admin_request(request):
        return _admin_only()
    if state.detector is None:
        return JSONResponse({"ok": False}, status_code=503)
    store_name = state.config_store.load().get("store_name", "Mağaza") if state.config_store else "Mağaza"
    zbytes = await asyncio.to_thread(state.detector.incidents.build_case_zip, case_id, _case_alerts(case_id), store_name)
    if not zbytes:
        return JSONResponse({"ok": False, "error": "Vaka bulunamadı"}, status_code=404)
    state.audit(request, "case.export_zip", target=case_id, summary="Vaka dosyasi (ZIP) indirildi")
    return Response(
        content=zbytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{case_id}_kanit_dosyasi.zip"'},
    )


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(131072), b""):
            h.update(chunk)
    return h.hexdigest()


@router.get("/api/cases/{case_id}/report")
async def api_case_printable_report(case_id: str, request: Request):
    """The shop's own report about a case, to print or to save as a PDF."""
    if not state.is_admin_request(request):
        return _admin_only()
    if state.detector is None:
        return HTMLResponse("<h3>Motor hazır değil</h3>", status_code=503)
    events = _case_alerts(case_id)
    if not events:
        return HTMLResponse("<h3>Vaka bulunamadı</h3>", status_code=404)
    events.sort(key=lambda x: str(x.get("timestamp", "")))
    cfg = state.config_store.load() if state.config_store else {}
    store_name = str(cfg.get("store_name", "Mağaza 1"))
    hwid = get_hardware_id()
    now_str = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    rows_html: List[str] = []
    hash_rows: List[str] = []
    thumbs_html: List[str] = []
    for idx, ev in enumerate(events, start=1):
        st_lbl = VERDICT_TR.get(str(ev.get("status", "pending")), str(ev.get("status", "")))
        rows_html.append(
            f"<tr><td>{idx}</td><td>{_html.escape(str(ev.get('timestamp','')))}</td>"
            f"<td>{_html.escape(str(ev.get('camera_name','')))}</td>"
            f"<td>%{_html.escape(str(ev.get('confidence',0)))}</td>"
            f"<td>{_html.escape(str(ev.get('reason','')))}</td>"
            f"<td>{_html.escape(str(ev.get('claimed_by') or '—'))}</td>"
            f"<td><strong>{_html.escape(st_lbl)}</strong></td></tr>"
        )
        for kind, key in (("Olay videosu (MP4)", "video_path"), ("Olay resmi (JPEG)", "suspect_image_path")):
            fp = Path(str(ev.get(key, "") or ""))
            if fp.is_file():
                try:
                    digest = _file_sha256(fp)
                    kb = round(fp.stat().st_size / 1024.0, 1)
                    hash_rows.append(
                        f"<tr><td>#{idx} — {_html.escape(kind)}</td><td><code>{_html.escape(fp.name)}</code></td>"
                        f"<td>{kb} KB</td><td><code style='font-size:10px;word-break:break-all'>{digest}</code></td></tr>"
                    )
                    if key == "suspect_image_path" and len(thumbs_html) < 4:
                        b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
                        thumbs_html.append(
                            f"<div class='thumb'><img src='data:image/jpeg;base64,{b64}' alt='Kanıt #{idx}'>"
                            f"<div class='cap'>#{idx} • {_html.escape(str(ev.get('camera_name','')))} • {_html.escape(str(ev.get('timestamp','')))}</div></div>"
                        )
                except Exception:  # noqa: BLE001 - okunamayan kanıt görseli tutanağı engellemez
                    pass

    state.audit(request, "case.print_report", target=case_id, summary="Yazdirilabilir vaka tutanagi acildi")
    doc_html = f"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8">
<title>Olay Tutanağı — {_html.escape(case_id)}</title>
<style>
  body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:#0f172a;background:#f8fafc;margin:0;padding:24px;}}
  .sheet{{max-width:920px;margin:0 auto;background:#fff;border:1px solid #cbd5e1;border-radius:10px;padding:30px 36px;box-shadow:0 4px 18px rgba(15,23,42,.06);}}
  .top{{display:flex;justify-content:space-between;align-items:flex-start;border-bottom:2px solid #0f172a;padding-bottom:14px;margin-bottom:18px;}}
  h1{{margin:0;font-size:20px;letter-spacing:.3px;}}
  .sub{{color:#475569;font-size:12.5px;margin-top:4px;}}
  .meta{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;background:#f1f5f9;padding:12px 14px;border-radius:8px;margin-bottom:18px;font-size:12.5px;}}
  .meta b{{display:block;color:#475569;font-size:11px;text-transform:uppercase;margin-bottom:2px;}}
  h2{{font-size:14.5px;margin:20px 0 8px;color:#0f172a;border-left:4px solid #2563eb;padding-left:8px;}}
  table{{width:100%;border-collapse:collapse;font-size:12px;margin-bottom:10px;}}
  th,td{{border:1px solid #cbd5e1;padding:7px 8px;text-align:left;vertical-align:top;}}
  th{{background:#f1f5f9;font-weight:700;}}
  .thumbs{{display:grid;grid-template-columns:repeat(2,1fr);gap:12px;margin-top:8px;}}
  .thumb{{border:1px solid #cbd5e1;border-radius:6px;overflow:hidden;background:#0f172a;}}
  .thumb img{{width:100%;max-height:240px;object-fit:contain;display:block;}}
  .cap{{background:#f1f5f9;color:#1e293b;font-size:11px;padding:5px 8px;font-weight:600;}}
  .kvkk{{background:#eff6ff;border:1px solid #bfdbfe;border-radius:6px;padding:10px 12px;font-size:11.5px;color:#1e3a8a;margin-top:16px;}}
  .sigs{{display:grid;grid-template-columns:repeat(3,1fr);gap:24px;margin-top:34px;font-size:12px;}}
  .sig-box{{border-top:1px solid #334155;padding-top:6px;text-align:center;color:#334155;}}
  .noprint{{display:flex;gap:10px;justify-content:flex-end;margin-bottom:14px;}}
  .btn{{background:#2563eb;color:#fff;border:none;border-radius:6px;padding:9px 16px;font-weight:700;cursor:pointer;font-size:13px;text-decoration:none;}}
  .btn.sec{{background:#475569;}}
  @media print{{body{{background:#fff;padding:0;}}.sheet{{border:none;box-shadow:none;padding:0;}}.noprint{{display:none !important;}}}}
</style></head><body>
<div class="noprint">
  <a class="btn sec" href="/api/cases/{_html.escape(case_id)}/export.zip">Kanıt ZIP İndir</a>
  <button class="btn" onclick="window.print()">Yazdır / PDF Olarak Kaydet</button>
</div>
<div class="sheet">
  <div class="top">
    <div>
      <h1>GHOST DETECTION PRO — OLAY TUTANAĞI</h1>
      <div class="sub">Mağazanın kendi iç kaydı</div>
    </div>
    <div style="text-align:right;font-size:12px;color:#334155">
      <div><strong>Belge Tarihi:</strong> {_html.escape(now_str)}</div>
      <div><strong>UTC:</strong> {_html.escape(now_utc)}</div>
    </div>
  </div>
  <div class="meta">
    <div><b>Mağaza Adı</b>{_html.escape(store_name)}</div>
    <div><b>Vaka Numarası</b>{_html.escape(case_id)}</div>
    <div><b>Cihaz Kimliği (HWID)</b><code>{_html.escape(hwid)}</code></div>
    <div><b>Kayıtlı Olay Sayısı</b>{len(events)} hareket</div>
  </div>
  <h2>1. Kronolojik Olay Çizelgesi</h2>
  <table>
    <thead><tr><th>#</th><th>Tarih / Saat</th><th>Kamera / Reyon</th><th>Programın puanı</th><th>Uyarının nedeni</th><th>İlgilenen personel</th><th>Personelin kararı</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
  {('<h2>2. Olay Anının Görüntüleri</h2><div class="thumbs">' + ''.join(thumbs_html) + '</div>') if thumbs_html else ''}
  <h2>3. Dosya Özetleri (SHA-256)</h2>
  <table>
    <thead><tr><th>Dosya türü</th><th>Dosya adı</th><th>Boyut</th><th>SHA-256 özeti</th></tr></thead>
    <tbody>{''.join(hash_rows) if hash_rows else '<tr><td colspan="4">Disk üzerinde ek medya kaydı bulunamadı.</td></tr>'}</tbody>
  </table>
  <p style="font-size:11.5px;color:#475569">{_html.escape(HASH_NOTE)}</p>
  <div class="kvkk"><strong>Önemli:</strong> {_html.escape(REPORT_NOTE)}</div>
  <div class="sigs">
    <div class="sig-box"><strong>Mağaza Yetkilisi / Müdür</strong><br><br>Ad Soyad &amp; İmza</div>
    <div class="sig-box"><strong>Güvenlik / Reyon Görevlisi</strong><br><br>Ad Soyad &amp; İmza</div>
    <div class="sig-box"><strong>Teslim Alan (Kolluk / Tutanak)</strong><br><br>Ad Soyad &amp; İmza</div>
  </div>
</div></body></html>"""
    return HTMLResponse(content=doc_html)


@router.get("/api/reports/daily/print")
async def api_daily_report_print(request: Request, date: Optional[str] = Query(default=None)):
    """Printable / Save-as-PDF Executive Daily Store Summary Report."""
    if state.ops_scheduler is None or state.detector is None:
        return HTMLResponse("<h3>Motor hazır değil</h3>", status_code=503)
    cfg = state.config_store.load() if state.config_store else {}
    store_name = str(cfg.get("store_name", "Mağaza 1"))
    cases = state.detector.incidents.list_cases(state.detector.alerts_history)
    daily = state.ops_scheduler.generate_daily_summary(date_ddmmyyyy=date, cases=cases)
    perf = build_store_camera_performance_report(
        detector=state.detector,
        store_name=store_name,
        missed_store=state.missed_store,
    )
    day = str(daily.get("date") or datetime.now().strftime("%d.%m.%Y"))
    day_alerts = [a for a in (state.detector.alerts_history or []) if str(a.get("timestamp", "")).startswith(day)]
    day_missed = [
        m for m in (state.missed_store.list_events() if state.missed_store is not None else [])
        if str(m.get("occurred_at", "")).startswith(day) or str(m.get("utc", "")).startswith(day)
    ]
    by_day: dict = {}
    for a in day_alerts:
        name = str(a.get("camera_name") or "Kamera 1")
        row = by_day.setdefault(name, {"alerts": 0, "confirmed": 0, "false_alarms": 0, "missed": 0, "downtime_sec": 0.0})
        row["alerts"] += 1
        st = str(a.get("status") or "pending").lower()
        if st in ("caught", "confirmed", "keep_evidence"):
            row["confirmed"] += 1
        elif st == "false_alarm":
            row["false_alarms"] += 1
    for m in day_missed:
        name = str(m.get("camera_name") or "Kamera 1")
        row = by_day.setdefault(name, {"alerts": 0, "confirmed": 0, "false_alarms": 0, "missed": 0, "downtime_sec": 0.0})
        row["missed"] += 1
    for c in perf.get("cameras") or []:
        name = str(c.get("camera_name") or "Kamera 1")
        row = by_day.setdefault(name, {"alerts": 0, "confirmed": 0, "false_alarms": 0, "missed": 0, "downtime_sec": 0.0})
        row["downtime_sec"] = float(c.get("downtime_sec") or 0.0)
    cam_rows = []
    for name, c in by_day.items():
        cam_rows.append(
            f"<tr><td>{_html.escape(name)}</td>"
            f"<td>{int(c.get('alerts', 0))}</td><td>{int(c.get('confirmed',0))}</td>"
            f"<td>{int(c.get('false_alarms',0))}</td><td>{int(c.get('missed', 0))}</td>"
            f"<td>{round(float(c.get('downtime_sec',0)),1)} sn</td></tr>"
        )
    now_str = datetime.now().strftime("%d.%m.%Y %H:%M")
    state.audit(request, "report.daily_print", summary="Gunluk yonetici raporu yazdirma gorunumu acildi")
    doc_html = f"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8">
<title>Günlük Güvenlik Özeti — {_html.escape(store_name)}</title>
<style>
  body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:#0f172a;background:#f8fafc;margin:0;padding:24px;}}
  .sheet{{max-width:880px;margin:0 auto;background:#fff;border:1px solid #cbd5e1;border-radius:10px;padding:30px 36px;}}
  .top{{display:flex;justify-content:space-between;border-bottom:2px solid #0f172a;padding-bottom:12px;margin-bottom:18px;}}
  h1{{margin:0;font-size:20px;}}
  .kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:20px;}}
  .kpi{{border:1px solid #cbd5e1;border-radius:8px;padding:12px;background:#f8fafc;}}
  .kpi .v{{font-size:24px;font-weight:800;color:#1d4ed8;}}
  .kpi .l{{font-size:11.5px;color:#475569;margin-top:2px;}}
  table{{width:100%;border-collapse:collapse;font-size:12.5px;}}
  th,td{{border:1px solid #cbd5e1;padding:8px;text-align:left;}}
  th{{background:#f1f5f9;}}
  .noprint{{text-align:right;margin-bottom:12px;}}
  .btn{{background:#2563eb;color:#fff;border:none;border-radius:6px;padding:9px 16px;font-weight:700;cursor:pointer;}}
  @media print{{body{{background:#fff;padding:0;}}.sheet{{border:none;padding:0;}}.noprint{{display:none !important;}}}}
</style></head><body>
<div class="noprint"><button class="btn" onclick="window.print()">Yazdır / PDF Olarak Kaydet</button></div>
<div class="sheet">
  <div class="top">
    <div><h1>GHOST DETECTION PRO — GÜNLÜK YÖNETİCİ RAPORU</h1><div style="color:#475569;font-size:13px">{_html.escape(store_name)} • HWID: <code>{_html.escape(get_hardware_id())}</code></div></div>
    <div style="text-align:right;font-size:12px"><strong>Tarih:</strong> {_html.escape(str(daily.get('date', now_str)))}<br><strong>Oluşturma:</strong> {_html.escape(now_str)}</div>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="v">{int(daily.get('total_alerts',0))}</div><div class="l">Bugünkü uyarı</div></div>
    <div class="kpi"><div class="v" style="color:#15803d">{int(daily.get('confirmed_cases',0))}</div><div class="l">Personelin doğruladığı</div></div>
    <div class="kpi"><div class="v" style="color:#b45309">{int(daily.get('false_alarms',0))}</div><div class="l">Yanlış Alarm</div></div>
    <div class="kpi"><div class="v" style="font-size:18px;padding-top:4px">{_html.escape(str(daily.get('peak_window') or '—'))}</div><div class="l">En Yoğun Risk Saati</div></div>
  </div>
  <p style="background:#f1f5f9;padding:12px 14px;border-radius:8px;font-size:13px"><strong>Özet:</strong> {_html.escape(str(daily.get('headline') or daily.get('summary_text') or ''))}</p>
  <h2 style="font-size:15px;margin:20px 0 8px">Kamera Bazlı Performans Tablosu</h2>
  <table>
    <thead><tr><th>Kamera</th><th>Uyarı</th><th>Doğrulandı</th><th>Yanlış Alarm</th><th>Kaçırılan</th><th>Kesinti</th></tr></thead>
    <tbody>{''.join(cam_rows) if cam_rows else '<tr><td colspan="6">Henüz kamera istatistiği oluşmadı.</td></tr>'}</tbody>
  </table>
  <p style="margin-top:20px;font-size:11.5px;color:#475569">Bu rapor mağazanın iç kaydıdır. Sayılar programın uyarılarıdır; bir uyarı kimsenin suç işlediği anlamına gelmez.</p>
</div></body></html>"""
    return HTMLResponse(content=doc_html)


@router.get("/api/calibration")
async def api_get_calibration():
    if state.detector is None:
        return {}
    out = state.detector.calibrator.summary()
    if state.calibration_advisor is not None:
        out["proposal"] = state.calibration_advisor.build_proposal()
    return out


@router.get("/api/calibration/proposal")
async def api_calibration_proposal():
    if state.calibration_advisor is None:
        return {}
    return state.calibration_advisor.build_proposal()


@router.post("/api/calibration/apply")
@router.post("/api/calibration/run")
async def api_apply_calibration(request: Request, payload: Optional[CalibrationActionPayload] = None):
    if state.detector is None or state.calibration_advisor is None:
        return JSONResponse({"ok": False}, status_code=503)
    actor, _ = state.actor_info(request)
    reason = (payload.reason if payload else "") or "Öneri incelenip uygulandı"
    res = state.calibration_advisor.apply_proposal(actor=actor, reason=reason)
    state.detector.stats["calibration"] = res["calibration"]
    state.audit(request, "calibration.apply", target=res["revision_id"], summary=reason)
    return res


@router.post("/api/calibration/rollback")
async def api_rollback_calibration(request: Request, payload: Optional[CalibrationActionPayload] = None):
    if state.detector is None or state.calibration_advisor is None:
        return JSONResponse({"ok": False}, status_code=503)
    actor, _ = state.actor_info(request)
    rev_id = payload.revision_id if payload else None
    res = state.calibration_advisor.rollback(revision_id=rev_id, actor=actor)
    if res.get("ok"):
        state.detector.stats["calibration"] = res["calibration"]
        state.audit(request, "calibration.rollback", target=str(rev_id or "son"), summary="Kalibrasyon onceki degere geri alindi")
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@router.post("/api/calibration/reset")
async def api_reset_calibration(request: Request):
    if state.detector is None:
        return JSONResponse({"ok": False}, status_code=503)
    res = state.detector.calibrator.reset()
    state.detector.stats["calibration"] = res
    state.audit(request, "calibration.reset", summary="Kalibrasyon sifirlandi")
    return {"ok": True, "calibration": res}


@router.post("/api/missed-events")
async def api_add_missed_event(payload: MissedEventPayload, request: Request):
    if state.missed_store is None:
        return JSONResponse({"ok": False}, status_code=503)
    actor, _ = state.actor_info(request)
    entry = state.missed_store.add_event(
        camera_name=payload.camera_name,
        note=payload.note,
        actor=actor,
        occurred_at=payload.occurred_at,
    )
    state.audit(request, "report.missed_event", target=entry["camera_name"], summary=f"Kacirilan olay bildirildi: {entry['note'][:80]}")
    return {"ok": True, "event": entry, "auto_calibration": state.auto_calibrate()}


@router.get("/api/reports/daily")
async def api_daily_report(date: Optional[str] = Query(default=None)):
    if state.ops_scheduler is None or state.detector is None:
        return {}
    cases = state.detector.incidents.list_cases(state.detector.alerts_history)
    return state.ops_scheduler.generate_daily_summary(date_ddmmyyyy=date, cases=cases)


@router.get("/api/reports/performance")
async def api_performance_report():
    store_name = state.config_store.load().get("store_name", "Mağaza 1") if state.config_store else "Mağaza 1"
    return build_store_camera_performance_report(
        detector=state.detector,
        store_name=store_name,
        missed_store=state.missed_store,
    )


@router.get("/api/reports/shrinkage")
async def api_shrinkage_report():
    det = state.detector
    if det is None:
        return {}
    hourly: Dict[str, int] = {f"{h:02d}": 0 for h in range(24)}
    daily: Dict[str, int] = {}
    by_aisle: Dict[str, Dict[str, int]] = {}
    confirmed = 0
    false_alarms = 0

    for a in det.alerts_history:
        ts = str(a.get("timestamp") or "")
        cam = str(a.get("camera_name") or "Kamera 1")
        st = str(a.get("status") or "pending")
        parts = ts.split()
        if len(parts) >= 2:
            day_k = parts[0]
            hr_k = parts[1].split(":")[0].zfill(2)
            daily[day_k] = daily.get(day_k, 0) + 1
            if hr_k in hourly:
                hourly[hr_k] += 1
        bucket = by_aisle.setdefault(cam, {"total": 0, "confirmed": 0, "false_alarm": 0, "pending": 0})
        bucket["total"] += 1
        if st in ("caught", "confirmed", "keep_evidence"):
            bucket["confirmed"] += 1
            confirmed += 1
        elif st == "false_alarm":
            bucket["false_alarm"] += 1
            false_alarms += 1
        else:
            bucket["pending"] += 1

    labeled = confirmed + false_alarms
    prec_pct = round((confirmed / labeled) * 100.0, 1) if labeled > 0 else None
    peak_hour = max(hourly.items(), key=lambda kv: kv[1])[0] if any(hourly.values()) else None
    peak_aisle = max(by_aisle.items(), key=lambda kv: kv[1]["total"])[0] if by_aisle else None
    hm_samples = sum(int(getattr(s.heatmap, "total_samples", 0)) for s in getattr(det, "slots", []))

    return {
        "total_alerts": len(det.alerts_history),
        "confirmed": confirmed,
        "false_alarms": false_alarms,
        "pilot_precision_pct": prec_pct,
        "peak_hour": peak_hour,
        "peak_aisle": peak_aisle,
        "hourly": hourly,
        "daily": daily,
        "by_aisle": by_aisle,
        "heatmap_samples": hm_samples,
    }


@router.get("/media/alert/{alert_id}/body.jpg")
async def media_alert_body(alert_id: str):
    al = _find_alert(alert_id)
    if not al:
        return JSONResponse({"ok": False}, status_code=404)
    p = Path(str(al.get("suspect_image_path", "")))
    return FileResponse(str(p), media_type="image/jpeg") if p.is_file() else JSONResponse({"ok": False}, status_code=404)


@router.get("/clips/{alert_id}.mp4")
@router.get("/media/alert/{alert_id}/video.mp4")
async def media_alert_video(alert_id: str, request: Request):
    al = _find_alert(alert_id)
    if not al:
        return JSONResponse({"ok": False}, status_code=404)
    p = Path(str(al.get("video_path", "")))
    if not p.is_file() or (al.get("video_status") == "recording" and time.time() - p.stat().st_mtime < 20.0):
        return JSONResponse({"ok": False, "error": "Video henuz hazir degil"}, status_code=404)
    state.note_view(request, alert_id)
    await asyncio.to_thread(ensure_browser_mp4, p)  # clips recorded by older versions are converted on first view
    return FileResponse(str(p), media_type="video/mp4", headers={"Cache-Control": "no-cache"})


@router.post("/test-alert")
async def test_alert(request: Request):
    if state.detector is None:
        return {"ok": False}
    event = state.detector.trigger_test_alert()
    state.audit(request, "alert.test", target=str(event.get("id", "")), summary="Test alarmi tetiklendi")
    return {"ok": True, "event": event}


@router.get("/api/reports/executive-summary")
async def api_executive_summary(
    days: int = Query(default=7, ge=1, le=90),
    avg_item_tl: Optional[float] = Query(default=None, ge=10.0, le=50000.0),
):
    from pilot_store_features import build_weekly_executive_summary_text, compute_executive_metrics

    cfg = state.config_store.load() if state.config_store else {}
    det = state.detector
    alerts = det.alerts_history if det is not None else []
    stats = det.stats if det is not None else {}
    eff_avg = float(avg_item_tl if avg_item_tl is not None else (cfg.get("avg_item_value_tl", 350.0) or 350.0))
    metrics = compute_executive_metrics(
        alerts,
        store_name=str(cfg.get("store_name") or "Mağaza 1"),
        days=days,
        avg_item_tl=eff_avg,
        stats=stats,
    )
    return {"ok": True, "metrics": metrics, "telegram_text": build_weekly_executive_summary_text(metrics)}


@router.get("/api/reports/executive.pdf")
async def api_executive_pdf(
    days: int = Query(default=7, ge=1, le=90),
    avg_item_tl: Optional[float] = Query(default=None, ge=10.0, le=50000.0),
):
    from pilot_store_features import compute_executive_metrics, generate_loss_prevention_pdf

    cfg = state.config_store.load() if state.config_store else {}
    det = state.detector
    alerts = det.alerts_history if det is not None else []
    stats = det.stats if det is not None else {}
    eff_avg = float(avg_item_tl if avg_item_tl is not None else (cfg.get("avg_item_value_tl", 350.0) or 350.0))
    metrics = compute_executive_metrics(
        alerts,
        store_name=str(cfg.get("store_name") or "Mağaza 1"),
        days=days,
        avg_item_tl=eff_avg,
        stats=stats,
    )
    pdf_bytes = generate_loss_prevention_pdf(metrics)
    fname = f"GhostDetection_Rapor_{days}gun_{datetime.now().strftime('%Y%m%d')}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


class PosTransactionPayload(BaseModel):
    register_id: str = "Kasa 1"
    camera_name: str = ""
    receipt_id: str = ""
    items_count: int = 1
    total_tl: float = 0.0
    barcodes: List[str] = []
    event_kind: str = "paid"


@router.get("/api/pilot/finetune/status")
async def api_pilot_finetune_status():
    from pilot_finetune import finetune_status

    alerts = list(state.detector.alerts_history) if state.detector is not None else []
    return finetune_status(Path(__file__).resolve().parents[1], alerts)


@router.post("/api/pilot/finetune")
async def api_pilot_finetune(request: Request, dry_run: bool = Query(default=False)):
    """Run store-specific domain fine-tuning on labeled Confirmed vs False-Alarm alerts (with rollback snapshot)."""
    from pilot_finetune import run_store_domain_finetune

    alerts = list(state.detector.alerts_history) if state.detector is not None else []
    res = await asyncio.to_thread(
        run_store_domain_finetune,
        alerts,
        Path(__file__).resolve().parents[1],
        update_mgr=state.update_mgr,
        apply=not dry_run,
    )
    if res.get("applied") and state.detector is not None and hasattr(state.detector, "_load_aux_brains"):
        try:
            state.detector._load_aux_brains()
        except (OSError, RuntimeError, ValueError) as exc:
            state.logger.warning("Ince ayar sonrasi model yenileme uyarisi: %s", exc)
    state.audit(request, "pilot.finetune", summary=str(res.get("message") or "")[:120])
    return res


@router.get("/api/pos/status")
async def api_pos_status():
    pb = getattr(state.detector, "pos_bridge", None) if state.detector is not None else None
    if pb is None:
        return {"ok": False, "active": False}
    return {"ok": True, **pb.status(), "recent": pb.recent(10)}


@router.post("/api/pos/transaction")
async def api_pos_transaction(payload: PosTransactionPayload, request: Request):
    """Receive a POS / barcode checkout event from any retail cash register (Logo/Nebim/Mikro/Ingenico/Hugin)."""
    cfg = state.config_store.load() if state.config_store else {}
    want_key = str(cfg.get("pos_webhook_key") or "").strip()
    if want_key:
        got_key = str(request.headers.get("X-POS-Key") or "").strip()
        import secrets as _sec
        if not got_key or not _sec.compare_digest(got_key, want_key):
            return JSONResponse({"ok": False, "error": "Gecersiz X-POS-Key"}, status_code=401)
    pb = getattr(state.detector, "pos_bridge", None) if state.detector is not None else None
    if pb is None:
        return JSONResponse({"ok": False, "error": "Motor hazir degil"}, status_code=503)
    rec = pb.record_transaction(
        register_id=payload.register_id,
        camera_name=payload.camera_name,
        receipt_id=payload.receipt_id,
        items_count=payload.items_count,
        total_tl=payload.total_tl,
        barcodes=payload.barcodes,
        event_kind=payload.event_kind,
    )
    return {"ok": True, "transaction": rec, "status": pb.status()}


@router.post("/api/pos/test")
async def api_pos_test(request: Request):
    """Simulate a local POS barcode receipt scan to verify POS checkout clearance end-to-end."""
    pb = getattr(state.detector, "pos_bridge", None) if state.detector is not None else None
    if pb is None:
        return JSONResponse({"ok": False, "error": "Motor hazir degil"}, status_code=503)
    cam = state.detector.config.camera_name if state.detector is not None else "Kamera 1"
    rec = pb.record_transaction(
        register_id="Kasa 1 (Test)",
        camera_name=cam,
        receipt_id=f"TEST-{int(time.time()) % 100000}",
        items_count=2,
        total_tl=149.90,
        barcodes=["8690000000001"],
        event_kind="paid",
    )
    state.audit(request, "pos.test", summary="POS barkod test fisi kaydedildi")
    return {"ok": True, "transaction": rec, "status": pb.status()}


@router.get("/api/hardware/accelerators")
async def api_hardware_accelerators():
    """Report TensorRT / CUDA / DirectML / OpenVINO GPU readiness + Multi-PC camera shard info."""
    from fast_backend import detect_gpu_accelerators

    cfg = state.config_store.load() if state.config_store else {}
    return {
        "ok": True,
        "accelerators": detect_gpu_accelerators(),
        "cluster_node_index": int(cfg.get("cluster_node_index", 0) or 0),
        "cluster_node_total": int(cfg.get("cluster_node_total", 1) or 1),
        "active_cameras": len(getattr(state.detector, "slots", ()) or ()) if state.detector is not None else 0,
    }
