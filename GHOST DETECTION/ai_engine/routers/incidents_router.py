"""Incidents, Alerts, Evidence Media, Reports & Reviewable Calibration Router."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from health_monitor import build_store_camera_performance_report
from incident_manager import FALSE_ALARM_REASONS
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
    if state.detector is None:
        return None
    for a in state.detector.alerts_history:
        if str(a.get("id", "")) == str(alert_id):
            return a
    return None


@router.get("/alerts")
async def get_alerts():
    return {"alerts": state.detector.alerts_history if state.detector else []}


@router.get("/alerts/{alert_id}")
async def get_alert_detail(alert_id: str):
    al = _find_alert(alert_id)
    if al is None:
        return JSONResponse({"ok": False, "error": "Olay bulunamadı"}, status_code=404)
    return {"ok": True, "alert": al}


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
        return {"ok": False, "error": "Alert bulunamadi veya gecersiz verdict"}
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
    proposal = state.calibration_advisor.build_proposal() if state.calibration_advisor else {}
    return {"ok": True, "feedback": res, "calibration": state.detector.calibrator.summary(), "calibration_proposal": proposal}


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
    if state.detector is None:
        return JSONResponse({"ok": False}, status_code=503)
    store_name = state.config_store.load().get("store_name", "Mağaza") if state.config_store else "Mağaza"
    zbytes = state.detector.incidents.build_case_zip(case_id, state.detector.alerts_history, store_name=store_name)
    if not zbytes:
        return JSONResponse({"ok": False, "error": "Vaka bulunamadi"}, status_code=404)
    state.audit(request, "case.export_zip", target=case_id, summary="Vaka kanit ZIP indirildi")
    return Response(
        content=zbytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{case_id}_kanit_dosyasi.zip"'},
    )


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
    return {"ok": True, "event": entry}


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
        "privacy_guarantee": {
            "cloud_upload": False,
            "biometric_face_recognition": False,
            "offline_capable": True,
            "face_crops_enabled": bool(det.config.save_face_crops),
        },
    }


@router.get("/media/alert/{alert_id}/body.jpg")
async def media_alert_body(alert_id: str):
    al = _find_alert(alert_id)
    if not al:
        return JSONResponse({"ok": False}, status_code=404)
    p = Path(str(al.get("suspect_image_path", "")))
    return FileResponse(str(p), media_type="image/jpeg") if p.is_file() else JSONResponse({"ok": False}, status_code=404)


@router.get("/media/alert/{alert_id}/face.jpg")
async def media_alert_face(alert_id: str):
    al = _find_alert(alert_id)
    if not al:
        return JSONResponse({"ok": False}, status_code=404)
    p = Path(str(al.get("face_image_path", "")))
    return FileResponse(str(p), media_type="image/jpeg") if p.is_file() else JSONResponse({"ok": False}, status_code=404)


@router.get("/clips/{alert_id}.mp4")
@router.get("/media/alert/{alert_id}/video.mp4")
async def media_alert_video(alert_id: str):
    al = _find_alert(alert_id)
    if not al:
        return JSONResponse({"ok": False}, status_code=404)
    p = Path(str(al.get("video_path", "")))
    return FileResponse(str(p), media_type="video/mp4") if p.is_file() else JSONResponse({"ok": False, "error": "Video henuz hazir degil"}, status_code=404)


@router.post("/test-alert")
async def test_alert(request: Request):
    if state.detector is None:
        return {"ok": False}
    event = state.detector.trigger_test_alert()
    state.audit(request, "alert.test", target=str(event.get("id", "")), summary="Test alarmi tetiklendi")
    return {"ok": True, "event": event}
