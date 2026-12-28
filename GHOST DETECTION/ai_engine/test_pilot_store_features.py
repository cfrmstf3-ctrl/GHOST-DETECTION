"""End-to-end unit tests for all 6 Pilot Store Production features (`pilot_store_features.py`)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tempfile
import zipfile

import cv2
import numpy as np

from pilot_store_features import (
    ShoppingBasketFilter,
    StaffUniformFilter,
    build_verified_evidence_zip,
    build_weekly_executive_summary_text,
    compute_executive_metrics,
    generate_loss_prevention_pdf,
    parse_telegram_chat_ids,
    resolve_telegram_recipients,
    run_pilot_preflight_diagnostics,
)


def test_1_staff_uniform_preset_and_1click_enrollment_kvkk_safe() -> None:
    with tempfile.TemporaryDirectory() as td:
        sf = StaffUniformFilter(Path(td), enabled=True, preset_color="kirmizi", confirm_ticks=2)
        # Red vest/apron employee (BGR red = (20, 20, 220))
        emp_frame = np.full((360, 480, 3), 140, dtype=np.uint8)
        bbox = (160, 40, 280, 340)
        cv2.rectangle(emp_frame, (175, 100), (265, 220), (20, 20, 220), -1)
        # Ordinary dark-gray customer
        cust_frame = np.full((360, 480, 3), 140, dtype=np.uint8)
        cv2.rectangle(cust_frame, (175, 100), (265, 220), (55, 55, 60), -1)

        # Requires 2 consecutive ticks for stability, then stays exempted
        assert sf.is_staff("Kam1", 1, 10.0, emp_frame, bbox) is False
        assert sf.is_staff("Kam1", 1, 10.2, emp_frame, bbox) is True
        # Regular customer is NEVER exempted
        assert sf.is_staff("Kam1", 2, 10.0, cust_frame, bbox) is False
        assert sf.is_staff("Kam1", 2, 10.2, cust_frame, bbox) is False

        # 1-click custom enrollment (e.g. store purple/teal apron) persists to JSON & reloads cleanly
        sf2 = StaffUniformFilter(Path(td), enabled=False, preset_color="")
        teal_emp = np.full((360, 480, 3), 140, dtype=np.uint8)
        cv2.rectangle(teal_emp, (175, 100), (265, 220), (190, 175, 25), -1)
        assert sf2.enroll_from_image(teal_emp, bbox=bbox, label="Kasa Personeli") is True
        sf2_reloaded = StaffUniformFilter(Path(td))
        assert sf2_reloaded.status()["enrolled_count"] == 1
        assert sf2_reloaded.is_staff("Kam1", 9, 20.0, teal_emp, bbox) is False
        assert sf2_reloaded.is_staff("Kam1", 9, 20.2, teal_emp, bbox) is True
        assert sf2_reloaded.is_staff("Kam1", 10, 20.2, cust_frame, bbox) is False


def test_2_shopping_basket_filter_detects_retail_basket_and_vetoes_bag_overlap() -> None:
    bf = ShoppingBasketFilter(enabled=True, basket_color="auto")
    frame = np.full((360, 480, 3), 130, dtype=np.uint8)
    person_bbox = (170, 40, 290, 330)
    # Draw vivid red retail shopping basket carried beside shopper's right knee
    cv2.rectangle(frame, (295, 210), (355, 295), (20, 25, 225), -1)

    b_box = bf.detect_basket_box(frame, person_bbox)
    assert b_box is not None, "Retail shopping basket was not detected!"
    assert bf.point_in_basket((325.0, 250.0), b_box) is True
    assert bf.boxes_overlap(b_box, (292, 205, 358, 298)) is True
    # Hand in upper pocket is NOT inside basket
    assert bf.point_in_basket((220.0, 160.0), b_box) is False

    # Plain background with NO basket -> returns None
    plain = np.full((360, 480, 3), 130, dtype=np.uint8)
    assert bf.detect_basket_box(plain, person_bbox) is None


def test_3_multi_recipient_telegram_role_routing() -> None:
    assert parse_telegram_chat_ids("8107833354, -1001234567890;\n8107833354  999888777") == [
        "8107833354",
        "-1001234567890",
        "999888777",
    ]
    # Urgent live theft alarm goes to BOTH Patron + Cashier/Security group (deduplicated)
    alarm_rcpts = resolve_telegram_recipients("8107833354", "-100999888777, 8107833354, 555666777", role="alarm")
    assert alarm_rcpts == ["8107833354", "-100999888777", "555666777"]
    # Daily boss summary / camera outage / weekly report goes to Patron ONLY!
    ops_rcpts = resolve_telegram_recipients("8107833354", "-100999888777, 555666777", role="ops")
    assert ops_rcpts == ["8107833354"]


def test_4_executive_pdf_report_and_weekly_summary() -> None:
    alerts = [
        {"id": "a1", "timestamp": "28.12.2026 14:15:00", "camera_name": "Reyon 1", "status": "confirmed", "level": "alarm"},
        {"id": "a2", "timestamp": "28.12.2026 14:40:00", "camera_name": "Reyon 1", "status": "caught", "level": "alarm"},
        {"id": "a3", "timestamp": "28.12.2026 18:10:00", "camera_name": "Kozmetik", "status": "false_alarm", "level": "alarm"},
    ]
    stats = {"camera_statuses": [{"name": "Reyon 1", "connected": True}, {"name": "Kozmetik", "connected": True}]}
    m = compute_executive_metrics(alerts, store_name="Pilot Market", days=7, avg_item_tl=400.0, stats=stats)
    assert m["total_alerts"] == 3
    assert m["confirmed"] == 2
    assert m["false_alarms"] == 1
    assert m["estimated_saved_tl"] == 800.0
    assert m["peak_hour"] == "14"
    assert m["peak_camera"] == "Reyon 1"

    summary = build_weekly_executive_summary_text(m)
    assert "HAFTALIK ZARAR ÖNLEME RAPORU" in summary and "800 TL" in summary

    pdf = generate_loss_prevention_pdf(m)
    assert pdf.startswith(b"%PDF-1.4")
    assert b"%%EOF" in pdf
    assert b"GHOST DETECTION PRO" in pdf
    assert len(pdf) > 1200


def test_5_sha256_verified_kvkk_evidence_zip_pack() -> None:
    with tempfile.TemporaryDirectory() as td:
        p_vid = Path(td) / "clip_x1.mp4"
        p_body = Path(td) / "body_x1.jpg"
        p_vid.write_bytes(b"FAKE_MP4_BYTES_FOR_HASH_CHECK_123456")
        p_body.write_bytes(b"FAKE_JPEG_BYTES_KVKK_BLURRED_7890")
        al = {
            "id": "x1",
            "timestamp": "28.12.2026 16:45:00",
            "camera_name": "Reyon 2",
            "level": "alarm",
            "status": "confirmed",
            "confidence": 92.5,
            "reason": "Urun cebine gizlendi",
            "video_path": str(p_vid),
            "suspect_image_path": str(p_body),
        }
        zbytes = build_verified_evidence_zip(al, store_name="Pilot Market")
        with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
            names = set(zf.namelist())
            assert {"kanit_video_x1.mp4", "kanit_kisi_x1.jpg", "manifest.json", "DOGRULAMA_SHA256.txt"}.issubset(names)
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            assert manifest["kvkk_anonymized"] is True
            assert manifest["files_sha256"]["kanit_video_x1.mp4"] == hashlib.sha256(p_vid.read_bytes()).hexdigest()
            assert manifest["files_sha256"]["kanit_kisi_x1.jpg"] == hashlib.sha256(p_body.read_bytes()).hexdigest()
            txt = zf.read("DOGRULAMA_SHA256.txt").decode("utf-8")
            assert manifest["files_sha256"]["kanit_video_x1.mp4"] in txt


def test_6_pilot_preflight_diagnostics_and_kasa_page_present() -> None:
    # Build synthetic textured camera frame for quality inspection
    view = np.full((360, 640, 3), 120, dtype=np.uint8)
    for x in range(20, 620, 40):
        cv2.rectangle(view, (x, 40), (x + 20, 300), (200, 170, 140), 2)
    fake_slot = type(
        "_Sl",
        (),
        {
            "name": "Reyon 1",
            "source": "rtsp://admin:123@192.168.1.10:554/Streaming/Channels/102",
            "camera": type("_C", (), {"connected": True})(),
            "last_view": view,
        },
    )()
    fake_det = type(
        "_Det",
        (),
        {
            "slots": [fake_slot],
            "stats": {"model_loaded": True, "latency_ms": 28.0, "fps": 29.5, "infer_backend": "openvino-gpu"},
            "zone_manager": type("_ZM", (), {"zones": {"Reyon 1": {"cashier": [[(0, 0), (1, 0), (1, 1)]]}}})(),
            "shelves": {"Reyon 1": (0.1, 0.1, 0.5, 0.5)},
        },
    )()
    cfg = {
        "vlm_check_enabled": True,
        "telegram_bot_token": "123456:ABCDEF",
        "telegram_chat_id": "8107833354",
        "telegram_staff_chat_ids": "-1001234567890",
        "kvkk_blur_faces": True,
        "save_face_crops": False,
        "retention_hours": 48,
        "staff_uniform_enabled": True,
        "staff_uniform_color": "kirmizi",
        "basket_filter_enabled": True,
    }
    res = run_pilot_preflight_diagnostics(detector=fake_det, config=cfg, check_network=False)
    assert res["ok"] is True and res["ready"] is True
    assert res["score_100"] >= 85
    assert res["cameras"][0]["rtsp_mainstream_hd"] is True
    assert res["cameras"][0]["status"] == "ok"

    # Verify /kasa standalone cashier HTML page ships cleanly
    kasa_html = Path(__file__).resolve().parent / "web_ui" / "kasa.html"
    assert kasa_html.is_file() and "KASA MÜDAHALE EKRANI" in kasa_html.read_text(encoding="utf-8")


def test_7_repeat_clothing_kvkk_midnight_reset_and_peak_hour_booster() -> None:
    from pilot_store_features import PeakHourAutoBooster, RepeatIncidentClothingMemory

    rc = RepeatIncidentClothingMemory(min_sim=0.85, min_gap_sec=20.0)
    frame = np.full((360, 640, 3), 180, dtype=np.uint8)
    cv2.rectangle(frame, (220, 60), (340, 320), (30, 30, 210), -1)  # distinctive red jacket torso
    bbox = (220, 60, 340, 320)

    t_day1 = 1760000000.0
    r1 = rc.check_and_record(frame, bbox, "Reyon 1", t_day1)
    assert r1["matched"] is False and r1["repeat_count"] == 1
    # Same clothing 10 minutes later on another camera -> MUST match repeat #2!
    r2 = rc.check_and_record(frame, bbox, "Reyon 4", t_day1 + 600.0)
    assert r2["matched"] is True and r2["repeat_count"] == 2 and r2["last_camera"] == "Reyon 1"
    # Next calendar day (KVKK midnight auto-wipe) -> MUST reset cleanly!
    r3 = rc.check_and_record(frame, bbox, "Reyon 1", t_day1 + 90000.0)
    assert r3["matched"] is False and r3["repeat_count"] == 1

    # PeakHourAutoBooster learns peak hour from confirmed alerts
    ph = PeakHourAutoBooster(refresh_sec=0.0)
    alerts = [
        {"timestamp": "12.05.2026 18:10:00", "level": "alarm", "status": "caught"},
        {"timestamp": "12.05.2026 18:45:00", "level": "alarm", "status": "caught"},
        {"timestamp": "12.05.2026 10:15:00", "level": "alarm", "status": "false_alarm"},
    ]
    peaks = ph.update_from_alerts(alerts, now=1000.0)
    assert 18 in peaks and 10 not in peaks
    b18, is18 = ph.current_boost(hour=18)
    b10, is10 = ph.current_boost(hour=10)
    assert is18 is True and b18 >= 0.03
    assert is10 is False and b10 == 0.0
    assert "18:00" in ph.context_note(hour=18)


def run_all() -> None:
    tests = [
        test_1_staff_uniform_preset_and_1click_enrollment_kvkk_safe,
        test_2_shopping_basket_filter_detects_retail_basket_and_vetoes_bag_overlap,
        test_3_multi_recipient_telegram_role_routing,
        test_4_executive_pdf_report_and_weekly_summary,
        test_5_sha256_verified_kvkk_evidence_zip_pack,
        test_6_pilot_preflight_diagnostics_and_kasa_page_present,
        test_7_repeat_clothing_kvkk_midnight_reset_and_peak_hour_booster,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} PILOT STORE FEATURE TESTS PASSED!")


if __name__ == "__main__":
    run_all()
