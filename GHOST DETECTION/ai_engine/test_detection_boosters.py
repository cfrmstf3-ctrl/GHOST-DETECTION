"""Unit & integration tests for Detection Boosters (#1 Post-Trigger VLM Window,
#2 Class-Agnostic Item Vanish Detector, #3 Store-Aware Dynamic VLM Context Memory).
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

from detection_boosters import (
    ClassAgnosticItemVanishDetector,
    StoreVLMContextBuilder,
    collect_post_trigger_frames,
    compute_palm_occupancy,
    merge_post_trigger_frames,
)


def _make_hand_scene(*, holding_pack: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Synthetic shopper frame: neutral beige store aisle + skin hand + optional bright printed snack pack."""
    frame = np.full((360, 480, 3), (185, 190, 195), dtype=np.uint8)
    bbox = (140, 40, 340, 340)
    kps = np.zeros((17, 2), dtype=np.float32)
    confs = np.zeros((17,), dtype=np.float32)
    # Right elbow -> right wrist -> projects right palm around (280, 190)
    kps[8] = (240.0, 190.0)
    kps[10] = (270.0, 190.0)
    confs[8] = 0.95
    confs[10] = 0.95
    palm_cx, palm_cy = 279, 190

    # Skin-colored hand (YCrCb Cr~150, Cb~105 -> BGR around (135, 165, 210))
    cv2.circle(frame, (palm_cx, palm_cy), 16, (135, 165, 210), -1)

    if holding_pack:
        # Vivid red/yellow striped chocolate/snack package (non-COCO retail SKU!)
        cv2.rectangle(frame, (palm_cx - 14, palm_cy - 14), (palm_cx + 14, palm_cy + 14), (25, 30, 225), -1)
        cv2.rectangle(frame, (palm_cx - 10, palm_cy - 6), (palm_cx + 10, palm_cy + 6), (20, 230, 245), -1)
        cv2.line(frame, (palm_cx - 12, palm_cy), (palm_cx + 12, palm_cy), (10, 10, 10), 2)
    return frame, kps, confs, bbox


def test_1_post_trigger_frame_merging_and_async_collection() -> None:
    dummy = np.zeros((32, 32, 3), dtype=np.uint8)
    base = [(10.0, dummy), (10.5, dummy), (11.0, dummy)]
    live = deque(base)

    # Pure merge picks post-trigger frames strictly within (11.12 .. 13.1)
    live.extend([(11.05, dummy), (11.4, dummy), (11.8, dummy), (12.2, dummy), (12.6, dummy), (14.5, dummy)])
    merged, added = merge_post_trigger_frames(base, live, trigger_ts=11.0, max_extra=3)
    assert added == 3, f"Expected 3 post-trigger frames, got {added}"
    post_ts = [t for t, _ in merged[len(base):]]
    assert all(11.12 <= t <= 13.1 for t in post_ts), f"Out-of-range post timestamps: {post_ts}"

    # Async collection exits early once 3 post frames spanning >= 0.95s trickle in
    live2 = deque(base)

    def _feeder() -> None:
        for dt in (0.4, 0.8, 1.15):
            time.sleep(0.08)
            live2.append((11.0 + dt, dummy))

    t0 = time.monotonic()
    th = threading.Thread(target=_feeder, daemon=True)
    th.start()
    merged2, added2 = collect_post_trigger_frames(
        base,
        lambda: list(live2),
        trigger_ts=11.0,
        wait_sec=1.5,
        max_extra=3,
        step_sec=0.06,
    )
    elapsed = time.monotonic() - t0
    th.join(timeout=1.0)
    assert added2 == 3 and len(merged2) == 6
    assert elapsed < 1.0, f"Expected early exit once 3 post frames arrived, took {elapsed:.2f}s"
    print("OK test_1_post_trigger_frame_merging_and_async_collection")


def test_2_class_agnostic_item_vanish_positive_and_negatives() -> None:
    pack_frame, kps, confs, bbox = _make_hand_scene(holding_pack=True)
    empty_frame, _, _, _ = _make_hand_scene(holding_pack=False)

    occ_pack = compute_palm_occupancy(pack_frame, 279, 190, 44)
    occ_empty = compute_palm_occupancy(empty_frame, 279, 190, 44)
    assert occ_pack >= 0.50, f"Held retail pack should score >= 0.50, got {occ_pack}"
    assert occ_empty <= 0.28, f"Empty bare skin palm should score <= 0.28, got {occ_empty}"

    # A) POSITIVE: Carries snack pack (2 frames) -> enters pocket -> emerges empty -> ItemVanishEvent!
    det = ClassAgnosticItemVanishDetector()
    assert det.update("Kamera 1", 7, 10.0, pack_frame, bbox, kps, confs, hand_inside_l=False, hand_inside_r=False) is None
    assert det.update("Kamera 1", 7, 10.4, pack_frame, bbox, kps, confs, hand_inside_l=False, hand_inside_r=False) is None
    assert det.update("Kamera 1", 7, 10.9, pack_frame, bbox, kps, confs, hand_inside_l=False, hand_inside_r=True) is None
    ev = det.update("Kamera 1", 7, 11.6, empty_frame, bbox, kps, confs, hand_inside_l=False, hand_inside_r=False)
    assert ev is not None and ev.side == "R" and ev.vanish_score >= 0.65, f"Expected vanish event, got {ev}"

    # B) NEGATIVE 1: Empty bare hand enters pocket & emerges empty -> ZERO false alarm!
    det2 = ClassAgnosticItemVanishDetector()
    for ts, inside in ((20.0, False), (20.4, False), (20.9, True), (21.6, False)):
        assert det2.update("Kamera 1", 8, ts, empty_frame, bbox, kps, confs, hand_inside_l=False, hand_inside_r=inside) is None

    # C) NEGATIVE 2: Hand carries pack, dips near pocket, emerges STILL holding pack -> ZERO false alarm!
    det3 = ClassAgnosticItemVanishDetector()
    for ts, inside in ((30.0, False), (30.4, False), (30.9, True), (31.6, False)):
        assert det3.update("Kamera 1", 9, ts, pack_frame, bbox, kps, confs, hand_inside_l=False, hand_inside_r=inside) is None
    print("OK test_2_class_agnostic_item_vanish_positive_and_negatives")


def test_3_store_vlm_context_memory_persistence_and_sanitization() -> None:
    with tempfile.TemporaryDirectory() as td:
        cfg = Path(td)
        builder = StoreVLMContextBuilder(cfg)
        base_ctx = builder.build_context("Kamera 1", sector="market")
        assert "sector=market" in base_ctx and "Kamera 1" in base_ctx

        # Staff marks recurring false alarms + confirmed thefts
        builder.record_feedback("Kamera 1", "false_alarm", false_alarm_reason="kendi telefonu")
        builder.record_feedback("Kamera 1", "false_alarm", false_alarm_reason="kendi telefonu")
        builder.record_feedback("Kamera 1", "false_alarm", false_alarm_reason="reyon duzenleme")
        builder.record_feedback("Kamera 1", "confirmed")
        builder.record_feedback("Kamera 1", "confirmed")

        ctx = builder.build_context("Kamera 1", sector="market", custom_notes="Personel yesil onluk giyer\n")
        assert len(ctx) <= 280
        assert "\n" not in ctx
        assert "kendi telefonu" in ctx
        assert "3 false alarms" in ctx
        assert "2 confirmed thefts" in ctx
        assert "Personel yesil onluk giyer" in ctx

        # Reload from disk to verify persistence across restarts
        builder2 = StoreVLMContextBuilder(cfg)
        ctx2 = builder2.build_context("Kamera 1", sector="market")
        assert "kendi telefonu" in ctx2 and "2 confirmed thefts" in ctx2
    print("OK test_3_store_vlm_context_memory_persistence_and_sanitization")


def test_4_e2e_detector_passes_post_trigger_and_store_context_to_vlm() -> None:
    from detector import ShopliftingDetector
    from detector_alerts import CUE_WAIT_SEC
    from detector_models import DetectorConfig, PersonTrackState
    from incident_manager import IncidentCaseManager
    from multi_thief import ActiveThiefTracker, ConcurrentVLMDispatcher, CrossCameraTracker
    from vlm_verifier import IncidentQuestions

    with tempfile.TemporaryDirectory() as td:
        det = ShopliftingDetector.__new__(ShopliftingDetector)
        det.config = DetectorConfig(
            alerts_dir=str(Path(td) / "alerts"),
            vlm_check_enabled=True,
            kvkk_blur_faces=False,
            sector="market",
            store_vlm_notes="Siyah el sepeti kullanilir",
        )
        det.alerts_path = Path(td) / "alerts"
        det.alerts_path.mkdir(parents=True, exist_ok=True)
        det._active_camera_name = "Kamera 1"
        det.camera = None
        det.running = True
        det._async_temporal = False
        det._vlm_rescue_lock = threading.Lock()
        det._vlm_rescue_inflight = set()
        det._vlm_dispatcher = ConcurrentVLMDispatcher(max_workers=2, max_queued=8)
        det.questions, det._cues, det.clip_checks = IncidentQuestions(), [], SimpleNamespace(waiting=[])
        det.camera_trials = SimpleNamespace(noticed=lambda *a: None)
        det._camera_vlm_rescue_ts = {}
        det._camera_last_alert_tid = {}
        det._camera_alert_times = {}
        det._camera_recent_alarms = {}
        det._focus_until = {}
        det._last_alarm = {}
        det._frame_co_present = {}
        det.alerts_history = []
        det.alert_store = None
        det.on_alert = None
        det.active_thieves = ActiveThiefTracker()
        det.cross_camera = CrossCameraTracker()
        det.tracks = {}
        det.stats = {"latency_ms": 5.0, "total_alerts": 0, "learned_skips": 0}
        det.incidents = IncidentCaseManager(Path(td) / "cfg", Path(td) / "alerts")
        det.vlm_context = StoreVLMContextBuilder(Path(td) / "cfg")
        det.vlm_context.record_feedback("Kamera 1", "false_alarm", false_alarm_reason="kendi telefonu")
        det.calibrator = SimpleNamespace(
            memory=SimpleNamespace(counts=lambda cam: (0, 0), remember=lambda *a, **k: None),
            remember_alert_features=lambda *a, **k: None,
        )
        det._io_worker = SimpleNamespace(submit=lambda fn: None)
        det._logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
        det._movement_trace = lambda *a, **k: None
        det.clip_queue = SimpleNamespace(enqueue=lambda *a, **k: None, pending_count=lambda: 0)

        captured: dict = {}

        def _fake_verify(frames, **kwargs):
            captured["frames"] = list(frames)
            captured.update(kwargs)
            return {"available": True, "verdict": "theft", "confidence": 0.93, "reason_tr": "Cikolata cebe saklandi"}

        det.vlm_verifier = SimpleNamespace(verify=_fake_verify)
        frame = np.full((320, 480, 3), 80, dtype=np.uint8)
        st = PersonTrackState(track_id=5)
        # Include pre-trigger + post-trigger frames in state.vlm_tube
        for ts in (9.0, 9.5, 10.0, 10.5, 11.0):
            st.vlm_tube.append((ts, frame[40:200, 100:220].copy()))

        det._maybe_cloud_vlm_rescue(
            state=st,
            now=10.0,
            frame=frame,
            bbox=(100, 40, 220, 280),
            kps=None,
            confs=None,
            bag_box=None,
            calib_features={},
            camera_name="Kamera 1",
            trigger_kind="item_vanish_conceal",
            escalate_borderline=True,
        )
        assert not captured  # the rules may still raise an alert about it: then only that one asks
        det._settle_cues(10.0 + CUE_WAIT_SEC)
        assert captured.get("trigger") == "item_vanish_conceal"
        assert "kendi telefonu" in str(captured.get("store_context", ""))
        assert "Siyah el sepeti kullanilir" in str(captured.get("store_context", ""))
        assert len(det.alerts_history) == 1
        det._vlm_dispatcher.shutdown(wait=True)
    print("OK test_4_e2e_detector_passes_post_trigger_and_store_context_to_vlm")


def test_5_garment_and_bag_bulge_detector_with_baseline() -> None:
    from detection_boosters import GarmentBulgeDetector

    gb = GarmentBulgeDetector(coat_ratio_thr=1.24, bag_ratio_thr=1.28, sustain_frames=3)
    entry_vf = (1.0, np.zeros((64, 48, 3), dtype=np.uint8), None)
    # Phase 1: Entry baseline (flat coat: width=100, height=300 -> ratio=0.333)
    for i in range(4):
        assert gb.update("Kamera 1", 10, 1.0 + i * 0.4, (100, 40, 200, 340), had_shelf_interaction=False, latest_vlm_frame=entry_vf) is None

    # Normal unchanged shopper after shelf -> NO bulge alert!
    for i in range(4):
        assert gb.update("Kamera 1", 10, 4.0 + i * 0.4, (100, 40, 204, 340), had_shelf_interaction=True) is None

    # Bulging coat after shelf (width=130, height=300 -> ratio=0.433 = 1.30x baseline!) sustained 3 frames
    ev = None
    for i in range(4):
        res = gb.update("Kamera 1", 10, 7.0 + i * 0.4, (85, 40, 215, 340), had_shelf_interaction=True)
        if res is not None:
            ev = res
    assert ev is not None and ev.kind == "coat_bulge" and ev.ratio >= 1.24
    assert ev.baseline_frame is entry_vf, "Expected clean pre-shelf entry frame pinned for Gemini Before/After!"

    # Bag bulge test (backpack expands by +45% after shelf)
    gb2 = GarmentBulgeDetector(sustain_frames=3)
    for i in range(3):
        gb2.update("Kamera 1", 11, 1.0 + i * 0.4, (100, 40, 200, 340), bag_box=(180, 150, 230, 220), had_shelf_interaction=False, latest_vlm_frame=entry_vf)
    bag_ev = None
    for i in range(4):
        res = gb2.update("Kamera 1", 11, 5.0 + i * 0.4, (100, 40, 200, 340), bag_box=(175, 145, 240, 230), had_shelf_interaction=True)
        if res is not None:
            bag_ev = res
    assert bag_ev is not None and bag_ev.kind == "bag_bulge" and bag_ev.ratio >= 1.28
    print("OK test_5_garment_and_bag_bulge_detector_with_baseline")


def test_6_head_scan_counter_surveillance() -> None:
    from detection_boosters import HeadScanDetector

    hs = HeadScanDetector()

    def _kps_yaw(nose_x: float) -> tuple[np.ndarray, np.ndarray]:
        k = np.zeros((17, 2), dtype=np.float32)
        c = np.zeros((17,), dtype=np.float32)
        k[3], c[3] = (200.0, 100.0), 0.9  # L ear
        k[4], c[4] = (240.0, 100.0), 0.9  # R ear (mid=220, half=20)
        k[0], c[0] = (nose_x, 100.0), 0.9  # nose
        return k, c

    # Looking steadily straight ahead -> NOT scanning
    for i in range(5):
        k, c = _kps_yaw(220.0 + (i % 2) * 2.0)
        scanning, _ = hs.update("Kamera 1", 20, 10.0 + i * 0.3, k, c)
        assert not scanning

    # Rapid L -> R -> L counter-surveillance scan
    hit = False
    for i, nx in enumerate((205.0, 234.0, 206.0, 233.0)):
        k, c = _kps_yaw(nx)
        scanning, sweeps = hs.update("Kamera 1", 21, 20.0 + i * 0.5, k, c)
        if scanning:
            hit = True
            assert sweeps >= 2
    assert hit, "Expected rapid L->R->L head sweeps to trigger HeadScanDetector"
    print("OK test_6_head_scan_counter_surveillance")


def test_7_walkout_detector_and_cashier_clearance() -> None:
    from detection_boosters import WalkoutAndCheckoutMonitor

    wm = WalkoutAndCheckoutMonitor(cashier_clear_sec=4.0, min_hold_sec=1.2)
    # A) Bold walk-out thief: holds item 2.0s after shelf dwell & walks to exit edge WITHOUT cashier -> WalkoutEvent!
    ev, cleared = wm.update(
        "Kamera 1", 30, 10.0, (520, 80, 635, 390), (400, 640),
        in_cashier=False, in_exit_zone=False, holding_item=True, hold_sec=2.0, had_shelf_interaction=True,
    )
    assert ev is not None and not cleared and ev.exit_edge == "frame_border"

    # B) Paying customer: spends 4.5s at cashier -> checkout_cleared=True -> walking out with item triggers ZERO alert!
    for i in range(6):
        _, cleared = wm.update(
            "Kamera 1", 31, 20.0 + i * 1.0, (250, 80, 360, 360), (400, 640),
            in_cashier=True, holding_item=True, hold_sec=3.0, had_shelf_interaction=True,
        )
    assert cleared is True
    ev_paid, cleared2 = wm.update(
        "Kamera 1", 31, 27.0, (530, 80, 638, 395), (400, 640),
        in_cashier=False, in_exit_zone=True, holding_item=True, hold_sec=6.0, had_shelf_interaction=True,
    )
    assert ev_paid is None and cleared2 is True
    print("OK test_7_walkout_detector_and_cashier_clearance")


def test_8_multi_cue_risk_aggregator() -> None:
    from detection_boosters import ShopliftingRiskAggregator

    ra = ShopliftingRiskAggregator(window_sec=10.0, trigger_risk=0.60, min_distinct_cues=2)
    # Single noisy cue repeated 5 times NEVER self-triggers!
    for i in range(5):
        assert ra.record_and_evaluate("Kamera 1", 40, 10.0 + i * 0.5, ["visual_mid"]) is None

    # 3 orthogonal micro-cues within 10s (head_scan + visual_mid + item_vanish = 0.78) -> fires CorroboratedRiskEvent!
    assert ra.record_and_evaluate("Kamera 1", 41, 20.0, ["head_scan"]) is None
    assert ra.record_and_evaluate("Kamera 1", 41, 21.5, ["visual_mid"]) is None
    ev = ra.record_and_evaluate("Kamera 1", 41, 23.0, ["item_vanish"])
    assert ev is not None and ev.total_risk >= 0.70 and set(ev.cues) == {"head_scan", "visual_mid", "item_vanish"}
    print("OK test_8_multi_cue_risk_aggregator")


if __name__ == "__main__":
    test_1_post_trigger_frame_merging_and_async_collection()
    test_2_class_agnostic_item_vanish_positive_and_negatives()
    test_3_store_vlm_context_memory_persistence_and_sanitization()
    test_4_e2e_detector_passes_post_trigger_and_store_context_to_vlm()
    test_5_garment_and_bag_bulge_detector_with_baseline()
    test_6_head_scan_counter_surveillance()
    test_7_walkout_detector_and_cashier_clearance()
    test_8_multi_cue_risk_aggregator()
    print("ALL_DETECTION_BOOSTERS_TESTS_PASSED")
