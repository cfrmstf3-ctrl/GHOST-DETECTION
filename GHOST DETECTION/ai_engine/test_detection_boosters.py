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
    from detector_models import DetectorConfig, PersonTrackState
    from incident_manager import IncidentCaseManager
    from multi_thief import ActiveThiefTracker, ConcurrentVLMDispatcher, CrossCameraTracker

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
        det._extract_face_crop = lambda *a, **k: None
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
        assert captured.get("trigger") == "item_vanish_conceal"
        assert "kendi telefonu" in str(captured.get("store_context", ""))
        assert "Siyah el sepeti kullanilir" in str(captured.get("store_context", ""))
        assert len(det.alerts_history) == 1
        det._vlm_dispatcher.shutdown(wait=True)
    print("OK test_4_e2e_detector_passes_post_trigger_and_store_context_to_vlm")


if __name__ == "__main__":
    test_1_post_trigger_frame_merging_and_async_collection()
    test_2_class_agnostic_item_vanish_positive_and_negatives()
    test_3_store_vlm_context_memory_persistence_and_sanitization()
    test_4_e2e_detector_passes_post_trigger_and_store_context_to_vlm()
    print("ALL_DETECTION_BOOSTERS_TESTS_PASSED")
