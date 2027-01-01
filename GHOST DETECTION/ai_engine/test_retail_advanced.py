"""Unit tests for `retail_advanced.py` + close-up EL/CEP ZOOM trajectory rendering."""

from __future__ import annotations

import numpy as np
import cv2

from detection_boosters import ShopliftingRiskAggregator
from evidence_pipeline import compute_dynamic_kvkk_head_boxes, create_kvkk_blurred_video
from retail_advanced import (
    BackTurnConcealmentDetector,
    GrabAndRunDetector,
    KP_L_EAR,
    KP_L_ELBOW,
    KP_L_SHOULDER,
    KP_L_WRIST,
    KP_NOSE,
    KP_R_EAR,
    KP_R_ELBOW,
    KP_R_SHOULDER,
    KP_R_WRIST,
    OpenBagDropDetector,
    PackageTamperAndConsumptionDetector,
    WaistbandAndCrouchDetector,
)
from vlm_verifier import _compose_vlm_frame, _sample_chronological, apply_vlm_verdict


def _make_kps(pts: dict[int, tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    kps = np.zeros((17, 2), dtype=np.float32)
    confs = np.zeros((17,), dtype=np.float32)
    for idx, (x, y) in pts.items():
        kps[idx] = (float(x), float(y))
        confs[idx] = 0.92
    return kps, confs


def test_open_bag_drop_fires_and_respects_vetoes() -> None:
    det = OpenBagDropDetector(cooldown_sec=6.0)
    bag = (200, 220, 320, 360)  # bw=120, bh=140

    # 1) Hover above bag mouth then plunge inside AFTER shelf grab -> fires
    k1, c1 = _make_kps({KP_R_WRIST: (260, 200)})
    k2, c2 = _make_kps({KP_R_WRIST: (260, 285)})
    assert det.update("Kam1", 1, 1.0, k1, c1, bag_box=bag, had_shelf_or_item=True) is None
    ev = det.update("Kam1", 1, 1.5, k2, c2, bag_box=bag, had_shelf_or_item=True)
    assert ev is not None
    assert ev.side == "R"
    assert ev.confidence >= 0.72

    # Cooldown suppresses immediate repeat
    assert det.update("Kam1", 1, 2.0, k1, c1, bag_box=bag, had_shelf_or_item=True) is None
    assert det.update("Kam1", 1, 2.4, k2, c2, bag_box=bag, had_shelf_or_item=True) is None

    # After reset_track -> fires cleanly again
    det.reset_track("Kam1", 1)
    assert det.update("Kam1", 1, 3.0, k1, c1, bag_box=bag, had_shelf_or_item=True) is None
    assert det.update("Kam1", 1, 3.4, k2, c2, bag_box=bag, had_shelf_or_item=True) is not None

    # 2) Without shelf/item -> vetoed
    assert det.update("Kam1", 2, 1.0, k1, c1, bag_box=bag, had_shelf_or_item=False) is None
    assert det.update("Kam1", 2, 1.5, k2, c2, bag_box=bag, had_shelf_or_item=False) is None

    # 3) Hover without plunging inside -> vetoed
    k_hover2, c_hover2 = _make_kps({KP_R_WRIST: (260, 210)})
    assert det.update("Kam1", 3, 1.0, k1, c1, bag_box=bag, had_shelf_or_item=True) is None
    assert det.update("Kam1", 3, 1.5, k_hover2, c_hover2, bag_box=bag, had_shelf_or_item=True) is None


def test_consumption_and_phone_ear_veto() -> None:
    det = PackageTamperAndConsumptionDetector(consume_dwell_sec=0.95, cooldown_sec=12.0)
    bbox = (100, 50, 260, 450)  # bw=160, bh=400

    # A) Phone call at ear -> MUST be vetoed even if sustained 1.5s
    k_ear, c_ear = _make_kps({
        KP_NOSE: (180, 100),
        KP_L_EAR: (150, 102),
        KP_R_EAR: (210, 102),
        KP_R_WRIST: (210, 104),
    })
    for t in (1.0, 1.5, 2.0, 2.5):
        assert det.update("Kam1", 10, t, bbox, k_ear, c_ear, had_shelf_or_item=True) is None

    # B) Hand held at mouth below nose -> fires in_store_consumption
    k_mouth, c_mouth = _make_kps({
        KP_NOSE: (180, 100),
        KP_L_EAR: (150, 102),
        KP_R_EAR: (210, 102),
        KP_L_WRIST: (180, 123),
    })
    assert det.update("Kam1", 11, 10.0, bbox, k_mouth, c_mouth, had_shelf_or_item=True) is None
    assert det.update("Kam1", 11, 10.5, bbox, k_mouth, c_mouth, had_shelf_or_item=True) is None
    ev = det.update("Kam1", 11, 11.1, bbox, k_mouth, c_mouth, had_shelf_or_item=True)
    assert ev is not None
    assert ev.kind == "in_store_consumption"

    # C) Two quick hand-to-mouth cycles -> fires on cycle 2
    k_down, c_down = _make_kps({
        KP_NOSE: (180, 100),
        KP_L_EAR: (150, 102),
        KP_R_EAR: (210, 102),
        KP_L_WRIST: (180, 250),
    })
    assert det.update("Kam1", 12, 20.0, bbox, k_mouth, c_mouth, had_shelf_or_item=True) is None
    assert det.update("Kam1", 12, 20.4, bbox, k_down, c_down, had_shelf_or_item=True) is None
    ev2 = det.update("Kam1", 12, 21.2, bbox, k_mouth, c_mouth, had_shelf_or_item=True)
    assert ev2 is not None
    assert ev2.kind == "in_store_consumption"


def test_package_ripping_oscillation_and_static_veto() -> None:
    det = PackageTamperAndConsumptionDetector(rip_duration_sec=1.1, cooldown_sec=12.0)
    bbox = (100, 50, 260, 450)  # bw=160, bh=400

    # Static calm hands in front of chest -> NO fire
    k_calm, c_calm = _make_kps({KP_L_WRIST: (168, 220), KP_R_WRIST: (192, 220)})
    for t in (1.0, 1.3, 1.6, 1.9, 2.2, 2.5):
        assert det.update("Kam1", 20, t, bbox, k_calm, c_calm, had_shelf_or_item=True) is None

    # Tearing / prying oscillation in front of chest -> fires package_tamper_detag
    gaps = [16, 40, 18, 44, 16, 42]
    fired = None
    for idx, g in enumerate(gaps):
        t = 5.0 + idx * 0.28
        kx, cx = _make_kps({KP_L_WRIST: (180 - g / 2.0, 220), KP_R_WRIST: (180 + g / 2.0, 220)})
        ev = det.update("Kam1", 21, t, bbox, kx, cx, had_shelf_or_item=True)
        if ev is not None:
            fired = ev
            break
    assert fired is not None
    assert fired.kind == "package_tamper_detag"


def test_grab_and_run_sprint_and_vetoes() -> None:
    det = GrabAndRunDetector(min_sprint_bh_per_sec=1.05, min_accel_ratio=2.0, sustain_sec=0.38)

    # 1) Calm walk baseline (0.20 bh/s), then grab & sudden sprint (1.60 bh/s)
    for i in range(6):
        x = 100 + i * 10  # 10 px per 0.25s = 40 px/s -> 0.20 bh/s (bh=200)
        assert det.update("Kam1", 30, i * 0.25, (x, 100, x + 80, 300), had_shelf_or_item=False) is None

    fired = None
    for i in range(1, 6):
        t = 1.25 + i * 0.15
        x = 150 + i * 48  # 48 px per 0.15s = 320 px/s -> 1.60 bh/s
        ev = det.update("Kam1", 30, t, (x, 100, x + 80, 300), had_shelf_or_item=True)
        if ev is not None:
            fired = ev
            break
    assert fired is not None
    assert fired.speed_bh_per_sec >= 1.05
    assert fired.accel_ratio >= 2.0

    # 2) Same sprint with checkout_cleared=True -> MUST NOT fire
    for i in range(6):
        x = 100 + i * 10
        assert det.update("Kam1", 31, i * 0.25, (x, 100, x + 80, 300), had_shelf_or_item=False) is None
    for i in range(1, 6):
        t = 1.25 + i * 0.15
        x = 150 + i * 48
        assert det.update("Kam1", 31, t, (x, 100, x + 80, 300), had_shelf_or_item=True, checkout_cleared=True) is None


def _make_aisle_frame(brightness: float = 1.0) -> np.ndarray:
    img = np.full((180, 320, 3), 90, dtype=np.uint8)
    for y in (30, 70, 110, 150):
        cv2.line(img, (10, y), (310, y), (220, 220, 220), 3)
    for x in (40, 100, 160, 220, 280):
        cv2.rectangle(img, (x - 12, 36), (x + 12, 66), (40, 180, 220), -1)
        cv2.rectangle(img, (x - 10, 78), (x + 14, 104), (190, 90, 40), -1)
    return np.clip(img.astype(np.float32) * float(brightness), 0, 255).astype(np.uint8)


def test_vlm_closeup_zoom_renders_sharpened_panel_and_remapped_trajectory() -> None:
    crop = np.full((360, 200, 3), 50, dtype=np.uint8)
    # Add high-contrast patch inside torso so sharpening & zoom work on real texture
    cv2.rectangle(crop, (60, 150), (140, 260), (90, 90, 90), -1)
    trail = {"R": [(0.22, 0.44), (0.50, 0.56), (0.76, 0.72)]}

    with_trail = _compose_vlm_frame(
        crop,
        idx=1,
        rel_sec=1.2,
        focus_rel=(0.10, 0.35, 0.90, 0.85),
        trail_data=trail,
        distant_mode=False,
        blur_faces=True,
        hand_zoom=True,
    )
    without_trail = _compose_vlm_frame(
        crop,
        idx=1,
        rel_sec=1.2,
        focus_rel=(0.10, 0.35, 0.90, 0.85),
        trail_data=None,
        distant_mode=False,
        blur_faces=True,
        hand_zoom=True,
    )
    assert with_trail.shape == without_trail.shape
    assert with_trail.shape[1] > crop.shape[1] + 50  # dual panel rendered
    # Verify the remapped trajectory arrow actually altered pixels in the RIGHT zoom panel
    mid_x = crop.shape[1] + 4
    diff = np.abs(with_trail[:, mid_x:].astype(np.int16) - without_trail[:, mid_x:].astype(np.int16))
    assert int(np.sum(diff > 40)) > 80


def test_risk_aggregator_accepts_advanced_cues() -> None:
    agg = ShopliftingRiskAggregator()
    assert agg.record_and_evaluate("Kam1", 99, 1.0, ["head_scan"]) is None
    ev = agg.record_and_evaluate("Kam1", 99, 3.0, ["open_bag_drop"])
    assert ev is not None
    assert ev.total_risk >= 0.60
    assert "open_bag_drop" in ev.cues


def test_back_turn_concealment_captures_before_frame_and_detects_tuck() -> None:
    det = BackTurnConcealmentDetector(min_tuck_sec=0.85, cooldown_sec=12.0)
    bbox = (100, 50, 260, 450)  # bw=160, bh=400

    # 1) Facing shelf with wrists visible -> builds shoulder baseline and pins BEFORE frame
    k_face, c_face = _make_kps({
        KP_NOSE: (180, 95),
        KP_L_SHOULDER: (145, 145),
        KP_R_SHOULDER: (215, 145),
        KP_L_ELBOW: (135, 210),
        KP_R_ELBOW: (225, 210),
        KP_L_WRIST: (140, 260),
        KP_R_WRIST: (220, 260),
    })
    before_sentinel = ("before_vlm_frame", 1.5)
    assert det.update("Kam1", 50, 1.0, bbox, k_face, c_face, had_shelf_or_item=False) is None
    assert det.update("Kam1", 50, 1.5, bbox, k_face, c_face, had_shelf_or_item=True, latest_vlm_frame=before_sentinel) is None

    # 2) Turns back to camera (nose hidden, wrists hidden, elbows tucked inward)
    k_back = np.zeros((17, 2), dtype=np.float32)
    c_back = np.zeros((17,), dtype=np.float32)
    k_back[KP_L_SHOULDER], c_back[KP_L_SHOULDER] = (150, 145), 0.85
    k_back[KP_R_SHOULDER], c_back[KP_R_SHOULDER] = (210, 145), 0.85
    k_back[KP_L_ELBOW], c_back[KP_L_ELBOW] = (156, 215), 0.78
    k_back[KP_R_ELBOW], c_back[KP_R_ELBOW] = (204, 215), 0.78
    c_back[KP_NOSE] = 0.05
    c_back[KP_L_WRIST] = 0.08
    c_back[KP_R_WRIST] = 0.09

    # Without shelf/item on another track -> MUST NOT fire
    for t in (2.0, 2.5, 3.0, 3.5):
        assert det.update("Kam1", 51, t, bbox, k_back, c_back, had_shelf_or_item=False) is None

    # With shelf/item on track 50 -> fires at >= 0.85s and carries pinned BEFORE frame!
    assert det.update("Kam1", 50, 2.0, bbox, k_back, c_back, had_shelf_or_item=True) is None
    assert det.update("Kam1", 50, 2.5, bbox, k_back, c_back, had_shelf_or_item=True) is None
    ev = det.update("Kam1", 50, 3.0, bbox, k_back, c_back, had_shelf_or_item=True)
    assert ev is not None
    assert ev.duration_sec >= 0.85
    assert ev.baseline_frame == before_sentinel


def test_waistband_tuck_and_floor_anchored_crouch_concealment() -> None:
    det = WaistbandAndCrouchDetector(waist_dwell_sec=0.42, crouch_dwell_sec=0.90, cooldown_sec=12.0)
    bbox = (100, 100, 220, 340)  # bw=120, bh=240 (aspect=2.0)

    # A) Two-hand waistband/inner-jacket lift-and-tuck
    k_waist, c_waist = _make_kps({KP_L_WRIST: (146, 215), KP_R_WRIST: (182, 225)})  # dist=37.4 in [16.8, 74.4]
    assert det.update("Kam1", 60, 1.0, bbox, k_waist, c_waist, had_shelf_or_item=False) is None
    assert det.update("Kam1", 60, 1.6, bbox, k_waist, c_waist, had_shelf_or_item=False) is None

    assert det.update("Kam1", 61, 1.0, bbox, k_waist, c_waist, had_shelf_or_item=True) is None
    ev_w = det.update("Kam1", 61, 1.5, bbox, k_waist, c_waist, had_shelf_or_item=True)
    assert ev_w is not None
    assert ev_w.kind == "waistband_tuck"

    # B) Floor-anchored crouch vs walking away deeper into the aisle
    for idx in range(4):
        assert det.update("Kam1", 62, float(idx) * 0.3, (100, 160, 200, 360), None, None, had_shelf_or_item=True) is None
    # True bottom-shelf crouch: bh shrinks 200 -> 136 while feet y2 stay anchored at 358 -> MUST fire!
    assert det.update("Kam1", 62, 2.0, (100, 222, 205, 358), None, None, had_shelf_or_item=True) is None
    assert det.update("Kam1", 62, 2.5, (100, 224, 205, 359), None, None, had_shelf_or_item=True) is None
    ev_c = det.update("Kam1", 62, 3.05, (100, 222, 205, 358), None, None, had_shelf_or_item=True)
    assert ev_c is not None
    assert ev_c.kind == "crouch_conceal"

    # C) Walking away deeper on another track: bh shrinks 200 -> 130, feet y2 rise 360 -> 270 (NOT anchored) -> MUST NOT fire!
    for idx in range(4):
        assert det.update("Kam1", 63, float(idx) * 0.3, (100, 160, 200, 360), None, None, had_shelf_or_item=True) is None
    for t in (2.0, 2.4, 2.8, 3.2):
        assert det.update("Kam1", 63, t, (115, 140, 195, 270), None, None, had_shelf_or_item=True) is None


def test_action_dense_10_frame_vlm_sampler() -> None:
    frames = []
    for i in range(30):
        img = np.full((64, 64, 3), 80 + (i % 40), dtype=np.uint8)
        cv2.rectangle(img, (10, 10), (50, 50), (220, 220, 220), 2)
        frames.append((float(i) * 0.25, img))
    picks = _sample_chronological(frames, max_frames=10, pick_sharpest=True, action_dense=True)
    assert len(picks) == 10
    ts_list = [float(p[0]) for p in picks]
    assert ts_list == sorted(ts_list)
    assert len(set(ts_list)) == 10
    # Second half (t >= 3.25s) must receive at least 6 of 10 frames (higher density during concealment!)
    late_count = sum(1 for t in ts_list if t >= 3.25)
    assert late_count >= 6


def test_tiered_vlm_rescue_threshold_for_priority0_vs_weak_candidate() -> None:
    import threading
    from types import SimpleNamespace
    from detector import ShopliftingDetector
    from detector_alerts import CUE_WAIT_SEC
    from detector_models import DetectorConfig, PersonTrackState
    from vlm_verifier import IncidentQuestions

    det = ShopliftingDetector.__new__(ShopliftingDetector)
    det.questions, det._cues, det.clip_checks = IncidentQuestions(), [], SimpleNamespace(waiting=[])
    det.config = DetectorConfig()
    det._async_temporal = False
    det.running = True
    det.camera = None
    det.stats = {}
    det._vlm_rescue_lock = threading.Lock()
    det._vlm_rescue_inflight = set()
    det._camera_vlm_rescue_ts = {}
    det._camera_last_alert_tid = {}
    det._camera_alert_times = {}
    det._camera_recent_alarms = {}
    det._focus_until = {}
    det._frame_co_present = {}
    det._vlm_dispatcher = None
    det.mainstream_grabber = None
    det.vlm_context = None

    class _FakeMem:
        def counts(self, cam):
            return (0, 0)
        def remember(self, aid, cam, vec):
            pass

    det.calibrator = type("_Cal", (), {"memory": _FakeMem()})()
    det._movement_trace = lambda *a, **k: None
    det._logger = type("_Log", (), {"info": lambda *a, **k: None, "warning": lambda *a, **k: None})()
    emitted = []
    det._emit_alert = lambda **kw: (emitted.append(kw), {"id": f"a{len(emitted)}"})[1]
    det.vlm_verifier = type(
        "_VLM",
        (),
        {"verify": lambda self, *a, **k: {"available": True, "verdict": "theft", "confidence": 0.78, "item_seen": "yes", "hand_after": "empty", "reason_tr": "Cebe gizledi"}},
    )()

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    # Weak single-cue candidate (prio=3) at conf=0.78 (< 0.82) -> MUST NOT alert
    st_weak = PersonTrackState(track_id=1)
    for idx in range(4):
        st_weak.vlm_tube.append((10.0 + idx * 0.25, frame.copy(), None))
    det._maybe_cloud_vlm_rescue(
        state=st_weak, now=11.0, frame=frame, bbox=(50, 20, 150, 220),
        kps=None, confs=None, bag_box=None, calib_features={},
        camera_name="Kam1", trigger_kind="vlm_candidate", escalate_borderline=False,
    )
    det._settle_cues(11.0 + CUE_WAIT_SEC)
    assert len(emitted) == 0

    # 2) Priority-0 corroborated cue (multi_cue_corroborated) at conf=0.78 (>= 0.70) -> MUST alert!
    st_strong = PersonTrackState(track_id=2)
    for idx in range(4):
        st_strong.vlm_tube.append((20.0 + idx * 0.25, frame.copy(), None))
    det._maybe_cloud_vlm_rescue(
        state=st_strong, now=21.0, frame=frame, bbox=(50, 20, 150, 220),
        kps=None, confs=None, bag_box=None, calib_features={},
        camera_name="Kam1", trigger_kind="multi_cue_corroborated", escalate_borderline=True,
    )
    det._settle_cues(21.0 + CUE_WAIT_SEC)
    assert len(emitted) == 1

    # 3) CoT consistency veto: even if verdict='theft' @ 0.90, if item_seen='no' -> MUST NOT alert!
    det.vlm_verifier = type(
        "_VLMNoItem",
        (),
        {"verify": lambda self, *a, **k: {"available": True, "verdict": "theft", "confidence": 0.90, "item_seen": "no", "hand_after": "empty", "reason_tr": "Bos el"}},
    )()
    st_noitem = PersonTrackState(track_id=3)
    for idx in range(4):
        st_noitem.vlm_tube.append((30.0 + idx * 0.25, frame.copy(), None))
    det._maybe_cloud_vlm_rescue(
        state=st_noitem, now=31.0, frame=frame, bbox=(50, 20, 150, 220),
        kps=None, confs=None, bag_box=None, calib_features={},
        camera_name="Kam1", trigger_kind="object_tracked_conceal", escalate_borderline=True,
    )
    det._settle_cues(31.0 + CUE_WAIT_SEC)
    assert len(emitted) == 1


def test_false_alarm_vlm_verdict_strict_suspect_drop_and_cot_veto() -> None:
    # Weak yellow 'suspect' dropped on high-conf normal (>=0.82) and own_item (>=0.72); an unsure answer drops nothing
    assert apply_vlm_verdict({"available": True, "verdict": "normal", "confidence": 0.85}, "suspect", "visual_hit", "r")[0] is None
    assert apply_vlm_verdict({"available": True, "verdict": "own_item", "confidence": 0.75}, "suspect", "pose_rule", "r")[0] is None
    assert apply_vlm_verdict({"available": True, "verdict": "uncertain", "confidence": 0.55}, "suspect", "visual_hit", "r")[0] == "suspect"
    # Physical pocket/bag trigger survives blurry VLM 'uncertain' instead of silently disappearing!
    assert apply_vlm_verdict({"available": True, "verdict": "uncertain", "confidence": 0.50}, "suspect", "pose_rule", "r")[0] == "suspect"
    # Theft with hand_after='put_back' -> dropped; a "theft" without an item contradicts itself -> the note stays a note
    assert apply_vlm_verdict({"available": True, "verdict": "theft", "confidence": 0.85, "hand_after": "put_back"}, "suspect", "pose_rule", "r")[0] is None
    assert apply_vlm_verdict({"available": True, "verdict": "theft", "confidence": 0.85, "item_seen": "no"}, "suspect", "visual_hit", "r")[0] == "suspect"
    # Real verified theft still upgrades cleanly to red 'alarm'!
    lvl, rsn = apply_vlm_verdict({"available": True, "verdict": "theft", "confidence": 0.65, "item_seen": "yes", "hand_after": "empty", "reason_tr": "Urunu cebine koydu"}, "suspect", "pose_rule", "Urun")
    assert lvl == "alarm" and "Urunu cebine koydu" in rsn


def test_dynamic_kvkk_head_tracking_follows_moving_person() -> None:
    import tempfile
    from pathlib import Path

    # Person walks smoothly from left (x=40..100) to right (x=220..280) over 12 frames (1.5s)
    frames = []
    timestamps = []
    path = []
    fw, fh = 320, 240
    for i in range(12):
        t = 100.0 + i * 0.125
        timestamps.append(t)
        x1 = int(40 + i * 16)
        x2 = x1 + 60
        y1, y2 = 30, 210
        path.append((t, (x1 / fw, y1 / fh, x2 / fw, y2 / fh)))
        img = np.full((fh, fw, 3), 40, dtype=np.uint8)
        # Draw high-contrast checkerboard ONLY on the moving head so blur diff is unmistakable
        hx1, hy1, hx2, hy2 = x1 + 10, y1, x2 - 10, y1 + 48
        patch = img[hy1:hy2, hx1:hx2]
        patch[::3, :, :] = 240
        patch[:, ::3, 1] = 200
        frames.append(img)

    # 1) Track via person_paths -> head box must move from left to right!
    tracked = compute_dynamic_kvkk_head_boxes(frames, timestamps=timestamps, person_paths=[path])
    assert len(tracked) == 12
    assert len(tracked[0]) >= 1 and len(tracked[-1]) >= 1
    cx_start = 0.5 * (tracked[0][0][0] + tracked[0][0][2])
    cx_end = 0.5 * (tracked[-1][0][0] + tracked[-1][0][2])
    assert cx_start < 100 and cx_end > 210, f"Head blur did not track movement: start={cx_start}, end={cx_end}"

    # 2) Optical-flow tracking EVEN WITHOUT person_paths (seeded only at middle frame!)
    mid_box_norm = (130 / fw, 30 / fh, 180 / fw, 78 / fh)
    tracked_flow = compute_dynamic_kvkk_head_boxes(frames, head_norm=mid_box_norm, alert_frame_idx=6)
    assert len(tracked_flow[0]) >= 1 and len(tracked_flow[-1]) >= 1
    fx_start = 0.5 * (tracked_flow[0][0][0] + tracked_flow[0][0][2])
    fx_end = 0.5 * (tracked_flow[-1][0][0] + tracked_flow[-1][0][2])
    assert fx_end > fx_start + 70, f"Bidirectional optical flow failed to follow moving head: {fx_start} -> {fx_end}"

    # 3) End-to-end MP4 creation with dynamic head tracking
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src.mp4"
        dst = Path(td) / "dst.mp4"
        w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (fw, fh))
        for f in frames:
            w.write(f)
        w.release()
        assert create_kvkk_blurred_video(src, dst, mid_box_norm, person_paths=[path], timestamps=timestamps) is True
        assert dst.is_file() and dst.stat().st_size > 1024


def test_kendinden_single_frame_pocket_origin_and_10s_hold_no_shelf() -> None:
    """Pulling own item out of pocket on 1 single frame (5 FPS analysis), holding it out in front
    for 8 seconds with NO shelf polygon drawn, and putting it back in pocket MUST stay KENDINDEN
    (never request needs_item_check or flip to DISARDAN) and finish with own_returned=True & alert=False."""
    from body_intake_rule import BodyIntakeState

    st = BodyIntakeState()
    bbox = (200, 60, 320, 420)
    confs = np.full(17, 0.9, dtype=np.float32)

    def _kps(rx: float, ry: float) -> np.ndarray:
        k = np.zeros((17, 2), dtype=np.float32)
        k[0] = (260, 95)
        k[5], k[6] = (230, 145), (290, 145)
        k[7], k[8] = (218, 205), (305, 205)
        k[9], k[10] = (218, 250), (rx, ry)
        k[11], k[12] = (238, 255), (282, 255)
        k[13], k[14] = (236, 330), (284, 330)
        k[15], k[16] = (235, 405), (285, 405)
        return k

    # 1) Single frame inside own hip/pocket zone -> immediately arms in_own_ready
    o0 = st.update(now=10.0, kps=_kps(278, 252), confs=confs, bbox=bbox, shelf_polys=None)
    assert o0["alert"] is False and st.right.in_own_ready is True

    # 2) Hand moves outside holding own phone/wallet for 8 full seconds (NO shelf polygon drawn!)
    for step in range(1, 33):
        t = 10.0 + step * 0.25  # 10.25 .. 18.0 (8s)
        o = st.update(now=t, kps=_kps(365, 215), confs=confs, bbox=bbox, shelf_polys=None)
        assert o["state"] == "KENDINDEN", f"Lost KENDINDEN at t={t}: {o}"
        assert o["needs_item_check"] is False, f"Unexpected needs_item_check without shelf at t={t}"
        assert o["alert"] is False

    # 3) Hand returns own phone/wallet to pocket -> silent return, zero alert!
    o_ret = st.update(now=18.25, kps=_kps(278, 252), confs=confs, bbox=bbox, shelf_polys=None)
    assert o_ret["alert"] is False
    assert o_ret["own_returned"] is True


def test_telegram_delivery_vlm_unavailable_fallback_and_late_upgrade() -> None:
    """1) apply_vlm_verdict upgrades locally-triggered suspect -> alarm at conf >= 0.65.
    2) When Cloud VLM is unavailable (e.g., HTTP 429 quota / offline), a strong local theft
       (>= 0.75 and consecutive repeat episode_num >= 2) promotes suspect -> alarm so Telegram receives it!
    3) If wait timer fires before slow VLM returns, late VLM 'theft' retroactively upgrades & sends Telegram!"""
    import time
    import detector_alerts as da_mod
    from alert_decision import DecisionInputs
    from detector import ShopliftingDetector
    from detector_models import DetectorConfig, PersonTrackState
    from vlm_verifier import IncidentQuestions

    # 1) apply_vlm_verdict @ 0.68 -> upgrades to alarm
    lvl_68, rsn_68 = apply_vlm_verdict(
        {"available": True, "verdict": "theft", "confidence": 0.68, "item_seen": "yes", "hand_after": "empty", "reason_tr": "Cebe atti"},
        "suspect",
        "pose_rule",
        "Urun",
    )
    assert lvl_68 == "alarm" and "Cebe atti" in rsn_68

    def _make_stub_det(vlm_fn, *, async_mode: bool = False):
        det = ShopliftingDetector.__new__(ShopliftingDetector)
        det.config = DetectorConfig(vlm_check_enabled=True, telegram_bot_token="12345:TESTTOKEN", telegram_chat_id="9999")
        det._profile_key = "balanced"
        det.questions = IncidentQuestions()
        det._async_temporal = async_mode
        det.running = True
        det.stats = {}
        det._camera_alert_times = {}
        det._telegram_muted_until = 0.0
        det._alarm_wait_until = 0.0
        det.alert_store = None
        det._pace_video_models = lambda: None
        det._movement_trace = lambda tube, spare: None
        det._store_vlm_context = lambda cam: ""
        det._logger = type("_L", (), {"info": lambda *a, **k: None, "warning": lambda *a, **k: None})()

        class _Mem:
            def counts(self, cam):
                return (0, 0)
            def expect(self, aid, cam):
                pass
            def remember(self, aid, cam, vec):
                pass

        det.calibrator = type("_C", (), {"memory": _Mem()})()
        det.vlm_verifier = type("_V", (), {"verify": staticmethod(vlm_fn)})()
        emitted = []
        det._emit_alert = lambda **kw: (
            emitted.append({"id": f"e{len(emitted)+1}", **kw}),
            emitted[-1],
        )[1]
        return det, emitted

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    st = PersonTrackState(track_id=7)
    inp = DecisionInputs(
        now=100.0, s_score=0.78, n_score=0.05, s_peak=0.80, shop_ema=0.65, hist_len=4,
        t_shop=0.45, t_place=0.05, mm_p=0.55, mm_thr=0.63, veto_placing=False,
        rule_alert=True, bag_alert=False, skel_prob=0.55, skel_hard_neg=False,
        run_shop_now=True, cooldown_ok=True, phone_ok=True, own_ok=True,
        in_cashier=False, near_shelf=True, sensitivity=0.65, conf_t=0.52,
    )

    # 2) VLM unavailable (HTTP 429) on strong local theft (confidence=0.85, episode_num=2) -> MUST promote to 'alarm'!
    det429, em429 = _make_stub_det(lambda *a, **k: {"available": False, "verdict": "uncertain", "reason": "HTTP 429: quota"})
    det429._raise_alert(
        st, inp, "pose_rule", None,
        frame=frame, bbox=(10, 10, 80, 110), confidence=0.85, reason="Urun bedene alindi",
        track_id=7, level="suspect", camera_name="Kamera 1", camera=None, at=100.0,
        episode_num=2, tube=[frame], spare=None, vlm_tube=[(100.0, frame, None)],
    )
    assert len(em429) == 1 and em429[0]["level"] == "alarm", f"Expected alarm fallback on VLM 429, got {em429}"

    # 2b) ... but a first note of a common trigger stays a note, unanswered or answered without a theft
    for answer in (
        {"available": False, "verdict": "uncertain", "reason": "HTTP 429: quota"},
        {"available": True, "verdict": "uncertain", "confidence": 0.5},
    ):
        det_note, em_note = _make_stub_det(lambda *a, _r=answer, **k: _r)
        det_note._raise_alert(
            st, inp, "pocket_insert_lean", None,
            frame=frame, bbox=(10, 10, 80, 110), confidence=0.85, reason="Urun bedene alindi",
            track_id=7, level="suspect", camera_name="Kamera 1", camera=None, at=100.0,
            episode_num=1, tube=[frame], spare=None, vlm_tube=[(100.0, frame, None)],
        )
        assert len(em_note) == 1 and em_note[0]["level"] == "suspect", f"Expected a note, got {em_note}"

    # 3) Late VLM confirmation after timer expiry retroactively upgrades panel 'suspect' -> 'alarm' & sends Telegram!
    sent_tg = []
    orig_send = da_mod.send_telegram_alert_async
    orig_post_wait = da_mod.POST_TRIGGER_WAIT_SEC
    try:
        da_mod.send_telegram_alert_async = lambda tok, cid, ev, **kw: sent_tg.append((tok, cid, dict(ev)))
        da_mod.POST_TRIGGER_WAIT_SEC = 0.0
        # Verify late-upgrade by invoking _raise_alert with weak trigger + slow VLM + tiny timer
        def _slow_vlm(*a, **k):
            time.sleep(0.15)
            return {"available": True, "verdict": "theft", "confidence": 0.88, "item_seen": "yes", "hand_after": "empty", "reason_tr": "Gec gelen onay"}

        det_late, em_late = _make_stub_det(_slow_vlm, async_mode=True)
        # Monkeypatch threading.Timer inside detector_alerts temporarily for fast deterministic 0.04s timeout
        orig_timer = da_mod.threading.Timer
        da_mod.threading.Timer = lambda _sec, fn: orig_timer(0.04, fn)
        try:
            det_late._raise_alert(
                st, inp, "visual_persistent", None,
                frame=frame, bbox=(10, 10, 80, 110), confidence=0.68, reason="Urun bedene alindi",
                track_id=7, level="suspect", camera_name="Kamera 1", camera=None, at=100.0,
                episode_num=1, tube=[frame], spare=None, vlm_tube=[(100.0, frame, None)],
            )
            time.sleep(0.35)
        finally:
            da_mod.threading.Timer = orig_timer
        assert len(em_late) == 1 and em_late[0]["level"] == "alarm", f"Late upgrade failed: {em_late}"
        assert len(sent_tg) == 1 and "Gec gelen onay" in sent_tg[0][2]["reason"]
    finally:
        da_mod.send_telegram_alert_async = orig_send
        da_mod.POST_TRIGGER_WAIT_SEC = orig_post_wait


def test_question_budget_lasts_all_day_and_keeps_room_for_alarms():
    """A crowded camera must not use up the daily quota of the cloud AI in a quarter of an hour."""
    from vlm_verifier import QuestionBudget as B

    clock = [0.0]
    b = B(250)
    b.clock, b.since = (lambda: clock[0]), 0.0
    weak = alarms = 0
    for sec in range(12 * 3600):  # a weak question every 3 s, an alarm every 10 minutes, for twelve hours
        clock[0] = float(sec)
        weak += sec % 3 == 0 and b.take(B.WEAK)
        if sec % 600 == 599:
            assert b.take(B.ALARM), f"alarm refused after {sec} s"
            alarms += 1
    assert alarms == 72 and 100 <= weak and weak + alarms <= 250, (weak, alarms)

    b = B(250)
    b.clock = lambda: b.since  # time stands still: the kinds give up one after another, the alarm last
    taken = [sum(b.take(k) for _ in range(100)) for k in (B.WEAK, B.MEDIUM, B.STRONG, B.NOTE, B.ALARM)]
    assert all(n > 0 for n in taken) and sum(taken) == 50, taken
    b.set_limit(120)  # trial licence
    assert b.limit == 120 and b.left <= b.size
    b.set_limit(None)
    assert b.limit == 120


def test_cleared_person_is_not_asked_about_at_every_picture() -> None:
    """The cloud AI dropped an alert: the same lasting cue waits before the next question (91 questions in 33 s before)."""
    from dataclasses import replace
    from types import SimpleNamespace

    from alert_decision import DecisionInputs
    from detector import ShopliftingDetector
    from detector_alerts import VLM_CLEARED_WAIT_SEC, VLM_CLEARED_WAIT_STRONG_SEC
    from detector_models import DetectorConfig, PersonTrackState
    from last_look import Held

    inp = DecisionInputs(
        now=100.0, s_score=0.5, n_score=0.05, s_peak=0.6, shop_ema=0.5, hist_len=4, t_shop=0.45, t_place=0.05, mm_p=0.7,
        mm_thr=0.63, veto_placing=False, rule_alert=False, bag_alert=False, skel_prob=0.3, skel_hard_neg=False,
        run_shop_now=True, cooldown_ok=True, phone_ok=True, own_ok=True, in_cashier=False, near_shelf=True,
        sensitivity=0.65, conf_t=0.52, t_mean=0.4, t_checks=3,
    )

    def asks(after: float, *, moment: bool = False, t_mean: float = 0.4) -> bool:
        raised = []
        det = ShopliftingDetector.__new__(ShopliftingDetector)
        det.config = DetectorConfig(vlm_check_enabled=True)
        det._camera_alert_times, det._focus_until = {}, {}
        det._raise_alert = lambda *a, **k: raised.append(k)
        state = PersonTrackState(track_id=3)
        state.vlm_cleared_at = 100.0
        now = 100.0 + after
        alert = {"camera_name": "Kasa", "calib_features": {}, "reason": "r", "bbox": (0, 0, 9, 9)}
        trig = "multimodal_lean"
        held = Held(ts=now, trigger=trig, lasting=trig, inp=replace(inp, now=now, t_mean=t_mean), moment=moment, alert=alert)
        state.persistent.last_fired = now
        det._report(state, held, now)
        if not raised:
            assert state.persistent.last_fired == float("-inf")  # nobody was told: the note may still come
        return bool(raised)

    assert not asks(0.1) and not asks(VLM_CLEARED_WAIT_SEC - 0.1) and asks(VLM_CLEARED_WAIT_SEC + 0.1)
    assert asks(0.5, moment=True)  # a hand going into a pocket is a new moment
    assert not asks(VLM_CLEARED_WAIT_STRONG_SEC - 0.1, t_mean=0.9) and asks(VLM_CLEARED_WAIT_STRONG_SEC + 0.1, t_mean=0.9)


def test_crowded_vlm_target_corner_box_and_clean_skeleton_free_frame() -> None:
    """Crowded-store VLM framing marks ONLY the target suspect with outer green corner brackets + 'HEDEF',
    leaves faces KVKK-blurred and hands/torso completely unobstructed (zero skeleton or body arrows)."""
    crop = np.full((320, 240, 3), 70, dtype=np.uint8)
    # High-contrast pattern in face and hands
    crop[30:85, 85:155:3] = 240
    crop[170:230, 85:155:3] = 230
    meta = {"target_box": (0.20, 0.12, 0.80, 0.92), "crowded": True}

    framed = _compose_vlm_frame(
        crop,
        idx=0,
        rel_sec=0.0,
        trail_data=meta,
        distant_mode=False,
        blur_faces=True,
        heads=[(80, 25, 160, 90)],
        hand_zoom=False,
    )
    plain = _compose_vlm_frame(
        crop,
        idx=0,
        rel_sec=0.0,
        trail_data=None,
        distant_mode=False,
        blur_faces=True,
        heads=[(80, 25, 160, 90)],
        hand_zoom=False,
    )
    # Green corner brackets must appear near the outer target corners without touching interior torso/hands!
    diff = np.abs(framed.astype(np.int16) - plain.astype(np.int16))
    assert int(np.sum(diff > 40)) > 60, "Target 'HEDEF' corner brackets were not drawn"
    # Interior hands/chest area (away from box border) must remain 100% pixel-identical (no skeleton/arrows!)
    interior_diff = float(np.mean(diff[160:240, 75:165]))
    assert interior_diff == 0.0, f"Unexpected overlay drawn inside torso/hands: diff={interior_diff}"
    # Face must stay strongly blurred
    face_detail = float(np.abs(np.diff(framed[35:80, 90:150].astype(int).mean(axis=2), axis=1)).mean())
    assert face_detail < 12.0, f"Face blur leaked detail: {face_detail}"


def test_anatomical_face_contour_blur_and_landmark_tracking() -> None:
    """KVKK blur uses a tilt-aligned anatomical face contour + adaptive head silhouette (no oval)
    and supports returning per-frame landmarks from `compute_dynamic_kvkk_head_boxes`."""
    from evidence_pipeline import blur_faces_for_kvkk

    img = np.full((300, 240, 3), 185, dtype=np.uint8)
    # Checkerboard face region at (70..170, 40..150) + distinct body below
    img[45:145, 75:165:2] = 30
    img[200:280, 70:170:2] = 30
    lms = np.array([[100.0, 78.0], [140.0, 86.0], [120.0, 102.0], [104.0, 122.0], [136.0, 128.0]], dtype=np.float32)

    out = blur_faces_for_kvkk(img, head_boxes=[(65, 35, 175, 155)], landmarks_list=[lms])
    # Center of face completely anonymized; lower body pixel-identical
    face_detail = float(np.abs(np.diff(out[60:130, 90:150].astype(int).mean(axis=2), axis=1)).mean())
    assert face_detail < 12.0, f"Face contour blur detail too high: {face_detail}"
    assert np.array_equal(out[200:280, 70:170], img[200:280, 70:170]), "Body below head must remain untouched"

    # return_landmarks=True returns aligned (boxes, landmarks) tuple
    boxes, lm_lists = compute_dynamic_kvkk_head_boxes(
        [img.copy(), img.copy(), img.copy()],
        head_norm=(65 / 240.0, 35 / 300.0, 175 / 240.0, 155 / 300.0),
        return_landmarks=True,
    )
    assert len(boxes) == 3 and len(lm_lists) == 3
    assert all(len(b) == len(l) and len(b) >= 1 for b, l in zip(boxes, lm_lists))

    # Close-up portrait + fast movement must NEVER blur the chest/torso or spawn ghost drift boxes!
    from evidence_pipeline import estimate_head_box_pixels

    fw_p, fh_p = 640, 480
    portrait_bbox = (120, 20, 520, 470)  # wide close-up shopper right in front of camera
    kps_p = np.zeros((17, 2), dtype=np.float32)
    cf_p = np.zeros(17, dtype=np.float32)
    kps_p[0] = [320, 105]  # nose
    kps_p[1] = [302, 92]   # L eye
    kps_p[2] = [338, 92]   # R eye
    kps_p[3] = [282, 102]  # L ear
    kps_p[4] = [358, 102]  # R ear
    kps_p[5] = [235, 195]  # L shoulder
    kps_p[6] = [405, 195]  # R shoulder
    cf_p[:7] = 0.92
    hb_p = estimate_head_box_pixels(portrait_bbox, (fh_p, fw_p), kps=kps_p, confs=cf_p)
    assert hb_p is not None
    # Head box MUST stay strictly above chest/torso (y2 <= shoulder line + small chin margin)
    assert hb_p[3] <= 212, f"Portrait head box bled onto chest: {hb_p}"
    assert (hb_p[2] - hb_p[0]) <= 200, f"Portrait head box too wide across shoulders: {hb_p}"

    # Fast-moving person across 12 frames with person_paths + alert anchor -> strictly 1 head/frame, NEVER in lower body!
    fast_frames = []
    fast_ts = []
    fast_path = []
    for k in range(12):
        t = 10.0 + k * 0.125
        fast_ts.append(t)
        px1 = 40 + k * 34
        px2 = px1 + 140
        py1, py2 = 40, 430
        fast_path.append((t, (px1 / fw_p, py1 / fh_p, px2 / fw_p, py2 / fh_p)))
        fr = np.full((fh_p, fw_p, 3), 75, dtype=np.uint8)
        fr[py1:py2, px1:px2:4] = 210
        fast_frames.append(fr)
    # Seed a slightly offset anchor at frame 6 (simulating fast movement) — must NOT spawn ghost chest boxes!
    tracked_fast = compute_dynamic_kvkk_head_boxes(
        fast_frames,
        timestamps=fast_ts,
        head_norm=(230 / fw_p, 40 / fh_p, 310 / fw_p, 130 / fh_p),
        alert_frame_idx=6,
        person_paths=[fast_path],
    )
    for k, bs in enumerate(tracked_fast):
        assert len(bs) == 1, f"Frame {k} spawned ghost blur boxes: {bs}"
        bx1, by1, bx2, by2 = bs[0]
        assert by2 <= 165, f"Frame {k} blur box dropped into chest/body: {bs[0]}"


def run_all() -> None:
    tests = [
        test_open_bag_drop_fires_and_respects_vetoes,
        test_consumption_and_phone_ear_veto,
        test_package_ripping_oscillation_and_static_veto,
        test_grab_and_run_sprint_and_vetoes,
        test_vlm_closeup_zoom_renders_sharpened_panel_and_remapped_trajectory,
        test_risk_aggregator_accepts_advanced_cues,
        test_back_turn_concealment_captures_before_frame_and_detects_tuck,
        test_waistband_tuck_and_floor_anchored_crouch_concealment,
        test_action_dense_10_frame_vlm_sampler,
        test_tiered_vlm_rescue_threshold_for_priority0_vs_weak_candidate,
        test_false_alarm_vlm_verdict_strict_suspect_drop_and_cot_veto,
        test_dynamic_kvkk_head_tracking_follows_moving_person,
        test_kendinden_single_frame_pocket_origin_and_10s_hold_no_shelf,
        test_telegram_delivery_vlm_unavailable_fallback_and_late_upgrade,
        test_question_budget_lasts_all_day_and_keeps_room_for_alarms,
        test_cleared_person_is_not_asked_about_at_every_picture,
        test_crowded_vlm_target_corner_box_and_clean_skeleton_free_frame,
        test_anatomical_face_contour_blur_and_landmark_tracking,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} RETAIL ADVANCED TESTS PASSED!")


if __name__ == "__main__":
    run_all()
