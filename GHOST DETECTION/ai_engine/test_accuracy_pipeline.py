"""Unit & integration tests for Ghost Detection's accuracy upgrade pipeline.

Runs on pure Python (no GPU / PyTorch / OpenCV required) to verify:
  1. Scale-invariant pose kinematics on both close-up and distant tiny CCTV boxes.
  2. Hand-to-face / nobody safety vetoes.
  3. Reach -> Tuck temporal trajectory vs static standing.
  4. Bidirectional multi-signal fusion (distant CCTV rescue + normal/placing vetoes).
  5. Camera-grouped CPU calibrator (`calibrate_fusion.py`) speed & OOF >= 85% balanced acc.
"""

from __future__ import annotations

import json
import random
import tempfile
import time
from pathlib import Path

from active_learning import ActiveLearningRecorder, CameraQualityMonitor
from calibrate_fusion import calibrate_records
from decision_engine import (
    TemperatureScaler,
    TemporalVoteTrack,
    ZoneMaskManager,
    fit_temperature,
)
from fusion_engine import (
    FEATURE_NAMES,
    FusionScorer,
    KP_L_ELBOW,
    KP_L_HIP,
    KP_L_SHOULDER,
    KP_L_WRIST,
    KP_NOSE,
    KP_R_ELBOW,
    KP_R_HIP,
    KP_R_SHOULDER,
    KP_R_WRIST,
    TrackSignalState,
    judge_pose_scale_invariant,
)
from garment_parser import Stage2ItemState, parse_garment_zones
from pipeline_utils import (
    AsyncTaskWorker,
    LatestFrameQueue,
    LightweightBoxPropagator,
    merge_tta_boxes,
    nms_boxes,
)


def _blank_kps():
    return [[0.0, 0.0] for _ in range(17)], [0.0 for _ in range(17)]


def _scaled_tuck_pose(scale: float):
    """Build a person box and tucked-arm pose scaled by `scale` (1.0 = close-up, 0.22 = distant CCTV)."""
    bw = int(round(160 * scale))
    bh = int(round(360 * scale))
    bbox = (0, 0, bw, bh)
    kps, confs = _blank_kps()
    pts = {
        KP_NOSE: (0.50 * bw, 0.14 * bh, 0.85),
        KP_L_SHOULDER: (0.36 * bw, 0.28 * bh, 0.85),
        KP_R_SHOULDER: (0.64 * bw, 0.28 * bh, 0.85),
        KP_L_HIP: (0.40 * bw, 0.58 * bh, 0.80),
        KP_R_HIP: (0.60 * bw, 0.58 * bh, 0.80),
        # Left arm bent inward into pocket/jacket band (dx ~ 0.08, elbow at 0.25 -> medial diff = 0.17*bw)
        KP_L_ELBOW: (0.25 * bw, 0.44 * bh, 0.78),
        KP_L_WRIST: (0.42 * bw, 0.48 * bh, 0.82),
        KP_R_ELBOW: (0.72 * bw, 0.44 * bh, 0.75),
        KP_R_WRIST: (0.70 * bw, 0.56 * bh, 0.75),
    }
    for idx, (x, y, c) in pts.items():
        kps[idx] = [x, y]
        confs[idx] = c
    return kps, confs, bbox


def test_scale_invariant_pose():
    # Close-up (160x360) and distant CCTV (35x79) must BOTH return conceal
    for sc in (1.0, 0.5, 0.22):
        kps, confs, bbox = _scaled_tuck_pose(sc)
        res = judge_pose_scale_invariant(kps, confs, bbox)
        assert res["verdict"] == "conceal", f"scale={sc} failed: {res}"
        assert res["conceal_strength"] >= 0.55, f"scale={sc} weak: {res}"


def test_handface_and_nobody_vetoes():
    kps, confs, bbox = _scaled_tuck_pose(0.8)
    bw, bh = bbox[2], bbox[3]
    # Move left wrist to nose/ear -> phone/scratching veto
    kps[KP_L_WRIST] = [0.49 * bw, 0.16 * bh]
    confs[KP_L_WRIST] = 0.85
    res = judge_pose_scale_invariant(kps, confs, bbox)
    assert res["verdict"] == "handface", f"expected handface, got {res}"

    # Portrait with nose only, no hips -> nobody veto
    kps2, confs2 = _blank_kps()
    kps2[KP_NOSE] = [80.0, 50.0]
    confs2[KP_NOSE] = 0.90
    res2 = judge_pose_scale_invariant(kps2, confs2, (0, 0, 160, 180))
    assert res2["verdict"] == "nobody", f"expected nobody, got {res2}"


def test_reach_to_tuck_trajectory():
    st = TrackSignalState()
    t = 10.0
    # 3 frames reaching arm toward shelf (dx = 0.52)
    for _ in range(3):
        st.update_pose(t, {"conceal_strength": 0.0, "reach_strength": 0.75, "min_wrist_dx": 0.52, "torso_lean": 0.3})
        t += 0.25
    # 3 frames retracting into pocket (dx = 0.10, conceal = 0.80)
    for _ in range(3):
        st.update_pose(t, {"conceal_strength": 0.80, "reach_strength": 0.0, "min_wrist_dx": 0.10, "torso_lean": 0.4})
        t += 0.25
    feats = st.extract_features(t)
    assert feats["pose_reach_to_tuck"] >= 0.55, f"weak reach_to_tuck: {feats}"
    assert feats["pose_retract_speed"] > 0.20, f"missing retract speed: {feats}"
    assert feats["pose_pocket_dwell"] >= 0.50, f"missing pocket dwell: {feats}"

    # Static standing track should stay near 0
    st_norm = TrackSignalState()
    t2 = 10.0
    for _ in range(6):
        st_norm.update_pose(t2, {"conceal_strength": 0.0, "reach_strength": 0.0, "min_wrist_dx": 0.30, "torso_lean": 0.0})
        t2 += 0.25
    f_norm = st_norm.extract_features(t2)
    assert f_norm["pose_reach_to_tuck"] == 0.0
    assert f_norm["pose_conceal_ratio"] == 0.0


def test_bidirectional_fusion():
    scorer = FusionScorer(weights_path=Path("_nonexistent_fusion_weights.json"))

    # Case 1: Distant CCTV rescue (YOLO moderate 0.46 + Reach-to-Tuck + Temporal confirms shoplifting 0.76)
    f_rescue = {k: 0.0 for k in FEATURE_NAMES}
    f_rescue.update(
        {
            "yolo_shop_peak": 0.46,
            "yolo_shop_ema": 0.38,
            "yolo_shop_ratio": 0.50,
            "yolo_margin": 0.46,
            "pose_conceal_ratio": 0.40,
            "pose_reach_to_tuck": 0.62,
            "temp_shop_prob": 0.76,
            "temp_normal_prob": 0.18,
            "temp_placing_prob": 0.06,
            "temp_available": 1.0,
        }
    )
    assert not scorer.should_run_temporal(f_rescue, tube_len=8, since_last_temp=0.8)
    assert scorer.should_run_temporal(f_rescue, tube_len=8, since_last_temp=1.3)
    r1 = scorer.score(f_rescue, sensitivity=0.65)
    assert r1["confirmed"], f"distant CCTV rescue should confirm: {r1}"

    # Case 2: False-positive veto (YOLO misfired 0.64, temporal strongly says normal 0.88)
    f_fp = {k: 0.0 for k in FEATURE_NAMES}
    f_fp.update(
        {
            "yolo_shop_peak": 0.64,
            "yolo_shop_ema": 0.50,
            "yolo_shop_ratio": 0.60,
            "yolo_margin": 0.50,
            "pose_conceal_ratio": 0.50,
            "pose_reach_to_tuck": 0.15,
            "temp_shop_prob": 0.08,
            "temp_normal_prob": 0.88,
            "temp_placing_prob": 0.04,
            "temp_available": 1.0,
        }
    )
    r2 = scorer.score(f_fp, sensitivity=0.65)
    assert not r2["confirmed"] and r2["veto"] == "temporal_normal", f"expected normal veto: {r2}"

    # Case 3: Placing (see-and-let) veto
    f_place = dict(f_rescue)
    f_place.update({"temp_shop_prob": 0.25, "temp_normal_prob": 0.13, "temp_placing_prob": 0.62})
    r3 = scorer.score(f_place, sensitivity=0.65)
    assert not r3["confirmed"] and r3["veto"] == "temporal_placing", f"expected placing veto: {r3}"


def test_cpu_calibrator_speed_and_accuracy():
    rng = random.Random(123)
    records = []
    for cam in range(20):
        for clip_i in range(10):
            is_shop = clip_i < 3  # 30% shoplifting, 70% normal (imbalanced like CCTV)
            feats = {k: 0.0 for k in FEATURE_NAMES}
            if is_shop:
                feats["yolo_shop_peak"] = min(1.0, max(0.0, rng.gauss(0.62, 0.18)))
                feats["yolo_shop_ema"] = feats["yolo_shop_peak"] * rng.uniform(0.6, 0.9)
                feats["yolo_shop_ratio"] = rng.uniform(0.3, 0.85)
                feats["yolo_susp_ema"] = rng.uniform(0.15, 0.55)
                feats["yolo_margin"] = feats["yolo_shop_peak"] * 0.8
                feats["pose_conceal_ratio"] = rng.uniform(0.2, 0.8)
                feats["pose_reach_to_tuck"] = rng.uniform(0.35, 0.9)
                feats["pose_retract_speed"] = rng.uniform(0.2, 0.8)
                feats["pose_pocket_dwell"] = rng.uniform(0.25, 0.85)
                feats["temp_shop_prob"] = min(1.0, max(0.0, rng.gauss(0.68, 0.18)))
                feats["temp_normal_prob"] = max(0.0, 1.0 - feats["temp_shop_prob"] - 0.05)
                feats["temp_placing_prob"] = 0.05
                feats["temp_available"] = 1.0
            else:
                feats["yolo_shop_peak"] = min(1.0, max(0.0, rng.gauss(0.25, 0.20)))
                feats["yolo_shop_ema"] = feats["yolo_shop_peak"] * rng.uniform(0.3, 0.7)
                feats["yolo_shop_ratio"] = rng.uniform(0.0, 0.35)
                feats["yolo_susp_ema"] = rng.uniform(0.0, 0.35)
                feats["yolo_margin"] = feats["yolo_shop_peak"] * 0.4
                feats["pose_conceal_ratio"] = rng.uniform(0.0, 0.35)
                feats["pose_reach_to_tuck"] = rng.uniform(0.0, 0.28)
                feats["pose_retract_speed"] = rng.uniform(0.0, 0.25)
                feats["pose_pocket_dwell"] = rng.uniform(0.0, 0.2)
                feats["temp_shop_prob"] = min(1.0, max(0.0, rng.gauss(0.18, 0.15)))
                feats["temp_normal_prob"] = max(0.0, 1.0 - feats["temp_shop_prob"] - 0.10)
                feats["temp_placing_prob"] = 0.10
                feats["temp_available"] = 1.0
            records.append(
                {
                    "dosya": f"Cam{cam:02d}_x264_{clip_i}.mp4",
                    "etiket": "shoplifting" if is_shop else "normal",
                    "kaynak": "sim_cctv",
                    "ozellikler": feats,
                }
            )

    t0 = time.perf_counter()
    cal = calibrate_records(records, folds=5)
    elapsed = time.perf_counter() - t0
    oof = cal["oof_metrics"]
    assert elapsed < 3.0, f"calibrator too slow: {elapsed:.2f}s"
    assert oof["balanced_accuracy"] >= 0.90, f"low calibrated balanced acc: {oof}"

    with tempfile.TemporaryDirectory() as td:
        wp = Path(td) / "fusion_weights.json"
        wp.write_text(json.dumps(cal), encoding="utf-8")
        loaded = FusionScorer(weights_path=wp)
        assert loaded.calibrated
        assert abs(loaded.threshold - cal["threshold"]) < 1e-6
    print(f"CALIBRATOR_TEST_OK: {elapsed*1000:.0f} ms | OOF={oof}")


def test_latest_frame_queue_drops_old():
    q: LatestFrameQueue[int] = LatestFrameQueue()
    for i in range(1, 6):
        q.put_latest(i)
    got = q.get_latest(timeout=0.05)
    assert got == 5, f"expected latest=5, got {got}"
    assert q.dropped == 4, f"expected 4 dropped frames, got {q.dropped}"
    assert q.get_latest(timeout=0.01) is None
    q.close()


def test_async_io_worker():
    done = []
    worker = AsyncTaskWorker(maxsize=8)
    worker.start()
    worker.submit(lambda v: done.append(v), 42)
    deadline = time.time() + 1.5
    while not done and time.time() < deadline:
        time.sleep(0.01)
    worker.stop()
    assert done == [42], f"async worker failed: {done}"


def test_detect_plus_track_propagator():
    prop = LightweightBoxPropagator(max_extrapolate_sec=0.6)
    prop.update([{"track_id": 7, "bbox": (100, 100, 160, 260), "label": "Normal", "color": (0, 255, 0), "confirmed": False}], now=1.0)
    prop.update([{"track_id": 7, "bbox": (120, 100, 180, 260), "label": "Normal", "color": (0, 255, 0), "confirmed": False}], now=1.2)
    carried = prop.propagate(now=1.3, frame_w=640, frame_h=480)
    assert len(carried) == 1
    bx1, _, bx2, _ = carried[0]["bbox"]
    assert bx1 > 120 and bx2 > 180, f"expected forward motion carry-over, got {carried[0]['bbox']}"
    # Expired beyond max_extrapolate_sec -> drops cleanly
    assert prop.propagate(now=2.5, frame_w=640, frame_h=480) == []


def test_nms_and_flip_tta():
    # Class-agnostic NMS removes overlapping normal(0) & shoplifting(2) on same person
    boxes = [(100.0, 50.0, 200.0, 300.0), (104.0, 52.0, 198.0, 298.0), (400.0, 60.0, 480.0, 280.0)]
    confs = [0.78, 0.55, 0.70]
    clss = [2, 0, 0]
    kept = nms_boxes(boxes, confs, clss, iou_thr=0.50, agnostic=True)
    assert kept == [0, 2], f"agnostic NMS failed: {kept}"

    # Horizontal-flip TTA (width=640):
    # True person at [100..200] mirrors to [440..540] in flipped frame -> matched & stabilized!
    # Phantom single-view FP at [260..320] has no flip match -> penalized!
    orig = [((100.0, 50.0, 200.0, 300.0), 0.72, 2), ((260.0, 80.0, 320.0, 220.0), 0.52, 2)]
    flip = [((442.0, 50.0, 542.0, 300.0), 0.76, 2)]
    fused = merge_tta_boxes(orig, flip, frame_width=640, iou_match=0.50, nms_iou=0.50, unmatched_penalty=0.80)
    assert len(fused) == 2
    assert fused[0][1] > 0.73, f"matched TTA box should average ~0.74: {fused}"
    assert abs(fused[1][1] - 0.52 * 0.80) < 1e-4, f"unmatched FP should be penalized: {fused}"


def test_garment_parsing_and_stage2_has_item():
    import numpy as np

    kps_l, confs_l, bbox = _scaled_tuck_pose(1.0)
    kps = np.asarray(kps_l, dtype=np.float32)
    confs = np.asarray(confs_l, dtype=np.float32)
    mask = np.ones((360, 160), dtype=np.uint8)
    g = parse_garment_zones((360, 160), bbox, mask, kps, confs, bag_boxes=[(5, 160, 75, 280)])
    assert g["hand_coat_overlap"] > 0.30, f"expected coat overlap: {g}"
    assert g["max_garment_overlap"] > 0.30

    # Stage-2 has_item: wrist intersecting a detected bottle sets has_item=True,
    # then entering coat pocket while item disappears triggers item_concealed_event=True!
    st2 = Stage2ItemState()
    wx, wy = int(kps[KP_L_WRIST][0]), int(kps[KP_L_WRIST][1])
    bottle_box = (wx - 10, wy - 10, wx + 10, wy + 10)
    r1 = st2.update(1.0, bbox, kps, confs, [(bottle_box, 0.72, 39)], g)
    assert r1["has_item"] is True and r1["item_source"] == "coco_object"
    # Next frame: bottle vanished from hand while hand is inside coat/bag mask
    r2 = st2.update(1.5, bbox, kps, confs, [], g, item_disappeared_score=0.55)
    assert r2["item_concealed_event"] is True, f"expected 3-stage conceal event: {r2}"


def test_decision_engine_smoothing_occlusion_zones_and_temp_scaling():
    # Temperature scaling reduces NLL / ECE on overconfident probabilities
    ys = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0]
    overconf = [0.99, 0.98, 0.97, 0.05, 0.99, 0.01, 0.02, 0.95, 0.01, 0.03, 0.96, 0.04, 0.92, 0.08, 0.97, 0.02]
    tinfo = fit_temperature(ys, overconf)
    assert tinfo["temperature"] > 1.0 and tinfo["nll_after"] <= tinfo["nll_before"], f"temp scaling failed: {tinfo}"
    sc = TemperatureScaler(tinfo["temperature"])
    assert 0.5 < sc.calibrate(0.99) < 0.99

    # Temporal smoothing blocks isolated single-frame spike
    vt = TemporalVoteTrack()
    p1, ok1, _ = vt.push_score(1.0, 0.92, threshold=0.80, min_votes=4)
    assert not ok1, "single-frame spike must not confirm"
    for dt in (1.2, 1.4, 1.6):
        p_s, ok_s, _ = vt.push_score(dt, 0.91, threshold=0.80, min_votes=4)
    assert ok_s and p_s >= 0.88, f"sustained 4 votes should confirm: {p_s}"

    # Occlusion guard marks track occluded when overlapped + keypoints lost
    import numpy as np
    vt.check_occlusion((100, 100, 200, 300), [(100, 100, 200, 300)], 0, np.zeros((17, 2)), np.ones(17))
    occ = vt.check_occlusion(
        (110, 120, 160, 220),
        [(110, 120, 160, 220), (105, 115, 175, 240)],
        0,
        np.zeros((17, 2)),
        np.zeros(17),
    )
    assert occ is True

    # Zone masking skips excluded cashier polygon
    with tempfile.TemporaryDirectory() as td:
        zm = ZoneMaskManager(path=Path(td) / "zones.json")
        zm.set_zone("Cam1", "exclude", [[[0.0, 0.0], [0.4, 0.0], [0.4, 1.0], [0.0, 1.0]]])
        assert zm.classify_person("Cam1", 1000, 1000, (50, 200, 250, 700)) == "excluded"
        assert zm.classify_person("Cam1", 1000, 1000, (600, 200, 800, 700)) == "active"

        # Active learning captures uncertain [0.65, 0.85] sample only
        al = ActiveLearningRecorder(Path(td))
        assert not al.should_capture("Cam1", 0.40, 10.0)
        assert not al.should_capture("Cam1", 0.95, 10.0)
        assert al.should_capture("Cam1", 0.74, 10.0)


def main() -> None:
    test_scale_invariant_pose()
    test_handface_and_nobody_vetoes()
    test_reach_to_tuck_trajectory()
    test_bidirectional_fusion()
    test_latest_frame_queue_drops_old()
    test_async_io_worker()
    test_detect_plus_track_propagator()
    test_nms_and_flip_tta()
    test_garment_parsing_and_stage2_has_item()
    test_decision_engine_smoothing_occlusion_zones_and_temp_scaling()
    test_cpu_calibrator_speed_and_accuracy()
    print("ALL_ACCURACY_PIPELINE_TESTS_PASSED")


if __name__ == "__main__":
    main()
