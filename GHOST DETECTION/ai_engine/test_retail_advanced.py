"""Unit tests for `retail_advanced.py` + close-up EL/CEP ZOOM trajectory rendering."""

from __future__ import annotations

import numpy as np
import cv2

from detection_boosters import ShopliftingRiskAggregator
from retail_advanced import (
    CameraAngleShiftGuard,
    GrabAndRunDetector,
    KP_L_EAR,
    KP_L_WRIST,
    KP_NOSE,
    KP_R_EAR,
    KP_R_WRIST,
    OpenBagDropDetector,
    PackageTamperAndConsumptionDetector,
)
from vlm_verifier import _compose_vlm_frame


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


def _make_ceiling_frame() -> np.ndarray:
    img = np.full((180, 320, 3), 130, dtype=np.uint8)
    # Completely different diagonal geometry (tilted camera looking at ceiling/pipes)
    cv2.line(img, (0, 170), (319, 10), (245, 245, 245), 7)
    cv2.line(img, (20, 179), (280, 0), (40, 40, 40), 5)
    cv2.circle(img, (240, 130), 34, (235, 235, 235), 4)
    return img


def test_camera_angle_shift_illumination_invariant_and_detects_nudge() -> None:
    guard = CameraAngleShiftGuard(corr_threshold=0.34, sustain_sec=8.0, check_interval_sec=1.5)
    aisle = _make_aisle_frame(1.0)
    aisle_dim = _make_aisle_frame(0.55)
    ceiling = _make_ceiling_frame()

    # Build 3-frame static aisle reference
    for t in (0.0, 2.0, 4.0):
        assert guard.update("Kam1", aisle, t, person_count=0) is None
    assert guard.view_is_back("Kam1") is True

    # Dimmed store lighting (same aisle structure) -> MUST NOT trigger!
    for t in (6.0, 9.0, 12.0, 15.0, 18.0):
        assert guard.update("Kam1", aisle_dim, t, person_count=0) is None

    # Crowd temporarily blocking view (person_count >= 3) -> MUST NOT trigger!
    for t in (20.0, 23.0, 26.0, 29.0, 32.0):
        assert guard.update("Kam1", ceiling, t, person_count=4) is None

    # Physical camera redirection with empty/normal scene sustained >= 8s -> MUST trigger!
    fired = None
    for t in (40.0, 42.0, 44.0, 46.0, 48.5, 50.5):
        ev = guard.update("Kam1", ceiling, t, person_count=0)
        if ev is not None:
            fired = ev
            break
    assert fired is not None
    assert fired["kind"] == "angle_shifted"
    assert guard.view_is_back("Kam1") is False

    # Restoring original camera view clears told flag
    assert guard.update("Kam1", aisle, 55.0, person_count=0) is None
    assert guard.view_is_back("Kam1") is True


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


def run_all() -> None:
    tests = [
        test_open_bag_drop_fires_and_respects_vetoes,
        test_consumption_and_phone_ear_veto,
        test_package_ripping_oscillation_and_static_veto,
        test_grab_and_run_sprint_and_vetoes,
        test_camera_angle_shift_illumination_invariant_and_detects_nudge,
        test_vlm_closeup_zoom_renders_sharpened_panel_and_remapped_trajectory,
        test_risk_aggregator_accepts_advanced_cues,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} RETAIL ADVANCED TESTS PASSED!")


if __name__ == "__main__":
    run_all()
