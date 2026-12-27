"""Unit & integration tests for all 6 multi-thief / organized retail theft features (multi_thief.py + detector.py)."""

from __future__ import annotations

import types
import numpy as np

from multi_thief import (
    ActiveThiefTracker,
    CrossCameraTracker,
    FramePersonSnapshot,
    ShelfSweepTracker,
    TeamBehaviorDetector,
    blur_multi_heads,
    draw_multi_focus_hud,
)


def _make_kps(lw=(0, 0), rw=(0, 0), conf=0.9):
    kps = np.zeros((17, 2), dtype=np.float32)
    confs = np.zeros((17,), dtype=np.float32)
    if lw != (0, 0):
        kps[9] = lw
        confs[9] = conf
    if rw != (0, 0):
        kps[10] = rw
        confs[10] = conf
    return kps, confs


def test_1_parallel_multi_thief_tracker_and_merge_window() -> None:
    from body_intake_rule import INSERT_MERGE_SEC
    from detector import ShopliftingDetector

    tr = ActiveThiefTracker(window_sec=25.0)
    r1 = tr.decorate_reason("Kamera 1", 3, "alarm", "Urun bedene alindi.", 100.0)
    assert "[AYNI ANDA" not in r1
    r2 = tr.decorate_reason("Kamera 1", 7, "alarm", "Urun bedene alindi.", 104.0)
    assert "[AYNI ANDA 2 SUPHELI: ID:3, ID:7]" in r2
    assert tr.active_ids("Kamera 1", 105.0) == [3, 7]
    # Window expiry
    assert tr.active_ids("Kamera 1", 135.0) == []

    # Different person (ID:7) on same camera must NOT be swallowed by Thief #1 (ID:3)'s camera window
    from alert_decision import ActWatch
    det = types.SimpleNamespace(
        _active_camera_name="Kamera 1",
        _camera_alert_times={"Kamera 1": (100.0, 100.0)},
        _camera_last_alert_tid={"Kamera 1": 3},
    )
    st_thief2 = types.SimpleNamespace(track_id=7, first_seen=90.0, acts=ActWatch())
    assert ShopliftingDetector._merge_window(det, st_thief2, False) == INSERT_MERGE_SEC
    st_same = types.SimpleNamespace(track_id=3, first_seen=90.0, acts=ActWatch())
    assert ShopliftingDetector._merge_window(det, st_same, False) is None
    print("OK test_1_parallel_multi_thief_tracker_and_merge_window")


def test_2_team_handoff_and_dual_head_kvkk_blur() -> None:
    det = TeamBehaviorDetector(cooldown_sec=12.0)
    frame = np.full((720, 1280, 3), 110, dtype=np.uint8)
    # Put bright faces at top of both persons to verify BOTH heads are locally blurred
    frame[100:180, 220:320] = 250
    frame[100:180, 360:460] = 250

    fired = []
    for step in range(6):
        t = 10.0 + step * 0.5
        # Person A reached shelf at t=9.5, brings right wrist close to Person B's left wrist / bag
        kps_a, cf_a = _make_kps(rw=(365, 290))
        kps_b, cf_b = _make_kps(lw=(372, 292))
        p_a = FramePersonSnapshot(
            tid=1, bbox=(200, 100, 340, 480), kps=kps_a, confs=cf_a, bag_box=None,
            shelf_reach_ts=9.5, near_shelf=True, in_cashier=False, on_phone=False,
            own_ok=True, inserted=False, bag_now=False, s_score=0.2, covered=0.0, shelf_reach_conceal=False,
        )
        p_b = FramePersonSnapshot(
            tid=2, bbox=(345, 100, 485, 480), kps=kps_b, confs=cf_b, bag_box=(360, 260, 440, 360),
            shelf_reach_ts=-1e9, near_shelf=True, in_cashier=False, on_phone=False,
            own_ok=True, inserted=False, bag_now=True, s_score=0.2, covered=0.0, shelf_reach_conceal=False,
        )
        fired.extend(det.update("Reyon 1", [p_a, p_b], t, frame, (720, 1280)))

    assert any(ev.kind == "team_handoff" and ev.tids == (1, 2) for ev in fired), f"Expected handoff, got {fired}"
    ev = next(e for e in fired if e.kind == "team_handoff")
    assert len(ev.frames) >= 4
    # Verify KVKK dual-head blur actually blurs BOTH persons' head areas
    sample_crop = np.full((300, 300, 3), 100, dtype=np.uint8)
    sample_crop[10:60, 20:80] = 250
    sample_crop[10:60, 200:260] = 250
    blurred = blur_multi_heads(sample_crop, [(0.0, 0.0, 0.45, 1.0), (0.55, 0.0, 1.0, 1.0)])
    assert not np.array_equal(blurred[10:60, 20:80], sample_crop[10:60, 20:80])
    assert not np.array_equal(blurred[10:60, 200:260], sample_crop[10:60, 200:260])
    print("OK test_2_team_handoff_and_dual_head_kvkk_blur")


def test_3_team_shielding_detector() -> None:
    det = TeamBehaviorDetector(cooldown_sec=12.0)
    frame = np.full((720, 1280, 3), 100, dtype=np.uint8)
    fired = []
    for step in range(8):
        t = 20.0 + step * 0.45
        # Two heavily overlapping shoppers (>40% overlap) near shelf for >1.5s while one hides item
        p_a = FramePersonSnapshot(
            tid=4, bbox=(300, 120, 440, 500), kps=None, confs=None, bag_box=None,
            shelf_reach_ts=19.0, near_shelf=True, in_cashier=False, on_phone=False,
            own_ok=True, inserted=(step >= 4), bag_now=False, s_score=0.45, covered=0.5, shelf_reach_conceal=(step >= 4),
        )
        p_b = FramePersonSnapshot(
            tid=5, bbox=(340, 130, 480, 510), kps=None, confs=None, bag_box=None,
            shelf_reach_ts=-1e9, near_shelf=True, in_cashier=False, on_phone=False,
            own_ok=True, inserted=False, bag_now=False, s_score=0.1, covered=0.5, shelf_reach_conceal=False,
        )
        fired.extend(det.update("Reyon 2", [p_a, p_b], t, frame, (720, 1280)))
    assert any(ev.kind == "team_shielding" and ev.tids == (4, 5) for ev in fired), f"Expected shielding, got {fired}"
    print("OK test_3_team_shielding_detector")


def test_4_bulk_shelf_sweep_tracker() -> None:
    tr = ShelfSweepTracker(window_sec=8.0, min_cycle_gap_sec=0.70, required_cycles=3, cooldown_sec=20.0)
    ev = None
    # 3 rapid reach -> bag cycles over ~3.6 seconds
    for base in (10.0, 11.2, 12.4):
        assert tr.update("Reyon 1", 9, base, shelf_reach_active=True, conceal_touch=False, eligible=True) is None
        res = tr.update("Reyon 1", 9, base + 0.4, shelf_reach_active=False, conceal_touch=True, eligible=True)
        if res is not None:
            ev = res
    assert ev is not None and ev.track_id == 9 and ev.cycles == 3
    # Cooldown prevents immediate re-fire
    for base in (14.0, 15.0, 16.0):
        tr.update("Reyon 1", 9, base, shelf_reach_active=True, conceal_touch=False, eligible=True)
        assert tr.update("Reyon 1", 9, base + 0.3, shelf_reach_active=False, conceal_touch=True, eligible=True) is None
    print("OK test_4_bulk_shelf_sweep_tracker")


def test_5_cross_camera_kvkk_clothing_reid() -> None:
    cc = CrossCameraTracker(ttl_sec=90.0, sim_threshold=0.88, required_hits=2)
    jacket_hist = np.zeros(24, dtype=np.float32)
    jacket_hist[3] = 0.8
    jacket_hist[11] = 0.6
    other_hist = np.zeros(24, dtype=np.float32)
    other_hist[18] = 1.0

    cc.register_suspect("Reyon 1", 12, jacket_hist, 100.0)
    # Same camera never matches as cross-camera
    assert cc.match_on_camera("Reyon 1", 12, jacket_hist, 102.0) is None
    # Unrelated clothing on Camera 2 never matches
    assert cc.match_on_camera("Cikis", 44, other_hist, 110.0) is None
    # Matching clothing on Camera 2 requires 2 frames (anti-flicker)
    assert cc.match_on_camera("Cikis", 55, jacket_hist, 115.0) is None
    m = cc.match_on_camera("Cikis", 55, jacket_hist, 116.0)
    assert m is not None and m.source_camera == "Reyon 1" and m.target_camera == "Cikis" and m.similarity >= 0.99
    # Does not spam duplicate for same track
    assert cc.match_on_camera("Cikis", 55, jacket_hist, 117.0) is None
    # Shopper who paid at cashier is cleared
    assert cc.match_on_camera("Kasa", 77, jacket_hist, 120.0, in_cashier=True) is None
    assert cc.match_on_camera("Kasa", 77, jacket_hist, 121.0, in_cashier=False) is None
    print("OK test_5_cross_camera_kvkk_clothing_reid")


def test_6_multi_focus_hud_rendering() -> None:
    canvas = np.zeros((540, 960, 3), dtype=np.uint8)
    draw_multi_focus_hud(canvas, [(3, (100, 100, 240, 420), "ODAK"), (7, (520, 120, 660, 440), "ODAK")], simultaneous_ids=[3, 7])
    # Both person corners and top-right multi-suspect banner were drawn
    assert canvas[100:130, 100:130].sum() > 0
    assert canvas[120:150, 520:550].sum() > 0
    assert canvas[12:45, 650:950].sum() > 0
    print("OK test_6_multi_focus_hud_rendering")


if __name__ == "__main__":
    test_1_parallel_multi_thief_tracker_and_merge_window()
    test_2_team_handoff_and_dual_head_kvkk_blur()
    test_3_team_shielding_detector()
    test_4_bulk_shelf_sweep_tracker()
    test_5_cross_camera_kvkk_clothing_reid()
    test_6_multi_focus_hud_rendering()
    print("ALL_MULTI_THIEF_TESTS_PASSED")
