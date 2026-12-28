"""Unit tests for Distant / Overhead Ceiling CCTV Upgrades (#1, #2, #3, #5, #6)."""

from __future__ import annotations

import os
import sys
import unittest
from collections import deque
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from distant_cctv import (
    MainStreamHDGrabber,
    MotionAdaptiveZoomer,
    OverheadBehaviorMonitor,
    ShelfDeltaDetector,
    build_distant_context_crop,
    find_distant_track_bridge,
    infer_rtsp_mainstream_url,
    should_trigger_departure_check,
)
from vlm_verifier import (
    _compose_vlm_frame,
    _draw_trajectory_overlay,
    _enhance_distant_crop,
    _sample_chronological,
    _sharpness_score,
    _upscale_detail_sr_2x,
)
from zone_zoom import AUTO_DISTANT_TILES, has_distant_people


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def __len__(self) -> int:
        return len(self._arr)


class _FakeBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor(conf)
        self.cls = _FakeTensor(cls)

    def __len__(self) -> int:
        return len(self.xyxy)


class DistantCCTVUpgradesTests(unittest.TestCase):
    def test_upgrade1_motion_adaptive_zoom_targets_missed_distant_mover(self) -> None:
        zoomer = MotionAdaptiveZoomer(max_crops=2)
        bg = np.full((720, 1280, 3), 90, dtype=np.uint8)
        empty_res = SimpleNamespace(boxes=None, keypoints=None)

        # Warm up background for 3 frames
        for _ in range(3):
            self.assertEqual(zoomer.propose_crops("Cam1", bg, empty_res, (360, 640)), [])

        # Inject a tiny distant shopper (45x90 px) in the upper-right aisle
        moved = bg.copy()
        cv2.rectangle(moved, (920, 140), (965, 230), (220, 220, 220), -1)
        crops = zoomer.propose_crops("Cam1", moved, empty_res, (360, 640))
        self.assertGreaterEqual(len(crops), 1)
        x1, y1, x2, y2 = crops[0]
        # Normalized center of mover is (942/1280=0.736, 185/720=0.257)
        self.assertLessEqual(x1, 0.736)
        self.assertGreaterEqual(x2, 0.736)
        self.assertLessEqual(y1, 0.257)
        self.assertGreaterEqual(y2, 0.257)
        # Tight HD crop area must be smaller than a half-frame
        self.assertLess((x2 - x1) * (y2 - y1), 0.35)

        # Scene cut (bright white flash) must reset cleanly instead of proposing garbage crops
        flash = np.full((720, 1280, 3), 240, dtype=np.uint8)
        self.assertEqual(zoomer.propose_crops("Cam1", flash, empty_res, (360, 640)), [])

    def test_upgrade1_has_distant_people_even_with_foreground_shopper(self) -> None:
        self.assertEqual(len(AUTO_DISTANT_TILES), 4)
        # One huge foreground person (65% height) + one tiny background shopper (14% height)
        boxes = _FakeBoxes(
            xyxy=np.array([[20, 40, 180, 274], [480, 50, 515, 100]], dtype=np.float32),
            conf=np.array([0.9, 0.6], dtype=np.float32),
            cls=np.array([0, 0], dtype=np.float32),
        )
        res = SimpleNamespace(boxes=boxes, keypoints=None)
        self.assertTrue(has_distant_people(res, (360, 640)))

        # Only huge foreground shoppers -> False
        boxes_big = _FakeBoxes(
            xyxy=np.array([[20, 40, 180, 274]], dtype=np.float32),
            conf=np.array([0.9], dtype=np.float32),
            cls=np.array([0], dtype=np.float32),
        )
        self.assertFalse(has_distant_people(SimpleNamespace(boxes=boxes_big, keypoints=None), (360, 640)))

    def test_upgrade2_overhead_behavior_triggers_on_dwell_plus_torso_tuck_only(self) -> None:
        mon = OverheadBehaviorMonitor(cooldown_sec=10.0)
        work_shape = (360, 640)
        work_bbox = (300, 80, 336, 152)  # 72/360 = 20% height (distant ceiling shopper)
        hi_bbox = (600, 160, 672, 304)

        # 1) Normal calm standing with no torso motion -> never triggers
        calm_frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
        triggered_calm = False
        for i in range(12):
            cue = mon.update(
                "Cam1", 1, 100.0 + i * 0.35, calm_frame, hi_bbox, work_bbox, work_shape, None, None, near_shelf=True
            )
            triggered_calm = triggered_calm or cue.triggered
        self.assertFalse(triggered_calm)

        # 2) Distant shopper pauses >= 1.8s at shelf with repeated internal torso/pocket tuck pixel bursts
        triggered_tuck = False
        for i in range(10):
            frm = np.full((720, 1280, 3), 75, dtype=np.uint8)
            if i in (4, 5, 6, 7):
                # Alternating dark/bright internal torso activity (tucking item into jacket/bag)
                val = 210 if (i % 2 == 0) else 35
                cv2.rectangle(frm, (612, 205), (660, 275), (val, val, val), -1)
            cue = mon.update(
                "Cam1", 2, 200.0 + i * 0.35, frm, hi_bbox, work_bbox, work_shape, None, None, near_shelf=True
            )
            if cue.triggered:
                triggered_tuck = True
                self.assertIn(cue.reason, ("overhead_dwell_torso_tuck", "overhead_shelf_hunch", "overhead_dwell_depart"))
        self.assertTrue(triggered_tuck)

        # 3) Cashier & phone users are always ignored
        cue_cashier = mon.update(
            "Cam1", 3, 300.0, calm_frame, hi_bbox, work_bbox, work_shape, None, None, in_cashier=True
        )
        self.assertFalse(cue_cashier.triggered)

    def test_upgrade3_dual_panel_and_clahe_distant_vlm(self) -> None:
        # Dim ceiling frame (luma ~35) with bright target marker area
        hi_frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
        cv2.rectangle(hi_frame, (500, 180), (550, 280), (65, 55, 50), -1)
        # Put high-contrast face pattern inside upper head band to verify KVKK blur
        hi_frame[182:205, 510:540:2] = 240

        ctx = build_distant_context_crop(hi_frame, (500, 180, 550, 280), blur_face=True, max_side=384)
        self.assertIsNotNone(ctx)
        self.assertLessEqual(max(ctx.shape[:2]), 384)

        small_person = hi_frame[170:290, 490:560].copy()  # 120x70 (< 200px tall)
        enh = _enhance_distant_crop(small_person)
        self.assertGreater(float(np.mean(enh)), float(np.mean(small_person)))

        composed = _compose_vlm_frame(
            small_person,
            idx=2,
            rel_sec=1.4,
            ctx_crop=ctx,
            distant_mode=True,
            blur_faces=True,
        )
        # Dual-panel must be noticeably wider than either single panel
        self.assertGreater(composed.shape[1], ctx.shape[1] + 40)

    def test_upgrade5_distant_track_bridge_velocity_and_hsv(self) -> None:
        # Simulate a tiny distant shopper (height=60px on 360px frame) moving right behind a shelf for 2.2s
        hist_blue = np.zeros(24, dtype=np.float32)
        hist_blue[5] = 0.8
        hist_blue[14] = 0.6
        hist_blue /= float(np.linalg.norm(hist_blue))

        hist_red = np.zeros(24, dtype=np.float32)
        hist_red[0] = 0.9
        hist_red[18] = 0.435
        hist_red /= float(np.linalg.norm(hist_red))

        # Walking right at ~60 px/s -> vanishes at x=200 (t=10.0), reappears at x=310 (t=12.2)
        old_path = deque([
            (9.0, (120 / 640.0, 90 / 360.0, 152 / 640.0, 150 / 360.0)),
            (10.0, (184 / 640.0, 90 / 360.0, 216 / 640.0, 150 / 360.0)),
        ])
        lost_blue = SimpleNamespace(
            last_seen=10.0,
            last_bbox=(184, 90, 216, 150),
            torso_hist=hist_blue,
            path=old_path,
        )
        lost_red = SimpleNamespace(
            last_seen=10.0,
            last_bbox=(270, 90, 302, 150),
            torso_hist=hist_red,
            path=deque(),
        )

        # New detection at x=294..326 (110px away from old x=184..216; old 1.75*60=105px threshold missed!)
        bridged = find_distant_track_bridge(
            bbox=(294, 90, 326, 150),
            frame_shape=(360, 640),
            now=12.2,
            new_hist=hist_blue,
            candidates=[(11, lost_blue), (12, lost_red)],
        )
        self.assertEqual(bridged, 11)

        # Different clothing color must NEVER bridge
        mismatch = find_distant_track_bridge(
            bbox=(294, 90, 326, 150),
            frame_shape=(360, 640),
            now=12.2,
            new_hist=np.eye(24, dtype=np.float32)[9],
            candidates=[(11, lost_blue), (12, lost_red)],
        )
        self.assertIsNone(mismatch)

    def test_upgrade6_sharpest_keyframe_selection_beats_blur(self) -> None:
        # Sharp checkerboard vs heavily blurred version
        sharp = np.zeros((160, 160, 3), dtype=np.uint8)
        for r in range(0, 160, 16):
            for c in range(0, 160, 16):
                if ((r // 16) + (c // 16)) % 2 == 0:
                    sharp[r : r + 16, c : c + 16] = 230
        blurred = cv2.GaussianBlur(sharp, (31, 31), 9.0)
        self.assertGreater(_sharpness_score(sharp), _sharpness_score(blurred) * 10.0)

        # Build 16-frame tube divided into 4 bins of 4 frames; put sharp frame at index 1, 6, 10, 14
        frames = []
        sharp_indices = {1, 6, 10, 14}
        for i in range(16):
            img = sharp.copy() if i in sharp_indices else blurred.copy()
            frames.append((float(i) * 0.25, img, None))

        picked = _sample_chronological(frames, max_frames=4, pick_sharpest=True)
        self.assertEqual(len(picked), 4)
        picked_ts = [p[0] for p in picked]
        # Strictly chronological AND picked every single sharp frame instead of blurred neighbors
        self.assertEqual(picked_ts, sorted(picked_ts))
        self.assertEqual(set(int(round(t / 0.25)) for t in picked_ts), sharp_indices)

    def test_upgrade4_shelf_delta_detects_missing_product_after_departure(self) -> None:
        sd = ShelfDeltaDetector()
        ws = (360, 640)
        # Clean aisle shelf with a bright product box at (240..280, 120..170) in 1280x720 raw coords
        clean = np.full((720, 1280, 3), 65, dtype=np.uint8)
        cv2.rectangle(clean, (240, 120), (295, 190), (225, 225, 225), -1)
        for _ in range(5):
            sd.update_background("Cam1", clean, [], ws)

        # Shopper stands at shelf (work coords ~100..160, 50..140) for 2.0s
        shopper_at_shelf = (100, 50, 160, 140)
        for step in range(6):
            g = sd.update_background("Cam1", clean, [shopper_at_shelf], ws)
            hit, _ = sd.check_shopper("Cam1", 7, 10.0 + step * 0.4, g, shopper_at_shelf, ws)
            self.assertFalse(hit)

        # Shopper departs far right AND the product box on the shelf is now GONE!
        taken = np.full((720, 1280, 3), 65, dtype=np.uint8)  # product box disappeared
        shopper_departed = (360, 50, 420, 140)
        g_after = sd.update_background("Cam1", taken, [shopper_departed], ws)
        hit, frac = sd.check_shopper("Cam1", 7, 13.0, g_after, shopper_departed, ws)
        self.assertTrue(hit)
        self.assertGreater(frac, 0.022)

    def test_super_upgrade_1_4_trajectory_overlay_and_detail_sr_2x(self) -> None:
        tiny = np.full((90, 54, 3), 42, dtype=np.uint8)
        cv2.rectangle(tiny, (12, 30), (42, 75), (85, 75, 70), -1)
        up = _upscale_detail_sr_2x(tiny, 144, 240)
        self.assertEqual(up.shape[:2], (240, 144))
        self.assertGreater(float(np.mean(up)), float(np.mean(tiny)))

        # Trajectory arrow drawn below head band must modify lower pixels and leave top head untouched
        trails = {"L": [(0.15, 0.38), (0.35, 0.48), (0.52, 0.62)]}
        over = _draw_trajectory_overlay(up, trails)
        self.assertTrue(np.array_equal(over[:60, :], up[:60, :]))  # KVKK blurred head band untouched
        self.assertGreater(int(np.count_nonzero(cv2.absdiff(over[65:, :], up[65:, :]))), 40)

    def test_super_upgrade_2_departure_check_and_3_rtsp_mainstream_inference(self) -> None:
        # Departure triggers when distant shopper who interacted with shelf nears frame border
        ok_dep = should_trigger_departure_check(
            bbox=(12, 90, 56, 175),
            frame_shape=(360, 640),
            now=16.0,
            first_seen=10.0,
            last_vlm_rescue_ts=12.0,
            had_shelf_interaction=True,
            departure_vlm_checked=False,
            vlm_tube_len=8,
            shelf_reach_ts=11.0,
        )
        self.assertTrue(ok_dep)
        # Never fires twice or without shelf interaction
        self.assertFalse(
            should_trigger_departure_check(
                bbox=(12, 90, 56, 175),
                frame_shape=(360, 640),
                now=16.0,
                first_seen=10.0,
                last_vlm_rescue_ts=12.0,
                had_shelf_interaction=False,
                departure_vlm_checked=False,
                vlm_tube_len=8,
                shelf_reach_ts=-1e9,
            )
        )

        # Dual RTSP Main-Stream URL inference across major NVR brands
        self.assertEqual(
            infer_rtsp_mainstream_url("rtsp://admin:123@192.168.1.10:554/Streaming/Channels/102"),
            "rtsp://admin:123@192.168.1.10:554/Streaming/Channels/101",
        )
        self.assertEqual(
            infer_rtsp_mainstream_url("rtsp://admin:123@192.168.1.11:554/cam/realmonitor?channel=2&subtype=1"),
            "rtsp://admin:123@192.168.1.11:554/cam/realmonitor?channel=2&subtype=0",
        )
        self.assertEqual(
            infer_rtsp_mainstream_url("rtsp://user:pw@192.168.1.12:554/stream2"),
            "rtsp://user:pw@192.168.1.12:554/stream1",
        )
        self.assertEqual(
            infer_rtsp_mainstream_url("rtsp://admin:pw@192.168.1.13:554/media/video2"),
            "rtsp://admin:pw@192.168.1.13:554/media/video1",
        )
        self.assertEqual(
            infer_rtsp_mainstream_url("rtsp://admin:pw@192.168.1.14:554/user=admin&channel=1&stream=1.sdp"),
            "rtsp://admin:pw@192.168.1.14:554/user=admin&channel=1&stream=0.sdp",
        )
        self.assertIsNone(infer_rtsp_mainstream_url("0"))

    def test_pilot_multi_angle_body_geometry_and_4tile_deep_aisle(self) -> None:
        from body_intake_rule import compute_body_geometry
        from zone_zoom import AUTO_DISTANT_TILES

        # 1) 4-tile deep-aisle SAHI coverage (left, center, right + far-center optical zoom)
        self.assertEqual(len(AUTO_DISTANT_TILES), 4)
        self.assertLessEqual(AUTO_DISTANT_TILES[3][3], 0.56)

        confs = np.full(17, 0.9, dtype=np.float32)

        # 2) Side-profile 90-degree corridor camera: shoulders & hips overlap horizontally (dx = 2px)!
        k_side = np.zeros((17, 2), dtype=np.float32)
        k_side[5], k_side[6] = (200, 120), (202, 122)
        k_side[11], k_side[12] = (199, 210), (201, 211)
        g_side = compute_body_geometry(k_side, confs, (165, 80, 235, 340))
        self.assertGreaterEqual(g_side.torso_rect[2] - g_side.torso_rect[0], g_side.torso_w - 0.5)
        self.assertGreaterEqual(g_side.coat_rect[2] - g_side.coat_rect[0], 24.0)

        # 3) High-angle ceiling (60-deg top-down) foreshortening: shoulders-to-hips compressed to 12px!
        k_ceil = np.zeros((17, 2), dtype=np.float32)
        k_ceil[5], k_ceil[6] = (180, 120), (220, 120)
        k_ceil[11], k_ceil[12] = (185, 132), (215, 132)
        g_ceil = compute_body_geometry(k_ceil, confs, (160, 90, 240, 210))
        self.assertGreaterEqual(g_ceil.torso_h, 30.0)

        # 4) Tiny distant shopper (45px tall, 10m away): proportional torso_w (< 16px hardcoded old floor)
        k_far = np.zeros((17, 2), dtype=np.float32)
        k_far[5], k_far[6] = (305, 80), (313, 80)
        k_far[11], k_far[12] = (306, 96), (312, 96)
        g_far = compute_body_geometry(k_far, confs, (300, 70, 318, 115))
        self.assertLess(g_far.torso_w, 12.0)
        self.assertGreater(g_far.torso_w, 6.0)


if __name__ == "__main__":
    unittest.main()
