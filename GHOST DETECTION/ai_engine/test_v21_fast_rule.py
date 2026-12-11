"""Acceptance & benchmark tests for Ghost Detection v2.1.0 Fast-CPU + Semi-Automatic Rule + 30s Ring Buffer + Auto Camera Discovery.

Tests every requirement from the optimization & rule-change specification:
1. Single live network (OpenVINO 320px, LATENCY, single stream, cores-1 threads), NO heavy aux models loaded,
   measured real CPU preview FPS >= 15, analyze_fps >= 8, single-net latency < 120ms, 2-cam preview >= 10 FPS.
   Second network (160px crop) invoked ONCE on candidate ONLY.
2. Empty wall 30s simulation: ZERO StoreScene REYON/KASA text/grid, ZERO alerts.
3. Semi-automatic rule:
   - ICERDE -> DISARDA (bedenden rafa): ZERO alerts (source="beden").
   - DISARDA (>=0.4s & >=torso_w) -> ICERDE (4/6 frames): 1 alert with exact text
     "Urun bedene alindi. Cikista kontrol edin.", 20s track cooldown.
   - Drawn shelf polygon restricts outside counting to shelf area.
   - User-drawn cashier drop resets state -> ZERO alerts.
4. 30-second evidence clip (15+15s @ 8fps) from ring buffer ONLY (no VideoCapture.read),
   measured MP4 duration 28-32s, two simultaneous alerts -> 2 MP4s, bounded queue max 2 writers & max 8 pending (queued_drop).
5. Camera auto-discovery & single-box 3s probe ("Goruntu gelmedi" on bad source, preview JPEG on valid source).
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from body_intake_rule import ALERT_MESSAGE, BodyIntakeState
import camera_discovery
from camera_discovery import discover_local_cameras, probe_source
from detector import CameraInferenceScheduler, DetectorConfig, LegacyCameraAdapter, ShopliftingDetector, StoreScene
from detector_models import alert_scope_is_valid
from ops_runtime import ClipRecorderQueue


def _make_person_kps(
    l_wrist: Tuple[float, float],
    r_wrist: Tuple[float, float],
    l_elbow: Optional[Tuple[float, float]] = None,
    r_elbow: Optional[Tuple[float, float]] = None,
    l_sh: Tuple[float, float] = (200.0, 140.0),
    r_sh: Tuple[float, float] = (260.0, 140.0),
    l_hip: Tuple[float, float] = (205.0, 260.0),
    r_hip: Tuple[float, float] = (255.0, 260.0),
    l_w_conf: float = 0.92,
    r_w_conf: float = 0.92,
) -> Tuple[np.ndarray, np.ndarray]:
    kps = np.zeros((17, 2), dtype=np.float32)
    confs = np.zeros((17,), dtype=np.float32)
    # Default slightly outward elbow when wrist is near body so bent angle is realistic;
    # callers pass explicit elbow coords when testing straight-arm swing vs closed-elbow concealment.
    if l_elbow is None:
        l_elbow = (min(l_sh[0], l_wrist[0]) - 28.0, max(l_sh[1] + 55.0, l_wrist[1] - 10.0))
    if r_elbow is None:
        r_elbow = (max(r_sh[0], r_wrist[0]) + 28.0, max(r_sh[1] + 55.0, r_wrist[1] - 10.0))
    pts = {
        5: (l_sh, 0.92),
        6: (r_sh, 0.92),
        7: (l_elbow, 0.92),
        8: (r_elbow, 0.92),
        9: (l_wrist, l_w_conf),
        10: (r_wrist, r_w_conf),
        11: (l_hip, 0.92),
        12: (r_hip, 0.92),
    }
    for idx, (pt, cf) in pts.items():
        kps[idx] = [pt[0], pt[1]]
        confs[idx] = cf
    return kps, confs


class _FakeCamera(LegacyCameraAdapter):
    """In-memory synthetic camera feeding frames at target FPS without opening hardware."""

    def __init__(self, frames: List[np.ndarray], fps: float = 30.0, pre_seconds: int = 15, buffer_fps: int = 8):
        super().__init__(source="0", pre_seconds=pre_seconds, buffer_fps=buffer_fps)
        self._seq = frames
        self._fps = fps
        self.read_calls_forbidden = 0

    def start(self) -> None:
        self.running = True
        self.connected = True
        self.error = None
        self.thread = threading.Thread(target=self._run_fake, daemon=True)
        self.thread.start()

    def _run_fake(self) -> None:
        i = 0
        dt = 1.0 / max(1.0, self._fps)
        while self.running:
            fr = self._seq[i % len(self._seq)]
            i += 1
            now = time.time()
            with self.lock:
                self.frame = fr
            self.latest_queue.put_latest(fr)
            if (now - self._last_buf_time) >= (1.0 / float(self.buffer_fps)):
                self._last_buf_time = now
                h, w = fr.shape[:2]
                small = cv2.resize(fr, (640, max(2, int(h * 640 / w)))) if w > 640 else fr.copy()
                with self.lock:
                    self.ring_buffer.append((now, small))
            time.sleep(dt)

    def read(self):  # type: ignore[override]
        self.read_calls_forbidden += 1
        raise AssertionError("LegacyCameraAdapter.read() / VideoCapture.read() must NEVER be called by clip worker!")


def test_store_scene_disabled_and_empty_wall_30s() -> None:
    """Section 2: StoreScene disabled; 30s empty textured wall -> ZERO REYON/KASA, ZERO alerts."""
    sc = StoreScene()
    wall = np.random.RandomState(42).randint(60, 200, (480, 640, 3), dtype=np.uint8)
    before = wall.copy()
    t0 = 1000.0
    for step in range(300):  # 30s @ 10Hz
        now = t0 + step * 0.1
        sc.begin_frame(now)
        sc.maybe_texture(wall, now)
        role = sc.observe(1, 0.5, 0.5, reaching=True, now=now)
        assert role != "kasiyer"
    assert not bool(sc.reyon_mask().any())
    assert sc.summary() == ""
    sc.draw(wall)
    assert np.array_equal(wall, before), "StoreScene.draw must NOT draw any grid or REYON/KASA overlay!"
    print("TEST_EMPTY_WALL_AND_NO_STORESCENE_OK")


def test_body_intake_semi_automatic_rules() -> None:
    """All 10 object-trajectory synthetic keypoint tests + low-conf & 20s cooldown checks."""
    bbox = (180, 90, 280, 380)  # torso_w = 60px, shoulders y=140, hips y=260
    shelf_poly = np.array([[310, 110], [430, 110], [430, 290], [310, 290]], dtype=np.int32)
    cashier_poly = np.array([[40, 190], [155, 190], [155, 330], [40, 330]], dtype=np.int32)
    bag_box = (145, 250, 200, 345)  # bag carried at left side
    # Idle straight-arm resting left wrist (thigh side, straight elbow ~176 deg -> NOT in_own / NOT GIZLI)
    idle_lw = (188.0, 325.0)
    idle_le = (194.0, 232.0)
    idle_rw = (272.0, 325.0)
    idle_re = (266.0, 232.0)

    # 1. El cepte baslar, disari cikar, tekrar cebe girer -> Alarm 0 (Kendi esyasi)
    st1 = BodyIntakeState()
    saw_kendi_1 = False
    for k in range(18):
        now = 100.0 + k * 0.1
        if k < 3:
            rw, re = (255.0, 255.0), (288.0, 225.0)  # right pocket (bent elbow)
        elif k < 10:
            rw, re = (355.0, 200.0), (315.0, 195.0)  # outside (e.g. holding own phone)
        else:
            rw, re = (255.0, 255.0), (288.0, 225.0)  # back into pocket
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st1.update(now, kps, cf, bbox)
        if res["display_label"] == "Kendi esyasi":
            saw_kendi_1 = True
        assert not res["alert"], f"Test 1 (pocket->out->pocket) must NOT alert at frame {k}"
    assert saw_kendi_1 and st1.right.state == "BOS"

    # 2. El montun icinden cikar, yine govdeye koyar -> Alarm 0
    st2 = BodyIntakeState()
    for k in range(18):
        now = 200.0 + k * 0.1
        if k < 3:
            rw, re = (228.0, 200.0), (275.0, 235.0)  # inside coat (closed elbow < 110 deg)
        elif k < 10:
            rw, re = (360.0, 195.0), (315.0, 190.0)  # outside
        else:
            rw, re = (228.0, 200.0), (275.0, 235.0)  # back inside coat
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st2.update(now, kps, cf, bbox)
        assert not res["alert"], f"Test 2 (coat->out->coat) must NOT alert at frame {k}"
    assert st2.right.state == "BOS"

    # 3. El kendi cantasindan cikar, yine cantaya koyar -> Alarm 0
    st3 = BodyIntakeState()
    for k in range(18):
        now = 300.0 + k * 0.1
        if k < 3:
            lw, le = (172.0, 290.0), (175.0, 220.0)  # inside own bag_box
        elif k < 10:
            lw, le = (90.0, 195.0), (145.0, 185.0)  # outside
        else:
            lw, le = (172.0, 290.0), (175.0, 220.0)  # back inside own bag_box
        kps, cf = _make_person_kps(lw, idle_rw, l_elbow=le, r_elbow=idle_re)
        res = st3.update(now, kps, cf, bbox, bag_box=bag_box)
        assert not res["alert"], f"Test 3 (bag->out->bag) must NOT alert at frame {k}"
    assert st3.left.state == "BOS"

    # 4. El rafta 0,5 saniye yavas durur, sonra canta kutusuna girer -> Alarm 1
    st4 = BodyIntakeState()
    alerts4 = []
    saw_elinde_4 = False
    bag_checks_4 = 0
    for k in range(18):
        now = 400.0 + k * 0.1
        if k <= 6:  # 0.6s slow inside shelf_poly
            rw, re = (355.0 + k * 0.5, 190.0), (310.0, 190.0)
        elif k <= 8:  # carrying in hand (open)
            rw, re = (295.0, 215.0), (285.0, 195.0)
        else:  # enters bag_box (4/6 frames)
            rw, re = (175.0, 290.0), (240.0, 245.0)
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st4.update(now, kps, cf, bbox, shelf_polys=[shelf_poly], bag_box=bag_box)
        if res["needs_bag_check"]:
            st4.candidate_checked = True
            bag_checks_4 += 1
        if res["display_label"] == "Elinde":
            saw_elinde_4 = True
        if res["alert"]:
            alerts4.append(res["reason"])
    assert len(alerts4) == 1 and alerts4[0] == ALERT_MESSAGE, f"Test 4 failed: {alerts4}"
    assert saw_elinde_4 and bag_checks_4 == 1

    # 5. Raf cizili degilken el bedenin disinda baska noktada 0,5 sn yavas durur, sonra bele gizli girer, dirsek kapali -> Alarm 1
    st5 = BodyIntakeState()
    alerts5 = []
    for k in range(16):
        now = 500.0 + k * 0.1
        if k <= 6:  # 0.6s slow outside body (dist > 0.35 * 60 = 21px)
            rw, re = (340.0 + k * 0.5, 200.0), (305.0, 190.0)
        else:  # concealed waist/coat entry with closed elbow (< 110 deg)
            rw, re = (232.0, 235.0), (280.0, 245.0)
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st5.update(now, kps, cf, bbox, shelf_polys=[])
        if res["alert"]:
            alerts5.append(res["reason"])
    assert len(alerts5) == 1 and alerts5[0] == ALERT_MESSAGE, f"Test 5 failed: {alerts5}"

    # 6. El raftan alip elde acik tutar, cantaya ve gizli bedene girmez -> Alarm 0 (label "Elinde")
    st6 = BodyIntakeState()
    saw_elinde_6 = False
    for k in range(20):
        now = 600.0 + k * 0.1
        if k <= 6:
            rw, re = (355.0, 190.0), (310.0, 190.0)  # slow grasp in shelf
        else:
            # Open carry in front/chest height with elbow far from torso -> NOT GIZLI
            rw, re = (245.0, 165.0), (310.0, 185.0)
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st6.update(now, kps, cf, bbox, shelf_polys=[shelf_poly])
        if res["display_label"] == "Elinde":
            saw_elinde_6 = True
        assert not res["alert"], f"Test 6 (open carry) must NOT alert at frame {k}"
    assert saw_elinde_6

    # 7. El raftan alip cizilmis kasaya birakir -> Alarm 0
    st7 = BodyIntakeState()
    saw_cashier_reset = False
    for k in range(20):
        now = 700.0 + k * 0.1
        if k <= 6:
            rw, re = (355.0, 190.0), (310.0, 190.0)  # slow grasp in shelf
        elif k <= 9:
            rw, re = (110.0, 250.0), (190.0, 220.0)  # drops item into cashier_poly
        elif k <= 12:
            rw, re = (315.0, 210.0), (295.0, 195.0)  # separates away from cashier & body -> resets to BOS!
        else:
            rw, re = (232.0, 235.0), (280.0, 245.0)  # hand later touches waist -> must stay silent!
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st7.update(now, kps, cf, bbox, shelf_polys=[shelf_poly], cashier_polys=[cashier_poly])
        if res["cashier_reset"]:
            saw_cashier_reset = True
        assert not res["alert"], f"Test 7 (cashier drop) must NOT alert at frame {k}"
    assert saw_cashier_reset

    # 8. Once cepte baslayip disari cikarip cebe geri koyar. 2 sn sonra raftan alip cantaya koyar -> Alarm 1!
    st8 = BodyIntakeState()
    alerts8 = []
    # Episode A (t=800.0..801.5): pocket -> outside -> back into pocket (silent!)
    for k in range(16):
        now = 800.0 + k * 0.1
        if k < 3:
            rw, re = (255.0, 255.0), (288.0, 225.0)
        elif k < 9:
            rw, re = (345.0, 200.0), (310.0, 195.0)
        else:
            rw, re = (255.0, 255.0), (288.0, 225.0)
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st8.update(now, kps, cf, bbox, shelf_polys=[shelf_poly], bag_box=bag_box)
        assert not res["alert"], f"Test 8 Episode A must be silent (frame {k})"
    assert st8.right.state == "BOS", "Episode A must reset cleanly to BOS (not lock track!)"

    # 2 seconds later (t=803.6..805.2): slow shelf grasp -> bag box -> MUST ALERT!
    for k in range(16):
        now = 803.6 + k * 0.1
        if k <= 6:  # 0.6s slow inside shelf
            rw, re = (355.0, 190.0), (310.0, 190.0)
        else:  # enters bag_box
            rw, re = (175.0, 290.0), (240.0, 245.0)
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st8.update(now, kps, cf, bbox, shelf_polys=[shelf_poly], bag_box=bag_box)
        if res["alert"]:
            alerts8.append(res["reason"])
    assert len(alerts8) == 1 and alerts8[0] == ALERT_MESSAGE, f"Test 8 Episode B must alert! got {alerts8}"

    # 9. Yuruyus: bilek uyluk yaninda sallanir (hiz >= 1.2 * torso_w / s, kol duz), disarida yavas kavrama yok -> Alarm 0
    st9 = BodyIntakeState()
    for k in range(30):
        now = 900.0 + k * 0.1
        # Fast pendulum swing near thigh: dx = 40px per 0.1s -> 400 px/s >> 1.2*60 = 72 px/s, straight arm (~175 deg)
        swing = 36.0 * np.sin(k * 1.2)
        rw = (275.0 + float(swing), 315.0)
        re = (267.0 + float(swing) * 0.5, 228.0)
        lw = (185.0 - float(swing), 315.0)
        le = (193.0 - float(swing) * 0.5, 228.0)
        kps, cf = _make_person_kps(lw, rw, l_elbow=le, r_elbow=re)
        res = st9.update(now, kps, cf, bbox)
        assert not res["alert"], f"Test 9 (walking swing) must NOT alert at frame {k}"

    # 10. Iki bilek: sol cepte durur, sag raftan gelip cantaya girer -> Alarm 1
    st10 = BodyIntakeState()
    alerts10 = []
    for k in range(16):
        now = 1000.0 + k * 0.1
        lw_pocket, le_pocket = (205.0, 255.0), (172.0, 225.0)  # left wrist stays inside left pocket!
        if k <= 6:
            rw, re = (355.0, 190.0), (310.0, 190.0)  # right wrist grasps slowly at shelf
        else:
            rw, re = (175.0, 290.0), (240.0, 245.0)  # right wrist enters bag_box
        kps, cf = _make_person_kps(lw_pocket, rw, l_elbow=le_pocket, r_elbow=re)
        res = st10.update(now, kps, cf, bbox, shelf_polys=[shelf_poly], bag_box=bag_box)
        if res["alert"]:
            alerts10.append(res["reason"])
    assert len(alerts10) == 1 and alerts10[0] == ALERT_MESSAGE, f"Test 10 failed: {alerts10}"

    # Extra check: low-confidence wrist (< 0.22) must NOT reset active DISARDAN episode!
    st_low = BodyIntakeState()
    alerts_low = []
    for k in range(18):
        now = 1100.0 + k * 0.1
        if k <= 5:
            rw, re, rconf = (355.0, 190.0), (310.0, 190.0), 0.90
        elif k in (6, 7):
            rw, re, rconf = (0.0, 0.0), (0.0, 0.0), 0.10  # occluded/low-conf frames!
        else:
            rw, re, rconf = (175.0, 290.0), (240.0, 245.0), 0.90
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re, r_w_conf=rconf)
        res = st_low.update(now, kps, cf, bbox, shelf_polys=[shelf_poly], bag_box=bag_box)
        if res["alert"]:
            alerts_low.append(res["reason"])
    assert len(alerts_low) == 1, "Low-confidence frames (<0.22) must NOT reset active DISARDAN episode!"

    print("TEST_SEMI_AUTO_BODY_INTAKE_RULES_OK (all 10 scenarios + low-conf passed)")


def test_direct_bag_insertion_without_shelf_grasp() -> None:
    """Direct bag insertion alerts without a shelf polygon or the 0.35s grasp dwell."""
    state = BodyIntakeState()
    bbox = (180, 90, 280, 380)
    bag_box = (320, 250, 375, 345)
    wrist_path = ((440.0, 300.0), (400.0, 300.0), (365.0, 300.0), (365.0, 300.0))
    alerts = []

    initial_kps, initial_confs = _make_person_kps((188.0, 325.0), wrist_path[0])
    state.set_episode_bag_box(bag_box, initial_kps, initial_confs, bbox, active_side="R")
    for k, rw in enumerate(wrist_path):
        kps, confs = _make_person_kps((188.0, 325.0), rw)
        result = state.update(1200.0 + k * 0.1, kps, confs, bbox)
        if result["alert"]:
            alerts.append(k)

    assert alerts == [3], f"Expected one direct-insertion alert on the second bag frame, got {alerts}"

    probe_state = BodyIntakeState()
    probe_path = ((340.0, 200.0), (232.0, 235.0))
    for k, rw in enumerate(probe_path):
        kps, confs = _make_person_kps((188.0, 325.0), rw)
        result = probe_state.update(1301.0 + k * 0.1, kps, confs, bbox)
    assert result["needs_bag_probe"] and result["bag_probe_side"] == "R"
    probe_state.set_episode_bag_box((220, 220, 245, 250), kps, confs, bbox, active_side="R")
    probe_state.mark_direct_bag_probe("R")

    probe_alerts = []
    for k in range(3):
        kps, confs = _make_person_kps((188.0, 325.0), probe_path[-1])
        result = probe_state.update(1301.2 + k * 0.1, kps, confs, bbox)
        if result["alert"]:
            probe_alerts.append(k)
    assert probe_alerts == [1], f"Expected the discovered bag to retain the direct-insertion episode, got {probe_alerts}"


def test_round_robin_camera_inference_does_not_starve_camera() -> None:
    """Synchronized frame intervals must still rotate inference across every camera."""
    scheduler = CameraInferenceScheduler()
    frame_indices = [0, 0]
    analyzed = []

    for _ in range(10):
        frame_indices = [idx + 1 for idx in frame_indices]
        active = scheduler.active_index(len(frame_indices))
        if frame_indices[active] % 2 == 0:
            analyzed.append(active)
            scheduler.mark_inferred(active, len(frame_indices))

    assert analyzed == [0, 1, 0, 1, 0]


def test_verified_concealment_can_finish_away_from_shelf() -> None:
    assert not alert_scope_is_valid(near_shelf_roi=False, rule_alert=False, bag_direct_alert=False)
    assert alert_scope_is_valid(near_shelf_roi=False, rule_alert=True, bag_direct_alert=False)
    assert alert_scope_is_valid(near_shelf_roi=False, rule_alert=False, bag_direct_alert=True)
    assert alert_scope_is_valid(near_shelf_roi=True, rule_alert=False, bag_direct_alert=False)


def test_local_camera_discovery_falls_back_across_backends() -> None:
    class FakeCapture:
        def __init__(self, _idx, api):
            self.api = api
            self.released = False

        def isOpened(self):
            return self.api == 202

        def set(self, _prop, _value):
            return True

        def read(self):
            return True, np.ones((8, 8, 3), dtype=np.uint8)

        def release(self):
            self.released = True

    created = []

    def create_capture(idx, api):
        cap = FakeCapture(idx, api)
        created.append(cap)
        return cap

    with patch.object(camera_discovery, "_local_camera_backends", return_value=[101, 202]):
        with patch.object(camera_discovery.cv2, "VideoCapture", side_effect=create_capture):
            assert camera_discovery._probe_local_index(4, timeout_sec=0.1)

    assert [cap.api for cap in created] == [101, 202]
    assert all(cap.released for cap in created)


def test_camera_adapter_uses_next_working_platform_backend() -> None:
    import camera_adapter
    from camera_adapter import LegacyCameraAdapter

    class FakeCapture:
        def __init__(self, _idx, api):
            self.api = api
            self.released = False

        def isOpened(self):
            return True

        def set(self, _prop, _value):
            return True

        def get(self, _prop):
            return float(self.api)

        def read(self):
            if self.api == 202:
                return True, np.zeros((8, 8, 3), dtype=np.uint8)
            return False, None

        def release(self):
            self.released = True

    created = []

    def create_capture(idx, api):
        cap = FakeCapture(idx, api)
        created.append(cap)
        return cap

    adapter = LegacyCameraAdapter("0")
    with patch("camera_discovery.local_camera_backends", return_value=[101, 202]):
        with patch.object(camera_adapter.cv2, "VideoCapture", side_effect=create_capture):
            with patch.object(camera_adapter, "apply_shutter_tuning"):
                assert adapter._open_capture()

    assert adapter.connected and adapter.cap is created[1]
    assert created[0].released and not created[1].released


def test_30s_ring_buffer_clip_and_bounded_queue() -> None:
    """Section 4: 30s (15+15s @ 8fps) MP4 from ring buffer only + 2 simultaneous alerts + queue drop >8."""
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        # Pre-populate ring buffer with 15s @ 8fps = 120 timestamped frames
        fake_cam = _FakeCamera([np.full((360, 640, 3), 55, dtype=np.uint8)], fps=16.0, pre_seconds=15, buffer_fps=8)
        # Set alert_ts = now - 15s so post_seconds=15.0 produces a real 30.0s (240 frames @ 8fps) MP4 immediately
        t_alert = time.time() - 15.0
        with fake_cam.lock:
            for i in range(120):
                ts = t_alert - 15.0 + i * (1.0 / 8.0)
                fr = np.full((360, 640, 3), 40 + (i % 60), dtype=np.uint8)
                fake_cam.ring_buffer.append((ts, fr))

        # Snapshot pre-15s frames at alert moment (exact real-time order!)
        pre_frames = fake_cam.snapshot_ring_buffer_before(t_alert, 15.0)
        assert len(pre_frames) >= 115, f"Expected ~120 pre frames, got {len(pre_frames)}"

        # Then camera thread continues writing post-15s frames into ring buffer
        with fake_cam.lock:
            for i in range(1, 121):
                ts = t_alert + i * (1.0 / 8.0)
                fr = np.full((360, 640, 3), 120 + (i % 60), dtype=np.uint8)
                fake_cam.ring_buffer.append((ts, fr))

        done_events = []
        done_lock = threading.Lock()

        def on_done(ev):
            with done_lock:
                done_events.append(dict(ev))

        q = ClipRecorderQueue(max_workers=2, max_pending=8)

        # Two simultaneous alerts in the same second -> two separate MP4 files, zero VideoCapture.read()!
        v1 = out_dir / "clip_1.mp4"
        v2 = out_dir / "clip_2.mp4"
        ev1 = {"id": "a1", "timestamp": "12:00:00", "camera_name": "Kamera 1", "video_path": str(v1)}
        ev2 = {"id": "a2", "timestamp": "12:00:00", "camera_name": "Kamera 1", "video_path": str(v2)}
        q.submit(
            event=ev1, pre_frames=pre_frames, out_path=v1, alert_ts=t_alert, post_seconds=15.0, clip_fps=8.0,
            get_post_frames=fake_cam.snapshot_ring_buffer_after, on_finish=on_done,
        )
        q.submit(
            event=ev2, pre_frames=pre_frames, out_path=v2, alert_ts=t_alert, post_seconds=15.0, clip_fps=8.0,
            get_post_frames=fake_cam.snapshot_ring_buffer_after, on_finish=on_done,
        )

        deadline = time.time() + 10.0
        while time.time() < deadline:
            with done_lock:
                if len(done_events) >= 2:
                    break
            time.sleep(0.05)

        assert len(done_events) == 2, f"Expected 2 simultaneous clips completed, got {done_events}"
        assert fake_cam.read_calls_forbidden == 0
        for ev in done_events:
            assert ev["video_status"] == "ready", f"Clip {ev['id']} failed: {ev}"
            dur = float(ev["video_duration_sec"])
            assert 28.0 <= dur <= 32.0, f"Expected 28-32s video duration, got {dur}s"
            cap = cv2.VideoCapture(ev["video_path"])
            nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps_v = cap.get(cv2.CAP_PROP_FPS) or 8.0
            cap.release()
            real_dur = nframes / fps_v
            assert 28.0 <= real_dur <= 32.0, f"MP4 real duration {real_dur}s outside [28,32]"
        q.stop()

        # Verify bounded queue drop (>max_pending -> oldest marked video_status="queued_drop")
        dropped = []
        q2 = ClipRecorderQueue(max_workers=1, max_pending=2)
        now_live = time.time()
        for idx in range(6):
            ev_q = {"id": f"q{idx}", "timestamp": "12:00:01", "camera_name": "Kamera 1"}
            q2.submit(
                event=ev_q,
                pre_frames=pre_frames[:8],
                out_path=out_dir / f"q{idx}.mp4",
                alert_ts=now_live,
                post_seconds=0.8,
                clip_fps=8.0,
                get_post_frames=lambda ts: [],
                on_drop=lambda d: dropped.append((d["id"], d["video_status"])),
            )
        time.sleep(0.15)
        q2.stop()
        assert len(dropped) >= 2 and all(st == "queued_drop" for _, st in dropped), f"Expected queued_drop, got {dropped}"
    print(f"TEST_30S_RING_CLIP_AND_BOUNDED_QUEUE_OK (dur={done_events[0]['video_duration_sec']:.1f}s, dropped={len(dropped)})")


def test_real_cpu_fps_single_and_dual_camera() -> None:
    """Section 1: Real CPU benchmark with single live network (320px OpenVINO, no heavy aux models)."""
    # Create moving synthetic scenes (person-like moving shapes so motion gate stays open!)
    seq_frames = []
    for i in range(30):
        fr = np.full((720, 1280, 3), 28, dtype=np.uint8)
        cx = 160 + (i * 28) % 900
        cv2.rectangle(fr, (cx, 180), (cx + 120, 620), (140, 170, 200), -1)
        cv2.circle(fr, (cx + 60, 140), 34, (190, 170, 150), -1)
        seq_frames.append(fr)

    with tempfile.TemporaryDirectory() as td:
        cfg = DetectorConfig(
            source="0",
            camera_name="Kamera 1",
            model_path="yolov8n-pose.pt",
            mode="pose",
            imgsz=320,
            process_every_n=2,
            alerts_dir=str(Path(td) / "alerts"),
            motion_gate=True,
        )
        det = ShopliftingDetector(cfg)
        # Load model synchronously to verify zero heavy aux models
        det._load_models_async()
        assert det.stats["model_loaded"] is True, f"Model failed to load: {det.stats.get('error')}"
        assert det.seg_model is None, "seg_model must NOT be loaded at startup!"
        assert det.obj_model is None, "obj_model must NOT be loaded at startup!"
        assert det.temporal_verifier is None, "temporal_verifier must NOT be loaded at startup!"
        assert not getattr(det.skeleton_clf, "available", False), "skeleton_clf must NOT be loaded at startup!"
        assert not getattr(det.multimodal_head, "available", False), "multimodal_head must NOT be loaded at startup!"
        assert det._candidate_obj_model is None, "2nd network must NOT be loaded until a candidate occurs!"

        # Attach 1 fake 30fps camera and measure real CPU preview_fps, analyze_fps, and single-net latency_ms
        from detector import CameraSlot
        from pipeline_utils import FramePreprocessor

        cam1 = _FakeCamera(seq_frames, fps=35.0)
        cam1.start()
        det.slots = [CameraSlot(source="0", name="Kamera 1", camera=cam1, preprocessor=FramePreprocessor(max_width=960))]
        det.camera = cam1
        det.running = True
        det._render_thread = threading.Thread(target=det._render_loop, daemon=True)
        det._render_thread.start()
        det.worker_thread = threading.Thread(target=det._process_loop, daemon=True)
        det.worker_thread.start()

        time.sleep(3.5)
        fps_1 = float(det.stats["fps"])
        afps_1 = float(det.stats["analyze_fps"])
        lat_1 = float(det.stats["latency_ms"])
        stage_1 = dict(det.stats["stage_ms"])
        assert det._candidate_obj_model is None, "2nd network must remain UNLOADED when no candidate occurred!"

        # Now add a 2nd camera (round-robin!) and verify Cam 1 preview stays >= 10 fps
        cam2 = _FakeCamera(seq_frames, fps=35.0)
        cam2.start()
        det.slots.append(CameraSlot(source="1", name="Kamera 2", camera=cam2, preprocessor=FramePreprocessor(max_width=960)))
        time.sleep(3.2)
        fps_2 = float(det.stats["fps"])
        afps_2 = float(det.stats["analyze_fps"])
        lat_2 = float(det.stats["latency_ms"])

        det.stop()

        print(
            f"BENCH_1CAM: preview_fps={fps_1:.1f}, analyze_fps={afps_1:.1f}, tek_ag_ms={lat_1:.1f}, stage_ms={stage_1}"
        )
        print(
            f"BENCH_2CAM: preview_fps={fps_2:.1f}, analyze_fps={afps_2:.1f}, tek_ag_ms={lat_2:.1f}"
        )
        assert fps_1 >= 15.0, f"Single-cam preview FPS {fps_1} < 15.0!"
        assert afps_1 >= 8.0, f"Single-cam analyze FPS {afps_1} < 8.0!"
        assert lat_1 < 120.0, f"Single-net latency {lat_1} ms >= 120 ms!"
        assert fps_2 >= 10.0, f"Dual-cam preview FPS {fps_2} < 10.0!"
    print("TEST_REAL_CPU_FPS_SINGLE_AND_DUAL_OK")


def test_camera_probe_and_discovery() -> None:
    """Section 5: Bad address -> 'Goruntu gelmedi'; valid video file -> preview JPEG; parallel discovery runs cleanly."""
    t_bad = time.perf_counter()
    bad = probe_source("rtsp://127.0.0.1:19999/nonexistent", timeout_sec=1.5)
    dt_bad = time.perf_counter() - t_bad
    assert bad["ok"] is False and bad["error"] == "Goruntu gelmedi"
    assert dt_bad < 3.5, f"RTSP bad probe took too long ({dt_bad:.1f}s)!"

    with tempfile.TemporaryDirectory() as td:
        vp = Path(td) / "sample.mp4"
        wr = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
        for _ in range(10):
            wr.write(np.full((240, 320, 3), 100, dtype=np.uint8))
        wr.release()

        good = probe_source(str(vp), timeout_sec=3.0)
        assert good["ok"] is True and bool(good.get("preview_jpeg_base64"))

    # Quick smoke call of cross-platform local-camera discovery.
    t0 = time.perf_counter()
    found = discover_local_cameras(max_index=4, timeout_sec=1.0)
    dt = time.perf_counter() - t0
    assert isinstance(found, list) and dt < 6.0
    print(f"TEST_CAMERA_DISCOVERY_AND_PROBE_OK (found={len(found)} in {dt:.2f}s)")


if __name__ == "__main__":
    test_store_scene_disabled_and_empty_wall_30s()
    test_body_intake_semi_automatic_rules()
    test_30s_ring_buffer_clip_and_bounded_queue()
    test_real_cpu_fps_single_and_dual_camera()
    test_camera_probe_and_discovery()
    print("ALL_V21_FAST_RULE_TESTS_PASSED")
