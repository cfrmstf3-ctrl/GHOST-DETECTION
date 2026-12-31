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
    draw_multi_focus_hud,
)
from evidence_pipeline import hide_heads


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
    assert "[AYNI ANDA 2 KISI ICIN UYARI: ID:3, ID:7]" in r2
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
    # Two "faces" full of detail at the top of both persons: BOTH have to be hidden before the pictures are sent
    frame[100:180, 220:320:4] = 250
    frame[100:180, 360:460:4] = 250
    heads = [(215, 95, 325, 185), (355, 95, 465, 185)]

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
        fired.extend(det.update("Reyon 1", [p_a, p_b], t, frame, (720, 1280), heads))

    assert any(ev.kind == "team_handoff" and ev.tids == (1, 2) for ev in fired), f"Expected handoff, got {fired}"
    ev = next(e for e in fired if e.kind == "team_handoff")
    assert len(ev.frames) >= 4
    _, crop, _, _, _, seen = ev.frames[-1]
    assert len(seen) == 2
    detail = lambda img: [int(np.abs(np.diff(img[y1:y2, x1:x2, 0].astype(int), axis=1)).max()) for x1, y1, x2, y2 in seen]
    assert min(detail(crop)) == 140 and max(detail(hide_heads(crop, seen))) < 10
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
        fired.extend(det.update("Reyon 2", [p_a, p_b], t, frame, (720, 1280), []))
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


def test_7_smart_camera_pacer_parallel_and_consecutive() -> None:
    from alert_decision import CameraPacer

    pacer = CameraPacer()
    # 3 distinct simultaneous thieves on the SAME camera (non-overlapping boxes) -> ALL 3 get red "alarm"!
    assert pacer.pace("Kamera 1", "alarm", 100.0, track_id=10, bbox=(40, 100, 160, 380)) == "alarm"
    assert pacer.pace("Kamera 1", "alarm", 101.5, track_id=20, bbox=(360, 100, 480, 380)) == "alarm"
    assert pacer.pace("Kamera 1", "alarm", 102.5, track_id=30, bbox=(700, 100, 820, 380)) == "alarm"

    # Jittery ID switch at the EXACT same overlapping spot (IoU > 0.25):
    # - Within 10s merge window (104.0): completely suppressed (None)
    assert pacer.pace("Kamera 1", "alarm", 104.0, track_id=99, bbox=(45, 102, 165, 382)) is None
    # - After 10s merge window but inside 60s alarm gap (115.0): downgraded to panel-only "suspect"
    assert pacer.pace("Kamera 1", "alarm", 115.0, track_id=99, bbox=(45, 102, 165, 382)) == "suspect"

    # Same person (track_id=10) WITHOUT next_episode reset after 10s -> downgraded to "suspect"
    assert pacer.pace("Kamera 1", "alarm", 126.0, track_id=10, bbox=(40, 100, 160, 380), next_episode=False) == "suspect"

    # Same person (track_id=10) WITH clean Episode #2 re-arm (`next_episode=True`) -> full red "alarm"!
    assert pacer.pace("Kamera 1", "alarm", 128.0, track_id=10, bbox=(40, 100, 160, 380), next_episode=True) == "alarm"
    print("OK test_7_smart_camera_pacer_parallel_and_consecutive")


def test_8_episode_state_machine_and_vlm_tube_slicing() -> None:
    from alert_decision import EpisodeStateMachine, format_episode_reason

    ep = EpisodeStateMachine()
    assert ep.can_fire_next(10.0) is True
    assert ep.is_consecutive_episode(10.0) is False

    # Episode #1 fires at t=10.0
    assert ep.record_alert(10.0) == 1
    assert ep.can_fire_next(11.0) is False
    assert ep.can_fire_next(15.5) is False  # hands never exited pocket!

    # Hands remain inside pocket until t=12.0 -> still not rearmed
    ep.update(11.0, hand_inside=True, active_cue=True)
    ep.update(12.0, hand_inside=True, active_cue=False)
    assert ep.rearmed is False

    # Hands exit pocket and stay clear for >= 0.8s (12.5 -> 13.4) -> cleanly rearms!
    assert ep.update(12.5, hand_inside=False, active_cue=False) is False
    assert ep.update(13.4, hand_inside=False, active_cue=False) is True
    assert ep.rearmed is True

    # Reaches back to shelf at t=13.8 -> faster 4.0s re-arm window unlocks at t=14.1
    ep.update(13.8, hand_inside=False, active_cue=False, shelf_reach=True)
    assert ep.can_fire_next(13.8) is False
    assert ep.can_fire_next(14.1) is True
    assert ep.is_consecutive_episode(14.1) is True

    # VLM frame slicing must EXCLUDE Episode #1 frames (t=6..10) and stale Episode #1 pinned frame!
    stale_pinned = (6.0, "ep1_shelf")
    tube = [(7.0, "ep1_a"), (9.5, "ep1_b"), (10.0, "ep1_c"), (12.6, "ep2_a"), (13.8, "ep2_b"), (14.1, "ep2_c")]
    sliced = ep.slice_vlm_frames(tube, pinned_frame=stale_pinned)
    ts_list = [t for t, _ in sliced]
    assert all(t >= 12.0 for t in ts_list), f"Stale Ep1 frames leaked into Ep2: {ts_list}"
    assert len(sliced) == 3

    # Fire Episode #2 and Episode #3 back-to-back
    assert ep.record_alert(14.1) == 2
    assert format_episode_reason("Urun bedene alindi.", 2).startswith("[2. Eylem - Ardisik Tekrar]")
    assert format_episode_reason("Urun bedene alindi.", 1) == "Urun bedene alindi."
    ep.update(15.5, hand_inside=False, active_cue=False)
    assert ep.update(16.5, hand_inside=False, active_cue=False) is True
    assert ep.can_fire_next(19.2) is True
    assert ep.record_alert(19.2) == 3
    print("OK test_8_episode_state_machine_and_vlm_tube_slicing")


def test_9_incident_manager_co_present_exclusion_same_jacket() -> None:
    import tempfile
    from pathlib import Path
    from incident_manager import IncidentCaseManager

    with tempfile.TemporaryDirectory() as td:
        mgr = IncidentCaseManager(Path(td) / "cfg", Path(td) / "alerts")
        # Identical black-jacket HSV signature (cosine similarity == 1.0)
        black_jacket = [0.5, 0.5, 0.5, 0.5] + [0.0] * 20

        # Thief #1 (tid=11) and Thief #2 (tid=22) are BOTH in the same frame on Kamera 1!
        ev1 = {"id": "a1", "camera_name": "Kamera 1", "track_id": 11, "timestamp": "28.12.2026 11:00:00", "episode_num": 1}
        cid1 = mgr.assign_case(ev1, torso_sig=black_jacket, now_ts=1000.0, co_present_tids=[22])

        ev2 = {"id": "a2", "camera_name": "Kamera 1", "track_id": 22, "timestamp": "28.12.2026 11:00:02", "episode_num": 1}
        cid2 = mgr.assign_case(ev2, torso_sig=black_jacket, now_ts=1002.0, co_present_tids=[11])

        assert cid1 != cid2, f"Co-present distinct thieves merged into same case: {cid1} == {cid2}"

        # Same Thief #1 commits Episode #2 six seconds later -> attaches to cid1 with count=2!
        ev1_ep2 = {"id": "a3", "camera_name": "Kamera 1", "track_id": 11, "timestamp": "28.12.2026 11:00:08", "episode_num": 2}
        cid1_b = mgr.assign_case(ev1_ep2, torso_sig=black_jacket, now_ts=1008.0, co_present_tids=[22])
        assert cid1_b == cid1
        assert ev1_ep2["case_alert_count"] == 2
        assert ev1_ep2["case_episode_index"] == 2
    print("OK test_9_incident_manager_co_present_exclusion_same_jacket")


def test_10_concurrent_vlm_dispatcher_lossless_and_priority() -> None:
    import threading
    import time as _t
    from multi_thief import ConcurrentVLMDispatcher

    disp = ConcurrentVLMDispatcher(max_workers=2, max_queued=16)
    order: list[str] = []
    lock = threading.Lock()
    gate = threading.Event()

    # Block both workers briefly so we can verify priority ordering on queued jobs
    for b in range(2):
        def _blocker(idx=b):
            gate.wait(timeout=2.0)
            with lock:
                order.append(f"blocker-{idx}")
        assert disp.submit(("cam1", 100 + b, 1), _blocker, priority=1, async_mode=True) is True

    _t.sleep(0.05)  # let workers pick up blockers

    # Submit 6 more simultaneous suspects (8 total > old cap of 4) with mixed priorities
    for tid, prio, tag in [
        (1, 3, "low-1"),
        (2, 3, "low-2"),
        (3, 0, "sweep-high"),
        (4, 1, "insert-mid"),
        (5, 2, "overhead-a"),
        (6, 0, "sweep-high-2"),
    ]:
        def _job(label=tag):
            with lock:
                order.append(label)
        assert disp.submit(("cam1", tid, 1), _job, priority=prio, async_mode=True) is True

    # Duplicate key rejected while same person Episode #2 is accepted!
    assert disp.submit(("cam1", 3, 1), lambda: None, priority=0, async_mode=True) is False
    assert disp.submit(("cam1", 3, 2), lambda: order.append("ep2-same-tid"), priority=1, async_mode=True) is True

    gate.set()
    assert disp.wait_idle(timeout=4.0) is True
    st = disp.stats()
    assert st["completed"] == 9 and st["dropped_overflow"] == 0, f"Unexpected dispatcher stats: {st}"
    # Both priority-0 shelf sweeps must execute BEFORE priority-3 low jobs
    assert order.index("sweep-high") < order.index("low-1")
    assert order.index("sweep-high-2") < order.index("low-2")
    disp.shutdown(wait=True)
    print("OK test_10_concurrent_vlm_dispatcher_lossless_and_priority")


def test_11_detector_e2e_6_simultaneous_and_2_consecutive_vlm_thefts() -> None:
    import tempfile
    import threading
    from pathlib import Path
    from types import SimpleNamespace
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
            cooldown_seconds=20.0,
            kvkk_blur_faces=False,
        )
        det.alerts_path = Path(td) / "alerts"
        det.alerts_path.mkdir(parents=True, exist_ok=True)
        det._active_camera_name = "Kamera 1"
        det.camera = None
        det._async_temporal = False  # deterministic synchronous verification
        det._vlm_rescue_lock = threading.Lock()
        det._vlm_rescue_inflight = set()
        det._vlm_dispatcher = ConcurrentVLMDispatcher(max_workers=6, max_queued=16)
        det.questions, det._cues, det.clip_checks = IncidentQuestions(), [], SimpleNamespace(waiting=[])
        det.camera_trials = SimpleNamespace(noticed=lambda *a: None)
        det._camera_vlm_rescue_ts = {}
        det._camera_last_alert_tid = {}
        det._camera_alert_times = {}
        det._camera_recent_alarms = {}
        det._focus_until = {}
        det._last_alarm = {}
        det._frame_co_present = {"Kamera 1": {1, 2, 3, 4, 5, 6}}
        det.alerts_history = []
        det.alert_store = None
        det.on_alert = None
        det.active_thieves = ActiveThiefTracker(window_sec=25.0)
        det.cross_camera = CrossCameraTracker()
        det.tracks = {}
        det.stats = {"latency_ms": 10.0, "total_alerts": 0, "learned_skips": 0}
        det.incidents = IncidentCaseManager(Path(td) / "cfg", Path(td) / "alerts")
        det.calibrator = SimpleNamespace(
            memory=SimpleNamespace(counts=lambda cam: (0, 0), remember=lambda *a, **k: None),
            remember_alert_features=lambda *a, **k: None,
        )
        det._io_worker = SimpleNamespace(submit=lambda fn: None)
        det._logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
        det._movement_trace = lambda *a, **k: None
        det.clip_queue = SimpleNamespace(enqueue=lambda *a, **k: None, pending_count=lambda: 0)
        det._save_evidence_clip_async = lambda *a, **k: None

        seen_vlm_batches: list[tuple[str, list[float]]] = []

        def _fake_verify(frames, **kwargs):
            ts_vals = [float(f[0]) for f in frames if isinstance(f, tuple)]
            seen_vlm_batches.append((str(kwargs.get("trigger", "")), ts_vals))
            return {"available": True, "verdict": "theft", "confidence": 0.92, "reason_tr": "Urun cebe konuldu"}

        det.vlm_verifier = SimpleNamespace(verify=_fake_verify)
        frame = np.full((360, 640, 3), 40, dtype=np.uint8)  # uniform dark jacket color for everyone!

        # A) 6 simultaneous thieves on the SAME camera at t=50.0 -> ALL 6 get distinct red alarms & distinct VAKA cases!
        for tid in range(1, 7):
            st = PersonTrackState(track_id=tid)
            for dt in (46.0, 47.5, 49.0, 50.0):
                st.vlm_tube.append((dt, frame[10:120, 10:90].copy()))
            det.tracks[tid] = st
            bbox = (10 + (tid - 1) * 100, 60, 95 + (tid - 1) * 100, 320)
            det._maybe_cloud_vlm_rescue(
                state=st,
                now=50.0,
                frame=frame,
                bbox=bbox,
                kps=None,
                confs=None,
                bag_box=None,
                calib_features={},
                camera_name="Kamera 1",
                trigger_kind="vlm_candidate",
            )
        det._settle_cues(50.0 + CUE_WAIT_SEC)

        assert len(det.alerts_history) == 6, f"Expected 6 simultaneous alerts, got {len(det.alerts_history)}"
        case_ids = {ev["case_id"] for ev in det.alerts_history}
        assert len(case_ids) == 6, f"Expected 6 distinct cases for 6 co-present thieves, got {len(case_ids)}: {case_ids}"

        # B) Thief #1 resets hands (51.0 -> 52.0), reaches shelf (52.5), steals 2nd item at t=56.0 (only 6s later, < 20s!)
        st1 = det.tracks[1]
        st1.episode.update(51.0, hand_inside=False, active_cue=False)
        assert st1.episode.update(52.0, hand_inside=False, active_cue=False) is True
        st1.episode.update(52.5, hand_inside=False, active_cue=False, shelf_reach=True)
        for dt in (52.5, 54.0, 55.2, 56.0):
            st1.vlm_tube.append((dt, frame[10:120, 10:90].copy()))
        det._maybe_cloud_vlm_rescue(
            state=st1,
            now=56.0,
            frame=frame,
            bbox=(10, 60, 95, 320),
            kps=None,
            confs=None,
            bag_box=None,
            calib_features={},
            camera_name="Kamera 1",
            trigger_kind="shelf_reach_conceal",
        )
        det._settle_cues(56.0 + CUE_WAIT_SEC)

        assert len(det.alerts_history) == 7, f"Expected 7th alert for Thief #1 Episode #2, got {len(det.alerts_history)}"
        ep2_ev = det.alerts_history[0]
        assert ep2_ev["track_id"] == 1
        assert ep2_ev["episode_num"] == 2
        assert "[2. Eylem - Ardışık Tekrar]" in ep2_ev["reason"]
        assert ep2_ev["case_alert_count"] == 2
        # Verify VLM call #7 received ONLY Episode #2 timestamps (>= 50.5), ZERO Episode #1 frames!
        last_batch_ts = seen_vlm_batches[-1][1]
        assert all(t >= 50.5 for t in last_batch_ts), f"Ep1 frames leaked into Ep2 VLM call: {last_batch_ts}"
        det._vlm_dispatcher.shutdown(wait=True)
    print("OK test_11_detector_e2e_6_simultaneous_and_2_consecutive_vlm_thefts")


if __name__ == "__main__":
    test_1_parallel_multi_thief_tracker_and_merge_window()
    test_2_team_handoff_and_dual_head_kvkk_blur()
    test_3_team_shielding_detector()
    test_4_bulk_shelf_sweep_tracker()
    test_5_cross_camera_kvkk_clothing_reid()
    test_6_multi_focus_hud_rendering()
    test_7_smart_camera_pacer_parallel_and_consecutive()
    test_8_episode_state_machine_and_vlm_tube_slicing()
    test_9_incident_manager_co_present_exclusion_same_jacket()
    test_10_concurrent_vlm_dispatcher_lossless_and_priority()
    test_11_detector_e2e_6_simultaneous_and_2_consecutive_vlm_thefts()
    print("ALL_MULTI_THIEF_TESTS_PASSED")
