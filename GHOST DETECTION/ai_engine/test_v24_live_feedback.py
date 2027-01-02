"""Insertion moment, skeleton tracking by optical flow, instant verdict learning, browser-playable clips, Telegram video,
cameras that hang."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import cv2
import numpy as np

from alert_decision import (
    INSERT_LEAN_TRIGGER,
    INSERT_TRIGGER,
    SAME_MOVEMENT,
    DecisionInputs,
    PersistentCue,
    alert_level,
    hands_matter,
    held_back,
    insertion_confirmed,
    insertion_suspected,
    level_after_verdicts,
)
from body_intake_rule import InsertionTracker, cut_view_hand, hand_point, phone_in_use
from hand_item import HandWatch
from pipeline_utils import AsyncTaskWorker, LightweightBoxPropagator, SpeedWatch, look_due, looked
from store_calibrator import StoreAutoCalibrator, VerdictMemory

BOX = (180, 90, 280, 380)  # shoulders at y=140, hips at y=260, torso 60 px wide


def _pose(r_wrist, r_elbow, wrist_conf=0.9):
    kps = np.zeros((17, 2), np.float32)
    for i, p in {5: (200, 140), 6: (260, 140), 7: (194, 232), 8: r_elbow, 9: (188, 325), 10: r_wrist, 11: (205, 260), 12: (255, 260)}.items():
        kps[i] = p
    conf = np.full(17, 0.9, np.float32)
    conf[10] = wrist_conf
    return kps, conf


HOLD = ((355.0, 190.0), (310.0, 190.0))  # item held out in the open
NEAR = ((318.0, 250.0), (300.0, 200.0))  # item brought next to the pocket
IN = ((262.0, 250.0), (300.0, 210.0))  # hand in the hip pocket


def _item_box(xy):
    return (int(xy[0]) - 9, int(xy[1]) - 20, int(xy[0]) + 9, int(xy[1]) + 20)


def _view(*items):
    """Camera picture: patterned wall, plain body, and an item at each given place."""
    img = cv2.resize(np.random.RandomState(5).randint(60, 180, (24, 32), np.uint8), (640, 480), interpolation=cv2.INTER_CUBIC)
    img[130:400, 195:265] = 110
    for xy in items:
        x1, y1, x2, y2 = _item_box(xy)
        img[y1:y2, x1:x2] = 235
        img[y1 + 8 : y1 + 20, x1:x2] = 20
    return img


def _run(steps, fps, item, shelf=None):
    """steps: [(seconds, (wrist, elbow))]; item(t, in_pocket) -> is the item in the hand visible; shelf: a bottle that
    stands there all the time. Returns event times and tracker."""
    tr, t, events = InsertionTracker(), 0.0, []
    for seconds, (wrist, elbow) in steps:
        for _ in range(int(round(seconds * fps))):
            t += 1.0 / fps
            kps, conf = _pose(wrist, elbow)
            held = item(t, wrist == IN[0])
            hand = hand_point(wrist, elbow)
            frame = _view(*([hand] if held else []), *([shelf] if shelf else []))
            arrived = tr.update(t, kps, conf, BOX)
            tr.watch_item(frame)
            if tr.check_xy is None:
                continue
            seen = [xy for xy in ([hand] if held else []) + ([shelf] if shelf else []) if abs(xy[0] - hand[0]) < 30 and abs(xy[1] - hand[1]) < 30]
            if tr.note_item(bool(seen), t, frame, _item_box(seen[0]) if seen else None, 0.5 if seen else 0.0) and arrived:
                events.append(round(t, 2))
    return events, tr


def test_bringing_an_item_near_the_pocket_is_silent():
    for fps in (2, 5, 10):
        events, tr = _run([(1.5, HOLD), (4.0, NEAR), (1.5, HOLD)], fps, lambda t, inside: True)
        assert events == [], (fps, events)
        assert tr.last_inside_ts < 0


def test_insertion_fires_once_and_quickly():
    for fps, limit in ((2, 1.1), (5, 0.7), (10, 0.6)):
        events, tr = _run([(1.5, HOLD), (0.5, NEAR), (3.0, IN)], fps, lambda t, inside: not inside)
        assert len(events) == 1, (fps, events)
        assert events[0] - 2.0 <= limit, (fps, events)
        assert tr.item_gone


def _insertions(path, fps, tremble=0.0, picture_fps=1e9):
    """path(t) -> (wrist, elbow) for 5 s; the skeleton trembles, and the camera may repeat its pictures."""
    tr, rng, events = InsertionTracker(), np.random.RandomState(7), []
    for i in range(int(5 * fps)):
        t = 1.0 + i / fps
        wrist, elbow = path(int(t * picture_fps) / picture_fps if picture_fps < 1e6 else t)
        kps, conf = _pose(np.add(wrist, rng.uniform(-tremble, tremble, 2)), elbow)
        arrived = tr.update(t, kps, conf, BOX)
        if tr.check_xy is not None and tr.note_item(False, t) and arrived:
            events.append(round(t, 2))
    return events


def test_the_moment_does_not_depend_on_how_often_the_program_looks():
    """The user's theft video: caught at 3 looks a second, never at 15, because the skeleton trembles a little."""
    for fps in (3, 4, 5, 8, 12, 15, 25):
        for tremble in (0.0, 5.0):  # the torso is 60 px wide
            events = _insertions(lambda t: HOLD if t < 3.0 else IN, fps, tremble)
            assert len(events) == 1 and 3.0 < events[0] <= 3.95, (fps, tremble, events)
        # A camera that sends only three new pictures a second
        assert len(_insertions(lambda t: HOLD if t < 3.0 else IN, fps, 0.0, 3.0)) == 1, fps


def test_a_hand_that_only_swings_past_the_pocket_is_silent():
    def swing(t):
        x = 355.0 - 260.0 * abs(((t / 1.6) % 2.0) - 1.0)  # past the hip and back again, 160 px a second
        return (x, 250.0), (x + 38.0, 210.0)

    for fps in (3, 5, 8, 15, 25):
        assert _insertions(swing, fps, 3.0) == [], fps


def test_item_still_visible_at_the_pocket_waits_until_it_is_gone():
    events, tr = _run([(1.5, HOLD), (4.0, IN)], 10, lambda t, inside: t < 3.5)
    assert len(events) == 1 and 3.5 <= events[0] <= 4.4, events
    assert tr.item_gone


def test_one_missed_detection_at_the_pocket_is_not_an_insertion():
    missed = []

    def item(t, inside):
        if inside and t > 2.5 and not missed:
            missed.append(t)
        return not (missed and missed[0] <= t < missed[0] + 0.34)

    events, _ = _run([(1.5, HOLD), (4.0, IN)], 10, item)
    assert missed and events == [], events


def test_a_bottle_on_the_shelf_next_to_the_hand_is_not_in_the_hand():
    """All three "item gone" events on 46 staged clips came from a bottle or box that never left the table."""
    hand = hand_point(*HOLD)
    for fps in (2, 5, 10):
        events, tr = _run([(2.0, HOLD), (3.0, IN)], fps, lambda t, inside: False, shelf=(hand[0] + 22, hand[1] + 4))
        assert len(events) == 1 and not tr.item_gone, (fps, events)
        # The same shelf, but this time an item from the hand goes into the pocket
        events, tr = _run([(2.0, HOLD), (3.0, IN)], fps, lambda t, inside: not inside, shelf=(hand[0] + 60, hand[1]))
        assert len(events) == 1 and tr.item_gone, (fps, events)


def test_item_put_back_before_the_hand_goes_to_the_pocket():
    events, tr = _run([(3.4, HOLD), (3.0, IN)], 5, lambda t, inside: t < 1.2)
    assert len(events) == 1 and not tr.item_gone, events


def test_event_waits_for_the_late_answers_of_the_video_models():
    events, tr = _run([(1.5, HOLD), (1.5, IN)], 5, lambda t, inside: not inside)
    at = tr.last_event_ts
    assert len(events) == 1 and tr.answers == 0
    tr.answered(at - 0.2)  # about pictures from before the event
    assert tr.answers == 0 and tr.active(at + 7.9) and not tr.active(at + 8.1)
    tr.answered(at)
    assert tr.active(at + 5.0)
    tr.answered(at + 1.5)  # both models have seen it: no reason to wait any longer
    assert tr.active(at + 2.4) and not tr.active(at + 2.6)


def _looks_per_second(camera_fps, every, analysis_sec):
    looks, last, free = 0, -1.0, 0.0
    for i in range(int(20 * camera_fps)):
        t = i / camera_fps
        if t >= free and look_due(last, t, every):
            looks, last, free = looks + 1, looked(last, t, every), t + analysis_sec
    return looks / 20.0


def test_load_shedding_spares_slow_cameras_and_slow_analyses():
    for camera_fps in (6, 8, 10, 12, 15, 20, 25, 30, 47, 60, 73, 100, 240):  # with 12 pictures a second there were four looks, with six only three
        for analysis_sec in (0.0, 0.05):
            assert 4.9 <= _looks_per_second(camera_fps, 0.2, analysis_sec) <= 5.1, (camera_fps, analysis_sec)
    assert _looks_per_second(30, 0.1, 0.27) >= 3.2  # every 3rd picture was 3.3 at best and 2.3 measured next to a game
    assert look_due(0.0, 1 / 30, 1 / 30) and look_due(5.0, 0.0, 0.1) and looked(5.0, 0.0, 0.1) == 0.0  # clock set back


def test_the_check_an_alarm_waits_for_goes_first():
    order, gate, worker = [], threading.Event(), AsyncTaskWorker(maxsize=2)
    worker.submit(gate.wait, 5.0)
    time.sleep(0.05)
    assert worker.submit(order.append, "a") and worker.submit(order.append, "b") and not worker.submit(order.append, "c")
    worker.submit_first(order.append, "alarm")
    gate.set()
    worker._q.join()
    worker.stop()
    assert order == ["alarm", "a", "b"]


def test_the_first_person_does_not_stop_the_live_analysis():
    from detector import ShopliftingDetector

    loaded, waits = threading.Event(), []
    fake = types.SimpleNamespace(_analysis_thread=threading.current_thread(), _closer_look_loader=None, _load_closer_look=lambda: loaded.wait(20.0))
    fake._closer_look_ready = lambda: ShopliftingDetector._closer_look_ready(fake)
    assert not fake._closer_look_ready() and not fake._closer_look_ready()  # the live analysis goes on without it
    looked = ShopliftingDetector._run_candidate_crop_check(fake, np.zeros((300, 300, 3), np.uint8), (150, 150), (50, 50, 200, 280))
    assert looked["item_found"] is False and looked["phone"] is False
    other = threading.Thread(target=lambda: waits.append(fake._closer_look_ready()))
    other.start()
    other.join(5.0)
    assert waits == [True]  # every other caller loads the models itself and waits for them
    loaded.set()
    fake._closer_look_loader.join(5.0)
    assert fake._closer_look_ready()


def test_the_models_load_with_the_first_picture_not_with_the_first_person():
    import fast_backend
    from detector import ShopliftingDetector

    new, asked, empty_shop = types.SimpleNamespace, [], np.zeros((48, 64, 3), np.uint8)
    slot = new(tracks={}, camera=None, scene=None, name="K", propagator=None, tracker=None, drawn_seq=0)
    det = new(
        _closer_look_ready=lambda: asked.append(True), _analyze_frame=lambda *a, **k: empty_shop, _turn_to=lambda slot: None, model=None, _infer_half=False,
        config=new(imgsz=320, conf_threshold=0.35, nms_iou=0.5, agnostic_nms=False), stats={"stage_ms": {}, "person_count": 0},
        _analyze_count=0, _last_candidate_ms=0.0, _frame_lock=threading.Lock(),
    )
    before, fast_backend.predict = fast_backend.predict, lambda *a, **k: []
    try:
        ShopliftingDetector._run_analysis(det, slot, empty_shop, empty_shop, 1.0)
    finally:
        fast_backend.predict = before
    assert asked == [True] and "analyze_errors" not in det.stats


def test_video_models_are_asked_again_while_the_moment_is_fresh():
    from detector import ShopliftingDetector

    new, asked = types.SimpleNamespace, []
    det = new(
        multimodal_head=new(threshold=0.6), config=new(sensitivity=0.65), calibrator=new(get_threshold_offset=lambda camera: 0.0),
        _active_camera_name="K", _profile_key="balanced", _async_temporal=False,
        _verify_candidate_multimodal=lambda state, bf, now, **k: asked.append(now) or {},
    )
    state = new(
        temp_place_hist=[], temp_norm_hist=[], last_temporal_prob=0.0, last_multimodal_prob=0.0, last_temporal_label="",
        crop_tube=[0] * 8, last_temporal_ts=10.0, insertion=InsertionTracker(), shop_crop=new(streak=0), track_id=1,
    )
    ShopliftingDetector._submit_temporal_async(det, state, {}, 10.9)
    assert asked == []  # nothing happened: about once a second is enough
    state.shop_crop.streak = 1  # the model for single pictures has just seen something
    ShopliftingDetector._submit_temporal_async(det, state, {}, 10.9)
    assert asked == [10.9]
    state.shop_crop.streak, state.insertion.last_event_ts = 0, 10.4
    ShopliftingDetector._submit_temporal_async(det, state, {}, 10.5)
    assert asked == [10.9, 10.5]


def test_video_models_let_the_skeleton_go_first_unless_an_alarm_waits():
    from detector import ShopliftingDetector

    calls, SimpleNamespace = [], types.SimpleNamespace
    fake = SimpleNamespace(temporal_verifier=SimpleNamespace(threads=SimpleNamespace(behind=calls.append)), _alarm_wait_until=0.0)
    ShopliftingDetector._pace_video_models(fake)
    fake._alarm_wait_until = time.time() + 5.0
    ShopliftingDetector._pace_video_models(fake)
    assert calls == [True, False]
    ShopliftingDetector._pace_video_models(SimpleNamespace(temporal_verifier=None, _alarm_wait_until=0.0))  # not loaded yet


def test_only_the_computing_threads_of_the_video_models_step_back():
    if os.name != "nt":
        return  # thread priorities are set on Windows only
    import ctypes

    from temporal_verifier import TemporalActionVerifier, _video_threads

    api = ctypes.WinDLL("kernel32")
    api.GetThreadPriority.argtypes = [ctypes.c_void_p]
    gate, tv = threading.Event(), None
    camera = threading.Thread(target=gate.wait, args=(30.0,), daemon=True)  # starts while the models are loading
    real = TemporalActionVerifier._load_second

    def load_second(self, path):
        camera.start()
        real(self, path)

    TemporalActionVerifier._load_second = load_second
    try:
        tv = TemporalActionVerifier()
    finally:
        TemporalActionVerifier._load_second = real
        gate.set()
    assert tv.has_second and len(tv.threads) == 2 * (_video_threads() - 1)

    def levels():
        return {api.GetThreadPriority(h) for h in tv.threads._handles}

    assert levels() == {0}
    tv.threads.behind(True)
    assert levels() == {-1}
    crops = [np.full((112, 112, 3), 90, np.uint8)] * 16
    slow = tv.predict(crops)[1]
    tv.threads.behind(False)
    assert levels() == {0} and tv.predict(crops)[1] == slow


def test_hand_that_never_was_outside_is_silent():
    events, _ = _run([(5.0, IN)], 5, lambda t, inside: False)
    assert events == []


def test_a_face_or_a_body_that_fills_the_webcam_is_a_closeup():
    from detector import ShopliftingDetector

    frame = np.zeros((480, 640, 3), np.uint8)
    close = ShopliftingDetector._is_closeup_portrait
    assert close(None, frame, (180, 0, 470, 478))  # head at the top, body cut off below
    assert close(None, frame, (200, 20, 460, 470))  # face and shoulders
    assert close(None, frame, (240, 2, 520, 476))  # standing right at the lens, head to feet
    assert close(None, frame, (102, 225, 541, 480))  # sitting at the desk, wall above the head
    assert close(None, frame, (204, 7, 469, 477))  # standing at this webcam, putting a hand in the pocket
    assert not close(None, frame, (260, 80, 380, 400))  # somebody farther down a store aisle
    assert not close(None, frame, (40, 90, 160, 300))


def test_cut_off_shoulders_never_count_as_a_clear_view():
    tr = InsertionTracker()
    kps, conf = _pose(*HOLD)
    tr.update(1.0, kps, conf, BOX)
    assert tr.clear_view
    conf[[5, 6]] = 0.1  # the user's hoodie-pocket video: the picture ends below the shoulders
    tr.update(1.2, kps, conf, BOX)
    assert not tr.clear_view


# Joints from the user's clip (2026-12-23 16:39): so close to the camera that head and shoulders are above the picture.
CUT_BOX = (0, 0, 640, 470)


def _cut_pose(r_elbow, r_wrist, hips=((552, 406), (362, 385))):
    kps, conf = np.zeros((17, 2), np.float32), np.zeros(17, np.float32)
    for i, p in {8: r_elbow, 10: r_wrist, 11: hips[0], 12: hips[1]}.items():
        kps[i], conf[i] = p, 0.9
    return kps, conf


CUT_OUT = ((150, 110), (110, 235), ((457, 390), (263, 384)))  # item held beside the body
CUT_IN = ((335, 75), (277, 198))  # hand in the side pocket
CUT_HANGING = ((194, 119), (204, 312), ((490, 356), (277, 352)))  # arm hanging down next to the pocket


def test_hand_in_the_pocket_is_seen_without_shoulders():
    for pose, want in ((CUT_OUT, "out"), (CUT_IN, "in"), (CUT_HANGING, "")):
        kps, conf = _cut_pose(*pose)
        assert cut_view_hand(hand_point(pose[1], pose[0]), pose[1], pose[0], kps, conf, CUT_BOX) == want, pose
    # Hoodie clip 1b68fd09 at 5.0 s: shoulders gone, forearm nearly upright, left hand in the pocket.
    kps, conf = np.zeros((17, 2), np.float32), np.zeros(17, np.float32)
    for i, p in {7: (559, 85), 9: (551, 230), 11: (461, 376), 12: (268, 373)}.items():
        kps[i], conf[i] = p, 0.9
    wrist, elbow = (551.0, 230.0), (559.0, 85.0)
    assert cut_view_hand(hand_point(wrist, elbow), wrist, elbow, kps, conf, (120, 0, 606, 471)) == "in"
    kps, conf = _cut_pose(*CUT_IN)
    hand = hand_point(CUT_IN[1], CUT_IN[0])
    assert cut_view_hand(hand, CUT_IN[1], CUT_IN[0], kps, conf, (0, 90, 640, 470)) is None  # head is in the picture
    kps[6], conf[6] = (400, 5), 0.8
    assert cut_view_hand(hand, CUT_IN[1], CUT_IN[0], kps, conf, CUT_BOX) is None  # shoulder visible: normal rules


def test_every_new_reach_into_the_pocket_is_an_event_of_its_own():
    for fps in (3, 5, 10):
        tr, t, events = InsertionTracker(), 0.0, []
        for _ in range(3):
            for seconds, pose in ((2.0, CUT_OUT), (2.0, CUT_IN), (2.0, CUT_HANGING)):
                for _ in range(int(seconds * fps)):
                    t += 1.0 / fps
                    arrived = tr.update(t, *_cut_pose(*pose), CUT_BOX)
                    if tr.check_xy is not None and tr.note_item(False, t) and arrived:
                        events.append(round(t, 1))
        assert len(events) == 3, (fps, events)
        assert all(abs(e - 6.0 * i - 2.0) <= 0.9 for i, e in enumerate(events)), (fps, events)


def _inp(**kw):
    base = dict(
        now=10.0, s_score=0.1, n_score=0.5, s_peak=0.1, shop_ema=0.1, hist_len=3, t_shop=0.1, t_place=0.0, mm_p=None,
        mm_thr=0.63, veto_placing=False, rule_alert=False, bag_alert=False, skel_prob=0.1, skel_hard_neg=False,
        run_shop_now=False, cooldown_ok=True, phone_ok=True, own_ok=True, in_cashier=False, near_shelf=True,
        sensitivity=0.65, conf_t=0.60,
    )
    return DecisionInputs(**{**base, **kw})


def test_insertion_needs_the_item_gone_or_the_video_model():
    assert insertion_confirmed(_inp(inserted=True, item_gone=True))
    assert insertion_confirmed(_inp(inserted=True, t_shop=0.9))
    assert not insertion_confirmed(_inp(inserted=True, t_shop=0.60, mm_p=0.672))
    assert insertion_confirmed(_inp(inserted=True, t_shop=0.556, mm_p=0.825))
    assert not insertion_confirmed(_inp(inserted=True, t_shop=0.68, mm_p=0.803))  # ordinary shopper on a crowded camera
    assert held_back(_inp(only_approach=True), "multimodal") and not held_back(_inp(), "multimodal")
    assert not held_back(_inp(only_approach=True), INSERT_TRIGGER)
    assert not insertion_confirmed(_inp(inserted=True))
    assert not insertion_confirmed(_inp(item_gone=True, t_shop=0.9))
    assert not insertion_confirmed(_inp(inserted=True, item_gone=True, in_cashier=True))
    assert insertion_confirmed(_inp(inserted=True, item_gone=True, cooldown_ok=False))  # a panel note seconds ago
    assert not insertion_confirmed(_inp(inserted=True, item_gone=True, alarm_ok=False))  # the phone has just rung
    assert not insertion_confirmed(_inp(inserted=True, item_gone=True, learned=0.2))
    assert alert_level(INSERT_TRIGGER, {}, 0.60) == "alarm"


def test_insertion_with_only_the_temporal_model_leaning_is_a_panel_note():
    lean = dict(inserted=True, t_shop=0.55, mm_p=0.35)
    assert insertion_suspected(_inp(**lean)) and not insertion_confirmed(_inp(**lean))
    # This webcam is a close-up even while a real pocket theft is acted out: hips in view, the note still goes.
    assert insertion_suspected(_inp(**{**lean, "closeup": True, "hips_seen": True}))
    assert insertion_confirmed(_inp(inserted=True, t_shop=0.9, closeup=True, hips_seen=True))
    assert insertion_confirmed(_inp(inserted=True, item_gone=True, closeup=True, hips_seen=True))
    # A face or a seated desk shot has no hips: that is not a pocket.
    assert not insertion_suspected(_inp(**{**lean, "closeup": True, "hips_seen": False}))
    assert not insertion_confirmed(_inp(inserted=True, t_shop=0.9, closeup=True, hips_seen=False))
    assert not insertion_confirmed(_inp(inserted=True, item_gone=True, closeup=True, hips_seen=False))
    assert alert_level(INSERT_LEAN_TRIGGER, {"t_mean": 0.41, "t_checks": 3}, 0.60) == "suspect"
    for no in (dict(t_shop=0.4), dict(inserted=False), dict(t_place=0.7), dict(in_cashier=True), dict(cooldown_ok=False), dict(phone_ok=False)):
        assert not insertion_suspected(_inp(**{**lean, **no})), no
    assert not held_back(_inp(only_approach=True), INSERT_LEAN_TRIGGER)
    # The second model agrees a moment after the note: the phone still rings.
    assert insertion_confirmed(_inp(**{**lean, "mm_p": 0.83, "cooldown_ok": False}))


def _scene(dx):
    rng = np.random.RandomState(3)
    img = cv2.resize(rng.randint(40, 90, (30, 40, 3), np.uint8), (640, 480), interpolation=cv2.INTER_CUBIC)
    body = cv2.resize(rng.randint(60, 230, (24, 8, 3), np.uint8), (120, 360), interpolation=cv2.INTER_CUBIC)
    img[100:460, 200 + dx:320 + dx] = body
    return img


def _person(dx, now, prop):
    kps = np.array([[210 + dx + (i % 4) * 30, 120 + i * 18] for i in range(17)], np.float32)
    ov = {"activity": "Normal", "status": "Normal", "state": "normal", "kps": kps, "kcf": np.full(17, 0.9, np.float32), "pocket": None}
    prop.update([{"track_id": 1, "bbox": (200 + dx, 100, 320 + dx, 460), "label": "", "color": (0, 255, 0), "confirmed": False, "overlay": ov}], now)
    return kps


def test_skeleton_follows_the_picture_between_slow_detections():
    prop = LightweightBoxPropagator()
    prop.note_frame(_scene(0), 1.0)
    start = _person(0, 1.0, prop)
    for k in range(1, 21):  # 0.8 s without a new detection, person walks 80 px
        out = prop.propagate(1.0 + k * 0.04, 640, 480, frame=_scene(4 * k))
        assert len(out) == 1
    err = np.abs(out[0]["overlay"]["kps"] - (start + [80, 0]))
    assert float(np.median(err)) < 8.0, err


def test_two_people_keep_their_own_skeletons():
    """Everybody is followed in one call: one person walks 80 px, the other one stands still."""
    other = cv2.resize(np.random.RandomState(9).randint(60, 230, (24, 8, 3), np.uint8), (120, 360), interpolation=cv2.INTER_CUBIC)

    def scene(dx):
        img = _scene(dx)
        img[100:460, 480:600] = other
        return img

    def person(tid, x):
        kps = np.array([[x + 10 + (i % 4) * 30, 120 + i * 18] for i in range(17)], np.float32)
        kps[3] = 0.0  # a joint the network did not find stays "not found"
        return {"track_id": tid, "bbox": (x, 100, x + 120, 460), "label": "", "color": (0, 255, 0), "confirmed": False,
                "overlay": {"kps": kps, "kcf": np.full(17, 0.9, np.float32), "pocket": None}}

    prop = LightweightBoxPropagator()
    prop.note_frame(scene(0), 1.0)
    people = [person(1, 200), person(2, 480)]
    prop.update(people, 1.0)
    for k in range(1, 21):
        out = {p["track_id"]: p for p in prop.propagate(1.0 + k * 0.04, 640, 480, frame=scene(4 * k))}
    for tid, moved, limit in ((1, 80.0, 8.0), (2, 0.0, 1.0)):
        start, now = people[tid - 1]["overlay"]["kps"], out[tid]["overlay"]["kps"]
        found = np.arange(17) != 3
        assert np.median(np.abs(now[found] - (start[found] + [moved, 0.0]))) < limit and not now[3].any()
        assert abs(out[tid]["bbox"][0] - people[tid - 1]["bbox"][0] - moved) < limit + 1


def test_one_missed_detection_keeps_the_skeleton_then_it_expires():
    prop = LightweightBoxPropagator()
    _person(0, 1.0, prop)
    prop.update([], 1.2)
    assert len(prop.propagate(1.3, 640, 480)) == 1
    assert prop.propagate(3.5, 640, 480) == []
    prop2 = LightweightBoxPropagator()  # same person under a new id: no ghost next to the new skeleton
    _person(0, 1.0, prop2)
    prop2.update([{"track_id": 2, "bbox": (205, 100, 325, 460), "label": "", "color": (0, 255, 0), "confirmed": False}], 1.2)
    assert [c["track_id"] for c in prop2.propagate(1.25, 640, 480)] == [2]


def _vec(seed, base=None, noise=0.0):
    rng = np.random.RandomState(seed)
    v = rng.randn(512) if base is None else base / np.linalg.norm(base) * np.sqrt(512) + noise * rng.randn(512)
    return v.astype(np.float32)


def _like(base, cosine, seed=3):
    """A movement with exactly this similarity to `base`."""
    unit, other = base / np.linalg.norm(base), _vec(seed)
    other = other - (other @ unit) * unit
    return (cosine * unit + np.sqrt(1.0 - cosine**2) * other / np.linalg.norm(other)).astype(np.float32)


def test_verdict_counts_at_once_only_for_similar_movements_and_survives_restart():
    with tempfile.TemporaryDirectory() as td:
        cal = StoreAutoCalibrator(Path(td) / "c", Path(td) / "a")
        wrong, right = _vec(1), _vec(2)
        cal.memory.remember("w", "Kamera 1", wrong)
        cal.memory.remember("r", "Kamera 1", right)
        assert cal.memory.shift("Kamera 1", wrong) == 0.0  # not judged yet
        cal = StoreAutoCalibrator(Path(td) / "c", Path(td) / "a")  # restart before the verdict arrives
        cal.record_verdict("w", "false_alarm")
        cal.record_verdict("r", "confirmed")
        near = _vec(5, wrong, 0.1)
        assert cal.memory.shift("Kamera 1", near) >= 0.19
        assert cal.memory.shift("Kamera 1", _vec(6, right, 0.1)) <= -0.07
        assert cal.memory.shift("Kamera 1", _vec(9)) == 0.0
        assert cal.memory.shift("Kamera 2", near) == 0.0
        assert cal.memory.counts("Kamera 1") == (1, 1)
        for i in range(40):  # many wrong verdicts never add up beyond the limit
            cal.memory.remember(f"x{i}", "Kamera 1", wrong)
            cal.record_verdict(f"x{i}", "false_alarm")
        assert cal.memory.shift("Kamera 1", near) <= VerdictMemory.MAX_TIGHTEN
        assert cal.memory.shift("Kamera 1", _vec(9)) == 0.0
        cal.record_verdict("w", "confirmed")
        assert cal.memory.verdict_of("w") == 1  # a corrected verdict replaces the old one
        cal.reset()
        assert cal.memory.shift("Kamera 1", near) == 0.0


def test_a_mark_counts_in_this_store_only_and_may_come_before_the_movement():
    with tempfile.TemporaryDirectory() as td:
        def store(name):
            return StoreAutoCalibrator(Path(td) / name / "c", Path(td) / name / "a")

        here, elsewhere, moved = store("a"), store("b"), _vec(1)
        here.memory.expect("w", "Kasa")
        assert here.memory.verdict_of("w") is None
        here.record_verdict("w", "false_alarm")  # somebody is faster than the video model
        assert here.memory.counts("Kasa") == (1, 0) and here.memory.shift("Kasa", moved) == 0.0
        here.memory.remember("w", "Kasa", moved)
        assert here.memory.shift("Kasa", moved) == VerdictMemory.MAX_TIGHTEN
        here.memory.expect("x", "Kasa")
        here.memory.remember("x", "Kasa", None)  # the video model had no answer: nothing to learn from
        assert not here.memory.learn("x", 0) and here.memory.counts("Kasa") == (1, 0)
        assert store("a").memory.shift("Kasa", moved) == VerdictMemory.MAX_TIGHTEN
        assert elsewhere.memory.counts("Kasa") == (0, 0) and elsewhere.memory.shift("Kasa", moved) == 0.0


def test_only_the_wrong_marks_of_the_older_version_are_kept():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "verdict_memory.json"
        now = VerdictMemory(path)
        for i, label in enumerate((0, 1, None)):
            now.remember(f"a{i}", "Kasa", _vec(i))
            if label is not None:
                now.learn(f"a{i}", label)
        assert VerdictMemory(path).counts("Kasa") == (1, 1)
        path.write_text(path.read_text(encoding="utf-8").replace('"version": 2', '"version": 1'), encoding="utf-8")
        old = VerdictMemory(path)  # it had stored what the person did before the act
        assert old.counts("Kasa") == (1, 0) and old.shift("Kasa", _vec(0)) == VerdictMemory.MAX_TIGHTEN
        assert old.shift("Kasa", _vec(1)) == 0.0 and not old.learn("a2", 1)


def test_the_nearest_example_decides():
    with tempfile.TemporaryDirectory() as td:
        memory, wrong = VerdictMemory(Path(td) / "m.json"), _vec(1)
        right = _like(wrong, 0.92)  # a crowded store camera: a theft and a false alert can be this close
        for name, vec, label in (("w", wrong, 0), ("r", right, 1)):
            memory.remember(name, "Kasa", vec)
            memory.learn(name, label)
        assert memory.shift("Kasa", wrong) == VerdictMemory.MAX_TIGHTEN and memory.shift("Kasa", right) == -VerdictMemory.MAX_RELAX
        assert memory.shift("Kasa", _like(wrong, 0.945, 4)) == VerdictMemory.MAX_TIGHTEN
        assert 0.0 < memory.shift("Kasa", _like(wrong, 0.93, 4)) < SAME_MOVEMENT
        assert memory.shift("Kasa", _like(wrong, 0.91, 4)) == 0.0


def test_what_a_mark_leaves_of_the_next_alert():
    lean, sure = _inp(inserted=True, t_shop=0.55, mm_p=0.35), _inp(inserted=True, t_shop=0.75, mm_p=0.95)
    gone, steady, same = _inp(inserted=True, item_gone=True), _inp(t_mean=0.80, t_checks=3), VerdictMemory.MAX_TIGHTEN
    for learned in (-0.08, 0.0, 0.10, 0.19):  # like a confirmed theft, like nothing known, similar to a false alert
        assert level_after_verdicts(lean, INSERT_LEAN_TRIGGER, "suspect", learned) == "suspect", learned
    for inp, trigger, little, more in ((sure, INSERT_TRIGGER, 0.10, 0.15), (gone, INSERT_TRIGGER, 0.10, 0.15), (steady, "temporal_sustained", 0.07, 0.10)):
        assert level_after_verdicts(inp, trigger, "alarm", little) == "alarm", trigger
        assert level_after_verdicts(inp, trigger, "alarm", more) == "suspect", trigger  # not certain any more, still reported
        assert level_after_verdicts(inp, trigger, "alarm", same) is None, trigger
    assert level_after_verdicts(lean, INSERT_LEAN_TRIGGER, "suspect", same) is None
    assert level_after_verdicts(sure, "exit_without_checkout", "alarm", same) == "alarm"
    # A note that came early because the person already moved like a confirmed theft. Taking it back lost a real theft.
    early = _inp(s_peak=0.71, shop_ema=0.56, learned=-0.05)
    assert level_after_verdicts(early, "visual_persistent", "suspect", -0.005) == "suspect"


def _raising(td, before_answer=lambda: None):
    """A detector that only raises alerts, what it sent, and a way to make it raise one about a given movement."""
    from detector import ShopliftingDetector

    new, sent, asked = types.SimpleNamespace, [], []

    def emit(**alert):
        sent.append(alert)
        return {"id": f"u{len(sent)}"}

    def look(pictures):
        before_answer()
        asked.append(len(pictures))
        return "", 0.0, 0.0, pictures[0]

    det = new(
        _profile_key="balanced", _active_camera_name="Kasa", config=new(camera_name="Kasa"), camera=None, _camera_alert_times={},
        calibrator=StoreAutoCalibrator(Path(td) / "c", Path(td) / "a"), stats={}, _logger=logging.getLogger("ghost.test"),
        _emit_alert=emit, _pace_video_models=lambda: None, _load_aux_once=lambda: None, _async_temporal=False, _alarm_wait_until=0.0,
        _temporal_worker=AsyncTaskWorker(), temporal_verifier=new(available=True, predict_with_embedding=look), asked=asked,
    )
    det._movement_trace = lambda tube, spare: ShopliftingDetector._movement_trace(det, tube, spare)
    det._keep_picture = ShopliftingDetector._keep_picture

    def alert(now, movement, level="suspect", trigger=INSERT_LEAN_TRIGGER, pictures=8, last=None, **evidence):
        state = new(crop_tube=[movement] * pictures, last_emb_512=last, silenced_at=-1e9, alert_shown_until=now + 4.0)
        cam = det._active_camera_name
        before = det._camera_alert_times.get(cam)
        det._camera_alert_times[cam] = (now, now if level == "alarm" else (before or (0.0, float("-inf")))[1])
        inp = _inp(**{**dict(now=now, inserted=True, t_shop=0.75, mm_p=0.95), **evidence})
        ShopliftingDetector._raise_alert(
            det, state, inp, trigger, before, level=level, frame=np.zeros((4, 4, 3), np.uint8),
            tube=list(state.crop_tube), spare=state.last_emb_512, camera_name=cam, camera=det.camera, at=now,
        )
        return state

    return det, sent, alert


def test_every_alert_leaves_a_movement_a_mark_can_teach():
    with tempfile.TemporaryDirectory() as td:
        det, sent, alert = _raising(td)
        memory = det.calibrator.memory
        alert(10.0, _vec(1), pictures=1)  # before the video model has ever looked at this person
        assert det.asked == [4] and memory.learn("u1", 0) and memory.shift("Kasa", _vec(1)) == VerdictMemory.MAX_TIGHTEN
        alert(30.0, _vec(2), last=_vec(3))  # its last answer shows what they did before the act
        assert memory.learn("u2", 1) and memory.shift("Kasa", _vec(2)) < 0.0 and memory.shift("Kasa", _vec(3)) == 0.0
        det.temporal_verifier = None
        alert(50.0, _vec(4), last=_vec(5))  # better than nothing
        assert memory.learn("u3", 1) and memory.shift("Kasa", _vec(5)) < 0.0
        det._profile_key = "eco"  # old computer, no video model: goes out as ever
        alert(70.0, _vec(1))
        assert len(sent) == 4 and not memory.learn("u4", 0)


def test_a_movement_called_wrong_stays_silent_and_holds_nobody_back():
    never = float("-inf")
    with tempfile.TemporaryDirectory() as td:
        det, sent, alert = _raising(td)
        wrong = _vec(1)
        alert(10.0, wrong)
        det.calibrator.record_verdict("u1", "false_alarm")
        state = alert(40.0, wrong)
        assert len(sent) == 1 and state.silenced_at == 40.0 and state.alert_shown_until < 0.0 and det.stats["learned_skips"] == 1
        assert det._camera_alert_times["Kasa"] == (10.0, never)  # as if nothing had been raised
        alert(60.0, wrong, level="alarm", trigger=INSERT_TRIGGER)
        assert len(sent) == 1 and det._camera_alert_times["Kasa"] == (10.0, never)
        alert(61.0, _vec(2))  # somebody does something else right after it
        assert len(sent) == 2 and sent[1]["level"] == "suspect" and sent[1]["camera_name"] == "Kasa"
        alert(80.0, _like(wrong, 0.93), level="alarm", trigger=INSERT_TRIGGER, mm_p=0.86)  # similar, not the same
        assert len(sent) == 3 and sent[2]["level"] == "suspect" and det._camera_alert_times["Kasa"] == (80.0, never)
        alert(99.0, wrong, level="alarm", trigger="exit_without_checkout")
        assert len(sent) == 4 and sent[3]["level"] == "alarm"
        det._active_camera_name = "Reyon"  # nobody called anything wrong there
        alert(120.0, wrong)
        assert len(sent) == 5 and det.stats["learned_skips"] == 2


def test_an_alert_waits_for_the_comparison_only_a_moment():
    import detector

    answer, usual = threading.Event(), detector.TRACE_WAIT_SEC
    detector.TRACE_WAIT_SEC = 0.3
    try:
        with tempfile.TemporaryDirectory() as td:
            det, sent, alert = _raising(td, before_answer=lambda: answer.wait(20.0))
            memory, det._async_temporal = det.calibrator.memory, True
            alert(10.0, _vec(1))
            assert len(sent) == 1  # nothing was called wrong here: no waiting
            assert memory.learn("u1", 0)  # marked before the video model has answered
            answer.set()
            det._temporal_worker._q.join()
            assert memory.shift("Kasa", _vec(1)) == VerdictMemory.MAX_TIGHTEN

            answer.clear()  # busy computer
            det.camera = types.SimpleNamespace(snapshot_ring_buffer_before=lambda at, seconds: [(at - seconds, "earlier")])
            det.config.clip_pre_seconds = 5
            alert(40.0, _vec(2))
            assert len(sent) == 1 and det._alarm_wait_until > time.time() - 1.0
            end = time.time() + 10.0
            while len(sent) < 2 and time.time() < end:
                time.sleep(0.02)
            assert len(sent) == 2 and 0.0 < sent[1]["at"] <= time.time() - 0.25  # the video starts where the act was
            assert sent[1]["before"] == [(sent[1]["at"] - 5.0, "earlier")]
            answer.set()
            det._temporal_worker._q.join()
            assert len(sent) == 2 and memory.learn("u2", 1) and memory.shift("Kasa", _vec(2)) < 0.0

            alert(70.0, _vec(1))
            det._temporal_worker._q.join()
            time.sleep(0.5)
            assert len(sent) == 2 and det.stats["learned_skips"] == 1  # not sent when the waiting time is over either
            det._temporal_worker.stop()
    finally:
        detector.TRACE_WAIT_SEC = usual


def _old_clip(path):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (320, 240))
    for i in range(24):
        w.write(np.full((240, 320, 3), 40 + i * 5, np.uint8))
    w.release()


def test_clips_are_rewritten_for_browsers():
    from ops_runtime import ensure_browser_mp4, find_ffmpeg, plays_in_browser

    if not find_ffmpeg():
        print("ffmpeg yok, atlandi")
        return
    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "klip.mp4"
        _old_clip(clip)
        assert not plays_in_browser(clip)
        assert ensure_browser_mp4(clip) and plays_in_browser(clip)
        cap = cv2.VideoCapture(str(clip))
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 24
        cap.release()
        assert [p.name for p in Path(td).iterdir()] == ["klip.mp4"]
        bad = Path(td) / "bozuk.mp4"
        bad.write_bytes(b"x" * 2000)
        assert not ensure_browser_mp4(bad) and bad.read_bytes() == b"x" * 2000


def test_quick_clip_comes_before_the_full_one():
    from ops_runtime import ClipRecorderQueue

    q = ClipRecorderQueue(max_workers=1)
    frame = np.full((240, 320, 3), 90, np.uint8)
    with tempfile.TemporaryDirectory() as td:
        now = time.time()
        order = []
        q.submit(
            event={"id": "1", "timestamp": "", "camera_name": "K"}, pre_frames=[(now - 2 + i / 8, frame) for i in range(16)],
            out_path=Path(td) / "tam.mp4", alert_ts=now, post_seconds=3.0, clip_fps=8.0,
            get_post_frames=lambda ts: [(ts + i / 8, frame) for i in range(1, int((time.time() - ts) * 8) + 1)],
            on_finish=lambda ev: order.append(("tam", ev["video_status"], time.time() - now)),
            quick_path=Path(td) / "kisa.mp4", quick_post_seconds=1.0,
            on_quick=lambda p: order.append(("kisa", bool(p and p.is_file()), time.time() - now)),
        )
        end = time.time() + 30
        while len(order) < 2 and time.time() < end:
            time.sleep(0.05)
    q.stop()
    assert [(o[0], o[1]) for o in order] == [("kisa", True), ("tam", "ready")], order


def test_videos_of_quick_alerts_do_not_wait_for_each_other():
    from ops_runtime import ClipRecorderQueue

    q = ClipRecorderQueue(max_workers=4)
    frame, order = np.full((120, 160, 3), 90, np.uint8), []
    with tempfile.TemporaryDirectory() as td:
        now = time.time()
        for k in range(4):
            q.submit(
                event={"id": str(k), "timestamp": "", "camera_name": "K"}, pre_frames=[(now - 1 + i / 8, frame) for i in range(8)],
                out_path=Path(td) / f"tam{k}.mp4", alert_ts=now, post_seconds=5.0, clip_fps=8.0,
                get_post_frames=lambda ts: [(ts + i / 8, frame) for i in range(1, 40)],
                on_finish=lambda ev: order.append("tam"),
                quick_path=Path(td) / f"kisa{k}.mp4", quick_post_seconds=0.3, on_quick=lambda p: order.append("kisa"),
            )
        end = time.time() + 40
        while len(order) < 8 and time.time() < end:
            time.sleep(0.05)
    q.stop()
    assert order == ["kisa"] * 4 + ["tam"] * 4, order


def test_a_video_written_late_shows_the_same_seconds():
    from ops_runtime import ClipRecorderQueue

    q, picture, act = ClipRecorderQueue(max_workers=1), np.zeros((4, 4, 3), np.uint8), time.time() - 6.0
    asked, written, done = [], [], threading.Event()

    def write(job, path, pairs, seconds):
        written.append([round(ts - act, 2) for ts, _ in pairs])
        return 8, "none"

    def camera(since):
        asked.append(since)
        first = 1 if len(asked) == 1 else 8  # it forgot some while the short video was written
        return [(act + k / 4, picture) for k in range(first, first + 28)]

    q._write_clip = write
    q.submit(
        event={"id": "1"}, pre_frames=[(act, picture)], out_path=Path("tam.mp4"), alert_ts=act, post_seconds=5.0, clip_fps=8.0,
        get_post_frames=camera, on_finish=lambda ev: done.set(), quick_path=Path("kisa.mp4"), on_quick=lambda p: None,
    )
    assert done.wait(10.0)
    q.stop()
    assert written == [[k / 4 for k in range(1, 9)], [k / 4 for k in range(1, 21)]], written


class _FakeRequests(types.ModuleType):
    """`video_status`: answer to sendVideo, or a list with one answer per try (None = no connection)."""

    def __init__(self, video_status=200):
        super().__init__("requests")
        self.calls, self.video_status = [], list(video_status) if isinstance(video_status, (list, tuple)) else [video_status]

    def post(self, url, **kw):
        self.calls.append((url.rsplit("/", 1)[1], kw))
        status = 200
        if url.endswith("sendVideo"):
            status = self.video_status.pop(0) if len(self.video_status) > 1 else self.video_status[0]
        if status is None:
            raise OSError("no connection")
        return types.SimpleNamespace(status_code=status, json=lambda: {"parameters": {"retry_after": 0}})


def _telegram(clip, status=200, level="alarm", **kw):
    import app_storage

    event = {"timestamp": "t", "camera_name": "K", "confidence": 80, "reason": "r", "level": level}
    fake, old = _FakeRequests(status), sys.modules.get("requests")
    sys.modules["requests"] = fake
    try:
        app_storage.send_telegram_alert_async("1:TEST", "42000", event, video_path=clip, reply_markup="{}", **kw).join(10)
    finally:
        if old is not None:
            sys.modules["requests"] = old
        else:
            sys.modules.pop("requests")
    return fake.calls


def test_telegram_gets_one_video_and_never_a_photo():
    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "k.mp4"
        clip.write_bytes(b"0" * 100)
        sent = _telegram(clip)
        assert [c[0] for c in sent] == ["sendVideo"] and sent[0][1]["data"]["reply_markup"] == "{}"
        assert [c[0] for c in _telegram(clip, 413)] == ["sendVideo", "sendMessage"]
        assert [c[0] for c in _telegram(None)] == ["sendMessage"]
        assert _telegram(clip, hint="Az mesaj")[0][1]["data"]["caption"].endswith("ℹ️ Az mesaj")


def test_a_note_comes_without_a_sound_and_only_to_the_owner():
    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "k.mp4"
        clip.write_bytes(b"0" * 100)
        for level, readers in (("alarm", ["42000", "43000"]), ("suspect", ["42000"])):
            video = [kw["data"] for _, kw in _telegram(clip, level=level, extra_chat_ids="43000")]
            text = [kw["json"] for _, kw in _telegram(None, level=level, extra_chat_ids="43000")]
            assert [m["chat_id"] for m in video] == [m["chat_id"] for m in text] == readers, level
            assert [m.get("disable_notification") for m in video] == ["true" if level == "suspect" else None] * len(readers)
            assert [m.get("disable_notification") for m in text] == [True if level == "suspect" else None] * len(readers)


def test_telegram_video_is_sent_again_after_a_lost_connection():
    import app_storage

    waits, app_storage.TELEGRAM_RETRY_SEC = app_storage.TELEGRAM_RETRY_SEC, (0.0, 0.0)
    try:
        with tempfile.TemporaryDirectory() as td:
            clip = Path(td) / "k.mp4"
            clip.write_bytes(b"0" * 100)
            assert [c[0] for c in _telegram(clip, [None, 429, 200])] == ["sendVideo"] * 3
            assert [c[0] for c in _telegram(clip, [502, 200])] == ["sendVideo"] * 2
            assert [c[0] for c in _telegram(clip, [None])] == ["sendVideo"] * 3 + ["sendMessage"]
    finally:
        app_storage.TELEGRAM_RETRY_SEC = waits


def test_crop_model_confirms_the_moment_the_hand_goes_in():
    # Acted-out thefts right in front of the camera: crop average 0.47 to 0.60, video models 0.02 to 0.14
    seen = dict(inserted=True, arrived=True, shop_ema=0.53, t_shop=0.05, mm_p=0.12)
    assert insertion_suspected(_inp(**seen)) and not insertion_confirmed(_inp(**seen))
    assert insertion_suspected(_inp(**{**seen, "cooldown_ok": False}))  # again right after an alert
    for no in (dict(shop_ema=0.36), dict(arrived=False), dict(note_ok=False), dict(closeup=True), dict(in_cashier=True)):
        assert not insertion_suspected(_inp(**{**seen, **no})), no
    assert not insertion_suspected(_inp(**{**seen, "closeup": True, "hips_seen": False}))
    assert insertion_suspected(_inp(**{**seen, "phone_ok": False}))  # the item is the phone that was looked at a moment ago


def _reach(item=None, seconds=3.0, fps=5, way=((520, 250), (352, 352)), poster=False, first=2, start=0.0, watch=None):
    """Somebody in dark clothes moves the right hand along `way` and leaves it there; `item` = colour of what it holds.

    `first`: so many pictures show the place before anybody is there."""
    watch, noise = watch or HandWatch(), np.random.default_rng(3)
    for i in range(-first, int(seconds * fps)):
        t = start + i / fps
        picture = np.full((480, 640, 3), (205, 208, 212), np.uint8)
        cv2.rectangle(picture, (0, 400), (640, 480), (90, 120, 150), -1)
        if poster:
            cv2.rectangle(picture, (400, 170), (640, 330), (60, 60, 200), -1)
        people = ((), ())
        if i >= 0:
            cloth, skin = (52, 40, 36), (120, 150, 200)
            wrist = np.array(way[0], float) + min(1.0, t - start) * (np.array(way[1], float) - way[0])
            elbow, kps, conf = (395.0, 255.0), np.zeros((17, 2), np.float32), np.full(17, 0.9, np.float32)
            points = {5: (270, 170), 6: (370, 170), 7: (245, 255), 8: elbow, 9: (240, 340), 10: wrist, 11: (285, 360), 12: (355, 360), 13: (285, 455), 14: (355, 455)}
            points.update({k: (320, 100) for k in range(5)})
            for k, p in points.items():
                kps[k] = p
            conf[15:] = 0.0
            cv2.rectangle(picture, (260, 150), (380, 470), cloth, -1)
            cv2.circle(picture, (320, 100), 38, skin, -1)
            for side in (0, 1):
                w, e = kps[9 + side], kps[7 + side]
                arm = float(np.hypot(*(w - e)))
                hand = w + 0.30 * (w - e)
                for a, b in ((kps[5 + side], e), (e, w)):
                    cv2.line(picture, tuple(map(int, a)), tuple(map(int, b)), cloth, 26)
                if side == 1 and item is not None:
                    half = 0.40 * arm
                    cv2.rectangle(picture, tuple(map(int, hand - half)), tuple(map(int, hand + half)), item, -1)
                cv2.circle(picture, tuple(map(int, hand)), int(0.22 * arm), skin, -1)
            people = ((1,), ((200, 55, 560, 475),))
        picture = np.clip(picture + noise.normal(0, 2.0, picture.shape), 0, 255).astype(np.uint8)
        watch.add("cam", t, picture, *people, *((kps[None], conf[None]) if i >= 0 else ()))
    return watch, t


def test_a_hand_that_carries_something_is_not_empty():
    for fps in (3, 5, 8):
        watch, t = _reach(fps=fps)
        assert watch.empty("cam", 1, t), fps
        for colour in ((200, 90, 30), (250, 250, 250), (60, 170, 60), (20, 20, 220)):
            watch, t = _reach(item=colour, fps=fps)
            assert not watch.empty("cam", 1, t), (fps, colour)
    watch, t = _reach()
    assert not watch.empty("cam", 2, t) and not watch.empty("other", 1, t)  # nobody has looked at these hands
    watch, t = _reach(seconds=0.5)
    assert not watch.empty("cam", 1, t)  # too short to tell
    # What shows up right after the hands were found empty is the light or a new background, unless it stays.
    watch, t = _reach()
    assert watch.empty("cam", 1, t)
    stays = dict(item=(200, 90, 30), way=((352, 352), (352, 352)), first=0)
    watch, t = _reach(**stays, seconds=0.6, start=t + 0.2, watch=watch)
    assert watch.empty("cam", 1, t)
    watch, t = _reach(**stays, seconds=1.0, start=t + 0.2, watch=watch)
    assert not watch.empty("cam", 1, t)
    # The next video, or the camera was away: nothing of before counts.
    watch, t = _reach(item=(200, 90, 30))
    watch, t = _reach(start=t + 10.0, watch=watch)
    assert watch.empty("cam", 1, t) and len(watch.scenes["cam"].looks) == 17
    watch.add("cam", t + 100.0, np.zeros((480, 640, 3), np.uint8))
    assert len(watch.scenes) == 1 and not watch.empty("cam", 1, t + 100.0)


def test_what_hangs_behind_a_hand_is_learned_while_nobody_is_there():
    still = dict(way=((520, 250), (520, 250)), poster=True)
    watch, t = _reach(**still, first=0)
    assert not watch.empty("cam", 1, t)  # red all around the hand, and nobody knows why
    watch, t = _reach(**still)
    assert watch.empty("cam", 1, t)
    watch, t = _reach(**still, item=(200, 90, 30))
    assert not watch.empty("cam", 1, t)


def test_empty_hands_ask_more_of_the_crop_model():
    moment = dict(inserted=True, arrived=True, shop_ema=0.62, t_shop=0.05, mm_p=0.12)
    assert hands_matter(_inp(**moment)) and insertion_suspected(_inp(**moment))
    assert not insertion_suspected(_inp(**moment, empty_hands=True))
    assert insertion_suspected(_inp(**{**moment, "shop_ema": 0.70}, empty_hands=True))
    assert insertion_suspected(_inp(inserted=True, t_shop=0.55, empty_hands=True))  # the video models saw it themselves
    assert insertion_confirmed(_inp(inserted=True, item_gone=True, empty_hands=True))  # the item itself was recognised
    assert not hands_matter(_inp(**{**moment, "shop_ema": 0.41})) and not hands_matter(_inp(**{**moment, "arrived": False}))
    assert hands_matter(_inp(bag_alert=True))

    def lasting(trigger, empty=0, **kw):
        cue = PersistentCue()
        looks = [_inp(now=10.0 + 0.3 * i, hand_there=True, s_peak=0.8, height_frac=0.95, empty_hands=i < empty, **kw) for i in range(8)]
        return [said for said in (cue.update(inp, trigger) for inp in looks) if said]

    for trigger, ema, note in (("visual_hit", 0.62, "visual_persistent"), ("bag_rule", 0.30, "bag_persistent")):
        assert lasting(trigger, shop_ema=ema) == [note]
        assert not lasting(trigger, shop_ema=ema, empty=8)
        assert not lasting(trigger, shop_ema=ema, empty=3)  # the scores still rest on the pictures of the empty hands
        assert lasting(trigger, shop_ema=0.70, empty=8) == [note]


def test_only_a_phone_in_use_silences_its_owner():
    def phone_at(xy, half=9):
        return (xy[0] - half, xy[1] - half, xy[0] + half, xy[1] + half)

    looking = ((262.0, 185.0), (300.0, 215.0))  # held up in front of the chest
    carried = ((290.0, 300.0), (285.0, 215.0))  # arm hanging down
    for (wrist, elbow), used in ((looking, True), (HOLD, True), (carried, False), (IN, False), (NEAR, False)):
        kps, conf = _pose(wrist, elbow)
        assert phone_in_use(phone_at(hand_point(wrist, elbow)), kps, conf, BOX) is used, (wrist, elbow)
        assert not phone_in_use(phone_at((60.0, 300.0)), kps, conf, BOX)  # lies on the table
    kps, conf = _pose(*looking)
    conf[8] = 0.0  # elbow not in view
    assert phone_in_use(phone_at(looking[0]), kps, conf, BOX)
    kps, conf = _pose(*carried)
    conf[8] = 0.0
    assert not phone_in_use(phone_at(carried[0]), kps, conf, BOX)
    assert not phone_in_use(phone_at(looking[0]), None, None, BOX)


def test_the_object_check_reports_only_a_phone_that_is_in_use():
    from detector import ShopliftingDetector
    from detector_models import COCO_CELL_PHONE
    from fast_backend import _BoxesResult

    frame = np.zeros((480, 640, 3), np.uint8)

    def check(wrist, elbow, score=0.6, with_pose=True):
        hand, found = hand_point(wrist, elbow), {}

        def predict(crop, **kw):
            # The square cut out around the hand: the same numbers as in the function itself
            side, (x1, y1, x2, y2) = 256, BOX
            cx, cy = round(0.5 * ((x1 + x2) * 0.5 + int(hand[0]))), round(0.5 * (y1 + 0.62 * (y2 - y1) + int(hand[1])))
            side = int(np.clip(max(256, 0.78 * (y2 - y1), 1.35 * (x2 - x1)), 256, 448))
            ax, ay = max(0, min(640, max(0, cx - side // 2) + side) - side), max(0, min(480, max(0, cy - side // 2) + side) - side)
            box = np.array([[hand[0] - 9 - ax, hand[1] - 9 - ay, hand[0] + 9 - ax, hand[1] + 9 - ay]], np.float32)
            found["n"] = 1
            return [types.SimpleNamespace(boxes=_BoxesResult(box, np.array([score], np.float32), np.array([COCO_CELL_PHONE], np.float32)))]

        det = types.SimpleNamespace(_closer_look_ready=lambda: True, _candidate_obj_lock=threading.Lock(), _candidate_obj_model=types.SimpleNamespace(predict=predict))
        out = ShopliftingDetector._run_candidate_crop_check(det, frame, (int(hand[0]), int(hand[1])), BOX, _pose(wrist, elbow) if with_pose else None)
        assert found["n"] == 1 and out["item_found"] is False
        return out["phone"]

    looking, carried = ((262.0, 185.0), (300.0, 215.0)), ((290.0, 300.0), (285.0, 215.0))
    assert check(*looking) and not check(*carried)
    assert not check(*looking, score=0.20) and not check(*looking, with_pose=False)


def test_empty_hands_in_full_view_are_no_theft():
    """Owner's desk camera: waving hands and drinking from a bottle, hips below the picture, crop model at 0.76."""
    def watch(seconds, fps, wrists, start=0.0, tr=None, hidden=(), elbow_y=230):
        tr = tr or InsertionTracker()
        for i in range(int(seconds * fps)):
            t = start + i / fps
            kps, conf = np.zeros((17, 2), np.float32), np.zeros(17, np.float32)
            (lx, ly), (rx, ry) = wrists(t)
            for k, p in {5: (200, 200), 6: (320, 200), 7: (170, elbow_y), 8: (350, elbow_y), 9: (lx, ly), 10: (rx, ry)}.items():
                kps[k], conf[k] = p, 0.9
            for k in hidden:
                conf[k] = 0.0
            tr.update(t, kps, conf, (150, 60, 400, 478))
        return tr, t

    def waving(t):
        return (120 + 6 * np.sin(9 * t), 170), (400 + 6 * np.cos(9 * t), 170)

    for fps in (2, 3, 6, 15):
        tr, t = watch(1.0, fps, waving)
        assert not tr.hands_free(t), fps  # too short to tell
        tr, t = watch(4.0, fps, waving)
        assert not tr.clear_view and tr.hands_free(t), fps
        tr, t = watch(4.0, fps, waving, hidden=(10,))
        assert not tr.hands_free(t), fps  # one hand out of view may be doing anything
        tr, t = watch(4.0, fps, waving, hidden=(5, 6))
        assert not tr.hands_free(t), fps  # without shoulders nobody knows where the pockets are
        tr, t = watch(4.0, fps, waving)
        tr, t = watch(1.0, fps, lambda t: ((120, 170), (265, 290)), start=t + 1 / fps, tr=tr, elbow_y=330)  # hand inside the jacket
        assert not tr.hands_free(t) and not tr.hands_free(t + 2.0), fps
    assert held_back(_inp(only_approach=True), "visual_persistent")


def test_a_hand_at_the_chest_is_only_a_pocket_when_the_hips_are_in_view():
    def sit(fps, hips, wrist=(265, 290), elbow=(350, 330), wrist_conf=0.9):
        """The hand comes from the side, then rests in front of the chest (or at the hip) for 2 s."""
        tr, events = InsertionTracker(), []
        for i in range(int(4 * fps)):
            t = i / fps
            kps, conf = np.zeros((17, 2), np.float32), np.zeros(17, np.float32)
            points = {5: (200, 200), 6: (320, 200), 7: (170, 320), 8: elbow, 9: (120, 300), 10: wrist if t >= 2.0 else (430, 300)}
            if hips:
                points.update({11: (215, 420), 12: (305, 420)})
            for k, p in points.items():
                kps[k], conf[k] = p, 0.9
            if t >= 2.0:
                conf[10] = wrist_conf
            arrived = tr.update(t, kps, conf, (100, 60, 440, 478))
            if tr.check_xy is not None and tr.note_item(False, t) and arrived:
                events.append(tr.event_sure)
        return events, tr.hand_there()

    for fps in (3, 6, 15):
        assert sit(fps, hips=True) == ([], False), fps  # the wrist is still clearly in view: held in front of the chest
        assert sit(fps, hips=True, wrist_conf=0.40) == ([True], True), fps  # wrist poorly seen: may be inside the jacket
        assert sit(fps, hips=False) == ([False], False), fps  # drinking, a phone, the chin on the hand
        assert sit(fps, hips=True, wrist=(312, 415), elbow=(350, 330)) == ([True], True), fps  # hip pocket, wrist still seen


def test_both_hands_at_the_belly_may_push_something_under_the_clothes():
    """Owner's desk camera: a box goes behind the belt under the sweater. Both wrists are in clear view all the time, so none
    of the hands is "in a pocket", and the program once took them for hands that only came near one and stayed silent."""
    joints = {5: (329, 148), 6: (155, 122), 7: (380, 267), 8: (68, 225), 9: (309, 283), 10: (184, 242), 11: (291, 412), 12: (171, 406)}

    def stand(fps, other):
        tr = InsertionTracker()
        for i in range(int(3 * fps)):
            kps, conf = np.zeros((17, 2), np.float32), np.zeros(17, np.float32)
            for k, p in {**joints, **other}.items():
                if p is not None:
                    kps[k], conf[k] = p, 0.9
            assert not tr.update(i / fps, kps, conf, (42, 0, 400, 474)), fps  # no moment of its own: the crop model has to see it too
        return tr.hand_there(), tr.hands_free(i / fps)

    for fps in (3, 5, 15):
        assert stand(fps, {}) == (True, False), fps
        assert stand(fps, {8: (80, 240), 10: (75, 370)}) == (False, True), fps  # one hand hangs down, the other holds something
        assert stand(fps, {9: (290, 190), 10: (200, 170)}) == (False, True), fps  # arms folded high up in front of the chest
        assert not stand(fps, {11: None, 12: None})[0], fps  # sitting: the hands may be on the table


def test_one_act_gives_one_note_and_at_most_one_alarm():
    def goes_in(ins, now):
        ins._check_side, ins._check_ready = "L", True
        assert ins.note_item(False, now)
        return ins.known

    ins = InsertionTracker()
    assert goes_in(ins, 100.0) == 0
    ins.reported(100.2, 1)
    assert ins.known == 1  # no second note, but an alarm may follow when the video models agree
    assert goes_in(ins, 101.0) == 1  # the other hand
    assert goes_in(ins, 103.5) == 0  # the next item, pocketed right afterwards
    ins.reported(104.0, 2)
    assert goes_in(ins, 105.5) == 2 and goes_in(ins, 107.0) == 0

    early = InsertionTracker()
    early.reported(100.0, 1)  # a weaker cue while the hand only approached
    assert goes_in(early, 101.5) == 1  # visible in the video of that note
    assert goes_in(early, 105.0) == 0
    later = InsertionTracker()
    later.reported(100.0, 1)
    assert goes_in(later, 102.5) == 0  # after the end of that video


def test_who_merges_into_the_last_alert_of_a_camera():
    from alert_decision import REARM_GAP_SEC, ActWatch
    from body_intake_rule import INSERT_MERGE_SEC
    from detector import ShopliftingDetector

    det = types.SimpleNamespace(_active_camera_name="Kasa", _camera_alert_times={"Kasa": (100.0, 0.0)})

    def window(first_seen, acts=None, moment=False):
        return ShopliftingDetector._merge_window(det, types.SimpleNamespace(first_seen=first_seen, acts=acts or ActWatch()), moment)

    assert window(90.0) is None  # in the picture when that alert came: probably the same incident
    assert window(103.0) == REARM_GAP_SEC  # came in afterwards
    acts = ActWatch()
    acts.reported(95.0)
    assert window(90.0, acts) is None
    acts.over = True
    assert window(90.0, acts) == REARM_GAP_SEC  # the next act
    assert window(90.0, moment=True) == INSERT_MERGE_SEC


def test_one_person_seen_twice_is_one_person():
    from fast_backend import NativeYOLOModel

    def people(*rows):
        m = NativeYOLOModel.__new__(NativeYOLOModel)
        m.task, m.names = "pose", {0: "person"}
        det = np.zeros((len(rows), 57), np.float32)
        for i, r in enumerate(rows):
            det[i, :5] = r
        return m._decode_e2e(det, 0.3, None, 1.0, 0.0, 0.0, 480, 640).boxes.xyxy.numpy()

    assert len(people((221, 0, 640, 469, 0.64), (222, 0, 640, 470, 0.45))) == 1
    assert len(people((100, 50, 300, 450, 0.9), (150, 60, 350, 450, 0.8))) == 2  # two people one behind the other


def test_every_catch_reaches_telegram_unless_switched_off():
    from app_storage import DEFAULT_SETTINGS
    from detector import ShopliftingDetector
    from detector_models import DetectorConfig

    assert DEFAULT_SETTINGS["notify_suspects"] is True and DetectorConfig().notify_suspects is True  # without a sound

    def goes(level, suspects=True, event_type="theft", muted=0.0, token="1:T"):
        cfg = types.SimpleNamespace(notify_suspects=suspects, telegram_bot_token=token, telegram_chat_id="42")
        return ShopliftingDetector._goes_to_telegram(types.SimpleNamespace(config=cfg, _telegram_muted_until=muted), level, event_type)

    assert goes("alarm") and goes("suspect")
    assert goes("alarm", suspects=False) and not goes("suspect", suspects=False)
    assert not goes("alarm", token="") and not goes("alarm", muted=time.time() + 60)


def test_a_note_that_becomes_an_alarm_is_one_message():
    from detector import ShopliftingDetector

    det = types.SimpleNamespace(_last_alarm={"Kasa": (3, 101.5)})
    followed = lambda *a: ShopliftingDetector._alarm_followed(det, *a)
    assert followed("Kasa", 3, 100.0) and not followed("Kasa", 3, 95.0)  # 6.5 s later it is the next act
    assert not followed("Kasa", 4, 100.0)  # somebody else's alarm
    assert not followed("Kasa", 3, 108.0) and not followed("Reyon", 3, 100.0)  # the next act, another camera


def test_mirroring_flips_picture_and_zones():
    from camera_adapter import LegacyCameraAdapter
    from detector_models import DetectorConfig

    assert DetectorConfig(mirror_cameras="Kamera 1\nKasa").mirror_names() == {"Kamera 1", "Kasa"}
    assert LegacyCameraAdapter(source="0").mirror is False

    from detector import ShopliftingDetector

    saved = []
    det = types.SimpleNamespace(
        shelves={"K": [[0.1, 0.2], [0.3, 0.2], [0.3, 0.6]], "D": [0.1, 0.2, 0.4, 0.5]}, _save_shelves=lambda: saved.append(1),
        zone_manager=types.SimpleNamespace(zones={"K": {"cashier": [[[0.0, 0.1], [0.2, 0.1], [0.2, 0.3]]]}}, save=lambda: saved.append(2)),
    )
    ShopliftingDetector.mirror_zones(det, "K")
    ShopliftingDetector.mirror_zones(det, "D")
    assert det.shelves == {"K": [[0.9, 0.2], [0.7, 0.2], [0.7, 0.6]], "D": [0.6, 0.2, 0.9, 0.5]}
    assert det.zone_manager.zones["K"]["cashier"] == [[[1.0, 0.1], [0.8, 0.1], [0.8, 0.3]]] and saved == [1, 2, 1]


def _until(done, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if done():
            return True
        time.sleep(0.01)
    return False


@contextlib.contextmanager
def _usb_cameras(*present):
    """USB cameras the way OpenCV's DirectShow part treats them: one device per process however often it is opened.
    Closing any of its captures stops it, and a picture somebody is waiting for at that moment never comes."""
    usb = types.SimpleNamespace(opened=[], on=set(), dead=False, silent=False, shows=np.full((48, 64, 3), 90, np.uint8), answer=threading.Event())

    class Capture:
        def __init__(self, index, *_):
            self.index = index
            if index in present:
                usb.opened.append(index)
                if usb.dead:
                    usb.answer.wait()
                usb.on.add(index)

        def isOpened(self):
            return self.index in present

        def getBackendName(self):
            return "DSHOW"

        def set(self, *_):
            return True

        def get(self, *_):
            return 0.0

        def grab(self):
            return True

        def retrieve(self):
            time.sleep(0.01)
            if self.index not in usb.on:
                usb.answer.wait()
            return not usb.silent, np.full((48, 64, 3), 33, np.uint8) if usb.silent else usb.shows.copy()  # 33: what was left in the memory

        def read(self):
            return True, self.retrieve()[1]  # OpenCV does not look at what `retrieve` says

        def release(self):
            usb.on.discard(self.index)

    real, cv2.VideoCapture = cv2.VideoCapture, Capture
    try:
        yield usb
    finally:
        usb.answer.set()
        cv2.VideoCapture = real


def test_a_search_leaves_a_running_camera_alone():
    from camera_adapter import LegacyCameraAdapter
    from camera_discovery import discover_local_cameras, probe_source

    with _usb_cameras(0, 2) as usb:
        cam = LegacyCameraAdapter(source="0", compressed_buffer=False)
        cam.start()
        assert _until(lambda: cam.connected)
        assert [c["source"] for c in discover_local_cameras(max_index=4, timeout_sec=0.5)] == ["0", "2"]
        assert probe_source("0")["ok"] and usb.opened.count(0) == 1
        seen = cam.frames_read
        assert _until(lambda: cam.frames_read > seen + 5)
        cam.stop()
        assert probe_source("0")["ok"] and usb.opened.count(0) == 2  # nobody reads it any more: opened like any other


def test_a_reader_the_driver_never_answers_is_replaced():
    from detector import ShopliftingDetector
    from detector_models import DetectorConfig

    with _usb_cameras(0) as usb, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        det = ShopliftingDetector(DetectorConfig(source="0", alerts_dir=td))
        det._load_models_async = lambda: None
        det.start()
        try:
            cam = det.slots[0].camera
            cam.READ_LIMIT_SEC, cam.GRACE_SEC = 0.3, 0.05
            assert _until(lambda: cam.frames_read > 3)
            stuck = cam.thread
            usb.on.clear()  # the driver object went away while a picture was being read
            assert _until(lambda: cam.thread is not stuck)
            seen = cam.frames_read
            assert _until(lambda: cam.connected and cam.frames_read > seen + 5)
            usb.answer.set()  # the old one comes back after all: it must not stop the camera the new one reads
            stuck.join(5)
            assert not stuck.is_alive() and usb.on == {0} and cam.connected and cam.reconnect_count == 1
        finally:
            det.stop()
        assert not usb.on


def test_a_camera_without_a_waiting_reader_is_left_alone():
    """A stand-in camera feeds itself and never asks a driver. It was taken for a stuck one, and the real webcam opened."""
    from camera_adapter import LegacyCameraAdapter

    with _usb_cameras(0) as usb:
        cam = LegacyCameraAdapter(source="0", compressed_buffer=False)
        cam.running, cam.connected, cam.GRACE_SEC = True, True, 0.0
        assert not cam.revive() and not cam.revive()
        assert cam.thread is None and not usb.opened


def test_what_is_left_in_the_memory_is_no_picture():
    """After the computer had slept, the camera delivered nothing for hours. OpenCV handed over old pictures instead, one
    a second, and the program took them for live ones."""
    from camera_adapter import LegacyCameraAdapter
    from camera_discovery import probe_source

    with _usb_cameras(0) as usb:
        cam = LegacyCameraAdapter(source="0", compressed_buffer=False)
        cam.start()
        assert _until(lambda: cam.frames_read > 3)
        usb.silent = True
        time.sleep(0.1)
        seen = cam.frames_read
        assert _until(lambda: not cam.connected) and cam.frames_read <= seen and (cam.read() == 90).all()
        usb.silent = False
        assert _until(lambda: cam.connected and cam.frames_read > seen + 5) and usb.opened.count(0) > 1
        assert all((picture == 90).all() for _, picture in cam.ring_buffer)
        cam.stop()
        usb.silent = True
        assert not probe_source("0", timeout_sec=0.3)["ok"]


def test_a_dead_driver_is_asked_less_and_less_often():
    from camera_adapter import LegacyCameraAdapter

    for worked_before in (True, False):
        with _usb_cameras(0) as usb:
            usb.dead = not worked_before
            cam = LegacyCameraAdapter(source="0", compressed_buffer=False)
            cam.READ_LIMIT_SEC, cam.OPEN_LIMIT_SEC, cam.GRACE_SEC = 0.1, 0.1, 0.02
            cam.start()
            assert not worked_before or _until(lambda: cam.frames_read > 3)
            usb.dead = True
            usb.on.clear()
            tries = []
            assert _until(lambda: cam.revive() and tries.append(time.monotonic()) or len(tries) == 3)
            assert tries[2] - tries[1] > tries[1] - tries[0] and not cam.connected and "yanit vermiyor" in cam.error
            assert cam.needs_new_process is worked_before  # a camera that never worked is no reason to end the program
            usb.answer.set()
            cam.stop()


def test_every_picture_is_shown_and_the_cameras_own_stays_clean():
    """Pictures on their way to the networks are shown as well, and the lines are drawn into a copy."""
    from detector import DetectorConfig, ShopliftingDetector

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, _usb_cameras(0):
        det = ShopliftingDetector(DetectorConfig(source="0", alerts_dir=td, motion_gate=False, process_every_n=1))
        det._load_models_async = lambda: setattr(det, "model", object())
        looks = []
        det._run_analysis = lambda slot, raw, work, *_: looks.append((raw.copy(), work.copy()))
        det.start()
        try:
            slot = det.slots[0]
            det.zone_manager.zones[slot.name] = {"cashier": [[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]]}
            assert _until(lambda: len(looks) > 2 and slot.last_view is not None and np.any(slot.last_view != 90))
            looks.clear()
            t0, taken, shown = time.monotonic(), slot.frame_idx, slot.drawn_seq
            time.sleep(1.5)
            taken, shown, rate = slot.frame_idx - taken, slot.drawn_seq - shown, len(looks) / (time.monotonic() - t0)
            assert abs(taken - shown) <= 2, (taken, shown)
            assert 3.0 < rate <= 12.0, rate  # 100 fps camera is still paced cleanly (~10 looks/s on 1-2 cams for fast moves)
            assert all((raw == 90).all() and (work == 90).all() for raw, work in looks)
        finally:
            det.stop()
        shown = cv2.imdecode(np.frombuffer(det.get_latest_jpeg(), np.uint8), cv2.IMREAD_GRAYSCALE)
        assert np.median(shown) < 40  # "Izleme durdu" and not the last picture, which would look live


def test_the_panel_says_when_the_computer_cannot_keep_up():
    from health_monitor import build_service_health

    w = SpeedWatch()
    assert not any(w.too_slow(t, 0.4, 1) for t in range(14)) and w.too_slow(14, 0.4, 1)
    assert not w.too_slow(80, 0.0, 0)  # nobody in view for a minute: nothing to miss
    assert not any(w.too_slow(100 + t, 5.0, 1) for t in range(30))
    assert any(w.too_slow(200 + t, 5.0, 2) for t in range(30))  # two cameras share these five looks

    def warned(slow):
        det = types.SimpleNamespace(stats={"model_loaded": True, "too_slow": slow}, get_camera_statuses=lambda: [])
        found = build_service_health(det, {"cloudflare_tunnel_enabled": False}, Path(tempfile.gettempdir()))["warnings"]
        return "speed" in [x["component"] for x in found]

    assert warned(True) and not warned(False)


def test_measuring_the_computer_does_not_hold_up_the_live_view():
    from ops_runtime import HardwareLoadBalancer

    hw, go = HardwareLoadBalancer(), threading.Event()
    hw._read_hardware = lambda: {"cpu_pct": 42.0} if go.wait(10) else {}
    t0 = time.monotonic()
    assert hw.sample()["cpu_pct"] == 0.0 and hw.sample()["cpu_pct"] == 0.0 and time.monotonic() - t0 < 1.0
    go.set()
    assert _until(lambda: hw.sample()["cpu_pct"] == 42.0) and hw.sample(force=True)["cpu_pct"] == 42.0


def test_a_new_picture_wakes_every_open_stream():
    import asyncio

    from server_state import state

    async def watch():
        await asyncio.wait_for(state.next_picture.wait(), 5)

    async def three_viewers():
        state.loop_ref, state.next_picture = asyncio.get_running_loop(), asyncio.Event()
        viewers = [asyncio.create_task(watch()) for _ in range(3)]
        await asyncio.sleep(0.05)
        assert not any(v.done() for v in viewers)
        threading.Thread(target=state.new_picture_sync).start()  # the engine tells it from its own thread
        await asyncio.gather(*viewers)
        assert not state.next_picture.is_set()  # they wait for the one after it

    before = state.loop_ref
    try:
        asyncio.run(three_viewers())
    finally:
        state.loop_ref = before


def test_windows_is_asked_for_full_speed() -> None:
    """A program without a window may be put on the slow cores, where the networks take two to three times as long."""
    import ctypes

    import system_setup

    if os.name != "nt":
        return
    assert system_setup.run_at_full_speed()
    state = (ctypes.c_ulong * 3)(1, 0, 0)
    api = ctypes.WinDLL("kernel32")
    api.GetCurrentProcess.restype = ctypes.c_void_p
    api.GetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    # Querying ProcessPowerThrottling via GetProcessInformation requires Windows 11+ (build 22000+);
    # Windows 10 / Windows Server 2022 supports SetProcessInformation only.
    if api.GetProcessInformation(api.GetCurrentProcess(), 4, state, ctypes.sizeof(state)):
        assert (state[1] & 1, state[2] & 1) == (1, 0)  # the program decides, and not for saving
    assert "    run_at_full_speed()" in (Path(__file__).parent / "server.py").read_text(encoding="utf-8-sig")


def test_video_models_leave_the_rest_of_the_processor_alone():
    from temporal_verifier import _video_threads

    real = os.cpu_count
    try:
        for cores, threads in ((1, 1), (2, 1), (4, 3), (8, 3), (12, 5), (16, 7)):
            os.cpu_count = lambda cores=cores: cores
            assert _video_threads() == threads, cores
    finally:
        os.cpu_count = real


def test_the_stored_arrays_answer_like_scikit_learn():
    import shutil

    from multimodal_head import FlatEnsemble, MultimodalActionHead

    here = Path(__file__).resolve().parent
    arrays = MultimodalActionHead()
    assert arrays.flat is not None and arrays.ensemble is None and arrays.available
    with tempfile.TemporaryDirectory() as td:
        for name in ("multimodal_ensemble.joblib", "multimodal_head_meta.json"):
            shutil.copy(here / name, td)
        original = MultimodalActionHead(Path(td))
        assert original.flat is None and original.ensemble is not None
        assert (original.threshold, tuple(original.tab_names)) == (arrays.threshold, tuple(arrays.tab_names))
        stored, source = here / "multimodal_ensemble.npz", Path(td) / "multimodal_ensemble.joblib"
        assert FlatEnsemble.load(stored, source).threshold == arrays.threshold
        with source.open("ab") as fh:
            fh.write(b"!")  # an update brought another model: arrays made from the old one must not answer for it
        refused = False
        try:
            FlatEnsemble.load(stored, source)
        except ValueError:
            refused = True
        assert refused
    rng, answers = np.random.default_rng(4), []
    for _ in range(20):
        emb = rng.normal(size=512).astype(np.float32)
        tab = {n: float(rng.choice([0.0, 1.0, rng.uniform()])) for n in arrays.tab_names}
        answers.append((arrays.predict_prob(emb, tab, 0.4), original.predict_prob(emb, tab, 0.4)))
    assert max(abs(a - b) for a, b in answers) < 1e-9 and len({round(a, 4) for a, _ in answers}) > 10
    assert arrays.predict_prob(np.full(512, np.nan, np.float32), {}, 0.4) is None


@contextlib.contextmanager
def _graphics_chip(answer, chip_ms):
    """A graphics chip that gives `answer()` after `chip_ms()`, or never (None), and the twin of one network on it."""
    import gpu_twin

    class Request:
        def start_async(self, inputs, share_inputs):
            assert share_inputs and set(inputs) == {0}

        def wait_for(self, limit_ms):
            time.sleep((chip_ms() or 0.0) / 1000.0)
            return chip_ms() is not None

        def get_output_tensor(self, _):
            return types.SimpleNamespace(data=answer())

    class Core:
        def compile_model(self, _, device, settings):
            assert device == "GPU" and settings["INFERENCE_PRECISION_HINT"] == "f32"
            return types.SimpleNamespace(outputs=[0], create_infer_request=Request)

    real, gpu_twin.FREE_MEMORY_MB = gpu_twin.FREE_MEMORY_MB, 0
    try:
        chip = gpu_twin.Graphics()
        chip._core, chip.on, chip.name = Core(), True, "Test"
        yield chip, chip.twin("net", "net", lambda core: None, "")
    finally:
        gpu_twin.FREE_MEMORY_MB = real


def test_the_graphics_chip_waits_for_free_memory():
    import gpu_twin

    with _graphics_chip(lambda: np.zeros((1, 4), np.float32), lambda: 0.1) as (chip, first):
        assert _until(lambda: first.state == "comparing")  # built in the background: not in between the lines below
        later, chip.do = [], lambda job, after_sec=0.0: later.append((job, after_sec))
        twin, gpu_twin.FREE_MEMORY_MB = gpu_twin.Twin(chip, "other", lambda core: None, ""), 10**9
        twin.build()
        assert twin.state == "building" and 0.0 < later[0][1] <= 30.0
        gpu_twin.FREE_MEMORY_MB = 0
        later[0][0]()
        assert twin.state == "comparing"


def _ask(twin, right, processor_ms, times):
    """Ask the network `times` times; returns how many of the answers came from the chip."""
    blob, by_chip = np.zeros((1, 3, 8, 8), np.float32), 0
    for _ in range(times):
        outs = twin.answer(blob)
        if outs is None:
            twin.processor_did(blob, [right], processor_ms)
        by_chip += outs is not None
        time.sleep(0.002)
    return by_chip


def _finds():
    """The answer of an end-to-end network: one row per find, best first."""
    rows = np.random.RandomState(1).rand(30, 6) * [300, 300, 300, 300, 0, 1]
    rows[:, 4] = np.linspace(0.9, 0.01, 30)
    return rows[None].astype(np.float32)


def test_the_graphics_chip_answers_only_while_it_is_equal_and_faster():
    right = _finds()
    with _graphics_chip(lambda: right.copy(), lambda: 1.0) as (chip, twin):
        assert _until(lambda: _ask(twin, right, 8.0, 5) > 0) and twin.chosen and chip.in_use() == "Test"
        chip.allow(False)  # switched off in the settings
        assert chip.twin("net", "net", lambda core: None, "") is None and not chip.in_use()
    game = [20.0]
    with _graphics_chip(lambda: right.copy(), lambda: game[0]) as (chip, twin):  # busy with a game
        assert _until(lambda: _ask(twin, right, 8.0, 5) == 0 and twin.state == "ready")
        assert _ask(twin, right, 8.0, 130) == 0 and not chip.in_use()
        game[0] = 1.0  # the game has ended
        assert _until(lambda: _ask(twin, right, 8.0, 20) > 0) and chip.in_use()
        game[0] = 20.0  # and starts again
        assert _until(lambda: _ask(twin, right, 8.0, 10) == 0) and not chip.in_use()
    with _graphics_chip(lambda: right + 3.0, lambda: 1.0) as (chip, twin):
        assert _until(lambda: _ask(twin, right, 8.0, 5) == 0 and twin.state == "refused")
        assert _ask(twin, right, 8.0, 80) == 0 and not chip.in_use() and chip.on  # the other networks may go on


def test_while_the_chip_is_lent_the_processor_does_everything():
    right, slow = _finds(), [1.0]
    with _graphics_chip(lambda: right.copy(), lambda: slow[0]) as (chip, twin):
        assert _until(lambda: _ask(twin, right, 8.0, 5) > 0)
        _until(lambda: not twin._comparing)
        chip.lend(True)
        slow[0] = 500.0  # the clip AI reads a picture: whoever asks now waits
        t0, before = time.time(), list(twin._chip_ms)
        assert _ask(twin, right, 8.0, 130) == 0 and time.time() - t0 < 5.0 and list(twin._chip_ms) == before  # not even to compare
        slow[0] = 1.0
        chip.lend(False)
        assert _ask(twin, right, 8.0, 5) > 0 and chip.in_use() == "Test"


def test_the_clip_ai_may_use_the_chip_of_another_maker():
    import gpu_twin

    chip = gpu_twin.Graphics()
    assert not chip.for_others
    chip.allow(True)
    assert chip.on and chip.for_others
    chip.none_here = True  # `open` found nothing OpenVINO can use
    chip.give_up("none")
    assert not chip.on and chip.for_others  # its process tries by itself
    chip.allow(False)
    assert not chip.for_others  # the owner does not want it
    broken = gpu_twin.Graphics()
    broken.allow(True)
    broken.give_up("driver", fault=True)
    assert not broken.for_others


def test_a_graphics_chip_that_starts_to_err_is_noticed():
    right = _finds()
    now = {"out": right}
    with _graphics_chip(lambda: now["out"].copy(), lambda: 0.5) as (chip, twin):
        assert _until(lambda: _ask(twin, right, 8.0, 5) > 0)
        now["out"] = right * 1.2
        assert _until(lambda: _ask(twin, right, 8.0, 40) == 0 and twin.state == "refused")
    with _graphics_chip(lambda: right.copy(), lambda: None) as (chip, twin):  # a driver that never answers
        assert _until(lambda: _ask(twin, right, 8.0, 5) == 0 and chip.problem)
        assert not chip.on and len(chip.never_back) == 1 and twin.answer(np.zeros((1, 3, 8, 8), np.float32)) is None


def test_rounding_and_the_order_of_equal_finds_are_no_other_answer():
    from gpu_twin import same_answers

    rows = _finds()
    rows[0, 4, 4] = rows[0, 5, 4]
    swapped = rows.copy()
    swapped[0, [4, 5]] = rows[0, [5, 4]]
    assert same_answers([rows], [swapped]) and same_answers([rows], [rows * 1.0005])
    assert not same_answers([rows], [np.where(rows > 100, np.nan, rows)]) and not same_answers([rows], [rows[:, :20]])
    grid = np.random.RandomState(2).rand(1, 6, 40).astype(np.float32) * 100  # a network that answers cell by cell
    assert same_answers([grid], [grid + 0.01]) and not same_answers([grid], [grid + 1.0])


def test_a_graphics_driver_that_ends_the_program_is_left_alone_for_a_day():
    import json

    from gpu_twin import Graphics

    with tempfile.TemporaryDirectory() as td:
        note = Path(td) / "note.json"

        def start():
            chip = Graphics()
            chip._note_path = note
            return chip, chip._may_try()

        for _ in range(5):  # ended on purpose
            chip, allowed = start()
            assert allowed
            chip.leaving()
        assert [start()[1] for _ in range(6)] == [True, True, True, True, False, False]  # gone without a goodbye
        old = json.loads(note.read_text("utf-8"))
        note.write_text(json.dumps({**old, "sudden_ends": [t - 90000 for t in old["sudden_ends"]]}), "utf-8")
        assert start()[1]
        note.write_text("{", "utf-8")
        assert start()[1]


def test_settings_saved_by_the_build_of_25_december_return_to_the_measured_ones():
    import json

    from app_storage import CONFIG_SCHEMA_VERSION, ConfigStore

    with tempfile.TemporaryDirectory() as td:
        store = ConfigStore(Path(td))

        def read(**saved):
            store.path.parent.mkdir(parents=True, exist_ok=True)
            store.path.write_text(json.dumps(saved), "utf-8")
            cfg = store.load()
            return cfg["imgsz"], cfg["conf_threshold"], cfg["config_schema_version"]

        assert read(config_schema_version=5, imgsz=480, conf_threshold=0.22) == (320, 0.30, CONFIG_SCHEMA_VERSION)
        assert read(config_schema_version=5, imgsz=480, conf_threshold=0.4, performance_profile="pro") == (416, 0.4, CONFIG_SCHEMA_VERSION)
        assert read(config_schema_version=4, imgsz=480, conf_threshold=0.22) == (480, 0.22, CONFIG_SCHEMA_VERSION)  # somebody's own choice

        # Switched off while they still rang: silent notes start switched on once, and then it is the user's choice.
        for before in ({}, {"config_schema_version": 4}, {"config_schema_version": 5}):
            store.path.write_text(json.dumps({**before, "notify_suspects": False}), "utf-8")
            assert store.load()["notify_suspects"] is True, before
        store.merge_partial({"notify_suspects": False})
        assert store.load()["notify_suspects"] is False
        store.merge_partial({"store_name": "Market"})
        assert store.load()["notify_suspects"] is False


def test_settings_and_advertisement_of_the_panel():
    import asyncio
    import re

    from app_storage import DEFAULT_SETTINGS
    from routers import health_router
    from routers.setup_router import PartialConfigPayload

    web = Path(__file__).resolve().parent / "web_ui"
    page, script = (web / "index.html").read_text("utf-8"), (web / "app.js").read_text("utf-8")
    offered = set(re.findall(r'data-cfg="(\w+)"', page))
    assert {"graphics_boost", "store_name", "notify_suspects"} <= offered <= set(PartialConfigPayload.model_fields)
    assert DEFAULT_SETTINGS["graphics_boost"] is True and DEFAULT_SETTINGS["ads_enabled"] is True
    assert 'id="ghostAdBanner" data-narrow="' in page and "/api/app/close" in script  # a narrow window keeps the bar, too
    assert not re.search(r'class="[^"]*\bad-', page)  # ad blockers hide such names, and our own notice with them
    # The video ads belong to the website: a new address of the ad network needs no new installation.
    site, ads = web.parents[2] / "docs", (web / "firebase_auth_ads.js").read_text("utf-8")
    assert isinstance(json.loads((site / "ads.json").read_text("utf-8"))["video_tag"], str)
    assert '"ads.json"' in ads and '"ad-video.html"' in ads and "muted" in (site / "ad-video.html").read_text("utf-8")

    # Another computer or phone must not be able to switch the watch over the shop off.
    ended = []
    real, health_router._leave = health_router._leave, ended.append
    try:
        phone = types.SimpleNamespace(client=types.SimpleNamespace(host="192.168.1.20"), headers={})
        assert asyncio.run(health_router.close_app(phone)).status_code == 403 and not ended
    finally:
        health_router._leave = real


def test_real_server_mirror_zones_clip_and_feedback():
    import os
    import subprocess

    import requests

    if os.name != "nt":
        return
    here, port = Path(__file__).resolve().parent, 18767
    base = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        env = {"SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"), "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
               "TEMP": td, "TMP": td, "PATH": "", "GHOST_DATA_DIR": td, "GHOST_NO_AUTOSTART": "1"}
        proc = subprocess.Popen([str(here.parent / "runtime" / "python.exe"), "-I", str(here / "server.py"), str(port)],
                                cwd=str(here), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(200):
                try:
                    if requests.get(f"{base}/health", timeout=0.5).status_code == 200:
                        break
                except OSError:
                    time.sleep(0.15)
            from auth_rbac import DEFAULT_ADMIN_USER, read_initial_credentials

            s = requests.Session()
            first = read_initial_credentials(Path(td) / "config")[DEFAULT_ADMIN_USER]
            s.post(f"{base}/api/auth/login", json={"username": DEFAULT_ADMIN_USER, "password": first}, timeout=5)
            s.post(f"{base}/api/auth/change-password", json={"old_password": first, "new_password": "AdminPass#2026"}, timeout=5)

            def post(path, body):
                r = s.post(base + path, json=body, timeout=20)
                assert r.status_code == 200 and r.json().get("ok"), (path, r.status_code, r.text[:300])
                return r.json()

            cam = "Kamera 1"
            post("/shelf", {"camera_name": cam, "points": [[0.1, 0.2], [0.3, 0.2], [0.3, 0.6]]})
            post("/zones", {"camera_name": cam, "kind": "cashier", "polygons": [[[0.0, 0.1], [0.2, 0.1], [0.2, 0.3]]]})
            assert post("/cameras/mirror", {"camera_name": cam, "mirror": True})["mirror"] is True
            assert s.get(f"{base}/zones", timeout=5).json()["cameras"][cam]["cashier"][0][0] == [1.0, 0.1]
            assert post("/zones", {"camera_name": cam, "kind": "cashier", "polygons": []})["zones"].get(cam, {}).get("cashier", []) == []
            assert cam not in post("/shelf/clear", {"camera_name": cam})["shelves"]
            assert s.get(f"{base}/snapshot.jpg?clean=1&camera={cam}", timeout=5).status_code == 200

            with socket.create_server(("127.0.0.1", 0)) as silent:  # a camera address that never answers
                body = {"source": f"http://127.0.0.1:{silent.getsockname()[1]}/v.mjpg"}
                probe = threading.Thread(target=s.post, args=(f"{base}/cameras/probe",), kwargs={"json": body, "timeout": 20})
                probe.start()
                time.sleep(0.5)
                t0 = time.monotonic()
                assert requests.get(f"{base}/health", timeout=10).ok and time.monotonic() - t0 < 1.0 and probe.is_alive()
                probe.join()

            assert s.get(f"{base}/config", timeout=5).json()["notify_suspects"] is True
            for choice in (False, True):
                assert s.post(f"{base}/config", json={"notify_suspects": choice}, timeout=20).status_code == 200
                assert s.get(f"{base}/config", timeout=5).json()["notify_suspects"] is choice

            aid = post("/test-alert", {})["event"]["id"]
            video = None
            for _ in range(120):  # the clip waits for its closing seconds
                video = s.get(f"{base}/clips/{aid}.mp4", headers={"Range": "bytes=0-1023"}, timeout=30)
                if video.status_code != 404:
                    break
                time.sleep(0.25)
            assert video.status_code == 206 and b"ftyp" in video.content[:16]
            clip = Path(td) / "indir.mp4"
            clip.write_bytes(s.get(f"{base}/clips/{aid}.mp4", timeout=30).content)
            from ops_runtime import plays_in_browser

            assert plays_in_browser(clip)
            assert post(f"/alerts/{aid}/feedback", {"verdict": "false_alarm", "reason": ""})["learned"]["text"]

            assert s.get(f"{base}/api/firebase/web-config", timeout=5).json()["ads"]["enabled"] is True
            assert s.get(f"{base}/api/health/detailed", timeout=10).json()["model"]["backend"]
            post("/api/app/close", {})
            assert proc.wait(20) == 64  # the service does not start the engine again after this code
        finally:
            proc.terminate()
            proc.wait(15)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name, flush=True)
