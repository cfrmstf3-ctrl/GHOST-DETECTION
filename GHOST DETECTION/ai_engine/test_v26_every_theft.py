"""The looks of the crop model, people who have paid, and what the program does without an answer of the cloud AI."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile
import threading
import time
import types
from unittest import mock

os.environ.setdefault("GHOST_DATA_DIR", tempfile.mkdtemp(prefix="ghost_test_"))

import numpy as np

import detector
from alert_decision import INSERT_TRIGGER, DecisionInputs, crop_look_due
from body_intake_rule import ALERT_MESSAGE
from detector import DetectorConfig, ShopliftingDetector
from detection_boosters import WalkoutAndCheckoutMonitor
from detector_alerts import EATING_MESSAGE
from detector_inference import CROP_LOOKS_MS
from detector_models import CameraSlot, PersonTracker, PersonTrackState
from enterprise_scale import PriorityCameraScheduler
from fast_backend import NativeResult, _BoxesResult, _KeypointsResult
from last_look import Held
from multi_thief import FramePersonSnapshot, TeamBehaviorDetector
from ops_runtime import ClipRecorderQueue
from vlm_verifier import CloudVLMVerifier, eats_or_drinks

CAM = "Kamera 1"
SIZE = (480, 960)  # height, width of the picture


HANDS = detector.HandStates()  # to read this network takes longer than everything else here


def _detector(**settings):
    folder = os.path.join(tempfile.mkdtemp(prefix="ghost_test_"), "alerts")
    with mock.patch.object(detector, "HandStates", lambda: HANDS):
        det = ShopliftingDetector(DetectorConfig(source="0", camera_name=CAM, mode="pose", alerts_dir=folder, **settings))
    det._active_camera_name = CAM
    return det


def _engine(crop_ms=20.0, scores=(0.05, 0.60)):
    """The engine without its networks. `looks`: per picture, whom the crop model looked at (left edge of the box)."""
    det = _detector()
    det.shelves = {}
    det.zone_manager.zones = {}
    det.zone_manager.save = lambda: None
    det._async_temporal = False
    det.looks, det.scores = [], scores
    det._crop_ms.extend([crop_ms] * 9)

    def crop_model(frame, boxes):
        det.looks[-1].extend(b[0] for b in boxes)
        return [(*(det.scores(b) if callable(det.scores) else det.scores), crop_ms) for b in boxes]

    det._run_shop_crop_batch = crop_model
    det._run_candidate_crop_check = lambda *a, **k: dict(item_found=False, item_box=None, item_conf=0.0, bag_box=None, phone=False)
    det._refine_distant_person_pose = lambda *a, **k: (None, None)
    det._refine_distant_person_pose_batch = lambda frame, size, boxes: [(None, None) for _ in boxes]
    det._submit_temporal_async = lambda *a, **k: dict(mm_prob=None, mm_thr=0.63, t_shop=0.0, t_place=0.0, veto_placing=False)
    quiet = dict(prob=0.0, phone_veto=0.0, return_veto=0.0)
    det.skeleton_graph = types.SimpleNamespace(analyze_sequence=lambda steps: quiet)
    det.tracker = PersonTracker(max_missed=20)
    return det


def _standing(x, top=100, height=320):
    """Box and skeleton of somebody who stands there; the arms cannot be seen, so only the crop model has something to say."""
    w, y = 120, lambda share: top + share * height
    kps = np.zeros((17, 3), np.float32)
    for i, (dx, share) in {
        0: (60, 0.08), 1: (64, 0.06), 2: (56, 0.06), 3: (70, 0.07), 4: (50, 0.07), 5: (88, 0.20), 6: (32, 0.20),
        11: (78, 0.52), 12: (42, 0.52), 13: (78, 0.75), 14: (42, 0.75), 15: (78, 0.97), 16: (42, 0.97),
    }.items():
        kps[i] = (x + dx, y(share), 0.9)
    return (x, top, x + w, top + height), kps


def _found(*people):
    """What the network finds in a picture."""
    boxes, kps = np.array([b for b, _ in people], np.float32), np.stack([k for _, k in people])
    return NativeResult(
        _BoxesResult(boxes, np.full(len(people), 0.9, np.float32), np.zeros(len(people), np.float32)), {0: "person"}, SIZE,
        keypoints=_KeypointsResult(kps[:, :, :2], kps[:, :, 2]),
    )


def _look(det, ts, *people, frame=np.full((*SIZE, 3), 90, np.uint8)):
    det.looks.append([])
    det._analyze_frame(frame, tracker=det.tracker, result=_found(*people), frame_ts=ts, raw_frame=frame)


# --- how often the crop model looks -----------------------------------------------------------------------------------------


def test_a_calm_person_is_looked_at_in_every_second_picture_and_an_active_one_always():
    assert not crop_look_due(1, False, 5) and crop_look_due(2, False, 5) and crop_look_due(1, True, 5)
    assert crop_look_due(1, False, 1)  # somebody new: two looks at once
    det = _engine()
    for i in range(20):
        _look(det, 100.0 + 0.2 * i, _standing(400))
    assert [len(look) for look in det.looks] == [1, 1] + [0, 1] * 9
    det.scores = (0.35, 0.40)  # not enough for an alert, enough to keep an eye on them
    det.looks.clear()
    for i in range(20, 40):
        _look(det, 100.0 + 0.2 * i, _standing(400))
    assert sum(map(len, det.looks)) >= 19


def test_in_a_full_aisle_everybody_has_their_turn():
    """Looks at everybody in every picture made the pictures come so slowly that a hand could no longer be followed."""
    where = [20 + 180 * i for i in range(5)]

    def longest_wait(det, x):  # in pictures
        return max(np.diff([-1, *(i for i, look in enumerate(det.looks) if x in look), len(det.looks)]))

    for crop_ms, most, wait in ((CROP_LOOKS_MS / 2.1, 2, 3), (CROP_LOOKS_MS * 2, 2, 3), (CROP_LOOKS_MS / 3.5, 3, 2), (4.0, 5, 2)):
        for scores in ((0.05, 0.6), (0.35, 0.4)):  # all calm, all active
            det = _engine(crop_ms, scores)
            for i in range(20):
                _look(det, 100.0 + 0.2 * i, *map(_standing, where))
            waits = [longest_wait(det, x) for x in where]
            assert max(map(len, det.looks)) <= most and max(waits) <= wait, (crop_ms, scores, waits)
    # One of them is active: looked at more often than the others, and still nobody is left out
    det = _engine(CROP_LOOKS_MS / 2.1, lambda box: (0.35, 0.4) if box[0] == where[2] else (0.05, 0.6))
    for i in range(30):
        _look(det, 100.0 + 0.2 * i, *map(_standing, where))
    seen = [sum(x in look for look in det.looks) for x in where]
    assert seen[2] >= 1.25 * max(seen[:2] + seen[3:]) and max(longest_wait(det, x) for x in where) <= 4, seen


def test_the_crop_model_also_looks_at_somebody_with_an_own_item():
    """A hand that comes from the body counts as "own item" at first. Half of the thefts from the desk went unseen that way."""
    det = _engine()
    for i in range(6):
        _look(det, 100.0 + 0.2 * i, _standing(400))
    state, = det.tracks.values()
    state.own_return_suppress_until = 200.0
    det.looks.clear()
    det.scores = (0.40, 0.30)
    for i in range(6, 12):
        _look(det, 100.0 + 0.2 * i, _standing(400))
    assert sum(map(len, det.looks)) >= 5 and state.own_return_suppress_until == 200.0  # not sure: it stays theirs
    det.scores = (0.60, 0.05)
    _look(det, 102.4, _standing(400))
    assert state.own_return_suppress_until < 0.0  # the model sees something being taken


# --- people at the till -----------------------------------------------------------------------------------------------------


def test_somebody_at_the_till_does_not_stop_the_detection():
    """Whoever had stood at a drawn till for four seconds raised an error in every picture, and with it nobody in that camera
    was looked after any more: the staff at the till were enough for that."""
    det = _engine()
    det.zone_manager.zones = {CAM: {"cashier": [[[0.0, 0.0], [0.3, 0.0], [0.3, 1.0], [0.0, 1.0]]]}}
    for i in range(40):
        _look(det, 100.0 + 0.2 * i, _standing(60), _standing(600))
    assert len(det.cross_camera._paid) == 1 and len(det.tracks) == 2
    at_till = min(det.tracks.values(), key=lambda s: s.last_bbox[0])
    assert (CAM, at_till.track_id) in det.cross_camera._paid
    assert not any(60 in look for look in det.looks) and sum(600 in look for look in det.looks) >= 20


# --- several cameras ----------------------------------------------------------------------------------------------------------



def _falling(share):
    """0: upright, 1: on the floor."""
    (_, upright), lying = _standing(400), np.zeros((17, 3), np.float32)
    for i, along in {0: 0.05, 5: 0.20, 6: 0.20, 11: 0.52, 12: 0.52, 13: 0.75, 14: 0.75, 15: 0.97, 16: 0.97}.items():
        lying[i] = (330 + 300 * along, 370 + 30 * (i % 2), 0.9)
    box = np.array((400, 100, 520, 420)) + share * np.array((-70, 240, 110, 0))
    return tuple(int(v) for v in box), upright + share * (lying - upright) * (lying[:, 2:] > 0)


def test_people_in_different_cameras_are_not_mixed_up():
    """Their numbers start at 1 in every camera, and what is known about them was kept by the number alone: with a second
    camera nobody who fell was noticed any more."""
    frame = np.full((*SIZE, 3), 90, np.uint8)
    for cameras in (1, 2):
        det = _engine()
        det.told, det._closer_look_ready = [], lambda: None
        det._emit_alert = lambda **a: det.told.append((det._active_camera_name, a["event_type"])) or {}
        det.slots = [CameraSlot(source=str(i), name=f"Kamera {i + 1}", camera=None) for i in range(cameras)]
        for i in range(40):
            falls = _falling(min(1.0, max(0, i - 15) / 5))
            det.looks.append([])
            for slot, people in zip(det.slots, ([falls], [_standing(100), _standing(700)])):
                with mock.patch("fast_backend.predict", lambda *a, people=people, **k: [_found(*people)]):
                    det._run_analysis(slot, frame, frame, 100.0 + 0.2 * i)
        assert det.told == [("Kamera 1", "fall")] and not det.stats.get("analyze_errors"), (cameras, det.told)
        assert [len(slot.tracks) for slot in det.slots] == [1, 2][:cameras]


def test_a_second_camera_does_not_slow_down_the_looks():
    """Shoppers were looked at 3.3 times a second at best as soon as there were two cameras; everything was measured with five."""
    picture, cameras = np.zeros((90, 160, 3), np.uint8), ("1", "2", "3")
    for fps in (6, 12, 15, 25, 30):
        plan, looks = PriorityCameraScheduler(), []
        for i in range(20 * fps):
            now = 1000.0 + i / fps
            for cam in cameras:
                plan.observe_frame(cam, picture, now, person_count=1)
            looks += [cam for cam, _ in plan.select_batch([(cam, None) for cam in cameras], now)]
        assert all(4.9 <= looks.count(cam) / 20 <= 5.1 for cam in cameras), (fps, [looks.count(cam) for cam in cameras])


def test_two_cameras_with_one_name_are_told_apart():
    """"Kamera 3" was there twice when one camera had been removed and another one added. The program took them for one: it
    mixed up the people in them, and what is to be hidden in the one was hidden in the other."""
    config = DetectorConfig(source="rtsp://a/1", camera_name="Kamera 1")
    config.extra_cameras = "Kamera 3 | rtsp://a/3\nKamera 3 | rtsp://a/4\nKamera 3 (2) | rtsp://a/5\nKamera 3 | rtsp://a/3"
    named = config.camera_entries()
    assert [n for _, n in named] == ["Kamera 1", "Kamera 3", "Kamera 3 (2)", "Kamera 3 (2) (2)"]
    config.extra_cameras = "\n".join(f"{n} | {s}" for s, n in named[2:])  # one is removed: the others keep their names
    assert config.camera_entries() == [named[0], *named[2:]]


def test_an_alert_marks_nobody_in_another_camera():
    """After an alert about person 1 of one camera, person 1 of the others, somebody else, was marked in the live picture."""
    frame, marked = np.full((*SIZE, 3), 90, np.uint8), {}

    def draw(picture, people, **more):
        marked[det._active_camera_name] = [person for person, _, tag in people if tag == "ODAK"]

    det = _engine()
    det._closer_look_ready, det._emit_alert = lambda: None, lambda **a: {}
    det.slots = [CameraSlot(source=str(i), name=f"Kamera {i + 1}", camera=None) for i in range(2)]
    with mock.patch("detector_pose_pipeline.draw_multi_focus_hud", draw), mock.patch(
        "fast_backend.predict", lambda *a, **k: [_found(_standing(400))]
    ):
        for i, want in ((0, []), (1, [1]), (2, [1])):
            if i == 1:
                det._turn_to(det.slots[0])
                _rules(det, 100.1)
            for slot in det.slots:
                det.looks.append([])
                det._run_analysis(slot, frame, frame, 100.0 + 0.2 * i)
            assert marked == {"Kamera 1": want, "Kamera 2": []}, (i, marked)
        det._run_analysis(det.slots[0], frame, frame, 106.0)
        assert marked["Kamera 1"] == [] and not det.stats.get("analyze_errors")  # not for ever


def test_what_every_second_picture_gets_is_shared_fairly_among_the_cameras():
    """One count of pictures for all cameras gave, of two that take turns, every closer look at far people to the same one."""
    frame = np.full((*SIZE, 3), 90, np.uint8)
    for cameras in (1, 2, 3, 4):
        names = [f"Kamera {i + 1}" for i in range(cameras)]
        det, turns = _engine(), []
        det.config.vlm_check_enabled, det.model = True, object()

        def seen(what, answer=None):
            return lambda *a, **k: (turns.append((what, det._active_camera_name)), answer)[1]

        det.motion_zoomer = types.SimpleNamespace(propose_crops=lambda *a, **k: [(0.4, 0.2, 0.6, 0.5)])
        det.shelf_delta.update_background, det.heatmap.update = seen("shelf"), seen("map")
        with mock.patch("zone_zoom.zone_zoom_pass", seen("closer look", (_found(_standing(400)), 1))):
            for i in range(12):
                for name in names:
                    det._active_camera_name = name
                    _look(det, 100.0 + 0.2 * i, _standing(400))
        shares = {what: [turns.count((what, name)) for name in names] for what in ("closer look", "shelf", "map")}
        assert shares["closer look"] == shares["shelf"] == [6] * cameras and shares["map"] == [12 // det._heatmap_stride] * cameras, shares


# --- questions to the cloud AI --------------------------------------------------------------------------------------------------

PICTURE = np.full((240, 320, 3), 90, np.uint8)
BOX = (50, 20, 150, 220)
THEFT = dict(available=True, verdict="theft", confidence=0.9, item_seen="yes", hand_after="empty", reason_tr="Cebe koydu")
NORMAL = dict(available=True, verdict="normal", confidence=0.95, item_seen="no", hand_after="empty", reason_tr="")
UNSURE = dict(available=True, verdict="uncertain", confidence=0.5)
SILENCE = dict(available=False, verdict="uncertain", reason="HTTP 429: daily_quota_exceeded")
TEAM = types.SimpleNamespace(kind="team_handoff", tids=(1, 2), union_bbox=(50, 20, 270, 220), frames=[(10.0, PICTURE)])


def _shop(answer, people=1, **settings):
    """The engine with somebody in front of the camera. `answer` of the cloud AI, or what gives it; `asked`: the triggers it
    was asked about, `told`: the alerts that went out as (level, reason)."""
    det = _detector(vlm_check_enabled=True, **settings)
    det._async_temporal, det.asked, det.told = False, [], []
    det._pace_video_models, det._movement_trace = lambda: None, lambda tube, spare: None

    def verify(pictures, trigger="", **how):
        det.asked.append(trigger)
        return answer(trigger) if callable(answer) else answer

    det.vlm_verifier = types.SimpleNamespace(verify=verify, resting=False)
    det._emit_alert = lambda **a: det.told.append((a["level"], a["reason"], a)) or {"id": str(len(det.told)), "level": a["level"]}
    det.hand_states = types.SimpleNamespace(works=True, ask=lambda *a, **k: None)
    for i in range(people):
        state = det.tracks[i + 1] = PersonTrackState(track_id=i + 1, first_seen=0.0)
        state.hands.say = lambda now: ""
        state.last_bbox = (BOX[0] + 120 * i, BOX[1], BOX[2] + 120 * i, BOX[3])
    return det


def _saw(now, **kw):
    seen = dict(
        now=now, s_score=0.3, n_score=0.05, s_peak=0.3, shop_ema=0.3, hist_len=4, t_shop=0.45, t_place=0.05, mm_p=0.5, mm_thr=0.63,
        veto_placing=False, rule_alert=False, bag_alert=False, skel_prob=0.3, skel_hard_neg=False, run_shop_now=True,
        cooldown_ok=True, phone_ok=True, own_ok=True, in_cashier=False, near_shelf=True, sensitivity=0.65, conf_t=0.52,
    )
    return DecisionInputs(**{**seen, **kw})


def _cue(det, now, kind="multi_cue_corroborated", person=1, **saw):
    state = det.tracks[person]
    state.vlm_tube.extend((now - 1.0 + 0.25 * i, PICTURE, None) for i in range(5))
    det._maybe_cloud_vlm_rescue(
        state=state, now=now, frame=PICTURE, bbox=state.last_bbox, kps=None, confs=None, bag_box=None, calib_features={},
        camera_name=CAM, trigger_kind=kind, custom_prefix="KRITIK: COKLU KANIT!", inp=_saw(now, **saw),
    )


def _rules(det, now, trigger="visual_hit", person=1, lasting="", **saw):
    """The rules raise an alert."""
    state = det.tracks[person]
    det._report(state, Held(now, trigger, lasting, _saw(now, **saw), False, dict(
        frame=PICTURE, bbox=state.last_bbox, confidence=0.7, reason="Kural", track_id=person, camera_name=CAM, camera=None, at=now,
        tube=[PICTURE], vlm_tube=[(now, PICTURE, None)], spare=None, calib_features={},
    )), now)


def _levels(det):
    return [level for level, *_ in det.told]


def test_one_incident_costs_one_question():
    from detector_alerts import CUE_WAIT_SEC

    det = _shop(UNSURE)
    _cue(det, 10.0, "vlm_candidate")
    _cue(det, 10.0 + CUE_WAIT_SEC * 0.35)  # a stronger one about the same movement takes its place
    _cue(det, 10.0 + CUE_WAIT_SEC * 0.55, "vlm_candidate")
    det._settle_waiting(10.0 + CUE_WAIT_SEC * 0.85)
    assert not det.asked  # perhaps the rules raise an alert about it as well
    t0 = 10.0 + CUE_WAIT_SEC
    det._settle_waiting(t0)
    assert det.asked == ["multi_cue_corroborated"]
    for i in range(10):
        _cue(det, t0 + 1.0 + i)
        det._settle_waiting(t0 + 1.0 + i + CUE_WAIT_SEC)
    assert len(det.asked) == 1  # still the same incident
    _rules(det, t0 + 4.0)
    assert len(det.asked) == 2  # it had not seen this moment
    _cue(det, 60.0)
    det._settle_waiting(60.0 + CUE_WAIT_SEC)
    assert len(det.asked) == 3

    det = _shop(UNSURE)
    _cue(det, 10.0)
    _rules(det, 10.0 + CUE_WAIT_SEC * 0.4)
    det._settle_waiting(10.0 + CUE_WAIT_SEC)
    assert det.asked == ["visual_hit"] and _levels(det) == ["suspect"]  # only the alert asked

    det = _shop(NORMAL)
    _cue(det, 10.0)
    det._settle_waiting(13.0)
    _rules(det, 11.0)
    assert len(det.asked) == 1 and not det.told  # the alert goes by the answer that is there

    det = _shop(THEFT, people=2)
    _cue(det, 10.0)
    _cue(det, 10.0, person=2)
    det._settle_waiting(13.0)
    assert len(det.asked) == 2 and _levels(det) == ["alarm"] * 2  # two people, two incidents


def test_a_stronger_cue_or_another_act_is_asked_about_all_the_same():
    det = _shop(NORMAL)
    _cue(det, 10.0, "vlm_candidate")
    det._settle_waiting(13.0)
    _cue(det, 15.5)
    det._settle_waiting(18.5)
    assert det.asked == ["vlm_candidate", "multi_cue_corroborated"]
    det = _shop(THEFT)
    _cue(det, 10.0)
    det._settle_waiting(13.0)
    act = det.tracks[1].episode
    assert not act.update(11.0, hand_inside=False) and act.update(12.0, hand_inside=False)  # the hands were free, then the next item
    _cue(det, 17.0)
    det._settle_waiting(20.0)
    assert len(det.asked) == 2 and _levels(det) == ["alarm"] * 2 and "2. Eylem" in det.told[1][1]


def test_a_strong_cue_without_an_answer_becomes_a_note():
    for reached in (True, False):  # asked in vain, or not asked because nobody answers for the time being
        det = _shop(SILENCE)
        det.vlm_verifier.resting = not reached
        _cue(det, 10.0)
        for now in (13.0, 13.2):
            det._settle_waiting(now)
        assert len(det.asked) == reached and _levels(det) == ["suspect"] and det.told[0][1] == "COKLU KANIT! " + ALERT_MESSAGE
        assert not det._cues and det.stats["vlm_unanswered"] == 1
        _cue(det, 40.0)
        for now in (43.0, 43.2):
            det._settle_waiting(now)
        assert len(det.told) == 1  # not one after the other as long as the line is down
    det = _shop(SILENCE)
    _cue(det, 10.0, "vlm_candidate")  # a weak one alone tells nobody anything
    for now in (13.0, 13.2):
        det._settle_waiting(now)
    assert len(det.asked) == 1 and not det.told


def test_no_note_about_an_own_item_or_empty_hands_or_an_item_still_in_the_hand():
    for said in ("own", "empty", "held", "wait", "out"):
        det = _shop(SILENCE)
        det.tracks[1].hands.say = lambda now, said=said: said
        _cue(det, 10.0, t_shop=0.2)
        for now in (13.0, 13.2):
            det._settle_waiting(now)
        assert not det.told and not det._cues, said
    det = _shop(SILENCE)
    det.tracks[1].own_shown_until = 12.0  # they have just put it back
    _cue(det, 10.0)
    for now in (13.0, 13.2):
        det._settle_waiting(now)
    assert len(det.asked) == 1 and not det.told


def test_what_the_rules_are_sure_of_does_not_vanish_with_a_no_of_the_cloud_ai():
    sure = dict(t_shop=0.9, t_mean=0.9, t_checks=6, t_dual=True, item_gone=True)
    for answer, levels in ((NORMAL, ["suspect"]), (UNSURE, ["alarm"]), (SILENCE, ["alarm"]), (THEFT, ["alarm"])):
        det = _shop(answer)
        _rules(det, 10.0, INSERT_TRIGGER, **sure)
        assert _levels(det) == levels, answer
    for answer, levels in ((NORMAL, []), (UNSURE, ["suspect"]), (SILENCE, ["suspect"]), (THEFT, ["alarm"])):
        det = _shop(answer)
        _rules(det, 10.0)
        assert _levels(det) == levels, answer


def test_eating_and_drinking_does_not_ring():
    """The question to the cloud AI calls it theft to put something unpaid to the mouth. Whose it is no picture shows."""
    for words, eats in (
        ("Musteri raftan aldigi urunu agzina goturerek tuketmektedir.", True),
        ("Kişi market içerisinden aldığı içecek şişesini açıp tüketmektedir, bu durum hırsızlık teşkil eder.", True),
        ("Kişi elindeki şişeden İÇİYOR.", True),
        ("Kişi raftan aldığı kitabı kıyafetinin içerisine gizlemektedir.", False),
        ("Kişi kıyafetini kaldırarak bel bölgesine ürün saklamaktadır.", False),
        ("Kişi ürünü tüketip ambalajını cebine koymaktadır.", False),
        ("Kişi ürünü alıp seçtiği çantaya koydu.", False),
    ):
        assert eats_or_drinks({**THEFT, "reason_tr": words}) is eats, words
    drinks = {**THEFT, "confidence": 0.95, "hand_after": "holding", "reason_tr": "Kişi şişeyi ağzına götürüp içiyor."}
    assert not eats_or_drinks({**drinks, "verdict": "normal"})

    answers = [drinks, drinks, THEFT, drinks]
    det = _shop(lambda trigger: answers.pop(0))
    for now in (10.0, 40.0, 70.0):
        _cue(det, now, "vlm_candidate")
        det._settle_waiting(now + 3.0)
    assert len(det.asked) == 3 and _levels(det) == ["suspect", "alarm"]  # one note about the meal, and it holds nothing back
    assert det.told[0][1].startswith(EATING_MESSAGE) and det.told[1][1].startswith("KRITIK")

    for shelf, levels in ((-1e9, ["suspect"]), (9.0, ["alarm"])):  # from a drawn shelf to the mouth: that is the shop's
        det = _shop(drinks)
        det.tracks[1].in_shelf_ts = shelf
        _cue(det, 40.0, "in_store_consumption")
        det._settle_waiting(43.0)
        assert _levels(det) == levels, shelf
        det = _shop(drinks)
        det.tracks[1].in_shelf_ts = shelf
        _rules(det, 40.0)
        assert _levels(det) == levels, shelf

    det = _shop(drinks, people=2)
    det._verify_team_event(TEAM, PICTURE, CAM, 10.0)
    det._settle_waiting(13.0)
    assert len(det.asked) == 1 and not det.told


def test_an_alert_goes_by_the_answer_its_cue_is_still_waiting_for():
    for answer, levels in ((THEFT, ["alarm"]), (NORMAL, []), (SILENCE, ["suspect"])):
        reached, gate = threading.Event(), threading.Event()

        def slowly(trigger, answer=answer):
            reached.set()
            assert trigger != "multi_cue_corroborated" or gate.wait(10.0)
            return answer

        det = _shop(slowly)
        det._async_temporal = True
        _cue(det, 10.0)
        det._settle_waiting(13.0)
        assert reached.wait(10.0)
        _rules(det, 11.0)  # the answer is on its way
        assert not det.told and det.asked == ["multi_cue_corroborated"]
        gate.set()
        for thread in threading.enumerate():
            if thread.name == "vlm-alert-1":
                thread.join(10.0)
        assert det._vlm_dispatcher.wait_idle(10.0)
        assert _levels(det) == levels and not det._cues, (answer, det.told)
        assert len(det.asked) == (2 if answer is SILENCE else 1)  # nobody answered the cue, so the alert has tried itself


def test_nobody_is_asked_while_the_quota_is_used_up_or_the_line_is_down():
    ai, now, answers = CloudVLMVerifier(url="http://127.0.0.1:9/"), [0.0], []
    ai.clock = lambda: now[0]
    ai._verify = lambda pictures, **how: answers.pop(0)

    def ask(*reasons):
        for reason in reasons:
            answers.append(dict(available=not reason, reason=reason))
            ai.verify([])

    ask("HTTP 429: daily_quota_exceeded")
    assert ai.resting and "daily_quota" in ai.no_answer
    now[0] = ai.QUOTA_REST_SEC + 1.0
    assert not ai.resting
    ask("timed out", "timed out", "", "timed out", "timed out", "no_frames_or_url")
    assert not ai.resting  # now and then one gets lost
    ask("timed out")
    assert ai.resting
    now[0] += ai.FAILED_REST_SEC + 1.0
    assert not ai.resting
    ask("timed out")  # still down: a longer pause
    now[0] += ai.FAILED_REST_SEC + 1.0
    assert ai.resting
    now[0] += ai.FAILED_REST_SEC
    ask("")
    assert not ai.resting and not ai.no_answer


def test_somebody_who_stays_at_the_exit_is_not_asked_about_all_evening():
    door, there = WalkoutAndCheckoutMonitor(), dict(in_cashier=False, holding_item=True, hold_sec=2.0, had_shelf_interaction=True)

    def asked(start, seconds, box):
        times = np.arange(start, start + seconds, 0.2)
        return [round(t - start) for t in times if door.update(CAM, 1, t, box, SIZE, **there)[0] is not None]

    assert asked(0.0, 1800.0, (0, 100, 200, 470)) == [0, 15, 75, 315, 1275]
    assert asked(1800.0, 60.0, (400, 100, 520, 400)) == []  # back in the shop
    assert asked(1860.0, 20.0, (0, 100, 200, 470)) == [0, 15]


def test_a_second_person_that_is_none_is_no_team():
    def snap(tid, box, wrist, since, **kw):
        kps, confs = np.zeros((17, 2), np.float32), np.zeros(17, np.float32)
        kps[wrist[0]], confs[wrist[0]] = wrist[1:], 0.9
        return FramePersonSnapshot(**{**dict(
            tid=tid, bbox=box, kps=kps, confs=confs, bag_box=None, shelf_reach_ts=-1e9, near_shelf=True, in_cashier=False, on_phone=False,
            own_ok=True, inserted=False, bag_now=False, s_score=0.2, covered=0.0, shelf_reach_conceal=False, first_seen=since,
        ), **kw})

    for box, since, teams in (((345, 100, 485, 480), 0.0, True), ((300, 200, 350, 330), 0.0, False), ((345, 100, 485, 480), 9.0, False)):
        det, found = TeamBehaviorDetector(), []
        for i in range(4):
            t = 9.0 + 0.5 * i
            one = snap(1, (200, 100, 340, 480), (10, 365, 290), 0.0, shelf_reach_ts=8.5)
            other = snap(2, box, (9, 372, 292), since, bag_now=True)
            found += det.update(CAM, [one, other], t, np.zeros((720, 1280, 3), np.uint8), (720, 1280), [])
        assert bool(found) is teams, (box, since)


def test_a_team_is_only_asked_about_when_nothing_else_was():
    det = _shop(THEFT, people=2)
    _cue(det, 10.0, person=2)
    det._verify_team_event(TEAM, PICTURE, CAM, 10.2)
    det._settle_waiting(13.0)
    det._verify_team_event(TEAM, PICTURE, CAM, 14.0)
    det._settle_waiting(17.0)
    assert det.asked == ["multi_cue_corroborated"] and _levels(det) == ["alarm"]
    det = _shop(THEFT, people=2)
    det._verify_team_event(TEAM, PICTURE, CAM, 10.0)
    det._settle_waiting(13.0)
    assert det.asked == ["team_handoff"] and _levels(det) == ["alarm"] and "EKIP" in det.told[0][1]


# --- another camera in the settings ---------------------------------------------------------------------------------------------


def test_the_phone_still_hears_after_the_cameras_have_been_changed():
    """`stop` ended the queues for the videos (the message to the phone goes with them) and for the questions for good, and
    changed cameras or a renewed licence only start the engine again: silence until the computer was restarted."""
    class NoCamera:
        source, connected, dropped_frames = "0", False, 0

        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            return lambda *a, **k: None

    det = _shop(NORMAL)
    for name in ("_load_models_async", "_process_loop", "_analysis_loop", "_render_loop"):
        setattr(det, name, lambda: None)
    camera, detector.LegacyCameraAdapter = detector.LegacyCameraAdapter, NoCamera
    job, ClipRecorderQueue._run_job = ClipRecorderQueue._run_job, lambda queue, job: job["event"]["done"].set()
    try:
        det.start()
        for source in ("0", "1", "2"):
            assert det.update_config(DetectorConfig(source=source, camera_name=CAM, alerts_dir=str(det.alerts_path)))
            time.sleep(0.6)  # idle workers look up twice a second
            asked, sent = threading.Event(), threading.Event()
            assert det._vlm_dispatcher.submit(source, asked.set)
            det.clip_queue.submit({"done": sent}, [], det.alerts_path / "a.mp4", 0.0, 1.0, 8.0)
            assert asked.wait(5.0) and sent.wait(5.0), source
    finally:
        det.stop()
        detector.LegacyCameraAdapter, ClipRecorderQueue._run_job = camera, job


# --- the exam before a release ------------------------------------------------------------------------------------------------


def test_the_exam_is_failed_by_whoever_catches_less():
    file = Path(__file__).resolve().parent.parent / "scripts" / "theft_exam.py"
    spec = importlib.util.spec_from_file_location("theft_exam", file)
    exam = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exam)
    theft, own, ordinary = ("masa/%s/{}.mp4".__mod__(kind).format for kind in (exam.THEFT, exam.OWN, exam.ORDINARY))
    agreed = {theft("note"): ["suspect"], theft("never"): [], own(0): []}
    agreed.update({theft(i): ["alarm"] for i in range(5)} | {ordinary(i): [] for i in range(5)})

    def failed(now):
        return len(exam.worse({**agreed, **now}, agreed))

    assert not failed({}) and not failed({theft("never"): ["alarm"], theft("note"): ["alarm", "suspect"], theft("new"): []})
    assert failed({theft("note"): []}) == failed({own(0): ["suspect"]}) == 1 and failed({theft("note"): [], own(0): ["alarm"]}) == 2
    for n in range(1, 6):  # a few of these may be chance
        assert failed({ordinary(i): ["suspect"] for i in range(n)}) == (n > exam.CHANCE)
        assert failed({theft(i): ["suspect"] for i in range(n)}) == (n > exam.CHANCE)  # they are only noted now


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and isinstance(fn, types.FunctionType):
            fn()
            print("OK", name, flush=True)
