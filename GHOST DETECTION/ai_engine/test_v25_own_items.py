"""Own items and empty hands: what comes out of the own pocket or bag and goes back in is no theft, nor is a bare hand.
Before an alert goes out it waits for a last look at the hands."""

from __future__ import annotations

import collections
import tempfile
import threading
import time
import types
from pathlib import Path

import cv2
import numpy as np

import hand_state
import last_look
from alert_decision import INSERT_LEAN_TRIGGER, INSERT_TRIGGER, PENDING_CONFIRM_SEC, PERSIST_WINDOW_SEC, DecisionInputs, harmless
from clip_ai import ClipChecks
from detector import CAMERA_QUIET_SEC, ShopliftingDetector
from detector_models import PersonTrackState
from hand_item import HandWatch
from hand_state import (
    CROP, GREY, KEEP_SEC, MOST_PEOPLE, NET_FILE, READ_SEC, SURE_OWN, Glance, HandLog, HandReader, Hands, HandStates, colourless,
    faces_camera, hand_place, judge, picture_of,
)
from last_look import CALM_SEC, LEFT_SEC, LIMIT_SEC, WATCH_SEC, Held, LastLook

E, H, X, B = (0.90, 0.05, 0.03, 0.02), (0.05, 0.90, 0.03, 0.02), (0.05, 0.05, 0.85, 0.05), (0.05, 0.05, 0.05, 0.85)
UNSURE, MAYBE = (0.45, 0.45, 0.05, 0.05), (0.30, 0.60, 0.05, 0.05)
BODY, AWAY = (240.0, 300.0, 40.0), (420.0, 260.0, 40.0)
BASKET, POCKET, TABLE, SIDE = (270.0, 250.0, 40.0), (215.0, 320.0, 40.0), (270.0, 335.0, 40.0), (300.0, 300.0, 40.0)  # in front of the person
SIZE = (640, 480)
RATES = (3, 5, 7)  # looks per second


def _inp(**kw):
    base = dict(
        now=10.0, s_score=0.1, n_score=0.1, s_peak=0.1, shop_ema=0.1, hist_len=3, t_shop=0.1, t_place=0.0, mm_p=None,
        mm_thr=0.63, veto_placing=False, rule_alert=False, bag_alert=False, skel_prob=0.1, skel_hard_neg=False,
        run_shop_now=False, cooldown_ok=True, phone_ok=True, own_ok=True, in_cashier=False, near_shelf=True,
        sensitivity=0.65, conf_t=0.60,
    )
    return DecisionInputs(**{**base, **kw})


def _glances(right, fps=5, left=((99.0, E, AWAY),), start=0.0):
    """Both hands follow a list of (seconds, what the reader says or None = no answer, place or None = not in the picture)."""
    out, total = [], sum(s for s, _, _ in right)
    count = int(total * fps)
    if count / fps < total - 1e-9:
        count += 1  # the last piece can be shorter than one look; it still has to be seen
    for i in range(count):
        t = min(i / fps, total - 1e-6)
        for side, way in enumerate((left, right)):
            at = 0.0
            for seconds, prob, xy in way:
                at += seconds
                if t < at - 1e-9:
                    break
            if xy is not None:
                body = xy[0] < 330
                out.append(Glance(start + t, side, xy, body, body, None, prob=prob, asked=prob is not None))
    return out


def _person_with(glances):
    person = Hands(size=SIZE)
    for g in glances:
        person.add(g)
    return person


def _says(right, fps=5, **kw):
    glances = _glances(right, fps, **kw)
    return _person_with(glances).say(glances[-1].ts)


def _hands(right, fps=5, left=((99.0, E, AWAY),)):
    """The same as two logs, and the time."""
    logs = HandLog(), HandLog()
    for g in _glances(right, fps, left):
        logs[g.side].add(g.ts, g.prob, g.hand, g.at_body, g.pocket, logs[1 - g.side])
    return logs, max(log.looks[-1].ts for log in logs if log.looks)


CLEAR = ("own", "empty")  # nobody took anything

# --- what the hands did ---------------------------------------------------------------------------------------------------


def test_own_item_out_of_the_pocket_and_back_is_silent():
    for fps in RATES:
        assert _says([(2.0, E, AWAY), (0.8, X, BODY), (2.0, H, BODY), (1.0, X, BODY)], fps) == "own", fps
        shown = [(2.0, E, AWAY), (0.8, X, BODY), (0.4, H, BODY), (2.0, H, AWAY), (0.4, H, BODY), (1.0, E, BODY)]
        assert _says(shown, fps) == "own", fps  # held out in front of the camera in between
        assert _says([(2.0, E, AWAY), (0.8, B, BODY), (2.0, H, BODY), (1.0, B, BODY)], fps) == "own", fps  # the own bag


def test_an_unclear_look_on_the_way_back_is_no_empty_hand():
    """Between the item and the pocket the reader cannot say what it sees. Bare fingers there are another matter."""
    out, unclear = [(2.0, E, AWAY), (0.8, X, BODY), (2.0, H, BODY)], (0.42, 0.34, 0.12, 0.12)
    for fps in RATES:
        assert _says([*out, (1.0 / fps, unclear, BODY), (1.0, X, BODY)], fps) == "own", fps
        assert _says([*out, (0.4, E, BODY), (1.0, X, BODY)], fps) not in CLEAR, fps


def test_a_hand_in_the_own_pocket_often_stays_half_in_view():
    """It looks empty in there, and from one look to the next there is an item in it."""
    for fps in RATES:
        for seen in (E, UNSURE, (0.65, 0.10, 0.15, 0.10)):
            way = [(1.6, E, AWAY), (0.8, E, POCKET), (0.4, H, POCKET), (1.5, H, AWAY), (0.4, H, POCKET), (1.0, seen, POCKET)]
            assert _says(way, fps) == "own", (fps, seen)
        for end in ([(1.0, X, TABLE)], [(0.6, X, TABLE), (1.0, E, TABLE)], [(1.0, E, TABLE)]):  # not back into the pocket it came from
            way = [(1.6, E, AWAY), (0.8, E, POCKET), (0.4, H, POCKET), (1.0, H, TABLE), *end]
            assert _says(way, fps) not in CLEAR, (fps, end)


def test_the_pocket_is_as_wide_as_the_hand_that_finds_it_again():
    """It goes in a little beside where it came out, but not at the other end of the body or into another pocket."""
    out = [(1.6, E, AWAY), (0.8, X, POCKET), (0.6, H, POCKET), (1.0, H, AWAY)]
    beside = lambda arms: (POCKET[0] + arms * POCKET[2], *POCKET[1:])
    for fps in RATES:
        for arms, own in ((0.5, True), (0.95, True), (1.3, False), (2.0, False)):
            assert (_says([*out, (0.4, H, beside(arms)), (1.0, X, beside(arms))], fps) == "own") is own, (fps, arms)


def test_the_own_bag_may_move_while_the_hand_is_in_it():
    out = [(1.6, E, AWAY), (0.8, X, POCKET), (1.0, H, POCKET)]
    for fps in RATES:
        moves = [(0.4, X, (215.0 + 20.0 * i, 320.0, 40.0)) for i in range(5)]
        assert _says([*out, *moves, (1.0, E, moves[-1][2])], fps) == "own", fps
        assert _says([*out, (0.4, X, moves[-1][2]), (1.0, E, moves[-1][2])], fps) not in CLEAR, fps  # it went into something else


def test_own_is_said_only_when_that_explains_the_looks_better():
    for fps in RATES:
        own, t = _hands([(1.6, E, AWAY), (0.8, E, POCKET), (1.0, H, POCKET), (0.8, E, POCKET)], fps)
        assert own[1].own_by(t) >= SURE_OWN, fps
        brought, u = _hands([(2.4, H, AWAY), (0.6, H, BODY), (0.6, E, BODY)], fps)
        assert brought[1].own_by(u) < 0.0, fps
        bare, v = _hands([(2.0, E, AWAY), (1.0, E, POCKET)], fps)
        assert bare[1].own_by(v) is None, fps
        low, high = 0.5 * (SURE_OWN + hand_state.SURE), hand_state.SURE + 0.2
        for margin, by, said in ((low, high, "own"), (low, 0.5, ""), (high, 0.5, "own"), (high, -0.1, ""), (low, None, "")):
            own[1].margin, own[1].own_by = (lambda: margin), (lambda now: by)
            assert judge(t, own) == said, (margin, by)
        # A hand that just held an item is not called empty. Only a hand that stayed bare is.
        bare[1].margin, bare[1].own_by = (lambda: high), (lambda now: None)
        assert judge(v, bare) == "empty", fps


def test_a_doubtful_hand_is_not_called_empty_because_of_the_other_one():
    """Both have been where something of the person's own is kept. Only when that is what they held it settles the matter."""
    for fps in RATES:
        logs, t = _hands([(2.0, E, AWAY), (1.0, E, POCKET)], fps, left=((99.0, E, SIDE),))
        logs[0].home = logs[1].home = (POCKET[:2], None)
        logs[0].margin, logs[1].margin = (lambda: hand_state.SURE + 1.0), (lambda: 0.5 * hand_state.SURE)
        logs[0].own_by = logs[1].own_by = lambda now, passed=True: None
        assert judge(t, logs) == "", fps
        logs[0].own_by = lambda now, passed=True: hand_state.SURE + 1.0
        assert judge(t, logs) == "own", fps


def test_an_item_that_both_hands_show_is_still_one():
    """The left hand has been holding the sweater open; the right one comes along with something from the table."""
    left, right = (200.0, 205.0, 55.0), (165.0, 215.0, 55.0)
    for fps in RATES:
        for seconds in (0.4, 0.8, 1.6):
            assert _says([(2.0, E, AWAY), (seconds, H, right)], fps, left=((2.0, E, left), (seconds, H, left))) not in CLEAR, (fps, seconds)


def test_empty_hands_are_silent_wherever_they_go():
    for fps in RATES:
        assert _says([(2.0, E, AWAY), (1.0, E, BODY), (0.8, X, BODY), (1.0, E, BODY)], fps) == "empty", fps


def test_whatever_came_from_elsewhere_is_reported():
    ways = {
        "taken from the shelf, into the pocket": [(2.0, E, AWAY), (1.0, H, AWAY), (0.6, H, BODY), (0.8, X, BODY)],
        "... and the bare hand is out at once": [(2.0, E, AWAY), (1.0, H, AWAY), (0.6, H, BODY), (0.8, E, BODY)],
        "reached behind the goods": [(2.0, E, AWAY), (0.8, X, AWAY), (1.0, H, BODY), (0.8, X, BODY)],
        "... or out of the picture": [(2.0, E, AWAY), (0.8, None, None), (1.0, H, BODY), (0.8, X, BODY)],
        "from a table right in front of the person": [(2.0, E, TABLE), (1.2, H, TABLE), (0.8, X, POCKET)],
        "... and the bare hand is out again": [(2.0, E, TABLE), (1.2, H, TABLE), (0.8, E, POCKET)],
        "grabbed between two looks": [(2.0, E, AWAY), (1.2, H, BODY), (0.8, X, BODY)],
        "... from the shelf beside the pocket": [(2.0, E, SIDE), (1.0, H, (350.0, 290.0, 40.0)), (0.8, X, SIDE)],
        "already in the hand when the person came into view": [(1.5, H, AWAY), (0.6, H, BODY), (0.8, X, BODY)],
        "put down, taken again": [(1.0, E, AWAY), (0.8, X, BODY), (1.0, H, BODY), (1.0, E, AWAY), (1.2, H, AWAY), (0.8, X, BODY)],
        "the stolen item, once more": [(1.0, E, AWAY), (1.0, H, AWAY), (0.8, X, BODY), (1.0, H, BODY), (0.8, X, BODY)],
    }
    for name, way in ways.items():
        for fps in RATES:
            assert _says(way, fps) not in CLEAR, (name, fps)


def test_what_came_out_of_a_basket_or_from_behind_a_rack_must_go_back_there():
    """Both hide a hand just as a pocket does, but what is in them is not the person's own."""
    out = [(2.0, E, AWAY), (0.8, X, BASKET), (1.5, H, BASKET)]
    for fps in RATES:
        assert _says([*out, (1.0, X, BASKET)], fps) == "own", fps  # looked at and put back
        assert _says([*out, (1.0 / fps, X, POCKET)], fps) not in CLEAR, fps  # one look is enough
        for end in ([(0.7, X, POCKET)], [(1.2, X, POCKET)], [(0.7, X, POCKET), (1.0, E, POCKET)], [(0.7, X, POCKET), (1.0, E, AWAY)]):
            assert _says([*out, (0.4, H, POCKET), *end], fps) not in CLEAR, (fps, end)
        assert _says([*out, (0.4, H, AWAY), (1.5, E, AWAY)], fps) in CLEAR, fps  # put on a table


def test_a_hand_that_has_just_shown_an_item_is_not_called_empty():
    """The reader was not certain and has changed its mind. It may have been wrong the first time or the second. A cue that
    has to last or to be confirmed raises its alert up to three seconds after what the hand did."""
    late = max(PENDING_CONFIRM_SEC, PERSIST_WINDOW_SEC)
    for fps in RATES:
        way = [(2.0, E, AWAY), (1.0, MAYBE, AWAY), (1.0, E, AWAY)]
        logs, t = _hands(way, fps)
        assert logs[1].margin() >= hand_state.SURE and judge(t, logs) == "" and _says(way, fps) == "", fps
        assert _says([*way, (late - 1.0, E, AWAY)], fps) == "", fps
        assert _says([*way, (hand_state.RUN_SEC, E, AWAY)], fps) == "empty", fps


def test_the_own_pocket_moves_along_with_the_person():
    for middle in (True, False):
        log, t = HandLog(), 0.0
        for seconds, prob in ((1.4, E), (0.8, X), (2.0, H), (1.0, X)):
            for _ in range(int(round(seconds * 5))):
                x = 100.0 + 60.0 * t  # walks across the picture
                log.add(t, prob, (x, 300.0, 40.0), True, True, None, (x + 30.0, 170.0) if middle else None)
                t += 0.2
        assert (judge(t - 0.2, (log, HandLog())) == "own") is middle


def test_an_item_passed_from_hand_to_hand_stays_what_it_was():
    near = (260.0, 300.0, 40.0)
    for fps in RATES:
        taken = [(1.5, E, AWAY), (1.0, H, AWAY), (0.8, H, near), (1.6, E, near)]
        put = [(1.5, E, AWAY), (1.0, E, near), (0.8, E, near), (0.8, H, near), (0.8, X, BODY)]
        assert _says(put, fps, left=taken) not in CLEAR, fps
        own = [(1.5, E, AWAY), (0.8, X, POCKET), (0.8, H, POCKET), (0.8, H, near), (3.8, E, near)]
        for end, good in ((POCKET, True), (near, False)):  # back where it came from, or somewhere else
            put = [(1.5, E, AWAY), (1.6, E, near), (0.8, E, near), (3.0, H, near), (0.8, X, end)]
            assert (_says(put, fps, left=own) == "own") is good, (fps, end)


def test_in_doubt_nobody_is_called_harmless():
    calm = [(2.0, E, AWAY), (1.0, E, BODY)]
    logs, t = _hands(calm)
    assert judge(t, logs) == "empty"
    assert judge(t, [HandLog(), logs[1]]) == "empty"  # the other hand is never in the picture
    assert judge(t + 1.6, logs) == ""  # out of the picture since then
    assert judge(t, [HandLog(), HandLog()]) == "" and Hands().say(5.0) == ""
    assert _says(calm, left=((99.0, H, AWAY),)) == "held"  # something in the other hand
    assert _says(calm, left=((1.6, E, AWAY), (99.0, MAYBE, AWAY))) not in CLEAR
    assert _says([(3.0, MAYBE, BODY)]) not in CLEAR
    assert _says([(0.8, E, AWAY)]) == ""  # just came into view
    for prob, said in ((H, False), (UNSURE, False), (E, True)):  # not seen for a moment, and back with an item, unclear, clearly empty
        looks = _glances([(2.0, E, AWAY)]) + _glances([(0.4, prob, AWAY)], start=2.6)
        assert (_person_with(looks).say(looks[-1].ts) in CLEAR) is said, prob


def test_a_hand_resting_out_of_sight_does_not_block_the_verdict():
    rests = lambda seen: ((1.0, seen, BODY), (99.0, X, BODY))
    assert _says([(5.0, E, AWAY)], left=rests(E)) == "empty"
    assert _says([(5.0, E, AWAY)], left=((1.0, H, AWAY), (99.0, X, BODY))) not in CLEAR  # it took something along
    for before in (E, None):
        assert _says([(5.0, E, AWAY)], left=((1.0, before, AWAY), (99.0, None, AWAY))) == ""  # in the picture, but too small to read
    seen_once = ((2.0, None, None), (0.2, E, AWAY), (99.0, None, None))
    assert _says([(2.8, E, AWAY)], left=seen_once) == ""  # just now
    assert _says([(3.6, E, AWAY)], left=seen_once) == "empty"


def test_is_the_item_still_in_the_hand():
    taken = [(1.5, E, AWAY), (1.5, H, AWAY)]
    for fps in RATES:
        assert _says(taken, fps) == "held", fps
        assert _says([*taken, (0.8, H, BODY), (0.8, X, BODY)], fps) == "wait", fps  # out of sight a moment ago: the next clear look will tell
        assert _says([*taken, (0.8, H, BODY), (2.4, X, BODY)], fps) == "", fps  # it stays there
        assert _says([*taken, (0.8, H, BODY), (0.8, E, BODY)], fps) == "", fps  # bare
        assert _says([(1.5, E, AWAY), (0.4, MAYBE, AWAY)], fps) == "", fps  # one weak look is not enough
        looks = _glances(taken, fps) + _glances([(0.6, H, (630.0, 260.0, 40.0))], fps, start=3.0)  # to the border with it ...
        person = _person_with(looks)
        gone = _glances([(3.0, None, None)], fps, start=3.6)  # ... and out of the picture, the other hand is still there
        for g in gone:
            person.add(g)
        assert person.say(gone[-1].ts) == "out", fps

# --- what follows from it -------------------------------------------------------------------------------------------------


def test_harmless_hands_silence_the_movement_but_not_the_proof():
    for said in CLEAR:
        assert harmless(_inp(), said)
        assert not harmless(_inp(t_mean=0.9, t_checks=3), said)  # what rings the phone on its own
    for said in ("held", "wait", "out", ""):
        assert not harmless(_inp(), said)
    gone = _inp(inserted=True, item_gone=True)
    assert not harmless(gone, "empty") and harmless(gone, "own")  # an item was recognised and is gone
    lean = _inp(inserted=True, t_shop=0.55)
    assert not harmless(lean, "empty") and harmless(lean, "own")  # a small item in a closed hand


SHELF = [(1.5, E, AWAY), (1.0, H, AWAY), (0.4, H, BODY)]  # something from elsewhere, still in the hand


def _held(ts, trigger="visual_hit", lasting="", **inp):
    return Held(ts, trigger, lasting, _inp(now=ts, **inp), False, {"camera_name": "cam"})


def _play(way, cues, fps=5, seen_until=1e9, end=2.0, **kw):
    """The cues come up while the hands do all this. Returns what went out: (when, trigger), and the last word on the rest."""
    look, out, why, glances = LastLook(), [], "", _glances(way, fps, **kw)
    person, last = Hands(size=SIZE), 0.0
    todo = collections.deque(sorted(cues, key=lambda c: c.ts))
    for i in range(int(round((glances[-1].ts + end) * fps)) + 1):
        now = i / fps
        if now <= seen_until:
            last = now
            for g in glances:
                if abs(g.ts - now) < 1e-6:
                    person.add(g)
        while todo and todo[0].ts <= now + 1e-6:
            look.hold(todo.popleft())
        sent = look.settle(now, person, last)
        why = look.dropped or why
        if sent:
            out.append((round(now, 2), sent.trigger))
    return out, why, look


def test_an_alert_about_harmless_hands_is_dropped_and_calms_for_a_moment():
    own = [(1.5, E, AWAY), (0.8, X, BODY), (1.5, H, BODY), (2.0, X, BODY)]
    assert _play(own, [_held(4.4)])[:2] == ([], "own")
    assert _play([(6.0, E, BODY)], [_held(3.0)])[:2] == ([], "empty")
    _, _, look = _play([(6.0, E, BODY)], [_held(3.0), _held(3.2)])
    assert not look and look.calm_ts == 3.0
    # The same cue goes on while the hands have just become unclear: still the movement that was explained
    unclear = [(3.2, E, BODY), (1.0, H, BODY), (0.4, E, BODY), (2.0, X, BODY)]
    assert _play(unclear, [_held(3.0), _held(3.0 + 0.8 * CALM_SEC)])[:2] == ([], "empty")
    assert _play(unclear, [_held(3.0), _held(4.4 + CALM_SEC)])[0]


def test_an_item_still_in_the_hand_is_followed_until_it_disappears():
    gone = [*SHELF, (1.6, H, AWAY), (0.4, H, BODY), (3.0, E, BODY)]
    for fps in RATES:
        out, _, look = _play(gone, [_held(2.8)], fps)
        assert len(out) == 1 and 4.9 <= out[0][0] <= 5.7 and not look, (fps, out)
    assert _play([*SHELF, (WATCH_SEC + 2.0, H, AWAY)], [_held(2.8)])[:2] == ([], "held")  # carried about in the open
    own = [(1.5, E, AWAY), (0.8, X, BODY), (3.0, H, BODY), (2.0, X, BODY)]
    assert _play(own, [_held(3.0)])[:2] == ([], "own")  # put back


def test_whoever_leaves_with_the_item_in_plain_view_is_not_reported():
    way = [*SHELF, (6.0, H, AWAY)]
    assert _play(way, [_held(2.8)], seen_until=3.4)[:2] == ([], "held")
    hidden = [*SHELF, (6.0, X, BODY)]
    out, _, _ = _play(hidden, [_held(2.8)], seen_until=3.4)  # the hand was out of sight just then
    assert len(out) == 1 and out[0][0] <= 3.4 + LEFT_SEC + 0.4


def test_the_stronger_of_two_alerts_waits_and_the_time_runs_on():
    way = [*SHELF, (0.8, H, AWAY), (0.4, H, BODY), (3.0, E, BODY)]
    weak, strong = _held(2.8, "visual_persistent", "visual_persistent"), _held(3.4)
    assert weak.weak and not strong.weak
    assert [t for _, t in _play(way, [weak, strong])[0]] == ["visual_hit"]
    assert [t for _, t in _play(way, [_held(2.8), _held(3.4, "bag_persistent", "bag_persistent")])[0]] == ["visual_hit"]
    long = [*SHELF, (WATCH_SEC + 1.0, H, AWAY), (0.4, H, BODY), (3.0, E, BODY)]
    assert _play(long, [weak, strong])[0] == []  # not six seconds more for the second one


def test_the_same_cue_is_not_asked_about_twice():
    look = LastLook()
    assert look.hold(_held(1.0)) and not look.hold(_held(1.0 + 0.5 * last_look.AGAIN_SEC))
    assert look.hold(_held(1.1, INSERT_TRIGGER)) and look.hold(_held(1.2 + last_look.AGAIN_SEC, INSERT_TRIGGER)) and len(look.queue) == 3
    assert look.hold(_held(0.2, INSERT_TRIGGER))  # the clock went back: another video
    look.clear()
    assert not look


def test_an_alert_waits_for_the_answer_but_not_for_ever():
    person = _person_with(_glances([(3.0, E, BODY)]))
    for g in list(person.glances)[-4:]:
        g.prob, g.picture, g.asked = None, b"jpg", True  # being read
    look = LastLook()
    look.hold(_held(2.8))
    assert look.settle(3.0, person, 2.8) is None and look and not look.dropped
    assert look.settle(2.8 + LIMIT_SEC - 0.1, person, 2.8) is None
    assert look.settle(2.8 + LIMIT_SEC + 0.1, person, 2.8).ts == 2.8 and not look  # it goes out unread
    look.hold(_held(2.8))
    assert look.settle(3.0, person, 2.8, works=False).ts == 2.8 and not look  # the reader has broken down
    look.hold(_held(2.8))
    for g in person.glances:
        g.prob, g.picture = E, None
    assert look.settle(3.0, person, 2.8) is None and look.dropped == "empty"  # the answers have come

# --- the picture of a hand ------------------------------------------------------------------------------------------------


def _person(front=True, wrist=(300, 300)):
    kps = np.zeros((17, 3), np.float32)
    points = {5: (370, 170), 6: (270, 170), 7: (395, 255), 8: (245, 255), 9: (400, 340), 10: wrist, 11: (355, 360), 12: (285, 360)}
    for k, p in points.items():
        kps[k] = (*p, 0.9)
    if not front:
        for a, b in ((5, 6), (7, 8), (11, 12)):
            kps[[a, b], 0] = kps[[b, a], 0]
    return kps, np.array([200, 55, 440, 475], np.float32)


def test_only_a_hand_in_full_view_can_have_taken_it_from_the_own_pocket():
    shape = (480, 640)
    for front in (True, False):
        kps, box = _person(front)
        assert faces_camera(kps) is front
        assert hand_place(kps, box, (300.0, 330.0, 60.0), shape) == (True, front)
        assert hand_place(kps, box, (520.0, 330.0, 60.0), shape) == (False, False)
    kps, box = _person()
    assert hand_place(kps, box, (300.0, 440.0, 90.0), shape) == (True, False)  # it may come up from below the picture
    assert hand_place(kps, box, (520.0, 330.0, 60.0), shape, bag=(480, 300, 560, 400)) == (True, True)
    kps[[5, 6, 11, 12], 2] = 0.1
    assert not faces_camera(kps)


SLEEVE, SKIN = (52, 40, 36), (120, 150, 200)


def _picture(person=True, item=None, light=1.0):
    """A shelf full of goods, and somebody who holds the right hand in front of it. Returns also skeleton and box."""
    out = np.full((360, 480, 3), 150, np.uint8)
    for i in range(6):
        cv2.rectangle(out, (230 + 40 * i, 40), (256 + 40 * i, 320), (20 + 25 * i, 60, 150 - 20 * i), -1)
    kps, box = np.zeros((17, 3), np.float32), np.array([90, 30, 400, 355], np.float32)
    for k, p in {5: (130, 130), 6: (210, 130), 7: (120, 200), 8: (270, 180), 9: (125, 260), 10: (330, 180), 11: (145, 280), 12: (200, 280)}.items():
        kps[k] = (*p, 0.9)
    if person:
        cv2.rectangle(out, (120, 115), (220, 350), SLEEVE, -1)
        cv2.circle(out, (170, 75), 34, SKIN, -1)
        for a, b in ((5, 7), (7, 9), (6, 8), (8, 10)):
            cv2.line(out, tuple(map(int, kps[a, :2])), tuple(map(int, kps[b, :2])), SLEEVE, 20)
        if item is not None:
            cv2.rectangle(out, (336, 138), (372, 178), item, -1)
        cv2.circle(out, (348, 180), 15, SKIN, -1)
    out = np.clip(out * light + np.random.default_rng(1).normal(0, 1.5, out.shape), 0, 255).astype(np.uint8)
    return out, kps, box


def test_a_hand_is_cut_out_of_the_full_picture():
    frame = np.full((400, 600, 3), 200, np.uint8)
    cv2.circle(frame, (300, 200), 12, (0, 0, 255), -1)
    seen = lambda *place: cv2.imdecode(np.frombuffer(picture_of(frame, *place), np.uint8), cv2.IMREAD_COLOR).astype(int)
    whole, edge = seen(300.0, 200.0, 60.0), seen(20.0, 200.0, 60.0)
    assert whole.shape == (CROP, CROP, 3) and whole[80, 80, 2] > 220 and whole[80, 80, 0] < 40 and abs(whole[10, 10] - 200).max() < 8
    assert abs(edge[80, 10] - GREY).max() < 8 and abs(edge[80, 150] - 200).max() < 8  # a third of it lies outside the picture
    assert picture_of(frame, 300.0, 200.0, 0.9 * hand_state.MIN_ARM_PX) is None and picture_of(frame, -30.0, 200.0, 60.0) is None


# --- all hands of a camera ------------------------------------------------------------------------------------------------


class _Reader:
    """Answers with the same probabilities for every hand and counts the hands."""

    def __init__(self, prob=E, ms=10.0, slow=0.0):
        self.prob, self.ms, self.slow, self.session, self.read = prob, ms, slow, True, []

    def __call__(self, pictures):
        assert all(cv2.imdecode(np.frombuffer(p, np.uint8), cv2.IMREAD_COLOR).shape == (CROP, CROP, 3) for p in pictures)
        time.sleep(self.slow)
        self.read.append(len(pictures))
        return np.tile(np.array(self.prob, np.float32), (len(pictures), 1))


def _by_night(picture):
    """Black and white, and sent as a camera sends it."""
    grey = cv2.cvtColor(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return cv2.imdecode(cv2.imencode(".jpg", grey, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], cv2.IMREAD_COLOR)


def _watch(states, hands, seconds=4.0, fps=5, start=0.0, sizes=None, bags=None, night=False):
    """Everybody in `hands` holds both hands still. Returns the time of the last picture."""
    watch, (picture, kps, box), sizes = HandWatch(), _picture(), sizes or [1.0] * len(hands)
    frame = cv2.resize(_by_night(picture) if night else picture, (960, 720))
    points = np.stack([kps[:, :2] * 2.0 * k for k in sizes])
    for i in range(int(round(seconds * fps))):
        t = start + i / fps
        scene = watch.add("cam", t, frame, list(hands), [box * 2.0 * k for k in sizes], points, np.stack([kps[:, 2]] * len(sizes)))
        states.add(t, frame, scene, hands, bags)
    return t


def test_hands_are_read_only_when_somebody_asks():
    reader, hands = _Reader(), {1: Hands(), 2: Hands()}
    states = HandStates(reader)
    t = _watch(states, hands)
    looks = hands[1].glances
    assert not reader.read and len(looks) == 40 and all(g.picture for g in looks) and hands[1].say(t) == ""
    states.ask(hands[1], t, wait=True)
    assert hands[1].say(t) == "empty" and sum(reader.read) == 40 and max(reader.read) <= hand_state.BATCH
    states.ask(hands[1], t, wait=True)
    assert sum(reader.read) == 40 and hands[2].say(t) == "" and all(g.picture for g in hands[2].glances)  # nobody asked about number 2


def test_the_answer_comes_beside_everything_else():
    reader, hands = _Reader(slow=0.01), {1: Hands()}
    states = HandStates(reader)
    t = _watch(states, hands, seconds=2.0)
    began = time.perf_counter()
    states.ask(hands[1], t)
    states.ask(hands[1], t)  # is being read already
    assert time.perf_counter() - began < 0.15 and hands[1].known_until(t) < t  # to read them takes 0.2
    states._pool.submit(int).result(timeout=5.0)
    assert hands[1].known_until(t) == t and hands[1].say(t) == "empty" and sum(reader.read) == len(hands[1].glances) == 20
    u = _watch(states, hands, seconds=0.4, start=t + 0.2)
    assert t < hands[1].known_until(u) < u  # the newest looks have not been asked about


def test_a_slow_computer_does_not_read_ahead():
    for ms, reads in ((0.0, True), (hand_state.AHEAD_MS, True), (hand_state.AHEAD_MS + 1.0, False)):  # 0: has never read
        reader, hands = _Reader(ms=ms), {1: Hands()}
        states = HandStates(reader)
        states.ask_ahead(hands[1], _watch(states, hands, seconds=1.0))
        states._pool.submit(int).result(timeout=5.0)
        assert bool(reader.read) is reads, ms


def test_only_what_an_answer_needs_is_kept():
    reader, hands = _Reader(), {1: Hands()}
    states = HandStates(reader)
    t = _watch(states, hands, seconds=KEEP_SEC + 2.0)
    looks = hands[1].glances
    assert t - looks[0].ts <= KEEP_SEC < t - looks[0].ts + 0.21 and all((g.picture is not None) == (t - g.ts <= READ_SEC + 1e-6) for g in looks)
    states.ask(hands[1], t, wait=True)
    assert sum(reader.read) <= 2 * (5 * READ_SEC + 1) and hands[1].say(t) == "empty" and hands[1].known_until(t) == t
    _watch(states, hands, seconds=0.4, start=1.0)  # the clock went back: another video
    assert len(looks) == 4


def test_among_many_people_the_nearest_are_kept():
    sizes = [0.5 + 0.05 * i for i in range(MOST_PEOPLE + 2)]
    hands = {i: Hands() for i in range(len(sizes))}
    _watch(HandStates(_Reader()), hands, seconds=0.4, sizes=sizes)
    assert [all(g.picture for g in hands[i].glances) for i in hands] == [False] * 2 + [True] * MOST_PEOPLE
    assert all(hands[i].glances for i in hands)  # that the hand was there is known all the same: nobody is called harmless
    small = {1: Hands()}
    _watch(HandStates(_Reader()), small, seconds=0.4, sizes=[0.15])
    assert not any(g.picture for g in small[1].glances)  # a few pixels say nothing


def test_nothing_is_said_about_hands_in_black_and_white():
    """The reader has never seen such pictures; there everything alerts as before."""
    for light in (1.0, 0.25):
        assert not colourless(_picture(light=light)[0]) and colourless(_by_night(_picture(light=light)[0])), light
    reader, hands = _Reader(), {1: Hands()}
    states = HandStates(reader)
    states.ask(hands[1], _watch(states, hands, night=True), wait=True)
    assert not reader.read and hands[1].glances and hands[1].say(3.8) == ""


def test_a_bag_is_given_in_the_full_picture():
    def right_hand(bags):
        hands = {1: Hands()}
        _watch(HandStates(_Reader()), hands, seconds=0.2, bags=bags)
        return hands[1].glances[-1]

    bag = (630.0, 300.0, 780.0, 420.0)  # around the hand held out to the shelf
    assert right_hand({1: bag}).at_body and not right_hand({1: None}).at_body and not right_hand(None).at_body


def test_after_an_error_everything_alerts_as_without_the_reader():
    def broken(pictures):
        raise ValueError("broken")

    broken.session, broken.ms = True, 0.0
    for fault in ("reading", "adding"):
        states, hands, said = HandStates(broken), {1: Hands()}, []
        states._logger = types.SimpleNamespace(exception=lambda *a: said.append(a))
        t = _watch(states, hands, seconds=1.0)
        assert states.works
        if fault == "reading":
            states.ask(hands[1], t, wait=True)
        else:
            states.add(t + 0.2, None, None, hands)
        assert not states.works and len(said) == 1, fault
        states.ask(hands[1], t, wait=True)
        states.add(t + 0.4, None, None, hands)
        assert len(said) == 1, fault


def test_the_hands_stay_with_a_person_who_gets_a_new_number():
    """The tracker often loses somebody for a moment. Who has just taken something is not a newcomer with empty hands, and an
    alert about them still goes out."""
    det = ShopliftingDetector.__new__(ShopliftingDetector)
    det.tracks, det._lost_tracks = {}, {}
    frame, box = np.full((360, 480, 3), 90, np.uint8), (90, 30, 400, 355)
    before = det._get_or_restore_track(1, frame, box, 0.0, {1})
    before.last_bbox = box
    before.hands = _person_with(_glances([(1.0, E, AWAY), (1.5, H, AWAY)]))
    before.last_look.hold(_held(2.4))
    before.last_seen = 2.4
    after = det._get_or_restore_track(7, frame, box, 2.6, {7})
    assert after.hands is before.hands and after.hands.say(2.6) == "held" and after.last_look


# --- the engine -----------------------------------------------------------------------------------------------------------


class _Camera:
    def snapshot_ring_buffer_before(self, at, seconds):
        return [(at - 1.0, "a picture from before")]


def _detector(**kw):
    """As much of the engine as an alert needs that waits. `sent`: what it told the staff."""
    det = ShopliftingDetector.__new__(ShopliftingDetector)
    states = types.SimpleNamespace(works=True, ask=lambda *a, **k: None)
    states.failed = lambda what: setattr(states, "works", False)
    config = types.SimpleNamespace(camera_name="cam", clip_pre_seconds=5)
    settings = dict(
        hand_states=states, camera=_Camera(), config=config, sent=[], _active_camera_name="cam", _waiting=[], _looked={}, _focus_until={},
        _camera_alert_times={}, _async_temporal=False, _logger=types.SimpleNamespace(info=lambda *a: None, exception=lambda *a: None),
        clip_checks=ClipChecks(None), _cues=[],  # the first: not installed
    )
    for name, value in {**settings, **kw}.items():
        setattr(det, name, value)
    det._raise_alert = lambda state, inp, trigger, paced, **alert: det.sent.append((trigger, alert))
    return det


def _alert(det, ts, trigger="visual_hit", lasting="", moment=False, camera="cam", **inp):
    picture = np.zeros((4, 4, 3), np.uint8)
    return Held(ts, trigger, lasting, _inp(now=ts, **inp), moment, dict(
        frame=picture, at=1000.0 + ts, tube=[], spare=None, camera_name=camera, camera=det.camera, calib_features={}, track_id=1,
    ))


def _somebody(way, until, **kw):
    state = PersonTrackState(track_id=1, first_seen=0.0, last_seen=until)
    state.hands = _person_with(g for g in _glances(way, **kw) if g.ts <= until + 1e-6)
    return state


def test_a_harmless_alert_never_reaches_the_staff():
    for way, own in (([(1.5, E, AWAY), (0.8, X, BODY), (1.5, H, BODY), (2.0, X, BODY)], True), ([(6.0, E, BODY)], False)):
        det, state = _detector(), _somebody(way, 5.0)
        state.pending_alert = {"t": 4.8, "conf": 0.8, "trigger": "visual_hit"}
        state.persistent.cues.append((4.8, "visual_hit"))
        det._hold_alert(state, _alert(det, 5.0))
        assert det._waiting == [state]
        det._settle_waiting(5.0, "cam")
        assert not det.sent and not det._waiting and state.pending_alert is None and not state.persistent.cues
        assert state.last_alert_time < 0.0 and not det._camera_alert_times  # it does not hold back the next one
        assert (state.own_shown_until > 5.0) is own


def test_what_goes_out_shows_the_moment_it_was_about():
    det, state = _detector(), _somebody([*SHELF, (3.0, E, BODY)], 4.0)
    alert = _alert(det, 3.6, "pocket_insert", moment=True, inserted=True, item_gone=True)
    state.insertion.last_event_ts = state.insertion.event_ts = 3.6
    picture = alert.alert["frame"]
    det._hold_alert(state, alert)
    picture[:] = 255  # the next picture is analysed in the same memory
    det._settle_waiting(4.0, "cam")
    (trigger, sent), = det.sent
    assert trigger == "pocket_insert" and sent["frame"].max() == 0 and sent["at"] == 1003.6 and sent["camera"] is det.camera
    assert sent["before"] == [(1002.6, "a picture from before")] and sent["level"] == "alarm"
    assert not state.insertion.active(4.0) and state.insertion.known == 2 and state.last_alert_time == 4.0 and state.alert_shown_until > 4.0
    assert det._camera_alert_times["cam"][0] == 4.0 and not det._waiting


def test_a_weak_note_that_waited_does_not_hold_back_what_follows():
    det, state = _detector(), _somebody([*SHELF, (3.0, E, BODY)], 4.0)
    det._hold_alert(state, _alert(det, 3.6, "visual_persistent", "visual_persistent"))
    det._settle_waiting(4.0, "cam")
    assert len(det.sent) == 1 and state.last_alert_time < 0.0 and state.persistent.last_fired == 4.0


def test_cameras_that_take_turns_do_not_lose_anybody():
    """Next to many cameras a person is looked at only now and then. That does not mean that they have left."""
    for looks_on, told in ((True, 0), (False, 1)):
        det, state = _detector(), _somebody([*SHELF, (0.4, X, BODY)], 3.2)  # an item, and now the hand is out of sight
        det._hold_alert(state, _alert(det, 3.0))
        det._settle_waiting(3.2, "cam")
        for i in range(1, 12):
            det._settle_waiting(3.2 + 0.4 * i, "another")
        assert not det.sent and det._waiting == [state]
        if looks_on:  # there they are again, with the item in the open
            state.hands.add(Glance(7.8, 1, AWAY, False, False, None, prob=H, asked=True))
            state.hands.add(Glance(7.8, 0, AWAY, False, False, None, prob=E, asked=True))
            state.last_seen = 7.8
            det._settle_waiting(7.8, "cam")
        else:  # their camera has stopped
            det._settle_waiting(3.2 + CAMERA_QUIET_SEC + 0.1, "another")
        assert len(det.sent) == told and (not told or det.sent[0][1]["camera_name"] == "cam")


def test_an_error_in_the_verdict_lets_the_alert_go_out():
    det, state = _detector(), _somebody([(6.0, E, BODY)], 5.0)
    state.hands.say = lambda now: 1 / 0
    det._hold_alert(state, _alert(det, 5.0))
    det._settle_waiting(5.0, "cam")
    assert len(det.sent) == 1 and not det.hand_states.works and not det._waiting


def test_an_alert_is_settled_also_when_no_picture_comes():
    det, state, said = _detector(), _somebody([(6.0, E, BODY)], 5.0), []
    det._settle_idle()  # nothing waits
    now = time.time()
    det._looked["cam"] = state.last_seen = now - LEFT_SEC - 0.2
    for g in state.hands.glances:
        g.ts += now - 7.0
    det._hold_alert(state, _alert(det, now - 2.2))
    det._logger.info = lambda *a: said.append(a)
    det._settle_idle()
    assert not det.sent and not det._waiting and len(said) == 1
    det._hold_alert(state, _alert(det, now - 2.2, item_gone=True))
    det._report = lambda *a: 1 / 0
    det._settle_idle()  # whatever goes wrong, the analysis goes on
    assert not det._waiting


def test_a_recording_that_ends_leaves_nothing_open():
    way = [*SHELF, (0.6, X, BODY)]
    det, state = _detector(), _somebody(way, 3.4)
    det._hold_alert(state, _alert(det, 3.4))
    det._settle_waiting(3.4, "cam")
    assert det._waiting and not det.sent
    det.finish_recording(3.4)
    assert len(det.sent) == 1 and not det._waiting


def test_the_picture_of_every_hand_is_kept_while_the_engine_looks():
    states, state = HandStates(_Reader()), PersonTrackState(track_id=1)
    det, (picture, kps, box) = _detector(hand_states=states, hand_watch=HandWatch(), tracks={1: state}), _picture()
    for i in range(12):
        det._watch_hands(0.2 * i, picture, [1], [box], kps[None, :, :2], kps[None, :, 2])
    assert len(state.hands.glances) == 24 and all(g.picture for g in state.hands.glances)
    det._hold_alert(state, _alert(det, 2.2))
    state.last_seen = 2.2
    det._settle_waiting(2.2, "cam")
    assert not det.sent and not det._waiting  # read in one go, both hands are empty


# --- the reader itself ----------------------------------------------------------------------------------------------------


def test_without_the_file_nothing_changes():
    with tempfile.TemporaryDirectory() as folder:
        states = HandStates(HandReader(Path(folder)))
    hands = {1: Hands()}
    t = _watch(states, hands, seconds=1.0)
    states.ask(hands[1], t, wait=True)
    assert not states.works and not hands[1].glances


def test_the_reader_is_there_and_answers():
    reader = HandReader()
    assert reader.session is not None, NET_FILE
    rng = np.random.default_rng(5)
    blurred = [cv2.GaussianBlur(rng.uniform(0, 255, (CROP, CROP, 3)).astype(np.float32), (0, 0), s) for s in (2, 6)]
    pictures = [cv2.imencode(".jpg", np.uint8(p))[1].tobytes() for p in blurred]
    both = reader(pictures)
    assert both.shape == (2, 4) and np.allclose(both.sum(1), 1.0, atol=1e-3) and both.min() >= 0.0 and reader.ms > 0.0
    assert np.array_equal(reader(pictures[:1])[0], both[0])  # a hand is not judged by the others read with it
    assert np.array_equal(reader(pictures[::-1] * 3)[1::2], np.stack([both[0]] * 3))


def test_the_installer_ships_the_reader():
    script = Path(__file__).resolve().parent.parent / "installer" / "GhostDetection.iss"
    if not script.is_file():
        return  # only in the source tree
    listed = script.read_text(encoding="utf-8")
    assert all(f"ai_engine\\{name}\"" in listed for name in (NET_FILE, "hand_state.py", "last_look.py", "hand_item.py"))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name, flush=True)
