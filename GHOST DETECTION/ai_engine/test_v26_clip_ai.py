"""The AI on this computer that watches the ten seconds around an alert before anybody is told (`clip_ai`).
Whatever goes wrong with it, an alert is late at most, never lost."""

from __future__ import annotations

import logging
import re
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

import clip_ai
from alert_decision import DOUBT_TRIGGER, INSERT_TRIGGER
from clip_ai import (
    AFTER_SEC, AT_MOST, BEFORE_SEC, CONFIRMED, CONFIRMED_FROM, DOUBT_GAP_SEC, HARMLESS, HARMLESS_BELOW, MAX_FAILURES, MAX_WAITING, OPEN, PICTURE_SIDE,
    PICTURES, QUESTIONS, SAME_CLIP_SEC, SCENE, SECOND_LOOK_SEC, WAIT_SEC, Check, ClipChecks, LocalModel, around, choose, find_folder, lists_chip, verdict, weigh,
    wider, yes_or_no,
)
from detector import CONFIRMED_NOTE, ShopliftingDetector
from detector_models import DetectorConfig, PersonTrackState
from evidence_pipeline import build_signal_timeline
from overlay_renderer import readable
from test_v25_own_items import AWAY, BODY, E, H, X, _alert, _detector, _somebody

ENGINE = Path(__file__).resolve().parent
QUIET = logging.getLogger("clip-ai-test")
QUIET.addHandler(logging.NullHandler())
QUIET.propagate = False
SURELY, HARDLY, PERHAPS = CONFIRMED_FROM + 1.0, HARMLESS_BELOW - 1.0, (HARMLESS_BELOW + CONFIRMED_FROM) / 2


class _Model:
    """Stands in for the model's process."""

    def __init__(self, *scores, starts=True):
        self.scores, self.starts, self.running, self.closed, self.shown, self.stops = list(scores), starts, False, False, [], 0
        self.on_chip = self.fast = True

    def start(self):
        self.running = self.starts
        return self.starts

    def stop(self):
        self.running, self.stops = False, self.stops + 1

    def ask(self, pictures, limit):
        self.shown.append(pictures)
        score = self.scores.pop(0)
        if isinstance(score, Exception):
            raise score
        return None if score is None else [score] * len(QUESTIONS)


class _Ring:
    """A camera that remembers its last seconds, ten pictures each. The brightness tells the time since the alert."""

    def __init__(self, at):
        self.at = at

    def _pictures(self, first, last):
        return [(self.at + 0.1 * i, np.full((60, 80, 3), 100 + i, np.uint8)) for i in range(first, last)]

    def snapshot_ring_buffer_before(self, at, seconds):
        return [p for p in self._pictures(-70, 1) if at - seconds <= p[0] <= at]

    def snapshot_ring_buffer_after(self, at):
        return [p for p in self._pictures(1, 80) if p[0] > at]


def _checks(*scores, **kw):
    lent = []
    checks = ClipChecks(QUIET, lend_chip=lent.append)
    checks.model, checks.lent = _Model(*scores, **kw), lent
    return checks


def _check(ago=AFTER_SEC + 0.1, person=None):
    at = time.time() - ago
    ring = _Ring(at)
    return Check(person or PersonTrackState(track_id=1), types.SimpleNamespace(weak=False), ring, at, ring.snapshot_ring_buffer_before(at, 7.0))


def _wait(fn, seconds=10.0):
    until = time.time() + seconds
    while time.time() < until:
        found = fn()
        if found:
            return found
        time.sleep(0.01)
    raise AssertionError("nothing happened")


def _enough_memory(monkeypatch=None):
    real, clip_ai._memory_left = clip_ai._memory_left, lambda: True
    return real


# --- what the model is shown and what its answer means ----------------------------------------------------------------------


def test_three_outcomes():
    assert HARMLESS_BELOW < CONFIRMED_FROM
    assert [verdict(s) for s in (HARDLY, HARMLESS_BELOW, PERHAPS, CONFIRMED_FROM, SURELY)] == [HARMLESS, OPEN, OPEN, CONFIRMED, CONFIRMED]
    assert verdict(None) == OPEN  # no answer is no reason to be silent


def test_the_answer_is_read_from_the_first_word():
    def words(**kw):
        return [{"token": t, "logprob": float(np.log(p))} for t, p in kw.items()]

    assert abs(yes_or_no(words(YES=0.6, NO=0.3)) - np.log(2.0)) < 1e-6
    assert abs(yes_or_no(words(**{" Yes": 0.2, "YES": 0.1, "no": 0.6})) + np.log(2.0)) < 1e-6
    assert yes_or_no(words(YES=0.9)) > 10.0 and yes_or_no(words(NO=0.9)) < -10.0
    assert yes_or_no(words(The=0.8, YES=0.1, NO=0.05)) is None and yes_or_no([]) is None


def test_all_answers_count_the_same():
    hidden = [2.0] * len(QUESTIONS)
    assert abs(weigh(hidden) - 2.0) < 1e-9 and abs(weigh([-a for a in hidden]) + 2.0) < 1e-9 and weigh(None) is None and weigh([]) is None
    hidden[0] = 1e6
    assert abs(weigh(hidden) - (2.0 + (AT_MOST - 2.0) / len(QUESTIONS))) < 1e-9
    assert len(set(QUESTIONS)) == len(QUESTIONS) and all(q.endswith("?") and q.isascii() for q in QUESTIONS)


def test_pictures_are_spread_over_the_whole_clip():
    clip = _Ring(0.0)._pictures(-50, 51)
    shown = choose(clip)
    times = [int(p[0, 0, 0]) - 100 for p in shown]
    assert len(shown) == PICTURES and times[0] == -50 and times[-1] == 50
    assert max(np.diff(times)) - min(np.diff(times)) <= 1
    assert len(choose(clip[:3])) == 3 and choose([]) == [] and all(p.shape == (60, 80, 3) for p in shown)  # nothing is blown up
    others = [int(p[0, 0, 0]) - 100 for p in choose(clip, between=True)]  # what the second look sees
    assert len(others) == PICTURES and not set(others) & set(times) and max(np.diff(others)) - min(np.diff(others)) <= 1
    assert len(choose(clip[:3], between=True)) == 3 and choose([], between=True) == []


def test_only_the_part_with_the_person_is_shown():
    big = [(0.0, np.zeros((720, 1280, 3), np.uint8))]
    h, w = choose(big)[0].shape[:2]  # no more than the model uses, and hardly less
    assert 0.99 * PICTURE_SIDE**2 <= h * w <= PICTURE_SIDE**2 and abs(w / h - 1280 / 720) < 0.01
    box = around([(0.4, 0.2, 0.5, 0.8), (0.5, 0.3, 0.6, 0.9)])
    assert np.allclose(box, (0.376, 0.144, 0.624, 0.956))
    h, w = choose(big, box)[0].shape[:2]
    assert h * w <= PICTURE_SIDE**2 and abs(w / h - 0.248 * 1280 / (0.812 * 720)) < 0.02
    assert around([]) is None and around([(0.0, 0.0, 1.0, 1.0)]) is None  # seen everywhere: the whole picture
    assert np.allclose(around([(-0.2, 0.1, 0.1, 1.2)]), (0.0, 0.012, 0.136, 1.0)) and around([(1.2, 1.1, 1.3, 1.4)]) is None
    assert np.allclose(wider((0.1, 0.4, 0.3, 0.8)), (0.0, 0.2, 0.4, 1.0)) and wider(None) is None and wider(box) is not None
    assert wider((0.1, 0.1, 0.8, 0.8)) is None  # as good as everything
    assert choose(big, (0.5, 0.5, 0.5, 0.5))[0].size > 0


# --- alerts that wait -----------------------------------------------------------------------------------------------------


def test_the_clip_is_watched_once_it_is_complete():
    real = _enough_memory()
    try:
        checks, check = _checks(SURELY, HARDLY, HARDLY, PERHAPS), _check(ago=1.0)
        assert checks.state == "ready" and checks.add(check) and checks.state == "watching"
        assert checks.step(check.at + AFTER_SEC - 0.1) == [] and check.after is None
        _wait(lambda: checks.model.running)  # gets ready meanwhile
        check.person.path.extend([(check.at - 6.0, (0.9, 0.9, 1.0, 1.0)), (check.at, (0.2, 0.2, 0.4, 0.9)), (check.at + 6.0, (0.9, 0.9, 1.0, 1.0))])
        assert _wait(lambda: checks.step(check.at + AFTER_SEC)) == [check] and not checks.waiting and checks.state == "ready"
        assert check.verdict == CONFIRMED and abs(check.score - SURELY) < 1e-9 and check.box == around([(0.2, 0.2, 0.4, 0.9)])
        times = [int(p[0, 0, 0]) - 100 for p in checks.model.shown[0]]
        assert -10 * BEFORE_SEC <= times[0] <= -49 and 49 <= times[-1] <= 10 * AFTER_SEC + 2  # tenths of a second around the alert
        for wanted in (HARMLESS, OPEN):
            check = _check()
            assert checks.add(check) and _wait(lambda: checks.step(time.time())) == [check] and check.verdict == wanted
    finally:
        clip_ai._memory_left = real
        checks.close()


def test_nobody_stays_silent_after_a_single_look():
    """The alert may mean the person next to them, and an item may be in sight only between two pictures. So a harmless clip is
    watched once more, more of it and at other moments, and only both looks together make a "no"."""
    real = _enough_memory()
    try:
        never, faint = HARMLESS_BELOW - 3.0, HARMLESS_BELOW + 0.5
        checks = _checks(HARDLY, HARDLY, never, faint, HARDLY, PERHAPS, HARDLY, SURELY, HARDLY, None, HARDLY, OSError("gone"))
        for wanted in (HARMLESS, HARMLESS, OPEN, OPEN, OPEN, OPEN):  # the looks disagree: that is no confirmation either
            check = _check()
            check.person.path.append((check.at, (0.2, 0.2, 0.4, 0.9)))
            assert checks.add(check) and _wait(lambda: checks.step(time.time())) == [check] and check.verdict == wanted
            first, again = checks.model.shown[-2:]
            assert first[0].shape[1] < again[0].shape[1] < 80 and len(first) == len(again) == PICTURES
        checks.close()
        checks = _checks(HARDLY, SURELY, HARDLY)
        early, late = _check(), _check()
        early.after, late.after = ([(c.at + 0.1, np.full((60, 80, 3), 0, np.uint8))] for c in (early, late))
        with checks._change:
            checks.waiting.extend((early, late))
            checks._todo.extend((early, late))
        assert checks.add(_check(ago=0.0))  # wakes up the thread
        _wait(lambda: early.verdict and late.verdict)
        assert (early.verdict, late.verdict) == (HARMLESS, CONFIRMED)  # everybody's first look comes before a second one
        checks.close()
    finally:
        clip_ai._memory_left = real


def test_the_second_look_may_take_longer():
    checks, check = _checks(), _check()
    checks.waiting.append(check)
    check.after, check.score, check.wait = [], HARDLY, WAIT_SEC + SECOND_LOOK_SEC
    assert checks.step(check.at + WAIT_SEC + 1.0) == []
    assert checks.step(check.at + WAIT_SEC + SECOND_LOOK_SEC + 0.1) == [check] and check.verdict == OPEN
    late = _check(ago=WAIT_SEC + SECOND_LOOK_SEC)
    late.after, late.score, late.wait = [], HARDLY, WAIT_SEC + SECOND_LOOK_SEC
    checks._look(late)  # no time left to ask: that is not a "no"
    assert late.verdict == OPEN and not checks.model.shown
    gone = _check()  # its time was up during the first look
    gone.after, gone.score, gone.wait, gone.verdict = [], HARDLY, WAIT_SEC + SECOND_LOOK_SEC, OPEN
    checks._look(gone)
    assert gone.verdict == OPEN and not checks.model.shown


def test_an_alert_is_not_held_back_for_ever():
    real = _enough_memory()
    try:
        checks, check = _checks(), _check()
        checks.model.ask = lambda *a: time.sleep(30)  # does not answer
        assert checks.add(check) and checks.step(check.at + WAIT_SEC - 1.0) == []
        assert checks.step(check.at + WAIT_SEC + 0.1) == [check] and check.verdict == OPEN and not checks.waiting
        late = _check(ago=-100.0)  # the clock of the computer was set back meanwhile
        assert checks.add(late) and checks.step(time.time()) == [late] and late.verdict == OPEN
    finally:
        clip_ai._memory_left = real


def test_after_errors_alerts_go_out_as_without_the_ai():
    real = _enough_memory()
    try:
        for model in (dict(starts=False), dict()):
            checks = _checks(*[OSError("broken")] * 9, **model)
            for i in range(MAX_FAILURES):
                check = _check()
                assert checks.add(check), i
                assert _wait(lambda: checks.step(time.time())) == [check] and check.verdict == OPEN and check.score is None
            _wait(lambda: checks.state == "resting")
            assert not checks.open and not checks.add(_check()) and not checks.waiting and not checks.model.running
            checks._rests_until = 0.0
            assert checks.open  # tries again after a while
            checks.close()
        checks = _checks(OSError("once"), SURELY, OSError("again"), SURELY)
        for wanted in (OPEN, CONFIRMED, OPEN, CONFIRMED):
            check = _check()
            assert checks.add(check) and _wait(lambda: checks.step(time.time())) == [check] and check.verdict == wanted
        checks.close()
    finally:
        clip_ai._memory_left = real


def test_the_live_networks_do_not_wait_for_the_chip_meanwhile():
    real = _enough_memory()
    try:
        for score, on_chip in ((SURELY, True), (OSError("gone"), True), (SURELY, False)):
            checks, check, during = _checks(score), _check(), []
            ask, checks.model.on_chip = checks.model.ask, on_chip
            checks.model.ask = lambda *a: (during.append(list(checks.lent)), ask(*a))[1]
            assert checks.add(check) and _wait(lambda: checks.step(time.time())) == [check]
            assert during == [[on_chip]] and checks.lent == [on_chip, False]  # given back, whatever happened
            checks.close()
    finally:
        clip_ai._memory_left = real


def test_when_the_ai_cannot_take_an_alert():
    real = _enough_memory()
    try:
        missing = ClipChecks(QUIET)
        assert missing.state == "missing" and not missing.add(_check()) and missing.close() == []
        checks = _checks(*[SURELY] * 9)
        checks.enabled = False
        assert checks.state == "off" and not checks.add(_check())
        checks.enabled = True
        clip_ai._memory_left = lambda: False
        assert checks.open and not checks.add(_check()) and checks.state == "short"  # the computer is full
        checks.model.running = True
        assert checks.state == "ready"
        assert checks.add(_check(ago=0.0))  # it already is in memory
        checks.waiting.extend(_check(ago=0.0) for _ in range(MAX_WAITING - 1))
        assert not checks.open and not checks.add(_check())
        left = checks.close()
        assert len(left) == MAX_WAITING and not checks.waiting and not checks.model.running and checks.model.closed
        assert not checks._thread.is_alive()
        clip_ai._memory_left = lambda: True
        check = _check()  # the engine has been started again
        assert checks.add(check) and not checks.model.closed and _wait(lambda: checks.step(time.time())) == [check] and check.verdict == CONFIRMED
        checks.close()
    finally:
        clip_ai._memory_left = real


def test_the_memory_is_given_back_when_nothing_happens():
    real, wait, roomy = _enough_memory(), clip_ai.IDLE_SEC, clip_ai._roomy
    try:
        for much, stays in ((False, False), (True, True)):
            clip_ai.IDLE_SEC, clip_ai._roomy = 300.0, lambda: much
            checks, check = _checks(SURELY), _check()
            assert checks.add(check) and _wait(lambda: checks.step(time.time())) and checks.model.running
            clip_ai.IDLE_SEC = 0.0
            with checks._change:
                checks._change.notify_all()
            if stays:
                time.sleep(0.2)
            else:
                _wait(lambda: not checks.model.running)
            assert checks.model.running is stays
            checks.close()
    finally:
        clip_ai._memory_left, clip_ai.IDLE_SEC, clip_ai._roomy = real, wait, roomy


def test_cues_that_follow_each_other_share_a_clip():
    checks, check, other = _checks(), _check(ago=0.0), PersonTrackState(track_id=2)
    checks.waiting.append(check)
    assert checks.same_clip(check.person, check.at) is check and checks.same_clip(check.person, check.at + SAME_CLIP_SEC) is check
    assert checks.same_clip(check.person, check.at + SAME_CLIP_SEC + 0.1) is None and checks.same_clip(other, check.at) is None
    later = _check(ago=0.0, person=check.person)
    later.at = check.at + 4.0
    checks.waiting.append(later)
    # Somebody who keeps raising cues does not fill the queue that fast: from the third on the end of a clip is good enough,
    # unless a hand goes into a pocket right then. A moment that no clip shows is never taken for watched.
    assert checks.same_clip(check.person, check.at + 8.9) is later and checks.same_clip(check.person, check.at + 1.0) is check
    assert checks.same_clip(check.person, check.at + 8.9, True) is None and checks.same_clip(other, check.at + 8.9) is None
    assert checks.same_clip(check.person, check.at + 4.0 + AFTER_SEC + 0.1) is None


# --- the process ----------------------------------------------------------------------------------------------------------

SERVER = """
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class Server(BaseHTTPRequestHandler):
    def say(self, code, what):
        data = json.dumps(what).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    seen = ""
    def do_GET(self):
        self.say(200, {"/health": {"status": "ok"}, "/props": {"media_marker": "<here>"}}[self.path])
    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["prompt"]
        if self.headers["Authorization"] != "Bearer " + os.environ["LLAMA_API_KEY"]:
            return self.say(401, {})
        text, shown = asked["prompt_string"], len(asked["multimodal_data"])
        if text.count("<here>") != shown:
            return self.say(400, {})
        Server.seen = Server.seen or text  # the pictures come first, every question starts right after them
        words = [{"token": "YES", "logprob": -0.1 * shown}, {"token": "NO", "logprob": -3.0 if text.startswith(Server.seen) else -9.0}]
        self.say(200, {"completion_probabilities": [{"top_logprobs": words if text != Server.seen else []}]})
    def log_message(self, *a):
        pass
HTTPServer(("127.0.0.1", int(sys.argv[1])), Server).serve_forever()
"""


class _Process(LocalModel):
    """The real thing, but for the program it runs."""

    broken_chip, tried, chip_here = False, (), True

    def _finds_chip(self):
        return self.chip_here

    def _command(self, port, on_chip):
        self.tried = (*self.tried, on_chip)
        return [sys.executable, "-c", "raise SystemExit(3)" if on_chip and self.broken_chip else SERVER, str(port)]


def test_the_model_runs_in_a_process_of_its_own():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        model = _Process(Path(folder), QUIET, lambda: True, Path(folder) / "log.txt")
        assert not model.running
        try:
            assert model.start() and model.running and model.start() and model.tried == (True,)
            pictures = [np.zeros((40, 30, 3), np.uint8)] * 5
            assert np.allclose(model.ask(pictures, 5.0), [3.0 - 0.5] * len(QUESTIONS)) and model.ask([], 5.0) is None
            process, model._key = model._process, "guessed"
            try:
                model.ask(pictures, 5.0)
                raise AssertionError("answered a stranger")
            except OSError:
                pass
        finally:
            model.stop()
        assert process.poll() is not None and not model.running
        real = LocalModel(Path(folder), QUIET, lambda: True)
        real._key = "secret"
        for on_chip in (True, False):
            command = real._command(1234, on_chip)
            assert "secret" not in command and command[command.index("--host") + 1] == "127.0.0.1" and "--offline" in command
            assert ("none" in command) is not on_chip


def test_without_a_working_graphics_chip_the_processor_does_it():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for broken, allowed, tried in ((True, True, (True, False)), (False, False, (False,))):
            model = _Process(Path(folder), QUIET, lambda: allowed)
            model.broken_chip = broken
            try:
                assert model.start() and model.tried == tried
                model.stop()
                assert model.start() and model.tried == (*tried, False)  # the chip is not tried again
            finally:
                model.stop()
        model = _Process(Path(folder), QUIET, lambda: True)
        try:
            assert model.start() and model.tried == (True,)
            model._process.kill()  # the driver takes it down in the middle of a clip
            model._process.wait()
            assert not model.running and model.start() and model.tried == (True, False)
        finally:
            model.stop()
        closed = _Process(Path(folder), QUIET, lambda: True)
        closed.closed = True
        assert not closed.start() and closed.tried == ()
        none = _Process(Path(folder), QUIET, lambda: True)
        none.chip_here = False  # the program would quietly use the processor, and the live networks would step aside for nothing
        try:
            assert none.start() and none.tried == (False,) and not none.on_chip
        finally:
            none.stop()


def test_the_program_says_whether_there_is_a_graphics_chip():
    assert lists_chip("Available devices:\r\n  Vulkan0: Intel(R) Graphics (3894 MiB, 3504 MiB free)\r\n")
    assert not lists_chip("Available devices:\n  (none)\n") and not lists_chip("")
    with tempfile.TemporaryDirectory() as folder:
        assert not LocalModel(Path(folder), QUIET, lambda: True)._finds_chip()  # nothing there that could be asked


def test_the_process_ends_with_the_program_however_that_ends():
    import psutil

    code = (
        "import os, test_v26_clip_ai as t; from pathlib import Path; import tempfile; "
        "m = t._Process(Path(tempfile.gettempdir()), t.QUIET, lambda: False); assert m.start(); print(m._process.pid, flush=True); os._exit(1)"
    )
    said = subprocess.run([sys.executable, "-c", code], cwd=ENGINE, capture_output=True, text=True, timeout=120).stdout
    pid = int(said.split()[-1])
    _wait(lambda: not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE)


def test_the_files_must_be_complete():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / clip_ai.FOLDER).mkdir()
        for name in (clip_ai.PROGRAM, clip_ai.MODEL, clip_ai.EYES):
            assert find_folder(root) is None
            (root / clip_ai.FOLDER / name).write_bytes(b"x")
        assert find_folder(root) == root / clip_ai.FOLDER


def test_the_installer_ships_the_model():
    script = Path(clip_ai.__file__).resolve().parent.parent / "installer" / "GhostDetection.iss"
    if not script.is_file():
        return  # only in the source tree
    listed = script.read_text(encoding="utf-8")
    assert 'ai_engine\\clip_ai.py"' in listed
    assert f'"..\\{clip_ai.FOLDER}\\*"' in listed and f'"..\\{clip_ai.FOLDER}\\*.gguf"' in listed
    assert clip_ai.MODEL.endswith(".gguf") and clip_ai.EYES.endswith(".gguf")


# --- in the engine --------------------------------------------------------------------------------------------------------


def _engine(*scores, **kw):
    checks = _checks(*scores, **kw)
    det = _detector(clip_checks=checks)
    det._keep_picture = ShopliftingDetector._keep_picture
    return det, checks, PersonTrackState(track_id=1)


def _cue(det, ago=AFTER_SEC + 0.1, trigger="visual_hit", lasting="", **kw):
    at = time.time() - ago
    held = _alert(det, at, trigger, lasting, **kw)
    held.alert.update(at=at, camera=_Ring(at))
    return held


def test_nobody_is_told_before_the_clip_has_been_watched():
    real = _enough_memory()
    try:
        for score, told in ((SURELY, "alarm"), (PERHAPS, "suspect"), (None, "suspect"), (HARDLY, "")):
            det, checks, state = _engine(score, score)
            held = _cue(det)
            picture = held.alert["frame"]
            det._examine(state, held, time.time())
            picture[:] = 255  # the next picture is analysed in the same memory
            assert not det.sent and checks.waiting and state.last_alert_time < 0.0
            _wait(lambda: det._settle_idle() or not checks.waiting)
            assert len(det.sent) == bool(told), score
            if told:
                (trigger, sent), = det.sent
                assert sent["level"] == told  # the rules and the AI agree: that always goes to the phone
                assert trigger == "visual_hit" and sent["frame"].max() == 0 and sent["at"] == held.alert["at"] and sent["check"].score == score
                assert sent["before"][-1][0] <= sent["at"] < sent["after"][0][0] and sent["after"][-1][0] <= sent["at"] + AFTER_SEC + 0.3
                assert state.last_alert_time == sent["at"] and state.alert_shown_until > time.time()
            else:
                assert state.last_alert_time < 0.0 and not det._camera_alert_times  # it does not hold back the next one
            checks.close()
    finally:
        clip_ai._memory_left = real


def test_without_the_ai_alerts_go_out_at_once():
    real = _enough_memory()
    try:
        for name in ("missing", "off", "full", "no camera", "left without paying"):
            det, checks, state = _engine(HARDLY)
            held = _cue(det, trigger="exit_without_checkout" if name == "left without paying" else "visual_hit")
            if name == "missing":
                checks.model = None
            elif name == "off":
                checks.enabled = False
            elif name == "full":
                clip_ai._memory_left = lambda: False
            elif name == "no camera":
                held.alert["camera"] = None
            det._examine(state, held, time.time())
            clip_ai._memory_left = lambda: True
            assert len(det.sent) == 1 and not checks.waiting, name
    finally:
        clip_ai._memory_left = real


def test_two_cues_of_one_movement_become_one_alert():
    real = _enough_memory()
    try:
        for weak_first in (True, False):
            det, checks, state = _engine(SURELY)
            weak, strong = dict(trigger="visual_persistent", lasting="visual_persistent"), dict(trigger=INSERT_TRIGGER, moment=True)
            first, second = (weak, strong) if weak_first else (strong, weak)
            det._examine(state, _cue(det, 2.0, **first), time.time())
            det._examine(state, _cue(det, 1.0, **second), time.time())
            assert len(checks.waiting) == 1 and checks.waiting[0].held.trigger == INSERT_TRIGGER and checks.waiting[0].held.moment
            det._examine(PersonTrackState(track_id=2), _cue(det, 1.0), time.time())
            assert len(checks.waiting) == 2  # somebody else
            for ago, trigger, moment, waiting in ((-4.0, "bag_rule", False, 3), (-8.0, "multimodal", False, 3), (-9.0, INSERT_TRIGGER, True, 4)):
                det._examine(state, _cue(det, ago, trigger, moment=moment), time.time())
                assert len(checks.waiting) == waiting and not det.sent, trigger
            checks.close()
    finally:
        clip_ai._memory_left = real


def test_weak_notes_are_not_repeated():
    real = _enough_memory()
    try:
        det, checks, state = _engine(SURELY, SURELY)
        for ago in (AFTER_SEC + 9.0, AFTER_SEC + 0.1):
            det._examine(state, _cue(det, ago, "visual_persistent", "visual_persistent"), time.time())
        assert len(checks.waiting) == 2
        _wait(lambda: det._settle_idle() or not checks.waiting)
        assert len(det.sent) == 1 and state.last_alert_time < 0.0
        checks.close()
    finally:
        clip_ai._memory_left = real


def _doubt(det, ago=AFTER_SEC + 0.1, **kw):
    return _cue(det, ago, DOUBT_TRIGGER, DOUBT_TRIGGER, **kw)


def test_a_doubt_is_told_only_when_the_ai_is_sure():
    real = _enough_memory()
    try:
        for score, said, told in (
            (SURELY, "", 1), (SURELY, "held", 1), (PERHAPS, "", 0), (HARDLY, "", 0), (None, "", 0), (OSError("down"), "", 0),
            (SURELY, "own", 0), (SURELY, "empty", 1),  # whose it is, the AI cannot know; that there is something, it can
        ):
            det, checks, state = _engine(score, SURELY)
            state.hands = types.SimpleNamespace(known_until=lambda now: now, say=lambda now, said=said: said)
            held = _doubt(det)
            picture = held.alert["frame"]
            det._wonder(state, held)
            picture[:] = 255  # the next picture is analysed in the same memory
            _wait(lambda: det._settle_idle() or not checks.waiting)
            assert len(det.sent) == told and len(checks.model.shown) == 1, (score, said)  # nobody waits for it: one look is enough
            if told:
                (trigger, sent), = det.sent
                assert (trigger, sent["level"]) == (DOUBT_TRIGGER, "alarm") and sent["frame"].max() == 0 and sent["check"].score == score
            else:
                assert not det._camera_alert_times and state.persistent.last_fired < 0.0  # it does not hold back an alert
            checks.close()
    finally:
        clip_ai._memory_left = real


def test_hands_that_seemed_empty_get_a_second_opinion():
    real = _enough_memory()
    try:
        own = [(1.5, E, AWAY), (0.8, X, BODY), (1.5, H, BODY), (2.0, X, BODY)]
        for way, score, asked, told in (([(6.0, E, BODY)], SURELY, 1, 1), ([(6.0, E, BODY)], PERHAPS, 1, 0), (own, SURELY, 0, 0)):
            det, checks, _ = _engine(score)
            state, held, at = _somebody(way, 5.0), _alert(det, 5.0), time.time() - AFTER_SEC - 0.1
            det.camera = _Ring(at)
            held.alert.update(at=at, camera=det.camera)
            det._hold_alert(state, held)
            det._settle_waiting(5.0, "cam")
            assert not det.sent and not det._waiting and len(checks.waiting) == asked and state.last_look.lost is None
            if asked:
                assert checks.waiting[0].sure_only and len(checks.waiting[0].before) == len(det.camera.snapshot_ring_buffer_before(at, float(det.config.clip_pre_seconds)))
                _wait(lambda: det._settle_idle() or not checks.waiting)
            assert [(t, a["level"]) for t, a in det.sent] == [("visual_hit", "alarm")] * told
            checks.close()
    finally:
        clip_ai._memory_left = real


def test_alerts_come_before_doubts():
    real = _enough_memory()
    try:
        now = time.time()
        det, checks, state = _engine(SURELY)
        assert checks.spare(now)
        for name, change in (
            ("busy", lambda c: c.waiting.append(_check(ago=0.0))), ("just had one", lambda c: setattr(c, "_last_doubt", now - 0.5 * DOUBT_GAP_SEC)),
            ("only the processor", lambda c: setattr(c.model, "fast", False)), ("memory full", lambda c: setattr(c, "_room_seen", (now, False))),
            ("switched off", lambda c: setattr(c, "enabled", False)), ("not installed", lambda c: setattr(c, "model", None)),
        ):
            other = _engine()[1]
            change(other)
            assert not other.spare(now), name
        det._wonder(state, _doubt(det, 4.6))
        assert not checks.spare(now) and checks.waiting[0].sure_only and checks.same_clip(state, now) is None
        det._examine(state, _cue(det, 4.0, "visual_persistent", "visual_persistent"), now)  # the rules are sure now as well
        (check,) = checks.waiting  # with the clip around the moment of the alert
        assert check.held.trigger == "visual_persistent" and not check.sure_only and abs(now - 4.0 - check.at) < 0.4
        doubts = [
            Check(person, _doubt(det, ago), _Ring(now), now - ago, [], sure_only=True)
            for person, ago in ((state, AFTER_SEC), (PersonTrackState(track_id=2), 2.0))
        ]
        doubts[0].after = []  # its clip is complete, the AI may be watching it already; the other one is about somebody else
        checks.waiting.extend(doubts)
        det._examine(state, _cue(det, 0.0, moment=True), now)
        assert checks.waiting[:3] == [check, *doubts] and len(checks.waiting) == 4
        check.verdict = checks.waiting[3].verdict = OPEN
        det._settle_checks()
        told = [t for t, _ in det.sent]
        assert told[0] == "visual_persistent" and DOUBT_TRIGGER not in told and checks.waiting == doubts
        assert checks.close() == []  # the program ends: that is no reason to tell somebody after all

        checks, order, rounds = _checks(), [], []
        checks._look = lambda check: (order.append(check), setattr(check, "verdict", OPEN))
        turn = checks._next
        checks._next = lambda: (rounds.append(1), turn())[1]
        doubt, first, second, recorded = _check(), _check(), _check(), _check(ago=0.0)
        doubt.sure_only = True
        checks._todo.extend((doubt, first, second))
        assert checks.add(recorded)  # starts the thread
        _wait(lambda: len(order) == 2)
        time.sleep(0.3)
        assert order == [first, second] and len(rounds) < 12  # it waits for the alert, and not by going round and round
        recorded.verdict = OPEN
        with checks._change:
            checks._change.notify_all()
        _wait(lambda: len(order) == 3)
        assert order[2] is doubt
        checks.close()

        det, checks, state = _engine(PERHAPS)
        det._wonder(state, _doubt(det))
        _wait(lambda: det._settle_idle() or not checks.waiting)
        assert not det.sent and checks.spare(now + 2 * DOUBT_GAP_SEC) and not checks.spare(now + 0.5 * DOUBT_GAP_SEC)
        checks.close()
    finally:
        clip_ai._memory_left = real


def test_the_staff_reads_that_the_clip_was_checked():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        det = ShopliftingDetector(DetectorConfig(alerts_dir=str(Path(folder) / "alerts")))
        jobs = []
        det.clip_queue.submit = lambda **job: jobs.append(job)
        try:
            for score, told in ((SURELY, True), (PERHAPS, False)):
                check = _check()
                check.after, check.score, check.verdict = check.camera.snapshot_ring_buffer_after(check.at)[:50], score, verdict(score)
                event = det._emit_alert(
                    np.zeros((120, 160, 3), np.uint8), (20, 10, 60, 100), 0.8, "Urun bedene alindi.", 1, camera=check.camera, at=check.at,
                    before=check.before, after=check.after, check=check,
                )
                assert event["reason"] == "Urun bedene alindi." + (readable(CONFIRMED_NOTE) if told else "")
                (line,) = [e for e in event["signal_timeline"] if e["key"] == "clip_ai"]
                assert abs(line["score"] - 100.0 / (1.0 + np.exp(-score))) < 0.1
                since = [ts for ts, _ in jobs[-1]["get_post_frames"](check.at)]
                assert since == sorted(set(since)) and len(since) == 79 and jobs[-1]["pre_frames"] is check.before
                assert jobs[-1]["quick_post_seconds"] == jobs[-1]["post_seconds"]  # the phone gets the whole clip as well
        finally:
            det.clip_queue.stop()
            det._io_worker.stop(timeout=2.0)
            det.event_bus.close()
    assert not [e for e in build_signal_timeline(0.8, "x") if e["key"] == "clip_ai"]
    script = (ENGINE / "web_ui" / "app.js").read_text(encoding="utf-8")
    known = "klibi izledi ve do[gğ]rulad[iı]"  # also what older versions have written
    assert f"/{known}/" in script and re.search(known, CONFIRMED_NOTE) and re.search(known, readable(CONFIRMED_NOTE))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name, flush=True)
