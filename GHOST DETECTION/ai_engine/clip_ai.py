"""An AI on this computer watches the ten seconds around an alert before anybody is told.

The rules and the small video models see a hand go to a pocket; they do not understand the scene. A ready-made
vision-language model does, to a degree: it is shown pictures from five seconds before to five seconds after the moment
and asked whether something disappears into a pocket, a bag or under the clothes, in several ways, because the answer to a
single question depends too much on its wording. All answers together decide:

- surely not, and the same at a second look (other moments, more of the surroundings): nobody is told,
- surely: the alert becomes an alarm that says that the clip was checked,
- in between, or no answer in time: the alert goes out as it would have without the AI.

When it has nothing else to do it also watches what the rules noticed but would not report (`Check.sure_only`): the hands
seemed to be empty, or none was seen at a pocket or bag. Then only the second outcome tells somebody.

The model runs in a process of its own (`llama-server` of llama.cpp) that only this program can talk to: no picture leaves
the computer, and there is no fee and no limit. The process starts with the first alert and ends when no more have come for
a while, because the model takes more than two gigabytes of memory.
"""

from __future__ import annotations

import base64
import ctypes
import json
import math
import os
import secrets
import socket
import subprocess
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

Picture = Tuple[float, np.ndarray]  # clock time, picture
Box = Tuple[float, float, float, float]  # left, top, right, bottom as shares of the picture

FOLDER = "clip_ai"  # next to `ai_engine`
PROGRAM, MODEL, EYES = "llama-server.exe", "model.gguf", "mmproj.gguf"

SCENE = "These frames are in time order and cover 10 seconds of a security camera video. Look at the hands in every frame. "
QUESTIONS = (  # every "yes" speaks for hiding
    "Is there an object in a hand that later disappears into a pocket, a bag or under clothing?",
    "Does a person hide an object in a pocket, in a bag or under clothing?",
    "Is there an object that is visible in a hand at first and is gone at the end?",
    "Is a hand holding an object in at least one frame?",
)
ONE_WORD = " Answer with exactly one word: YES or NO."
OPENING, CLOSING = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"  # the model's chat format
AT_MOST = 8.0  # no single answer outweighs all others
PICTURES = 8  # evenly spread over the clip
PICTURE_SIDE = 448  # the model brings every picture to as many pixels as a square of this side has: more would be lost
# How much more likely "yes" is than "no", as a natural logarithm (mean of all answers). The model says "yes" easily: "no" more
# often than "yes" is therefore a clear sign, and only a very sure "yes" confirms anything.
HARMLESS_BELOW = 0.0
CONFIRMED_FROM = 4.5

BEFORE_SEC = AFTER_SEC = 5.0
SAME_CLIP_SEC = 3.0  # a further cue this soon after the alert is shown well enough by the same clip
WAIT_SEC = 60.0  # an alert is not held back for longer, whatever the AI does ...
SECOND_LOOK_SEC = 45.0  # ... but for one that looked harmless and is watched once more
START_SEC = 60.0
IDLE_SEC = 300.0  # no alert for so long: the memory is needed for other things
ROOMY_GB = 12.0  # ... except on a computer with this much
FREE_MEMORY_MB = 1000  # it takes about 1900, but Windows then moves out what other programs have not used for a while
MAX_WAITING = 4
MANY_OF_ONE = 2  # so many clips of one person wait: further ones only for what these do not show
DOUBT_GAP_SEC = 60.0  # what nobody would be told without the AI is watched this often at most: it must not run all day
MAX_FAILURES, REST_SEC = 3, 600.0

HARMLESS, CONFIRMED, OPEN = "harmless", "confirmed", "open"


def find_folder(near: Optional[Path] = None) -> Optional[Path]:
    """Where the program and the model are; None when they have not been installed."""
    root = near or Path(__file__).resolve().parent.parent
    folder = root / FOLDER
    return folder if all((folder / name).is_file() for name in (PROGRAM, MODEL, EYES)) else None


def verdict(score: Optional[float]) -> str:
    if score is None:
        return OPEN
    return HARMLESS if score < HARMLESS_BELOW else CONFIRMED if score >= CONFIRMED_FROM else OPEN


def around(boxes: Sequence[Box]) -> Optional[Box]:
    """The part of the picture somebody was in during the clip; None: all of it."""
    if not boxes:
        return None
    left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
    right, bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
    w, h = right - left, bottom - top
    return _part(left - 0.12 * w, top - 0.08 * h, right + 0.12 * w, bottom + 0.08 * h)


def wider(box: Optional[Box]) -> Optional[Box]:
    """Twice as wide and high: with whoever is next to somebody. The small video models, too, have seen that much."""
    if box is None:
        return None
    left, top, right, bottom = box
    w, h = (right - left) / 2, (bottom - top) / 2
    return _part(left - w, top - h, right + w, bottom + h)


def _part(left: float, top: float, right: float, bottom: float) -> Optional[Box]:
    left, top, right, bottom = max(0.0, left), max(0.0, top), min(1.0, right), min(1.0, bottom)
    return (left, top, right, bottom) if right > left and bottom > top and (right - left) * (bottom - top) <= 0.7 else None


def choose(
    clip: Sequence[Picture], box: Optional[Box] = None, count: int = PICTURES, side: int = PICTURE_SIDE, between: bool = False,
) -> List[np.ndarray]:
    """The pictures the model is shown. `between`: those of the moments in between, for a second look."""
    if not clip:
        return []
    last, count = len(clip) - 1, min(count, len(clip))
    moments = [(i + 0.5) * last / count for i in range(count)] if between else np.linspace(0, last, count)
    shown = []
    for _, picture in (clip[i] for i in sorted({int(round(m)) for m in moments})):
        h, w = picture.shape[:2]
        if box is not None:
            picture = picture[int(box[1] * h):max(int(box[1] * h) + 8, math.ceil(box[3] * h)), int(box[0] * w):max(int(box[0] * w) + 8, math.ceil(box[2] * w))]
        h, w = picture.shape[:2]
        scale = side / math.sqrt(h * w)
        shown.append(cv2.resize(picture, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1 else picture)
    return shown


def weigh(answers: Optional[Sequence[float]]) -> Optional[float]:
    """All answers together: how much speaks for hiding."""
    if not answers:
        return None
    return sum(max(-AT_MOST, min(AT_MOST, sure)) for sure in answers) / len(answers)


def yes_or_no(first_words: Sequence[Dict[str, Any]]) -> Optional[float]:
    """From the probabilities of the model's first word; None when it wanted to say something else."""
    yes = no = 0.0
    for word in first_words:
        text = str(word.get("token", "")).strip().strip("\"'*.`").upper()
        if text in ("YES", "Y"):
            yes += math.exp(float(word["logprob"]))
        elif text in ("NO", "N"):
            no += math.exp(float(word["logprob"]))
    if yes + no < 0.3:
        return None
    return math.log(max(yes, 1e-9)) - math.log(max(no, 1e-9))


def lists_chip(said: str) -> bool:
    """From the program's own list of devices."""
    return any(line.strip().startswith("Vulkan") for line in said.splitlines())


def _end_with_us(process: subprocess.Popen) -> Any:
    """Windows ends the process together with ours, however ours ends. Returns what has to be kept until then."""
    if os.name != "nt":
        return None

    class Limits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32), ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32), ("IoInfo", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    kernel.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    kernel.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        return None
    limits = Limits(LimitFlags=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    kept = kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
    if not kept or not kernel.AssignProcessToJobObject(job, int(process._handle)):  # type: ignore[attr-defined]
        kernel.CloseHandle(job)
        return None
    return job


def _close_job(job: Any) -> None:
    if job:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.CloseHandle(job)


class LocalModel:
    """The model's process. It answers one question at a time."""

    def __init__(self, folder: Path, logger: Any, chip: Callable[[], bool], log_file: Optional[Path] = None) -> None:
        self._folder, self._logger, self._log_file = Path(folder), logger, log_file
        self._chip, self._on_chip, self._chip_fails = chip, False, False  # may the graphics chip be used?
        self.closed = False
        self._process: Optional[subprocess.Popen] = None
        self._job: Any = None
        self._url = self._key = self._mark = ""
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # this computer: never through a proxy

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @property
    def on_chip(self) -> bool:
        return self.running and self._on_chip

    @property
    def fast(self) -> bool:
        """With a graphics chip. The processor needs a minute for a clip, and the cameras need the processor."""
        return self._on_chip if self.running else self._chip() and not self._chip_fails

    def start(self) -> bool:
        """True once it can be asked: with the graphics chip if there is one, else on the processor."""
        if self.running:
            return True
        self.stop()
        chip = self._chip() and not self._chip_fails and not self.closed
        if chip and not self._finds_chip():
            chip, self._chip_fails = False, True
            self._logger.info("Klibi izleyen yapay zeka ekran karti bulamadi, islemciyle calisacak")
        for on_chip in (True, False) if chip else (False,):
            if self.closed:
                break
            t0 = time.time()
            try:
                self._launch(on_chip)
                ready = self._comes_up(t0 + START_SEC)
            except OSError as exc:
                self._logger.warning("Klibi izleyen yapay zeka baslatilamadi: %s", exc)
                ready = False
            if ready:
                self._chip_fails = self._chip_fails or (chip and not on_chip)
                self._logger.info("Klibi izleyen yapay zeka hazir (%s, %.0f sn)", "ekran karti" if on_chip else "islemci", time.time() - t0)
                return True
            self.stop()
        return False

    def stop(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.poll() is not None:  # it broke down: the driver of the graphics chip may do that
            self._logger.warning("Klibi izleyen yapay zeka kendiliginden kapandi (kod %s, %s)", process.returncode, "ekran karti" if self._on_chip else "islemci")
            self._chip_fails = self._chip_fails or self._on_chip
        elif process is not None:
            process.kill()  # it has nothing to save
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        job, self._job = self._job, None
        _close_job(job)

    def ask(self, pictures: Sequence[np.ndarray], limit: float) -> Optional[List[float]]:
        """How sure the "yes" to each of the `QUESTIONS` is (`yes_or_no`); None without usable answers.

        Nearly all the time goes into reading the pictures. The process remembers how it was right after them and returns
        there for every question: a question more costs half a second and does not know the others.
        """
        until, shown = time.time() + limit, []
        for picture in pictures:
            ok, data = cv2.imencode(".jpg", picture, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ok:
                shown.append(base64.b64encode(data.tobytes()).decode("ascii"))
        if not shown:
            return None
        start = OPENING + self._mark * len(shown) + SCENE
        self._next_word(start, shown, until)
        answers = [yes_or_no(self._next_word(start + question + ONE_WORD + CLOSING, shown, until)) for question in QUESTIONS]
        return None if None in answers else answers

    def _next_word(self, text: str, pictures: List[str], until: float) -> List[Dict[str, Any]]:
        found = self._call("/completion", {
            "prompt": {"prompt_string": text, "multimodal_data": pictures},
            "n_predict": 1, "temperature": 0, "n_probs": 20, "cache_prompt": True,
        }, until - time.time())
        return (found.get("completion_probabilities") or [{}])[0].get("top_logprobs", [])

    def _call(self, path: str, body: Optional[Dict[str, Any]], limit: float) -> Dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self._url + path, data=data, headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"}
        )
        with self._opener.open(request, timeout=max(1.0, limit)) as answer:
            return json.loads(answer.read().decode("utf-8"))

    def _finds_chip(self) -> bool:
        """Without one the program would quietly use the processor."""
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            return lists_chip(subprocess.run(
                [str(self._folder / PROGRAM), "--list-devices"], cwd=str(self._folder), stdin=subprocess.DEVNULL, capture_output=True,
                text=True, errors="replace", timeout=20.0, creationflags=flags,
            ).stdout)
        except (OSError, subprocess.SubprocessError):
            return False

    def _launch(self, on_chip: bool) -> None:
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        self._url, self._key, self._on_chip = f"http://127.0.0.1:{port}", secrets.token_hex(24), on_chip
        flags = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else 0
        log = open(self._log_file, "wb") if self._log_file is not None else subprocess.DEVNULL
        try:
            self._process = subprocess.Popen(
                self._command(port, on_chip), cwd=str(self._folder), stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=flags,
                env={**os.environ, "LLAMA_API_KEY": self._key},  # not on the command line, which everybody here can read
            )
        finally:
            if self._log_file is not None:
                log.close()
        self._job = _end_with_us(self._process)

    def _command(self, port: int, on_chip: bool) -> List[str]:
        command = [
            str(self._folder / PROGRAM), "-m", str(self._folder / MODEL), "-mm", str(self._folder / EYES),
            "--host", "127.0.0.1", "--port", str(port), "--offline", "--no-ui", "--reasoning", "off",
            "-np", "1", "-c", "2048", "-b", "512", "-ub", "256", "--cache-ram", "0",
            "--ctx-checkpoints", "4", "--checkpoint-min-step", "0",  # what makes it possible to return to the pictures (`ask`)
            "--prio", "-1", "--poll", "0", "-t", str(max(2, min(6, (os.cpu_count() or 4) // 2))),
        ]
        return command + (["-ngl", "99"] if on_chip else ["--device", "none", "-ngl", "0", "--no-mmproj-offload"])

    def _comes_up(self, until: float) -> bool:
        while time.time() < until and self.running and not self.closed:
            try:
                if self._call("/health", None, 2.0).get("status") == "ok":
                    self._mark = str(self._call("/props", None, 5.0)["media_marker"])  # stands for a picture; new every time
                    return True
            except (OSError, ValueError, KeyError):
                pass  # still reading the model
            time.sleep(0.4)
        return False


@dataclass(eq=False)
class Check:
    """An alert that waits until the AI has watched its clip."""

    person: Any
    held: Any  # the alert (`last_look.Held`)
    camera: Any  # keeps the pictures of the last seconds
    at: float  # clock time of the alert; `person.path` has the same clock
    before: List[Picture]
    after: Optional[List[Picture]] = None  # once the clip is complete
    box: Optional[Box] = None  # where the person was meanwhile
    verdict: str = ""
    score: Optional[float] = None  # without a verdict: it looked harmless and waits for the second look
    wait: float = WAIT_SEC
    sure_only: bool = False  # the rules would not tell anybody: it takes an AI that is sure
    hands: Optional[str] = None  # ... and what the hands held (`hand_state.Hands.say`)
    kept: List[Picture] = field(default_factory=list)  # since the alert, if it waited for the cloud AI before: the camera forgets


class ClipChecks:
    """The alerts whose clips are recorded, wait for the AI, or are being watched. A thread of its own asks the model."""

    def __init__(
        self, logger: Any, folder: Optional[Path] = None, chip: Callable[[], bool] = lambda: False, log_file: Optional[Path] = None,
        lend_chip: Callable[[bool], None] = lambda yes: None,
    ) -> None:
        self.enabled = True
        self.model = LocalModel(folder, logger, chip, log_file) if folder is not None else None
        self.waiting: List[Check] = []
        self._logger, self._lend_chip = logger, lend_chip
        self._change = threading.Condition()
        self._todo: Deque[Check] = deque()
        self._thread: Optional[threading.Thread] = None
        self._closing = False
        self._failures, self._rests_until, self._last_use = 0, 0.0, 0.0
        self._room_seen = (0.0, True)  # when the memory was looked at, and whether it was enough
        self._last_doubt = float("-inf")

    @property
    def state(self) -> str:
        """For the panel: missing, off, resting (out of order), watching, short (of memory) or ready."""
        if self.model is None:
            return "missing"
        if not self.enabled:
            return "off"
        if time.time() < self._rests_until:
            return "resting"
        return "watching" if self.waiting else "ready" if self.model.running or self._room() else "short"

    @property
    def open(self) -> bool:
        return self.state in ("ready", "short", "watching") and sum(not c.sure_only for c in self.waiting) < MAX_WAITING

    def _room(self) -> bool:
        """`_memory_left`, but the state is wanted many times a second."""
        now = time.time()
        if not 0.0 <= now - self._room_seen[0] < 5.0:
            self._room_seen = (now, _memory_left())
        return self._room_seen[1]

    def spare(self, now: float) -> bool:
        """Is there time for a clip that is no alert?"""
        return bool(
            self.open and not self.waiting and not 0.0 <= now - self._last_doubt < DOUBT_GAP_SEC
            and self.model.fast and (self.model.running or self._room())
        )

    def add(self, check: Check) -> bool:
        """False: the AI cannot take this alert, it goes out right away."""
        if not self.open:
            return False
        if not self.model.running and not _memory_left():
            self._logger.info("Klibi izleyen yapay zeka icin bellek yetmiyor, uyari beklemeden gidiyor")
            return False
        if not check.sure_only:  # its own clip shows better what was doubtful about this person a moment ago
            self.waiting = [c for c in self.waiting if not (c.sure_only and c.after is None and c.person is check.person)]
        self.waiting.append(check)
        with self._change:
            if self._thread is None or not self._thread.is_alive():
                self._closing = self.model.closed = False
                self._thread = threading.Thread(target=self._watch, name="ghost-clip-ai", daemon=True)
                self._thread.start()
            self._change.notify_all()  # the model can be read from the disk while the clip is still going on
        return True

    def same_clip(self, person: Any, at: float, moment: bool = False) -> Optional[Check]:
        """The check whose clip shows this moment of this person as well. What is seen only towards the end of it gets a clip
        of its own, unless some of them wait already; `moment` (a hand went into the pocket right then) always does."""
        own = [c for c in self.waiting if c.person is person and not c.sure_only]
        late = AFTER_SEC if len(own) >= MANY_OF_ONE and not moment else SAME_CLIP_SEC
        return next((c for c in reversed(own) if 0.0 <= at - c.at <= late), None)

    def step(self, now: float) -> List[Check]:
        """To be called all the time. Hands over the clips that are complete and returns the alerts that need not wait
        any longer, oldest first."""
        done = []
        for check in list(self.waiting):
            if check.after is None and now - check.at >= AFTER_SEC:
                later = check.camera.snapshot_ring_buffer_after(check.kept[-1][0] if check.kept else check.at)
                check.after = [p for p in [*check.kept, *later] if p[0] <= check.at + AFTER_SEC + 0.2]
                check.box = around([box for ts, box in list(check.person.path) if -BEFORE_SEC <= ts - check.at <= AFTER_SEC])
                with self._change:
                    self._todo.append(check)
                    self._change.notify_all()
            if check.verdict or not 0.0 <= now - check.at <= check.wait:
                check.verdict = check.verdict or OPEN
                self.waiting.remove(check)
                with self._change:
                    if check in self._todo:
                        self._todo.remove(check)
                done.append(check)
        return done

    def close(self) -> List[Check]:
        """The program stops watching. Returns the alerts that are still open."""
        left, self.waiting = [check for check in self.waiting if not check.sure_only], []
        with self._change:
            self._closing = True
            self._todo.clear()
            self._change.notify_all()
        if self.model is not None:
            self.model.closed = True
            self.model.stop()  # also ends a question that is being answered
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=3.0)
        return left

    def _watch(self) -> None:
        while True:
            with self._change:
                if self._next() is None and not self._closing and not self._soon():
                    self._change.wait(timeout=5.0)
                if self._closing:
                    break
                check = self._next()
                if check is not None:
                    self._todo.remove(check)
            if check is not None or self._soon():
                self._ask(check)
            elif self.model.running and not self.waiting and time.time() - self._last_use > IDLE_SEC and not _roomy():
                self._logger.info("Klibi izleyen yapay zeka bellekten cikarildi (bir suredir uyari yok)")
                self.model.stop()
        self.model.stop()

    def _next(self) -> Optional[Check]:
        """The oldest clip. One that is no alert has to wait as long as there is an alert, also while that is being recorded."""
        alerts = any(not (c.sure_only or c.verdict) for c in list(self.waiting))
        return next((c for c in self._todo if not (alerts and c.sure_only)), None)

    def _soon(self) -> bool:
        """The model will be needed in a moment and is not there yet."""
        return not self.model.running and any(not check.verdict for check in list(self.waiting))

    def _ask(self, check: Optional[Check]) -> None:
        """Without a check: only get the model ready, while the clip is still being recorded."""
        try:
            if time.time() < self._rests_until or not self.model.start():
                raise OSError("yapay zeka acilamadi")
            if check is not None:
                self._look(check)
                self._failures = 0
        except Exception as exc:  # whatever happens here, the alert goes out
            if self._closing:
                return
            self._logger.warning("Yapay zeka klibi izleyemedi: %s: %s", type(exc).__name__, exc)
            self._failures += 1
            self.model.stop()
            if self._failures >= MAX_FAILURES:
                self._rests_until, self._failures = time.time() + REST_SEC, 0
            for waits in [check] if check is not None else list(self.waiting):
                waits.verdict = OPEN
        self._last_use = time.time()

    def _look(self, check: Check) -> None:
        """One look at a clip. Whoever seems harmless gets another one, once all others that wait have had their first: the alert
        may mean the person next to them, and an item may have been in sight only between two pictures. So this time it is
        more of the surroundings, at the moments in between."""
        t0, first = time.time(), check.score
        left = check.at + check.wait - t0
        if check.verdict or left <= 1.0:  # its alert has gone out already, or does so now
            check.verdict = check.verdict or OPEN
            return
        if check.sure_only:
            self._last_doubt = check.at
        clip = [p for p in check.before if p[0] >= check.at - BEFORE_SEC] + (check.after or [])
        pictures = choose(clip, check.box) if first is None else choose(clip, wider(check.box), between=True)
        self._lend_chip(self.model.on_chip)  # nobody else has to wait for it meanwhile
        try:
            answers = self.model.ask(pictures, left)
        finally:
            self._lend_chip(False)
        score = weigh(answers)
        if first is not None and score is not None:
            score = (first + score) / 2  # a faint "yes" does not outweigh a clear "no"
        found = verdict(score)
        self._logger.info(
            "Yapay zeka klibi izledi%s: %s (puan %s; yanitlar %s; %.1f sn)", "" if first is None else " (ikinci bakis)", found,
            "-" if score is None else f"{score:.2f}", " ".join(f"{a:.1f}" for a in answers or ()) or "-", time.time() - t0,
        )
        if first is not None:
            check.score = first if score is None else score
            check.verdict = found if found == HARMLESS else OPEN  # two looks that disagree confirm nothing
        elif found == HARMLESS and not check.sure_only:
            check.score, check.wait = score, WAIT_SEC + SECOND_LOOK_SEC
            with self._change:
                self._todo.append(check)
        else:
            check.score, check.verdict = score, found


def _memory_left() -> bool:
    try:
        import psutil

        return psutil.virtual_memory().available >= FREE_MEMORY_MB * 2**20
    except (ImportError, OSError):
        return True


def _roomy() -> bool:
    try:
        import psutil

        return psutil.virtual_memory().total >= ROOMY_GB * 2**30
    except (ImportError, OSError):
        return False
