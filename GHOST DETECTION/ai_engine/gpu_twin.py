"""Lets the built-in Intel graphics chip answer for the YOLO networks while that is faster.

The processor version of a network always exists and answers first. A second version for the graphics chip is built in the
background. Once it has given the processor's answers for three live pictures, the faster of the two does the work. Both are
timed all along: when a game or a film keeps the chip busy, the processor takes over again. The answers stay under
comparison as well. While the AI that watches the clips (`clip_ai.py`) reads pictures on the chip, it is lent to it: a
network that asked for it then would wait for up to two seconds.

Full precision (f32) on purpose: half precision is 15% faster, but it moved scores by up to 0.36 and would change alerts.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from collections import deque
from pathlib import Path
from statistics import median
from typing import Any, Callable, Deque, Dict, List, Optional

import numpy as np

# Before the first `import openvino`: otherwise it reports every start of the program to its maker by way of Google Analytics.
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

CHIP_SETTINGS = {
    "PERFORMANCE_HINT": "LATENCY",
    "INFERENCE_PRECISION_HINT": "f32",
    "GPU_QUEUE_PRIORITY": "LOW",  # what the person at the PC looks at goes first
    "GPU_QUEUE_THROTTLE": "LOW",  # sleep while waiting: the default keeps a whole processor core busy
    "COMPILATION_NUM_THREADS": "2",
}
CALL_LIMIT_MS = 3000  # a call that takes longer does not come back
EQUAL_PICTURES = 3
PROBE_EVERY = 64  # one call in so many goes to the other side: is it faster by now, does it still say the same?
FREE_MEMORY_MB = 250  # the three networks take 320 MB, but the processor's versions rest then and can be moved out
MAX_SUDDEN_ENDS = 4  # within a day


def same_answers(a: List[np.ndarray], b: List[np.ndarray]) -> bool:
    """Equal up to rounding (about 1 pixel in 500, 0.02 in scores)."""
    near = {"rtol": 0.002, "atol": 0.02}
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x.shape != y.shape or not np.isfinite(y).all():
            return False
        if x.ndim == 3 and x.shape[1] > x.shape[2]:
            # One row per find, best first; finds with the same score may have swapped places.
            top, all_rows = x[0, :20], y[0, :40]
            if not np.isclose(all_rows[None, :, :], top[:, None, :], **near).all(axis=2).any(axis=1).all():
                return False
        elif not np.allclose(y, x, **near):
            return False
    return True


class Twin:
    """The graphics chip's version of one network."""

    def __init__(self, chip: "Graphics", label: str, read_model: Callable[[Any], Any], cache_dir: str) -> None:
        self.label = label
        self.state = "building"  # -> comparing -> ready, or refused
        self.chosen = False
        self._chip = chip
        self._read_model = read_model
        self._cache_dir = cache_dir
        self._req: Any = None
        self._outputs = 0
        self._lock = threading.Lock()
        self._chip_ms: Deque[float] = deque(maxlen=7)
        self._processor_ms: Deque[float] = deque(maxlen=7)
        self._calls = 0
        self._equal = 0
        self._comparing = False
        self._told = 0.0

    def build(self) -> None:
        import psutil

        core = self._chip.open()
        if core is None:
            return
        if psutil.virtual_memory().available < FREE_MEMORY_MB * 2**20:
            self._chip.do(self.build, after_sec=15.0)
            return
        t0 = time.time()
        settings = {**CHIP_SETTINGS, **({"CACHE_DIR": self._cache_dir} if self._cache_dir else {})}
        compiled = core.compile_model(self._read_model(core), "GPU", settings)
        self._outputs = len(compiled.outputs)
        self._req = compiled.create_infer_request()
        self.state = "comparing"
        self._chip.log("Ekran karti surumu hazir: %s (%.1f sn)", self.label, time.time() - t0)

    def answer(self, blob: np.ndarray) -> Optional[List[np.ndarray]]:
        """The graphics chip's answer; None when the processor should do this picture."""
        self._calls += 1
        if not self.chosen or self._chip.lent or self._calls % PROBE_EVERY == 0:
            return None
        try:
            return self._run(blob)
        except Exception as exc:  # any driver trouble: the processor goes on
            self._chip.give_up(f"{self.label}: {exc}", fault=True)
            return None

    def processor_did(self, blob: np.ndarray, outs: List[np.ndarray], ms: float) -> None:
        self._processor_ms.append(ms)
        due = self.state == "comparing" or (self.state == "ready" and self._calls % PROBE_EVERY == 0)
        if due and not self._comparing and not self._chip.lent:
            self._comparing = True
            self._chip.do(lambda: self._compare(blob, outs))
        self._choose()

    def _run(self, blob: np.ndarray, timed: bool = True) -> List[np.ndarray]:
        with self._lock:
            t0 = time.perf_counter()
            self._req.start_async({0: blob}, share_inputs=True)
            if not self._req.wait_for(CALL_LIMIT_MS):
                self._chip.never_back.append((self._req, blob))  # letting go of it could hang as well
                raise TimeoutError(f"{CALL_LIMIT_MS} ms icinde yanit yok")
            outs = [np.array(self._req.get_output_tensor(i).data) for i in range(self._outputs)]
            if timed:
                self._chip_ms.append((time.perf_counter() - t0) * 1000.0)
        self._choose()
        return outs

    def _compare(self, blob: np.ndarray, expected: List[np.ndarray]) -> None:
        self._run(blob, timed=False)  # the first call after a pause takes longer
        if same_answers(expected, self._run(blob)):
            self._equal += 1
            if self._equal >= EQUAL_PICTURES:
                self.state = "ready"
            for _ in range(2):  # a game has ended: notice it soon
                self._run(blob)
        else:
            self.state, self.chosen = "refused", False
            self._chip.log("Ekran karti baska sonuc verdi, kullanilmayacak: %s", self.label)
        self._comparing = False

    def _choose(self) -> None:
        if self.state != "ready" or len(self._chip_ms) < 3 or len(self._processor_ms) < 3:
            return
        chip, processor = median(self._chip_ms), median(self._processor_ms)
        better = self._chip.always or chip < processor * (1.1 if self.chosen else 0.9)
        if better != self.chosen:
            self.chosen = better
            if time.time() - self._told > 60.0:
                self._told = time.time()
                self._chip.log("%s: %s calisiyor (ekran karti %.0f ms, islemci %.0f ms)",
                               self.label, "ekran kartinda" if better else "islemcide", chip, processor)


class Graphics:
    """The graphics chip of this PC, shared by all networks. Nothing of it is loaded before `allow(True)`."""

    def __init__(self) -> None:
        self.on = self._wanted = False
        self.none_here = False  # nothing OpenVINO could use: it knows only Intel's
        self.always = False  # measuring tools: use it even when it is slower
        self.lent = False  # to the AI that watches the clips
        self.name = ""
        self.problem = ""
        self.never_back: List[Any] = []
        self._twins: Dict[Any, Twin] = {}
        self._lock = threading.Lock()
        self._jobs: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._core: Any = None
        self._note_path: Optional[Path] = None
        self._sudden_ends: List[float] = []
        self._running = False

    def allow(self, yes: bool) -> None:
        env = os.environ.get("GHOST_OV_DEVICE", "").strip().upper()
        self.always = env == "GPU"
        with self._lock:
            self._wanted = bool(yes) and env != "CPU"
            self.on = self._wanted and not self.problem
            if not self.on:
                self._twins = {}
            if self._core is not None and self._running != self.on:  # switched while the program runs
                self._running = self.on
                self._write_note()

    @property
    def for_others(self) -> bool:
        """May a program in a process of its own use a graphics chip, whoever made it? Not after trouble with the driver."""
        return self.on or (self._wanted and self.none_here)

    def twin(self, key: Any, label: str, read_model: Callable[[Any], Any], cache_dir: str) -> Optional[Twin]:
        found = self._twins.get(key)
        if found is None:
            with self._lock:
                if not self.on:
                    return None
                found = self._twins.get(key)
                if found is None:
                    found = self._twins[key] = Twin(self, label, read_model, cache_dir)
                    self.do(found.build)
        return found

    def in_use(self) -> str:
        """Name of the chip while it does the work, else empty."""
        return self.name if any(t.chosen for t in list(self._twins.values())) else ""

    def lend(self, yes: bool) -> None:
        self.lent = bool(yes)

    def do(self, job: Callable[[], None], after_sec: float = 0.0) -> None:
        """Run `job` on the background thread."""
        if after_sec > 0.0:
            timer = threading.Timer(after_sec, self.do, [job])
            timer.daemon = True
            timer.start()
            return
        self._jobs.put(job)
        if self._thread is None:
            self._thread = threading.Thread(target=self._work, daemon=True, name="ghost-graphics")
            self._thread.start()

    def _work(self) -> None:
        while True:
            job = self._jobs.get()
            if not self.on:
                continue
            try:
                job()
            except Exception as exc:
                self.give_up(str(exc), fault=True)

    def open(self) -> Any:
        """OpenVINO with the chip, or None on a PC without a usable one."""
        if self._core is None:
            from app_storage import ensure_data_dirs

            self._note_path = ensure_data_dirs()["logs"] / "ekran_karti.json"
            if not self._may_try():
                self.give_up("program son 24 saatte birkac kez aniden kapandi, bir gun kullanilmayacak")
                return None
            import openvino as ov

            core = ov.Core()
            if not any(str(d).startswith("GPU") for d in core.available_devices):
                self.none_here = True
                self.give_up("bu bilgisayarda uygun ekran karti yok")
                return None
            self.name = str(core.get_property("GPU", "FULL_DEVICE_NAME"))
            self._core = core
        return self._core

    def give_up(self, reason: str, fault: bool = False) -> None:
        """Leave the chip alone until the program starts again."""
        with self._lock:
            if self.problem:
                return
            self.problem = reason.strip().splitlines()[0][:200] if reason.strip() else "bilinmeyen hata"
            self.on = False
            self._twins = {}
        self.log("Ekran karti kullanilmiyor: %s", self.problem)
        if fault:
            self._sudden_ends.append(time.time())
        self.leaving()

    # An old driver can take the whole program down, and the service would start it again and again. After four ends without
    # a goodbye within a day the chip is left alone until they are a day old.
    def _may_try(self) -> bool:
        note: Dict[str, Any] = {}
        try:
            note = json.loads(self._note_path.read_text(encoding="utf-8")) if self._note_path else {}
        except (OSError, ValueError):
            pass
        now = time.time()
        self._sudden_ends = [float(t) for t in note.get("sudden_ends") or [] if 0.0 <= now - float(t) < 86400.0]
        if note.get("running"):
            self._sudden_ends.append(now)
        self._running = len(self._sudden_ends) < MAX_SUDDEN_ENDS
        self._write_note()
        return self._running

    def leaving(self) -> None:
        """The program ends on purpose, or goes on without the chip."""
        if self._running:
            self._running = False
            self._write_note()

    def _write_note(self) -> None:
        if self._note_path is not None:
            try:
                self._note_path.write_text(json.dumps({"running": self._running, "sudden_ends": self._sudden_ends}), encoding="utf-8")
            except OSError:
                pass

    @staticmethod
    def log(text: str, *args: Any) -> None:
        from app_storage import get_engine_logger

        get_engine_logger().info(text, *args)


graphics = Graphics()
