r"""The detection exam: a new version must catch every theft that the one before it caught.

    runtime\python.exe scripts\theft_exam.py [--accept] [--jobs 2] [part of a clip's name ...]

`build_release.ps1` runs it before it packs an installer. On 28 Dec 2026 a speed-up halved what was caught, and nobody noticed.

The clips lie beside the repository in TESPIT-SINAVI, or where GHOST_EXAM_DIR says. They show real people: they are not part of
the repository, and nothing about them leaves this computer. The folder of a clip says what is expected of it:

    hirsizlik      an alert, a certain one or a note
    kendi_esyasi   silence: something of their own goes back into their pocket or bag
    siradan        silence, too, but some of them have always raised an alert: there must not be clearly more

`sonuc.json` beside them has the agreed results. The exam is failed (exit code 1) when they get worse than that. New clips are
added to it; `--accept` makes today's results the agreed ones.

The pictures go the way those of a camera go. Which of them the engine looks at is a matter of chance in a shop, and a theft may
be caught with some and missed with others: what matters is watched twice, the second time with the looks in between ("+0.1"),
and with the closer look at far people, which every second picture gets, at the other half of them.

A clip gives the same result whenever it is played, whatever was played before it. If it does not, something in the engine
outlives the camera it belongs to: on 30 Dec 2026 a count of pictures did, and a theft was caught or missed by the clip before.

Only the cloud AI gives no answer (another one every day, and the engine has to manage without it when there is no internet), and
the AI for whole clips, which would take hours, is off.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import psutil

APP = Path(__file__).resolve().parent.parent
CLIPS = Path(os.environ.get("GHOST_EXAM_DIR") or APP.parent.parent / "TESPIT-SINAVI")
THEFT, OWN, ORDINARY = "hirsizlik", "kendi_esyasi", "siradan"
CHANCE = 2  # ordinary clips with an alert come and go with every change, and so do certain alerts that become notes
LATE = {THEFT: (0.0, 0.1), OWN: (0.0, 0.1), ORDINARY: (0.0,)}  # when the first look comes, in seconds
JOB_BYTES = 1_500_000_000
WORDS = {"alarm": "kesin", "suspect": "not"}

Results = Dict[str, List[str]]  # clip, and how late the looks were -> levels of its alerts


def worse(now: Results, agreed: Results) -> List[str]:
    """What the agreed results had better."""
    bad: List[str] = []
    more = quieter = 0
    for clip in sorted(now.keys() & agreed.keys()):
        kind, levels, before = clip.split("/")[-2], now[clip], agreed[clip]
        if kind == THEFT:
            quieter += ("alarm" in before) - ("alarm" in levels)
            if before and not levels:
                bad.append(f"hirsizlik artik yakalanmiyor: {clip}")
        elif kind == OWN and levels and not before:
            bad.append(f"kendi esyasina uyari veriyor: {clip}")
        elif kind == ORDINARY:
            more += bool(levels) - bool(before)
    if more > CHANCE:
        bad.append(f"siradan goruntulerin {more} tanesinde daha uyari veriyor")
    if quieter > CHANCE:
        bad.append(f"hirsizliklarin {quieter} tanesinde kesin uyari artik yalniz not")
    return bad


class _Clock:
    """The `time` module of the engine during the exam: the clips are not watched as fast as they were recorded."""

    now = 1_000_000.0

    def time(self) -> float:
        return self.now

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


class _SlowLooks(list):
    """What a look of the crop model costs on a slow computer. The real figures would make every run a little different."""

    def append(self, _ms: float) -> None:
        pass


def _stay_inside() -> None:
    connect = socket.socket.connect

    def only_here(self: socket.socket, address: Any) -> Any:
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise OSError("the exam does not go online")
        return connect(self, address)

    socket.socket.connect = only_here  # type: ignore[method-assign]


class Exam:
    def __init__(self) -> None:
        self.data = tempfile.mkdtemp(prefix="ghost_exam_")
        os.environ.update(GHOST_DATA_DIR=self.data, GHOST_NO_AUTOSTART="1")
        _stay_inside()
        sys.path.insert(0, str(APP / "ai_engine"))
        import detector
        import detector_alerts
        import detector_inference
        import detector_pose_pipeline
        from eval_false_alarms import Auditor

        self.clock = _Clock()
        for module in (detector, detector_alerts, detector_inference, detector_pose_pipeline):
            module.time = self.clock
        self.auditor = Auditor("balanced", 0.65, motion_gate=True, vlm_check_enabled=True, clip_ai_enabled=False)
        self.det = det = self.auditor.det
        det.vlm_verifier.verify = lambda *a, **k: {"available": False, "verdict": "uncertain", "reason": "exam"}
        det.vlm_verifier.budget = None
        det._crop_ms = _SlowLooks([120.0] * 9)
        det.hand_states.ask_ahead = lambda hands, now: None  # beside everything else; an alert waits for the same answers
        det.clip_queue.submit = det._io_worker.submit = lambda *a, **k: None

    def watch(self, clip: Path, late: float) -> List[Tuple[str, float, str]]:
        """Level, second and cause of the alerts that a camera with these pictures would raise."""
        import cv2
        from detector_models import CameraSlot
        from pipeline_utils import look_due, looked

        det, clock = self.det, self.clock
        clock.now += 86_400.0  # another day, another camera: nothing is left of the clip before
        slot = CameraSlot(source="", name=f"{clip.stem} +{late}", camera=None)
        det._pictures[slot.name] = int(late > 0.0)
        det.adaptive_thr = type(det.adaptive_thr)()
        self.auditor.alerts.clear()
        video = cv2.VideoCapture(str(clip))
        fps, start, every, i = video.get(cv2.CAP_PROP_FPS) or 25.0, clock.now, 1.0 / det.looks_per_sec, 0
        last = start + late - every
        while video.grab():
            self.auditor.cur_sec = at = i / fps
            clock.now = start + at
            i += 1
            if look_due(last, clock.now, every):
                last = looked(last, clock.now, every)
                self._look(slot, video.retrieve()[1])
        video.release()
        if not slot.drawn_seq:
            raise RuntimeError(f"no picture could be read: {clip}")
        det.finish_recording(clock.now)
        return [
            (str(a.get("level", "alarm")), float(a["video_sec"]), str((a.get("calib_features") or {}).get("trigger") or a.get("event_type")))
            for a in self.auditor.alerts
        ]

    def _look(self, slot: Any, picture: Any) -> None:
        """What the live loop does with a picture of a single camera."""
        from smart_analytics import enhance_low_light_if_needed

        det = self.det
        preview = det._cap_preview(picture, 960)
        if not det._has_motion(preview, slot):
            det._settle_idle()
            return
        work = enhance_low_light_if_needed(preview.copy(), enabled=bool(det.config.auto_low_light))[0]
        det._run_analysis(slot, picture, work, self.clock.now)


def _begin() -> None:
    global EXAM
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)  # it takes a while, and somebody may be using the computer
    EXAM = Exam()


def _watch(one: Tuple[Path, float]) -> Tuple[Path, float, List[Tuple[str, float, str]], int, str]:
    before = int(EXAM.det.stats.get("analyze_errors", 0))
    return (*one, EXAM.watch(*one), int(EXAM.det.stats.get("analyze_errors", 0)) - before, EXAM.data)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="only the clips with one of these in their name")
    ap.add_argument("--accept", action="store_true", help="today's results are the agreed ones from now on")
    ap.add_argument("--jobs", type=int, default=0, help="clips watched at the same time; by default what the free memory allows")
    a = ap.parse_args()
    clips = [c for kind in (THEFT, OWN, ORDINARY) for c in sorted(CLIPS.glob(f"**/{kind}/*.mp4"))]
    if not clips:
        print(f"Tespit sinavi yapilamadi, klip yok: {CLIPS}")
        return 0
    todo = [(c, late) for c in clips for late in LATE[c.parent.name] if not a.names or any(n in c.name for n in a.names)]
    jobs = a.jobs or max(1, min(3, psutil.virtual_memory().available // JOB_BYTES))
    began, results, bad = time.time(), {}, []
    with multiprocessing.Pool(min(jobs, max(1, len(todo))), _begin) as pool:
        for n, (clip, late, alerts, errors, data) in enumerate(pool.imap(_watch, todo), 1):
            name = clip.relative_to(CLIPS).as_posix() + (f" +{late}" if late else "")
            results[name] = [level for level, _, _ in alerts]
            said = ", ".join(f"{WORDS.get(level, level)} ({cause}, {at:.0f}. sn)" for level, at, cause in alerts)
            print(f"[{n:3}/{len(todo)}] {name}: {said or ('KACTI' if clip.parent.name == THEFT else 'sessiz')}", flush=True)
            if errors:
                bad.append(f"{errors} resim incelenirken hata oldu: {name} (ayrintisi: {data})")

    for kind, title in ((THEFT, "Hirsizlik, yakalanan"), (OWN, "Kendi esyasi, uyari"), (ORDINARY, "Siradan, uyari")):
        of = [levels for name, levels in results.items() if name.split("/")[-2] == kind]
        print(f"{title:21} {sum(map(bool, of)):2} / {len(of)}  (kesin {sum('alarm' in v for v in of)})")
    file = CLIPS / "sonuc.json"
    agreed: Results = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
    if not a.accept:
        bad += worse(results, agreed)
    if not bad:
        agreed = {**agreed, **results} if a.accept else {**results, **agreed}
        file.write_text(json.dumps(agreed, indent=1, sort_keys=True), encoding="utf-8")
    print(f"{(time.time() - began) / 60:.0f} dakika surdu.", "SINAV GECILEMEDI:" if bad else "Sinav gecildi.", *bad, sep="\n  ")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
