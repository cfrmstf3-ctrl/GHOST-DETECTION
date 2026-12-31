"""What does a hand hold, and where did it come from?

An alert needs an item that came from elsewhere and disappears at the body. Somebody who takes a phone out of the own
pocket and puts it back, or who moves about with empty hands, is no thief, although the movement looks the same.

A small picture of every hand is kept for some seconds (`Glance`). Only when an alert is about to go out (`last_look`) are
they read. `HandReader` says for each: empty, an item, not in view (in a pocket, a bag, behind something) or on cloth / a bag
strap. One look is often wrong, so the looks are read together (`HandLog`): a hand holds nothing, something of the
person's own (it appeared where the hand had just been in or at the clothes or the bag) or something from elsewhere, and
changes are rare.

A shopping basket or a rack in front of the person hides a hand just as a pocket does. So what came out of such a place is
only harmless as long as it goes back there; when it disappears elsewhere at the body, it counts as taken.

In doubt there is no answer: a missed theft costs more than a needless note.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from body_intake_rule import compute_body_geometry
from hand_item import Scene, find_hand

EMPTY, ITEM, HIDDEN, CLOTH = range(4)  # what the reader tells apart
NONE, OWN, OTHER, STORED = range(4)  # what a hand can be doing; STORED: something not known to be the person's went into the pocket just now

NET_FILE = "hand_look.onnx"
CROP = 160  # the picture of a hand: one forearm to every side
GREY = 114  # what lies outside the picture
MIN_ARM_PX = 16.0  # forearm in pixels of the analysed picture; smaller hands say nothing
MOST_PEOPLE = 8  # the hands of so many are kept, the nearest first

# Costs in the logarithm of a probability
TRUST = 0.5  # neighbouring looks are wrong together, so a look counts for half ...
LOOK_SEC, LONG_LOOK = 0.2, 1.6  # ... when it is this long after the one before; what lies further apart counts for more, up to so much
FLOOR = 0.06
FIRST = 6.0  # somebody comes into the picture: with empty hands, unless an item is seen in them
PICK, PICK_AT_BODY = 2.6, 4.5  # an item appears in the hand in full view: away from the body / at the body
PICK_UNSEEN = 1.0  # ... after a moment in which nobody could see the hand and it was not at the body
PICK_IN_POCKET = 4.2  # ... after it had been out of sight at the body: more likely an item of the person's own
DRAW = 1.2  # an item comes out of the pocket the hand had been in ...
REST_SEC, REST_NEAR = 0.45, 1.5  # ... or turns up at the body so soon after, and so close to (forearm lengths), where the hand was and looked
# empty: in a pocket or a bag it often stays half in view
PUT = 1.0  # it leaves the hand
VANISH_AT_BODY = 3.0  # it leaves the hand at the body and yet does not go into the pocket
PASS = 1.0  # from one hand to the other ...
HANDS_APART = 1.6  # ... when the wrists are so close (forearm lengths)
SHOWS, SHARED_SEC = 0.3, 0.5  # an item that turned up while the other hand, right there, showed one so clearly is the same item
# Forearm lengths: so close to where it came from an item is being put back. With 0.8 somebody's own box, back in the trouser
# pocket, still raised an alarm now and then; up to 1.2 none of the 810 judgements about recorded thefts changes.
BACK = 1.0
ASTRAY = 1.5  # an item that came out of a pocket, a bag or a basket disappears elsewhere at the body
FORGET_PER_SEC = 0.2  # what went into the pocket matters less and less
OUT_OF_SIGHT_SEC = 0.45
JUST_HIDDEN_SEC, LEFT_POCKET_SEC = 0.65, 0.45  # so long after the pocket an item may still be the one out of it: at the body / not
UNSEEN_SEC = 0.3
LOST_SEC = 4.0  # a hand not seen for this long starts anew
WINDOW_SEC = 5.0

SURE = 1.5  # so much better without anything from elsewhere (more than PICK_UNSEEN: nothing is said about hands nobody has read)
SURE_OWN = 0.7  # ... or so much, when the item in the hand has also been seen to come out of the person's own things
WATCHED_SEC = 1.0  # ... and nothing is said about a hand that has just come into view
GONE_SEC = 1.5  # a hand last seen longer ago may have fetched something ...
AWAY_SEC, AWAY_CLEAN = 1.2, 1.0  # ... but one that was empty when last seen, and has rested out of sight this long, no longer matters
# A hand in which looks one after the other have lately shown an item so clearly is not called empty. The alert can come three
# seconds after the item has gone (`alert_decision`: PENDING_CONFIRM_SEC, PERSIST_WINDOW_SEC). With two seconds here one of the
# recorded thefts was dropped as "empty" in every play; the 16 ordinary moments that are called empty stay so with four.
RUN_SEC, RUN_MAX = 4.0, 0.7

# Is an item to be seen in the hand right now? Then nothing has been put away yet.
CLEAR = 0.15  # a look that says something
SEEN_SEC, SEEN_SUM, SEEN_SHARE = 0.9, 0.6, 0.5  # the last clear ones of this time together / most of them
UNCLEAR_SEC = 2.0  # an item seen this lately, while the hand cannot be seen clearly: the next clear look will tell
OUT_SEC, EDGE = 7.0, 0.8  # ... or so old, when the hand has left the picture with it (forearm lengths from the border)

READ_SEC = 8.0  # so far back the hands are read
KEEP_SEC = 24.0  # what was read is kept this long
NEVER = -1e9
Spot = Tuple[Tuple[float, float], Optional[Tuple[float, float]]]  # in the picture, and seen from the middle of the shoulders


@dataclass
class _Look:
    ts: float
    fits: Tuple[float, float]  # how well the look goes with an empty hand / with an item in it
    at_body: bool
    back: bool  # where the item in the hand had come from
    pick: float  # what it costs that something from elsewhere got into the hand since the look before
    drawn: float  # what it costs that the item came out of the person's own things; -NEVER: it did not
    gap: float
    xy: Tuple[float, float, float]
    best: List[float] = field(default_factory=lambda: [0.0, -FIRST, -FIRST, -FIRST])
    read: bool = True  # False: the hand was in the picture, but nobody knows what was in it
    swap: Optional[Tuple[float, float]] = None  # the other hand is right here: how likely it holds something own / from elsewhere

    @property
    def item(self) -> float:
        """How much more it looks like an item in the hand than like an empty one."""
        return self.fits[1] - self.fits[0]


def _step(prev: Sequence[float], look: _Look, forget: float) -> List[float]:
    none, own, other, stored = prev
    stored -= forget * min(look.gap, 1.0)
    empty, item = look.fits
    astray = look.at_body and not look.back
    given = look.swap or (NEVER, NEVER)
    return [
        max(none, own - (VANISH_AT_BODY if astray and look.swap is None else PUT), other - (VANISH_AT_BODY if look.at_body else PUT)) + empty,
        max(own, none - look.drawn, none + given[0]) + item,
        max(other, none - look.pick, stored - look.drawn, none + given[1]) + item,
        max(stored, other - PUT if look.at_body else NEVER, own - ASTRAY if astray else NEVER) + empty,
    ]


def _near(a: Spot, b: Spot, reach: float) -> bool:
    """The same place in the picture or, when the person walks or bends, at the body."""
    return math.dist(a[0], b[0]) <= reach or a[1] is not None and b[1] is not None and math.dist(a[1], b[1]) <= reach


@dataclass
class HandLog:
    """The last seconds of one hand."""

    looks: List[_Look] = field(default_factory=list)
    clear_ts: float = -math.inf  # last seen well enough to tell whether something is in it
    pocket_ts: float = -math.inf  # last out of sight at the body ...
    pocket: Optional[Spot] = None
    unseen_ts: float = -math.inf  # ... and elsewhere
    rest_ts: float = -math.inf  # last at the body in full view, and looking empty ...
    rest: Optional[Spot] = None  # ... there
    home: Optional[Spot] = None  # where the item of the person's own, if there is one in the hand, came from
    drawn_ts: float = -math.inf  # ... and when and where it was taken out
    drawn_xy: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    astray: bool = False  # it has just disappeared, but not there

    def add(
        self, now: float, prob: Optional[Sequence[float]], xy: Tuple[float, float, float], at_body: bool,
        pocket: bool = True, other: Optional["HandLog"] = None, middle: Optional[Tuple[float, float]] = None,
    ) -> None:
        """`prob` None = the hand is in the picture but could not be read. `pocket`: at the body and in full view of the
        camera, so an item that turns up here came out of the clothes (not from behind the back, not from below the picture).
        `middle`: of the shoulders."""
        last = self.looks[-1] if self.looks else None
        if last is not None and not 0.0 <= now - last.ts <= LOST_SEC:
            self.looks.clear()
            self.clear_ts = self.pocket_ts = self.rest_ts = self.unseen_ts = -math.inf
            self.pocket = self.rest = self.home = last = None
        gap = 0.0 if last is None else now - last.ts
        unseen = 1.0 if prob is None else float(prob[HIDDEN]) + float(prob[CLOTH])
        fits = (0.0, 0.0)
        if prob is not None:
            weight = TRUST * (1.0 if last is None else min(LONG_LOOK, gap / LOOK_SEC))
            fits = tuple(weight * math.log(min(1.0, float(prob[k]) + unseen + FLOOR)) for k in (EMPTY, ITEM))
        if unseen < 0.5:
            self.clear_ts = now
        spot = xy[:2], None if middle is None else (xy[0] - middle[0], xy[1] - middle[1])
        back = self.home is not None and _near(self.home, spot, BACK * xy[2])
        if back and unseen >= 0.5:
            self.home = spot  # the hand is in there again; the bag and the person move
        self.astray = last is not None and last.best[OWN] == 0.0 and unseen >= 0.5 and at_body and not back
        lost = gap > OUT_OF_SIGHT_SEC
        found = lost and not (last.at_body and math.dist(last.xy[:2], xy[:2]) <= 1.2 * xy[2])  # nobody knows where it was meanwhile
        if found:
            self.unseen_ts = now
        elif unseen >= 0.5 or lost:
            if at_body and pocket and prob is not None:
                self.pocket_ts, self.pocket = now, spot
            else:
                self.unseen_ts = now
        since = now - self.pocket_ts
        drawn = since <= (JUST_HIDDEN_SEC if at_body and pocket else LEFT_POCKET_SEC) and math.dist(self.pocket[0], xy[:2]) <= 2.0 * xy[2]
        source = self.pocket if drawn else None
        if not drawn and at_body and now - self.rest_ts <= REST_SEC and math.dist(self.rest[0], xy[:2]) <= REST_NEAR * xy[2]:
            source = self.rest
        if now - self.unseen_ts <= UNSEEN_SEC and self.unseen_ts >= self.pocket_ts:
            pick = PICK_UNSEEN
        elif drawn:
            pick = PICK_IN_POCKET
        else:
            pick = PICK_AT_BODY if at_body and (last is None or last.at_body) else PICK  # or it was picked up on the way here
        look = _Look(now, fits, at_body, back, pick, -NEVER if source is None else DRAW, gap, xy, read=prob is not None)
        # what the other hand held before this picture: an item that both hands show in it is still one item
        mate = next((k for k in reversed(other.looks) if k.ts < now), None) if other is not None else None
        if mate is not None and 0.0 <= now - mate.ts <= 0.6 and math.dist(mate.xy[:2], xy[:2]) <= HANDS_APART * max(mate.xy[2], xy[2]):
            look.swap = (mate.best[OWN] - PASS, mate.best[OTHER] - PASS)
        if last is None:
            best = [fits[0], fits[1] - FIRST, fits[1] - FIRST, fits[0] - FIRST]
        else:
            best = _step(last.best, look, FORGET_PER_SEC)
            none, own = last.best[:2]
            given = none + look.swap[0] if look.swap else NEVER
            if source is not None and fits[1] > fits[0] and none - look.drawn >= max(own, given):
                self.home, self.drawn_ts, self.drawn_xy = source, now, xy
            elif given > own:
                self.home = other.home
        top = max(best)
        look.best = [v - top for v in best]
        if at_body and pocket and prob is not None and fits[0] >= fits[1]:
            self.rest_ts, self.rest = now, spot
        self.looks.append(look)

    def margin(self) -> float:
        """How much better the looks go without anything from elsewhere in this hand or fresh in the pocket."""
        none, own, other, stored = self.looks[-1].best
        return max(none, own) - max(other, stored)

    def item_run(self, now: float) -> float:
        """How clearly looks one after the other have shown an item in this hand, at the most in the last moments."""
        run = peak = 0.0
        for look in self.looks:
            run = max(0.0, run + look.item)
            if now - look.ts <= RUN_SEC:
                peak = max(peak, run)
        return peak

    def shows_same(self, mate: "HandLog") -> bool:
        """When the item of the person's own turned up here, the other hand held one right there: it is the same item."""
        reach = lambda k: HANDS_APART * max(k.xy[2], self.drawn_xy[2])
        seen = [k for k in mate.looks if abs(k.ts - self.drawn_ts) <= SHARED_SEC and math.dist(k.xy[:2], self.drawn_xy[:2]) <= reach(k)]
        return sum(k.item for k in seen) >= SHOWS

    def own_by(self, now: float, passed: bool = True) -> Optional[float]:
        """How much better the last seconds go with something of the person's own in this hand than with something from
        elsewhere; None: they go better with a bare hand. `passed`: it may have come from the other hand."""
        recent = [k for k in self.looks if now - k.ts <= WINDOW_SEC]
        at = len(self.looks) - len(recent)
        start = self.looks[at - 1].best if at else [0.0, -FIRST, -FIRST, -FIRST]
        nothing, own, other = [start[NONE], NEVER, NEVER, NEVER], [NEVER, start[OWN], NEVER, NEVER], [NEVER, NEVER, start[OTHER], start[STORED]]
        for look in recent:
            if look.swap is not None and not passed:
                look = replace(look, swap=(NEVER, NEVER))
            a, b, c = (_step(path, look, 0.0) for path in (nothing, own, other))
            nothing = [a[NONE], NEVER, NEVER, NEVER]
            own = [b[NONE], max(a[OWN], b[OWN]), NEVER, NEVER]
            other = [c[NONE], c[OWN], max(a[OTHER], b[OTHER], c[OTHER]), max(b[STORED], c[STORED])]
        return max(own) - max(other) if max(own) >= max(nothing) else None

    def item_seen(self, now: float) -> float:
        """An item was in this hand when it was last seen clearly: how long ago that was; infinite: there was none."""
        clear = [k for k in self.looks if k.read and abs(k.item) >= CLEAR]
        near = [k.item for k in clear if clear[-1].ts - k.ts <= SEEN_SEC]
        if not near or near[-1] <= 0.0 or sum(near) < SEEN_SUM or sum(v > 0.0 for v in near) < SEEN_SHARE * len(near):
            return math.inf
        return now - clear[-1].ts

    def at_edge(self, size: Tuple[int, int]) -> bool:
        """Was it last seen at the border of the picture? Above, there is only the head."""
        x, y, arm = self.looks[-1].xy
        return not EDGE * arm <= x <= size[0] - EDGE * arm or y > size[1] - EDGE * arm


def judge(now: float, hands: Iterable[HandLog]) -> str:
    """"own": whatever was in the hands is the person's own; "empty": nothing was in them; "": no telling, or one of them
    most likely has something from elsewhere."""
    hands = [log for log in hands if log.looks]
    calm = own = False
    sure_home = []
    pending = []
    for log in hands:
        last, margin = log.looks[-1], log.margin()
        age = now - last.ts
        if log.astray:
            return ""
        if last.read and last.best[NONE] == 0.0 and margin >= AWAY_CLEAN and now - log.clear_ts >= AWAY_SEC or age > LOST_SEC:
            continue
        own_by = log.own_by(now)
        for mate in hands:
            if own_by is not None and mate is not log and log.shows_same(mate):
                theirs = mate.own_by(now, passed=False)  # else each would have it from the other
                own_by = own_by if theirs is None else min(own_by, theirs)
        sure = margin >= SURE if own_by is None else own_by >= 0.0 and margin >= (SURE_OWN if own_by >= SURE_OWN else SURE)
        if sure and age <= GONE_SEC and now - log.looks[0].ts >= WATCHED_SEC:
            sure_home.append(log)
            calm, own = True, own or own_by is not None
        else:
            pending.append(log)
    for log in pending:
        last = log.looks[-1]
        passed = (
            last.best[NONE] == 0.0
            and log.home is not None
            and any(
                mate.home is not None
                and mate.looks[-1].fits[1] <= mate.looks[-1].fits[0]
                and _near(log.home, mate.home, BACK * last.xy[2])
                for mate in sure_home
            )
        )
        if not passed:
            return ""
    if own:
        # The item left the hand in view, and only then the hand went out of sight: that is not putting it back.
        if any(_hidden_after_empty(log) for log in hands):
            return ""
        return "own"
    showing = any(log.looks[-1].read and log.looks[-1].fits[1] > log.looks[-1].fits[0] for log in hands)
    return "empty" if calm and not pending and not showing and max(log.item_run(now) for log in hands) <= RUN_MAX else ""


def _hidden_after_empty(log: HandLog) -> bool:
    """The hand is out of sight now, and it was clearly empty after the last time an item was seen in it."""
    looks = [k for k in log.looks if k.read]
    if len(looks) < 2 or looks[-1].fits[0] != looks[-1].fits[1]:
        return False
    saw_empty = False
    for look in reversed(looks[:-1]):
        if look.item >= CLEAR:
            return saw_empty
        if look.item <= -CLEAR:
            saw_empty = True
    return False


@dataclass
class Glance:
    """One look at one hand. What is in it is read only when somebody wants to know."""

    ts: float
    side: int  # 0 left, 1 right
    hand: Tuple[float, float, float]  # its middle in the small picture and the length of the forearm
    at_body: bool
    pocket: bool
    middle: Optional[Tuple[float, float]]
    picture: Optional[bytes] = None  # JPEG; None: too small or mostly outside the picture, already read, or too old
    prob: Optional[Sequence[float]] = None  # what the reader said
    asked: bool = False  # it is being read


@dataclass
class Hands:
    """Both hands of one person. Kept with all else that is known about them, so it stays theirs when the tracker gives them
    a new number."""

    glances: Deque[Glance] = field(default_factory=deque)
    size: Tuple[int, int] = (0, 0)  # of the small picture

    def add(self, glance: Glance) -> None:
        q = self.glances
        if q and glance.ts < q[-1].ts:
            q.clear()  # another video
        q.append(glance)
        while glance.ts - q[0].ts > KEEP_SEC:
            q.popleft()
        for old in q:
            if glance.ts - old.ts <= READ_SEC:
                break
            if not old.asked:
                old.picture = None  # nobody will ask any more

    def unread(self, until: float) -> List[Glance]:
        """What has to be read to tell what was in the hands at that moment, the newest first."""
        return [g for g in reversed(self.glances) if g.picture is not None and not g.asked and until - READ_SEC <= g.ts <= until]

    def known_until(self, now: float) -> float:
        """Up to this moment everything has been read, back to where somebody first asked."""
        begun = False
        for g in self.glances:
            begun = begun or g.asked
            if begun and g.picture is not None:
                return g.ts - 1e-3
        return now

    def say(self, now: float) -> str:
        """What was in the hands at this moment, as far as it was known then: "own" or "empty" (`judge`), "held": an item is
        to be seen in one of them; "wait": it was a moment ago, and the hand is not to be seen clearly now; "out": the hand
        has left the picture with it; "": something may have been put away."""
        logs = (HandLog(), HandLog())
        for g in self.glances:
            if g.ts > now:
                break
            logs[g.side].add(g.ts, g.prob, g.hand, g.at_body, g.pocket, logs[1 - g.side], g.middle)
        answer = judge(now, logs)
        if answer:
            return answer
        seen = [(log.item_seen(now), log) for log in logs if log.looks]
        last = min((age for age, log in seen if now - log.looks[-1].ts <= LOST_SEC), default=math.inf)
        showing = any(log.looks[-1].read and log.looks[-1].item > 0.0 for _, log in seen if now - log.looks[-1].ts <= LOST_SEC)
        # One weak lean is not an item. A clear look that still shows it is, even if the looks just before were wrong.
        clear_now = any(
            log.looks[-1].read and log.looks[-1].item >= 0.45 and now - log.looks[-1].ts <= 0.6
            for _, log in seen
        )
        if clear_now:
            return "held"
        if last <= UNCLEAR_SEC:
            return "held" if showing else "wait"
        return "out" if any(age <= OUT_SEC and log.at_edge(self.size) for age, log in seen) else ""


def faces_camera(kps: np.ndarray) -> bool:
    """Seen from the front: the person's left is on the right of the picture. Shoulders first, else the hips."""
    seen = kps[:, 2] >= 0.35
    height = max(1.0, float(np.ptp(kps[seen, 1]))) if seen.any() else 1.0
    for left, right, wide in ((5, 6, 0.06), (11, 12, 0.03)):
        if min(kps[left, 2], kps[right, 2]) >= 0.5:
            return bool(kps[left, 0] - kps[right, 0] >= wide * height)
    return False


def middle_of(kps: np.ndarray) -> Optional[Tuple[float, float]]:
    """Between the shoulders; None: they are not both in view."""
    return (float(kps[5:7, 0].mean()), float(kps[5:7, 1].mean())) if min(kps[5, 2], kps[6, 2]) >= 0.35 else None


def hand_place(
    kps: np.ndarray, box: Sequence[float], hand: Tuple[float, float, float], shape: Tuple[int, int],
    bag: Optional[Sequence[float]] = None,
) -> Tuple[bool, bool]:
    """(at the body or the bag, and in such full view that an item which turns up here came out of the clothes or the bag)."""
    x, y, arm = hand
    geom = compute_body_geometry(kps[:, :2], kps[:, 2], tuple(box))
    x1, _, x2, _ = geom.torso_rect
    pad = 0.30 * geom.torso_w
    at_body = x1 - pad <= x <= x2 + pad and geom.top_y + 0.15 * geom.torso_h <= y <= geom.bot_y + 0.50 * geom.torso_h
    if bag is not None:
        q = 0.1 * (bag[2] - bag[0])
        at_body = at_body or (bag[0] - q <= x <= bag[2] + q and bag[1] - q <= y <= bag[3] + q)
    inside = y + 0.5 * arm < shape[0] - 2 and x - 0.3 * arm > 1 and x + 0.3 * arm < shape[1] - 2  # else it may come from below the picture
    return bool(at_body), bool(at_body and inside and faces_camera(kps))


def picture_of(frame: np.ndarray, x: float, y: float, arm: float) -> Optional[bytes]:
    """The hand and one forearm to every side of it, as a small JPEG; None: too small, or mostly outside the picture."""
    if arm < MIN_ARM_PX:
        return None
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in (x - arm, y - arm, x + arm, y + arm))
    part = frame[max(0, y1):max(0, min(height, y2)), max(0, x1):max(0, min(width, x2))]
    if part.size == 0 or part.shape[0] * part.shape[1] < 0.45 * (y2 - y1) * (x2 - x1):
        return None
    part = cv2.copyMakeBorder(
        part, max(0, -y1), max(0, y2 - height), max(0, -x1), max(0, x2 - width), cv2.BORDER_CONSTANT, value=(GREY,) * 3
    )
    small = cv2.resize(part, (CROP, CROP), interpolation=cv2.INTER_AREA if 2.0 * arm > CROP else cv2.INTER_LINEAR)
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def colourless(small: np.ndarray) -> bool:
    """Black and white, as many cameras see in the dark. The reader has only learned from pictures in colour."""
    some = small[::4, ::4]
    return bool((some.max(2) - some.min(2) >= 4).mean() < 0.01)


BATCH = 4  # so many are read at the same time
AHEAD_MS = 90.0  # a reader that needs longer for a hand does not start before it has to
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_SPREAD = np.array([0.229, 0.224, 0.225], np.float32)


class HandReader:
    """empty / item / hidden / cloth for pictures of hands. Without its file nobody is asked and nothing changes.

    Every picture is read by itself. The network rounds its numbers by what else is read with them: four hands in one batch
    changed each other's answers by up to 0.14, and whether something was somebody's own came to depend on how fast the
    computer was at that moment. One thread each, side by side, is just as fast."""

    def __init__(self, folder: Optional[Path] = None) -> None:
        self.ms = 0.0  # for one hand, lately
        file = Path(folder or Path(__file__).resolve().parent) / NET_FILE
        self.session: Optional[Any] = None
        if file.is_file():
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            self.session = ort.InferenceSession(str(file), sess_options=options, providers=["CPUExecutionProvider"])
            self.side = int(self.session.get_inputs()[0].shape[-1])
            self._readers = ThreadPoolExecutor(max(1, min(BATCH, (os.cpu_count() or 4) // 2)), "ghost-hand")

    def __call__(self, pictures: Sequence[bytes]) -> np.ndarray:
        """`pictures`: as in `Glance`."""
        began = time.perf_counter()
        probs = np.concatenate(list(self._readers.map(self._one, pictures)))
        took = 1000.0 * (time.perf_counter() - began) / len(pictures)
        self.ms = took if self.ms == 0.0 else 0.8 * self.ms + 0.2 * took
        return probs

    def _one(self, picture: bytes) -> np.ndarray:
        seen = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR)
        way = cv2.INTER_AREA if self.side < CROP else cv2.INTER_CUBIC
        small = cv2.resize(seen, (self.side, self.side), interpolation=way)[..., ::-1].astype(np.float32)
        blob = np.ascontiguousarray(((small / 255.0 - _MEAN) / _SPREAD).transpose(2, 0, 1)[None])
        return self.session.run(None, {self.session.get_inputs()[0].name: blob})[0]


class HandStates:
    """Keeps pictures of the hands of everybody in view and has those of a person read when somebody wants to know."""

    def __init__(self, reader: Optional[HandReader] = None) -> None:
        self.reader: Optional[HandReader] = None
        self._logger = logging.getLogger("ghost.hands")
        self._pool = ThreadPoolExecutor(1, "ghost-hands")
        try:
            self.reader = HandReader() if reader is None else reader
            if self.reader.session is None:
                self.reader = None
        except Exception:
            self.failed("Eldeki esyayi okuyan model acilamadi")

    @property
    def works(self) -> bool:
        return self.reader is not None

    def failed(self, what: str) -> None:
        """Only a help against needless notes: from now on everything alerts as if there was no reader."""
        self._logger.exception("%s; bundan sonra okunmayacak, uyarilar eskisi gibi surer", what)
        self.reader = None

    def add(
        self, now: float, frame: np.ndarray, scene: Scene, hands: Dict[int, Hands],
        bags: Optional[Dict[int, Optional[Sequence[float]]]] = None,
    ) -> None:
        """Once per analysed picture, right after `HandWatch.add`, which returns the scene. By track id: what to go on with
        and the box of the person's bag in the picture."""
        if self.reader is None:
            return
        try:
            self._add(now, frame, scene, hands, bags or {})
        except Exception:
            self.failed("Ellerin goruntusu alinamadi")

    def _add(
        self, now: float, frame: np.ndarray, scene: Scene, hands: Dict[int, Hands], bags: Dict[int, Optional[Sequence[float]]],
    ) -> None:
        small, people, scale = scene.looks[-1].small, scene.looks[-1].people, scene.scale
        nearest = sorted((tid for tid in people if tid in hands), key=lambda tid: -float(np.prod(people[tid][1][2:4] - people[tid][1][:2])))
        grey = colourless(small)
        for place, tid in enumerate(nearest):
            kps, box = people[tid]
            bag = bags.get(tid)
            hands[tid].size = small.shape[1], small.shape[0]
            for side in (0, 1):
                hand = find_hand(kps, box, side)
                if hand is None:
                    continue
                at_body, pocket = hand_place(kps, box, hand, small.shape[:2], None if bag is None else [v * scale for v in bag])
                picture = None if grey or place >= MOST_PEOPLE or hand[2] < MIN_ARM_PX else picture_of(frame, *(v / scale for v in hand))
                hands[tid].add(Glance(now, side, hand, at_body, pocket, middle_of(kps), picture))

    def ask(self, hands: Hands, until: float, wait: bool = False) -> None:
        """Has read what `Hands.say(until)` needs, right now (`wait`) or beside everything else."""
        if self.reader is None:
            return
        todo = hands.unread(until)
        for glance in todo:
            glance.asked = True
        if todo and wait:
            self._read(todo)
        elif todo:
            self._pool.submit(self._read, todo)

    def ask_ahead(self, hands: Hands, now: float) -> None:
        """Somebody looks suspicious: an answer that is there already does not hold up the alert."""
        if self.reader is not None and self.reader.ms <= AHEAD_MS:
            self.ask(hands, now)

    def _read(self, todo: Sequence[Glance]) -> None:
        for i in range(0, len(todo), BATCH):
            some = todo[i:i + BATCH]
            reader = self.reader
            if reader is None:
                return
            try:
                for glance, prob in zip(some, reader([g.picture for g in some])):
                    glance.prob = prob
                    glance.picture = None  # last: whoever sees this finds the answer
            except Exception:
                self.failed("Eller okunamadi")
