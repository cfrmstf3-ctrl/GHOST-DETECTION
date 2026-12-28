"""An alert about a person waits for a last look at their hands.

The movement and the video models say "this looks like a theft" also while the item can still be seen in the hand, when
somebody puts the own phone back, or with empty hands. So the alert is held back until the hands of the seconds before it
have been read (`hand_state`):

- the own item put back, or empty hands: it is dropped, and nothing is left of it that could hold back the next one
  (a small item in a closed hand is easily overlooked: the AI may watch that clip, see `clip_ai`),
- the item is still in the hand: it waits, and goes out when the item disappears at the body,
- everything else, also when nobody can tell or the answer takes too long: it goes out.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Deque, Dict, Optional, Tuple

from alert_decision import DecisionInputs, harmless
from hand_state import Hands

AGAIN_SEC = 0.4  # the same cue is not judged more often than this ...
CALM_SEC = 1.0  # ... nor so soon after it turned out to be harmless
WATCH_SEC = 6.0  # an item that was still in the hand is followed for this long
LEFT_SEC = 1.5  # not in the picture for this long: the person has left
LIMIT_SEC = 8.0  # an answer that takes longer is not waited for


@dataclass
class Held:
    """An alert that was ready to go out at `ts`."""

    ts: float
    trigger: str
    lasting: str  # the same as `trigger`: it rests on cues that lasted (`PersistentCue`), a weak note
    inp: DecisionInputs
    moment: bool = False  # a hand went into the pocket right then
    alert: Dict[str, Any] = field(default_factory=dict)  # what is needed to send it

    @property
    def weak(self) -> bool:
        return self.trigger == self.lasting


@dataclass
class LastLook:
    """The alerts about one person that wait. A slow reader only delays the answer: every moment is judged in its turn, by
    what was to be seen until then."""

    queue: Deque[Held] = field(default_factory=deque)  # until the hands have been read
    open: Optional[Held] = None  # until the item leaves the hand
    moments: Deque[Tuple[float, float]] = field(default_factory=deque)  # still to be judged; when the person was last seen then
    calm_ts: float = float("-inf")
    dropped: str = ""  # why the last `settle` left nothing over: "own", "empty", "held", ...
    lost: Optional[Held] = None  # ... and the harmless alert that was dropped

    def __bool__(self) -> bool:
        return bool(self.queue) or self.open is not None

    def clear(self) -> None:
        self.queue.clear()
        self.moments.clear()
        self.open = None

    def hold(self, alert: Held) -> bool:
        """False: the same cue as a moment ago, there is nothing new to ask."""
        last = self.queue[-1] if self.queue else None
        if last is not None and last.trigger == alert.trigger and 0.0 <= alert.ts - last.ts < AGAIN_SEC:
            return False
        self.queue.append(alert)
        return True

    def settle(self, now: float, hands: Hands, last_seen: float, works: bool = True) -> Optional[Held]:
        """The alert that goes out now, if any. `last_seen`: the person; `works`: the hands can be read at all."""
        self.dropped, self.lost = "", None
        self.moments.append((now, last_seen))
        known, alert = hands.known_until(now), None
        while self and self.moments and alert is None:
            at, seen = self.moments[0]
            held = self.open or self.queue[0]
            if not works or now - held.ts > LIMIT_SEC or not 0.0 <= now - at <= LIMIT_SEC:
                # Still in the hand: waiting longer is not a reason to speak. An unread hand still is.
                if works and hands.say(now) in ("held", "wait", "out"):
                    self.dropped, alert = hands.say(now), None
                    self.clear()
                    return None
                alert = held  # nobody can tell, or it takes too long
            elif at > known:
                return None  # not read yet
            else:
                self.moments.popleft()
                alert = self._judge(at, hands, seen)
        if alert is not None or not self:
            self.clear()
        return alert

    def _judge(self, at: float, hands: Hands, last_seen: float) -> Optional[Held]:
        while self.queue and self.queue[0].ts <= at:
            first = self.queue[0]
            echo = 0.0 <= first.ts - self.calm_ts < CALM_SEC
            said = "" if echo else hands.say(first.ts)
            self.queue.popleft()
            if echo or harmless(first.inp, said):
                self.calm_ts, self.lost = (self.calm_ts, self.lost) if echo else (first.ts, first)
                self.dropped = said or self.dropped
            elif said not in ("held", "wait", "out"):
                return first
            elif self.open is None:
                self.open = first
            elif self.open.weak and not first.weak:
                self.open = replace(first, ts=self.open.ts)  # the stronger of the two; the time runs on
        if self.open is None:
            return None
        left = at - last_seen > LEFT_SEC
        said = hands.say(last_seen if left else at)
        if harmless(self.open.inp, said) or left and said in ("held", "out"):
            self.dropped, self.lost, self.open = said or "held", self.open, None
        elif left or said not in ("held", "wait", "out"):
            return replace(self.open, ts=at)
        elif at - self.open.ts > WATCH_SEC:
            self.dropped, self.open = said or "held", None
        return None
