"""Rule: "took from the shelf, left without passing the till". A trajectory rule that does not need
to see the concealment itself.

Why: concealment cues (wrists, pockets) are unreliable on distant / ceiling CCTV, but tracking a
*person* through shelf -> (no till) -> exit is far easier. The rule combines:
  1. sustained shelf engagement (person inside/next to a drawn shelf zone),
  2. evidence that something was taken while there (temporal video model P(shoplifting) or the
     visual shoplifting score, whichever is higher, accumulated since the shelf visit),
  3. no visit to a drawn till/cashier zone after the shelf visit,
  4. entering a drawn exit zone within `window_sec`.
Browsing and leaving without evidence (2) never alerts, so empty-handed customers are not flagged.

Single-camera only: shelf, till and exit must be visible to the same camera (track IDs are
per camera). Pure logic with injected inputs so it is unit-testable without video.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

EXIT_ALERT_MESSAGE = "Raftan urun alan kisi kasaya ugramadan cikisa yoneldi. Cikista kontrol edin."


@dataclass
class Journey:
    first_seen: float
    last_seen: float
    shelf_enter_ts: Optional[float] = None  # start of the current continuous shelf stay
    shelf_dwell_sec: float = 0.0     # longest continuous stay at a shelf
    last_shelf_ts: Optional[float] = None   # last time engaged with a shelf (None = never)
    evidence: float = 0.0            # max theft evidence seen since the last shelf visit started
    cashier_ts: Optional[float] = None      # last time inside the till zone
    last_temporal_trigger: Optional[float] = None
    alerted: bool = False


class ExitWithoutCheckoutRule:
    def __init__(
        self,
        evidence_threshold: float = 0.50,
        min_shelf_dwell_sec: float = 1.0,
        window_sec: float = 300.0,
        temporal_trigger_every_sec: float = 3.0,
        forget_after_sec: float = 120.0,
    ) -> None:
        self.evidence_threshold = float(evidence_threshold)
        self.min_shelf_dwell_sec = float(min_shelf_dwell_sec)
        self.window_sec = float(window_sec)
        self.temporal_trigger_every_sec = float(temporal_trigger_every_sec)
        self.forget_after_sec = float(forget_after_sec)
        self._j: Dict[Tuple[str, int], Journey] = {}

    def journey(self, camera: str, track_id: int, now: float) -> Journey:
        key = (camera, int(track_id))
        j = self._j.get(key)
        if j is None:
            j = Journey(first_seen=now, last_seen=now)
            self._j[key] = j
        return j

    def wants_temporal(self, camera: str, track_id: int, now: float) -> bool:
        """True when the person has engaged a shelf long enough and the video model should look,
        independent of the first-stage detectors (rate-limited per track)."""
        j = self._j.get((camera, int(track_id)))
        if j is None or j.shelf_enter_ts is None:
            return False
        if (now - j.shelf_enter_ts) < self.min_shelf_dwell_sec:
            return False
        if j.last_temporal_trigger is not None and (now - j.last_temporal_trigger) < self.temporal_trigger_every_sec:
            return False
        j.last_temporal_trigger = now
        return True

    def update(
        self,
        camera: str,
        track_id: int,
        now: float,
        at_shelf: bool,
        in_cashier: bool,
        in_exit: bool,
        evidence: float,
    ) -> Optional[Dict[str, float]]:
        """Feed one observation; returns alert details once when the rule fires."""
        j = self.journey(camera, track_id, now)
        j.last_seen = now

        if at_shelf and not in_cashier:
            if j.shelf_enter_ts is None:
                j.shelf_enter_ts = now
                if j.last_shelf_ts is None or (now - j.last_shelf_ts) > self.window_sec:
                    j.evidence = 0.0  # a new shopping episode
            j.shelf_dwell_sec = max(j.shelf_dwell_sec, now - j.shelf_enter_ts)
            j.last_shelf_ts = now
        else:
            j.shelf_enter_ts = None

        if j.last_shelf_ts is not None:
            j.evidence = max(j.evidence, float(evidence))

        if in_cashier:
            j.cashier_ts = now

        if not in_exit or j.alerted:
            return None
        if j.last_shelf_ts is None:
            return None
        engaged = j.shelf_dwell_sec >= self.min_shelf_dwell_sec
        recent = engaged and (now - j.last_shelf_ts) <= self.window_sec
        paid = j.cashier_ts is not None and j.cashier_ts >= j.last_shelf_ts
        if recent and not paid and j.evidence >= self.evidence_threshold:
            j.alerted = True
            return {
                "evidence": round(j.evidence, 4),
                "shelf_dwell_sec": round(j.shelf_dwell_sec, 2),
                "seconds_since_shelf": round(now - j.last_shelf_ts, 2),
            }
        return None

    def prune(self, now: float) -> None:
        stale = [k for k, j in self._j.items() if now - j.last_seen > self.forget_after_sec]
        for k in stale:
            self._j.pop(k, None)
