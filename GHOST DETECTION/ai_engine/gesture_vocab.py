"""Closed gesture list. The alarm is a finished movement, not a guess about a person.

Allowed sequences only:
  pocket / under clothes, bag or loose sack, package opened before payment,
  eating or drinking in the aisle, full basket leaving past the checkout.

A notification needs the whole triple: shelf before, conceal during, empty hand
or exit after. A phone going into a pocket with no shelf touch stays normal.
Scores sit in three bands. Only the high band is sent to staff.
"""

from __future__ import annotations

from typing import Dict, Optional

BAND_NORMAL = 0.30
BAND_HIGH = 0.70

GESTURE_POCKET = "Urun cebe veya kiyafet altina gizlendi"
GESTURE_BAG = "Urun cantaya veya posete kondu"
GESTURE_PACKAGE = "Ambalaj odemeden acildi"
GESTURE_CONSUME = "Magazada urun tuketildi"
GESTURE_CART = "Dolu sepet kasayi baypas ederek cikti"

VOCABULARY = (GESTURE_POCKET, GESTURE_BAG, GESTURE_PACKAGE, GESTURE_CONSUME, GESTURE_CART)


class GestureEpisode:
    """Per person: before (shelf) → moment (conceal, held) → after (empty hand or exit)."""

    def __init__(self) -> None:
        self.shelf_ts = -1.0
        self.conceal_ts = -1.0
        self.kind = ""
        self.score = 0.0

    def reset(self) -> None:
        self.shelf_ts = -1.0
        self.conceal_ts = -1.0
        self.kind = ""
        self.score = 0.0

    def update(
        self,
        now: float,
        *,
        near_shelf: bool,
        took_store: bool,
        concealing: bool,
        in_bag: bool,
        hand_empty: bool,
        in_cashier: bool,
        in_restricted: bool,
        at_mouth: bool,
        item_gone: bool,
    ) -> Dict[str, object]:
        if in_cashier:
            self.reset()
            return self._pack(False)

        if (near_shelf or took_store) and self.shelf_ts < 0.0:
            self.shelf_ts = now
        if self.shelf_ts > 0.0 and (now - self.shelf_ts) > 8.0 and not concealing:
            self.shelf_ts = now if (near_shelf or took_store) else -1.0
            self.conceal_ts = -1.0

        has_before = self.shelf_ts > 0.0 and (near_shelf or took_store or (now - self.shelf_ts) <= 8.0)
        # Pocket or bag motion with no shelf behind it is the customer's own item.
        if not has_before:
            self.conceal_ts = -1.0
            self.score = 0.0
            self.kind = ""
            return self._pack(False)

        moment = concealing or in_bag or (at_mouth and took_store) or (item_gone and took_store)
        if moment:
            if self.conceal_ts < 0.0:
                self.conceal_ts = now
            if in_bag:
                self.kind = GESTURE_BAG
            elif at_mouth and took_store:
                self.kind = GESTURE_CONSUME
            elif item_gone and took_store and not concealing:
                self.kind = GESTURE_PACKAGE
            else:
                self.kind = GESTURE_POCKET
        dwell = (now - self.conceal_ts) if self.conceal_ts > 0.0 else 0.0
        # Two or three frames are not enough. The conceal has to persist.
        after = self.conceal_ts > 0.0 and dwell >= 0.60 and (hand_empty or dwell >= 0.90 or in_restricted)
        if has_before and after:
            self.score = 0.86 if dwell >= 0.90 else 0.74
        elif has_before and dwell >= 0.35:
            self.score = 0.48
        else:
            self.score = 0.0

        if in_restricted and took_store and not in_cashier:
            self.kind = GESTURE_CART
            self.score = max(self.score, 0.80)

        return self._pack(self.score >= BAND_HIGH)

    def _pack(self, notify: bool) -> Dict[str, object]:
        if self.score >= BAND_HIGH:
            band = "high"
        elif self.score >= BAND_NORMAL:
            band = "mid"
        else:
            band = "normal"
        return {
            "notify": bool(notify and self.kind in VOCABULARY),
            "score": float(self.score),
            "band": band,
            "gesture": self.kind if band != "normal" else "",
        }


def episode_of(state: object) -> GestureEpisode:
    ep: Optional[GestureEpisode] = getattr(state, "gesture", None)
    if ep is None:
        ep = GestureEpisode()
        setattr(state, "gesture", ep)
    return ep
