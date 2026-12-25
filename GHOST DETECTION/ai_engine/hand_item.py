"""Were the hands empty? Colour evidence from the last seconds of a fixed camera.

The crop model takes an empty hand that passes a pocket for a theft, and the object model is no help: it knows 80 things,
finds a "cup" or "bottle" in empty hands about as often as anything in a hand that holds a packet of tissues, and misses
the packet. So nothing has to be recognised here. What is at the hand and is neither the person's skin nor their clothes
nor the place behind it, nor a blurred mixture of these, may be something they hold. Only hands that were in view and had
nothing of that kind around them count as empty. In doubt they do not: a missed theft costs more than a needless note.

Only asked when a note is about to go out (`HandWatch.empty`), so an ordinary look costs one small picture.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

SMALL_WIDTH = 480
KEEP_SEC = 6.0
FORGET_SEC = 60.0
LOOK_BACK_SEC = 4.5  # the way of an item to the pocket: `INSERT_CARRY_TTL_SEC` and the moment itself
BEHIND_SEC = 3.2  # pictures this close in time show what is behind the hand
CLOTHES_SEC = 2.0  # the colours of somebody's clothes are found anew this often ...
CLOTHES_LOOKS = 8  # ... once this many looks at the person went into them
GRID = 28  # the surroundings of a hand are compared on GRID x GRID points
AROUND = 0.65  # ... that reach this far from its middle (forearm lengths)
HAND = 0.35  # radius of the hand itself
SAME_COLOUR = 13.0  # distance in Lab, brightness counted at 0.6
MIN_ARM = 18.0  # forearm in pixels of the small picture; below that a hand is a few points only
MIN_SKIN = 0.07  # share of the points that must be skin, otherwise the hand itself is not in view
THING_SIZE = 0.45  # so much around the hand that nothing explains (1 = area of a hand) can be an item ...
THING_SEC = 0.5  # ... when it is there this long in all, or in two looks at the same hand in a row
MIN_LOOKS = 6  # looks at a hand with nothing around it before the hands are called empty
MIN_IN_VIEW = 0.40  # a hand that is out of view more often (behind goods, in a bag) may hold anything ...
STAYS_EMPTY_SEC = 1.0  # nobody fetches something and puts it away this fast: a doubt right after that is the light, or a new background
RESTS = 0.60  # ... unless it went out of view empty and stayed there (forearm lengths): in the pocket, below the picture

_L_SH, _R_SH, _L_EL, _R_EL, _L_WR, _R_WR, _L_HIP, _R_HIP, _L_KN, _R_KN = range(5, 15)


@dataclass
class _Look:
    ts: float
    small: np.ndarray
    hands: np.ndarray  # x, y, forearm length of every hand in the picture
    people: Dict[int, Tuple[np.ndarray, np.ndarray]]  # track id -> skeleton (x, y, confidence) and box
    # (track id, side) -> size of what nothing explains (None: the hand is not in view) and the newest picture it was compared with
    things: Dict[Tuple[int, int], Tuple[Optional[float], float]] = field(default_factory=dict)


@dataclass
class Scene:
    looks: Deque[_Look] = field(default_factory=deque)
    scale: float = 1.0  # small picture / full picture
    boxes: List[np.ndarray] = field(default_factory=list)  # everybody in the newest picture, also without a skeleton
    empty: Optional[np.ndarray] = None  # the place without people, as far as it has been seen
    known: Optional[np.ndarray] = None
    clothes: Dict[int, Tuple[float, bool, np.ndarray]] = field(default_factory=dict)  # track id -> time, enough looks, colours
    worn: Dict[int, Tuple[float, bool, np.ndarray]] = field(default_factory=dict)  # the same for `hand_state`, which asks at other times
    clean: Dict[int, float] = field(default_factory=dict)  # track id -> when the hands were last found empty


def find_hand(kps: np.ndarray, box: np.ndarray, side: int) -> Optional[Tuple[float, float, float]]:
    """Middle of the left (0) or right (1) hand and the length of the forearm; None = not in the picture."""
    wrist, elbow = kps[_L_WR + side], kps[_L_EL + side]
    if wrist[2] < 0.30:
        return None
    width = float(box[2] - box[0])
    x, y, arm = float(wrist[0]), float(wrist[1]), 0.0
    if elbow[2] >= 0.30:
        dx, dy = x - float(elbow[0]), y - float(elbow[1])
        arm, x, y = math.hypot(dx, dy), x + 0.30 * dx, y + 0.30 * dy
    return x, y, min(max(arm, 0.22 * width), 0.60 * width)


def lab_of(bgr: np.ndarray) -> np.ndarray:
    """Rows of points, brightness scaled down: shadow changes it more than anything else."""
    out = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    out[..., 0] *= 0.6
    return out


def is_skin(lab: np.ndarray) -> np.ndarray:
    a, b = lab[..., 1], lab[..., 2]
    chroma, hue = np.hypot(a, b), np.degrees(np.arctan2(b, a))
    return (lab[..., 0] > 7.0) & (chroma > 7.0) & (chroma < 52.0) & (hue > 24.0) & (hue < 88.0)


def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = a - b
    return np.sqrt(np.einsum("...i,...i", d, d))


def between(points: np.ndarray, p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Distance of colours to the line from `p` to `q`: a blurred edge is a mixture of both sides."""
    d = q - p
    t = np.clip(np.einsum("...i,...i", points - p, d) / np.maximum(np.einsum("...i,...i", d, d), 1e-6), 0.0, 1.0)
    return distance(points, p + t[..., None] * d)


def _to_line(xy: np.ndarray, p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return between(xy, p[:2].astype(np.float32), q[:2].astype(np.float32))


def trunk_of(kps: np.ndarray) -> List[int]:
    return [i for i in (_L_SH, _R_SH, _R_HIP, _L_HIP) if kps[i, 2] >= 0.35]


def _in_trunk(xy: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Points between the shoulders and the hips: whatever is behind the person cannot be seen there."""
    trunk = trunk_of(kps)
    if len(trunk) < 3:
        return np.zeros(len(xy), bool)
    hull = cv2.convexHull(kps[trunk, :2].astype(np.float32))[:, 0]
    turn = np.roll(hull, -1, 0) - hull
    side = turn[:, :1] * (xy[None, :, 1] - hull[:, 1:]) - turn[:, 1:] * (xy[None, :, 0] - hull[:, :1])
    return (side >= 0.0).all(0) | (side <= 0.0).all(0)


def _on_body(xy: np.ndarray, kps: np.ndarray, box: np.ndarray, arm: float) -> np.ndarray:
    """Points where the person's clothes can be. Something dark held out in front of a wall is not a black sleeve."""
    ok, trunk = kps[:, 2] >= 0.35, trunk_of(kps)
    if len(trunk) < 3:
        return np.ones(len(xy), bool)
    wide = max(0.30 * float(box[2] - box[0]), max(math.dist(kps[i, :2], kps[j, :2]) for i in trunk for j in trunk) * 0.45)
    out = _in_trunk(xy, kps)
    for i, a in enumerate(trunk):
        out |= _to_line(xy, kps[a], kps[trunk[i - 1]]) <= 0.30 * wide
    for a, b, r in (
        (_L_SH, _L_EL, 0.35 * arm), (_R_SH, _R_EL, 0.35 * arm), (_L_EL, _L_WR, 0.30 * arm), (_R_EL, _R_WR, 0.30 * arm),
        (_L_HIP, _L_KN, 0.35 * wide), (_R_HIP, _R_KN, 0.35 * wide),
    ):
        if ok[a]:
            end = kps[b] if ok[b] else np.array([kps[a, 0], box[3], 1.0]) if b in (_L_KN, _R_KN) else None
            if end is not None:
                out |= _to_line(xy, kps[a], end) <= r
    head = [kps[i, :2] for i in range(5) if ok[i]]
    if head:
        out |= np.hypot(*(xy - np.mean(head, 0)).T) <= 0.6 * wide
    return out


def clothes_of(scene: Scene, tid: int, found: Dict[int, Tuple[float, bool, np.ndarray]]) -> np.ndarray:
    """Colours of the person's own clothes, the most frequent first. `found`: where the answers of the last seconds are kept."""
    now = scene.looks[-1].ts
    old = found.get(tid)
    if old is None or not 0.0 <= now - old[0] <= (CLOTHES_SEC if old[1] else 0.0):
        looks = [k for k in list(scene.looks)[-20::2] if tid in k.people]
        old = found[tid] = (now, len(looks) >= CLOTHES_LOOKS, _find_clothes(looks, tid))
        for other in [t for t, (ts, _, _) in found.items() if now - ts > FORGET_SEC]:
            del found[other]
    return old[2]


def _find_clothes(looks: List[_Look], tid: int) -> np.ndarray:
    """Trunk, arms and legs in these looks, away from the hands."""
    points = []
    for look in looks:
        kps, _ = look.people[tid]
        ok, trunk, mask = kps[:, 2] >= 0.35, trunk_of(kps), np.zeros(look.small.shape[:2], np.uint8)
        if len(trunk) >= 3:
            cv2.fillConvexPoly(mask, cv2.convexHull(kps[trunk, :2].astype(np.float32)).astype(np.int32), 1)
        for a, b, part in (
            (_L_SH, _L_EL, 1.0), (_R_SH, _R_EL, 1.0), (_L_EL, _L_WR, 0.75), (_R_EL, _R_WR, 0.75), (_L_HIP, _L_KN, 1.0),
            (_R_HIP, _R_KN, 1.0), (_L_SH, _R_SH, 1.0), (_L_SH, _L_HIP, 1.0), (_R_SH, _R_HIP, 1.0),
        ):
            if ok[a] and ok[b]:
                p, q = kps[a, :2], kps[a, :2] + part * (kps[b, :2] - kps[a, :2])
                cv2.line(mask, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), 1, 7)
        for x, y, arm in look.hands:
            cv2.circle(mask, (int(x), int(y)), int(0.7 * arm), 0, -1)
        found = look.small[mask > 0]
        if len(found):
            points.append(found[:: max(1, len(found) // 200)])
    if not points:
        return np.zeros((0, 3), np.float32)
    lab = lab_of(np.concatenate(points)[None])[0]
    count = min(6, len(lab))
    cv2.setRNGSeed(1)
    _, label, centre = cv2.kmeans(lab, count, None, (3, 12, 1.0), 1, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(label[:, 0], minlength=count) / float(len(lab))
    return centre[np.argsort(-share)][: int((share >= 0.04).sum())]


@dataclass
class HandWatch:
    """Remembers the last seconds of every camera and tells whether a person's hands were empty."""

    scenes: Dict[str, Scene] = field(default_factory=dict)

    def add(
        self, camera: str, now: float, frame: np.ndarray, ids: Sequence[int] = (), boxes: Sequence[Sequence[float]] = (),
        kp_xy: Optional[np.ndarray] = None, kp_conf: Optional[np.ndarray] = None,
    ) -> Scene:
        """Once per analysed picture, also without anybody in it, and before anybody is judged."""
        for name in [c for c, s in self.scenes.items() if abs(now - s.looks[-1].ts) > FORGET_SEC]:
            del self.scenes[name]  # camera removed, or another video
        scene = self.scenes.setdefault(camera, Scene())
        height, width = frame.shape[:2]
        scale = min(1.0, SMALL_WIDTH / float(width))
        small = cv2.resize(frame, (int(round(width * scale)), int(round(height * scale))), interpolation=cv2.INTER_AREA)
        looks = scene.looks
        if looks and (not 0.0 <= now - looks[-1].ts <= KEEP_SEC or looks[-1].small.shape != small.shape):
            looks.clear()  # another video, or the camera was away
            scene.empty = None
            scene.clothes.clear()
            scene.worn.clear()
            scene.clean.clear()
        people: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        hands: List[Tuple[float, float, float]] = []
        free = np.ones(small.shape[:2], bool)
        scene.scale, scene.boxes = scale, [np.asarray(b, np.float32)[:4] * scale for b in boxes]
        for i, tid in enumerate(ids):
            box = scene.boxes[i]
            px, py = 0.08 * (box[2] - box[0]), 0.04 * (box[3] - box[1])
            free[max(0, int(box[1] - py)):int(box[3] + py) + 1, max(0, int(box[0] - px)):int(box[2] + px) + 1] = False
            if kp_xy is None or i >= len(kp_xy):
                continue
            conf = np.ones(17, np.float32) if kp_conf is None else kp_conf[i]
            kps = np.concatenate([np.asarray(kp_xy[i], np.float32)[:, :2] * scale, np.asarray(conf, np.float32)[:, None]], 1)
            people[int(tid)] = (kps, box)
            hands += [h for h in (find_hand(kps, box, 0), find_hand(kps, box, 1)) if h is not None]
        if scene.empty is None:
            scene.empty, scene.known = small.copy(), free
        else:
            np.copyto(scene.empty, small, where=free[..., None])
            scene.known |= free
        looks.append(_Look(now, small, np.array(hands, np.float32).reshape(-1, 3), people))
        while now - looks[0].ts > KEEP_SEC:
            looks.popleft()
        return scene

    def empty(self, camera: str, tid: int, now: float) -> bool:
        """True = the hands were in view during the last seconds and held nothing. In doubt False."""
        scene = self.scenes.get(camera)
        if scene is None:
            return False
        if self._held_nothing(scene, tid, now):
            scene.clean[tid] = now
        return 0.0 <= now - scene.clean.get(tid, -math.inf) < STAYS_EMPTY_SEC

    def _held_nothing(self, scene: Scene, tid: int, now: float) -> bool:
        looks = [k for k in scene.looks if now - k.ts <= LOOK_BACK_SEC and tid in k.people]
        clean, with_thing = 0, set()
        for side in (0, 1):
            asked, known, before, went = 0, 0, False, None
            for look in looks:
                hand = find_hand(*look.people[tid], side)
                if hand is None or hand[2] < MIN_ARM:
                    continue
                asked += 1
                size = self._thing(scene, look, tid, side, hand)
                if size is None:
                    known += went is not None and math.dist(went, hand[:2]) <= RESTS * hand[2]
                    continue
                known += 1
                thing = size >= THING_SIZE
                if thing and before:
                    return False
                before, went = thing, None if thing else hand[:2]
                clean += not thing
                if thing:
                    with_thing.add(look.ts)
            if asked >= 3 and known < MIN_IN_VIEW * asked:
                return False
        if clean < MIN_LOOKS:
            return False
        step = min(0.5, (looks[-1].ts - looks[0].ts) / max(1, len(looks) - 1))
        return len(with_thing) * step < THING_SEC

    def _thing(self, scene: Scene, look: _Look, tid: int, side: int, hand: Tuple[float, float, float]) -> Optional[float]:
        """How much around the hand nothing explains (1 = as large as the hand); None = the hand is not in view."""
        newest = min(scene.looks[-1].ts, look.ts + BEHIND_SEC)
        size, compared = look.things.get((tid, side), (THING_SIZE, -math.inf))
        # Later pictures mostly explain more: only what is still open is compared again.
        if size is not None and size >= THING_SIZE and compared < newest:
            rest = self._unexplained(scene, look, tid, hand)
            size = None if rest is None else float(rest.sum()) / (math.pi * (HAND / (2 * AROUND) * GRID) ** 2)
            look.things[(tid, side)] = (size, newest)
        return size

    @staticmethod
    def _unexplained(scene: Scene, look: _Look, tid: int, hand: Tuple[float, float, float]) -> Optional[np.ndarray]:
        """The points around the hand that nothing explains (GRID x GRID); None = the hand itself is not in view."""
        hx, hy, arm = hand
        kps, box = look.people[tid]
        rows, cols = look.small.shape[:2]
        line = np.linspace(-AROUND * arm, AROUND * arm, GRID, dtype=np.float32)
        gx, gy = np.meshgrid(hx + line, hy + line)
        inside = (np.hypot(gx - hx, gy - hy) <= AROUND * arm) & (gx >= 0) & (gx < cols) & (gy >= 0) & (gy < rows)
        if inside.sum() < 0.35 * GRID * GRID:
            return None
        xi, yi = gx[inside].astype(int), gy[inside].astype(int)
        xy = np.stack([gx[inside], gy[inside]], 1)
        points = lab_of(look.small[yi, xi][None])[0]
        skin = is_skin(points)
        if skin.mean() < MIN_SKIN:
            return None
        own, body, trunk = np.median(points[skin], 0), _on_body(xy, kps, box, arm), _in_trunk(xy, kps)
        clothes = clothes_of(scene, tid, scene.clothes)

        def like(back: np.ndarray) -> np.ndarray:
            """Has the point the colour of the place behind it, or of that place blurred with the skin or the clothes?"""
            same = distance(points, back) < SAME_COLOUR
            same |= between(points, own, back) < 0.7 * SAME_COLOUR
            for colour in clothes[:3]:
                same |= body & (between(points, colour, back) < 0.7 * SAME_COLOUR)
            return same

        known = skin.copy()
        for colour in clothes:
            known |= body & (distance(points, colour) < SAME_COLOUR)
            known |= body & (between(points, own, colour) < 0.7 * SAME_COLOUR)
        behind, free = [], []
        for other in scene.looks:
            if not 0.3 <= abs(other.ts - look.ts) <= BEHIND_SEC:
                continue
            away = np.ones(len(xy), bool)
            for x, y, reach in other.hands:
                away &= (xy[:, 0] - x) ** 2 + (xy[:, 1] - y) ** 2 > (0.75 * reach) ** 2
            if trunk.any():  # a white packet in front of a black pullover is not the white wall that was seen there before
                away &= ~trunk if tid not in other.people else ~trunk | _in_trunk(xy, other.people[tid][0])
            if away.any():
                behind.append(other.small[yi, xi])
                free.append(away)
        if behind:
            # More than half of the pictures: an item that lay there for a moment, or is held still, is no background.
            away = np.stack(free)
            known |= 2 * (like(lab_of(np.stack(behind))) & away).sum(0) > away.sum(0)
        if scene.empty is not None and scene.known is not None:
            known |= ~trunk & scene.known[yi, xi] & like(lab_of(scene.empty[yi, xi][None]))[0]
        rest = np.zeros((GRID, GRID), np.uint8)
        rest[inside] = ~known
        return cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
