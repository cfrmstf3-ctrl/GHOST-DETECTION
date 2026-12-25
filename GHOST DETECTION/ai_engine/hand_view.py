"""One look at a hand: is there an item in it?

`Place` knows what is behind the hands of a fixed camera, so that only the person and what they hold is left of the picture.
`measure` turns that into numbers: skin, clothes, and what is neither. `window` cuts out the part the network looks at.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from hand_item import distance, is_skin, lab_of, trunk_of

GREY = 114  # colour of what is not part of the person, and of what lies outside the picture
PATCH, HALF, ARM_PX = 212, 106, 48.0  # the surroundings of a hand: wrist in the middle, the forearm is this long
CROP = 160
GONE_FOR_SEC = 1.5  # somebody right in front of the camera is often not found for a moment
SKIN = np.array([40.0, 14.0, 18.0], np.float32)  # when no skin of the hand itself is in view
_SUM = np.ones((1, 3), np.float32)  # adds up the three colours of a picture


class Place:
    """What is behind the hands of one fixed camera, in the small picture.

    A webcam keeps changing its exposure: when somebody in black steps up, the wall gets brighter. So every pixel is kept
    together with the exposure it was seen at (`at`, a row of `light`) and compared as it would look now."""

    def __init__(self) -> None:
        self.light = np.ones((1, 3), np.float32)  # brightness of the three colours, 1 = as in the first picture
        self.row = 0  # the row of the picture of now ...
        self.level = self.light[0].copy()  # ... and its exact brightness, so that slow changes do not get lost
        self.person_ts = -math.inf
        self.last: Optional[np.ndarray] = None  # every pixel as it was when no hand was on it
        self.last_at: Optional[np.ndarray] = None
        self.seen: Optional[np.ndarray] = None
        self.bare: Optional[np.ndarray] = None  # ... and when nobody was in front of it
        self.bare_at: Optional[np.ndarray] = None
        self.known: Optional[np.ndarray] = None

    def add(
        self, now: float, small: np.ndarray, hands: Iterable[Tuple[float, float, float]], boxes: Sequence[Sequence[float]],
    ) -> np.ndarray:
        """Returns the slightly blurred picture that `cover` compares."""
        soft = cv2.GaussianBlur(small, (0, 0), 1.0)
        size = small.shape[:2]
        if self.last is None or self.last.shape != soft.shape:
            self.__init__()
            self.last, self.bare = soft.copy(), soft.copy()
            self.last_at, self.bare_at = np.zeros(size, np.uint16), np.zeros(size, np.uint16)
            self.seen, self.known = np.zeros(size, np.uint8), np.zeros(size, np.uint8)
        if len(boxes):
            self.person_ts = now
        elif 0.0 <= now - self.person_ts < GONE_FOR_SEC:
            return soft
        free = np.ones(size, np.uint8)
        for x, y, arm in hands:
            cv2.circle(free, (int(x), int(y)), int(1.15 * arm) + 2, 0, -1)
        alone = free.copy()
        for box in boxes:
            px, py = 0.08 * (box[2] - box[0]), 0.04 * (box[3] - box[1])
            alone[max(0, int(box[1] - py)):int(box[3] + py) + 1, max(0, int(box[0] - px)):int(box[2] + px) + 1] = 0
        self._match(soft, alone)
        for mask, picture, at, there in ((free, self.last, self.last_at, self.seen), (alone, self.bare, self.bare_at, self.known)):
            cv2.copyTo(soft, mask, picture)
            np.putmask(at, mask, self.row)
            cv2.bitwise_or(there, mask, there)
        return soft

    def _match(self, soft: np.ndarray, alone: np.ndarray) -> None:
        """Exposure and colour balance of now, from the parts of the place where nobody is. One factor for each colour:
        more light multiplies the values of a picture, also after its gamma curve."""
        same = (alone[::4, ::4] & self.known[::4, ::4]) > 0
        if same.sum() < 200:
            return
        before, now = self.bare[::4, ::4][same].astype(np.float32), soft[::4, ::4][same].astype(np.float32)
        at = self.bare_at[::4, ::4][same]
        then = self.light[at]
        then[at == self.row] = self.level
        for c in range(3):
            fine = (before[:, c] > 12.0) & (before[:, c] < 246.0) & (now[:, c] > 8.0) & (now[:, c] < 250.0)
            if fine.sum() < 150:
                continue
            x, y = before[fine, c] / then[fine, c], now[fine, c]
            guess = float(np.median(y / x)) * x
            near = np.abs(y - guess) < 0.05 * guess + 1.5  # the rest are things that have moved
            self.level[c] = min(10.0, max(0.1, float(y[near].sum() / max(x[near].sum(), 1e-6))))
        off = np.abs(self.light / self.level - 1.0).max(1)
        self.row = int(off.argmin())
        if off[self.row] > 0.01 and len(self.light) < 60000:
            self.light = np.vstack([self.light, self.level[None]])
            self.row = len(self.light) - 1

    def around(self, small: np.ndarray, soft: np.ndarray, kps: np.ndarray, side: int, arm: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The surroundings of a hand: colours (PATCH x PATCH), what in them is not the place behind, and which parts of
        that place have been seen at all (both HALF x HALF, 0 to 255)."""
        k = ARM_PX / arm
        warp = np.float32([[k, 0.0, 0.5 * PATCH - k * kps[9 + side, 0]], [0.0, k, 0.5 * PATCH - k * kps[9 + side, 1]]])
        colours = cv2.warpAffine(small, warp, (PATCH, PATCH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(GREY,) * 3)
        half = warp * 0.5
        cut = lambda picture: cv2.warpAffine(picture, half, (HALF, HALF), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        cover = self._cover(soft, half, arm, kps)
        inside = np.zeros(small.shape[:2], np.uint8)
        inside[3:-3, 3:-3] = 255  # the outermost rows of a compressed picture are not to be trusted
        cover[cut(inside) < 128] = 0
        return colours, cover, cut((self.seen | self.known) * 255)

    def _cover(self, soft: np.ndarray, warp: np.ndarray, arm: float, kps: np.ndarray) -> np.ndarray:
        """0 to 255: what in the part of the picture that `warp` cuts out is not the place behind it. What was never seen
        without a hand on it counts as 255."""

        def cut(picture: np.ndarray, how: int = cv2.INTER_LINEAR) -> np.ndarray:
            return cv2.warpAffine(picture, warp, (HALF, HALF), flags=how, borderMode=cv2.BORDER_CONSTANT)

        here = cut(soft)
        now = lab_of(here)

        def differs(picture: np.ndarray, at: np.ndarray, valid: np.ndarray) -> np.ndarray:
            back, row = cut(picture), np.minimum(cut(at, cv2.INTER_NEAREST), len(self.light) - 1)
            pictures = [back]  # the exposure sets in with a delay: as it was, or as it should look now
            if np.abs(self.light[np.unique(row)] / self.level - 1.0).max() > 0.015:
                as_now = back * (self.level / self.light)[row]
                pictures.append(np.minimum(np.where(back >= 249, np.maximum(as_now, here), as_now), 255.0))  # too bright to tell: at least this bright
            best = np.full((HALF, HALF), 1e6, np.float32)
            for one in pictures:
                wide = cv2.copyMakeBorder(lab_of(one), 1, 1, 1, 1, cv2.BORDER_REPLICATE)
                for dx, dy in ((1, 1), (2, 1), (0, 1), (1, 2), (1, 0)):  # the camera trembles
                    d = cv2.subtract(now, wide[dy:dy + HALF, dx:dx + HALF])
                    best = cv2.min(best, cv2.transform(cv2.multiply(d, d), _SUM))
            out = np.clip((cv2.GaussianBlur(cv2.sqrt(best), (0, 0), 0.8) - 4.5) / 6.0, 0.0, 1.0)
            out[cut(valid * 255) < 200] = 1.0
            return out

        out = differs(self.last, self.last_at, self.seen)
        # Nobody can see the empty place through the person: a white packet in front of a black pullover is not the wall.
        valid, trunk = self.known.copy(), [i for i in (5, 6, 12, 11) if kps[i, 2] >= 0.35]
        if len(trunk) >= 3:
            hull = cv2.convexHull(kps[trunk, :2].astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(valid, hull, 0)
            cv2.polylines(valid, [hull], True, 0, max(3, int(0.25 * arm)))
        if cut(valid * 255).max() > 200:
            out = np.minimum(out, differs(self.bare, self.bare_at, valid))
        return (out * 255.0).astype(np.uint8)


def colourless(small: np.ndarray) -> bool:
    """Black and white, as many cameras see in the dark. The reader has only learned from pictures in colour."""
    some = small[::4, ::4]
    return bool((some.max(2) - some.min(2) >= 4).mean() < 0.01)


def direction(kps: np.ndarray, side: int) -> Optional[Tuple[float, float]]:
    """Where the forearm points; None = the elbow was not found."""
    wrist, elbow = kps[9 + side], kps[7 + side]
    dx, dy = float(wrist[0] - elbow[0]), float(wrist[1] - elbow[1])
    length = math.hypot(dx, dy)
    return (dx / length, dy / length) if elbow[2] >= 0.30 and length >= 6.0 else None


def window(colours: np.ndarray, cover: np.ndarray, toward: Optional[Tuple[float, float]]) -> np.ndarray:
    """CROP x CROP: the hand, without the place behind it, one forearm to every side."""
    k = CROP / (2.0 * ARM_PX)
    x, y = (0.5 * PATCH + 0.3 * ARM_PX * d for d in (toward or (0.0, 0.0)))
    warp = np.float32([[k, 0.0, 0.5 * CROP - k * x], [0.0, k, 0.5 * CROP - k * y]])
    out = cv2.warpAffine(colours, warp, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(GREY,) * 3)
    warp[:, :2] *= PATCH / HALF
    keep = cv2.warpAffine(cover, warp, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return cv2.multiply(out.astype(np.float32) - GREY, cv2.merge([keep] * 3).astype(np.float32), scale=1.0 / 255.0) + GREY


_LINE = (np.arange(HALF, dtype=np.float32) + 0.5 - 0.5 * HALF) * (PATCH / HALF / ARM_PX)
_GX, _GY = np.meshgrid(_LINE, _LINE)  # forearm lengths from the wrist
_AREA = (PATCH / HALF / ARM_PX) ** 2  # one point in squared forearm lengths
_CROSS, _DISC = np.ones((3, 3), np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def _body(kps: np.ndarray, box: Sequence[float], side: int, arm: float) -> np.ndarray:
    """Where around the hand the person's clothes can be (HALF x HALF). Something dark held out in front of a wall is not a
    black sleeve."""
    ok, trunk = kps[:, 2] >= 0.35, trunk_of(kps)
    if len(trunk) < 3:
        return np.ones((HALF, HALF), bool)
    k = ARM_PX * HALF / PATCH / arm
    out = np.zeros((HALF, HALF), np.uint8)
    at = np.clip((kps[:, :2] - kps[9 + side, :2]) * k + 0.5 * HALF, -3000.0, 3000.0)
    wide = max(0.30 * float(box[2] - box[0]), max(math.dist(kps[i, :2], kps[j, :2]) for i in trunk for j in trunk) * 0.45)
    dot = lambda p: (int(round(p[0])), int(round(p[1])))
    line = lambda p, q, r: cv2.line(out, dot(p), dot(q), 1, max(1, min(255, int(round(2.0 * r * k)))))
    cv2.fillConvexPoly(out, cv2.convexHull(at[trunk].astype(np.float32)).astype(np.int32), 1)
    for i, a in enumerate(trunk):
        line(at[a], at[trunk[i - 1]], 0.30 * wide)
    for a, b, r in ((5, 7, 0.35 * arm), (6, 8, 0.35 * arm), (7, 9, 0.30 * arm), (8, 10, 0.30 * arm), (11, 13, 0.35 * wide), (12, 14, 0.35 * wide)):
        if ok[a] and (ok[b] or b in (13, 14)):
            line(at[a], at[b] if ok[b] else (at[a, 0], (float(box[3]) - kps[9 + side, 1]) * k + 0.5 * HALF), r)
    head = [at[i] for i in range(5) if ok[i]]
    if head:
        cv2.circle(out, dot(np.mean(head, 0)), max(1, min(3000, int(round(0.6 * wide * k)))), 1, -1)
    return out > 0


def _near_clothes(points: np.ndarray, own: np.ndarray, clothes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """How far colours are from the nearest one of the clothes, and whether they are cloth: also a blurred edge between
    cloth and the own skin, a mixture of both."""
    if not len(clothes):
        return np.full(len(points), 60.0, np.float32), np.zeros(len(points), bool)
    gap = points[:, None] - clothes
    apart = np.einsum("nkc,nkc->nk", gap, gap)
    line, off = clothes - own, points - own
    along, length = off @ line.T, np.maximum(np.einsum("kc,kc->k", line, line), 1e-6)
    share = np.clip(along / length, 0.0, 1.0)
    mixed = np.einsum("nc,nc->n", off, off)[:, None] + share * (share * length - 2.0 * along)
    return np.minimum(np.sqrt(apart.min(1)), 60.0), ((apart < 169.0) | (mixed < 81.0)).any(1)


def _middle(points: np.ndarray) -> np.ndarray:
    """Median of every column."""
    n = len(points)
    return np.sort(points, 0)[[(n - 1) // 2, n // 2]].mean(0)


def measure(
    colours: np.ndarray, cover: np.ndarray, known: np.ndarray, kps: np.ndarray, box: Sequence[float], side: int, arm: float,
    clothes: np.ndarray, parts: Optional[dict] = None,
) -> np.ndarray:
    """Numbers about the hand and about what is at it and neither skin nor clothes. Lengths in forearms."""
    lab = lab_of(cv2.resize(colours, (HALF, HALF), interpolation=cv2.INTER_AREA))
    m = cover.astype(np.float32) / 255.0
    toward = direction(kps, side)
    dx, dy = toward or (0.0, 1.0)
    u, v = _GX * dx + _GY * dy, _GY * dx - _GX * dy  # along the forearm and across it
    reach = 0.35 if toward else 0.0
    r = np.hypot(u - reach, v)
    at = np.nonzero((m > 0.3) & (r < 1.7))
    points, near = lab[at], r[at]
    skin = is_skin(points)
    hand = skin & (near < 0.5)
    own = _middle(points[hand]) if hand.sum() >= 12 else SKIN
    to_own = distance(points, own)
    skin = skin & (to_own < 30.0) | (to_own < 9.0)
    body = _body(kps, box, side, arm)
    to_cloth, cloth = _near_clothes(points, own, clothes)
    cloth &= body[at]

    def picture(flat: np.ndarray, dtype: type = np.uint8) -> np.ndarray:
        out = np.zeros((HALF, HALF), dtype)
        out[at] = flat
        return out

    solid = m[at] > 0.5
    rest = cv2.morphologyEx(picture(solid & ~skin & ~cloth), cv2.MORPH_OPEN, _CROSS)
    skins, cloths = picture(skin), picture(cloth & ~skin)
    count, label = cv2.connectedComponents(skins, connectivity=8)
    whole = np.zeros((HALF, HALF), np.uint8)
    if count > 1:
        share = np.bincount(label[r < 0.45], minlength=count)
        share[0] = 0
        if share.max() > 0:
            whole = (label == int(share.argmax())).astype(np.uint8)
    hand = whole * (r < 0.9)
    size = int(hand.sum())
    out: List[float] = [whole.sum() * _AREA, size * _AREA]
    inside = hand > 0
    if size >= 12:
        rows, cols = np.nonzero(inside)
        hull = cv2.convexHull(np.stack([cols, rows], 1).astype(np.int32))
        hu, hv = u[inside], v[inside]
        out += [size / max(1.0, cv2.contourArea(hull)), hu.max(), hu.min(), np.ptp(hv), hv.std() / max(0.02, hu.std())]
    else:
        out += [0.0] * 5

    # the thing that touches the hand most
    edge = cv2.dilate(hand, _DISC) > 0
    count, label, stats, _ = cv2.connectedComponentsWithStats(rest, connectivity=4)
    best, thing = 0.0, 0
    for j in range(1, count):
        if stats[j, 4] >= 8:
            blob = label == j
            touch = int((blob & edge).sum())
            score = min(touch, 40) / 40.0 + (blob & (r < 0.8)).sum() * _AREA
            if touch >= 3 and score > best:
                best, thing = score, j
    if thing:
        blob = label == thing
        area, colour, br, bu, bv = blob.sum(), lab[blob], r[blob], u[blob], v[blob]
        middle = _middle(colour)
        out += [1.0, area * _AREA, (br < 0.5).sum() * _AREA, (br < 0.9).sum() * _AREA, (br > 1.3).mean(), float((br > 1.62).any()),
                (blob & edge).sum() / 24.0, bu.mean(), abs(bv.mean()), bu.std(), bv.std(), br.min(), br.max(),
                np.median(distance(colour, own)), np.median(picture(to_cloth, np.float32)[blob]), middle[0] / 0.6,
                math.hypot(middle[1], middle[2]), colour.std(0).mean(), m[blob].mean(), body[blob].mean()]
    else:
        out += [0.0] * 20

    zones = np.stack([
        r < 0.35, (r >= 0.35) & (r < 0.65), (r >= 0.65) & (r < 1.0), (u > reach) & (r >= 0.3) & (r < 1.0),
        (u < 0.0) & (r < 1.0), (np.abs(v) > 0.35) & (r < 1.0),
    ]).reshape(6, -1).astype(np.float32)
    what = np.stack([rest, skins, cloths, m], -1).reshape(-1, 4).astype(np.float32)
    out += list((zones @ what / zones.sum(1)[:, None]).ravel())
    grain = np.abs(cv2.Laplacian(lab[..., 0], cv2.CV_32F, ksize=3))
    middle = (r < 0.5) & (m > 0.5)
    out += [grain[middle].mean() if middle.any() else 0.0, grain[inside].mean() if size else 0.0, lab[..., 0][r < 1.2].mean() / 0.6,
            own[0] / 0.6, math.hypot(own[1], own[2]), arm, float(toward is not None), dx, dy, float(len(clothes))]
    some = to_own[(near < 0.5) & (m[at] > 0.4) & ~cloth]
    out += list(np.percentile(some, (25, 50, 75, 90))) if len(some) > 10 else [0.0] * 4
    if size > 10:
        own_part = lab[inside]
        out += list(np.percentile(distance(own_part, own), (50, 80, 95))) + list(own_part.std(0))
    else:
        out += [0.0] * 6
    for limit in (12.0, 20.0):  # the same with a narrower idea of the own skin
        other = cv2.morphologyEx(picture(solid & (to_own > limit) & ~cloth), cv2.MORPH_OPEN, _CROSS) > 0
        out += [(other & (r < reach_)).sum() * _AREA for reach_ in (0.35, 0.65, 1.0)] + [(other & (r < 1.0) & (u > reach)).sum() * _AREA]
    never = known < 128
    out += [never[r < reach_].mean() for reach_ in (0.35, 0.65, 1.0)] + [never[label == thing].mean() if thing else 0.0]
    if parts is not None:
        parts.update(rest=rest, skin=skins, cloth=cloths, hand=hand, thing=(label == thing) if thing else np.zeros((HALF, HALF), bool))
    return np.array(out, np.float32)
