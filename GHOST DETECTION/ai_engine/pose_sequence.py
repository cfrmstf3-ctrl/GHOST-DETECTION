"""Temporal pose window and a tiny stump forest.

yolo26n-pose only supplies the 17 joints. The decision looks at the last
1–2 seconds: wrist speed, how fast that speed falls, the reach away from the
body, and how long the wrist then stays at the hip or pocket. A low-confidence
wrist is stored as missing and never votes.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional, Tuple

import numpy as np

WRIST_CONF_MIN = 0.45
WINDOW = 48  # about 1–2 s when the camera is analysed near 30 fps, still useful slower
MIN_SAMPLES = 8


class PoseSequence:
    def __init__(self) -> None:
        self.samples: Deque[Tuple[float, float, float, float, float]] = deque(maxlen=WINDOW)
        # t, wrist_x, wrist_y, torso, reached (1 if the wrist is far from the body)

    def observe(
        self,
        now: float,
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        bbox: Tuple[int, int, int, int],
    ) -> float:
        if kps is None or confs is None or len(kps) < 13 or len(confs) < 13:
            return self.score()
        x1, y1, x2, y2 = bbox
        torso = max(24.0, 0.45 * max(1.0, float(y2 - y1)))
        hip_x = 0.5 * (float(kps[11][0]) + float(kps[12][0]))
        hip_y = 0.5 * (float(kps[11][1]) + float(kps[12][1]))
        best = None
        best_reach = -1.0
        for wi in (9, 10):
            if float(confs[wi]) < WRIST_CONF_MIN:
                continue
            wx, wy = float(kps[wi][0]), float(kps[wi][1])
            if wx <= 1.0 or wy <= 1.0:
                continue
            reach = float(np.hypot(wx - hip_x, wy - hip_y)) / torso
            if reach > best_reach:
                best_reach = reach
                best = (wx, wy, reach)
        if best is None:
            return self.score()
        wx, wy, reach = best
        # Median of the last three confident wrists. A single jitter spike disappears;
        # a real reach, which lasts, does not.
        prev = list(self.samples)[-2:]
        if len(prev) == 2:
            wx = float(np.median([prev[0][1], prev[1][1], wx]))
            wy = float(np.median([prev[0][2], prev[1][2], wy]))
        self.samples.append((float(now), wx, wy, torso, 1.0 if reach >= 0.85 else 0.0))
        return self.score()

    def score(self) -> float:
        rows = list(self.samples)
        if len(rows) < MIN_SAMPLES:
            return 0.0
        span = rows[-1][0] - rows[0][0]
        if span < 0.45:
            return 0.0
        torso = max(24.0, float(np.median([r[3] for r in rows])))
        speeds = []
        for a, b in zip(rows, rows[1:]):
            dt = max(1e-3, b[0] - a[0])
            speeds.append(float(np.hypot(b[1] - a[1], b[2] - a[2])) / dt / torso)
        if not speeds:
            return 0.0
        peak = max(speeds)
        last = float(np.mean(speeds[-3:]))
        mean_s = float(np.mean(speeds))
        early = rows[: max(1, len(rows) // 2)]
        late = rows[len(rows) // 2 :]
        # Pocket dwell: late samples that are no longer a reach.
        dwell = float(np.mean([1.0 - r[4] for r in late])) if late else 0.0
        reached_early = float(np.mean([r[4] for r in early])) if early else 0.0
        # Seven stumps. Each is one vote. The mean is the probability.
        votes = (
            1.0 if peak >= 0.90 else 0.0,
            1.0 if last <= 0.45 else 0.0,
            1.0 if (peak - last) >= 0.40 else 0.0,
            1.0 if dwell >= 0.40 else 0.0,
            1.0 if reached_early >= 0.25 else 0.0,
            1.0 if mean_s <= 1.15 else 0.0,
            1.0 if 0.80 <= span <= 3.50 else 0.0,
        )
        return float(sum(votes) / len(votes))


def pose_sequence_of(state: object) -> PoseSequence:
    seq: Optional[PoseSequence] = getattr(state, "pose_sequence", None)
    if seq is None:
        seq = PoseSequence()
        setattr(state, "pose_sequence", seq)
    return seq
