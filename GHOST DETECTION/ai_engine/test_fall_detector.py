"""FallDetector scenarios: a real fall alerts; a person whose legs disappear behind a counter does not."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from smart_analytics import FallDetector, torso_tilt_deg

import numpy as np

FRAME = (480, 640)  # (h, w)
STANDING = (300, 100, 360, 400)  # 60 x 300 px upright person
ON_FLOOR = (200, 330, 420, 410)  # 220 x 80 px lying person, feet still on the floor line
BEHIND_COUNTER = (290, 100, 370, 160)  # head/shoulders only: legs hidden, head did not move


def _run(det: FallDetector, second_box, seconds: float = 4.0) -> list:
    alerts = []
    t = 0.0
    for _ in range(20):  # 2 s standing
        det.update(1, STANDING, FRAME, t)
        t += 0.1
    for _ in range(int(seconds / 0.1)):
        if det.update(1, second_box, FRAME, t)["alert"]:
            alerts.append(round(t, 1))
        t += 0.1
    return alerts


def test_real_fall_alerts_after_stillness() -> None:
    for det in (FallDetector(), FallDetector(require_head_drop=True, max_bottom_rise=0.25)):
        alerts = _run(det, ON_FLOOR)
        assert len(alerts) == 1 and alerts[0] >= 2.0 + 2.4


def test_legs_hidden_behind_counter_is_not_a_fall_with_store_guards() -> None:
    assert _run(FallDetector(), BEHIND_COUNTER), "original rule fires on lower-body occlusion"
    assert _run(FallDetector(require_head_drop=True), BEHIND_COUNTER) == []
    assert _run(FallDetector(max_bottom_rise=0.25), BEHIND_COUNTER) == []


def test_torso_tilt_from_keypoints() -> None:
    kps = np.zeros((17, 2), dtype=np.float32)
    conf = np.zeros(17, dtype=np.float32)
    kps[5], kps[6], kps[11], kps[12] = (100, 100), (120, 100), (100, 200), (120, 200)  # upright
    conf[[5, 6, 11, 12]] = 0.9
    assert torso_tilt_deg(kps, conf) < 5.0
    kps[11], kps[12] = (200, 110), (200, 120)  # hips beside the shoulders: lying
    assert torso_tilt_deg(kps, conf) > 80.0
    conf[[11, 12]] = 0.1
    assert torso_tilt_deg(kps, conf) is None


def test_person_cut_off_by_frame_bottom_is_not_a_fall() -> None:
    near_camera = (100, 150, 260, 480)  # upright but legs leave the frame (fills the lower half)
    wide_at_edge = (60, 340, 300, 480)  # same person bending: wide box, still touching the bottom edge
    for guarded in (False, True):
        det = FallDetector(ignore_bottom_edge=guarded)
        t, alerts = 0.0, 0
        for _ in range(20):
            det.update(1, near_camera, FRAME, t)
            t += 0.1
        for _ in range(40):
            alerts += det.update(1, wide_at_edge, FRAME, t)["alert"]
            t += 0.1
        assert (alerts == 0) == guarded


def _skeleton(shoulder, hip, hip_conf: float = 0.9):
    kps = np.zeros((17, 2), dtype=np.float32)
    conf = np.zeros(17, dtype=np.float32)
    kps[0], kps[5], kps[6], kps[11], kps[12] = shoulder, shoulder, shoulder, hip, hip
    conf[[0, 5, 6]] = 0.9
    conf[[11, 12]] = hip_conf
    return kps, conf


def _store_alerts(box, kps, conf) -> int:
    det = FallDetector(
        require_head_drop=True, max_bottom_rise=0.25, min_torso_tilt=50.0, ignore_bottom_edge=True,
        require_standing_baseline=True, require_visible_torso=True, max_head_height=0.40,
    )
    t, alerts = 0.0, 0
    for _ in range(20):
        det.update(1, STANDING, FRAME, t, *_skeleton((330, 150), (330, 260)))
        t += 0.1
    for _ in range(60):
        alerts += det.update(1, box, FRAME, t, kps, conf)["alert"]
        t += 0.1
    return alerts


def test_store_profile_alerts_on_a_lying_person_only() -> None:
    assert _store_alerts(ON_FLOOR, *_skeleton((230, 370), (340, 375))) == 1
    # Only head and shoulders visible (sitting at a desk, behind a counter): hips unknown is not lying.
    assert _store_alerts((240, 280, 420, 400), *_skeleton((330, 330), (0, 0), hip_conf=0.0)) == 0
    # Crouching at a low shelf, leaning far forward: the head stays well above the floor.
    assert _store_alerts((230, 240, 420, 400), *_skeleton((250, 260), (380, 290))) == 0
