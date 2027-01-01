"""Live view style: sticky hand-zoom target, sade/detayli overlays draw without errors."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import smart_analytics as SA
from overlay_renderer import draw_person_overlay, overlay_style, set_overlay_style


def _item(tid: int, bbox, state: str = "normal") -> dict:
    return {"track_id": tid, "bbox": bbox, "confirmed": state == "alert", "overlay": {"state": state}}


def test_hand_zoom_target_is_sticky_until_outranked() -> None:
    SA._ZOOM_TARGET.update({"tid": None, "since": 0.0})
    a, b = _item(1, (0, 0, 100, 200)), _item(2, (200, 0, 310, 210))  # similar size
    assert SA._pick_zoom_target([a, b], 0.0)[1]["track_id"] == 2
    assert SA._pick_zoom_target([a, b], 5.0)[1]["track_id"] == 2  # similar sizes: no ping-pong
    b_suspicious = _item(1, (0, 0, 100, 200), "suspicious")
    assert SA._pick_zoom_target([b_suspicious, b], 5.1)[1]["track_id"] == 1  # outranked: switch at once
    big = _item(3, (300, 0, 500, 300), "suspicious")
    assert SA._pick_zoom_target([b_suspicious, big], 5.5)[1]["track_id"] == 1  # larger, but within hold time
    assert SA._pick_zoom_target([b_suspicious, big], 7.0)[1]["track_id"] == 3


def test_both_styles_draw_person_overlay() -> None:
    kps = np.array([[150 + (i % 3) * 5, 60 + i * 12] for i in range(17)], dtype=np.float32)
    conf = np.full(17, 0.9, dtype=np.float32)
    try:
        for style in ("sade", "detayli"):
            set_overlay_style(style)
            assert overlay_style() == style
            for state in ("normal", "suspicious", "alert"):
                canvas = np.zeros((360, 480, 3), dtype=np.uint8)
                draw_person_overlay(canvas, (120, 50, 200, 280), 7, "Elinde", "Urun bedene alindi. Cikista kontrol edin.",
                                    alert_state=state, kps=kps, confs=conf)
                assert canvas.any()
        set_overlay_style("bilinmeyen")
        assert overlay_style() == "sade"
    finally:
        set_overlay_style("sade")


def test_hand_inset_needs_a_visible_hand() -> None:
    raw = np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)
    kps = np.zeros((17, 2), dtype=np.float32)
    conf = np.zeros(17, dtype=np.float32)
    SA._HAND_SEEN.clear()

    def draw(now: float) -> list:
        canvas = np.zeros_like(raw)
        SA.render_dual_hand_zooms(raw, canvas, (200, 60, 360, 340), kps=kps, confs=conf, track_id=5, now=now)
        return [bool(canvas[:, :320].any()), bool(canvas[:, 320:].any())]

    assert draw(1.0) == [False, False]  # no hand found: nothing is enlarged
    kps[7], kps[9] = (230, 150), (240, 200)
    conf[[7, 9]] = 0.9
    assert draw(2.0) == [True, False]  # left hand only
    conf[[7, 9]] = 0.0
    assert draw(2.5) == [True, False]  # briefly lost: held
    assert draw(4.0) == [False, False]


def test_every_camera_stream_is_fresh_with_several_cameras() -> None:
    from types import SimpleNamespace

    import cv2

    from detector import ShopliftingDetector

    det = ShopliftingDetector.__new__(ShopliftingDetector)
    det.config = SimpleNamespace(jpeg_quality=80)
    det._view_jpeg_cache = {}
    det.slots = [
        SimpleNamespace(name=f"Kamera {i}", last_view=np.full((540, 960, 3), 40 * i, np.uint8), drawn_seq=1) for i in (1, 2)
    ]

    def level(jpg: bytes) -> tuple:
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        return img.shape[1], 10 * round(float(img.mean()) / 10)  # JPEG shifts flat colours by 1

    first = det.get_latest_jpeg("Kamera 2")
    assert level(first) == (960, 80)
    assert det.get_latest_jpeg("Kamera 2") is first  # same frame: not encoded or sent again
    det.slots[1].last_view, det.slots[1].drawn_seq = np.full((540, 960, 3), 200, np.uint8), 2
    assert level(det.get_latest_jpeg("Kamera 2")) == (960, 200)
    assert level(det.get_camera_view_jpeg(0)[0]) == (640, 40)  # grid tile: small, own cache entry


def test_crowd_50_people_hides_normal_hand_zooms_and_draws_safely() -> None:
    from overlay_renderer import draw_crowd_person

    raw = np.full((540, 960, 3), 120, dtype=np.uint8)
    kps = np.zeros((17, 2), dtype=np.float32)
    kps[7], kps[9] = (140, 180), (150, 220)
    kps[8], kps[10] = (180, 180), (190, 220)
    conf = np.full(17, 0.9, dtype=np.float32)
    items = [
        {
            "track_id": i,
            "bbox": (20 + (i % 10) * 85, 40 + (i // 10) * 90, 80 + (i % 10) * 85, 220 + (i // 10) * 90),
            "confirmed": False,
            "overlay": {"state": "normal", "kps": kps, "kcf": conf},
        }
        for i in range(1, 51)
    ]
    SA._HAND_SEEN.clear()
    SA._ZOOM_TARGET.update({"tid": None, "since": 0.0})
    canvas = np.zeros_like(raw)
    SA.render_best_dual_hand_zooms(raw, canvas, items, now=10.0)
    assert not canvas.any(), "50 normal shoppers must NOT show hand zoom insets"

    # Once 1 of the 50 shoppers triggers an alert, ONLY that suspect's hands zoom in
    items[12]["confirmed"] = True
    items[12]["overlay"]["state"] = "alert"
    canvas2 = np.zeros_like(raw)
    SA.render_best_dual_hand_zooms(raw, canvas2, items, now=10.2)
    assert canvas2.any(), "Alerting suspect among 50 shoppers should show hand zooms"

    # Crowd box safely accepts both empty string and int without raising
    draw_crowd_person(canvas2, (10, 10, 60, 120), "")
    draw_crowd_person(canvas2, (70, 10, 120, 120), 42)


def test_skeleton_rejects_crooked_outlier_and_propagator_never_blends_zero_joint() -> None:
    from overlay_renderer import draw_skeleton
    from pipeline_utils import LightweightBoxPropagator

    canvas = np.zeros((400, 600, 3), dtype=np.uint8)
    bbox = (100, 100, 200, 300)
    kps = np.zeros((17, 2), dtype=np.float32)
    conf = np.zeros(17, dtype=np.float32)
    # Valid left shoulder & elbow inside bbox, but wild crooked wrist hallucinated far across the room
    kps[5], conf[5] = (130, 140), 0.85
    kps[7], conf[7] = (125, 195), 0.85
    kps[9], conf[9] = (540, 60), 0.90  # far outside bbox -> MUST be rejected
    # Low-confidence noisy right arm (0.20 < 0.38) -> MUST be rejected
    kps[6], conf[6] = (170, 140), 0.20
    kps[8], conf[8] = (185, 210), 0.20
    draw_skeleton(canvas, kps, conf, alert_state="normal", thin=True, bbox=bbox)
    # Upper arm (5->7) is drawn inside bbox; nothing is drawn near x=540 or low-conf right arm
    assert canvas[140:200, 120:136].any()
    assert not canvas[:, 300:].any(), "Crooked outlier stick must never stretch across the frame"

    # Propagator must NEVER slide a newly-detected joint from (0, 0) across the screen
    prop = LightweightBoxPropagator()
    k1 = np.zeros((17, 2), dtype=np.float32)
    k1[5], k1[6] = (300, 150), (350, 150)
    c1 = np.zeros(17, dtype=np.float32)
    c1[[5, 6]] = 0.9
    prop.update([{"track_id": 1, "bbox": (280, 120, 370, 320), "overlay": {"kps": k1, "kcf": c1, "state": "normal"}}], now=1.0)
    prop.propagate(1.02, 640, 480)

    k2 = k1.copy()
    k2[9] = (310, 230)  # wrist just appeared (was (0, 0) before!)
    c2 = c1.copy()
    c2[9] = 0.9
    prop.update([{"track_id": 1, "bbox": (280, 120, 370, 320), "overlay": {"kps": k2, "kcf": c2, "state": "normal"}}], now=1.05)
    out = prop.propagate(1.07, 640, 480)
    wrist = out[0]["overlay"]["kps"][9]
    assert abs(float(wrist[0]) - 310.0) < 12.0 and abs(float(wrist[1]) - 230.0) < 12.0, f"Wrist drifted from (0,0): {wrist}"


def test_default_clip_duration_is_15_seconds_and_single_pass_writes_full_clip() -> None:
    import tempfile
    import time

    from detector_models import DetectorConfig
    from ops_runtime import ClipRecorderQueue

    cfg = DetectorConfig()
    assert cfg.clip_pre_seconds == 9 and cfg.clip_post_seconds == 6
    assert cfg.clip_pre_seconds + cfg.clip_post_seconds == 15

    q = ClipRecorderQueue(max_workers=1)
    frame = np.full((120, 160, 3), 85, dtype=np.uint8)
    with tempfile.TemporaryDirectory() as td:
        act = time.time() - 7.0
        pre = [(act - 9.0 + i * 0.2, frame) for i in range(46)]
        post = [(act + i * 0.2, frame) for i in range(1, 32)]
        done = {}
        tg_got = []
        q.submit(
            event={"id": "c15", "timestamp": "t", "camera_name": "K1"},
            pre_frames=pre,
            out_path=Path(td) / "full15.mp4",
            alert_ts=act,
            pre_seconds=9.0,
            post_seconds=6.0,
            clip_fps=8.0,
            get_post_frames=lambda _ts: post,
            on_finish=lambda ev: done.update(ev),
            quick_path=Path(td) / "tg15.mp4",
            quick_post_seconds=6.0,
            on_quick=lambda p: tg_got.append(bool(p and p.is_file())),
        )
        deadline = time.time() + 15.0
        while "video_status" not in done and time.time() < deadline:
            time.sleep(0.05)
        q.stop()
        assert done.get("video_status") == "ready", done
        assert abs(float(done.get("video_duration_sec", 0.0)) - 15.0) <= 0.3, done
        assert tg_got == [True], tg_got
        assert (Path(td) / "full15.mp4").is_file() and (Path(td) / "tg15.mp4").is_file()
