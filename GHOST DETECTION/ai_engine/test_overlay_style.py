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
