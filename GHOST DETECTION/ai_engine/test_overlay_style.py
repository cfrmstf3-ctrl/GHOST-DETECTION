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
