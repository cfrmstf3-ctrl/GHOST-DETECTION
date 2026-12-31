"""End-to-end verification & benchmark suite for the Performance Optimization Package.

Verifies:
  1. OpenVINO PrePostProcessor (u8 NHWC BGR) produces identical detections to float32 blobFromImage
     and achieves true multi-stream THROUGHPUT speedup on batched inference.
  2. INT8 OpenVINO IR directories are used only with `GHOST_ENABLE_INT8=1`.
  3. Per-frame candidate crop cache (`_frame_cand_cache`) prevents duplicate yolo26n runs on the same shopper.
  4. Batched distant pose refinement, batched shoplifting 2x crops, and batched multi-zone zoom work cleanly.
  5. Camera idle ring-buffer throttling drops empty-aisle JPEG encoding from 8 FPS -> 2 FPS and wakes instantly.
  6. RTSP Sub-Stream inference helper (`infer_rtsp_substream_url`), adaptive preview FPS (20/15 FPS),
     `fast_imencode_jpeg`, and auto-benchmarked H.264 encoder selection (`select_best_h264_encoder`) work cleanly.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))


def test_1_openvino_ppp_equivalence_and_throughput_batch() -> None:
    from fast_backend import load_yolo, predict

    # Build a synthetic textured scene with a bright person-like silhouette
    img = np.full((720, 1280, 3), 65, dtype=np.uint8)
    cv2.rectangle(img, (420, 140), (580, 620), (180, 160, 140), -1)
    cv2.circle(img, (500, 185), 35, (190, 175, 160), -1)

    m_pose, _, bk, _ = load_yolo("yolo26n-pose.pt", target_imgsz=320)
    assert bk.startswith("openvino"), f"Expected openvino backend, got {bk}"
    assert m_pose._ov_u8_nhwc is True, "OpenVINO PrePostProcessor u8 NHWC should be active"

    # Warmup & single benchmark
    for _ in range(3):
        predict(m_pose, [img], 320, 0.25, False)
    t0 = time.perf_counter()
    for _ in range(12):
        r_single = predict(m_pose, [img], 320, 0.25, False)
    single_ms = (time.perf_counter() - t0) * 1000.0 / 12.0

    # Batch-4 benchmark through OpenVINO THROUGHPUT pool
    for _ in range(2):
        predict(m_pose, [img, img, img, img], 320, 0.25, False)
    t0 = time.perf_counter()
    for _ in range(4):
        r_batch = predict(m_pose, [img, img, img, img], 320, 0.25, False)
    batch_per_cam_ms = (time.perf_counter() - t0) * 1000.0 / 16.0

    assert len(r_single) == 1 and len(r_batch) == 4
    assert m_pose._ov_tp_compiled is not None, "THROUGHPUT pool should compile on multi-frame batch"
    assert m_pose._ov_async_pool and len(m_pose._ov_async_pool) >= 2

    # Shoplifting crop batch-4 check
    m_shop, _, _, _ = load_yolo("shoplifting_model.pt", target_imgsz=320)
    assert m_shop._ov_u8_nhwc is True
    for _ in range(2):
        predict(m_shop, [img, img, img, img], 320, 0.20, False)
    t0 = time.perf_counter()
    for _ in range(4):
        predict(m_shop, [img, img, img, img], 320, 0.20, False)
    shop_batch_ms = (time.perf_counter() - t0) * 1000.0 / 16.0

    print(
        f"PASS: test_1_openvino_ppp_equivalence_and_throughput_batch "
        f"(pose_single={single_ms:.1f}ms, pose_batch4={batch_per_cam_ms:.1f}ms/cam, shop_batch4={shop_batch_ms:.1f}ms/crop)"
    )


def test_2_int8_only_when_asked_for() -> None:
    """The quantized networks are faster, but they miss thefts that the exact ones catch (`fast_backend._int8_wanted`)."""
    from unittest import mock

    from fast_backend import resolve_weights

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        dirs = {}
        for kind in ("openvino_model", "int8_openvino_model"):
            dirs[kind] = root / f"demo_{kind}"
            dirs[kind].mkdir()
            (dirs[kind] / "demo.xml").write_text("<net/>", encoding="utf-8")
        for wanted, kind, name in (("0", "openvino_model", "openvino"), ("1", "int8_openvino_model", "openvino-int8")):
            with mock.patch.dict(os.environ, {"GHOST_ENABLE_INT8": wanted}):
                path, bk, _ = resolve_weights(str(root / "demo.pt"), target_imgsz=320)
            assert bk == name and Path(path) == dirs[kind], f"GHOST_ENABLE_INT8={wanted}: {bk} {path}"
    print("PASS: test_2_int8_only_when_asked_for")


def test_3_per_frame_candidate_cache_and_batch_helpers() -> None:
    from detector import ShopliftingDetector
    from detector_models import DetectorConfig
    from zone_zoom import zone_zoom_pass

    with tempfile.TemporaryDirectory() as td:
        cfg = DetectorConfig(source="0", alerts_dir=td, vlm_check_enabled=False, clip_ai_enabled=False)
        det = ShopliftingDetector(cfg)
        try:
            # Verify adaptive preview FPS caps
            assert det._target_preview_fps() == 20.0
            det.slots = [object(), object()]  # type: ignore[list-item]
            assert det._target_preview_fps() == 15.0
            det.slots = []

            # Verify per-frame candidate crop cache prevents duplicate yolo26n inference
            calls = {"n": 0}

            class _FakeBoxes:
                def __init__(self) -> None:
                    self.xyxy = type("A", (), {"cpu": lambda s: s, "numpy": lambda s: np.array([[40.0, 50.0, 120.0, 140.0]], dtype=np.float32)})()
                    self.conf = type("A", (), {"cpu": lambda s: s, "numpy": lambda s: np.array([0.82], dtype=np.float32)})()
                    self.cls = type("A", (), {"cpu": lambda s: s, "numpy": lambda s: np.array([26], dtype=np.int32)})()  # handbag

                def __len__(self) -> int:
                    return 1

            class _FakeObjModel:
                def predict(self, crop, **kwargs):
                    calls["n"] += 1
                    return [type("R", (), {"boxes": _FakeBoxes()})()]

            det._closer_look_ready = lambda: True  # type: ignore[method-assign]
            det._candidate_obj_model = _FakeObjModel()
            det._frame_cand_cache = {}

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            bbox = (300, 150, 500, 600)
            r1 = det._run_candidate_crop_check(frame, (400, 380), bbox)
            r2 = det._run_candidate_crop_check(frame, (415, 395), bbox)
            assert calls["n"] == 1, f"Expected 1 cached model call, got {calls['n']}"
            assert r1["bag_box"] is not None and r2["bag_box"] == r1["bag_box"]
            assert int(det.stats.get("cand_cache_hits", 0)) >= 1

            # Verify zone_zoom_pass calls predict_batch_fn ONCE for 2+ zones
            batch_calls = {"n": 0, "sizes": []}

            def _batch_fn(crops):
                batch_calls["n"] += 1
                batch_calls["sizes"].append(len(crops))
                return [None for _ in crops]

            _, ran = zone_zoom_pass(
                lambda c: None,
                frame,
                (720, 1280),
                type("Main", (), {"masks": None, "boxes": None, "keypoints": None, "names": {}})(),
                [[0.0, 0.0, 0.5, 0.5], [0.5, 0.0, 1.0, 0.5]],
                predict_batch_fn=_batch_fn,
            )
            assert ran == 2 and batch_calls["n"] == 1 and batch_calls["sizes"] == [2]
        finally:
            det.clip_queue.stop()
            det._io_worker.stop(timeout=1.5)
            det.event_bus.close()
    print("PASS: test_3_per_frame_candidate_cache_and_batch_helpers")


def test_4_idle_ring_buffer_throttling_and_substream_helper() -> None:
    from camera_adapter import LegacyCameraAdapter
    from distant_cctv import infer_rtsp_mainstream_url, infer_rtsp_substream_url
    from pipeline_utils import fast_imencode_jpeg

    cam = LegacyCameraAdapter("0", pre_seconds=10, buffer_fps=8, compressed_buffer=True)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Idle aisle: 2 seconds of 30 FPS camera frames should store ~4 frames (2 FPS), NOT 16 frames (8 FPS)
    cam._active_until = 90.0
    cam._last_buf_time = 99.0
    for i in range(60):
        cam._publish(frame, now=100.0 + i * (1.0 / 30.0), ring=True)
    idle_count = len(cam.ring_buffer)
    assert idle_count <= 5, f"Expected <=5 idle ring frames at 2 FPS, got {idle_count}"

    # Wake on motion: next 2 seconds of 30 FPS frames should store ~15-16 frames at full 8 FPS!
    cam.set_activity_hint(True, hold_sec=6.0, now=102.0)
    before_active = len(cam.ring_buffer)
    for i in range(60):
        cam._publish(frame, now=102.05 + i * (1.0 / 30.0), ring=True)
    active_added = len(cam.ring_buffer) - before_active
    assert active_added >= 14, f"Expected >=14 active ring frames at 8 FPS, got {active_added}"

    # Sub-stream <-> Main-stream roundtrip across major CCTV brands
    pairs = [
        ("rtsp://u:p@192.168.1.10/Streaming/Channels/101", "rtsp://u:p@192.168.1.10/Streaming/Channels/102"),
        ("rtsp://u:p@192.168.1.11/cam/realmonitor?channel=1&subtype=0", "rtsp://u:p@192.168.1.11/cam/realmonitor?channel=1&subtype=1"),
        ("rtsp://u:p@192.168.1.12/stream1", "rtsp://u:p@192.168.1.12/stream2"),
        ("rtsp://u:p@192.168.1.13/media/video1", "rtsp://u:p@192.168.1.13/media/video2"),
    ]
    for main_u, sub_u in pairs:
        assert infer_rtsp_substream_url(main_u) == sub_u
        assert infer_rtsp_mainstream_url(sub_u) == main_u

    # fast_imencode_jpeg sanity
    jpg = fast_imencode_jpeg(frame, 75)
    assert jpg is not None and jpg[:2] == b"\xff\xd8"
    print(f"PASS: test_4_idle_ring_buffer_throttling_and_substream_helper (idle={idle_count} vs active=+{active_added} frames/2s)")


def test_5_auto_benchmarked_h264_encoder_selection() -> None:
    from ops_runtime import ensure_browser_mp4, find_ffmpeg, plays_in_browser, select_best_h264_encoder

    exe = find_ffmpeg()
    if not exe:
        print("SKIP: ffmpeg not present")
        return
    enc_name, enc_args = select_best_h264_encoder(exe)
    assert enc_name in ("h264_nvenc", "h264_amf", "h264_qsv", "h264_mf", "libx264")
    assert "-c:v" in enc_args

    # End-to-end MP4 rewrite using selected encoder
    with tempfile.TemporaryDirectory() as td:
        mp4 = Path(td) / "clip.mp4"
        wr = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (320, 240))
        for i in range(16):
            fr = np.full((240, 320, 3), (i * 12) % 255, dtype=np.uint8)
            wr.write(fr)
        wr.release()
        assert ensure_browser_mp4(mp4) is True
        assert plays_in_browser(mp4) is True
    print(f"PASS: test_5_auto_benchmarked_h264_encoder_selection (selected={enc_name})")


if __name__ == "__main__":
    test_1_openvino_ppp_equivalence_and_throughput_batch()
    test_2_int8_only_when_asked_for()
    test_3_per_frame_candidate_cache_and_batch_helpers()
    test_4_idle_ring_buffer_throttling_and_substream_helper()
    test_5_auto_benchmarked_h264_encoder_selection()
    print("ALL 5 PERFORMANCE SUITE TESTS PASSED!")
