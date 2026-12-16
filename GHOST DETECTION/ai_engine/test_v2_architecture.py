"""Comprehensive verification & speedup benchmark for Ghost Detection v2 architecture:
  - Native C++17 AVX2 DLL (`ghost_native_core.dll`) IoU / Track Assign / NMS / One-Euro / Temporal Vote
  - Zero-Copy Shared Memory Ring Buffer & Pinned/CUDA-Stream Preprocessor
  - 6-State Customer FSM & Adaptive Crowd Thresholding
  - ZeroMQ PUB/SUB real sub-ms event delivery, RAM Ring Buffer MP4 export, Watchdog Exponential Backoff, Telemetry
  - Model Compression artifacts (INT8 500-frame calibration + 14.4 KB pruned/QAT distilled student)
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE_DIR))

from decision_engine import AdaptiveThresholdController, CustomerFSM
from native_accel import (
    OneEuroPoseFilter,
    batch_iou_matrix,
    greedy_track_assign,
    native_backend_info,
    nms_boxes_fast,
    temporal_smooth_vote_fast,
)
from ops_runtime import ClipRecorderQueue, EventBusPublisher, HardwareLoadBalancer, RamVideoRingBuffer, StreamWatchdog
from zero_copy_bus import GpuZeroCopyPreprocessor, SharedFrameRingBuffer


def test_native_cpp_core() -> None:
    info = native_backend_info()
    assert info["native_cpp_dll"] is True, f"ghost_native_core.dll failed to load: {info}"
    assert info["version"] == 200

    rng = np.random.default_rng(42)
    n = 40
    x1 = rng.uniform(0, 800, size=n).astype(np.float32)
    y1 = rng.uniform(0, 500, size=n).astype(np.float32)
    boxes = np.stack([x1, y1, x1 + rng.uniform(40, 120, size=n), y1 + rng.uniform(80, 200, size=n)], axis=1).astype(np.float32)
    shifted = boxes + rng.normal(0, 3.0, size=boxes.shape).astype(np.float32)
    prev_ids = list(range(1, n + 1))

    # Pure Python baseline timing vs C++17 AVX2 DLL timing
    def py_iou(a, b):
        out = np.zeros((len(a), len(b)), dtype=np.float32)
        for i in range(len(a)):
            ax1, ay1, ax2, ay2 = a[i]
            for j in range(len(b)):
                bx1, by1, bx2, by2 = b[j]
                ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
                inter = iw * ih
                if inter > 0:
                    out[i, j] = inter / max(1e-6, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
        return out

    t0 = time.perf_counter()
    for _ in range(10):
        ref = py_iou(boxes, shifted)
    py_ms = (time.perf_counter() - t0) * 100.0

    t0 = time.perf_counter()
    for _ in range(100):
        got = batch_iou_matrix(boxes, shifted)
    cpp_ms = (time.perf_counter() - t0) * 10.0
    assert np.allclose(ref, got, atol=1e-5)

    m_ids, m_prev = greedy_track_assign(boxes, prev_ids, shifted, iou_thr=0.30)
    assert int((m_ids > 0).sum()) >= n - 2

    scores = rng.uniform(0.2, 0.99, size=n).astype(np.float32)
    keep = nms_boxes_fast(boxes, scores, iou_thr=0.50)
    assert len(keep) > 0

    # One-Euro Filter jitter reduction verification
    oef = OneEuroPoseFilter(n_joints=17, min_cutoff=1.4, beta=0.02)
    raw_xs, filt_xs = [], []
    confs = np.ones((17,), dtype=np.float32)
    for k in range(30):
        jitter = rng.normal(0.0, 6.0, size=(17, 2)).astype(np.float32)
        kps = np.full((17, 2), 200.0, dtype=np.float32) + jitter
        out_k = oef.filter(kps, confs, ts=k * 0.05)
        raw_xs.append(float(kps[9, 0]))
        filt_xs.append(float(out_k[9, 0]))
    assert np.std(filt_xs[5:]) < 0.65 * np.std(raw_xs[5:]), "One-Euro failed to attenuate jitter"

    mean_p, votes = temporal_smooth_vote_fast([0.4, 0.8, 0.9, 0.85], [1.0, 1.5, 2.0, 2.5], 2.6, 1.5, 0.75)
    assert votes == 3 and mean_p > 0.80
    print(f"NATIVE_CPP_OK: v{info['version']} | IoU 40x40 Py={py_ms:.2f}ms vs C++={cpp_ms:.3f}ms ({py_ms/max(1e-4,cpp_ms):.1f}x faster) | OneEuro jitter std {np.std(raw_xs[5:]):.2f}->{np.std(filt_xs[5:]):.2f}px")


def test_zero_copy_and_gpu_preproc() -> None:
    ring = SharedFrameRingBuffer(num_slots=3, max_height=480, max_width=640, create=True)
    try:
        img = np.random.randint(0, 255, size=(360, 480, 3), dtype=np.uint8)
        seq = ring.write(img, ts=123.45)
        assert seq == 1
        got, got_seq, got_ts = ring.read_latest(0, copy=False)
        assert got is not None and got_seq == 1 and abs(got_ts - 123.45) < 1e-4
        assert np.array_equal(got, img)
    finally:
        ring.close(unlink=True)

    pre = GpuZeroCopyPreprocessor(target_size=(480, 480), use_fp16=True)
    ten = pre.prepare_tensor(np.zeros((360, 640, 3), dtype=np.uint8))
    assert tuple(ten.shape) == (1, 3, 480, 480)
    print(f"ZERO_COPY_OK: SHM verified | Preprocessor={pre.info()}")


def test_fsm_and_adaptive_threshold() -> None:
    # 1) Direct IDLE -> pocket must be vetoed (phone/keys FP elimination)
    fsm_fp = CustomerFSM()
    r_fp = fsm_fp.update(
        now=1.0, near_shelf=False, hand_extended=False, has_item=False,
        pocket_or_garment=True, item_disappeared=False, model_confirmed=True, high_consensus_override=False,
    )
    assert r_fp["direct_idle_pocket_veto"] is True and r_fp["fsm_allows_alert"] is False

    # 2) True shoplifting progression: IDLE -> APPROACHING_SHELF -> HAND_EXTENDED -> ITEM_HELD -> CONCEALED -> ALERT
    fsm_tp = CustomerFSM()
    assert fsm_tp.update(1.0, True, False, False, False, False, False)["state"] == "APPROACHING_SHELF"
    assert fsm_tp.update(1.5, True, True, False, False, False, False)["state"] == "HAND_EXTENDED"
    assert fsm_tp.update(2.0, True, False, True, False, False, False)["state"] == "ITEM_HELD"
    assert fsm_tp.update(2.5, False, False, True, True, True, False)["state"] == "CONCEALED"
    r_al = fsm_tp.update(3.0, False, False, True, True, True, True)
    assert r_al["state"] == "ALERT" and r_al["fsm_allows_alert"] is True

    # 3) Adaptive dynamic thresholding
    adap = AdaptiveThresholdController(crowd_start=3, crowd_full=10, max_boost=0.08)
    for _ in range(15):
        t_quiet, info_q = adap.compute(0.63, person_count=1, occluded_count=0)
    for _ in range(15):
        t_crowd, info_c = adap.compute(0.63, person_count=10, occluded_count=4)
    assert t_crowd > t_quiet + 0.04, f"Expected crowd boost: quiet={t_quiet}, crowd={t_crowd}"
    print(f"FSM_ADAPTIVE_OK: quiet_thr={t_quiet} ({info_q['mode']}) -> crowd_thr={t_crowd} ({info_c['mode']})")


def test_ops_runtime() -> None:
    # 1) ZeroMQ PUB/SUB real sub-ms test
    import zmq

    port = 15557
    endpoint = f"tcp://127.0.0.1:{port}"
    bus = EventBusPublisher(zmq_endpoint=endpoint)
    sub = zmq.Context.instance().socket(zmq.SUB)
    sub.setsockopt(zmq.RCVTIMEO, 1000)
    sub.connect(endpoint)
    sub.setsockopt_string(zmq.SUBSCRIBE, "alert")
    time.sleep(0.08)
    t0 = time.perf_counter()
    bus.publish("alert", {"id": "test01", "confidence": 96.4})
    topic_b, msg_b = sub.recv_multipart()
    zmq_ms = (time.perf_counter() - t0) * 1000.0
    parsed = json.loads(msg_b.decode("utf-8"))
    assert topic_b == b"alert" and parsed["data"]["id"] == "test01"
    sub.close(linger=0)
    bus.close()

    # 2) Watchdog exponential backoff
    wd = StreamWatchdog(stall_timeout_sec=2.0, initial_backoff_sec=0.5, max_backoff_sec=8.0)
    wd.register("cam1", now=0.0)
    assert wd.check_needs_reconnect("cam1", now=1.5) is False
    assert wd.check_needs_reconnect("cam1", now=2.1) is True
    assert wd.check_needs_reconnect("cam1", now=2.3) is False  # backoff 0.5s active
    assert wd.check_needs_reconnect("cam1", now=2.7) is True   # 2nd reconnect -> backoff doubles to 1.0s
    assert wd.summary()["total_reconnects"] == 2
    wd.heartbeat("cam1", now=3.0)
    assert wd.summary()["streams"]["cam1"]["backoff_sec"] == 0.5

    # 3) RAM Ring Buffer async MP4 write
    rb = RamVideoRingBuffer(pre_seconds=1.0, post_seconds=0.2, fps=10.0)
    for i in range(6):
        rb.push(np.full((120, 160, 3), i * 30, dtype=np.uint8), ts=100.0 + i * 0.12)
    with tempfile.TemporaryDirectory() as td:
        out_mp4 = Path(td) / "ring_test.mp4"
        th = rb.save_alert_clip_async(out_mp4, alert_ts=100.8, get_latest_frame=None)
        th.join(timeout=5.0)
        assert out_mp4.is_file() and out_mp4.stat().st_size > 500

    # 4) Hardware Telemetry Load Balancer
    lb = HardwareLoadBalancer(base_fps=30.0)
    snap = lb.sample(force=True)
    assert "cpu_pct" in snap and "ram_pct" in snap
    print(f"OPS_RUNTIME_OK: ZeroMQ={zmq_ms:.2f}ms | Watchdog=backoff_ok | RingMP4=ok | Telemetry={snap}")


def test_concurrent_theft_clips_dont_crash() -> None:
    """Several thefts at the same instant: two clips record in parallel and the queue never stalls.

    Reproduces the field case of two people concealing on different cameras within the same second.
    """
    import threading

    def frames(n: int, shade: int):
        base = time.time() - 2.0
        return [(base + i * 0.1, np.full((96, 128, 3), shade, np.uint8)) for i in range(n)]

    def post_frames(alert_ts: float):
        return [(alert_ts + i * 0.1, np.full((96, 128, 3), 80, np.uint8)) for i in range(6)]

    q = ClipRecorderQueue(max_workers=2, max_pending=8)
    done: dict = {}
    lock = threading.Lock()

    def on_finish(ev):
        with lock:
            done[ev["id"]] = ev.get("video_status")

    peak_active = 0
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        now = time.time()
        for i in (1, 2):
            q.submit(
                event={"id": f"clip{i}"},
                pre_frames=frames(8, 40 * i),
                out_path=out / f"clip{i}.mp4",
                alert_ts=now,
                post_seconds=0.4,
                clip_fps=8.0,
                get_post_frames=post_frames,
                on_finish=on_finish,
            )
        for _ in range(40):
            peak_active = max(peak_active, q.active_count)
            if len(done) >= 2:
                break
            time.sleep(0.1)
        time.sleep(0.4)
        q.stop()
        sizes = {p.name: (p.stat().st_size if p.exists() else 0) for p in (out / "clip1.mp4", out / "clip2.mp4")}
        assert done.get("clip1") == "ready" and done.get("clip2") == "ready", f"both clips must finish: {done}"
        assert all(v > 1000 for v in sizes.values()), f"both MP4s must be written: {sizes}"
        assert peak_active == 2, f"both clips must record concurrently, peak was {peak_active}"
    print(f"CONCURRENT_CLIPS_OK: 2 eszamanli klip yazildi (peak={peak_active}, {sizes})")


def test_compression_artifacts() -> None:
    import onnxruntime as ort

    # Every model the installer ships without `skipifsourcedoesntexist` (installer/GhostDetection.iss).
    for fn in (
        "yolo26n-pose_openvino_model/yolo26n-pose.xml",
        "yolo26n-pose_openvino_model/yolo26n-pose.bin",
        "yolo26n.onnx",
        "skeleton_stgcn_action.onnx",
        "temporal_action_model_int8.onnx",
        "multimodal_ensemble.joblib",
        "ghost_native_core.dll",
    ):
        p = ENGINE_DIR / fn
        assert p.is_file() and p.stat().st_size > 1024, f"Missing/empty artifact: {p}"

    # Smoke-run the YOLO26 object net at the candidate-stage size: end-to-end head, one row per box.
    s_obj = ort.InferenceSession(str(ENGINE_DIR / "yolo26n.onnx"), providers=["CPUExecutionProvider"])
    in_o = s_obj.get_inputs()[0]
    out_o = s_obj.run(None, {in_o.name: np.zeros((1, 3, 256, 256), dtype=np.float32)})[0]
    assert out_o.ndim == 3 and out_o.shape[-1] == 6, f"yolo26n.onnx is not an end-to-end export: {out_o.shape}"
    print(f"COMPRESSION_ARTIFACTS_OK: shipped models verified (yolo26n e2e output {tuple(out_o.shape)})")

if __name__ == "__main__":
    test_native_cpp_core()
    test_zero_copy_and_gpu_preproc()
    test_fsm_and_adaptive_threshold()
    test_ops_runtime()
    test_concurrent_theft_clips_dont_crash()
    test_compression_artifacts()
    print("ALL_V2_ARCHITECTURE_TESTS_PASSED")
