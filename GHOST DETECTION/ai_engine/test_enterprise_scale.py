"""Stress & Unit Tests for Enterprise 50-100+ Camera Scaling Architecture.

Verifies all 4 pillars:
  1. Compressed JPEG Ring Buffer (>90% RAM reduction vs raw BGR + transparent BGR decoding)
  2. PriorityCameraScheduler under 100-camera load (75 idle, 23 active, 2 alerting)
  3. True Multi-Camera Batch Inference (`fast_backend.py` OpenVINO async pool on 4 frames)
  4. Multi-Process Sharded Fleet Orchestrator (`fleet_worker.py` 100-camera planning & env isolation)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE_DIR))

from camera_adapter import LegacyCameraAdapter
from enterprise_scale import (
    TIER_ACTIVE,
    TIER_ALERT,
    TIER_IDLE,
    PriorityCameraScheduler,
    plan_camera_shards,
    recommended_batch_size,
)
from fleet_worker import FleetWorkerOrchestrator, parse_camera_lines


class EnterpriseScaleTests(unittest.TestCase):
    def test_1_compressed_jpeg_ring_buffer_saves_over_90pct_ram(self) -> None:
        cam_raw = LegacyCameraAdapter("dummy", pre_seconds=10, buffer_fps=8, compressed_buffer=False)
        cam_jpg = LegacyCameraAdapter("dummy", pre_seconds=10, buffer_fps=8, compressed_buffer=True, buffer_jpeg_quality=78)

        # Realistic noisy textured 1080p CCTV frame (gradient + shelf boxes)
        base = np.zeros((1080, 1920, 3), dtype=np.uint8)
        base[:, :, 0] = np.linspace(30, 180, 1920, dtype=np.uint8)[None, :]
        base[:, :, 1] = np.linspace(40, 160, 1080, dtype=np.uint8)[:, None]
        cv2.rectangle(base, (300, 200), (800, 900), (140, 120, 95), -1)
        cv2.rectangle(base, (1000, 250), (1600, 850), (90, 145, 130), -1)

        t0 = 1000.0
        for i in range(40):
            frame = base.copy()
            cv2.putText(frame, f"F{i}", (50 + i * 5, 100), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 3)
            ts = t0 + i * 0.25
            cam_raw._publish(frame, ts, ring=True)
            cam_jpg._publish(frame, ts, ring=True)

        raw_bytes = cam_raw.ring_buffer_bytes()
        jpg_bytes = cam_jpg.ring_buffer_bytes()
        savings_pct = 100.0 * (1.0 - jpg_bytes / float(max(1, raw_bytes)))
        self.assertGreater(savings_pct, 90.0, f"Expected >90% RAM reduction, got {savings_pct:.1f}%")

        # Snapshot transparently returns BGR uint8 frames matching timestamps
        snap = cam_jpg.snapshot_ring_buffer_before(t0 + 40 * 0.25, pre_seconds=5.0)
        self.assertGreaterEqual(len(snap), 10)
        self.assertIsInstance(snap[0][1], np.ndarray)
        self.assertEqual(snap[0][1].shape[:2], (360, 640))

    def test_2_priority_scheduler_100_cameras_focuses_alert_and_skips_idle(self) -> None:
        sched = PriorityCameraScheduler(idle_interval_sec=2.0, active_hold_sec=3.0, alert_boost_sec=10.0)
        static_frame = np.full((180, 320, 3), 90, dtype=np.uint8)
        moving_a = static_frame.copy()
        moving_b = static_frame.copy()
        cv2.rectangle(moving_b, (60, 40), (240, 160), (230, 230, 230), -1)

        # Warm up 100 cameras at t=100.0
        for i in range(100):
            sched.observe_frame(f"Kamera {i + 1}", static_frame, 100.0, person_count=(1 if i < 25 else 0))

        # Advance to t=105.0: cameras 1..2 alerting, 3..25 moving active, 26..100 empty idle!
        sched.boost_camera("Kamera 1", 105.0)
        sched.boost_camera("Kamera 2", 105.0)
        t_start = time.perf_counter()
        alert_hits = 0
        idle_hits = 0
        for step in range(15):
            now = 105.0 + step * 0.16
            ready = []
            for i in range(100):
                name = f"Kamera {i + 1}"
                if i < 25:
                    frm = moving_b if (step % 2 == 0) else moving_a
                    sched.observe_frame(name, frm, now, person_count=1)
                else:
                    sched.observe_frame(name, static_frame, now, person_count=0)
                ready.append((name, i))
            batch = sched.select_batch(ready, now, max_batch=8)
            for cname, idx in batch:
                if idx < 2:
                    alert_hits += 1
                elif idx >= 25:
                    idle_hits += 1
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        self.assertEqual(sched.camera_tier("Kamera 1"), TIER_ALERT)
        self.assertEqual(sched.camera_tier("Kamera 10"), TIER_ACTIVE)
        self.assertEqual(sched.camera_tier("Kamera 80"), TIER_IDLE)
        # Alerting cameras must get high-frequency priority (~every step)
        self.assertGreaterEqual(alert_hits, 20)
        # Idle cameras skipped massively instead of wasting AI cycles
        summ = sched.summary()
        self.assertGreater(summ["idle_skips"], 200)
        self.assertLess(elapsed_ms, 2500.0)
        self.assertEqual(recommended_batch_size(1, "openvino-320"), 1)
        self.assertEqual(recommended_batch_size(32, "openvino-320"), 4)
        self.assertEqual(recommended_batch_size(64, "cuda-tensorrt"), 16)

    def test_3_true_batch_inference_on_shipping_openvino_model(self) -> None:
        from fast_backend import load_yolo, predict, resolve_weights

        os.chdir(str(ENGINE_DIR))
        _, bk, _ = resolve_weights("yolo26n-pose.pt", target_imgsz=320)
        if bk == "missing":
            self.skipTest("OpenVINO pose model not present in test env")
        model, _, _, _ = load_yolo("yolo26n-pose.pt", target_imgsz=320)
        frames = [np.full((360, 640, 3), 60 + i * 20, dtype=np.uint8) for i in range(4)]
        out = predict(model, frames, imgsz=320, conf=0.25, half=False)
        self.assertEqual(len(out), 4)
        for res in out:
            self.assertEqual(res.orig_shape, (360, 640))

    def test_4_fleet_worker_100_camera_sharding_and_dry_run(self) -> None:
        lines = "\n".join(f"Reyon {i + 1} | rtsp://admin:pass@10.0.0.{(i % 200) + 10}:554/ch{i + 1}/sub" for i in range(100))
        cams = parse_camera_lines(lines)
        self.assertEqual(len(cams), 100)

        plan = plan_camera_shards(cams, shard_size=20, base_port=8081, compressed_ring_buffer=True)
        self.assertEqual(plan["total_cameras"], 100)
        self.assertEqual(plan["worker_count"], 5)
        self.assertEqual([s["camera_count"] for s in plan["shards"]], [20, 20, 20, 20, 20])
        self.assertEqual([s["port"] for s in plan["shards"]], [8081, 8082, 8083, 8084, 8085])
        # Compressed buffer keeps 100 cameras under ~2.5 GB total RAM (vs >11 GB raw)
        self.assertLess(plan["est_total_ram_gb"], 2.5)
        self.assertGreater(plan["est_raw_ram_gb"], 9.0)

        tmp = Path(tempfile.mkdtemp(prefix="ghost_fleet_test_"))
        cam_file = tmp / "cams100.txt"
        cam_file.write_text(lines, encoding="utf-8")

        orch = FleetWorkerOrchestrator(cams, shard_size=20, base_port=8081, data_root=tmp / "shards")
        env0 = orch.build_shard_env(orch.shards[0])
        self.assertEqual(env0["GHOST_PORT"], "8081")
        self.assertEqual(env0["GHOST_SHARD_MAX_CAMERAS"], "20")
        self.assertEqual(env0["GHOST_SHARD_CAMERA_NAME"], "Reyon 1")
        self.assertEqual(len(env0["GHOST_SHARD_EXTRA_CAMERAS"].splitlines()), 19)

        # The program itself takes over all twenty (the first one was written into a setting that nobody reads)
        start = (
            "import asyncio, sys; sys.path.insert(0, '.'); import server\n"
            "async def start():\n"
            "    async with server.lifespan(server.app):\n"
            "        print(*(source for source, _ in server.state.detector.config.camera_entries()), sep='\\n')\n"
            "asyncio.run(start())"
        )
        worker = subprocess.run(
            [sys.executable, "-c", start],
            cwd=str(ENGINE_DIR),
            env={**env0, "GHOST_NO_AUTOSTART": "1", "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
            check=True,
        )
        self.assertEqual([line for line in worker.stdout.splitlines() if line.startswith("rtsp")], [source for source, _ in cams[:20]])

        # CLI --dry-run outputs valid JSON plan
        proc = subprocess.run(
            [sys.executable, str(ENGINE_DIR / "fleet_worker.py"), "--cameras-file", str(cam_file), "--shard-size", "20", "--dry-run"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed["worker_count"], 5)
        self.assertEqual(parsed["total_cameras"], 100)


if __name__ == "__main__":
    unittest.main()
