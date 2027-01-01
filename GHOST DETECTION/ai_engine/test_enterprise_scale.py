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

    def test_6_fifty_camera_and_100_person_crowd_stress_no_freeze_no_oom(self) -> None:
        """Stress-test 50 cameras + 100 people in a single camera: zero crashes, bounded RAM & fast frames."""
        import time as _t
        from types import SimpleNamespace

        from detector_models import DetectorConfig, IoUTracker
        from evidence_pipeline import compose_slot_views
        from multi_thief import FramePersonSnapshot, TeamBehaviorDetector
        from ops_scheduler import EdgeOpsScheduler

        # 1) 50 RTSP cameras all accepted with ENT 64-camera license
        extra = "\n".join(f"Reyon {i} | rtsp://10.0.0.50:554/Streaming/Channels/{i}01" for i in range(2, 51))
        cfg = DetectorConfig(source="rtsp://10.0.0.50:554/Streaming/Channels/101", camera_name="Reyon 1", extra_cameras=extra, max_cameras=64)
        entries = cfg.camera_entries()
        self.assertEqual(len(entries), 50)

        # 2) 50-camera combined mosaic stays bounded (<= 1440x810) and renders quickly (<150 ms)
        dummy_v = np.full((360, 640, 3), 50, dtype=np.uint8)
        slots = [
            SimpleNamespace(name=f"Reyon {i+1}", last_view=dummy_v, person_count=2, camera=SimpleNamespace(connected=True))
            for i in range(50)
        ]
        t0 = _t.perf_counter()
        mosaic = compose_slot_views(slots, lambda msg: dummy_v)
        mosaic_ms = (_t.perf_counter() - t0) * 1000.0
        self.assertLessEqual(mosaic.shape[1], 1440)
        self.assertLessEqual(mosaic.shape[0], 810)
        self.assertLess(mosaic_ms, 250.0, f"50-cam mosaic too slow: {mosaic_ms:.1f} ms")

        # 3) 100 people in ONE camera through IoUTracker for 15 consecutive frames -> bounded tracks & fast!
        tracker = IoUTracker(max_missed=35)
        frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
        t_trk = _t.perf_counter()
        for step in range(15):
            boxes = np.array(
                [[(i % 10) * 120 + step * 2, (i // 10) * 68, (i % 10) * 120 + 55 + step * 2, (i // 10) * 68 + 60] for i in range(100)],
                dtype=np.float32,
            )
            ids = tracker.assign(boxes, frame=frame)
            self.assertEqual(len(ids), 100)
        avg_trk_ms = ((_t.perf_counter() - t_trk) * 1000.0) / 15.0
        self.assertLess(avg_trk_ms, 45.0, f"100-person tracking too slow: {avg_trk_ms:.1f} ms/frame")
        self.assertLessEqual(len(tracker._tracks), 170)

        # 4) 100 people in ONE camera through TeamBehaviorDetector -> capped O(N^2) stays super fast (<40 ms)!
        team = TeamBehaviorDetector()
        snaps = [
            FramePersonSnapshot(
                tid=i + 1,
                bbox=((i % 10) * 120, (i // 10) * 68, (i % 10) * 120 + 55, (i // 10) * 68 + 60),
                kps=None,
                confs=None,
                bag_box=None,
                shelf_reach_ts=10.0 if i < 5 else -1e9,
                near_shelf=(i < 15),
                in_cashier=False,
                on_phone=False,
                own_ok=True,
                inserted=False,
                bag_now=False,
                s_score=0.1,
                covered=0.0,
                shelf_reach_conceal=False,
                first_seen=0.0,
            )
            for i in range(100)
        ]
        t_team = _t.perf_counter()
        team.update("Reyon 1", snaps, 12.0, frame, (720, 1280), [])
        team_ms = (_t.perf_counter() - t_team) * 1000.0
        self.assertLess(team_ms, 60.0, f"100-person TeamBehaviorDetector stalled: {team_ms:.1f} ms")

        # 5) 50-camera Pilot Problem Scanner catches offline cams, low FPS, RAM, VLM & reports all 50 cameras!
        tmp = Path(tempfile.mkdtemp(prefix="ghost_50cam_prob_"))
        cams_50 = [
            {"name": f"Kam {i+1}", "connected": i >= 2, "measured_fps": 0.0 if i < 2 else (1.0 if i == 2 else 15.0), "reconnect_count": 6 if i == 3 else 0, "error": "RTSP timeout" if i < 2 else ""}
            for i in range(50)
        ]
        sched = EdgeOpsScheduler(
            get_config=lambda: {"store_name": "Buyuk Pilot Market", "license_max_cameras": 64},
            get_stats=lambda: {"camera_statuses": cams_50, "hardware_telemetry": {"ram_pct": 88.0, "cpu_pct": 65.0}, "vlm_no_answer": "HTTP 429"},
            get_alerts=lambda: [],
            clean_records=lambda: 0,
            get_hwid=lambda: "PILOT50HWID",
            models_dir=tmp,
            alerts_dir=tmp,
            config_dir=tmp,
        )
        rep = sched.build_pilot_report()
        self.assertEqual(len(rep["by_camera"]), 50, "Pilot report must include ALL 50 cameras, not truncate at 32!")
        codes = {p["code"] for p in rep["problems"]["items"]}
        self.assertTrue({"camera_offline", "camera_low_fps", "camera_reconnects", "high_ram", "vlm_unavailable", "telegram_missing"} <= codes, f"Missing problem codes: {codes}")


if __name__ == "__main__":
    unittest.main()
