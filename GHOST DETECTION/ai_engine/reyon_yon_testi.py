"""Test shelf-to-pocket vs pocket-to-shelf direction logic with a drawn shelf ROI.

1) Deterministic sequence check on _evaluate_shelf_to_pocket:
   - shelf -> pocket: reaches SHELF_TOUCH and accumulates suspicion (alarm)
   - pocket -> shelf: enters PLACING (no alarm) and resets after hand leaves both
2) Long-clip video test with an explicit drawn shelf ROI (in-memory only; does
   not touch shelves.json), logging stage transitions and alarms.

Usage:
  python reyon_yon_testi.py
  python reyon_yon_testi.py --video path/to/long_clip.mp4 --shelf 0.05,0.15,0.45,0.85
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE_DIR))

from detector import (
    DetectorConfig,
    KP_L_HIP,
    KP_L_SHOULDER,
    KP_L_WRIST,
    KP_R_HIP,
    KP_R_SHOULDER,
    KP_R_WRIST,
    PersonTracker,
    PersonTrackState,
    ShopliftingDetector,
)


def _make_kps(wrist_x: float, wrist_y: float) -> tuple[np.ndarray, np.ndarray]:
    kps = np.zeros((17, 2), dtype=np.float32)
    confs = np.zeros(17, dtype=np.float32)
    # Person centered at x=300, y=200..400 (bbox 250..350, 150..450 -> bw=100, bh=300)
    pts = {
        KP_L_SHOULDER: (280.0, 200.0),
        KP_R_SHOULDER: (320.0, 200.0),
        KP_L_HIP: (285.0, 320.0),
        KP_R_HIP: (315.0, 320.0),
        KP_L_WRIST: (wrist_x, wrist_y),
        KP_R_WRIST: (335.0, 270.0),
    }
    for idx, (x, y) in pts.items():
        kps[idx] = (x, y)
        confs[idx] = 0.90
    return kps, confs


def verify_direction_unit() -> dict:
    det = ShopliftingDetector(DetectorConfig())
    bbox = (250, 150, 350, 450)
    shelf = (100, 150, 265, 380)  # Left side of person (x <= 265, dx > 0.34 from tcx=300)

    # Case 1: Shelf -> Pocket (should raise suspicion / SHELF_TOUCH)
    st_theft = PersonTrackState(track_id=1)
    t = 100.0
    for _ in range(4):
        kps, cf = _make_kps(240.0, 240.0)  # in shelf (dx=0.60 > 0.34)
        det._evaluate_shelf_to_pocket(st_theft, kps, cf, bbox, shelf, t, shelf_ready=True)
        t += 0.25
    stage_after_shelf = st_theft.stage
    for _ in range(6):
        kps, cf = _make_kps(300.0, 290.0)  # at pocket (dx=0.0 < 0.22, dy=0.10 in (-0.08,0.38))
        det._evaluate_shelf_to_pocket(st_theft, kps, cf, bbox, shelf, t, shelf_ready=True)
        t += 0.25
    theft_score = round(st_theft.suspicion_score, 3)

    # Case 2: Pocket -> Shelf (should enter PLACING, suspicion = 0.0, then reset after quiet)
    st_place = PersonTrackState(track_id=2)
    t = 200.0
    for _ in range(3):
        kps, cf = _make_kps(300.0, 290.0)  # pocket first
        det._evaluate_shelf_to_pocket(st_place, kps, cf, bbox, shelf, t, shelf_ready=True)
        t += 0.25
    origin_pocket = st_place.hand_origin
    for _ in range(3):
        kps, cf = _make_kps(240.0, 240.0)  # then shelf
        det._evaluate_shelf_to_pocket(st_place, kps, cf, bbox, shelf, t, shelf_ready=True)
        t += 0.25
    stage_placing = st_place.stage
    place_score = round(st_place.suspicion_score, 3)

    # Leave both zones for 12 frames -> must reset to IDLE and hand_origin=""
    for _ in range(12):
        kps, cf = _make_kps(328.0, 240.0)  # neither shelf nor pocket (dx=0.28)
        det._evaluate_shelf_to_pocket(st_place, kps, cf, bbox, shelf, t, shelf_ready=True)
        t += 0.25

    ok = (
        stage_after_shelf == "SHELF_TOUCH"
        and theft_score >= 0.50
        and origin_pocket == "pocket"
        and stage_placing == "PLACING"
        and place_score == 0.0
        and st_place.stage == "IDLE"
        and st_place.hand_origin == ""
    )
    return {
        "unit_ok": ok,
        "reyon_sonra_cep": {"stage": stage_after_shelf, "suspicion_score": theft_score},
        "cep_sonra_reyon": {
            "origin": origin_pocket,
            "stage": stage_placing,
            "suspicion_score": place_score,
            "reset_stage": st_place.stage,
            "reset_origin": st_place.hand_origin,
        },
    }


def run_long_clip_test(video_path: Path, shelf_roi: tuple[float, float, float, float], mode: str = "custom") -> dict:
    cfg = DetectorConfig(
        model_path=str(ENGINE_DIR / ("yolov8n-pose.pt" if mode == "pose" else "shoplifting_model.pt")),
        pose_model_path=str(ENGINE_DIR / "yolov8n-pose.pt"),
        object_model_path=str(ENGINE_DIR / "yolov8n.pt"),
        mode=mode,
        imgsz=480,
        sensitivity=0.65,
        alerts_dir="/tmp/ghost_reyon_test_alerts",
    )
    det = ShopliftingDetector(cfg)
    det._load_models_async()
    if det.model is None:
        raise SystemExit(det.stats.get("error") or "model yuklenemedi")

    cam_name = f"test_{video_path.stem}"
    det._active_camera_name = cam_name
    det.shelves[cam_name] = [float(v) for v in shelf_roi]  # in-memory only

    alerts: list[dict] = []
    det._emit_alert = lambda frame, bbox, confidence, reason, track_id: (
        alerts.append({"track_id": track_id, "conf": round(float(confidence), 3), "reason": reason}) or {}
    )

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    step = max(1, int(round(fps / 4.0)))
    tracker = PersonTracker()
    stages_seen: set[str] = set()
    origins_seen: set[str] = set()
    frames = 0
    idx = 0
    while frames < 200:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step:
            idx += 1
            continue
        idx += 1
        frames += 1
        h, w = frame.shape[:2]
        if w > 960:
            frame = cv2.resize(frame, (960, int(h * (960.0 / w))))
        det._analyze_frame(frame, tracker=tracker)
        for st in det.tracks.values():
            if st.stage:
                stages_seen.add(st.stage)
            if st.hand_origin:
                origins_seen.add(st.hand_origin)
    cap.release()

    return {
        "video": video_path.name,
        "mode": mode,
        "shelf_roi": list(shelf_roi),
        "frames": frames,
        "alerts": len(alerts),
        "stages_seen": sorted(stages_seen),
        "origins_seen": sorted(origins_seen),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="", help="Uzun klip yolu (bos ise gercek_kamera ornekleri denenir)")
    parser.add_argument("--shelf", default="0.05,0.12,0.48,0.88", help="x1,y1,x2,y2 normalize reyon bandi")
    parser.add_argument("--mode", default="custom", choices=["custom", "pose"])
    args = parser.parse_args()

    unit = verify_direction_unit()
    print("YON_BIRIM_TESTI:", json.dumps(unit, ensure_ascii=False))
    if not unit["unit_ok"]:
        raise SystemExit("Yon birim testi basarisiz!")

    roi = tuple(float(v) for v in args.shelf.split(","))
    if args.video:
        res = run_long_clip_test(Path(args.video), roi, mode=args.mode)
        print("UZUN_KLIP_TESTI:", json.dumps(res, ensure_ascii=False))
    else:
        default_dir = ENGINE_DIR / "gercek_kamera"
        for sub in ("shoplifting/shoplifting-1.mp4", "normal/normal-1.mp4"):
            vp = default_dir / sub
            if vp.is_file():
                res = run_long_clip_test(vp, roi, mode=args.mode)
                print("UZUN_KLIP_TESTI:", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
