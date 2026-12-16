"""Clip-level measurement of the LIVE alarm path (mode="pose", the shipped YOLO26n-pose model).

Each clip runs through `ShopliftingDetector._analyze_frame` exactly like the Video Test Lab
(`video_lab.py`): every 2nd frame analysed, frames wider than 960 px downscaled, video time as the
frame clock. A clip counts as "alarm" when the detector raised at least one alert. No shelf zone is
drawn, so the numbers are the out-of-the-box floor, not a calibrated store.

Usage:
  python canli_yol_olcum.py --set kisa=<dir>/shoplifting:<dir>/normal --set sd2=<pos>:<neg> --per-class 40
  python canli_yol_olcum.py --set kisa=... --sensitivity 0.50 --out rapor.json
  python canli_yol_olcum.py --set kisa=... --gate-scores --out egri.json

--gate-scores: the gate never confirms (threshold above 1), every candidate's gate probability is
recorded instead. A clip then alarms at threshold t exactly when its highest score is >= t, so one
run yields the whole catch / false-alarm curve without one alarm's cooldown hiding later candidates.
Alerts that still fire in this mode come from paths that bypass the gate and are reported apart.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

ENGINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE_DIR))

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}


def _clips(folder: Path) -> List[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)


def _run_clip(args: Tuple[str, float, bool, Any]) -> Dict[str, Any]:
    clip, sensitivity, gate_scores, shelves = args
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    # Never touch the real data folder (incidents, alerts.db, calibration): one throwaway root per worker.
    if "GHOST_DATA_DIR" not in os.environ:
        os.environ["GHOST_DATA_DIR"] = tempfile.mkdtemp(prefix="ghost_olcum_")
    # A/B a different shoplifting-crop model without touching the shipped one (env reaches every worker).
    shop_dir = os.environ.get("GHOST_MEASURE_SHOP_MODEL", "").strip()
    if shop_dir:
        import fast_backend as fb

        if not getattr(fb, "_measure_shop_patched", False):
            orig_rw = fb.resolve_weights

            def _rw(model_path: str, target_imgsz: Any = None) -> Any:
                if Path(str(model_path)).name.startswith("shoplifting_model"):
                    return shop_dir, "openvino", False
                return orig_rw(model_path, target_imgsz=target_imgsz)

            fb.resolve_weights = _rw
            fb._measure_shop_patched = True
    import cv2

    from detector import DetectorConfig, ShopliftingDetector
    from detector_models import PersonTracker
    from pipeline_utils import LightweightBoxPropagator

    cap = cv2.VideoCapture(clip)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 25.0
    alerts: List[float] = []
    reasons: List[str] = []
    scores: List[float] = []
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        cfg = DetectorConfig(
            source=clip,
            camera_name="Olcum",
            mode="pose",
            sensitivity=sensitivity,
            process_every_n=1,
            cooldown_seconds=8.0,
            motion_gate=False,
            save_face_crops=False,
            clip_pre_seconds=2,
            clip_post_seconds=2,
            alerts_dir=str(Path(td) / "alerts"),
        )
        cur = {"sec": 0.0}
        def _on_alert(ev: Dict[str, Any]) -> None:
            alerts.append(round(cur["sec"], 1))
            reasons.append(str(ev.get("reason", "")))

        det = ShopliftingDetector(cfg, on_alert=_on_alert)
        det._load_models_async()
        gate = det.alarm_gate
        if gate_scores and gate is not None:
            prob = gate.prob

            def _recording_prob(x: Any) -> float:
                p = prob(x)
                scores.append(round(float(p), 4))
                return p

            gate.prob = _recording_prob
            gate.threshold_for = lambda _s: 2.0
        det._active_camera_name = "Olcum"
        # In memory only: the drawn shelf runs for this camera (never written to shelves.json).
        det.shelves = {"Olcum": shelves} if shelves else {}
        tracker = PersonTracker(max_missed=20)
        det._active_propagator = LightweightBoxPropagator(max_extrapolate_sec=0.75)
        det._temporal_worker.start()
        stride = max(1, min(2, int(round(fps / 15.0))))
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    break
                idx += 1
                cur["sec"] = idx / fps
                if idx != 1 and idx % stride:
                    continue
                h, w = frame.shape[:2]
                work = frame if w <= 960 else cv2.resize(frame, (960, max(2, round(h * 960.0 / w))), interpolation=cv2.INTER_AREA)
                det._analyze_frame(work, tracker=tracker, frame_ts=cur["sec"], raw_frame=frame)
            # Alarm gate holds a candidate ~1 s for the post-context; feed nothing, just let it settle.
            time.sleep(0.3)
        finally:
            cap.release()
            det.stop()
    return {
        "clip": clip,
        "alarm": bool(alerts),
        "alert_secs": alerts,
        "alert_reasons": reasons,
        "gate_scores": scores,
        "gate_max": max(scores) if scores else 0.0,
        "frames": idx,
        "sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Canli pose yolu klip bazli olcum")
    ap.add_argument("--set", action="append", required=True, help="ad=hirsizlik_klasoru:normal_klasoru (normal birden fazla ise ; ile)")
    ap.add_argument("--per-class", type=int, default=0, help="Sinif basina rastgele klip (0 = hepsi)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sensitivity", type=float, default=0.65)
    # Each worker holds every live model (~0.5 GB idle, several GB once stage-2 loads): keep this small.
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gate-scores", action="store_true", help="Kapi hic onaylamaz, her adayin kapi skorunu kaydeder (esik egrisi)")
    ap.add_argument("--shelves", default="", help="Normalize raf poligonlari JSON dosyasi ([[[x, y], ...], ...]); verilmezse raf cizilmemis kabul edilir")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    jobs: List[Tuple[str, str, str]] = []  # (set, label, clip)
    for spec in args.set:
        name, dirs = spec.split("=", 1)
        pos_dir, neg_dirs = dirs.split(":", 1)
        groups = {"hirsizlik": _clips(Path(pos_dir)), "normal": [c for d in neg_dirs.split(";") for c in _clips(Path(d))]}
        rng = random.Random(args.seed)
        for label, clips in groups.items():
            if args.per_class and len(clips) > args.per_class:
                clips = sorted(rng.sample(clips, args.per_class))
            jobs.extend((name, label, str(c)) for c in clips)

    shelves = json.loads(Path(args.shelves).read_text(encoding="utf-8")) if args.shelves else None
    print(f"{len(jobs)} klip, {args.workers} isci, hassasiyet {args.sensitivity}, raf poligonu {len(shelves) if shelves else 0}", flush=True)
    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for (name, label, _), res in zip(jobs, pool.map(_run_clip, [(c, args.sensitivity, args.gate_scores, shelves) for _, _, c in jobs])):
            res.update(set=name, label=label)
            results.append(res)
            print(f"[{len(results)}/{len(jobs)}] {name} {label:9s} alarm={int(res['alarm'])} gate_max={res['gate_max']:.3f} {Path(res['clip']).name}", flush=True)

    summary: Dict[str, Any] = {}
    for name in dict.fromkeys(r["set"] for r in results):
        rs = [r for r in results if r["set"] == name]
        pos = [r for r in rs if r["label"] == "hirsizlik"]
        neg = [r for r in rs if r["label"] == "normal"]
        tp, fp = sum(r["alarm"] for r in pos), sum(r["alarm"] for r in neg)
        summary[name] = {
            "hirsizlik": len(pos),
            "normal": len(neg),
            "yakalama": f"{tp}/{len(pos)}",
            "yakalama_pct": round(100.0 * tp / max(1, len(pos)), 1),
            "normalde_alarm": f"{fp}/{len(neg)}",
            "normalde_alarm_pct": round(100.0 * fp / max(1, len(neg)), 1),
            "kesinlik_pct": round(100.0 * tp / max(1, tp + fp), 1),
        }
    if args.gate_scores:
        for name in summary:
            rs = [r for r in results if r["set"] == name]
            curve = []
            for t in [round(0.05 * i, 2) for i in range(1, 20)]:
                tp = sum(1 for r in rs if r["label"] == "hirsizlik" and (r["gate_max"] >= t or r["alarm"]))
                fp = sum(1 for r in rs if r["label"] == "normal" and (r["gate_max"] >= t or r["alarm"]))
                curve.append({"esik": t, "yakalama": tp, "normalde_alarm": fp})
            summary[name]["kapi_disi_alarm"] = sum(1 for r in rs if r["alarm"])
            summary[name]["esik_egrisi"] = curve
    report = {"model": "yolo26n-pose (canli pose yolu)", "shop_model": os.environ.get("GHOST_MEASURE_SHOP_MODEL", "shipped"), "sensitivity": args.sensitivity, "shelves": shelves, "seed": args.seed, "ozet": summary, "klipler": results}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Rapor: {args.out}")


if __name__ == "__main__":
    main()
