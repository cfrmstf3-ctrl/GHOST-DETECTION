"""Stratified multi-dataset benchmark & leak-free CPU fusion calibration on `paket_5000`.

Samples balanced short + long CCTV clips from all 7 downloaded datasets:
  - kisa_klipler (short)
  - sd2_uzun (LONG)
  - dcsass_shoplifting (short CCTV)
  - shop_dataset (medium/long store)
  - s3_cctv (unseen store CCTV)
  - ucf_uzun (LONG full-length surveillance)
  - dcsass_ek (extra CCTV)

Splits strictly by camera group into:
  - Calibration split (50% of cameras) -> fits `fusion_weights.json` (<1s CPU)
  - Unseen Holdout Test split (50% of cameras) -> measures TRUE leak-free accuracy!
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2

from calibrate_fusion import calibrate_records, compute_metrics
from detector import DetectorConfig, PersonTracker, ShopliftingDetector
from fast_backend import predict
from fusion_engine import FEATURE_NAMES, FusionScorer
from pipeline_utils import FramePreprocessor

ENGINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = ENGINE_DIR.parents[1]
PAKET_ROOT = REPO_ROOT / "test_videolar" / "paket_5000"


def label_of(path: Path) -> str:
    name = path.parent.name.lower()
    if "normal" in name or "see" in name:
        return "normal"
    return "shoplifting"


def cam_group(grp: str, path: Path) -> str:
    stem = path.stem
    m = re.match(r"^(.+)_\d+$", stem)
    return f"{grp}::{m.group(1) if m else stem}"


def sample_clips(per_group_class: int, include_ucf: bool = False, seed: int = 42) -> List[Tuple[str, Path, str]]:
    rng = random.Random(seed)
    chosen: List[Tuple[str, Path, str]] = []
    groups = [
        ("kisa_klipler", per_group_class),
        ("sd2_uzun", per_group_class),
        ("dcsass_shoplifting", per_group_class),
        ("shop_dataset", per_group_class),
        ("s3_cctv", per_group_class),
    ]
    if include_ucf:
        groups.append(("ucf_uzun", max(8, per_group_class // 2)))
    for grp, k in groups:
        gdir = PAKET_ROOT / grp
        if not gdir.is_dir():
            continue
        vids = sorted(p for p in gdir.rglob("*") if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mkv"))
        pos = [p for p in vids if label_of(p) == "shoplifting"]
        neg = [p for p in vids if label_of(p) == "normal"]
        rng.shuffle(pos)
        rng.shuffle(neg)
        for p in pos[:k]:
            chosen.append((grp, p, "shoplifting"))
        for p in neg[:k]:
            chosen.append((grp, p, "normal"))
    rng.shuffle(chosen)
    return chosen


def eval_clip(
    det: ShopliftingDetector,
    pre: FramePreprocessor,
    grp: str,
    path: Path,
    truth: str,
    sample_fps: float,
    max_frames: int,
) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    if fps <= 1.0 or fps > 120.0:
        fps = 15.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = total_frames / fps if total_frames > 0 else 0.0

    # For very long videos (>25s), cover across the whole clip by spacing sample_fps dynamically
    # while keeping at least 2.0 FPS on normal clips and capping work at `max_frames`.
    eff_fps = sample_fps
    if duration_s > 25.0:
        # Take a centered window + full stride so action in middle of long UCF/SD2 clips is seen!
        eff_fps = max(1.5, min(sample_fps, max_frames / max(1.0, duration_s)))
    step = max(1, int(round(fps / max(1.0, eff_fps))))

    det.tracks.clear()
    det._active_scene = None
    tracker = PersonTracker()

    alarmed = False
    best_yolo = 0.0
    best_fused = 0.0
    best_feats: Dict[str, float] = {k: 0.0 for k in FEATURE_NAMES}
    frames = 0
    index = 0

    while frames < max_frames:
        ok, raw = cap.read()
        if not ok:
            break
        if index % step:
            index += 1
            continue
        frame_ts = index / float(fps)
        index += 1
        frames += 1

        frame = pre.process(raw).copy()
        res_list = predict(
            det.model,
            [frame],
            det.config.imgsz,
            det.config.conf_threshold,
            det._infer_half,
            iou=det.config.nms_iou,
            agnostic_nms=det.config.agnostic_nms,
        )
        res = res_list[0] if res_list else None

        fired: List[dict] = []
        det._emit_alert = lambda frame, bbox, confidence, reason, track_id, b=fired: (b.append({"conf": float(confidence)}) or {})
        det._analyze_frame(frame, tracker=tracker, result=res, frame_ts=frame_ts)

        for sig in det._last_frame_signals:
            feats = sig.get("features") or {}
            yp = float(feats.get("yolo_shop_peak", 0.0))
            fp = float(sig.get("fused_prob", 0.0))
            if yp > best_yolo:
                best_yolo = yp
            if fp > best_fused or (fp == best_fused and yp > best_feats.get("yolo_shop_peak", 0.0)):
                best_fused = fp
                best_feats = {k: float(feats.get(k, 0.0)) for k in FEATURE_NAMES}
        if fired:
            alarmed = True
    cap.release()

    return {
        "dosya": path.name,
        "kaynak": grp,
        "grup": cam_group(grp, path),
        "etiket": truth,
        "sure_sn": round(duration_s, 1),
        "uygulama_alarm": alarmed,
        "en_yuksek": round(best_yolo, 4),
        "fuzyon_skor": round(best_fused, 4),
        "kare": frames,
        "ozellikler": best_feats,
    }


def summarize(rows: List[Dict[str, Any]], pred_fn) -> Dict[str, Any]:
    tp = fp = tn = fn = 0
    for r in rows:
        y = 1 if r["etiket"] == "shoplifting" else 0
        p = 1 if pred_fn(r) else 0
        if y == 1 and p == 1:
            tp += 1
        elif y == 1 and p == 0:
            fn += 1
        elif y == 0 and p == 1:
            fp += 1
        else:
            tn += 1
    rec = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    acc = (tp + tn) / max(1, len(rows))
    bal = 0.5 * (rec + spec)
    f1 = (2 * prec * rec) / max(1e-9, prec + rec)
    return {
        "klip": len(rows),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "dogruluk": round(acc, 4),
        "dengeli_dogruluk": round(bal, 4),
        "yakalama": round(rec, 4),
        "ozgulluk": round(spec, 4),
        "kesinlik": round(prec, 4),
        "f1": round(f1, 4),
        "yanlis_oran": round(fp / max(1, fp + tn), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-group-class", type=int, default=16, help="Her veri seti ve siniftan kac klip (16 -> ~212 klip)")
    parser.add_argument("--imgsz", type=int, default=480)
    parser.add_argument("--tta", default="off", choices=["off", "candidate", "always"])
    parser.add_argument("--sample-fps", type=float, default=4.0)
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--include-ucf", action="store_true")
    args = parser.parse_args()

    os.environ["GHOST_TEMPORAL_TTA"] = "0"
    cfg = DetectorConfig(
        model_path=str(ENGINE_DIR / "shoplifting_model.pt"),
        pose_model_path=str(ENGINE_DIR / "yolov8n-pose.pt"),
        object_model_path=str(ENGINE_DIR / "yolov8n.pt"),
        mode="custom",
        imgsz=args.imgsz,
        conf_threshold=0.30,
        nms_iou=0.50,
        agnostic_nms=True,
        tta_mode=args.tta,
        sensitivity=0.65,
        alerts_dir=str(REPO_ROOT / "test_videolar" / "_tmp_alerts"),
    )
    det = ShopliftingDetector(cfg)
    det._load_models_async()
    if det.model is None:
        raise SystemExit(det.stats.get("error") or "Model yuklenemedi")

    pre = FramePreprocessor(max_width=960, enable_clahe=True, enable_denoise=True)
    clips = sample_clips(args.per_group_class, include_ucf=args.include_ucf)
    print(f"BENCHMARK BASLADI: {len(clips)} klip (kisa + uzun magaza CCTV) | backend={det.stats['infer_backend']} | temporal={det.temporal_verifier.backend if det.temporal_verifier else 'none'}", flush=True)

    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for i, (grp, path, truth) in enumerate(clips, start=1):
        row = eval_clip(det, pre, grp, path, truth, args.sample_fps, args.max_frames)
        rows.append(row)
        if i % 10 == 0 or i == len(clips):
            cur = summarize(rows, lambda r: r["uygulama_alarm"])
            print(
                f"{i}/{len(clips)} ({time.time()-t0:.0f}s) | ham_dogruluk={cur['dogruluk']*100:.1f}% "
                f"dengeli={cur['dengeli_dogruluk']*100:.1f}% yakalama={cur['yakalama']*100:.1f}% yanlis={cur['yanlis_oran']*100:.1f}%",
                flush=True,
            )

    # Camera-grouped 50/50 split: calibrate on train_rows, evaluate strictly on unseen test_rows!
    rng = random.Random(77)
    gmap: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        gmap.setdefault(r["grup"], []).append(r)
    gkeys = sorted(gmap.keys())
    rng.shuffle(gkeys)
    mid = len(gkeys) // 2
    cal_rows = [r for k in gkeys[:mid] for r in gmap[k]]
    test_rows = [r for k in gkeys[mid:] for r in gmap[k]]

    cal = calibrate_records(cal_rows, folds=5, l2=1.0)
    weights_path = ENGINE_DIR / "fusion_weights.json"
    weights_path.write_text(json.dumps(cal, ensure_ascii=False, indent=2), encoding="utf-8")

    # Re-score unseen holdout test_rows with calibrated FusionScorer
    scorer = FusionScorer(weights_path=weights_path)
    raw_all = summarize(rows, lambda r: r["uygulama_alarm"])
    unseen_before = summarize(test_rows, lambda r: r["uygulama_alarm"])
    unseen_after = summarize(test_rows, lambda r: scorer.score(r["ozellikler"], sensitivity=0.65)["confirmed"])

    by_source = {}
    for grp in sorted({r["kaynak"] for r in rows}):
        sub = [r for r in rows if r["kaynak"] == grp]
        by_source[grp] = {
            "ham": summarize(sub, lambda r: r["uygulama_alarm"]),
            "kalibreli": summarize(sub, lambda r: scorer.score(r["ozellikler"], sensitivity=0.65)["confirmed"]),
        }

    # Also run full-set camera-grouped 5-fold OOF calibration so final fusion_weights.json uses all sampled cameras
    cal_full = calibrate_records(rows, folds=5, l2=1.0)
    weights_path.write_text(json.dumps(cal_full, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "toplam_klip": len(rows),
        "sure_sn": round(time.time() - t0, 1),
        "ham_genel": raw_all,
        "gorulmemis_kamera_once": unseen_before,
        "gorulmemis_kamera_kalibreli": unseen_after,
        "tam_set_5fold_oof": cal_full["oof_metrics"],
        "kaynak_bazli": by_source,
        "klipler": rows,
    }
    out_file = REPO_ROOT / "test_videolar" / "rapor_paket5000_gercek.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("NIHAI_RAPOR:", json.dumps({k: v for k, v in report.items() if k != "klipler"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
