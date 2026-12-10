"""Run the live detector on labeled clips and write a video-level benchmark report.

Features:
  - Cross-platform paths (auto-detects workspace root, works on Windows & Linux).
  - Standardized preprocessing (Gaussian denoise + CLAHE + reusable buffers).
  - Configurable input resolution (`--imgsz 480 / 640 / 1280`), confidence threshold
    (`--conf`), NMS IoU (`--nms-iou`), and Test-Time Augmentation (`--tta off|candidate|always`).
  - Adaptive video-file batching (`--batch-size 4` or `8` for higher throughput on
    offline video files, while live single-camera streams use `batch=1` for lowest latency).
  - Deterministic video timestamps (`frame_ts = frame_idx / fps`) & 14-feature export
    for instant (<1s) CPU calibration with `calibrate_fusion.py`.

Usage:
  python uygulama_testi.py --videos path/to/dcsass --name dcsass_v2 --imgsz 640 --tta candidate --batch-size 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2

from detector import DetectorConfig, PersonTracker, ShopliftingDetector
from fast_backend import predict
from fusion_engine import FEATURE_NAMES
from pipeline_utils import FramePreprocessor

ENGINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = ENGINE_DIR.parents[1]
DEFAULT_TEST_ROOT = REPO_ROOT / "test_videolar"


def label_of(path: Path) -> str:
    name = path.parent.name.lower()
    if "normal" in name or "see" in name or "placing" in name:
        return "normal"
    if "shop" in name or "hirsiz" in name or "theft" in name or "dcsass" in name:
        return "shoplifting"
    return "bilinmiyor"


def clips_under(folder: Path) -> List[Path]:
    exts = {".mp4", ".avi", ".mkv", ".mov"}
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ghost Detection video-level benchmark")
    parser.add_argument("pos_folder", nargs="?", default="", help="Etiketli klip klasoru")
    parser.add_argument("pos_name", nargs="?", default="", help="Rapor kaynak adi")
    parser.add_argument("pos_model", nargs="?", default="", help="YOLO agirlik yolu")
    parser.add_argument("--videos", default="", help="Etiketli klip klasoru (alternatif)")
    parser.add_argument("--name", default="", help="Rapor kaynak adi (alternatif)")
    parser.add_argument("--model", default="", help="YOLO agirlik yolu (alternatif)")
    parser.add_argument("--imgsz", type=int, default=480, help="YOLO giris boyutu (480 / 640 / 1280)")
    parser.add_argument("--conf", type=float, default=0.30, help="YOLO guven esigi (varsayilan: 0.30)")
    parser.add_argument("--nms-iou", type=float, default=0.50, help="NMS IoU esigi (varsayilan: 0.50)")
    parser.add_argument(
        "--tta",
        default="candidate",
        choices=["off", "candidate", "always"],
        help="Test-Time Augmentation modu (off / candidate / always)",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Video dosyasi icin batch boyutu (varsayilan: 4)")
    parser.add_argument("--sensitivity", type=float, default=0.65)
    parser.add_argument("--sample-fps", type=float, default=6.0, help="Klip ornekleme FPS'i")
    parser.add_argument("--max-frames", type=int, default=180, help="Klip basina en fazla islenecek kare")
    parser.add_argument("--no-preprocess", action="store_true", help="CLAHE + denoise on-islemeyi kapat")
    parser.add_argument("--out", default="", help="Ozel rapor JSON cikti yolu")
    parser.add_argument(
        "--full-clip",
        action="store_true",
        help="Ilk alarmda durma; tum klip boyunca en yuksek ozellik vektorunu topla (kalibrasyon icin onerilir)",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args(sys.argv[1:])
    folder_str = args.videos or args.pos_folder
    folder = Path(folder_str) if folder_str else (DEFAULT_TEST_ROOT / "kisa_klipler")
    if not folder.is_dir():
        raise SystemExit(f"Video klasoru bulunamadi: {folder}")

    source_name = args.name or args.pos_name or folder.name
    evidence_dir = DEFAULT_TEST_ROOT / "kanit"
    evidence_dir.mkdir(parents=True, exist_ok=True)

    model_str = args.model or args.pos_model
    model_arg = Path(model_str) if model_str else (ENGINE_DIR / "shoplifting_model.pt")
    if not model_arg.is_absolute():
        model_arg = ENGINE_DIR / model_arg

    cfg = DetectorConfig(
        model_path=str(model_arg),
        pose_model_path=str(ENGINE_DIR / "yolov8n-pose.pt"),
        object_model_path=str(ENGINE_DIR / "yolov8n.pt"),
        mode="custom",
        imgsz=args.imgsz,
        conf_threshold=args.conf,
        nms_iou=args.nms_iou,
        agnostic_nms=True,
        tta_mode=args.tta,
        sensitivity=args.sensitivity,
        legacy_enhance=not args.no_preprocess,
        denoise=not args.no_preprocess,
        alerts_dir=str(evidence_dir / "_alerts"),
    )
    det = ShopliftingDetector(cfg)
    det._load_models_async()
    if det.model is None:
        raise SystemExit(det.stats.get("error") or "model yuklenemedi")

    preprocessor = FramePreprocessor(
        max_width=max(960, args.imgsz),
        enable_clahe=not args.no_preprocess,
        enable_denoise=not args.no_preprocess,
    )
    batch_size = max(1, int(args.batch_size))

    saved = {"shoplifting_alarm": 0, "normal_alarm": 0, "shoplifting_miss": 0, "normal_quiet": 0}
    rows: List[Dict[str, Any]] = []
    videos = clips_under(folder)
    if not videos:
        raise SystemExit(f"Klasorde video bulunamadi: {folder}")

    t0 = time.time()
    for n, path in enumerate(videos, start=1):
        truth = label_of(path)
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        if fps <= 1.0 or fps > 120.0:
            fps = 15.0
        step = max(1, int(round(fps / max(1.0, args.sample_fps))))

        det.tracks.clear()
        det._active_scene = None
        tracker = PersonTracker()

        alarmed = False
        model_hit = False
        best_yolo = 0.0
        best_fused = 0.0
        best_feats: Dict[str, float] = {k: 0.0 for k in FEATURE_NAMES}
        frames = 0
        proof = None
        index = 0

        # Gather sampled frames in chunks of `batch_size` for batched YOLO throughput
        eof = False
        while frames < args.max_frames and not eof:
            chunk: List[Tuple[float, Any]] = []
            while len(chunk) < batch_size and frames < args.max_frames:
                ok, raw_frame = cap.read()
                if not ok:
                    eof = True
                    break
                if index % step:
                    index += 1
                    continue
                frame_ts = index / float(fps)
                index += 1
                frames += 1
                proc = preprocessor.process(raw_frame).copy()
                chunk.append((frame_ts, proc))

            if not chunk:
                break

            # Batched primary YOLO inference (video-file batching optimization)
            if args.tta == "always":
                batch_results = [None] * len(chunk)
            else:
                batch_results = predict(
                    det.model,
                    [item[1] for item in chunk],
                    cfg.imgsz,
                    cfg.conf_threshold,
                    det._infer_half,
                    iou=cfg.nms_iou,
                    agnostic_nms=cfg.agnostic_nms,
                )

            stop_clip = False
            for (frame_ts, frame), res in zip(chunk, batch_results):
                fired: List[Dict[str, Any]] = []

                def capture(frame, bbox, confidence, reason, track_id, bucket=fired):
                    bucket.append({"confidence": float(confidence), "reason": reason, "bbox": bbox})
                    return {}

                det._emit_alert = capture
                annotated = det._analyze_frame(frame, tracker=tracker, result=res, frame_ts=frame_ts)

                for sig in det._last_frame_signals:
                    feats = sig.get("features") or {}
                    y_peak = float(feats.get("yolo_shop_peak", 0.0))
                    f_prob = float(sig.get("fused_prob", 0.0))
                    if y_peak > best_yolo:
                        best_yolo = y_peak
                    if y_peak >= 0.50:
                        model_hit = True
                    if f_prob > best_fused or (f_prob == best_fused and y_peak > best_feats.get("yolo_shop_peak", 0.0)):
                        best_fused = f_prob
                        best_feats = {k: float(feats.get(k, 0.0)) for k in FEATURE_NAMES}
                        if proof is None and y_peak >= 0.50:
                            proof = annotated

                if fired:
                    alarmed = True
                    best_fused = max(best_fused, fired[0]["confidence"])
                    if proof is None:
                        proof = annotated
                    if not args.full_clip:
                        stop_clip = True
                        break
            if stop_clip:
                break
        cap.release()

        if truth == "shoplifting" and alarmed:
            kind = "dogru_alarm"
        elif truth == "shoplifting":
            kind = "kacirdi"
        elif alarmed:
            kind = "yanlis_alarm"
        else:
            kind = "dogru_sessiz"

        proof_name = ""
        if proof is not None:
            key = {
                "dogru_alarm": "shoplifting_alarm",
                "kacirdi": "shoplifting_miss",
                "yanlis_alarm": "normal_alarm",
                "dogru_sessiz": "normal_quiet",
            }[kind]
            if saved[key] < 6:
                out_path = evidence_dir / f"{source_name}_{kind}_{saved[key]:02d}.jpg"
                cv2.imwrite(str(out_path), proof, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                saved[key] += 1
                proof_name = out_path.name

        rows.append(
            {
                "dosya": path.name,
                "etiket": truth,
                "uygulama_alarm": alarmed,
                "model_kutu": model_hit,
                "en_yuksek": round(best_yolo, 4),
                "fuzyon_skor": round(best_fused, 4),
                "kare": frames,
                "sinif": kind,
                "kanit": proof_name,
                "kaynak": source_name,
                "ozellikler": best_feats,
            }
        )
        if n % 10 == 0 or n == len(videos):
            print(f"{n}/{len(videos)} {path.name} {kind} (fuzyon={best_fused:.2f}, yolo={best_yolo:.2f})", flush=True)

    tp = sum(1 for r in rows if r["sinif"] == "dogru_alarm")
    fn = sum(1 for r in rows if r["sinif"] == "kacirdi")
    fp = sum(1 for r in rows if r["sinif"] == "yanlis_alarm")
    tn = sum(1 for r in rows if r["sinif"] == "dogru_sessiz")
    box_tp = sum(1 for r in rows if r["etiket"] == "shoplifting" and r["model_kutu"])
    box_fp = sum(1 for r in rows if r["etiket"] == "normal" and r["model_kutu"])

    recall = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    f1 = (2.0 * prec * recall) / max(1e-9, prec + recall)
    bal_acc = 0.5 * (recall + spec)

    summary = {
        "kaynak": source_name,
        "klip": len(rows),
        "dogru_alarm": tp,
        "kacirdi": fn,
        "yanlis_alarm": fp,
        "dogru_sessiz": tn,
        "yakalama": round(recall, 4),
        "ozgulluk": round(spec, 4),
        "yanlis_oran": round(fp / max(1, fp + tn), 4),
        "kesinlik": round(prec, 4),
        "f1": round(f1, 4),
        "dogruluk": round((tp + tn) / max(1, len(rows)), 4),
        "dengeli_dogruluk": round(bal_acc, 4),
        "model_kutu_hirsizlik": box_tp,
        "model_kutu_normal": box_fp,
        "model_kutu_yakalama": round(box_tp / max(1, tp + fn), 4),
        "model_kutu_yanlis_oran": round(box_fp / max(1, fp + tn), 4),
        "fusion_calibrated": bool(det.fusion.calibrated),
        "sure_sn": round(time.time() - t0, 1),
        "model": Path(cfg.model_path).name,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "nms_iou": args.nms_iou,
        "tta": args.tta,
        "batch_size": batch_size,
        "sensitivity": args.sensitivity,
    }
    blob = {"ozet": summary, "klipler": rows}
    if args.out:
        out = Path(args.out)
    else:
        out = (DEFAULT_TEST_ROOT / "rapor.json") if source_name == "kisa_klipler" else (DEFAULT_TEST_ROOT / f"rapor_{source_name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RAPOR", json.dumps(summary, ensure_ascii=False), out)


if __name__ == "__main__":
    main()
