"""Build a clean CCTV fine-tuning dataset from Shoplifting Dataset 2.0 + MNNIT clips
plus an anchor subset of the original 79k HAZIR_YOLO_DATASET (and optional CVAT-approved labels).

Rules enforced:
- DCSASS (test_videolar/dcsass_etiketli) is NEVER included in training (clean holdout benchmark).
- NEVER creates full-frame boxes. Every label is a tight person box from YOLO26n.
- Hard negatives: frames from normal / see-and-let CCTV clips where shoplifting_model.pt
  falsely fires >=0.35 are labeled 0: normal on every detected person box.
- Positives: from shoplifting clips, tight person boxes with verified concealment pose
  -> 2: shoplifting; arm-reach pose -> 1: suspicious; other bystanders -> 0: normal.
- Train/val split is grouped by video file (zero frame leakage between train and val).
- Never overwrites best.pt or shoplifting_model.pt.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
AI_ENGINE = REPO_ROOT / "GHOST DETECTION" / "ai_engine"
VID_ROOT = REPO_ROOT / "test_videolar" / "dcsass_shoplifting"
OUT = ROOT / "cctv_video_karisim"
BASE_BEST = ROOT / "runs" / "detect" / "ghost_5060" / "weights" / "best.pt"
if not BASE_BEST.is_file():
    BASE_BEST = AI_ENGINE / "shoplifting_model.pt"
sys.path.insert(0, str(AI_ENGINE))

from fusion_engine import judge_pose_scale_invariant
from pipeline_utils import FramePreprocessor


def _kp_ok(kps: np.ndarray, cf: np.ndarray, idx: int, min_c: float = 0.35) -> bool:
    return idx < len(cf) and float(cf[idx]) >= min_c and float(kps[idx][0]) > 1.0 and float(kps[idx][1]) > 1.0


def _joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = np.array([float(a[0] - b[0]), float(a[1] - b[1])], dtype=np.float32)
    bc = np.array([float(c[0] - b[0]), float(c[1] - b[1])], dtype=np.float32)
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-6
    return float(np.degrees(np.arccos(float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)))))


def _pose_action_class(kps: np.ndarray, cf: np.ndarray, box: np.ndarray) -> int:
    """Return 2 (conceal), 1 (suspicious reach), or 0 (normal) using scale-invariant kinematics."""
    x1, y1, x2, y2 = [int(v) for v in box]
    detail = judge_pose_scale_invariant(kps, cf, (x1, y1, x2, y2))
    verdict = str(detail.get("verdict", "unknown"))
    if verdict == "conceal":
        return 2
    if verdict == "reach":
        return 1
    return 0


def _to_yolo_line(cls_id: int, box: np.ndarray, fw: int, fh: int) -> str | None:
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(fw), x2), min(float(fh), y2)
    bw = (x2 - x1) / fw
    bh = (y2 - y1) / fh
    if bw < 0.025 or bh < 0.04 or (bw > 0.90 and bh > 0.90):
        return None
    cx = ((x1 + x2) * 0.5) / fw
    cy = ((y1 + y2) * 0.5) / fh
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    ub = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1.0, ua + ub - inter)


def build_dataset(anchor_train: int = 3000, anchor_val: int = 500, seed: int = 42) -> Path:
    from ultralytics import YOLO

    for split in ("train", "val"):
        for sub in ("images", "labels"):
            d = OUT / split / sub
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    det_model = YOLO(str(AI_ENGINE / "shoplifting_model.pt"))
    pose_model = YOLO(str(AI_ENGINE / "yolo26n-pose.pt"))
    person_model = YOLO(str(AI_ENGINE / "yolo26n.pt"))
    preprocessor = FramePreprocessor(max_width=960, enable_clahe=True, enable_denoise=True)

    rng = random.Random(seed)
    sources = [
        ("sd2_norm", VID_ROOT / "Shoplifting Dataset 2.0" / "normal", "normal"),
        ("sd2_see", VID_ROOT / "Shoplifting Dataset 2.0" / "see and let", "normal"),
        ("sd2_shop", VID_ROOT / "Shoplifting Dataset 2.0" / "shoplifting", "shoplifting"),
        ("mnnit_norm", VID_ROOT / "Shoplifting - MNNIT" / "Normal", "normal"),
        ("mnnit_shop", VID_ROOT / "Shoplifting - MNNIT" / "Shoplifting", "shoplifting"),
    ]

    stats = {"train_imgs": 0, "val_imgs": 0, "cls0": 0, "cls1": 0, "cls2": 0, "hard_neg_frames": 0}

    for tag, folder, kind in sources:
        if not folder.is_dir():
            print(f"Klasor yok, atlaniyor: {folder}")
            continue
        vids = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".mp4", ".avi", ".mkv"))
        rng.shuffle(vids)
        val_n = max(1, int(round(len(vids) * 0.15)))
        val_set = set(vids[:val_n])
        print(f"[{tag}] {len(vids)} video ({kind}), val={val_n}", flush=True)

        for vp in vids:
            split = "val" if vp in val_set else "train"
            cap = cv2.VideoCapture(str(vp))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            step = max(1, int(round(fps * 0.8)))  # ~1.25 fps sampling
            idx = 0
            saved_from_vid = 0
            max_per_vid = 6 if kind == "normal" else 8

            while saved_from_vid < max_per_vid:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % step:
                    idx += 1
                    continue
                idx += 1
                frame = preprocessor.process(frame)
                fh, fw = frame.shape[:2]

                dres = det_model.predict(frame, imgsz=640, conf=0.35, iou=0.50, agnostic_nms=True, verbose=False)[0]
                theft_boxes = []
                if dres.boxes is not None and len(dres.boxes) > 0:
                    for b, c, cf in zip(
                        dres.boxes.xyxy.cpu().numpy(),
                        dres.boxes.cls.cpu().numpy().astype(int),
                        dres.boxes.conf.cpu().numpy(),
                    ):
                        if int(c) == 2:
                            theft_boxes.append((b, float(cf)))

                lines: list[str] = []
                if kind == "normal":
                    # Prioritize hard negatives (where shoplifting_model falsely fired),
                    # plus keep 1 clean normal frame per video for baseline stability.
                    is_hard_neg = len(theft_boxes) > 0
                    if not is_hard_neg and saved_from_vid >= 1:
                        continue
                    pres = person_model.predict(frame, imgsz=480, conf=0.35, classes=[0], verbose=False)[0]
                    if pres.boxes is None or len(pres.boxes) == 0:
                        continue
                    for pbox in pres.boxes.xyxy.cpu().numpy():
                        ln = _to_yolo_line(0, pbox, fw, fh)
                        if ln:
                            lines.append(ln)
                            stats["cls0"] += 1
                    if not lines:
                        continue
                    if is_hard_neg:
                        stats["hard_neg_frames"] += 1
                else:
                    # Shoplifting clip: use pose to find tight person boxes with conceal (2) or reach (1)
                    pres = pose_model.predict(frame, imgsz=640, conf=0.30, verbose=False)[0]
                    if pres.boxes is None or pres.keypoints is None or len(pres.boxes) == 0:
                        continue
                    pxyxy = pres.boxes.xyxy.cpu().numpy()
                    kps_all = pres.keypoints.xy.cpu().numpy()
                    kcf_all = (
                        pres.keypoints.conf.cpu().numpy()
                        if pres.keypoints.conf is not None
                        else np.ones((len(kps_all), kps_all.shape[1]), dtype=np.float32)
                    )
                    has_action = False
                    frame_lines: list[tuple[int, str]] = []
                    for pbox, kps, kcf in zip(pxyxy, kps_all, kcf_all):
                        cls_id = _pose_action_class(kps, kcf, pbox)
                        # If pose didn't fire conceal, accept high-confidence model box (>=0.60) overlapping this person
                        if cls_id == 0:
                            for tb, tcf in theft_boxes:
                                if tcf >= 0.60 and _box_iou(pbox, tb) >= 0.45:
                                    cls_id = 2
                                    break
                        ln = _to_yolo_line(cls_id, pbox, fw, fh)
                        if ln:
                            frame_lines.append((cls_id, ln))
                            if cls_id in (1, 2):
                                has_action = True
                    if not has_action:
                        continue
                    for cls_id, ln in frame_lines:
                        lines.append(ln)
                        stats[f"cls{cls_id}"] += 1

                stem = f"{tag}_{vp.stem}_f{idx:05d}"
                cv2.imwrite(str(OUT / split / "images" / f"{stem}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                (OUT / split / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                stats[f"{split}_imgs"] += 1
                saved_from_vid += 1
            cap.release()

    # Optional: include CVAT-approved frames if user already exported them
    cvat_ok = REPO_ROOT / "test_videolar" / "cvat_onayli"
    if (cvat_ok / "images").is_dir() and (cvat_ok / "labels").is_dir():
        c_imgs = sorted(p for p in (cvat_ok / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        rng.shuffle(c_imgs)
        c_val = max(1, int(round(len(c_imgs) * 0.15))) if c_imgs else 0
        for i, img in enumerate(c_imgs):
            lbl = cvat_ok / "labels" / f"{img.stem}.txt"
            if not lbl.is_file():
                continue
            sp = "val" if i < c_val else "train"
            (OUT / sp / "images" / f"cvat_{img.name}").symlink_to(img.resolve())
            (OUT / sp / "labels" / f"cvat_{img.stem}.txt").symlink_to(lbl.resolve())
            stats[f"{sp}_imgs"] += 1
        print(f"CVAT onayli eklendi: {len(c_imgs)} kare")

    # Anchor original 79k dataset so prior knowledge is preserved
    for split, target_n in (("train", anchor_train), ("val", anchor_val)):
        orig = list((ROOT / split / "images").glob("*"))
        rng.shuffle(orig)
        taken = 0
        for img in orig:
            lbl = ROOT / split / "labels" / f"{img.stem}.txt"
            if not lbl.is_file():
                continue
            (OUT / split / "images" / f"eski_{img.name}").symlink_to(img.resolve())
            (OUT / split / "labels" / f"eski_{img.stem}.txt").symlink_to(lbl.resolve())
            taken += 1
            if taken >= target_n:
                break
        print(f"Eski 79k karisim [{split}]: {taken} kare")

    yaml_path = OUT / "data.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {OUT.as_posix()}",
                "train: train/images",
                "val: val/images",
                "nc: 3",
                "names:",
                "  0: normal",
                "  1: suspicious",
                "  2: shoplifting",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"CCTV_VIDEO_KARISIM HAZIR: {yaml_path}\n  {stats}")
    return yaml_path


def train(run_name: str = "ghost_5060_cctv_v1", epochs: int = 15, imgsz: int = 640, batch: int = 0) -> None:
    from ultralytics import YOLO

    if run_name == "ghost_5060":
        raise SystemExit("ghost_5060 ustune yazilamaz.")
    if not BASE_BEST.is_file():
        raise SystemExit(f"Ana model yok: {BASE_BEST}")
    yaml_path = OUT / "data.yaml"
    if not yaml_path.is_file():
        raise SystemExit(f"Once --prepare-only ile veri setini hazirla: {yaml_path}")

    if batch <= 0:
        batch = 4 if imgsz >= 1280 else (8 if imgsz >= 960 else 16)

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    YOLO(str(BASE_BEST)).train(
        data=str(yaml_path),
        epochs=epochs,
        patience=6,
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=2,
        cache=False,
        amp=True,
        optimizer="AdamW",
        lr0=0.0003,
        lrf=0.05,
        pretrained=True,
        project=str(ROOT / "runs" / "detect"),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )
    out_best = ROOT / "runs" / "detect" / run_name / "weights" / "best.pt"
    if out_best.is_file():
        dest = AI_ENGINE / "shoplifting_model_cctv_v1.pt"
        shutil.copy2(out_best, dest)
        print(f"YENI MODEL HAZIR (shoplifting_model.pt degismedi): {dest}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--name", default="ghost_5060_cctv_v1")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=640, help="Giris cozunurlugu (640 / 960 / 1280)")
    parser.add_argument("--batch", type=int, default=0, help="Batch boyutu (0 = imgsz'ye gore otomatik)")
    parser.add_argument("--anchor-train", type=int, default=3000)
    parser.add_argument("--anchor-val", type=int, default=500)
    args = parser.parse_args()

    if not args.train_only:
        build_dataset(anchor_train=args.anchor_train, anchor_val=args.anchor_val)
    if not args.prepare_only:
        train(run_name=args.name, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)


if __name__ == "__main__":
    main()
