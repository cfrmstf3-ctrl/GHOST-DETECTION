"""Safe YOLOv8 fine-tuning from ghost_5060/weights/best.pt using CVAT-approved labels.

Rules enforced:
- Starts from HAZIR_YOLO_DATASET/runs/detect/ghost_5060/weights/best.pt (YOLOv8s).
- NEVER overwrites best.pt or ai_engine/shoplifting_model.pt.
- Saves to runs/detect/ghost_5060_cvat/weights/best.pt and copies to
  ai_engine/shoplifting_model_cvat.pt.
- Mixes an anchor subset of the original 79k dataset so prior knowledge is kept.
- Splits CVAT frames by clip stem (no train/val frame leakage).
- Uses workers=2, batch=16, single GPU job. Run from a normal terminal (not Cursor).
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
from pathlib import Path

ROOT = Path("/home/kpojk/Masaüstü/ghost_5060/HAZIR_YOLO_DATASET")
BASE_BEST = ROOT / "runs" / "detect" / "ghost_5060" / "weights" / "best.pt"
AI_ENGINE = Path("/home/kpojk/Masaüstü/ghost_5060/GHOST DETECTION/ai_engine")
MIX_DIR = ROOT / "cvat_karisim"


def clip_group_key(stem: str) -> str:
    # e.g. dcsass_Shoplifting001_x264_5_f00012 -> dcsass_Shoplifting001_x264_5
    if "_f" in stem:
        return stem.rsplit("_f", 1)[0]
    return stem


def prepare_mix(cvat_dir: Path, anchor_train: int, anchor_val: int, seed: int = 42) -> Path:
    img_root = cvat_dir / "images"
    lbl_root = cvat_dir / "labels"
    if not img_root.is_dir() or not lbl_root.is_dir():
        raise SystemExit(f"CVAT onayli klasoru gecersiz (images/ ve labels/ gerekli): {cvat_dir}")

    imgs = sorted(p for p in img_root.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    if len(imgs) < 20:
        raise SystemExit(f"Yeterli onayli kare yok ({len(imgs)}). Once CVAT etiketlerini tamamla.")

    # Group by clip so train/val never share frames from the same clip
    groups: dict[str, list[Path]] = {}
    for img in imgs:
        groups.setdefault(clip_group_key(img.stem), []).append(img)

    rng = random.Random(seed)
    keys = sorted(groups.keys())
    rng.shuffle(keys)
    val_count = max(1, int(round(len(keys) * 0.15)))
    val_keys = set(keys[:val_count])

    for split in ("train", "val"):
        for sub in ("images", "labels"):
            d = MIX_DIR / split / sub
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    cvat_counts = {"train": 0, "val": 0}
    for k, paths in groups.items():
        split = "val" if k in val_keys else "train"
        for img in paths:
            lbl = lbl_root / f"{img.stem}.txt"
            if not lbl.is_file():
                continue
            (MIX_DIR / split / "images" / f"cvat_{img.name}").symlink_to(img.resolve())
            (MIX_DIR / split / "labels" / f"cvat_{img.stem}.txt").symlink_to(lbl.resolve())
            cvat_counts[split] += 1

    # Anchor sample from original 79k dataset
    for split, target_n in (("train", anchor_train), ("val", anchor_val)):
        orig_imgs = list((ROOT / split / "images").glob("*"))
        rng.shuffle(orig_imgs)
        taken = 0
        for img in orig_imgs:
            lbl = ROOT / split / "labels" / f"{img.stem}.txt"
            if not lbl.is_file():
                continue
            dest_i = MIX_DIR / split / "images" / f"eski_{img.name}"
            dest_l = MIX_DIR / split / "labels" / f"eski_{img.stem}.txt"
            if not dest_i.exists():
                dest_i.symlink_to(img.resolve())
            if not dest_l.exists():
                dest_l.symlink_to(lbl.resolve())
            taken += 1
            if taken >= target_n:
                break
        print(f"Karisim [{split}]: cvat={cvat_counts[split]} + eski={taken}")

    yaml_path = MIX_DIR / "data.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {MIX_DIR.as_posix()}",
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
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cvat-dir",
        default="/home/kpojk/Masaüstü/ghost_5060/test_videolar/cvat_onayli",
        help="CVAT'tan onaylanmis YOLO cikti klasoru (images/ + labels/)",
    )
    parser.add_argument("--name", default="ghost_5060_cvat", help="Yeni run adi (ghost_5060 ustune yazmaz)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--anchor-train", type=int, default=2500)
    parser.add_argument("--anchor-val", type=int, default=400)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    if args.name == "ghost_5060":
        raise SystemExit("ghost_5060 ana agirliginin ustune yazilamaz. Farkli --name sec.")
    if not BASE_BEST.is_file():
        raise SystemExit(f"Ana model bulunamadi: {BASE_BEST}")

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    yaml_path = prepare_mix(Path(args.cvat_dir), args.anchor_train, args.anchor_val)
    if args.prepare_only:
        print(f"Sadece karisim hazirlandi: {yaml_path}")
        return

    from ultralytics import YOLO

    YOLO(str(BASE_BEST)).train(
        data=str(yaml_path),
        epochs=args.epochs,
        patience=6,
        imgsz=640,
        batch=12,
        device=0,
        workers=0,
        cache=False,
        plots=False,
        amp=True,
        optimizer="AdamW",
        lr0=0.0003,
        lrf=0.05,
        pretrained=True,
        project=str(ROOT / "runs" / "detect"),
        name=args.name,
        exist_ok=True,
        verbose=True,
    )

    out_best = ROOT / "runs" / "detect" / args.name / "weights" / "best.pt"
    if out_best.is_file():
        dest = AI_ENGINE / f"shoplifting_model_{args.name.replace('ghost_5060_', '')}.pt"
        if dest.name == "shoplifting_model.pt":
            dest = AI_ENGINE / "shoplifting_model_cvat.pt"
        shutil.copy2(out_best, dest)
        print(f"YENI AGIRLIK HAZIR (canli model degismedi): {dest}")


if __name__ == "__main__":
    main()
