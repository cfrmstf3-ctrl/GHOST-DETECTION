"""Fine-tune ghost_5060 on two extra YOLO zips with matching class ids.

Keeps the finished best.pt. Writes a new run: ghost_5060_ek.
Class order stays 0 normal, 1 suspicious, 2 shoplifting.
"""

from __future__ import annotations

import random
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = Path("/home/kpojk/Masaüstü/eğitim")
OUT = ROOT / "ek_internet"
BEST = ROOT / "runs" / "detect" / "ghost_5060" / "weights" / "best.pt"

# zip class id -> ghost class id
SHOP = {0: 0, 1: 2, 2: 1}  # Normal, Shoplifting, Suspicious
PRESTAMO = {0: 2, 1: 0}  # guardar, mirada


def _reset(split: str) -> tuple[Path, Path]:
    images = OUT / split / "images"
    labels = OUT / split / "labels"
    if images.exists():
        shutil.rmtree(images)
    if labels.exists():
        shutil.rmtree(labels)
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    return images, labels


def _write_pair(images: Path, labels: Path, stem: str, img_bytes: bytes, ext: str, lines: list[str]) -> None:
    (images / f"{stem}{ext}").write_bytes(img_bytes)
    (labels / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _from_zip(zpath: Path, id_map: dict[int, int], prefix: str, counts: dict[str, int]) -> None:
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
        for img_name in zf.namelist():
            low = img_name.lower()
            if not low.endswith((".jpg", ".jpeg", ".png", ".webp")):
                continue
            norm = img_name.replace("\\", "/")
            if "/train/" in norm:
                split = "train"
            elif "/valid/" in norm or "/val/" in norm or "/test/" in norm:
                split = "val"
            else:
                continue
            label_name = str(Path(norm).with_suffix(".txt")).replace("/images/", "/labels/")
            if label_name not in names:
                continue
            raw = zf.read(label_name).decode("utf-8", "ignore").strip()
            if not raw:
                continue
            mapped: list[str] = []
            for line in raw.splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    new_id = id_map[int(float(parts[0]))]
                except (KeyError, ValueError):
                    continue
                mapped.append(str(new_id) + " " + " ".join(parts[1:5]))
            if not mapped:
                continue
            ext = Path(norm).suffix.lower()
            stem = f"{prefix}_{Path(norm).stem}"
            images, labels = OUT / split / "images", OUT / split / "labels"
            _write_pair(images, labels, stem, zf.read(img_name), ext, mapped)
            counts[split] += 1


def _anchor_original(train_n: int = 1200, val_n: int = 200) -> None:
    rng = random.Random(7)
    for split, n in (("train", train_n), ("val", val_n)):
        images = list((ROOT / split / "images").glob("*"))
        rng.shuffle(images)
        taken = 0
        for img in images:
            label = ROOT / split / "labels" / f"{img.stem}.txt"
            if not label.is_file():
                continue
            dest_i = OUT / split / "images" / f"eski_{img.name}"
            dest_l = OUT / split / "labels" / f"eski_{img.stem}.txt"
            if not dest_i.exists():
                dest_i.symlink_to(img.resolve())
            if not dest_l.exists():
                dest_l.symlink_to(label.resolve())
            taken += 1
            if taken >= n:
                break
        print(f"eski {split}: {taken}")


def prepare() -> None:
    _reset("train")
    _reset("val")
    counts = {"train": 0, "val": 0}
    _from_zip(SRC / "Shoplifting.v1-shoplifting_data.yolov8.zip", SHOP, "shah", counts)
    _from_zip(SRC / "Prestamo_no_consensuado.v5i.yolov8.zip", PRESTAMO, "prest", counts)
    print(f"yeni train={counts['train']} val={counts['val']}")
    _anchor_original()
    yaml = OUT / "data.yaml"
    yaml.write_text(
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


def train() -> None:
    from ultralytics import YOLO

    if not BEST.is_file():
        raise SystemExit(f"ana model yok: {BEST}")
    prepare()
    YOLO(str(BEST)).train(
        data=str(OUT / "data.yaml"),
        epochs=12,
        patience=6,
        imgsz=640,
        batch=16,
        device=0,
        workers=2,
        cache=False,
        amp=True,
        lr0=0.001,
        lrf=0.01,
        pretrained=True,
        project=str(ROOT / "runs" / "detect"),
        name="ghost_5060_ek",
        exist_ok=True,
        verbose=True,
    )
    produced = ROOT / "runs" / "detect" / "ghost_5060_ek" / "weights" / "best.pt"
    if produced.is_file():
        target = ROOT / "shoplifting_model_ek.pt"
        shutil.copy2(produced, target)
        print(f"EKLENDI: {target}")
    print("EK_INTERNET_BITTI")


if __name__ == "__main__":
    train()
