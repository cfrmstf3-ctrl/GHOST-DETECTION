"""
Separate training for the two extra zips in ek_veri/.

Does not touch ghost_5060 or shoplifting_model.pt.
- mall products: bag / busket / people / product
- CCTV sample: person pose, concealment vs normal clips
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EK = ROOT.parent / "ek_veri"
OUT = ROOT / "ek_extracted"
MALL_ZIP = EK / "mall_products.v1i.yolov8.zip"
CCTV_ZIP = EK / "CCTV_Shoplifting_Dataset.zip"


def _unzip(src: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / ".unzipped"
    if marker.is_file():
        print(f"Zaten acik: {dest}")
        return
    print(f"Aciliyor: {src.name}")
    with zipfile.ZipFile(src) as zf:
        zf.extractall(dest)
    marker.write_text("ok", encoding="utf-8")


def _train(model_name: str, data: Path, task_dir: str, run_name: str, epochs: int) -> None:
    from ultralytics import YOLO

    weights = ROOT / "runs" / task_dir / run_name / "weights"
    last = weights / "last.pt"
    workers = 2
    if last.is_file():
        print(f"Kayit bulundu, devam: {last}")
        YOLO(str(last)).train(resume=True, device=0, workers=workers)
        return
    print(f"Egitim: {run_name}, {epochs} epoch")
    YOLO(model_name).train(
        data=str(data),
        epochs=epochs,
        imgsz=640,
        batch=0.75,
        device=0,
        workers=workers,
        patience=10,
        cache=False,
        amp=True,
        pretrained=True,
        project=str(ROOT / "runs" / task_dir),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )


def train_mall() -> None:
    if not MALL_ZIP.is_file():
        print(f"Yok, atlaniyor: {MALL_ZIP}")
        return
    dest = OUT / "mall_products"
    _unzip(MALL_ZIP, dest)
    base = dest / "mall products.v1i.yolov8"
    yaml_path = base / "data_fixed.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {base.as_posix()}",
                "train: train/train/images",
                "val: valid/valid/images",
                "test: test/test/images",
                "nc: 4",
                "names:",
                "  0: bag",
                "  1: busket",
                "  2: people",
                "  3: product",
                "",
            ]
        ),
        encoding="utf-8",
    )
    _train("yolov8n.pt", yaml_path, "detect", "mall_products", 40)


def train_cctv() -> None:
    if not CCTV_ZIP.is_file():
        print(f"Yok, atlaniyor: {CCTV_ZIP}")
        return
    dest = OUT / "cctv"
    _unzip(CCTV_ZIP, dest)
    src = dest / "CCTV_Shoplifting_Dataset"
    images = src / "images"
    labels = src / "labels"
    if not images.is_dir():
        print(f"CCTV images yok: {images}")
        return
    holdout = {"shoplifting4", "not_shoplifting4"}
    for split in ("train", "val"):
        (src / split / "images").mkdir(parents=True, exist_ok=True)
        (src / split / "labels").mkdir(parents=True, exist_ok=True)
    for img in images.iterdir():
        if not img.is_file():
            continue
        clip = img.stem.split("_f")[0]
        split = "val" if clip in holdout else "train"
        target = src / split / "images" / img.name
        if not target.exists():
            target.write_bytes(img.read_bytes())
        lab = labels / f"{img.stem}.txt"
        if lab.is_file():
            lab_target = src / split / "labels" / lab.name
            if not lab_target.exists():
                lab_target.write_bytes(lab.read_bytes())
    yaml_path = src / "data.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {src.as_posix()}",
                "train: train/images",
                "val: val/images",
                "kpt_shape: [17, 3]",
                "flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]",
                "names:",
                "  0: person",
                "",
            ]
        ),
        encoding="utf-8",
    )
    _train("yolov8n-pose.pt", yaml_path, "pose", "cctv_pose", 30)


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if not EK.is_dir():
        raise SystemExit(f"ek_veri klasoru yok: {EK}")
    print("Ek setler ayri egitilir. ghost_5060 agirligina dokunulmaz.")
    train_mall()
    train_cctv()
    print("Ek egitim bitti.")
    print(f"Market urun modeli: {ROOT / 'runs' / 'detect' / 'mall_products' / 'weights' / 'best.pt'}")
    print(f"CCTV poz modeli: {ROOT / 'runs' / 'pose' / 'cctv_pose' / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
