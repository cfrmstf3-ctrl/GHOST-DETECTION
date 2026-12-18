"""
Ghost Detection training for the home PC (Linux, RTX 5060 8 GB, Ryzen 9).

What this does before any GPU step:
- Drops boxes that sit outside the image (the old set had width/height of 2.0).
- Keeps a photo when at least one box is valid.
- Moves photos whose every box is garbage out of train/val, so they are not
  taught as empty background.

Training is YOLOv8s at 640, mixed precision, and a batch that fills about
75% of the GPU. A finished epoch is enough to continue after a reboot:
run the same launcher again and it resumes from last.pt.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AI_ENGINE = ROOT.parent / "GHOST DETECTION" / "ai_engine"
if AI_ENGINE.is_dir() and str(AI_ENGINE) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE))
RUN_NAME = "ghost_5060"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MIN_SIDE = 0.008


def _clip_box(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float] | None:
    if w <= 0 or h <= 0 or w > 1.05 or h > 1.05:
        return None
    if cx < -0.02 or cx > 1.02 or cy < -0.02 or cy > 1.02:
        return None
    x1 = min(1.0, max(0.0, cx - w / 2))
    y1 = min(1.0, max(0.0, cy - h / 2))
    x2 = min(1.0, max(0.0, cx + w / 2))
    y2 = min(1.0, max(0.0, cy + h / 2))
    nw, nh = x2 - x1, y2 - y1
    if nw < MIN_SIDE or nh < MIN_SIDE:
        return None
    return (x1 + x2) / 2, (y1 + y2) / 2, nw, nh


def _find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def sanitize_split(split: str) -> dict[str, int]:
    labels_dir = ROOT / split / "labels"
    images_dir = ROOT / split / "images"
    rejected_labels = ROOT / "rejected" / split / "labels"
    rejected_images = ROOT / "rejected" / split / "images"
    stats = {"files": 0, "kept_boxes": 0, "dropped_boxes": 0, "moved_images": 0, "rewritten": 0}
    counts = [0, 0, 0]
    if not labels_dir.is_dir():
        print(f"{split}: etiket klasoru yok, atlaniyor")
        return {**stats, "c0": 0, "c1": 0, "c2": 0}

    for label_path in list(labels_dir.glob("*.txt")):
        stats["files"] += 1
        kept_lines: list[str] = []
        dropped_here = 0
        raw = label_path.read_text(encoding="utf-8", errors="ignore")
        for line in raw.splitlines():
            parts = line.split()
            if len(parts) < 5:
                dropped_here += 1
                continue
            try:
                cls = int(float(parts[0]))
                cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            except ValueError:
                dropped_here += 1
                continue
            if cls not in (0, 1, 2):
                dropped_here += 1
                continue
            clipped = _clip_box(cx, cy, w, h)
            if clipped is None:
                dropped_here += 1
                continue
            ncx, ncy, nw, nh = clipped
            kept_lines.append(f"{cls} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
            counts[cls] += 1

        stats["dropped_boxes"] += dropped_here
        stats["kept_boxes"] += len(kept_lines)
        if not kept_lines:
            rejected_labels.mkdir(parents=True, exist_ok=True)
            rejected_images.mkdir(parents=True, exist_ok=True)
            image = _find_image(images_dir, label_path.stem)
            shutil.move(str(label_path), str(rejected_labels / label_path.name))
            if image is not None:
                shutil.move(str(image), str(rejected_images / image.name))
            stats["moved_images"] += 1
            continue
        new_text = "\n".join(kept_lines) + "\n"
        if new_text != raw and new_text != raw + "\n" and raw.replace("\r\n", "\n") != new_text:
            label_path.write_text(new_text, encoding="utf-8")
            stats["rewritten"] += 1

    for cache_name in ("labels.cache", "labels.cache.npy"):
        cache = ROOT / split / cache_name
        if cache.is_file():
            cache.unlink()
    print(
        f"{split}: dosya={stats['files']} kalan_kutu={stats['kept_boxes']} "
        f"atilan_kutu={stats['dropped_boxes']} dislanan_foto={stats['moved_images']} "
        f"siniflar normal={counts[0]} suspicious={counts[1]} shoplifting={counts[2]}"
    )
    return {**stats, "c0": counts[0], "c1": counts[1], "c2": counts[2]}


def sanitize_all() -> None:
    print("Etiketler temizleniyor...")
    sanitize_split("train")
    sanitize_split("val")


def preprocess_split_images(split: str, max_width: int = 1280) -> int:
    """Apply denoise (Gaussian blur), CLAHE contrast equalization, and standard sizing once."""
    import cv2
    from pipeline_utils import FramePreprocessor

    images_dir = ROOT / split / "images"
    if not images_dir.is_dir():
        return 0
    marker = ROOT / split / f".preprocessed_clahe_{max_width}"
    if marker.is_file():
        print(f"{split}: on-isleme daha once uygulanmis, atlaniyor.")
        return 0
    pre = FramePreprocessor(max_width=max_width, enable_clahe=True, enable_denoise=True)
    count = 0
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        im = cv2.imread(str(img_path))
        if im is None or im.size == 0:
            continue
        out = pre.process(im)
        if out is not im or im.shape[1] > max_width:
            cv2.imwrite(str(img_path), out, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            count += 1
    marker.write_text(f"processed={count}\n", encoding="utf-8")
    print(f"{split}: on-isleme (denoise + CLAHE + standart cozunurluk <= {max_width}px) tamamlandi -> {count} gorsel")
    return count


def _worker_count() -> int:
    # 12 workers filled the 23 GB RAM (no swap) and the kernel killed training.
    # Two workers still feed the 5060 and stay under the 12 GB cap.
    return 2


def _enable_fast_cuda() -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if not torch.cuda.is_available():
        raise SystemExit("CUDA gorunmuyor. Surucu ve cu128 PyTorch kurulmadan egitim baslamaz.")
    name = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {name}  VRAM: {total:.1f} GB  workers: {_worker_count()}")


def _export_fast(weights: Path) -> None:
    """After training, write FP16 TensorRT for the 5060. Fall back to ONNX."""
    try:
        import torch
        from ultralytics import YOLO
    except Exception as exc:
        print(f"Hizli motor aktarimi atlandi: {exc}")
        return
    model = YOLO(str(weights))
    if torch.cuda.is_available():
        try:
            out = model.export(format="engine", half=True, imgsz=480, device=0, dynamic=True)
            print(f"TensorRT FP16 hazir: {out}")
            return
        except Exception as exc:
            print(f"TensorRT kurulmamis ({exc}). ONNX FP16 yaziliyor.")
        try:
            out = model.export(format="onnx", half=True, imgsz=480, simplify=True, dynamic=True)
            print(f"ONNX FP16 hazir: {out}")
        except Exception as exc:
            print(f"ONNX aktarimi basarisiz: {exc}")
        return
    try:
        out = model.export(format="onnx", half=False, imgsz=480, simplify=True, dynamic=True)
        print(f"ONNX hazir: {out}")
    except Exception as exc:
        print(f"ONNX aktarimi basarisiz: {exc}")


def train(imgsz: int = 640, batch: int = 0, run_name: str = RUN_NAME, preprocess: bool = False) -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sanitize_all()
    if preprocess:
        preprocess_split_images("train", max_width=max(1280, imgsz))
        preprocess_split_images("val", max_width=max(1280, imgsz))
    _enable_fast_cuda()

    from ultralytics import YOLO

    # Auto VRAM-safe batch sizing for high-res (960 / 1280) small-object training
    if batch <= 0:
        batch = 4 if imgsz >= 1280 else (8 if imgsz >= 960 else 16)

    weights_dir = ROOT / "runs" / "detect" / run_name / "weights"
    last = weights_dir / "last.pt"
    best = weights_dir / "best.pt"
    workers = _worker_count()

    if last.is_file():
        print(f"Kayit bulundu, kaldigi epoch'tan devam: {last}")
        YOLO(str(last)).train(resume=True, device=0, workers=workers)
    else:
        print(f"Sifirdan egitim: YOLOv8s, {imgsz}px, 40 epoch, AMP acik, batch {batch}, {workers} worker")
        YOLO("yolov8s.pt").train(
            data=str(ROOT / "data.yaml"),
            epochs=40,
            imgsz=imgsz,
            batch=batch,
            device=0,
            workers=workers,
            patience=12,
            cache=False,
            amp=True,
            pretrained=True,
            optimizer="SGD",
            lr0=0.01,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3.0,
            cos_lr=True,
            mosaic=1.0,
            mixup=0.0,
            copy_paste=0.0,
            close_mosaic=10,
            degrees=3.0,
            translate=0.08,
            scale=0.50,
            shear=0.0,
            perspective=0.0,
            fliplr=0.5,
            flipud=0.0,
            hsv_h=0.015,
            hsv_s=0.55,
            hsv_v=0.40,
            erasing=0.0,
            deterministic=False,
            plots=True,
            save=True,
            save_period=5,
            project=str(ROOT / "runs" / "detect"),
            name=run_name,
            exist_ok=True,
            verbose=True,
        )

    if best.is_file():
        target = ROOT / ("shoplifting_model.pt" if run_name == RUN_NAME else f"shoplifting_model_{run_name}.pt")
        shutil.copy2(best, target)
        print(f"Bitti. Model: {target}")
        print("Bunu Ghost Detection icindeki ai_engine klasorune kopyala.")
        _export_fast(target)
    else:
        print("best.pt henuz yok. Epoch bitmeden kesildiyse ayni komutu tekrar calistir.")


def main() -> None:
    parser = argparse.ArgumentParser(description="RTX 5060 Ghost Detection egitimi")
    parser.add_argument("--sanitize-only", action="store_true", help="Sadece etiketleri temizle")
    parser.add_argument("--preprocess", action="store_true", help="Egitim oncesi Gaussian denoise + CLAHE + standart boyut uygula")
    parser.add_argument("--imgsz", type=int, default=640, help="Giris cozunurlugu (640 / 960 / 1280)")
    parser.add_argument("--batch", type=int, default=0, help="Batch boyutu (0 = imgsz'ye gore otomatik)")
    parser.add_argument("--name", default=RUN_NAME, help="Run adi (1280 icin ornegin ghost_5060_1280)")
    args = parser.parse_args()
    if args.sanitize_only:
        sanitize_all()
        return
    train(imgsz=args.imgsz, batch=args.batch, run_name=args.name, preprocess=args.preprocess)


if __name__ == "__main__":
    main()
