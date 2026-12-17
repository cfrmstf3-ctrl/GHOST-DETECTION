"""Masaüstü/eğitim zip'lerini tek YOLO setinde birleştirip 50 epoch eğitir.

Üretim modeli 3 sınıftır: 0 normal, 1 suspicious, 2 shoplifting.
Roboflow paketlerinde aynı isim farklı indekste duruyor; kutu yazılırken
isimden sınıfa çevrilir. Ürün, çanta ve sepet kutuları davranış sınıfı
değildir, atılır. Kutusuz videolar ve DCSASS bu eğitime girmez.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path("/home/kpojk/Masaüstü/eğitim")
OUT = ROOT / "hazir_50"
BASE_WEIGHTS = Path(
    "/home/kpojk/Masaüstü/GHOST-DETECTION-main/GHOST DETECTION/ai_engine/shoplifting_model.pt"
)
ENGINE_COPIES = (
    BASE_WEIGHTS,
    Path(
        "/home/kpojk/Masaüstü/GHOST-DETECTION-main/GHOST-DETECTION-main/GHOST DETECTION/ai_engine/shoplifting_model.pt"
    ),
)

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_SIDE = 0.008

# Kutu etiketi yok, ya da bu projede eğitimde kullanılmamalı.
SKIP_ZIPS = {
    "archive.zip",  # DATASET4 ile aynı CCTV paketi
    "RetailS-main.zip",  # kod ve örnek gif, etiket yok
    "DATASET1.zip",  # sadece mp4
    "DATASET3.zip",  # DCSASS videoları; hırsızlık dışı sınıflar da var, kutu yok
    "DATASET6.zip",  # sadece mp4
    "DATASET10.zip",  # sadece mp4
    "DATASET12.zip",  # video + kare başına kutu olmayan roi listesi
}

CLASS_BY_NAME = {
    "normal": 0,
    "regular": 0,
    "not shoplifting": 0,
    "suspicious": 1,
    "suspect": 1,
    "medium": 1,
    "pickup": 1,
    "product picked": 1,
    "security alert": 1,
    "shoplifting": 2,
    "theft": 2,
}


def _norm_name(name: str) -> str:
    text = name.strip().lower().replace("_", " ").replace("-", " ")
    return " ".join(text.split())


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


def _safe(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    return cleaned.strip("._")[:48] or "kaynak"


def _load_names(z: zipfile.ZipFile) -> list[str] | None:
    yamls = [n for n in z.namelist() if n.endswith("data.yaml") and not n.endswith("/")]
    if not yamls:
        return None
    yamls.sort(key=lambda n: (n.count("/"), len(n)))
    data = yaml.safe_load(z.read(yamls[0]).decode("utf-8", "replace"))
    names = data.get("names")
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    if isinstance(names, list):
        return [str(n) for n in names]
    return None


def _split_kind(member: str) -> tuple[str, str, str] | None:
    parts = member.split("/")
    if len(parts) < 3:
        return None
    for i, part in enumerate(parts[:-1]):
        low = part.lower()
        nxt = parts[i + 1].lower()
        if low in {"train", "valid", "val", "test"} and nxt in {"images", "labels"}:
            split = "train" if low == "train" else ("test" if low == "test" else "val")
            rel = "/".join(parts[i + 2 :])
            if not rel or rel.endswith("/"):
                return None
            return split, nxt, rel
    return None


def _parse_boxes(text: str, names: list[str], forced: int | None) -> tuple[list[str], int, int]:
    kept: list[str] = []
    dropped = 0
    had_box = False
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            if parts:
                dropped += 1
            continue
        had_box = True
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            dropped += 1
            continue
        if forced is None:
            if cls < 0 or cls >= len(names):
                dropped += 1
                continue
            mapped = CLASS_BY_NAME.get(_norm_name(names[cls]))
            if mapped is None:
                dropped += 1
                continue
        else:
            mapped = forced
        clipped = _clip_box(cx, cy, w, h)
        if clipped is None:
            dropped += 1
            continue
        ncx, ncy, nw, nh = clipped
        kept.append(f"{mapped} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
    return kept, dropped, int(had_box)


def _reset_out() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val"):
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT / split / "labels").mkdir(parents=True, exist_ok=True)


def _write_pair(
    image_bytes: bytes,
    ext: str,
    lines: list[str],
    split: str,
    tag: str,
    index: int,
    seen: set[str],
) -> tuple[Path, Path] | None:
    digest = hashlib.sha1(image_bytes).hexdigest()
    if digest in seen:
        return None
    seen.add(digest)
    stem = f"{tag}_{index:06d}"
    image_path = OUT / split / "images" / f"{stem}{ext}"
    label_path = OUT / split / "labels" / f"{stem}.txt"
    image_path.write_bytes(image_bytes)
    label_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    return image_path, label_path


def _holdout_if_needed(train_pairs: list[tuple[Path, Path]], val_count: int) -> int:
    if val_count > 0 or len(train_pairs) < 8:
        return val_count
    moved = 0
    for i, (image_path, label_path) in enumerate(list(train_pairs)):
        if i % 7 != 0:
            continue
        dest_image = OUT / "val" / "images" / image_path.name
        dest_label = OUT / "val" / "labels" / label_path.name
        image_path.rename(dest_image)
        label_path.rename(dest_label)
        moved += 1
    return moved


def _ingest_roboflow(zpath: Path, seen: set[str]) -> dict:
    tag = _safe(zpath.stem)
    stat = Counter()
    with zipfile.ZipFile(zpath) as zf:
        names = _load_names(zf)
        if not names:
            stat["hata"] = 1
            return {"kaynak": zpath.name, "durum": "data.yaml yok", **{k: int(v) for k, v in stat.items()}}
        members = [n for n in dict.fromkeys(zf.namelist()) if _split_kind(n)]
        labels: dict[tuple[str, str], str] = {}
        images: list[tuple[str, str, str]] = []
        for member in members:
            parsed = _split_kind(member)
            if parsed is None:
                continue
            split, kind, rel = parsed
            if kind == "labels" and rel.lower().endswith(".txt"):
                labels[(split, Path(rel).stem)] = member
            elif kind == "images" and Path(rel).suffix.lower() in IMAGE_EXT:
                images.append((split, rel, member))
        images.sort(key=lambda item: (0 if item[0] == "train" else 1, item[2]))
        train_pairs: list[tuple[Path, Path]] = []
        val_count = 0
        index = 0
        for split, rel, member in images:
            label_member = labels.get((split, Path(rel).stem))
            if label_member is None:
                stat["etiketsiz"] += 1
                continue
            text = zf.read(label_member).decode("utf-8", "replace")
            lines, dropped, had_box = _parse_boxes(text, names, None)
            stat["atilan_kutu"] += dropped
            if had_box and not lines:
                stat["yalniz_yanlis_sinif"] += 1
                continue
            blob = zf.read(member)
            if not blob:
                stat["bos_dosya"] += 1
                continue
            written = _write_pair(blob, Path(rel).suffix.lower(), lines, "train" if split == "train" else "val", tag, index, seen)
            index += 1
            if written is None:
                stat["tekrar"] += 1
                continue
            for line in lines:
                stat[f"sinif_{line.split()[0]}"] += 1
            if split == "train":
                train_pairs.append(written)
                stat["train"] += 1
            else:
                val_count += 1
                stat["val"] += 1
        moved = _holdout_if_needed(train_pairs, val_count)
        if moved and val_count == 0:
            stat["train"] -= moved
            stat["val"] += moved
            stat["ayrilan_val"] = moved
    return {
        "kaynak": zpath.name,
        "siniflar": names,
        "durum": "alindi",
        **{k: int(v) for k, v in stat.items()},
    }


def _ingest_cctv_pose(zpath: Path, seen: set[str]) -> dict:
    """DATASET4 poz etiketidir. Sınıf kare adından okunur, sadece kutu alınır."""
    tag = "cctv_dataset4"
    stat = Counter()
    train_pairs: list[tuple[Path, Path]] = []
    with zipfile.ZipFile(zpath) as zf:
        images = [
            n
            for n in zf.namelist()
            if "/images/" in n and Path(n).suffix.lower() in IMAGE_EXT and "/annotated_" not in n
        ]
        index = 0
        for member in sorted(images):
            stem = Path(member).stem
            low = stem.lower()
            if "not_shoplifting" in low:
                forced = 0
            elif "shoplifting" in low:
                forced = 2
            else:
                stat["etiketsiz"] += 1
                continue
            label_member = member.replace("/images/", "/labels/")
            label_member = str(Path(label_member).with_suffix(".txt"))
            if label_member not in zf.namelist():
                alt = "/".join(member.split("/")[:-2] + ["labels", stem + ".txt"])
                label_member = alt if alt in zf.namelist() else ""
            if not label_member:
                stat["etiketsiz"] += 1
                continue
            text = zf.read(label_member).decode("utf-8", "replace")
            lines, dropped, had_box = _parse_boxes(text, ["person"], forced)
            stat["atilan_kutu"] += dropped
            if not lines:
                stat["yalniz_yanlis_sinif"] += int(had_box)
                continue
            blob = zf.read(member)
            written = _write_pair(blob, Path(member).suffix.lower(), lines, "train", tag, index, seen)
            index += 1
            if written is None:
                stat["tekrar"] += 1
                continue
            train_pairs.append(written)
            stat["train"] += 1
            for line in lines:
                stat[f"sinif_{line.split()[0]}"] += 1
        moved = _holdout_if_needed(train_pairs, 0)
        stat["train"] -= moved
        stat["val"] += moved
    return {"kaynak": zpath.name, "durum": "pozdan kutu, sinif dosya adindan", **{k: int(v) for k, v in stat.items()}}


def build() -> dict:
    _reset_out()
    seen: set[str] = set()
    report = []
    zips = sorted(p for p in ROOT.glob("*.zip") if p.is_file())
    for zpath in zips:
        if zpath.name in SKIP_ZIPS:
            report.append({"kaynak": zpath.name, "durum": "atlandi"})
            print(f"atlandi: {zpath.name}")
            continue
        print(f"okunuyor: {zpath.name}")
        if zpath.name == "DATASET4.zip":
            item = _ingest_cctv_pose(zpath, seen)
        else:
            item = _ingest_roboflow(zpath, seen)
        report.append(item)
        print(
            f"  train={item.get('train', 0)} val={item.get('val', 0)} "
            f"tekrar={item.get('tekrar', 0)} yanlis_sinif={item.get('yalniz_yanlis_sinif', 0)}"
        )
        gc.collect()
    train_n = len(list((OUT / "train" / "images").glob("*")))
    val_n = len(list((OUT / "val" / "images").glob("*")))
    if train_n < 100 or val_n < 20:
        raise SystemExit(f"Veri seti eksik: train={train_n} val={val_n}")
    data_yaml = {
        "path": str(OUT),
        "train": "train/images",
        "val": "val/images",
        "nc": 3,
        "names": {0: "normal", 1: "suspicious", 2: "shoplifting"},
    }
    (OUT / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    summary = {"train": train_n, "val": val_n, "kaynaklar": report}
    (OUT / "rapor.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / ".hazir").write_text(f"train={train_n}\nval={val_n}\n", encoding="utf-8")
    print(f"hazir: train={train_n} val={val_n}")
    return summary


def _worker_count() -> int:
    # 12 worker, takas olmayan 23 GB RAM'i doldurup eğitimi öldürüyordu.
    return 2


def train(epochs: int, batch: int) -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")

    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise SystemExit("CUDA yok. RTX 5060 surucusu ve cu128 PyTorch olmadan egitim baslamaz.")
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    print(
        f"GPU: {torch.cuda.get_device_name(0)}  "
        f"bos={free_bytes / 1024**3:.2f} GB / {total_bytes / 1024**3:.2f} GB  "
        f"batch={batch} workers={_worker_count()} cache=kapali"
    )
    if free_bytes < 3 * 1024**3:
        raise SystemExit("Ekran kartinda 3 GB bos bellek yok. Baska bir GPU isini kapat.")

    run_dir = OUT / "runs" / "detect" / "egitim_50"
    last = run_dir / "weights" / "last.pt"
    best = run_dir / "weights" / "best.pt"
    workers = _worker_count()
    if last.is_file():
        print(f"kaldigi yerden: {last}")
        YOLO(str(last)).train(resume=True, device=0, workers=workers)
    else:
        if not BASE_WEIGHTS.is_file():
            raise SystemExit(f"Baslangic agirligi yok: {BASE_WEIGHTS}")
        print(f"egitim: {epochs} epoch, imgsz=640, batch={batch}, taban={BASE_WEIGHTS.name}")
        YOLO(str(BASE_WEIGHTS)).train(
            data=str(OUT / "data.yaml"),
            epochs=epochs,
            imgsz=640,
            batch=batch,
            device=0,
            workers=workers,
            patience=epochs,
            cache=False,
            amp=True,
            pretrained=True,
            optimizer="SGD",
            lr0=0.005,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3.0,
            cos_lr=True,
            mosaic=1.0,
            mixup=0.0,
            copy_paste=0.0,
            close_mosaic=10,
            degrees=0.0,
            translate=0.08,
            scale=0.30,
            shear=0.0,
            perspective=0.0,
            fliplr=0.5,
            flipud=0.0,
            hsv_h=0.015,
            hsv_s=0.45,
            hsv_v=0.35,
            erasing=0.0,
            deterministic=False,
            plots=True,
            save=True,
            save_period=-1,
            project=str(OUT / "runs" / "detect"),
            name="egitim_50",
            exist_ok=True,
            verbose=True,
        )
    if not best.is_file():
        raise SystemExit("best.pt yazilmadi")
    for dest in ENGINE_COPIES:
        if not dest.parent.is_dir():
            continue
        backup = dest.with_name("shoplifting_model_50epoch_oncesi.pt")
        if dest.is_file() and not backup.is_file():
            shutil.copy2(dest, backup)
        shutil.copy2(best, dest)
        print(f"model guncellendi: {dest}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    if args.rebuild or not (OUT / ".hazir").is_file():
        build()
    elif not (OUT / "data.yaml").is_file():
        build()
    if args.build_only:
        return
    train(args.epochs, args.batch)


if __name__ == "__main__":
    main()
