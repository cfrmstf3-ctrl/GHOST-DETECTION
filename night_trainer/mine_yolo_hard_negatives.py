#!/usr/bin/env python3
"""Gerçek mağaza CCTV'sinde YOLO hard-negative madenciliği.

UCF-Crime'ın hırsızlık içermeyen mağaza videolarında (yalnızca resmi TRAIN bölümü) sevk edilen
`shoplifting_model.pt`'nin "şüpheli / hırsızlık" dediği kareler toplanır. Bu videolarda hırsızlık
olmadığı için o karelerdeki tüm kişiler `0: normal` olarak etiketlenir (kişi kutuları ayrı bir
yolov8n kişi dedektöründen gelir). Çıktı, mevcut eğitim setine eklenecek YOLO formatlı klasördür:
  <out>/images/*.jpg, <out>/labels/*.txt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

UCF = Path("/home/kpojk/Masaüstü/ghost_5060/ek_veri/hf_ucf")
AI_ENGINE = Path(__file__).resolve().parent.parent / "GHOST DETECTION" / "ai_engine"
PERSON_PT = Path("/home/kpojk/Masaüstü/ghost_5060/HAZIR_YOLO_DATASET/yolov8n.pt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every-sec", type=float, default=2.0)
    ap.add_argument("--min-gap-sec", type=float, default=4.0)
    ap.add_argument("--per-video", type=int, default=25)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--split", default="train", help="UCF resmi bölümü; 'test' yalnızca ölçüm içindir")
    ap.add_argument("--weights", type=Path, default=AI_ENGINE / "shoplifting_model.pt")
    ap.add_argument("--dry-run", action="store_true", help="kaydetme, yalnızca yanlış alarm oranını say")
    a = ap.parse_args()
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / "labels").mkdir(parents=True, exist_ok=True)

    segs = json.loads((UCF / "ucf_segments.json").read_text(encoding="utf-8"))
    train_normal = sorted({s["video"] for s in segs if s["label"] == 0 and s["split"] == a.split})
    files = {p.stem: p for p in (UCF / "UCF").rglob("*.mp4")}
    vids = [files[v] for v in train_normal if v in files]
    shop = YOLO(str(a.weights))
    person = YOLO(str(PERSON_PT))
    total_frames = total_fp = 0
    for vi, vp in enumerate(vids):
        cap = cv2.VideoCapture(str(vp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps * a.every_sec)))
        idx, saved, last_t = 0, 0, -1e9
        while saved < a.per_video:
            ok = cap.grab()
            if not ok:
                break
            idx += 1
            if idx % step:
                continue
            ok, fr = cap.retrieve()
            if not ok:
                break
            total_frames += 1
            t = idx / fps
            r = shop.predict(fr, imgsz=640, conf=a.conf, classes=[1, 2], verbose=False)[0]
            if r.boxes is None or len(r.boxes) == 0 or t - last_t < a.min_gap_sec:
                continue
            if a.dry_run:
                total_fp += 1
                last_t = t
                continue
            pr = person.predict(fr, imgsz=640, conf=0.35, classes=[0], verbose=False)[0]
            h, w = fr.shape[:2]
            lines = []
            for x1, y1, x2, y2 in (pr.boxes.xyxy.cpu().numpy() if pr.boxes is not None else []):
                lines.append(f"0 {(x1 + x2) / 2 / w:.5f} {(y1 + y2) / 2 / h:.5f} {(x2 - x1) / w:.5f} {(y2 - y1) / h:.5f}")
            name = f"ucfhn_{vp.stem}_{idx}"
            cv2.imwrite(str(a.out / "images" / f"{name}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (a.out / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            saved += 1
            total_fp += 1
            last_t = t
        cap.release()
        if (vi + 1) % 20 == 0:
            print(f"  {vi + 1}/{len(vids)} video, {total_frames} kare tarandı, {total_fp} yanlış alarm karesi", flush=True)
    print(f"bitti: {len(vids)} video, {total_frames} kare, {total_fp} hard-negative kare "
          f"(kare başı yanlış alarm oranı %{100.0 * total_fp / max(1, total_frames):.1f}, aralık kısıtı sonrası)", flush=True)


if __name__ == "__main__":
    main()
