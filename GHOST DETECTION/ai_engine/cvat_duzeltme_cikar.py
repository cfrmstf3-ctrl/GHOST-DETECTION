"""Extract a CVAT-ready correction dataset from missed shoplifting clips.

Reads test_videolar/rapor_dcsass.json and test_videolar/rapor.json, locates every
missed shoplifting clip (sinif == 'kacirdi'), extracts 2-3 keyframes per clip,
and writes draft YOLO labels (class 1 = suspicious, class 2 = shoplifting ONLY)
using pose/model proposals — NEVER full-frame boxes.

These are CVAT drafts for human review, NOT approved training labels.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent
ROOT = Path("/home/kpojk/Masaüstü/ghost_5060/test_videolar")
OUT = ROOT / "cvat_duzeltme"


def find_video_index(folders: list[Path]) -> dict[str, Path]:
    idx: dict[str, Path] = {}
    for folder in folders:
        if not folder.is_dir():
            continue
        for p in folder.rglob("*.mp4"):
            if p.is_file():
                idx[p.name] = p
    return idx


def sample_frame_indices(total: int, max_frames: int) -> list[int]:
    if total <= 0:
        return []
    if total <= max_frames:
        return list(range(total))
    # Pick interior keyframes (e.g. 25%, 50%, 75%) where action usually happens
    fracs = [(i + 1) / (max_frames + 1) for i in range(max_frames)]
    return sorted({min(total - 1, max(0, int(round(f * (total - 1))))) for f in fracs})


def classify_pose_draft(kps: np.ndarray, confs: np.ndarray, box: np.ndarray) -> int | None:
    """Return draft class (2=shoplifting conceal, 1=suspicious reach) or None."""
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    def ok(idx: int, c: float = 0.35) -> bool:
        return idx < len(confs) and float(confs[idx]) >= c and float(kps[idx][0]) > 1.0 and float(kps[idx][1]) > 1.0

    hips = [kps[i] for i in (11, 12) if ok(i, 0.35)]
    if not hips:
        return None
    hx = float(np.mean([float(p[0]) for p in hips]))
    hy = float(np.mean([float(p[1]) for p in hips]))

    conceal = False
    reaching = False
    for w_idx in (9, 10):
        if not ok(w_idx, 0.35):
            continue
        wx, wy = float(kps[w_idx][0]), float(kps[w_idx][1])
        dx = abs(wx - hx) / bw
        dy = (wy - hy) / bh
        if dx < 0.24 and -0.25 <= dy <= 0.18:
            conceal = True
        elif dx > 0.36:
            reaching = True
    if conceal:
        return 2
    if reaching:
        return 1
    return None


def main() -> None:
    from ultralytics import YOLO

    img_dir = OUT / "images"
    lbl_dir = OUT / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    dcsass_idx = find_video_index([ROOT / "dcsass_etiketli" / "shoplifting"])
    kisa_idx = find_video_index([ROOT / "kisa_klipler" / "shoplifting"])

    sources = [
        ("dcsass", ROOT / "rapor_dcsass.json", dcsass_idx, 2),
        ("kisa", ROOT / "rapor.json", kisa_idx, 3),
    ]

    det_model = YOLO(str(ENGINE_DIR / "shoplifting_model.pt"))
    pose_model = YOLO(str(ENGINE_DIR / "yolov8n-pose.pt"))

    manifest_rows: list[dict] = []
    total_images = 0
    total_boxes_cls2 = 0
    total_boxes_cls1 = 0
    empty_label_images = 0

    for prefix, report_path, vid_idx, frames_per_clip in sources:
        if not report_path.is_file():
            print(f"Rapor yok, atlaniyor: {report_path}")
            continue
        blob = json.loads(report_path.read_text(encoding="utf-8"))
        missed = [
            r for r in blob.get("klipler", [])
            if r.get("etiket") == "shoplifting" and r.get("sinif") == "kacirdi"
        ]
        print(f"[{prefix}] kacirilan klip: {len(missed)}", flush=True)

        for row in missed:
            vpath = vid_idx.get(row["dosya"])
            if vpath is None or not vpath.is_file():
                continue
            cap = cv2.VideoCapture(str(vpath))
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            targets = sample_frame_indices(total_f, frames_per_clip)
            for f_idx in targets:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                fh, fw = frame.shape[:2]
                if fw > 960:
                    frame = cv2.resize(frame, (960, int(fh * (960.0 / fw))))
                    fh, fw = frame.shape[:2]

                lines: list[str] = []
                # 1) First check if current model already has a theft/suspicious box >= 0.35
                dres = det_model.predict(frame, imgsz=480, conf=0.35, verbose=False)[0]
                if dres.boxes is not None and len(dres.boxes) > 0:
                    xyxy = dres.boxes.xyxy.cpu().numpy()
                    clss = dres.boxes.cls.cpu().numpy().astype(int)
                    for box, c in zip(xyxy, clss):
                        if int(c) in (1, 2):
                            x1, y1, x2, y2 = [float(v) for v in box]
                            cx = ((x1 + x2) * 0.5) / fw
                            cy = ((y1 + y2) * 0.5) / fh
                            bw = (x2 - x1) / fw
                            bh = (y2 - y1) / fh
                            if bw < 0.92 and bh < 0.92:  # Never full-frame box
                                lines.append(f"{int(c)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                                if int(c) == 2:
                                    total_boxes_cls2 += 1
                                else:
                                    total_boxes_cls1 += 1

                # 2) If model missed completely, propose person box from pose ONLY when
                #    arm-reach (suspicious=1) or pocket-conceal (shoplifting=2) is seen.
                if not lines:
                    pres = pose_model.predict(frame, imgsz=640, conf=0.30, verbose=False)[0]
                    if pres.boxes is not None and pres.keypoints is not None and len(pres.boxes) > 0:
                        pxyxy = pres.boxes.xyxy.cpu().numpy()
                        kps_all = pres.keypoints.xy.cpu().numpy()
                        kcf_all = (
                            pres.keypoints.conf.cpu().numpy()
                            if pres.keypoints.conf is not None
                            else np.ones((len(kps_all), kps_all.shape[1]), dtype=np.float32)
                        )
                        for box, kps, kcf in zip(pxyxy, kps_all, kcf_all):
                            draft_cls = classify_pose_draft(kps, kcf, box)
                            if draft_cls is None:
                                continue
                            x1, y1, x2, y2 = [float(v) for v in box]
                            cx = ((x1 + x2) * 0.5) / fw
                            cy = ((y1 + y2) * 0.5) / fh
                            bw = (x2 - x1) / fw
                            bh = (y2 - y1) / fh
                            if bw < 0.92 and bh < 0.92:
                                lines.append(f"{draft_cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                                if draft_cls == 2:
                                    total_boxes_cls2 += 1
                                else:
                                    total_boxes_cls1 += 1

                stem = f"{prefix}_{vpath.stem}_f{f_idx:05d}"
                cv2.imwrite(str(img_dir / f"{stem}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                if not lines:
                    empty_label_images += 1
                total_images += 1
                manifest_rows.append(
                    {
                        "image": f"{stem}.jpg",
                        "source": prefix,
                        "clip": row["dosya"],
                        "frame_idx": f_idx,
                        "model_kutu_in_clip": row.get("model_kutu", False),
                        "en_yuksek": row.get("en_yuksek", 0.0),
                        "draft_boxes": len(lines),
                    }
                )
            cap.release()

    (OUT / "obj.names").write_text("normal\nsuspicious\nshoplifting\n", encoding="utf-8")
    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images\nval: images\nnc: 3\nnames:\n  0: normal\n  1: suspicious\n  2: shoplifting\n",
        encoding="utf-8",
    )
    (OUT / "README_CVAT.txt").write_text(
        "CVAT Duzeltme Seti (TASLAK — onaylanmadan egitime sokma)\n"
        "- Siniflar: 0 normal, 1 suspicious, 2 shoplifting\n"
        "- Sadece hirsizlik (2) ve supheli (1) hareketlere kutu ciz / duzelt.\n"
        "- Tam kare kutu koyma; sadece hareketi yapan kisiye kutu ciz.\n"
        "- Onaylanan ciktiyi test_videolar/cvat_onayli altina kaydedip HAZIR_YOLO_DATASET/ince_ayar_cvat.py ile egit.\n",
        encoding="utf-8",
    )
    with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["image", "source", "clip", "frame_idx", "model_kutu_in_clip", "en_yuksek", "draft_boxes"],
        )
        w.writeheader()
        w.writerows(manifest_rows)

    print(
        f"CVAT_DUZELTME HAZIR: {OUT}\n"
        f"  kare={total_images}, bos_taslak={empty_label_images}, "
        f"taslak_kutu_cls1(suspicious)={total_boxes_cls1}, taslak_kutu_cls2(shoplifting)={total_boxes_cls2}"
    )


if __name__ == "__main__":
    main()
