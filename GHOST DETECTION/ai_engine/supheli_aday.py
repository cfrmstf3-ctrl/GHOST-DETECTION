"""Mine 'suspicious' boxes: arm out, not yet in the pocket.

Writes a YOLO set CVAT can import (class 1 = suspicious). These are proposals
for a person to check, not a replacement for the finished best.pt.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
from ultralytics import YOLO


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "gercek_kamera"
    out = Path(__file__).resolve().parent / "supheli_aday"
    img_dir = out / "images"
    lbl_dir = out / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    pose_path = Path(__file__).resolve().parent / "yolov8n-pose.pt"
    pose = YOLO(str(pose_path))
    kept = 0
    for video in sorted(root.rglob("*.mp4")):
        cap = cv2.VideoCapture(str(video))
        index = 0
        while kept < 240:
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            if index % 12:
                continue
            res = pose.predict(frame, imgsz=640, conf=0.35, verbose=False)[0]
            if res.keypoints is None or res.boxes is None:
                continue
            xy = res.keypoints.xy.cpu().numpy()
            conf = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else None
            boxes = res.boxes.xyxy.cpu().numpy()
            fh, fw = frame.shape[:2]
            lines = []
            for i, box in enumerate(boxes):
                if i >= len(xy):
                    continue
                kps = xy[i]
                cf = conf[i] if conf is not None else None
                if len(kps) < 12:
                    continue
                hips = []
                for idx in (11, 12):
                    if cf is None or cf[idx] > 0.35:
                        hips.append(kps[idx])
                if len(hips) < 1:
                    continue
                reaching = False
                for w_idx in (9, 10):
                    if cf is not None and cf[w_idx] <= 0.35:
                        continue
                    wx, wy = float(kps[w_idx][0]), float(kps[w_idx][1])
                    hx = float(sum(p[0] for p in hips) / len(hips))
                    hy = float(sum(p[1] for p in hips) / len(hips))
                    bw = max(1.0, float(box[2] - box[0]))
                    dx = abs(wx - hx) / bw
                    dy = (wy - hy) / max(1.0, float(box[3] - box[1]))
                    in_pocket = dx < 0.22 and -0.05 < dy < 0.25
                    if dx > 0.38 and not in_pocket:
                        reaching = True
                if not reaching:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box]
                cx = ((x1 + x2) * 0.5) / fw
                cy = ((y1 + y2) * 0.5) / fh
                bw = (x2 - x1) / fw
                bh = (y2 - y1) / fh
                lines.append(f"1 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            if not lines:
                continue
            stem = f"{video.stem}_{index:05d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), frame)
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            kept += 1
        cap.release()
    (out / "data.yaml").write_text(
        "path: .\ntrain: images\nval: images\nnc: 3\nnames:\n  0: normal\n  1: suspicious\n  2: shoplifting\n",
        encoding="utf-8",
    )
    print(f"SUPHELI_ADAY {kept} -> {out}")


if __name__ == "__main__":
    main()
