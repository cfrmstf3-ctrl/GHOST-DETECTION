"""Draw this camera's shelf (rectangle or polygon) on one frame and save it in shelves.json.

Usage:
  python reyon_ciz.py --camera "Reyon 1" --source 0
  python reyon_ciz.py --camera "Reyon 1" --image kare.jpg
  python reyon_ciz.py --camera "Reyon 1" --source video.mp4 --polygon
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from detector import DetectorConfig, ShopliftingDetector


def select_polygon(frame: np.ndarray) -> list[tuple[float, float]]:
    fh, fw = frame.shape[:2]
    pts: list[tuple[int, int]] = []
    win = "Reyon Cokgen (Sol tik: nokta, Sag tik: geri al, ENTER: kaydet, ESC: iptal)"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        vis = frame.copy()
        cv2.putText(vis, f"Nokta: {len(pts)} | ENTER: kaydet, ESC: iptal", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
        for p in pts:
            cv2.circle(vis, p, 5, (0, 200, 255), -1)
        if len(pts) >= 2:
            cv2.polylines(vis, [np.array(pts, dtype=np.int32)], isClosed=(len(pts) >= 3), color=(255, 180, 40), thickness=2)
        cv2.imshow(win, vis)
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 10) and len(pts) >= 3:
            break
        if key == 27:
            pts = []
            break
    cv2.destroyAllWindows()
    return [(x / fw, y / fh) for x, y in pts]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default="Ana Kasa / Reyon Kamerasi 1")
    parser.add_argument("--source", default="0")
    parser.add_argument("--image", default="")
    parser.add_argument("--polygon", action="store_true", help="Egik raf icin cokgen secimi")
    args = parser.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
    else:
        cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            frame = None
    if frame is None or frame.size == 0:
        raise SystemExit("Kare alinamadi.")

    engine = ShopliftingDetector(DetectorConfig())
    if args.polygon:
        poly = select_polygon(frame)
        if len(poly) < 3:
            raise SystemExit("Cokgen secilmedi.")
        engine.set_shelf_polygon(args.camera, poly)
        print(f"REYON_COKGEN_KAYIT {args.camera} {engine.shelves[args.camera]}")
        return

    preview = frame.copy()
    cv2.putText(preview, "Raf bandini sec, ENTER", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
    rect = cv2.selectROI("Reyon", preview, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    x, y, w, h = [int(v) for v in rect]
    if w < 8 or h < 8:
        raise SystemExit("Reyon secilmedi.")
    fh, fw = frame.shape[:2]
    roi = (x / fw, y / fh, (x + w) / fw, (y + h) / fh)
    engine.set_shelf(args.camera, roi)
    print(f"REYON_KAYIT {args.camera} {engine.shelves[args.camera]}")


if __name__ == "__main__":
    main()
