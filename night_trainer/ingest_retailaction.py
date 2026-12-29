#!/usr/bin/env python3
"""RetailAction (Standard AI, ICCV 2025): gerçek marketlerde tavan kamerasından ürün alma/geri koyma -> kişi tüpleri.

Yalnızca NORMAL müşteri içerir: hırsızlık öğretmez, "raftan ürün alan müşteri hırsız değildir" öğretir.
Lisans: Standard.AI Dataset License. Ürüne konabilir; kaynak gösterilir, lisans metni eklenir, ürün geliri 10.000 $'ı
geçince ayrıca izin istenir, kişiler kimliklendirilmez. (ek_veri/retailaction/LICENSE)
test.tar -> eğitim, validation.tar -> yalnızca ölçüm (`olcum`); setin kendi ayrımında alışverişçiler ortak değildir.
Kullanım (GPU venv): python ingest_retailaction.py <açılmış klasör> egitim|olcum [parça toplam]
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

P = Path("/home/kpojk/Masaüstü/ghost_5060/HAZIR_YOLO_DATASET")
sys.path.insert(0, str(P))
SPAN = 4.0  # sn; diğer setlerdeki gibi 16 kare, saniyede 4


def read(job):
    """16 kare ve kişinin o karelerdeki yüz yeri; eylem yoksa parçanın ortası."""
    d, view = job
    try:
        c = json.loads((d / "metadata.json").read_text())["content"]
        cam = c["action_cam"][view]
        t = np.array([datetime.fromisoformat(x).timestamp() for x in cam["frame_timestamps"]])
        t -= t[0]
        acts = c["labels"]["action"]
        total = max(t[-1], (datetime.fromisoformat(c["segment_info"]["sampled_at_end"]) - datetime.fromisoformat(c["segment_info"]["sampled_at_start"])).total_seconds())
        a = next((x for x in acts if x["label"] == "put"), acts[0] if acts else None)
        mid = (a["start"] + a["end"]) / 2 * total if a else total / 2
        lo = max(0.0, min(mid - SPAN / 2, t[-1] - SPAN))
        want = [int(np.abs(t - x).argmin()) for x in np.linspace(lo, min(lo + SPAN, t[-1]), 16)]
        if len(set(want)) < 8:
            return None
        cap, frames = cv2.VideoCapture(str(d / f"{view}_video.mp4")), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        faces = {round(datetime.fromisoformat(x["sampled_at"]).timestamp(), 2): (x["col"], x["row"]) for x in cam["face_positions"]}
        stamps = [round(datetime.fromisoformat(x).timestamp(), 2) for x in cam["frame_timestamps"]]
        poses = cam["poses"] if len(cam["poses"]) == len(stamps) else [None] * len(stamps)
        if max(want) >= len(frames):
            return None
        return [frames[i] for i in want], [faces.get(stamps[i]) for i in want], a["label"] if a else "none", d.name, view, [joints(poses[i]) for i in want]
    except (KeyError, ValueError, IndexError, StopIteration, TypeError):
        return None


def joints(pose):
    """Etiketli iskeletin kutusu (0-1); algılayıcının tepeden göremediği karelerde kullanılır."""
    if not pose:
        return None
    xy = np.array([[v["col"], v["row"]] if isinstance(v, dict) else v[:2] for v in pose["pose"].values() if v], dtype=float)
    if len(xy) < 8:
        return None
    (x1, y1), (x2, y2) = xy.min(0), xy.max(0)
    m = 0.10 * max(x2 - x1, y2 - y1)
    return np.clip([x1 - m, y1 - m, x2 + m, y2 + m], 0, 1)


def tube(frames, faces, results, skeletons):
    """Etiketli kişinin kutusu (yüzü içeren, en küçük); motorla aynı kenar payı ve boyut."""
    boxes, last = [], None
    for f, face, r, sk in zip(frames, faces, results, skeletons):
        h, w = f.shape[:2]
        found = []
        for x1, y1, x2, y2 in r:
            if face and x1 - 12 <= face[0] * w <= x2 + 12 and y1 - 12 <= face[1] * h <= y2 + 12:
                found.append(((x2 - x1) * (y2 - y1), (x1, y1, x2, y2)))
        if not found and sk is not None:
            found.append((0, tuple(sk * [w, h, w, h])))
        last = min(found)[1] if found else last
        boxes.append((last, bool(found)))
    if sum(ok for _, ok in boxes) < 12:
        return None
    first = next(b for b, _ in boxes if b is not None)
    out = []
    for f, (b, _) in zip(frames, boxes):
        h, w = f.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in (b or first))
        px, py = int((x2 - x1) * 0.20), int((y2 - y1) * 0.14)
        crop = f[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]
        if not crop.size:
            return None
        out.append(cv2.cvtColor(cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    return np.stack(out).astype(np.uint8)


def main():
    from ucf_tubes import YOLO_PT
    from ultralytics import YOLO

    root, use = Path(sys.argv[1]), sys.argv[2]
    part, parts = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    out = P / ("temporal_tubes_yeni" if use == "egitim" else "temporal_tubes_ra_olcum")
    out.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    model, man = YOLO(str(YOLO_PT)), []
    jobs = [(d, v) for d in sorted(p for p in root.iterdir() if (p / "metadata.json").exists()) for v in ("rank0", "rank1")][part::parts]
    with ThreadPoolExecutor(8) as pool:
        for s in range(0, len(jobs), 32):
            got = [g for g in pool.map(read, jobs[s:s + 32]) if g]
            flat = [f for g in got for f in g[0]]
            res = []
            for k in range(0, len(flat), 64):
                res += [r.boxes.xyxy.cpu().numpy() for r in model.predict(flat[k:k + 64], imgsz=480, conf=0.30, classes=[0], verbose=False)]
            for i, (frames, faces, act, sid, view, sk) in enumerate(got):
                x = tube(frames, faces, res[i * 16:i * 16 + 16], sk)
                if x is None:
                    continue
                name = f"ra_{act}_{root.name}_{sid}_{view}.npy"
                np.save(out / name, x)
                man.append({"file": name, "label": 1 if act == "put" else 0, "split": "train", "source": f"ra_{act}", "video": f"ra_{root.name}_{sid}", "path": sid, "start": 0.0})
            if s % 640 == 0:
                print(s, "/", len(jobs), len(man), flush=True)
    (out / f"manifest_ra_{root.name}_{part}.json").write_text(json.dumps(man))
    print("bitti", len(man))


if __name__ == "__main__":
    main()
