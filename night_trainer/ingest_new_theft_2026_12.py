#!/usr/bin/env python3
"""29 Aralık 2026'da bulunan iki yeni setten kişi tüpü (RGB, 16x112x112) çıkarır -> temporal_tubes_yeni/.

zenodo : Zenodo 10149996 (Muneer & Saddique, CC BY 4.0, atıf zorunlu). Klip düzeyinde etiket.
mall   : Kaggle rahulsonboro/uncut-retail-surveillance-videos. Lisans "Other", koşul YAZILI DEĞİL:
         yazılı izin gelmeden bu veriyle eğitilen model ürüne konmaz (kaynak adı `mall_*`, kolayca ayrılır).
         Hırsızlıklar telefonla, normaller güvenlik kamerasıyla çekilmiş; model çekim türünü öğrenmesin diye saklama
         anları elle işaretlendi ve aynı videoların saklama içermeyen anları "normal" olarak eklendi.
         Ürünün poşete konduğu videolar (normal alışverişe benzer) kullanılmadı.
Kullanım (GPU venv): python ingest_new_theft_2026_12.py zenodo|mall|dedupe
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

G = Path("/home/kpojk/Masaüstü/ghost_5060")
P = G / "HAZIR_YOLO_DATASET"
sys.path.insert(0, str(P))
OUT = P / "temporal_tubes_yeni"

# video kimliği -> (saklama aralıkları sn, saklama olmayan aralıklar sn); 1 sn aralıklı karelere bakılarak
MALL = {
    "f79ff604": ([(4, 9), (17, 21)], []),
    "2d119c7b": ([(0, 7), (8, 15), (14, 20)], [(45, 50)]),
    "6943bdf4": ([(9, 15), (15, 21), (21, 27)], [(28, 31)]),
    "f6f96fdd": ([], [(19, 24)]),
    "6c4ce58c": ([(10, 16), (16, 21), (50, 55)], []),
    "8b7932b9": ([(0, 6), (6, 12), (29, 36), (37, 44)], [(45, 50)]),
    "fb3ea924": ([(19, 24), (32, 38), (42, 47)], [(12, 17)]),
    "56e0de20": ([(2, 8), (16, 22)], []),
    "910ec857": ([(4, 10), (11, 16), (31, 39)], []),
}


def jobs(which):
    import cv2

    root = G / "ek_veri"
    if which == "zenodo":
        for label, folder in ((2, "shoplifting"), (0, "normal")):
            for v in sorted((root / "zenodo_10149996" / folder).rglob("*.mp4")):
                yield v, 0.0, 1e9, label, "zenodo_" + ("shop" if label else "norm"), "zen_" + re.sub(r"[_ ]*Trim.*", "", v.stem), 1
        return
    for v in sorted((root / "mall_rahulsonboro" / "theft").glob("*.mp4")):
        if v.stem[-8:] in MALL:
            for label, spans in zip((2, 0), MALL[v.stem[-8:]]):
                for a, b in spans:
                    yield v, a, b, label, "mall_tel_" + ("shop" if label else "norm"), "mall_" + v.stem[-8:], 1
    for v in sorted((root / "mall_rahulsonboro" / "normal").glob("*.mp4")):
        n = cv2.VideoCapture(str(v)).get(cv2.CAP_PROP_FRAME_COUNT)
        if n:
            yield v, 0.0, 1e9, 0, "mall_cctv_norm", "mall_" + v.stem.split("_clip_")[0], 3


def extract(which):
    from ucf_tubes import YOLO_PT, segment_tubes
    from ultralytics import YOLO

    model = YOLO(str(YOLO_PT))
    OUT.mkdir(exist_ok=True)
    man = []
    for n, (v, a, b, label, source, group, tracks) in enumerate(jobs(which)):
        for k, tube in enumerate(segment_tubes(model, v, a, b, max_tracks=tracks)):
            name = f"{source}_{group}_{n:04d}_{k}.npy"
            np.save(OUT / name, tube)
            man.append({"file": name, "label": label, "split": "train", "source": source, "video": group, "path": str(v), "start": a})
        if n % 100 == 0:
            print(n, len(man), flush=True)
    (OUT / f"manifest_{which}.json").write_text(json.dumps(man, indent=1))
    print(which, Counter((m["source"], m["label"]) for m in man), "video", len({m["video"] for m in man}))


def dedupe():
    """Bizde zaten olan (veya test kümesindeki) görüntülerin kopyalarını bulur; sonucu kopyalar.json'a yazar."""
    from train_temporal_v3 import items

    def sig(p):
        t = np.load(p)[[2, 8, 13]].mean(-1)
        t = t.reshape(3, 14, 8, 14, 8).mean((2, 4)).ravel()
        t = t - t.mean()
        return t / (np.linalg.norm(t) + 1e-6)

    tr, te = items(new=False)
    old = [t[0] for t in tr + te]
    new = [OUT / m["file"] for f in OUT.glob("manifest_*.json") for m in json.loads(f.read_text())]
    A, B = np.stack([sig(p) for p in old]), np.stack([sig(p) for p in new])
    s = B @ A.T
    best = s.max(1)
    print("en yakin benzerlik yuzdelikleri", np.quantile(best, [0.5, 0.9, 0.95, 0.99, 1]).round(3))
    copies = {new[i].name: [old[s[i].argmax()].name, round(float(best[i]), 3)] for i in np.flatnonzero(best > 0.97)}
    (OUT / "kopyalar.json").write_text(json.dumps(copies, indent=1))
    print("kopya", len(copies), "/", len(new), list(copies.items())[:6])


if __name__ == "__main__":
    dedupe() if sys.argv[1] == "dedupe" else extract(sys.argv[1])
