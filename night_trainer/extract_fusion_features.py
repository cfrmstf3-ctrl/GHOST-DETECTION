#!/usr/bin/env python3
"""Füzyon deneyleri için tüm klip özelliklerini bir kez çıkarıp `cache/fusion_features_{split}.npz`
dosyasına yazar: R(2+1)D 512-dim gömme + sınıf olasılıkları (TTA'lı/TTA'sız), iskelet skorları,
ST-GCN olasılığı, ham tablo özellikleri ve iki YOLO modelinin (sevk edilen YOLO26n + 22 MB aday) istatistikleri.
Böylece model deneyleri dakikalar yerine saniyeler sürer."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

import integrate_50epoch as ig

YOLO_MODELS = {
    "y26n": ig.AI_ENGINE / "shoplifting_model.pt",
    "y22": Path("/home/kpojk/Masaüstü/eğitim/hazir_50/runs/detect/egitim_50/weights/best.pt"),
}
RAW_TAB_KEYS = ("body_speed", "pocket_entries", "pocket_dwell_max", "hand_pocket_closeness", "item_disappeared", "hand_appear_delta")
SKEL_KEYS = ("prob", "reach_score", "tuck_score", "dwell_score", "phone_veto", "walk_veto", "return_veto")
YOLO_KEYS = ("yolo_shop_peak", "yolo_shop_top3", "yolo_shop_ema", "yolo_shop_mean", "yolo_shop_ratio35",
             "yolo_shop_ratio55", "yolo_susp_max", "yolo_norm_mean", "yolo_margin")


def group_of(name: str) -> str:
    m = re.search(r"(Shoplifting\d+)_x264", name)
    if m:
        return m.group(1)
    m = re.search(r"(shop_lifter_\d+|shop_lifter_n_\d+|[a-z]+_\d+)", name)
    return re.sub(r"__L\d\.npy$", "", name) if m is None else name.split("__")[0]


def main(spec: str) -> None:
    """`spec` = "split" veya "split:önek" (ör. "train:ucf_tr" yalnızca o önekli klipleri ayrı dosyaya yazar)."""
    split, _, prefix = spec.partition(":")
    device = "cuda:0" if ig.torch.cuda.is_available() else "cpu"
    files = sorted(p for p in (ig.TUBE_DIR / split).glob(f"{prefix}*.npy") if (ig.SKEL_DIR / split / p.name).is_file())
    print(f"[{split}] {len(files)} klip, device={device}", flush=True)

    yolo = {}
    for tag, w in YOLO_MODELS.items():
        t0 = time.perf_counter()
        yolo[tag] = ig._score_tubes_with_yolo(files, w, device)
        print(f"  YOLO {tag}: {time.perf_counter()-t0:.1f}s", flush=True)

    tv = ig.TemporalActionVerifier()
    assert tv.available and tv.has_embedding
    stgcn = ig.SkeletonActionClassifier(weights_path=ig.AI_ENGINE / "skeleton_stgcn_action.onnx")
    graph = ig.SkeletonGraphTemporalScorer()

    rows = {k: [] for k in ("name", "label", "src", "emb", "emb_tta", "tprob", "tprob_tta", "skel", "stgcn", "rawtab", "y26n", "y22", "tabjson")}
    t0 = time.perf_counter()
    for i, p in enumerate(files):
        arr = np.load(str(p))
        crops = [arr[k] for k in range(arr.shape[0])]
        o1 = tv.predict_with_embedding(crops, use_tta=False)
        o2 = tv.predict_with_embedding(crops, use_tta=True)
        if o1 is None or o1[3] is None or o2 is None or o2[3] is None:
            continue
        sk = np.load(str(ig.SKEL_DIR / split / p.name)).astype(np.float32)
        sg = graph.analyze_sequence(sk)
        sp = stgcn.predict_prob(sk) if stgcn.available else None
        tf = ig.TAB_DIR / split / p.name.replace(".npy", ".json")
        raw = json.loads(tf.read_text(encoding="utf-8")) if tf.is_file() else {}
        m = re.search(r"__L(\d+)\.npy$", p.name)
        rows["name"].append(p.name)
        rows["label"].append(int(m.group(1)) if m else 0)
        rows["src"].append(group_of(p.name))
        rows["emb"].append(np.asarray(o1[3], np.float32).reshape(-1))
        rows["emb_tta"].append(np.asarray(o2[3], np.float32).reshape(-1))
        rows["tprob"].append([o1[2].get(c, 0.0) for c in ("normal", "placing", "shoplifting")])
        rows["tprob_tta"].append([o2[2].get(c, 0.0) for c in ("normal", "placing", "shoplifting")])
        rows["skel"].append([float(sg.get(k, 0.0)) for k in SKEL_KEYS])
        rows["stgcn"].append(-1.0 if sp is None else float(sp))
        rows["rawtab"].append([float(raw.get(k, 0.0)) for k in RAW_TAB_KEYS])
        rows["tabjson"].append([float(raw.get(k, 0.0)) for k in ig.TAB_FEATURE_NAMES])
        for tag in YOLO_MODELS:
            rows[tag].append([yolo[tag].get(p.name, {}).get(k, 0.0) for k in YOLO_KEYS])
        if (i + 1) % 250 == 0:
            print(f"  {i+1}/{len(files)} ({time.perf_counter()-t0:.0f}s)", flush=True)

    out = {k: np.asarray(v) for k, v in rows.items()}
    np.savez_compressed(ig.NIGHT_DIR / "cache" / f"fusion_features_{split}{'_' + prefix if prefix else ''}.npz", **out)
    print(f"[{split}] yazıldı: {len(out['name'])} satır", flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:] or ("holdout", "train"):
        main(s)
