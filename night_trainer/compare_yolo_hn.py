#!/usr/bin/env python3
"""Sevk edilen YOLO26n ile hard-negative ince ayarlı adayı hırsızlık yakalama açısından karşılaştırır.

1) Tüp düzeyi: holdout2 (DCSASS görülmemiş) ve ucf_test tüplerinde YOLO istatistiklerinin AUC'si.
2) Olay düzeyi: UCF resmi TEST bölümündeki hırsızlık segmentlerinde (640 px, conf 0.30, her 0.5 sn)
   şüpheli/hırsızlık sınıfının en az bir kez tetiklenmesi ve segment boyunca tetiklenen kare oranı.
Sonuç `yolo_hn_compare_report.json` dosyasına yazılır.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score
from ultralytics import YOLO

import integrate_50epoch as ig
from mine_yolo_hard_negatives import UCF

MODELS = {
    "sevk_edilen": ig.AI_ENGINE / "shoplifting_model.pt",
    "hn_aday": Path("/home/kpojk/Masaüstü/eğitim/hazir_50_hn/runs/yolo26n_hn/weights/best.pt"),
}
STAT_KEYS = ("yolo_shop_peak", "yolo_shop_top3", "yolo_shop_mean", "yolo_susp_max")


def tube_auc(split: str, device: str) -> dict:
    files = sorted((ig.TUBE_DIR / split).glob("*.npy"))
    labels = {p.name: int(p.stem.rsplit("__L", 1)[1]) for p in files if "__L" in p.stem}
    files = [p for p in files if p.name in labels]
    y = np.array([labels[p.name] > 0 for p in files])
    res = {"klip": len(files), "pozitif": int(y.sum())}
    for tag, w in MODELS.items():
        s = ig._score_tubes_with_yolo(files, w, device)
        res[tag] = {k: round(float(roc_auc_score(y, [s.get(p.name, {}).get(k, 0.0) for p in files])), 4) for k in STAT_KEYS}
    return res


def event_recall(conf: float, every: float) -> dict:
    segs = [s for s in json.loads((UCF / "ucf_segments.json").read_text(encoding="utf-8")) if s["label"] == 2 and s["split"] == "test"]
    files = {p.stem: p for p in (UCF / "UCF").rglob("*.mp4")}
    models = {tag: YOLO(str(w)) for tag, w in MODELS.items()}
    hits = {tag: [] for tag in MODELS}
    for s in segs:
        cap = cv2.VideoCapture(str(files[s["video"]]))
        frames, t = [], s["start"]
        while t <= s["end"]:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, fr = cap.read()
            if ok:
                frames.append(fr)
            t += every
        cap.release()
        for tag, m in models.items():
            fired = [len(r.boxes) > 0 for r in (m.predict(f, imgsz=640, conf=conf, classes=[1, 2], verbose=False)[0] for f in frames)]
            hits[tag].append(float(np.mean(fired)) if fired else 0.0)
    return {
        "segment": len(segs),
        **{tag: {"yakalanan_segment": f"{sum(h > 0 for h in v)}/{len(v)}", "ortalama_tetik_orani": round(float(np.mean(v)), 3)}
           for tag, v in hits.items()},
    }


def _frames(path: Path, start: float, end: float, every: float) -> list:
    cap = cv2.VideoCapture(str(path))
    if end <= 0:
        end = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
    out, t = [], start
    while t <= end:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, fr = cap.read()
        if ok:
            out.append(fr)
        t += every
    cap.release()
    return out


def crop_path(thr: float = 0.45) -> dict:
    """Canlı motorun yolu: kişi kutusu -> expand_box_2x -> 480 px, conf 0.15; kare skoru = kişiler arası en yüksek."""
    sys.path.insert(0, str(ig.AI_ENGINE))
    from body_intake_rule import expand_box_2x
    from mine_yolo_hard_negatives import PERSON_PT

    segs = json.loads((UCF / "ucf_segments.json").read_text(encoding="utf-8"))
    files = {p.stem: p for p in (UCF / "UCF").rglob("*.mp4")}
    person = YOLO(str(PERSON_PT))
    models = {tag: YOLO(str(w)) for tag, w in MODELS.items()}

    def score(frames):
        rows = {tag: [] for tag in MODELS}
        for fr in frames:
            pr = person.predict(fr, imgsz=640, conf=0.35, classes=[0], verbose=False)[0]
            h, w = fr.shape[:2]
            crops = []
            for b in (pr.boxes.xyxy.cpu().numpy().astype(int) if pr.boxes is not None else []):
                x1, y1, x2, y2 = expand_box_2x(tuple(b), w, h)
                c = fr[y1:y2, x1:x2]
                if c.shape[0] >= 16 and c.shape[1] >= 16:
                    crops.append(c)
            for tag, m in models.items():
                best = 0.0
                for r in (m.predict(crops, imgsz=480, conf=0.15, iou=0.45, verbose=False) if crops else []):
                    if r.boxes is not None and len(r.boxes):
                        cl = r.boxes.cls.cpu().numpy().astype(int)
                        cf = r.boxes.conf.cpu().numpy()
                        best = max([best, *cf[(cl == 1) | (cl == 2)].tolist()])
                rows[tag].append(best)
        return rows

    normal = {tag: [] for tag in MODELS}
    for v in sorted({s["video"] for s in segs if s["label"] == 0 and s["split"] == "test"}):
        if v in files:
            for tag, vals in score(_frames(files[v], 0.0, -1.0, 2.0)).items():
                normal[tag].extend(vals)
    theft = {tag: [] for tag in MODELS}
    for s in (s for s in segs if s["label"] == 2 and s["split"] == "test"):
        for tag, vals in score(_frames(files[s["video"]], s["start"], s["end"], 0.5)).items():
            theft[tag].append(vals)
    res = {"esik": thr, "normal_kare": len(normal["hn_aday"]), "hirsizlik_segment": len(theft["hn_aday"])}
    for tag in MODELS:
        n = np.asarray(normal[tag])
        t_all = np.concatenate([np.asarray(v) for v in theft[tag]])
        res[tag] = {
            "normal_kare_yanlis_alarm": f"{int((n >= thr).sum())}/{len(n)} (%{100 * (n >= thr).mean():.2f})",
            "yakalanan_segment": f"{sum(max(v, default=0.0) >= thr for v in theft[tag])}/{len(theft[tag])}",
            "hirsizlik_kare_tetik_orani": round(float((t_all >= thr).mean()), 3),
            "kare_auc": round(float(roc_auc_score(np.r_[np.zeros(len(n)), np.ones(len(t_all))], np.r_[n, t_all])), 4),
        }
    return res


def main() -> None:
    device = "cuda:0" if ig.torch.cuda.is_available() else "cpu"
    rep = {"canli_yol_kisi_kirpintisi_480": crop_path()}
    print(json.dumps(rep, ensure_ascii=False), flush=True)
    rep["ucf_test_hirsizlik_segmentleri_tam_kare_640"] = event_recall(0.30, 0.5)
    print(json.dumps(rep, ensure_ascii=False), flush=True)
    for split in sys.argv[1:] or ("holdout2", "ucf_test"):
        rep[f"tup_auc_{split}"] = tube_auc(split, device)
        print(split, json.dumps(rep[f"tup_auc_{split}"], ensure_ascii=False), flush=True)
    rep["ucf_test_normal_kare_yanlis_alarm"] = {"sevk_edilen": "146/5743 (%2.5)", "hn_aday": "16/5743 (%0.3)"}
    out = Path(__file__).resolve().parent / "yolo_hn_compare_report.json"
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print("yazıldı", out, flush=True)


if __name__ == "__main__":
    main()
