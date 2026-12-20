#!/usr/bin/env python3
"""UCF-Crime gerçek mağaza CCTV bölümlerini (ucf_segments.json) füzyon eğitim önbelleğine ekler.

Her bölüm kısa bir mp4'e kesilir ve overnight_trainer.MediaExtractor ile üretimdekiyle aynı
iskelet (24,17,6) + kişi tüpü (16,112,112,3) + tablo özelliklerine çevrilir.
  * UCF resmi train bölümü  -> cache/*/train   (önek `ucf_tr_`)
  * UCF resmi test bölümü   -> cache/*/ucf_test (yalnızca ölçüm için)
Holdout'taki DCSASS videoları (Shoplifting010/013/021/022/036/038) eğitime asla girmez.
"""

from __future__ import annotations

import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2

import overnight_trainer as ot

UCF = Path("/home/kpojk/Masaüstü/ghost_5060/ek_veri/hf_ucf")
HOLDOUT_VIDEOS = {"Shoplifting010", "Shoplifting013", "Shoplifting021", "Shoplifting022", "Shoplifting036", "Shoplifting038"}
MAX_NORMAL_PER_VIDEO = 10
MAX_SEG_SEC = 14.0
TMP_DIR = ot.RAW_DL_DIR / "ucf_seg_tmp"

# overnight_trainer'ın STOP dosyası bu tek seferlik işi durdurmasın
ot.should_stop = lambda: False


def cut_segment(src: Path, start: float, end: float, dst: Path) -> bool:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return False
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, start) * 1000.0)
    wr = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = 0
    while n < int((end - start) * fps):
        ok, fr = cap.read()
        if not ok:
            break
        wr.write(fr)
        n += 1
    cap.release()
    wr.release()
    return n >= int(fps * 1.5)


def build_jobs():
    segs = json.loads((UCF / "ucf_segments.json").read_text(encoding="utf-8"))
    files = {p.stem: p for p in (UCF / "UCF").rglob("*.mp4")}
    rng = random.Random(42)
    per_video = defaultdict(list)
    for s in segs:
        per_video[(s["video"], s["split"], s["label"])].append(s)
    jobs = defaultdict(list)
    for (video, split, label), lst in per_video.items():
        vid_key = video.replace("_x264", "")
        if split == "train" and vid_key in HOLDOUT_VIDEOS:
            continue
        if video not in files:
            continue
        if label == 0 and len(lst) > MAX_NORMAL_PER_VIDEO:
            lst = rng.sample(lst, MAX_NORMAL_PER_VIDEO)
        out_split = "train" if split == "train" else "ucf_test"
        for s in lst:
            st, en = float(s["start"]), float(s["end"])
            k = 0
            while st < en - 1.5:
                jobs[out_split].append((files[video], st, min(en, st + MAX_SEG_SEC), label, f"ucf_{'tr' if split == 'train' else 'te'}_{video}_{int(s['start']*10)}_{k}"))
                st += MAX_SEG_SEC
                k += 1
    return jobs


def main() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    for sp, lst in jobs.items():
        print(f"{sp}: {len(lst)} bölüm (hırsızlık={sum(1 for j in lst if j[3] == 2)})", flush=True)
    ex = ot.MediaExtractor(device="cuda:0" if ot.torch.cuda.is_available() else "cpu")
    for sp in ("ucf_test", "train"):
        lst = jobs.get(sp, [])
        done = 0
        for i, (src, st, en, label, uid) in enumerate(lst):
            if (ot.TUBE_DIR / sp / f"{uid}__L{label}.npy").is_file():
                continue
            tmp = TMP_DIR / f"{uid}.mp4"
            if cut_segment(src, st, en, tmp):
                sk, tb = ex.process_video_list([(tmp, label, uid)], split=sp, dataset_tag="ucf", mine_yolo_hn=False)
                done += tb
            tmp.unlink(missing_ok=True)
            if (i + 1) % 100 == 0:
                print(f"  [{sp}] {i+1}/{len(lst)} işlendi, +{done} tüp", flush=True)
        print(f"[{sp}] bitti: +{done} tüp", flush=True)
    ex.close()
    shutil.rmtree(TMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
