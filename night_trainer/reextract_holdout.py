#!/usr/bin/env python3
"""Görülmemiş DCSASS holdout videolarını güncel MediaExtractor ile `holdout2` bölümüne yeniden çıkarır.
Eski `holdout` önbelleğinde tablo özellikleri (cep/el/eşya ipuçları) hiç yoktu; eğitimde var olan
bu özellikler holdout'ta hep 0 göründüğü için ölçüm eğitimle tutarsızdı."""
from pathlib import Path

import overnight_trainer as ot

ot.should_stop = lambda: False
ROOT = ot.GHOST_5060 / "test_videolar" / "dcsass_bolunmus" / "test_gorulmemis"
vids = [(vp, lbl, f"holdout_{cls}_{vp.stem}")
        for cls, lbl in (("normal", 0), ("shoplifting", 2))
        for vp in sorted((ROOT / cls).iterdir()) if vp.suffix.lower() in (".mp4", ".avi", ".mkv")]
ex = ot.MediaExtractor(device="cuda:0" if ot.torch.cuda.is_available() else "cpu")
sk, tb = ex.process_video_list(vids, split="holdout2", dataset_tag="holdout2", max_videos=999, mine_yolo_hn=False)
print(f"holdout2 bitti: +{sk} iskelet, +{tb} tüp / {len(vids)} video", flush=True)
