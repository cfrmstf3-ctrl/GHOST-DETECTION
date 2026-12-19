#!/usr/bin/env python3
"""Multimodal füzyon (multimodal_ensemble.joblib) topluluğunu, sevk edilen YOLO26n
`shoplifting_model.pt` özellikleriyle yeniden eğitir. integrate_50epoch.py'nin B/C
aşamasını kullanır; yalnızca görülmemiş holdout F1 mevcut üretim modelini geçerse terfi eder.
Önceki üretim dosyaları checkpoints/pre_yolo26n_bak/ altında yedeklenir."""
import json
from datetime import datetime, timezone

import integrate_50epoch as ig

device = "cuda:0" if ig.torch.cuda.is_available() else "cpu"
print(f"=== YOLO26n özellikleriyle füzyon yeniden eğitimi (device={device}) ===", flush=True)
res = ig.stage_b_and_c_recalibrate_multimodal(device)
report = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "yolo": "shoplifting_model.pt (YOLO26n, 5.3MB)", "pipeline": res}
(ig.NIGHT_DIR / "retrain_mm_yolo26n_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
