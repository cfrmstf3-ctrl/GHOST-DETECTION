#!/usr/bin/env python3
"""Çapraz doğrulamayla seçilen ayarı eğitip INT8 ONNX olarak yazar: `f0..f3` (o katın videolarını görmemiş modeller,
canlı ölçüm için) ve `full` (tüm eğitim verisi, ürüne aday). Biten dosya atlanır.
Kullanım: python export_temporal_cv.py [--arm mixup_zenodo] [--stop 2] [--models f0,f1,f2,f3]
"""
import argparse
import json

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from train_temporal_cv import ARMS, CONFIGS, FOLDS, OUT, RA_SHARE, allowed, fold_of, sample_weights, train
from train_temporal_v3 import items, load

EPOCHS, STEPS = 5, 110  # çapraz doğrulamadaki öğrenme hızı takvimi


class Stop(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="mixup_eski", choices=ARMS)
    ap.add_argument("--models", default=",".join(["full", *(f"f{k}" for k in range(FOLDS))]))
    ap.add_argument("--stop", type=int, default=2, help="takvimin kaçıncı turunda durulacağı")
    a = ap.parse_args()
    config, data = ARMS[a.arm]
    dst = OUT / f"{a.arm}_t{a.stop}"
    dst.mkdir(parents=True, exist_ok=True)
    tr, _ = items()
    folds = fold_of(tr)  # süzmeden önce: katlar çapraz doğrulamadakiyle aynı kalır
    tr = [t for t in tr if allowed(t, data)]
    X, y = load(tr), np.array([t[1] for t in tr])
    (dst / "folds.json").write_text(json.dumps(folds, indent=1))
    for name in a.models.split(","):
        out = dst / f"{name}_int8.onnx"
        if out.exists():
            continue
        fit = np.array([i for i, t in enumerate(tr) if name == "full" or f"f{folds.get(t[2])}" != name])

        def after(ep, model, loss, sec, name=name, out=out):
            print(f"{name} tur {ep} kayip {loss:.3f} {sec:.0f}sn", flush=True)
            if ep < a.stop:
                return
            model = model.float().cpu().eval()
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, dst / f"{name}.pt")
            fp = dst / f"{name}_fp.onnx"
            torch.onnx.export(model, torch.randn(1, 3, 16, 112, 112), str(fp), input_names=["video"], output_names=["logits"],
                              dynamic_axes={"video": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
            quantize_dynamic(str(fp), str(out), weight_type=QuantType.QUInt8)
            fp.unlink()
            raise Stop

        try:
            train(X, y[fit], sample_weights([tr[i] for i in fit], y[fit], RA_SHARE.get(a.arm, 0.4)), CONFIGS[config], EPOCHS, STEPS, after_epoch=after, rows=fit)
        except Stop:
            pass
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
