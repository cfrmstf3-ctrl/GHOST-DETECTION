#!/usr/bin/env python3
"""Hazır eğitilmiş büyük video modelleriyle (VideoMAE-K400, X-CLIP) kişi tüplerinden gömme çıkarır.
Klip sırası `cache/fusion_features_{spec}.npz` ile birebir aynıdır; çıktı `cache/pre_{model}_{spec}.npz`.
X-CLIP için ayrıca hırsızlık/normal metin istemlerine sıfır-atış benzerlikleri yazılır.

Kullanım: python extract_pretrained_video.py videomae|xclip SPEC [SPEC ...]   (SPEC: train, holdout2, ucf_test, train_ucf_tr)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

CACHE = Path(__file__).resolve().parent / "cache"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
XCLIP_PROMPTS = (
    "a person stealing an item from a store shelf",
    "a person hiding a product in their pocket",
    "a person putting merchandise into their bag or clothes",
    "a shoplifter concealing goods",
    "a person shopping normally in a store",
    "a person walking in a store",
    "a person paying at the cashier",
    "a person looking at products on a shelf",
)


def tube_path(spec: str, name: str) -> Path:
    split = "train" if spec.startswith("train") else spec
    return CACHE / "tubes" / split / name


def load_model(kind: str):
    if kind == "videomae":
        from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
        mid = "MCG-NJU/videomae-base-finetuned-kinetics"
        return VideoMAEImageProcessor.from_pretrained(mid), VideoMAEForVideoClassification.from_pretrained(mid).to(DEVICE).eval().half()
    from transformers import XCLIPModel, XCLIPProcessor
    mid = "microsoft/xclip-base-patch32"
    return XCLIPProcessor.from_pretrained(mid), XCLIPModel.from_pretrained(mid).to(DEVICE).eval().half()


@torch.no_grad()
def run(kind: str, spec: str, proc, model, batch: int = 16) -> None:
    names = np.load(CACHE / f"fusion_features_{spec}.npz")["name"]
    embs, zs = [], []
    text_in = proc(text=list(XCLIP_PROMPTS), return_tensors="pt", padding=True).to(DEVICE) if kind == "xclip" else None
    for i in range(0, len(names), batch):
        vids = []
        for n in names[i : i + batch]:
            arr = np.load(tube_path(spec, n))[..., ::-1]  # BGR -> RGB
            idx = np.linspace(0, len(arr) - 1, 16 if kind == "videomae" else 8).round().astype(int)
            vids.append(list(arr[idx]))
        if kind == "videomae":
            px = proc(vids, return_tensors="pt")["pixel_values"].to(DEVICE).half()
            out = model.videomae(px)
            emb = model.fc_norm(out.last_hidden_state.mean(1)) if model.fc_norm is not None else out.last_hidden_state.mean(1)
            embs.append(emb.float().cpu().numpy())
        else:
            px = proc.image_processor(vids, return_tensors="pt")["pixel_values"].to(DEVICE).half()
            out = model(input_ids=text_in["input_ids"], attention_mask=text_in["attention_mask"], pixel_values=px)
            zs.append(out.logits_per_video.float().cpu().numpy())
            embs.append(out.video_embeds.float().cpu().numpy())
        if (i // batch) % 20 == 0:
            print(f"  [{kind}:{spec}] {i + len(vids)}/{len(names)}", flush=True)
    out = {"name": names, "emb": np.concatenate(embs)}
    if zs:
        out["zs"] = np.concatenate(zs)
    np.savez_compressed(CACHE / f"pre_{kind}_{spec}.npz", **out)
    print(f"[{kind}:{spec}] yazıldı: {out['emb'].shape}", flush=True)


if __name__ == "__main__":
    kind = sys.argv[1]
    proc, model = load_model(kind)
    for spec in sys.argv[2:]:
        run(kind, spec, proc, model)
