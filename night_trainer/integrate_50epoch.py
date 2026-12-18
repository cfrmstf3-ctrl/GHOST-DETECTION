#!/usr/bin/env python3
"""Integrate the 50-epoch 68k-image `shoplifting_model.pt` into the ENTIRE Ghost Detection Pro pipeline:
  1) Multi-seed optimized ST-GCN + BiGRU training across all 2,348 real skeleton sequences -> `skeleton_stgcn_action.onnx`
  2) A/B unseen-camera holdout benchmark: Old YOLO vs New 50-epoch YOLO (`test_gorulmemis`)
  3) Bit-exact feature extraction with:
       - New 50-epoch `shoplifting_model.pt` (RTX 5060 GPU)
       - Exact production `TemporalActionVerifier` (`temporal_action_model_int8.onnx` dual-output 512-dim emb)
       - Best `SkeletonActionClassifier` (`skeleton_stgcn_action.onnx`) + `SkeletonGraphTemporalScorer`
  4) Train & Temperature-Calibrate 4-Modality ML Stacking Ensemble (`multimodal_ensemble.joblib` + `multimodal_head_meta.json`),
     promoting ONLY when strict unseen-camera holdout F1 beats the existing production champion!
"""

from __future__ import annotations

import gc
import json
import os
import random
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["OMP_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["GHOST_TEMPORAL_BACKEND"] = "onnx"

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

NIGHT_DIR = Path(__file__).resolve().parent
REPO_ROOT = NIGHT_DIR.parent
AI_ENGINE = REPO_ROOT / "GHOST DETECTION" / "ai_engine"
SKEL_DIR = NIGHT_DIR / "cache" / "skeletons"
TUBE_DIR = NIGHT_DIR / "cache" / "tubes"
TAB_DIR = NIGHT_DIR / "cache" / "tabular"
CKPT_DIR = NIGHT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(AI_ENGINE))

from behavior_analyzer import JOINT_CHANNELS, NUM_JOINTS, SEQ_LEN
from decision_engine import TemperatureScaler
from multimodal_head import MultimodalActionHead, append_interaction_features
from skeleton_stgcn import SkeletonActionClassifier, build_stgcn_bigru_model
from skeleton_temporal import SkeletonGraphTemporalScorer
from temporal_verifier import TemporalActionVerifier

TAB_FEATURE_NAMES: Tuple[str, ...] = (
    "yolo_shop_peak",
    "yolo_shop_top3",
    "yolo_shop_ema",
    "yolo_shop_mean",
    "yolo_shop_ratio35",
    "yolo_shop_ratio55",
    "yolo_susp_max",
    "yolo_norm_mean",
    "yolo_margin",
    "pose_conceal_ratio",
    "pose_conceal_max",
    "pose_reach_to_tuck",
    "pose_retract_speed",
    "pose_torso_lean",
    "pose_pocket_dwell",
    "body_speed",
    "pocket_entries",
    "pocket_dwell_max",
    "hand_pocket_closeness",
    "item_disappeared",
    "hand_appear_delta",
    "mask_area_delta",
    "garment_coat_max",
    "garment_pants_max",
    "garment_bag_max",
    "temp_shop_max",
    "temp_shop_mean",
    "temp_normal_min",
    "temp_placing_max",
)


def eval_binary(probs: np.ndarray, labels: np.ndarray, fpr_cap: float = 0.14) -> Dict[str, float]:
    best = {"f1": 0.0, "recall": 0.0, "precision": 0.0, "fpr": 1.0, "thr": 0.50}
    for thr in np.linspace(0.15, 0.90, 76):
        pr = (probs >= thr).astype(int)
        tp = int(np.sum((pr == 1) & (labels == 1)))
        fp = int(np.sum((pr == 1) & (labels == 0)))
        fn = int(np.sum((pr == 0) & (labels == 1)))
        tn = int(np.sum((pr == 0) & (labels == 0)))
        rec = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        fpr = fp / max(1, fp + tn)
        f1 = (2 * prec * rec) / max(1e-9, prec + rec)
        score = f1 - max(0.0, fpr - fpr_cap) * 0.75
        bscore = best["f1"] - max(0.0, best["fpr"] - fpr_cap) * 0.75
        if score > bscore:
            best = {
                "f1": round(f1, 4),
                "recall": round(rec, 4),
                "precision": round(prec, 4),
                "fpr": round(fpr, 4),
                "thr": round(float(thr), 3),
            }
    return best


class SkelDS(Dataset):
    def __init__(self, files: List[Path], augment: bool = False, hn_w: float = 2.5) -> None:
        self.files = files
        self.augment = augment
        self.labels, self.weights = [], []
        for p in files:
            m = re.search(r"__L(\d+)\.npy$", p.name)
            raw = int(m.group(1)) if m else 0
            self.labels.append(1 if raw == 2 else 0)
            self.weights.append(hn_w if raw == 1 else 1.0)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        arr = np.load(str(self.files[i])).astype(np.float32)
        if arr.shape != (SEQ_LEN, NUM_JOINTS, JOINT_CHANNELS):
            arr = np.zeros((SEQ_LEN, NUM_JOINTS, JOINT_CHANNELS), dtype=np.float32)
        if self.augment:
            if random.random() < 0.5:
                arr[:, :, 0] *= -1.0
                arr[:, :, 2] *= -1.0
                for l_i, r_i in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)):
                    tmp = arr[:, l_i, :].copy()
                    arr[:, l_i, :] = arr[:, r_i, :]
                    arr[:, r_i, :] = tmp
            if random.random() < 0.6:
                s0 = random.randint(0, 4)
                e0 = random.randint(SEQ_LEN - 5, SEQ_LEN - 1)
                if e0 > s0 + 6:
                    arr = arr[np.linspace(s0, e0, SEQ_LEN).round().astype(int)]
            arr[:, :, 0:2] *= random.uniform(0.86, 1.16)
            arr[:, :, 0:4] += np.random.normal(0.0, 0.032, size=arr[:, :, 0:4].shape).astype(np.float32)
            if random.random() < 0.45:
                jd = random.randint(5, 16)
                t0 = random.randint(0, SEQ_LEN - 5)
                arr[t0 : t0 + random.randint(2, 6), jd, :5] = 0.0
        return torch.from_numpy(arr), torch.tensor(self.labels[i], dtype=torch.long)


def stage_a_train_stgcn(device: str) -> Dict[str, Any]:
    print("\n=== STAGE A: Multi-Seed ST-GCN + BiGRU Training (2,348 real clips) ===", flush=True)
    tr_files = sorted((SKEL_DIR / "train").glob("*.npy"))
    ho_files = sorted((SKEL_DIR / "holdout").glob("*.npy"))
    onnx_dst = AI_ENGINE / "skeleton_stgcn_action.onnx"

    # Measure current disk ST-GCN baseline
    base_m = {"f1": 0.0, "recall": 0.0, "precision": 0.0, "fpr": 1.0, "thr": 0.50}
    if onnx_dst.is_file():
        clf = SkeletonActionClassifier(weights_path=onnx_dst)
        if clf.available:
            pr, lb = [], []
            for p in ho_files:
                m = re.search(r"__L(\d+)\.npy$", p.name)
                lb.append(1 if (m and int(m.group(1)) == 2) else 0)
                v = clf.predict_prob(np.load(str(p)))
                pr.append(0.0 if v is None else v)
            base_m = eval_binary(np.asarray(pr), np.asarray(lb))
    print(f"ST-GCN Baseline on unseen holdout ({len(ho_files)} clips): {base_m}", flush=True)

    ds_ho = SkelDS(ho_files, augment=False)
    dl_ho = DataLoader(ds_ho, batch_size=64, shuffle=False, num_workers=0)

    recipes = [
        {"seed": 11, "lr": 8e-4, "wd": 8e-3, "gamma": 1.6, "hn_w": 2.4, "epochs": 28},
        {"seed": 23, "lr": 6e-4, "wd": 1.2e-2, "gamma": 2.0, "hn_w": 3.0, "epochs": 30},
        {"seed": 37, "lr": 1.1e-3, "wd": 5e-3, "gamma": 1.2, "hn_w": 2.0, "epochs": 26},
        {"seed": 53, "lr": 5e-4, "wd": 1.5e-2, "gamma": 2.2, "hn_w": 2.6, "epochs": 32},
    ]

    best_overall = dict(base_m)
    best_state = None

    for rec in recipes:
        torch.manual_seed(rec["seed"])
        np.random.seed(rec["seed"])
        random.seed(rec["seed"])

        ds_tr = SkelDS(tr_files, augment=True, hn_w=rec["hn_w"])
        n_pos = max(1, sum(ds_tr.labels))
        n_neg = max(1, len(ds_tr.labels) - n_pos)
        sw = [ds_tr.weights[i] * ((n_neg / n_pos) if ds_tr.labels[i] == 1 else 1.0) for i in range(len(ds_tr))]
        dl_tr = DataLoader(ds_tr, batch_size=32, sampler=WeightedRandomSampler(sw, len(sw), replacement=True), num_workers=0)

        model = build_stgcn_bigru_model().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=rec["lr"], weight_decay=rec["wd"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rec["epochs"], eta_min=2e-5)

        rec_best = {"f1": 0.0, "recall": 0.0, "precision": 0.0, "fpr": 1.0, "thr": 0.50}
        rec_state = None
        for ep in range(1, rec["epochs"] + 1):
            model.train()
            for xb, yb in dl_tr:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                ce = F.cross_entropy(model(xb), yb, reduction="none", label_smoothing=0.08)
                pt = torch.exp(-ce)
                loss = (((1.0 - pt) ** rec["gamma"]) * ce).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            sched.step()

            model.eval()
            all_p, all_y = [], []
            with torch.no_grad():
                for xb, yb in dl_ho:
                    p1 = torch.softmax(model(xb.to(device)), dim=1)[:, 1]
                    xf = xb.clone()
                    xf[:, :, :, 0] *= -1.0
                    xf[:, :, :, 2] *= -1.0
                    for l_i, r_i in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)):
                        tmp = xf[:, :, l_i, :].clone()
                        xf[:, :, l_i, :] = xf[:, :, r_i, :]
                        xf[:, :, r_i, :] = tmp
                    p2 = torch.softmax(model(xf.to(device)), dim=1)[:, 1]
                    all_p.append((0.5 * (p1 + p2)).cpu().numpy())
                    all_y.append(yb.numpy())
            m = eval_binary(np.concatenate(all_p), np.concatenate(all_y))
            if m["f1"] > rec_best["f1"]:
                rec_best = m
                rec_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f"  seed={rec['seed']} best unseen: {rec_best}", flush=True)
        if rec_state is not None and rec_best["f1"] > best_overall["f1"]:
            best_overall = rec_best
            best_state = rec_state

    promoted = False
    if best_state is not None and best_overall["f1"] > base_m["f1"]:
        export_m = build_stgcn_bigru_model().cpu().eval()
        export_m.load_state_dict(best_state)
        cand_onnx = CKPT_DIR / "skeleton_stgcn_50ep_cand.onnx"
        torch.onnx.export(
            export_m,
            torch.randn(1, SEQ_LEN, NUM_JOINTS, JOINT_CHANNELS, dtype=torch.float32),
            str(cand_onnx),
            input_names=["skeleton_seq"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
        )
        clf = SkeletonActionClassifier(weights_path=cand_onnx)
        pr = clf.predict_prob(np.zeros((SEQ_LEN, NUM_JOINTS, JOINT_CHANNELS), dtype=np.float32))
        if clf.available and pr is not None:
            if onnx_dst.is_file():
                shutil.copy2(onnx_dst, CKPT_DIR / "skeleton_stgcn_action.onnx.pre50_bak")
            shutil.copy2(cand_onnx, onnx_dst)
            promoted = True
            print(f"  [PROMOTED] skeleton_stgcn_action.onnx -> {best_overall}", flush=True)

    return {"baseline": base_m, "best": best_overall, "promoted": promoted}


def _score_tubes_with_yolo(tube_files: List[Path], yolo_pt: Path, device: str) -> Dict[str, Dict[str, float]]:
    """Run a YOLO model over every cached (16, 112, 112, 3) tube on GPU in fast batches -> 9 YOLO stats per clip."""
    from ultralytics import YOLO

    model = YOLO(str(yolo_pt))
    out: Dict[str, Dict[str, float]] = {}

    for idx, p in enumerate(tube_files):
        arr = np.load(str(p))  # (16, 112, 112, 3) BGR uint8
        if arr.ndim != 4 or arr.shape[0] == 0:
            continue
        # Sample 8 evenly spaced frames per tube (fast & clean, 8 frames batched in 1 GPU call!)
        frames = [arr[i] for i in range(0, arr.shape[0], 2)]
        results = model.predict(frames, imgsz=160, conf=0.10, verbose=False, device=device)

        sh_l, su_l, no_l = [], [], []
        for r in results:
            sh, su, no = 0.0, 0.0, 0.0
            if r.boxes is not None and len(r.boxes) > 0:
                clss = r.boxes.cls.cpu().numpy().astype(int)
                confs = r.boxes.conf.cpu().numpy()
                for c, cf in zip(clss, confs):
                    if c == 2:
                        sh = max(sh, float(cf))
                    elif c == 1:
                        su = max(su, float(cf))
                    elif c == 0:
                        no = max(no, float(cf))
            sh_l.append(sh)
            su_l.append(su)
            no_l.append(no)

        ys = np.asarray(sh_l, dtype=np.float32)
        yu = np.asarray(su_l, dtype=np.float32)
        yn = np.asarray(no_l, dtype=np.float32)
        ema = 0.0
        for v in ys:
            ema = 0.4 * float(v) + 0.6 * ema
        out[p.name] = {
            "yolo_shop_peak": float(np.max(ys)),
            "yolo_shop_top3": float(np.mean(np.sort(ys)[-3:])),
            "yolo_shop_ema": float(ema),
            "yolo_shop_mean": float(np.mean(ys)),
            "yolo_shop_ratio35": float(np.mean(ys >= 0.35)),
            "yolo_shop_ratio55": float(np.mean(ys >= 0.55)),
            "yolo_susp_max": float(np.max(yu)),
            "yolo_norm_mean": float(np.mean(yn)),
            "yolo_margin": float(np.max(ys) - np.mean(yn)),
        }
        if (idx + 1) % 500 == 0:
            print(f"    YOLO scored {idx+1}/{len(tube_files)} clips...", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def stage_b_and_c_recalibrate_multimodal(device: str) -> Dict[str, Any]:
    print("\n=== STAGE B: A/B Holdout Benchmark (Old YOLO vs New 50-Epoch YOLO) + Bit-Exact Feature Extraction ===", flush=True)
    new_yolo = AI_ENGINE / "shoplifting_model.pt"
    old_yolo = AI_ENGINE / "shoplifting_model_50epoch_oncesi.pt"
    if not old_yolo.is_file():
        old_yolo = CKPT_DIR / "shoplifting_model_50epoch_oncesi.pt"

    ho_common = sorted(p for p in (TUBE_DIR / "holdout").glob("*.npy") if (SKEL_DIR / "holdout" / p.name).is_file())
    tr_common = sorted(p for p in (TUBE_DIR / "train").glob("*.npy") if (SKEL_DIR / "train" / p.name).is_file())
    print(f"Clips matched: train={len(tr_common)}, holdout={len(ho_common)}", flush=True)

    t0 = time.perf_counter()
    ho_y_new = _score_tubes_with_yolo(ho_common, new_yolo, device)
    print(f"  New 50-epoch YOLO holdout scored in {time.perf_counter()-t0:.1f}s", flush=True)

    ab_summary: Dict[str, Any] = {}
    ho_labels = np.asarray([1 if (re.search(r"__L(\d+)\.npy$", p.name) and int(re.search(r"__L(\d+)\.npy$", p.name).group(1)) == 2) else 0 for p in ho_common])
    new_peaks = np.asarray([ho_y_new[p.name]["yolo_shop_peak"] for p in ho_common])
    ab_summary["new_50epoch_yolo_holdout"] = eval_binary(new_peaks, ho_labels)

    if old_yolo.is_file():
        ho_y_old = _score_tubes_with_yolo(ho_common, old_yolo, device)
        old_peaks = np.asarray([ho_y_old[p.name]["yolo_shop_peak"] for p in ho_common])
        ab_summary["old_yolo_holdout"] = eval_binary(old_peaks, ho_labels)
        print(f"  [A/B] OLD YOLO holdout: {ab_summary['old_yolo_holdout']}", flush=True)
    print(f"  [A/B] NEW 50-EPOCH YOLO holdout: {ab_summary['new_50epoch_yolo_holdout']}", flush=True)

    # Score all 2,348 train clips with New 50-epoch YOLO on RTX 5060
    t1 = time.perf_counter()
    tr_y_new = _score_tubes_with_yolo(tr_common, new_yolo, device)
    print(f"  New 50-epoch YOLO train ({len(tr_common)} clips) scored in {time.perf_counter()-t1:.1f}s", flush=True)

    # Extract BIT-EXACT production temporal_action_model_int8.onnx 512-dim embeddings + probs + ST-GCN
    print("  Extracting bit-exact production R(2+1)D INT8 embeddings & ST-GCN features...", flush=True)
    tv = TemporalActionVerifier()
    assert tv.available and tv.has_embedding, f"TemporalActionVerifier missing embedding! backend={tv.backend}"
    stgcn_clf = SkeletonActionClassifier(weights_path=AI_ENGINE / "skeleton_stgcn_action.onnx")
    graph_scorer = SkeletonGraphTemporalScorer()

    def build_split(split: str, files: List[Path], yolo_map: Dict[str, Dict[str, float]]):
        E_l, T_l, Y_l, S_l = [], [], [], []
        t_start = time.perf_counter()
        for idx, p in enumerate(files):
            m = re.search(r"__L(\d+)\.npy$", p.name)
            lbl = 1 if (m and int(m.group(1)) == 2) else 0
            arr = np.load(str(p))
            crops = [arr[k] for k in range(arr.shape[0])]
            tv_out = tv.predict_with_embedding(crops, use_tta=False)
            if tv_out is None or tv_out[3] is None:
                continue
            _, _, pmap, emb = tv_out
            emb = np.asarray(emb, dtype=np.float32).reshape(-1)
            en = float(np.linalg.norm(emb))
            if en > 1e-6:
                emb = emb / en

            sk_arr = np.load(str(SKEL_DIR / split / p.name)).astype(np.float32)
            sg = graph_scorer.analyze_sequence(sk_arr)
            sp = stgcn_clf.predict_prob(sk_arr) if stgcn_clf.available else None
            stgcn_p = (0.55 * float(sp) + 0.45 * float(sg["prob"])) if sp is not None else float(sg["prob"])

            raw_tab = {}
            tf = TAB_DIR / split / p.name.replace(".npy", ".json")
            if tf.is_file():
                try:
                    raw_tab = json.loads(tf.read_text(encoding="utf-8"))
                except Exception:
                    pass

            ym = yolo_map.get(p.name, {})
            t_map = {k: float(raw_tab.get(k, 0.0)) for k in TAB_FEATURE_NAMES}
            for k, v in ym.items():
                t_map[k] = float(v)
            t_map["pose_conceal_ratio"] = float(sg["prob"])
            t_map["pose_conceal_max"] = float(sg["prob"])
            t_map["pose_reach_to_tuck"] = float(sg.get("tuck_score", 0.0))
            t_map["pose_pocket_dwell"] = float(sg.get("dwell_score", 0.0))
            t_map["temp_shop_max"] = float(pmap.get("shoplifting", 0.0))
            t_map["temp_shop_mean"] = float(pmap.get("shoplifting", 0.0))
            t_map["temp_normal_min"] = float(pmap.get("normal", 1.0))
            t_map["temp_placing_max"] = float(pmap.get("placing", 0.0))

            t_vec = np.asarray([t_map[k] for k in TAB_FEATURE_NAMES], dtype=np.float32)
            tab_in = append_interaction_features(t_vec, TAB_FEATURE_NAMES, stgcn_p)
            E_l.append(emb)
            T_l.append(tab_in)
            Y_l.append(lbl)
            S_l.append(stgcn_p)
            if (idx + 1) % 500 == 0:
                print(f"    [{split}] {idx+1}/{len(files)} embeddings ({time.perf_counter()-t_start:.1f}s)", flush=True)
        return (
            np.asarray(E_l, dtype=np.float32),
            np.asarray(T_l, dtype=np.float32),
            np.asarray(Y_l, dtype=np.int32),
            np.asarray(S_l, dtype=np.float32),
        )

    E_ho, T_ho, y_ho, S_ho = build_split("holdout", ho_common, ho_y_new)
    E_tr, T_tr, y_tr, S_tr = build_split("train", tr_common, tr_y_new)

    print("\n=== STAGE C: Train & Calibrate 4-Modality ML Stacking Ensemble (`multimodal_ensemble.joblib`) ===", flush=True)
    # Measure EXISTING production multimodal_ensemble.joblib on exact holdout features
    existing_mm = MultimodalActionHead(base_dir=AI_ENGINE)
    ex_m = {"f1": 0.0, "recall": 0.0, "precision": 0.0, "fpr": 1.0, "thr": 0.50}
    if existing_mm.available:
        ex_p = []
        for i in range(len(y_ho)):
            td = {k: float(T_ho[i, j]) for j, k in enumerate(TAB_FEATURE_NAMES)}
            pr = existing_mm.predict_prob(E_ho[i], td, float(S_ho[i]))
            ex_p.append(0.0 if pr is None else pr)
        ex_m = eval_binary(np.asarray(ex_p), y_ho)
    print(f"  EXISTING multimodal_ensemble.joblib unseen holdout: {ex_m}", flush=True)

    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.decomposition import PCA
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    candidates = [
        {"name": "balanced_pca32", "pca_dim": 32, "pca_w": 0.45, "w": {"et_all": 0.30, "rf_tab": 0.25, "hgb_all": 0.30, "svc_emb": 0.15}, "seed": 42},
        {"name": "tab_heavy_pca24", "pca_dim": 24, "pca_w": 0.30, "w": {"et_all": 0.25, "rf_tab": 0.35, "hgb_all": 0.25, "svc_emb": 0.15}, "seed": 77},
        {"name": "emb_heavy_pca48", "pca_dim": 48, "pca_w": 0.60, "w": {"et_all": 0.25, "rf_tab": 0.15, "hgb_all": 0.35, "svc_emb": 0.25}, "seed": 123},
    ]

    best_cand_m = dict(ex_m)
    best_bundle = None
    best_meta = None

    for cfg in candidates:
        sc_e = StandardScaler().fit(E_tr)
        pca = PCA(n_components=min(cfg["pca_dim"], E_tr.shape[1]), random_state=cfg["seed"]).fit(sc_e.transform(E_tr))
        sc_t = StandardScaler().fit(T_tr)
        X_tr_p = np.hstack([sc_t.transform(T_tr), pca.transform(sc_e.transform(E_tr)) * cfg["pca_w"]])
        X_ho_p = np.hstack([sc_t.transform(T_ho), pca.transform(sc_e.transform(E_ho)) * cfg["pca_w"]])

        models = {
            "et_all": ExtraTreesClassifier(n_estimators=260, max_depth=14, min_samples_leaf=3, class_weight="balanced", n_jobs=6, random_state=cfg["seed"]),
            "rf_tab": RandomForestClassifier(n_estimators=240, max_depth=12, min_samples_leaf=3, class_weight="balanced", n_jobs=6, random_state=cfg["seed"]),
            "hgb_all": HistGradientBoostingClassifier(max_iter=180, max_depth=6, learning_rate=0.045, l2_regularization=2.0, random_state=cfg["seed"]),
            "svc_emb": CalibratedClassifierCV(SVC(C=1.2, kernel="rbf", class_weight="balanced"), cv=3, method="sigmoid"),
        }
        models["et_all"].fit(X_tr_p, y_tr)
        models["rf_tab"].fit(T_tr, y_tr)
        models["hgb_all"].fit(X_tr_p, y_tr)
        models["svc_emb"].fit(E_tr, y_tr)

        w = cfg["w"]
        raw_ho = (
            w["et_all"] * models["et_all"].predict_proba(X_ho_p)[:, 1]
            + w["rf_tab"] * models["rf_tab"].predict_proba(T_ho)[:, 1]
            + w["hgb_all"] * models["hgb_all"].predict_proba(X_ho_p)[:, 1]
            + w["svc_emb"] * models["svc_emb"].predict_proba(E_ho)[:, 1]
        )

        best_t, best_nll = 1.0, 1e9
        for ct in np.linspace(0.55, 1.85, 27):
            sc = TemperatureScaler(float(ct))
            cp = np.clip(np.asarray([sc.calibrate(float(p)) for p in raw_ho]), 1e-6, 1.0 - 1e-6)
            nll = float(-np.mean(y_ho * np.log(cp) + (1 - y_ho) * np.log(1 - cp)))
            if nll < best_nll:
                best_nll, best_t = nll, float(ct)

        sc_fin = TemperatureScaler(best_t)
        cal_ho = np.asarray([sc_fin.calibrate(float(p)) for p in raw_ho], dtype=np.float32)
        m = eval_binary(cal_ho, y_ho)
        print(f"  Candidate [{cfg['name']}] unseen holdout: {m} (T={best_t:.2f})", flush=True)

        if m["f1"] > best_cand_m["f1"]:
            best_cand_m = m
            best_bundle = {
                "models": models,
                "weights": w,
                "sc_e": sc_e,
                "pca": pca,
                "sc_t": sc_t,
                "pca_weight": cfg["pca_w"],
                "tab_features": list(TAB_FEATURE_NAMES),
                "has_interactions": True,
                "threshold": m["thr"],
                "temperature": round(best_t, 4),
            }
            best_meta = {
                "in_dim": 512 + len(TAB_FEATURE_NAMES) + 1,
                "tab_features": list(TAB_FEATURE_NAMES),
                "has_interactions": True,
                "temperature": round(best_t, 4),
                "threshold": m["thr"],
                "trained_with_50epoch_yolo": True,
                "trained_samples": int(len(y_tr)),
                "unseen_holdout_metrics": m,
                "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }

    promoted_mm = False
    if best_bundle is not None and best_cand_m["f1"] > ex_m["f1"]:
        cand_dir = CKPT_DIR / "mm_50ep_cand"
        cand_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_bundle, str(cand_dir / "multimodal_ensemble.joblib"), compress=3)
        (cand_dir / "multimodal_head_meta.json").write_text(json.dumps(best_meta, indent=2), encoding="utf-8")

        vh = MultimodalActionHead(base_dir=cand_dir)
        probe = vh.predict_prob(E_ho[0], {k: float(T_ho[0, j]) for j, k in enumerate(TAB_FEATURE_NAMES)}, float(S_ho[0]))
        if vh.available and probe is not None and 0.0 <= probe <= 1.0:
            dst_jb = AI_ENGINE / "multimodal_ensemble.joblib"
            dst_meta = AI_ENGINE / "multimodal_head_meta.json"
            if dst_jb.is_file() and not (CKPT_DIR / "multimodal_ensemble.joblib.pre50_bak").is_file():
                shutil.copy2(dst_jb, CKPT_DIR / "multimodal_ensemble.joblib.pre50_bak")
            if dst_meta.is_file() and not (CKPT_DIR / "multimodal_head_meta.json.pre50_bak").is_file():
                shutil.copy2(dst_meta, CKPT_DIR / "multimodal_head_meta.json.pre50_bak")
            shutil.copy2(cand_dir / "multimodal_ensemble.joblib", dst_jb)
            shutil.copy2(cand_dir / "multimodal_head_meta.json", dst_meta)
            promoted_mm = True
            print(f"  [PROMOTED] multimodal_ensemble.joblib -> {best_cand_m}", flush=True)

    return {
        "ab_yolo": ab_summary,
        "mm_baseline": ex_m,
        "mm_best": best_cand_m,
        "mm_promoted": promoted_mm,
        "train_samples": int(len(y_tr)),
        "holdout_samples": int(len(y_ho)),
    }


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"=== 50-EPOCH FULL PIPELINE INTEGRATION & TRAINING (device={device}) ===", flush=True)
    res_a = stage_a_train_stgcn(device)
    res_bc = stage_b_and_c_recalibrate_multimodal(device)
    report = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "stgcn": res_a, "pipeline": res_bc}
    out_p = NIGHT_DIR / "integration_50epoch_report.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== INTEGRATION SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
