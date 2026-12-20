#!/usr/bin/env python3
"""Füzyon modeli deneyleri — dürüst protokol:
  * Model ve eşik seçimi yalnızca EĞİTİM verisinde, kaynak videoya göre gruplu 5-kat çapraz doğrulama ile yapılır.
  * Holdout (görülmemiş 6 DCSASS videosu) ve UCF test bölümü sadece en sonda, sabit eşikle bir kez ölçülür.
Hedef: yanlış alarm (FPR) <= %5 iken yakalama (recall) en yüksek."""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
CACHE = Path(__file__).resolve().parent / "cache"
FPR_CAP = 0.05
REAL_CCTV = re.compile(r"^(dcsass|ucf|local_cctv|holdout)")


def load(split: str) -> dict:
    d = dict(np.load(CACHE / f"fusion_features_{split}.npz"))
    d["y"] = (d["label"] == 2).astype(int)
    d["real"] = np.asarray([bool(REAL_CCTV.match(n)) for n in d["name"]])
    return d


def video_group(name: str) -> str:
    m = re.search(r"(Shoplifting\d+|Normal_Videos_?\d+|Normal_Videos\d+)", name)
    return m.group(1) if m else re.sub(r"_\d+__L\d\.npy$", "", name)


def features(d: dict, kind: str) -> np.ndarray:
    tp = d["tprob_tta"]
    sk = d["skel"]
    st = d["stgcn"][:, None]
    y26, y22 = d["y26n"], d["y22"]
    raw = d["rawtab"]
    compact = np.hstack([tp, tp[:, 2:3] - tp[:, 0:1], sk, st, raw, y26])
    if kind == "compact":
        return compact
    if kind == "compact_y22":
        return np.hstack([compact, y22])
    if kind == "compact_emb":
        return np.hstack([compact, d["emb_tta"] / np.linalg.norm(d["emb_tta"], axis=1, keepdims=True)])
    raise ValueError(kind)


def recall_at_fpr(p: np.ndarray, y: np.ndarray, cap: float = FPR_CAP):
    neg = np.sort(p[y == 0])[::-1]
    k = int(np.floor(cap * len(neg)))
    thr = neg[k] + 1e-9 if k < len(neg) else 0.0
    pred = p >= thr
    return float(pred[y == 1].mean()), float(pred[y == 0].mean()), float(thr)


def at_thr(p, y, thr):
    pred = p >= thr
    return {"recall": round(float(pred[y == 1].mean()), 4), "fpr": round(float(pred[y == 0].mean()), 4),
            "auc": round(float(roc_auc_score(y, p)), 4), "n_pos": int(y.sum()), "n_neg": int((y == 0).sum())}


MODELS = {
    "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000)),
    "hgb": lambda: HistGradientBoostingClassifier(max_iter=250, max_depth=4, learning_rate=0.05, l2_regularization=3.0, class_weight="balanced", random_state=0),
    "et": lambda: ExtraTreesClassifier(n_estimators=400, min_samples_leaf=3, max_features=0.4, class_weight="balanced", n_jobs=6, random_state=0),
}


def fit(model_name, X, y, w):
    m = MODELS[model_name]()
    if model_name == "logreg":
        m.fit(X, y, logisticregression__sample_weight=w)
    else:
        m.fit(X, y, sample_weight=w)
    return m


def run(tr: dict, evals: dict, kind: str, model_name: str, real_w: float, emb_pca: int = 0) -> dict:
    X, y = features(tr, kind), tr["y"]
    groups = np.asarray([video_group(n) for n in tr["name"]])
    w = np.where(tr["real"], real_w, 1.0)
    oof = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for a, b in cv.split(X, y, groups):
        oof[b] = fit(model_name, X[a], y[a], w[a]).predict_proba(X[b])[:, 1]
    r = tr["real"]
    rec, fpr, thr = recall_at_fpr(oof[r], y[r])
    out = {"kind": kind, "model": model_name, "real_w": real_w,
           "cv_real": {"recall": round(rec, 4), "fpr": round(fpr, 4), "auc": round(float(roc_auc_score(y[r], oof[r])), 4), "thr": round(thr, 4)}}
    final = fit(model_name, X, y, w)
    for name, d in evals.items():
        out[name] = at_thr(final.predict_proba(features(d, kind))[:, 1], d["y"], thr)
    return out


def main() -> None:
    tr = load("train")
    if (CACHE / "fusion_features_train_ucf_tr.npz").is_file():
        extra = load("train_ucf_tr")
        tr = {k: np.concatenate([tr[k], extra[k]]) for k in tr}
    evals = {s: load(s) for s in ("holdout2", "ucf_test") if (CACHE / f"fusion_features_{s}.npz").is_file()}
    print(f"train={len(tr['y'])} (gerçek CCTV={tr['real'].sum()}, pozitif={tr['y'].sum()})", flush=True)
    results = []
    for kind in sys.argv[1:] or ("compact", "compact_y22", "compact_emb"):
        for model_name in MODELS:
            for real_w in (1.0, 4.0):
                res = run(tr, evals, kind, model_name, real_w)
                results.append(res)
                print(json.dumps(res), flush=True)
    (CACHE / "fusion_experiments.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
