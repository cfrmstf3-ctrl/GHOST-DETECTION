"""Fast (<3s on CPU) Multi-Signal Fusion Calibrator for Ghost Detection.

Trains a class-balanced, L2-regularized logistic fusion model on the 14-feature
clip traces exported by `uygulama_testi.py` (no GPU, no PyTorch, no sklearn needed).

Uses camera-grouped K-fold cross-validation so threshold & weights are calibrated
strictly on out-of-fold unseen-camera predictions, targeting >=80% Balanced Accuracy.

Usage:
  python calibrate_fusion.py rapor_dcsass.json rapor_sd2_uzun.json rapor.json
  python calibrate_fusion.py --out fusion_weights.json --min-precision 0.78 rapor_*.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from fusion_engine import DEFAULT_WEIGHTS, FEATURE_NAMES, _sigmoid


def camera_group_id(row: Dict[str, Any]) -> str:
    """Group clips from the same CCTV camera/video so CV has zero camera leakage."""
    src = str(row.get("kaynak", "default"))
    fname = Path(str(row.get("dosya", ""))).stem
    # DCSASS pattern: Shoplifting001_x264_5 -> Shoplifting001_x264
    m = re.match(r"^(.+)_\d+$", fname)
    base = m.group(1) if m else fname
    return f"{src}::{base}"


def _extract_vec(feats: Dict[str, Any]) -> List[float]:
    return [float(feats.get(k, 0.0)) for k in FEATURE_NAMES]


def _fit_logistic(
    xs: Sequence[Sequence[float]],
    ys: Sequence[int],
    l2: float = 0.8,
    epochs: int = 450,
    lr: float = 0.08,
) -> Tuple[float, List[float]]:
    """Class-balanced L2-regularized logistic regression shrunk gently toward expert priors."""
    n = len(xs)
    d = len(FEATURE_NAMES)
    prior_b = float(DEFAULT_WEIGHTS["bias"])
    prior_w = [float(DEFAULT_WEIGHTS["weights"][k]) for k in FEATURE_NAMES]

    b = prior_b
    w = list(prior_w)

    pos_n = max(1, sum(1 for y in ys if y == 1))
    neg_n = max(1, n - pos_n)
    w_pos = n / (2.0 * pos_n)
    w_neg = n / (2.0 * neg_n)

    # Adam moments
    mb = vb = 0.0
    mw = [0.0] * d
    vw = [0.0] * d
    b1, b2, eps = 0.9, 0.999, 1e-8

    for ep in range(1, epochs + 1):
        gb = 0.0
        gw = [0.0] * d
        for x, y in zip(xs, ys):
            z = b
            for j in range(d):
                z += w[j] * x[j]
            p = _sigmoid(z)
            sw = w_pos if y == 1 else w_neg
            err = (p - float(y)) * sw
            gb += err
            for j in range(d):
                gw[j] += err * x[j]

        inv_n = 1.0 / max(1, n)
        gb = gb * inv_n + (l2 * 0.15) * (b - prior_b) * inv_n
        for j in range(d):
            # Shrink weakly toward expert priors so small sample sizes never blow up
            gw[j] = gw[j] * inv_n + l2 * (w[j] - prior_w[j]) * inv_n

        # Cosine LR decay
        step_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs)))
        b1_t = 1.0 - (b1 ** ep)
        b2_t = 1.0 - (b2 ** ep)

        mb = b1 * mb + (1.0 - b1) * gb
        vb = b2 * vb + (1.0 - b2) * (gb * gb)
        b -= step_lr * (mb / b1_t) / (math.sqrt(vb / b2_t) + eps)

        for j in range(d):
            mw[j] = b1 * mw[j] + (1.0 - b1) * gw[j]
            vw[j] = b2 * vw[j] + (1.0 - b2) * (gw[j] * gw[j])
            w[j] -= step_lr * (mw[j] / b1_t) / (math.sqrt(vw[j] / b2_t) + eps)

    return b, w


def _predict_probs(xs: Sequence[Sequence[float]], b: float, w: Sequence[float]) -> List[float]:
    out = []
    for x in xs:
        z = b
        for wj, xj in zip(w, x):
            z += wj * xj
        out.append(_sigmoid(z))
    return out


def compute_metrics(ys: Sequence[int], probs: Sequence[float], thr: float) -> Dict[str, float]:
    tp = fp = tn = fn = 0
    for y, p in zip(ys, probs):
        pred = 1 if p >= thr else 0
        if y == 1 and pred == 1:
            tp += 1
        elif y == 1 and pred == 0:
            fn += 1
        elif y == 0 and pred == 1:
            fp += 1
        else:
            tn += 1
    recall = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    bal_acc = 0.5 * (recall + spec)
    f1 = (2.0 * prec * recall) / max(1e-9, prec + recall)
    fpr = fp / max(1, fp + tn)
    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "recall": round(recall, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "threshold": round(thr, 4),
    }


def pick_best_threshold(
    ys: Sequence[int],
    probs: Sequence[float],
    min_precision: float = 0.0,
) -> Dict[str, float]:
    best_m: Dict[str, float] | None = None
    best_key = (-1.0, -1.0)
    for step in range(25, 86):
        thr = step / 100.0
        m = compute_metrics(ys, probs, thr)
        if min_precision > 0.0 and m["precision"] < min_precision:
            continue
        # Primary objective: Balanced Accuracy; secondary: F1
        key = (m["balanced_accuracy"], m["f1"])
        if key > best_key:
            best_key = key
            best_m = m
    if best_m is None:
        return pick_best_threshold(ys, probs, min_precision=0.0)
    return best_m


def calibrate_records(
    records: Sequence[Dict[str, Any]],
    folds: int = 5,
    l2: float = 0.8,
    min_precision: float = 0.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run camera-grouped CV and return calibrated weights + OOF metrics."""
    clean = [
        r for r in records
        if r.get("etiket") in ("shoplifting", "normal")
        and isinstance(r.get("ozellikler"), dict)
    ]
    if len(clean) < 12:
        raise ValueError(f"Kalibrasyon icin en az 12 ozellikli klip gerekli, bulunan: {len(clean)}")

    xs = [_extract_vec(r["ozellikler"]) for r in clean]
    ys = [1 if r["etiket"] == "shoplifting" else 0 for r in clean]
    groups = [camera_group_id(r) for r in clean]

    # Assign camera groups to K folds stratified by positive presence
    group_to_idx: Dict[str, List[int]] = {}
    for idx, g in enumerate(groups):
        group_to_idx.setdefault(g, []).append(idx)
    gkeys = sorted(group_to_idx.keys())
    rng = random.Random(seed)
    pos_groups = [g for g in gkeys if any(ys[i] == 1 for i in group_to_idx[g])]
    neg_groups = [g for g in gkeys if g not in set(pos_groups)]
    rng.shuffle(pos_groups)
    rng.shuffle(neg_groups)

    k = max(2, min(folds, len(gkeys)))
    fold_bins: List[List[int]] = [[] for _ in range(k)]
    for i, g in enumerate(pos_groups + neg_groups):
        fold_bins[i % k].extend(group_to_idx[g])

    oof_probs = [0.5] * len(clean)
    for fi in range(k):
        val_idx = set(fold_bins[fi])
        tr_x = [xs[i] for i in range(len(clean)) if i not in val_idx]
        tr_y = [ys[i] for i in range(len(clean)) if i not in val_idx]
        va_ids = [i for i in range(len(clean)) if i in val_idx]
        if not tr_x or not va_ids or len(set(tr_y)) < 2:
            continue
        fb, fw = _fit_logistic(tr_x, tr_y, l2=l2)
        va_p = _predict_probs([xs[i] for i in va_ids], fb, fw)
        for i, p in zip(va_ids, va_p):
            oof_probs[i] = p

    oof_best = pick_best_threshold(ys, oof_probs, min_precision=min_precision)

    # Fit final model on all clips with the OOF-selected threshold
    final_b, final_w = _fit_logistic(xs, ys, l2=l2)
    train_probs = _predict_probs(xs, final_b, final_w)
    train_m = compute_metrics(ys, train_probs, oof_best["threshold"])

    return {
        "version": 1,
        "bias": round(final_b, 5),
        "threshold": oof_best["threshold"],
        "candidate_threshold": float(DEFAULT_WEIGHTS["candidate_threshold"]),
        "temporal_veto_normal": float(DEFAULT_WEIGHTS["temporal_veto_normal"]),
        "temporal_veto_placing": float(DEFAULT_WEIGHTS["temporal_veto_placing"]),
        "weights": {name: round(val, 5) for name, val in zip(FEATURE_NAMES, final_w)},
        "cv_folds": k,
        "clips_used": len(clean),
        "oof_metrics": oof_best,
        "train_metrics": train_m,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU multi-signal fusion calibrator (<3s)")
    parser.add_argument("reports", nargs="+", help="uygulama_testi.py tarafindan uretilen rapor*.json dosyalari")
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "fusion_weights.json"),
        help="Cikti fusion_weights.json yolu",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--l2", type=float, default=0.8)
    parser.add_argument("--min-precision", type=float, default=0.0)
    args = parser.parse_args()

    all_rows: List[Dict[str, Any]] = []
    for rp in args.reports:
        p = Path(rp)
        if not p.is_file():
            print(f"Atlandi (dosya yok): {p}")
            continue
        blob = json.loads(p.read_text(encoding="utf-8"))
        rows = blob.get("klipler", []) if isinstance(blob, dict) else blob
        all_rows.extend(rows)

    result = calibrate_records(
        all_rows,
        folds=args.folds,
        l2=args.l2,
        min_precision=args.min_precision,
    )
    out_path = Path(args.out)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("KALIBRASYON TAMAMLANDI:", out_path)
    print("OOF METRIKLER:", json.dumps(result["oof_metrics"], ensure_ascii=False))


if __name__ == "__main__":
    main()
