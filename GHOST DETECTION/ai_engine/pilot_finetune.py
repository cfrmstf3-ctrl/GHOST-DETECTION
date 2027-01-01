"""Store-Specific Domain Fine-Tuning Engine (Pure NumPy, Offline, Rollback-Safe).

Uses the pilot store's own verified feedback (`confirmed` / `caught` thefts vs
`false_alarm` hard negatives collected via Telegram / Kasa / Panel buttons) to:
  1. Fit regularized logistic fusion weights over each alert's `calib_features`
     (yolo_shop, t_shop, skel_prob, mm_prob, pocket_dwell, obj_tracked_conceal, etc.)
     and compute optimal per-store decision threshold offset.
  2. Guard against overfitting or regression: requires >= 6 labeled alerts (>= 2 positive
     and >= 2 negative), bounds every weight delta, and validates F1/Precision before saving.
  3. Takes an automatic pre-finetune snapshot via `UpdateRollbackManager` before updating
     `fusion_weights.json`, enabling instant 1-click rollback.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

FEATURE_KEYS: Tuple[str, ...] = (
    "yolo_shop",
    "t_shop",
    "skel_prob",
    "mm_prob",
    "pocket_dwell",
    "pose_rule",
    "bag_rule",
    "obj_tracked_conceal",
    "raw_conf",
)

DEFAULT_WEIGHTS: Dict[str, float] = {
    "yolo_shop": 0.34,
    "t_shop": 0.24,
    "skel_prob": 0.14,
    "mm_prob": 0.18,
    "pocket_dwell": 0.08,
    "pose_rule": 0.12,
    "bag_rule": 0.12,
    "obj_tracked_conceal": 0.18,
    "raw_conf": 0.10,
}


def _extract_feature_row(alert: Dict[str, Any]) -> Optional[np.ndarray]:
    feats = alert.get("calib_features")
    if not isinstance(feats, dict) or not feats:
        conf = float(alert.get("confidence") or 0.0)
        if conf <= 0.0:
            return None
        feats = {"raw_conf": conf}
    row = np.zeros(len(FEATURE_KEYS), dtype=np.float64)
    for i, k in enumerate(FEATURE_KEYS):
        val = feats.get(k, 0.0)
        try:
            fv = float(val)
        except (TypeError, ValueError):
            fv = 0.0
        if k == "pocket_dwell":
            fv = min(1.0, max(0.0, fv / 3.0))
        else:
            fv = min(1.0, max(0.0, fv))
        row[i] = fv
    return row


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def _metrics(probs: np.ndarray, y: np.ndarray, thr: float = 0.50) -> Dict[str, float]:
    pred = (probs >= thr).astype(np.int32)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    prec = tp / float(max(1, tp + fp))
    rec = tp / float(max(1, tp + fn))
    f1 = (2.0 * prec * rec) / max(1e-9, prec + rec)
    return {
        "precision_pct": round(prec * 100.0, 1),
        "recall_pct": round(rec * 100.0, 1),
        "f1_pct": round(f1 * 100.0, 1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def collect_labeled_samples(alerts: Sequence[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    xs: List[np.ndarray] = []
    ys: List[int] = []
    pos_cnt = 0
    neg_cnt = 0
    for a in alerts:
        st = str(a.get("status") or "").strip().lower()
        if st in ("confirmed", "caught", "true_positive"):
            lbl = 1
        elif st in ("false_alarm", "false_positive", "dismissed"):
            lbl = 0
        else:
            continue
        row = _extract_feature_row(a)
        if row is None:
            continue
        xs.append(row)
        ys.append(lbl)
        if lbl == 1:
            pos_cnt += 1
        else:
            neg_cnt += 1
    if not xs:
        return np.zeros((0, len(FEATURE_KEYS)), dtype=np.float64), np.zeros((0,), dtype=np.int32), {"pos": 0, "neg": 0, "total": 0}
    return np.vstack(xs), np.asarray(ys, dtype=np.int32), {"pos": pos_cnt, "neg": neg_cnt, "total": len(ys)}


def run_store_domain_finetune(
    alerts: Sequence[Dict[str, Any]],
    models_dir: Path,
    *,
    update_mgr: Any = None,
    min_samples: int = 6,
    l2_reg: float = 0.25,
    max_weight_step: float = 0.22,
    apply: bool = True,
) -> Dict[str, Any]:
    """Fit bounded L2-regularized domain weights on the store's labeled alerts and save safely."""
    X, y, counts = collect_labeled_samples(alerts)
    if counts["total"] < min_samples or counts["pos"] < 2 or counts["neg"] < 2:
        return {
            "ok": False,
            "applied": False,
            "counts": counts,
            "message": (
                f"İnce ayar için en az {min_samples} etiketli olay gerekli "
                f"(en az 2 Doğru + 2 Yanlış Alarm). Şu an: {counts['pos']} Doğru, {counts['neg']} Yanlış."
            ),
        }

    weights_path = Path(models_dir) / "fusion_weights.json"
    cur_data: Dict[str, Any] = {}
    if weights_path.is_file():
        try:
            raw = json.loads(weights_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cur_data = raw
        except (OSError, json.JSONDecodeError):
            cur_data = {}

    cur_w_map = cur_data.get("domain_weights") if isinstance(cur_data.get("domain_weights"), dict) else {}
    w0 = np.array([float(cur_w_map.get(k, DEFAULT_WEIGHTS[k])) for k in FEATURE_KEYS], dtype=np.float64)
    b0 = float(cur_data.get("domain_bias", -0.55))

    before_probs = _sigmoid(X @ w0 + b0)
    before_m = _metrics(before_probs, y, thr=0.50)

    # Regularized gradient descent anchored to prior `w0` (prevents small-sample drift)
    w = w0.copy()
    b = b0
    n = float(len(y))
    lr = 0.18
    # Mild class balance so rare true thefts are never drowned out by false alarms
    pos_w = min(3.0, max(0.5, counts["neg"] / float(max(1, counts["pos"]))))
    sample_w = np.where(y == 1, pos_w, 1.0)
    for _ in range(180):
        p = _sigmoid(X @ w + b)
        err = (p - y) * sample_w
        grad_w = (X.T @ err) / n + l2_reg * (w - w0)
        grad_b = float(np.sum(err)) / n + 0.10 * (b - b0)
        w = np.clip(w - lr * grad_w, 0.0, 1.2)
        w = np.clip(w, w0 - max_weight_step, w0 + max_weight_step)
        b = float(np.clip(b - lr * grad_b, -2.5, 1.0))

    after_probs = _sigmoid(X @ w + b)
    # Pick optimal threshold offset within safe band [0.40, 0.65]
    best_thr = 0.50
    best_m = _metrics(after_probs, y, thr=0.50)
    for cand_thr in (0.42, 0.46, 0.50, 0.54, 0.58, 0.62):
        cm = _metrics(after_probs, y, thr=cand_thr)
        if (cm["f1_pct"], cm["precision_pct"]) > (best_m["f1_pct"], best_m["precision_pct"]):
            best_m = cm
            best_thr = cand_thr

    improved = best_m["f1_pct"] >= before_m["f1_pct"] - 0.5
    snapshot_id = ""
    applied = False
    new_w_dict = {k: round(float(w[i]), 4) for i, k in enumerate(FEATURE_KEYS)}
    recommended_offset = round(float(best_thr - 0.50) * 0.35, 4)

    if apply and improved:
        if update_mgr is not None and hasattr(update_mgr, "create_snapshot"):
            try:
                snap = update_mgr.create_snapshot(label="pre_finetune")
                snapshot_id = str(snap.get("snapshot_id") or "")
            except Exception:
                snapshot_id = ""
        updated = dict(cur_data)
        updated["domain_weights"] = new_w_dict
        updated["domain_bias"] = round(float(b), 4)
        updated["domain_threshold"] = round(float(best_thr), 3)
        updated["recommended_threshold_offset"] = recommended_offset
        updated["finetuned_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        updated["finetune_samples"] = counts
        updated["finetune_metrics"] = {"before": before_m, "after": best_m}
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = weights_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(weights_path)
        applied = True

    return {
        "ok": True,
        "applied": applied,
        "improved": improved,
        "counts": counts,
        "before": before_m,
        "after": best_m,
        "threshold": best_thr,
        "recommended_threshold_offset": recommended_offset,
        "weights": new_w_dict,
        "snapshot_id": snapshot_id,
        "message": (
            f"Mağaza ince ayarı tamamlandı ({counts['total']} olay): "
            f"F1 %{before_m['f1_pct']} → %{best_m['f1_pct']}, Kesinlik %{best_m['precision_pct']}."
            if applied
            else f"Mevcut ağırlıklar daha iyi olduğu için korundu (F1 %{before_m['f1_pct']} vs %{best_m['f1_pct']})."
        ),
    }


def finetune_status(models_dir: Path, alerts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    _, _, counts = collect_labeled_samples(alerts)
    wp = Path(models_dir) / "fusion_weights.json"
    info: Dict[str, Any] = {}
    if wp.is_file():
        try:
            raw = json.loads(wp.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                info = {
                    "finetuned_utc": raw.get("finetuned_utc", ""),
                    "finetune_samples": raw.get("finetune_samples"),
                    "finetune_metrics": raw.get("finetune_metrics"),
                    "domain_threshold": raw.get("domain_threshold"),
                }
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "ok": True,
        "labeled_counts": counts,
        "ready": bool(counts["total"] >= 6 and counts["pos"] >= 2 and counts["neg"] >= 2),
        **info,
    }
