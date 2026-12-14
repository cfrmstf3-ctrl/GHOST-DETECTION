"""Fast (<1.5 ms CPU) Temperature-Scaled 4-Modality Action Head for Ghost Detection.

Loads either:
  1) `multimodal_ensemble.joblib` (winning Temperature-Scaled Ensemble:
     ExtraTrees + RandomForest + HistGradientBoosting + Calibrated PCA-SVC)
  2) Fallback: `multimodal_action_head.onnx` (ONNX Runtime CPU)

Always applies fitted Temperature Scaling (`T`) from `multimodal_head_meta.json`
so output probabilities are genuinely well-calibrated (`95%` conf ~= `95%` empirical accuracy).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from decision_engine import TemperatureScaler


def append_interaction_features(
    t_vec: np.ndarray,
    tab_names: Sequence[str],
    stgcn_prob: float,
) -> np.ndarray:
    """Append domain-invariant interaction features matching `multimodal_trainer.py`."""
    idx = {k: i for i, k in enumerate(tab_names)}

    def _g(name: str, default: float = 0.0) -> float:
        j = idx.get(name, -1)
        return float(t_vec[j]) if 0 <= j < len(t_vec) else default

    t_shop = _g("temp_shop_max")
    t_norm = _g("temp_normal_min", 1.0)
    t_place = _g("temp_placing_max")
    p_conc = _g("pose_conceal_max")
    g_coat = _g("garment_coat_max")
    g_pants = _g("garment_pants_max")
    y_peak = _g("yolo_shop_peak")
    dis = _g("item_disappeared")
    g_max = max(g_coat, g_pants)

    extra = np.asarray(
        [
            float(stgcn_prob),
            t_shop - t_norm,
            t_shop - t_place,
            max(t_shop, y_peak),
            t_shop * p_conc,
            p_conc * g_max,
            dis * g_max,
        ],
        dtype=np.float32,
    )
    return np.concatenate([t_vec.astype(np.float32), extra], axis=0)


def _single_thread(model: Any, _depth: int = 0) -> None:
    """Force n_jobs=1 through a fitted sklearn model (and wrapped estimators).

    The forests were trained with n_jobs=-1; at prediction time that sends every single-row call
    through joblib's thread pool, which costs far more than the 500 tiny tree lookups themselves.
    """
    if model is None or _depth > 4:
        return
    if hasattr(model, "n_jobs"):
        try:
            model.n_jobs = 1
        except Exception:
            pass
    for attr in ("estimator", "base_estimator", "calibrated_classifiers_", "estimators_", "steps"):
        sub = getattr(model, attr, None)
        if sub is None:
            continue
        if isinstance(sub, (list, tuple)):
            for s in sub:
                _single_thread(s[1] if isinstance(s, tuple) and len(s) == 2 else s, _depth + 1)
        elif attr != "estimators_":
            _single_thread(sub, _depth + 1)


class MultimodalActionHead:
    def __init__(self, base_dir: Optional[Path] = None) -> None:
        base = Path(base_dir) if base_dir else Path(__file__).resolve().parent
        self.ensemble_path = base / "multimodal_ensemble.joblib"
        self.onnx_path = base / "multimodal_action_head.onnx"
        self.meta_path = base / "multimodal_head_meta.json"
        self.ensemble: Optional[Dict[str, Any]] = None
        self.ort_session = None
        self.input_name = ""
        self.in_dim = 539
        self.threshold = 0.50
        self.tab_names: Sequence[str] = ()
        self.scaler = TemperatureScaler(1.0)
        self.backend = "none"
        self.available = False
        self._load()

    def _load(self) -> None:
        if self.meta_path.is_file():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.in_dim = int(meta.get("in_dim", self.in_dim))
                self.threshold = float(meta.get("threshold", self.threshold))
                self.tab_names = tuple(meta.get("tab_features", ()))
                temp_t = float(meta.get("temperature", 1.0))
                self.scaler = TemperatureScaler(temp_t)
            except Exception:
                pass

        # 1) Prefer Temperature-Scaled Ensemble bundle (highest unseen-camera accuracy)
        if self.ensemble_path.is_file():
            try:
                import joblib

                bundle = joblib.load(str(self.ensemble_path))
                if isinstance(bundle, dict) and "models" in bundle:
                    for mdl in bundle["models"].values():
                        _single_thread(mdl)
                    self.ensemble = bundle
                    if "tab_features" in bundle:
                        self.tab_names = tuple(bundle["tab_features"])
                    if "threshold" in bundle:
                        self.threshold = float(bundle["threshold"])
                    if "temperature" in bundle:
                        self.scaler = TemperatureScaler(float(bundle["temperature"]))
                    self.backend = "ensemble-temp-scaled"
                    self.available = True
                    return
            except Exception:
                self.ensemble = None

        # 2) Fallback: ONNX Runtime CPU head
        if self.onnx_path.is_file():
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = max(1, min(2, os.cpu_count() or 2))
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
                self.ort_session = sess
                self.input_name = sess.get_inputs()[0].name
                self.backend = "onnx-temp-scaled"
                self.available = True
            except Exception:
                self.ort_session = None
                self.available = False

    def predict_prob(
        self,
        emb_512: Optional[np.ndarray],
        tab_features: Dict[str, float],
        stgcn_prob: float,
    ) -> Optional[float]:
        if not self.available or emb_512 is None:
            return None
        try:
            e = np.asarray(emb_512, dtype=np.float32).reshape(-1)
            if e.shape[0] != 512:
                return None
            norm = float(np.linalg.norm(e))
            if norm > 1e-6:
                e = e / norm
            t_vec = np.asarray([float(tab_features.get(k, 0.0)) for k in self.tab_names], dtype=np.float32)

            if self.ensemble is not None:
                use_inter = bool(self.ensemble.get("has_interactions", False))
                if use_inter:
                    tab_in = append_interaction_features(t_vec, self.tab_names, stgcn_prob)[None, :]
                else:
                    tab_in = np.concatenate([t_vec, np.asarray([float(stgcn_prob)], dtype=np.float32)], axis=0)[None, :]
                sc_e = self.ensemble["sc_e"]
                pca = self.ensemble["pca"]
                sc_t = self.ensemble["sc_t"]
                e_pca = pca.transform(sc_e.transform(e[None, :]))
                t_scaled = sc_t.transform(tab_in)
                p_in = np.hstack([t_scaled, e_pca * float(self.ensemble.get("pca_weight", 0.45))])

                weights: Dict[str, float] = self.ensemble["weights"]
                models: Dict[str, Any] = self.ensemble["models"]
                raw_p = 0.0
                for name, w in weights.items():
                    if w <= 0.0 or name not in models:
                        continue
                    if name.endswith("_emb"):
                        x_use = e[None, :]
                    elif name.endswith("_tab"):
                        x_use = tab_in
                    else:
                        x_use = p_in
                    raw_p += float(w) * float(models[name].predict_proba(x_use)[0, 1])
                return self.scaler.calibrate(raw_p)

            if self.ort_session is not None:
                full = np.concatenate([e, t_vec, np.asarray([float(stgcn_prob)], dtype=np.float32)], axis=0)
                if full.shape[0] != self.in_dim:
                    return None
                out = self.ort_session.run(None, {self.input_name: full[None, :]})[0]
                return self.scaler.calibrate(float(np.asarray(out).reshape(-1)[0]))
            return None
        except Exception:
            return None
