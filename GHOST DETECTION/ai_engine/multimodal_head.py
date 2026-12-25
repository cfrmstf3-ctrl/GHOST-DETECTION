"""Fast (<1.5 ms CPU) Temperature-Scaled 4-Modality Action Head for Ghost Detection.

Loads either:
  1) `multimodal_ensemble.npz`, the arrays of `multimodal_ensemble.joblib`, or that file itself
     (winning Temperature-Scaled Ensemble: ExtraTrees + RandomForest + HistGradientBoosting + Calibrated PCA-SVC)
  2) Fallback: `multimodal_action_head.onnx` (ONNX Runtime CPU)

Always applies fitted Temperature Scaling (`T`) from `multimodal_head_meta.json`
so output probabilities are genuinely well-calibrated (`95%` conf ~= `95%` empirical accuracy).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import warnings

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


class FlatEnsemble:
    """The scikit-learn ensemble as plain arrays (multimodal_ensemble.npz): the same answers without scikit-learn.

    Loading the original took 20 s next to the live view. Each question then made 1500 Python calls, one per tree, and the
    live view had to wait for them.
    """

    def __init__(self, data: Dict[str, np.ndarray]) -> None:
        self.data = data
        self.tab_names = tuple(str(n) for n in data["tab_features"])
        self.threshold = float(data["threshold"])
        self.temperature = float(data["temperature"])
        self._depth = int(data["depth"])
        self._votes = int(data["votes"])
        self._vectors = data["svm_vectors"].astype(np.float64)
        self._lengths = np.einsum("ij,ij->i", self._vectors, self._vectors)

    def prob(self, emb: np.ndarray, tab: np.ndarray) -> float:
        """P(theft) before the temperature, from the normalized clip features and the table features (both float32)."""
        d = self.data
        low = (((emb[None, :] - d["emb_mean"]) / d["emb_scale"]) @ d["pca"].T - d["pca_shift"])[0] * float(d["pca_weight"])
        row = np.concatenate([(tab - d["tab_mean"]) / d["tab_scale"], low, tab]).astype(np.float32)
        if not np.isfinite(row).all():
            raise ValueError("non-finite features")
        node = d["roots"]
        for _ in range(self._depth):  # all trees one step down; a finished tree stays at its leaf
            node = np.where(row[d["feature"][node]] <= d["split"][node], d["left"][node], d["right"][node])
        leaves = d["value"][node]
        boosted = 1.0 / (1.0 + np.exp(-(float(d["boost_base"]) + leaves[self._votes:].sum())))
        e = emb.astype(np.float64)
        near = np.exp(-d["svm_gamma"] * (self._lengths + e @ e - 2.0 * (self._vectors @ e)))
        side = np.add.reduceat(d["svm_dual"] * near, d["svm_first"]) + d["svm_intercept"]
        svm = (1.0 / (1.0 + np.exp(d["svm_a"] * side + d["svm_b"]))).mean()
        return float(leaves[: self._votes].sum() + float(d["boost_weight"]) * boosted + float(d["svm_weight"]) * svm)

    @classmethod
    def from_bundle(cls, bundle: Dict[str, Any]) -> "FlatEnsemble":
        """Convert what multimodal_trainer.py trained; anything built differently raises."""
        models, weights = bundle["models"], {k: float(w) for k, w in bundle["weights"].items() if w > 0.0}
        if not bundle.get("has_interactions") or set(weights) != {"svc_emb", "et_pca", "rf_pca", "et_tab", "hgb_pca"} or bundle["pca"].whiten:
            raise ValueError("unknown ensemble layout")
        n_pca_row = bundle["sc_t"].n_features_in_ + bundle["pca"].n_components_
        nodes: Dict[str, List[np.ndarray]] = {k: [] for k in ("feature", "split", "left", "right", "value")}
        roots: List[int] = []
        size = 0

        def add(leaf: np.ndarray, feature: np.ndarray, split: np.ndarray, left: np.ndarray, right: np.ndarray, value: np.ndarray) -> None:
            nonlocal size
            own = np.arange(len(leaf))
            nodes["feature"].append(np.where(leaf, 0, feature).astype(np.int16))
            nodes["split"].append(split)
            nodes["left"].append((size + np.where(leaf, own, left)).astype(np.int32))
            nodes["right"].append((size + np.where(leaf, own, right)).astype(np.int32))
            nodes["value"].append(value)
            roots.append(size)
            size += len(leaf)

        depth = 0
        for name in ("et_pca", "rf_pca", "et_tab"):
            trees = [e.tree_ for e in models[name].estimators_]
            shift = n_pca_row if name == "et_tab" else 0
            for t in trees:
                add(t.children_left < 0, t.feature + shift, t.threshold, t.children_left, t.children_right,
                    t.value[:, 0, 1] * (weights[name] / len(trees)))
                depth = max(depth, t.max_depth)
        votes = len(roots)
        boost = models["hgb_pca"]
        for (predictor,) in boost._predictors:
            n = predictor.nodes
            if n["is_categorical"].any():
                raise ValueError("unknown ensemble layout")
            add(n["is_leaf"] > 0, n["feature_idx"], n["num_threshold"], n["left"].astype(np.int64), n["right"].astype(np.int64), n["value"])
            depth = max(depth, int(n["depth"].max()))
        machines = [(c.estimator, c.calibrators[0]) for c in models["svc_emb"].calibrated_classifiers_]
        sizes = [len(m.support_vectors_) for m, _ in machines]
        f32 = np.float32
        return cls({
            **{k: np.concatenate(v) for k, v in nodes.items()},
            "roots": np.asarray(roots, dtype=np.int32), "depth": np.asarray(depth), "votes": np.asarray(votes),
            "boost_base": np.asarray(float(boost._baseline_prediction[0, 0])), "boost_weight": np.asarray(weights["hgb_pca"]),
            "emb_mean": bundle["sc_e"].mean_.astype(f32), "emb_scale": bundle["sc_e"].scale_.astype(f32),
            "tab_mean": bundle["sc_t"].mean_.astype(f32), "tab_scale": bundle["sc_t"].scale_.astype(f32),
            "pca": bundle["pca"].components_, "pca_shift": bundle["pca"].mean_[None, :] @ bundle["pca"].components_.T,
            "pca_weight": np.asarray(float(bundle.get("pca_weight", 0.45))),
            "svm_vectors": np.concatenate([m.support_vectors_ for m, _ in machines]).astype(f32),
            "svm_dual": np.concatenate([m.dual_coef_[0] for m, _ in machines]),
            "svm_gamma": np.repeat([m._gamma for m, _ in machines], sizes),
            "svm_first": np.cumsum([0] + sizes[:-1]), "svm_intercept": np.asarray([m.intercept_[0] for m, _ in machines]),
            "svm_a": np.asarray([c.a_ for _, c in machines]), "svm_b": np.asarray([c.b_ for _, c in machines]),
            "svm_weight": np.asarray(weights["svc_emb"]), "tab_features": np.asarray(list(bundle["tab_features"])),
            "threshold": np.asarray(float(bundle["threshold"])), "temperature": np.asarray(float(bundle["temperature"])),
        })

    def save(self, path: Path, source: Path) -> None:
        """`source` is the joblib file it was made from: a newer one makes these arrays invalid."""
        np.savez(path, source=np.asarray(hashlib.sha256(source.read_bytes()).hexdigest()), **self.data)

    @classmethod
    def load(cls, path: Path, source: Path) -> "FlatEnsemble":
        with np.load(path) as stored:
            data = {k: stored[k] for k in stored.files}
        if source.is_file() and str(data["source"]) != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError("made from another joblib file")
        return cls(data)


class MultimodalActionHead:
    def __init__(self, base_dir: Optional[Path] = None) -> None:
        base = Path(base_dir) if base_dir else Path(__file__).resolve().parent
        self.ensemble_path = base / "multimodal_ensemble.joblib"
        self.onnx_path = base / "multimodal_action_head.onnx"
        self.meta_path = base / "multimodal_head_meta.json"
        self.ensemble: Optional[Dict[str, Any]] = None
        self.flat: Optional[FlatEnsemble] = None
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

        # 1) Prefer Temperature-Scaled Ensemble (highest unseen-camera accuracy), as plain arrays when they are there
        try:
            self.flat = FlatEnsemble.load(self.ensemble_path.with_suffix(".npz"), self.ensemble_path)
            self.tab_names, self.threshold = self.flat.tab_names, self.flat.threshold
            self.scaler = TemperatureScaler(self.flat.temperature)
            self.backend = "ensemble-temp-scaled"
            self.available = True
            return
        except Exception:  # missing, or made from another joblib file: scikit-learn does it
            self.flat = None
        if self.ensemble_path.is_file():
            try:
                import joblib

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    bundle = joblib.load(str(self.ensemble_path))
                if isinstance(bundle, dict) and "models" in bundle:
                    for mdl in bundle["models"].values():
                        if hasattr(mdl, "n_jobs"):
                            try:
                                mdl.n_jobs = 1
                            except Exception:
                                pass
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

            if self.flat is not None:
                return self.scaler.calibrate(self.flat.prob(e, append_interaction_features(t_vec, self.tab_names, stgcn_prob)))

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
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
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
