"""2nd-stage Temporal Action Classifier (Person-Tube) on top of YOLOv8 + ByteTrack.

Classes:
  0: normal       (normal shopping / walking)
  1: placing      (see-and-let / returning item to shelf -> no alarm)
  2: shoplifting  (concealing item into pocket / jacket / bag -> alarm)

Optimizations:
  - Pre-allocated reusable tensor buffers (zero per-call tensor allocation overhead).
  - 2-View Horizontal-Flip TTA (`use_tta=True`, env `GHOST_TEMPORAL_TTA=1`): averages
    original and horizontally-mirrored person-tube probabilities for higher stability.
  - Backends:
    * GPU PCs: PyTorch CUDA FP16 AMP (temporal_action_model.pt)
    * CPU store PCs: ONNX Runtime INT8 (temporal_action_model_int8.onnx, ~30 MB)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

TEMPORAL_CLASSES = {0: "normal", 1: "placing", 2: "shoplifting"}
TUBE_FRAMES = 16
TUBE_SIZE = 112
_MEAN = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32).reshape(3, 1, 1, 1)
_STD = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32).reshape(3, 1, 1, 1)
_INV_255_STD = (1.0 / 255.0) / _STD
_MEAN_DIV_STD = _MEAN / _STD


def build_temporal_model(num_classes: int = 3, pretrained: bool = True):
    import torch.nn as nn
    from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

    weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
    model = r2plus1d_18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(p=0.35), nn.Linear(in_features, num_classes))
    return model


def prepare_tube_tensor(
    crops: Sequence[np.ndarray],
    out_buf: Optional[np.ndarray] = None,
    resize_buf: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Convert a sequence of BGR person crops into (3, 16, 112, 112) float32 array (reusing buffers)."""
    buf = out_buf if out_buf is not None else np.empty((3, TUBE_FRAMES, TUBE_SIZE, TUBE_SIZE), dtype=np.float32)
    n = len(crops)
    if n == 0:
        buf.fill(0.0)
        return buf
    idxs = np.linspace(0, n - 1, TUBE_FRAMES).round().astype(int)
    scratch = resize_buf if resize_buf is not None else np.empty((TUBE_SIZE, TUBE_SIZE, 3), dtype=np.uint8)
    for t_i, i in enumerate(idxs):
        img = crops[int(i)]
        if img is None or img.size == 0:
            buf[:, t_i, :, :] = 0.0
            continue
        if img.shape[0] != TUBE_SIZE or img.shape[1] != TUBE_SIZE:
            cv2.resize(img, (TUBE_SIZE, TUBE_SIZE), dst=scratch, interpolation=cv2.INTER_AREA)
            src = scratch
        else:
            src = img
        # Fused BGR -> RGB + normalize directly into pre-allocated (C, T, H, W) buffer
        buf[0, t_i] = src[:, :, 2]
        buf[1, t_i] = src[:, :, 1]
        buf[2, t_i] = src[:, :, 0]
    buf *= _INV_255_STD
    buf -= _MEAN_DIV_STD
    return buf


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = logits - np.max(logits)
    e = np.exp(x)
    return e / np.maximum(1e-9, np.sum(e))


class TemporalActionVerifier:
    """2nd-stage temporal verifier with reusable buffers, INT8 ONNX CPU, and flip-TTA."""

    def __init__(self, weights_path: Optional[str] = None) -> None:
        self.model = None
        self.ort_session = None
        self.ort_input_name = ""
        self.backend = "none"
        self.device = "cpu"
        self.available = False
        self.use_tta = os.environ.get("GHOST_TEMPORAL_TTA", "1") != "0"

        # Pre-allocated reusable buffers (zero per-inference allocations)
        self._resize_buf = np.empty((TUBE_SIZE, TUBE_SIZE, 3), dtype=np.uint8)
        self._single_buf = np.empty((1, 3, TUBE_FRAMES, TUBE_SIZE, TUBE_SIZE), dtype=np.float32)
        self._tta_buf = np.empty((2, 3, TUBE_FRAMES, TUBE_SIZE, TUBE_SIZE), dtype=np.float32)
        self._ort_supports_batch2 = True

        base = Path(__file__).resolve().parent
        self.weights_path = Path(weights_path) if weights_path else base / "temporal_action_model.pt"
        self.onnx_int8_path = self.weights_path.with_name("temporal_action_model_int8.onnx")
        self.onnx_emb_path = self.weights_path.with_name("temporal_action_model_int8_emb.onnx")
        self.onnx_fp32_path = self.weights_path.with_suffix(".onnx")
        self.has_embedding = False
        self._load()
        # Second model, fine-tuned on real store CCTV (night_trainer/train_temporal_v3.py). Optional file.
        self.second_session = None
        self._load_second(self.weights_path.with_name("temporal_action_model_v3_int8.onnx"))

    def _ensure_dual_output_onnx(self, src_path: Path) -> Path:
        """Expose penultimate 512-dim R(2+1)D-18 embedding (`/Flatten_output_0`) at zero extra cost."""
        if not src_path.is_file():
            return src_path
        # Cached copy is only valid for the INT8 model it was cut from (model updates replace that file).
        if self.onnx_emb_path.is_file() and self.onnx_emb_path.stat().st_mtime >= src_path.stat().st_mtime:
            return self.onnx_emb_path
        try:
            import onnx
            from onnx import TensorProto, helper

            m = onnx.load(str(src_path))
            out_names = {o.name for o in m.graph.output}
            if "/Flatten_output_0" not in out_names:
                has_node = any("/Flatten_output_0" in n.output for n in m.graph.node)
                if has_node:
                    m.graph.output.append(
                        helper.make_tensor_value_info("/Flatten_output_0", TensorProto.FLOAT, [None, 512])
                    )
                    onnx.save(m, str(self.onnx_emb_path))
                    return self.onnx_emb_path
        except Exception:
            pass
        return src_path

    def _try_load_onnx(self, path: Path) -> bool:
        if not path.is_file():
            return False
        try:
            import onnxruntime as ort

            load_path = self._ensure_dual_output_onnx(path) if "int8" in path.name.lower() else path
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 1)
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(load_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self.ort_session = sess
            self.ort_input_name = sess.get_inputs()[0].name
            in_shape = sess.get_inputs()[0].shape
            self._ort_supports_batch2 = not (len(in_shape) > 0 and isinstance(in_shape[0], int) and in_shape[0] == 1)
            self.has_embedding = len(sess.get_outputs()) >= 2
            self.backend = "onnx-int8-cpu" if "int8" in path.name.lower() else "onnx-cpu"
            self.device = "cpu"
            self.available = True
            return True
        except Exception:
            return False

    def _load_second(self, path: Path) -> None:
        if not self.available or not path.is_file():
            return
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 1)
            self.second_session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        except Exception:
            self.second_session = None

    @property
    def has_second(self) -> bool:
        return self.second_session is not None

    def predict_second(self, crops: Sequence[np.ndarray]) -> Optional[float]:
        """P(shoplifting) of the second model on the mirrored tube; meant to be averaged with the main model.

        Alone it is weaker on DCSASS footage (AUC 0.52), averaged it beats the main model on UCF test tubes
        (0.735 -> 0.83) without losing DCSASS (0.69 -> 0.72).
        """
        if self.second_session is None or len(crops) < 4:
            return None
        try:
            tube = prepare_tube_tensor(crops)[None, :, :, :, ::-1]
            out = self.second_session.run(None, {self.second_session.get_inputs()[0].name: np.ascontiguousarray(tube)})
            return float(_softmax(np.asarray(out[0][0], dtype=np.float32))[2])
        except Exception:
            return None

    def _load(self) -> None:
        force_cpu_onnx = os.environ.get("GHOST_TEMPORAL_BACKEND", "").strip().lower() == "onnx"
        has_cuda = False
        if not force_cpu_onnx:
            try:
                import torch
                has_cuda = bool(torch.cuda.is_available())
            except Exception:
                has_cuda = False

        if not has_cuda:
            if self._try_load_onnx(self.onnx_int8_path) or self._try_load_onnx(self.onnx_fp32_path):
                return

        if self.weights_path.is_file():
            try:
                import torch

                self.device = "cuda" if has_cuda else "cpu"
                ckpt = torch.load(str(self.weights_path), map_location=self.device, weights_only=True)
                state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
                model = build_temporal_model(num_classes=3, pretrained=False)
                model.load_state_dict(state)
                model.to(self.device).eval()
                self.model = model
                self.backend = f"pytorch-{self.device}"
                self.available = True
                return
            except Exception:
                self.model = None
                self.available = False

        self._try_load_onnx(self.onnx_int8_path) or self._try_load_onnx(self.onnx_fp32_path)

    def _infer_logits_and_emb(self, batch_arr: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if self.ort_session is not None:
            outs = self.ort_session.run(None, {self.ort_input_name: batch_arr})
            logits = np.asarray(outs[0], dtype=np.float32)
            emb = np.asarray(outs[1], dtype=np.float32) if len(outs) >= 2 else None
            return logits, emb
        import torch

        x = torch.from_numpy(batch_arr).to(self.device, non_blocking=(self.device == "cuda"))
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=(self.device == "cuda")):
            return self.model(x).float().cpu().numpy(), None

    def predict_with_embedding(
        self,
        crops: Sequence[np.ndarray],
        use_tta: Optional[bool] = None,
    ) -> Optional[Tuple[str, float, Dict[str, float], Optional[np.ndarray]]]:
        """Return (label, shop_prob, prob_map, emb_512) with zero overhead for the 512-dim embedding."""
        if not self.available or len(crops) < 4:
            return None
        do_tta = self.use_tta if use_tta is None else bool(use_tta)
        try:
            prepare_tube_tensor(crops, out_buf=self._single_buf[0], resize_buf=self._resize_buf)
            emb: Optional[np.ndarray] = None
            if do_tta:
                np.copyto(self._tta_buf[0], self._single_buf[0])
                self._tta_buf[1] = self._single_buf[0, :, :, :, ::-1]
                if self.ort_session is not None and not self._ort_supports_batch2:
                    l0, e0 = self._infer_logits_and_emb(self._tta_buf[0:1])
                    l1, e1 = self._infer_logits_and_emb(self._tta_buf[1:2])
                    probs = 0.5 * (_softmax(l0[0]) + _softmax(l1[0]))
                    if e0 is not None and e1 is not None:
                        emb = 0.5 * (e0[0] + e1[0])
                else:
                    logits, embs = self._infer_logits_and_emb(self._tta_buf)
                    probs = 0.5 * (_softmax(logits[0]) + _softmax(logits[1]))
                    if embs is not None:
                        emb = 0.5 * (embs[0] + embs[1])
            else:
                logits, embs = self._infer_logits_and_emb(self._single_buf)
                probs = _softmax(logits[0])
                if embs is not None:
                    emb = embs[0]

            prob_map = {TEMPORAL_CLASSES[i]: float(probs[i]) for i in range(len(probs))}
            best_i = int(np.argmax(probs))
            return TEMPORAL_CLASSES[best_i], float(probs[2]), prob_map, emb
        except Exception:
            return None

    def predict(
        self,
        crops: Sequence[np.ndarray],
        use_tta: Optional[bool] = None,
    ) -> Optional[Tuple[str, float, Dict[str, float]]]:
        res = self.predict_with_embedding(crops, use_tta=use_tta)
        if res is None:
            return None
        return res[0], res[1], res[2]
