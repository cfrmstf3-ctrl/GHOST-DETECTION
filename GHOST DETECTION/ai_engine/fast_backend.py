"""
Ghost Detection v2.3.0 - Native OpenVINO / ONNX Runtime YOLO Inference Backend (YOLO26 End-to-End + Detect/Pose/Seg).

Shipping runtime NEVER imports `ultralytics` (AGPL-3.0) or `torch`:
  - Loads pre-exported OpenVINO IR (`*_openvino_model/*.xml`) or ONNX (`*_int8_calib.onnx` / `*.onnx`)
    directly via `openvino` or `onnxruntime`.
  - Supports YOLO26 End-to-End NMS-free Detect (`yolo26n`) & Pose (`yolo26n-pose`), plus custom
    Detect (`shoplifting_model`) and Instance Segmentation (`-seg`) with letterbox pre-processing,
    C++17 AVX2 NMS, and drop-in `.boxes` / `.masks` / `.keypoints` / `.names` result objects.
  - Developer mode: `ultralytics` is ONLY imported when `GHOST_DEV_ULTRALYTICS=1` is explicitly set.
"""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from gpu_twin import graphics
from native_accel import nms_boxes_fast
from pipeline_utils import merge_tta_boxes

DEV_ULTRALYTICS_ENV = "GHOST_DEV_ULTRALYTICS"

DEFAULT_COCO_NAMES: Dict[int, str] = {
    0: "person", 24: "backpack", 25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase",
    39: "bottle", 40: "wine glass", 41: "cup", 42: "fork", 43: "knife", 44: "spoon",
    45: "bowl", 46: "banana", 47: "apple", 48: "sandwich", 49: "orange", 50: "broccoli",
    51: "carrot", 52: "hot dog", 53: "pizza", 54: "donut", 55: "cake", 63: "laptop",
    64: "mouse", 65: "remote", 66: "keyboard", 67: "cell phone", 73: "book", 76: "scissors",
    77: "teddy bear", 79: "toothbrush",
}
DEFAULT_SHOP_NAMES: Dict[int, str] = {0: "normal", 1: "suspicious", 2: "shoplifting"}
# YOLO26 end-to-end export (nms=False): one row per detection, [x1, y1, x2, y2, score, cls, kpts...].
E2E_DET_COLS = 6
E2E_POSE_COLS = 6 + 17 * 3
# Upper bound on boxes kept per frame (crowds). YOLO26's end-to-end head emits at most 300 rows.
MAX_PEOPLE = 300
SAME_PERSON_IOU = 0.85  # two person boxes covering each other this much are one person


def _is_e2e_output(raw: np.ndarray, task: str) -> bool:
    """(N, 6) / (N, 57) row-major end-to-end output vs. the classic (C, anchors) head."""
    if raw.ndim != 2:
        return False
    rows, cols = raw.shape
    if task == "pose":
        return cols == E2E_POSE_COLS and rows != E2E_POSE_COLS
    if task == "detect":
        return cols == E2E_DET_COLS and rows > cols
    return False


def _dev_ultralytics_enabled() -> bool:
    return os.environ.get(DEV_ULTRALYTICS_ENV, "0").strip() == "1"


def detect_gpu_accelerators() -> Dict[str, Any]:
    """Detect available GPU acceleration backends without importing AGPL ultralytics or PyTorch."""
    ort_providers: List[str] = []
    try:
        import onnxruntime as ort

        ort_providers = list(ort.get_available_providers() or [])
    except Exception:
        ort_providers = []
    ov_devices: List[str] = []
    try:
        import openvino as ov

        ov_devices = list(ov.Core().available_devices or [])
    except Exception:
        ov_devices = []
    has_trt = "TensorrtExecutionProvider" in ort_providers
    has_cuda = "CUDAExecutionProvider" in ort_providers
    has_dml = "DmlExecutionProvider" in ort_providers
    preferred = (
        "tensorrt-fp16"
        if has_trt
        else ("cuda" if has_cuda else ("directml" if has_dml else ("openvino-gpu" if any(d.startswith("GPU") for d in ov_devices) else "openvino-cpu")))
    )
    return {
        "preferred": preferred,
        "tensorrt": has_trt,
        "cuda": has_cuda,
        "directml": has_dml,
        "ort_providers": ort_providers,
        "openvino_devices": ov_devices,
    }


def cuda_available() -> bool:
    if not _dev_ultralytics_enabled():
        try:
            import onnxruntime as ort

            avail = ort.get_available_providers()
            return "TensorrtExecutionProvider" in avail or "CUDAExecutionProvider" in avail
        except Exception:
            return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _int8_wanted() -> bool:
    """The INT8 versions are a third faster, but on 24 recorded thefts each of the two lost the one of 632d7f71, and together
    they lost another (30.12.2026). So they are only used when asked for."""
    return os.environ.get("GHOST_ENABLE_INT8", "0").strip() == "1"


def _openvino_dir(base: Path) -> Optional[Tuple[Path, str]]:
    stem = base.stem if base.suffix else base.name
    if stem.endswith("_openvino_model") and base.is_dir() and any(base.glob("*.xml")):
        return base, "openvino"
    variants = [("_int8_openvino_model", "openvino-int8"), ("_openvino_model", "openvino")]
    for suffix, tag in variants if _int8_wanted() else variants[1:]:
        folder = base.with_name(stem + suffix)
        if folder.is_dir() and any(folder.glob("*.xml")):
            return folder, tag
    return None


def resolve_weights(model_path: str, target_imgsz: Optional[int] = None) -> Tuple[str, str, bool]:
    """Return (artifact path to load, backend name, use_fp16).

    When `target_imgsz` (e.g. 320 or 160) is requested and a dynamic `.onnx` sits
    next to the model, OpenVINO loads and reshapes it directly (`openvino-onnx`)
    so single-network latency drops to ~17ms (320px pose) / ~3.3ms (160px crop).
    """
    p = Path(model_path)
    if not p.is_absolute():
        cand = Path(__file__).resolve().parent / p
        if cand.exists() or _openvino_dir(cand) is not None or cand.with_suffix(".onnx").is_file():
            p = cand

    stem = p.stem if p.suffix else p.name
    onnx_fp = p.with_suffix(".onnx")

    # -1) Automatic NVIDIA TensorRT / CUDA GPU acceleration when ONNX Runtime GPU is installed
    #     (zero ultralytics / PyTorch dependency; 50-camera high-FPS hypermarket mode!)
    if os.environ.get("GHOST_FORCE_CPU", "0").strip() != "1" and onnx_fp.is_file() and cuda_available():
        gpu_info = detect_gpu_accelerators()
        if gpu_info["tensorrt"]:
            return str(onnx_fp), "onnxruntime-tensorrt-fp16", True
        if gpu_info["cuda"]:
            return str(onnx_fp), "onnxruntime-cuda", True

    # 0) The quantized INT8 OpenVINO IR directory, if wanted (OpenVINO reshapes it to target_imgsz!)
    if _int8_wanted():
        int8_dir = p.with_name(stem + "_int8_openvino_model")
        if int8_dir.is_dir() and any(int8_dir.glob("*.xml")):
            return str(int8_dir), "openvino-int8", False

    # 1) If explicit target_imgsz (e.g. 320 or 160) is requested and dynamic ONNX exists,
    #    compile directly via OpenVINO reshaped to [1, 3, target_imgsz, target_imgsz]!
    if target_imgsz is not None and onnx_fp.is_file():
        return str(onnx_fp), "openvino", False

    # 2) Prefer OpenVINO IR directory on CPU/iGPU
    ov = _openvino_dir(p)
    if ov is not None:
        return str(ov[0]), ov[1], False

    # 3) Direct XML file
    if p.suffix.lower() == ".xml" and p.is_file():
        return str(p.parent), "openvino", False

    # 4) ONNX INT8 / calibrated INT8 / FP32
    for onnx_cand, tag in (
        (p.with_name(stem + "_int8_calib.onnx"), "onnxruntime-int8"),
        (p.with_name(stem + "_int8.onnx"), "onnxruntime-int8"),
        (onnx_fp, "onnxruntime"),
    ):
        if onnx_cand.is_file():
            return str(onnx_cand), tag, False

    # 5) TensorRT / PyTorch ONLY when explicitly opted into dev mode
    if _dev_ultralytics_enabled():
        gpu = cuda_available()
        engine = p.with_suffix(".engine")
        if gpu and engine.is_file():
            return str(engine), "tensorrt-fp16", True
        if p.is_file():
            return str(p), "pytorch", gpu

    return str(p), "missing", False


def inference_threads() -> int:
    """Threads for the network. Cores are kept back for the live view (camera decode, resize, JPEG)."""
    env = os.environ.get("GHOST_INFER_THREADS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    total = os.cpu_count() or 4
    if total >= 12:
        # Hybrid laptop/desktop CPUs: half the logical threads avoids E-core stragglers.
        return max(6, total // 2)
    reserve = 2 if total >= 6 else 1
    return max(1, total - reserve)


def prepare_runtime_threads() -> None:
    cores = inference_threads()
    os.environ.setdefault("OMP_NUM_THREADS", str(cores))
    os.environ.setdefault("MKL_NUM_THREADS", str(cores))
    os.environ.setdefault("ORT_NUM_THREADS", str(cores))


# ---------------------------------------------------------------------------
# Lightweight NumPy-backed result objects (drop-in compatible with detector.py)
# ---------------------------------------------------------------------------
class _ArrWrap:
    __slots__ = ("_arr",)

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    def cpu(self) -> "_ArrWrap":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def __len__(self) -> int:
        return int(self._arr.shape[0])

    def __getitem__(self, idx: Any) -> Any:
        return self._arr[idx]

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._arr.shape


class _BoxesResult:
    __slots__ = ("xyxy", "conf", "cls")

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = _ArrWrap(xyxy.astype(np.float32))
        self.conf = _ArrWrap(conf.astype(np.float32))
        self.cls = _ArrWrap(cls.astype(np.float32))

    def __len__(self) -> int:
        return len(self.xyxy)


class _MasksResult:
    __slots__ = ("data",)

    def __init__(self, data: np.ndarray) -> None:
        self.data = _ArrWrap(data.astype(np.float32))

    def __len__(self) -> int:
        return len(self.data)


class _KeypointsResult:
    __slots__ = ("xy", "conf")

    def __init__(self, xy: np.ndarray, conf: np.ndarray) -> None:
        self.xy = _ArrWrap(xy.astype(np.float32))
        self.conf = _ArrWrap(conf.astype(np.float32))

    def __len__(self) -> int:
        return len(self.xy)


class NativeResult:
    __slots__ = ("boxes", "masks", "keypoints", "names", "orig_shape")

    def __init__(
        self,
        boxes: Optional[_BoxesResult],
        names: Dict[int, str],
        orig_shape: Tuple[int, int],
        masks: Optional[_MasksResult] = None,
        keypoints: Optional[_KeypointsResult] = None,
    ) -> None:
        self.boxes = boxes
        self.masks = masks
        self.keypoints = keypoints
        self.names = names
        self.orig_shape = orig_shape


def _parse_metadata_names(meta_yaml: Path) -> Dict[int, str]:
    if not meta_yaml.is_file():
        return {}
    names: Dict[int, str] = {}
    in_names = False
    try:
        for line in meta_yaml.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if stripped == "names:":
                in_names = True
                continue
            if in_names:
                if not line.startswith(" ") and not line.startswith("\t"):
                    break
                m = re.match(r"^\s*(\d+)\s*:\s*(.+?)\s*$", line)
                if m:
                    names[int(m.group(1))] = m.group(2).strip("'\"")
    except Exception:
        return {}
    return names


def _letterbox(img: np.ndarray, new_h: int, new_w: int) -> Tuple[np.ndarray, float, float, float]:
    h, w = img.shape[:2]
    r = min(float(new_h) / max(1, h), float(new_w) / max(1, w))
    rw, rh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    dw = (new_w - rw) * 0.5
    dh = (new_h - rh) * 0.5
    if (w, h) != (rw, rh):
        resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
    else:
        resized = img
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if padded.shape[0] != new_h or padded.shape[1] != new_w:
        padded = cv2.resize(padded, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return padded, r, float(left), float(top)


def _letterbox_into(img: np.ndarray, new_h: int, new_w: int) -> Tuple[np.ndarray, float, float, float]:
    """Single-allocation letterbox returning contiguous (1, H, W, 3) uint8 BGR tensor for OpenVINO PrePostProcessor."""
    h, w = img.shape[:2]
    r = min(float(new_h) / max(1, h), float(new_w) / max(1, w))
    rw, rh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    dw = (new_w - rw) * 0.5
    dh = (new_h - rh) * 0.5
    top = max(0, min(new_h - rh, int(round(dh - 0.1))))
    left = max(0, min(new_w - rw, int(round(dw - 0.1))))
    canvas = np.full((1, new_h, new_w, 3), 114, dtype=np.uint8)
    dst = canvas[0, top : top + rh, left : left + rw]
    if (w, h) != (rw, rh):
        cv2.resize(img, (rw, rh), dst=dst, interpolation=cv2.INTER_LINEAR)
    else:
        np.copyto(dst, img)
    return canvas, r, float(left), float(top)


_OV_COMPILED_CACHE_LOCK = threading.Lock()
_OV_COMPILED_CACHE: Dict[Tuple[str, str, Any], Tuple[Any, int, int, str, Dict[int, str], bool]] = {}
_OV_THROUGHPUT_CACHE: Dict[Tuple[str, str, Any], Tuple[Any, int]] = {}
_ORT_SESSION_CACHE: Dict[Tuple[str, Any], Tuple[Any, str, int, int, str]] = {}


class NativeYOLOModel:
    """Zero-Ultralytics native OpenVINO / ONNX Runtime YOLO runner (YOLO26 End-to-End + Detect / Pose / Seg)."""

    def __init__(
        self,
        artifact_path: str,
        backend: str,
        target_imgsz: Optional[int] = None,
        target_hw: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.artifact_path = Path(artifact_path)
        self.backend = backend
        self.target_imgsz = int(target_imgsz) if target_imgsz else None
        self.target_hw = (int(target_hw[0]), int(target_hw[1])) if target_hw else None
        self._ov_compiled = None
        self._ov_req = None
        self._ov_u8_nhwc = False
        self._ov_tp_compiled = None
        self._ov_async_pool = None
        self._ov_lock = threading.Lock()
        self._cache_dir = ""
        self._ort_session = None
        self._ort_input_name = ""
        self.input_h = int(target_imgsz) if target_imgsz else 320
        self.input_w = int(target_imgsz) if target_imgsz else 320
        if self.target_hw is not None:
            self.input_h, self.input_w = self.target_hw
        self.task = "detect"  # detect | pose | segment
        self.names: Dict[int, str] = {}
        self._init_runtime()

    def _init_runtime(self) -> None:
        low_name = self.artifact_path.name.lower()
        if "pose" in low_name:
            self.task = "pose"
        elif "seg" in low_name:
            self.task = "segment"
        else:
            self.task = "detect"

        cores = inference_threads()
        ov_cfg: Dict[str, str] = {
            "PERFORMANCE_HINT": "LATENCY",
            "NUM_STREAMS": "1",
            "INFERENCE_NUM_THREADS": str(cores),
        }
        # Persistent OpenVINO compiled-model cache cuts cold service boot from ~2s to ~50ms
        try:
            cache_base = os.environ.get("GHOST_OV_CACHE_DIR", "").strip()
            if not cache_base:
                local_app = os.environ.get("PROGRAMDATA") or os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
                cache_base = str(Path(local_app) / "ghost_detection_ov_cache")
            Path(cache_base).mkdir(parents=True, exist_ok=True)
            ov_cfg["CACHE_DIR"] = self._cache_dir = cache_base
        except OSError:
            pass

        use_openvino = self.backend.startswith("openvino")
        if use_openvino:
            cache_key = (str(self.artifact_path.resolve()), self.backend, self.target_hw or self.target_imgsz)
            with _OV_COMPILED_CACHE_LOCK:
                cached = _OV_COMPILED_CACHE.get(cache_key)
            if cached is not None:
                compiled, ih, iw, task_c, names_c, u8_nhwc_c = cached
                self._ov_compiled = compiled
                self._ov_req = compiled.create_infer_request()
                self.input_h, self.input_w = ih, iw
                self.task = task_c
                self.names = dict(names_c)
                self._ov_u8_nhwc = bool(u8_nhwc_c)
                return

            import openvino as ov

            core = ov.Core()
            ov_dir = (self.artifact_path, "") if self.artifact_path.is_dir() else _openvino_dir(self.artifact_path)
            if ov_dir is not None:
                self.names = _parse_metadata_names(ov_dir[0] / "metadata.yaml")
            model = self._read_model(core)
            in_shape = model.inputs[0].partial_shape
            if len(in_shape) == 4:
                if self._ov_u8_nhwc and in_shape[1].is_static and in_shape[2].is_static:
                    self.input_h = int(in_shape[1].get_length())
                    self.input_w = int(in_shape[2].get_length())
                elif (not self._ov_u8_nhwc) and in_shape[2].is_static and in_shape[3].is_static:
                    self.input_h = int(in_shape[2].get_length())
                    self.input_w = int(in_shape[3].get_length())
            if len(model.outputs) >= 2:
                self.task = "segment"
            elif len(model.outputs) == 1:
                o_sh = model.outputs[0].partial_shape
                if len(o_sh) == 3 and o_sh[1].is_static and int(o_sh[1].get_length()) == 56:
                    self.task = "pose"
                elif len(o_sh) == 3 and o_sh[2].is_static and int(o_sh[2].get_length()) == E2E_POSE_COLS:
                    self.task = "pose"
            self._ov_compiled = core.compile_model(model, "CPU", ov_cfg)
            self._ov_req = self._ov_compiled.create_infer_request()
            # One silent warmup inference eliminates first-frame latency spike on live cameras
            try:
                if self._ov_u8_nhwc:
                    dummy = np.zeros((1, self.input_h, self.input_w, 3), dtype=np.uint8)
                else:
                    dummy = np.zeros((1, 3, self.input_h, self.input_w), dtype=np.float32)
                self._ov_req.infer({0: dummy})
            except Exception:
                pass
            if not self.names:
                if "shoplift" in low_name:
                    self.names = dict(DEFAULT_SHOP_NAMES)
                elif self.task == "pose":
                    self.names = {0: "person"}
                else:
                    self.names = dict(DEFAULT_COCO_NAMES)
            with _OV_COMPILED_CACHE_LOCK:
                _OV_COMPILED_CACHE[cache_key] = (
                    self._ov_compiled,
                    self.input_h,
                    self.input_w,
                    self.task,
                    dict(self.names),
                    bool(self._ov_u8_nhwc),
                )
            return
        else:
            ort_key = (str(self.artifact_path.resolve()), self.target_hw or self.target_imgsz)
            with _OV_COMPILED_CACHE_LOCK:
                cached_ort = _ORT_SESSION_CACHE.get(ort_key)
            if cached_ort is not None:
                sess, in_name, ih, iw, task_c = cached_ort
                self._ort_session = sess
                self._ort_input_name = in_name
                self.input_h, self.input_w = ih, iw
                self.task = task_c
            else:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = cores
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                avail = list(ort.get_available_providers() or [])
                providers: List[Any] = []
                if os.environ.get("GHOST_FORCE_CPU", "0").strip() != "1":
                    if "TensorrtExecutionProvider" in avail:
                        trt_cache = str(Path(self._cache_dir or ".") / "trt_cache")
                        try:
                            Path(trt_cache).mkdir(parents=True, exist_ok=True)
                        except OSError:
                            pass
                        providers.append((
                            "TensorrtExecutionProvider",
                            {
                                "trt_fp16_enable": True,
                                "trt_engine_cache_enable": True,
                                "trt_engine_cache_path": trt_cache,
                            },
                        ))
                    if "CUDAExecutionProvider" in avail:
                        providers.append("CUDAExecutionProvider")
                    elif "DmlExecutionProvider" in avail:
                        providers.append("DmlExecutionProvider")
                providers.append("CPUExecutionProvider")
                sess = ort.InferenceSession(str(self.artifact_path), sess_options=opts, providers=providers)
                self._ort_session = sess
                in0 = sess.get_inputs()[0]
                self._ort_input_name = in0.name
                if len(in0.shape) == 4:
                    if isinstance(in0.shape[2], int):
                        self.input_h = int(in0.shape[2])
                    elif self.target_hw:
                        self.input_h = self.target_hw[0]
                    elif self.target_imgsz:
                        self.input_h = self.target_imgsz
                    elif self.task == "pose":
                        self.input_h = 192
                    if isinstance(in0.shape[3], int):
                        self.input_w = int(in0.shape[3])
                    elif self.target_hw:
                        self.input_w = self.target_hw[1]
                    elif self.target_imgsz:
                        self.input_w = self.target_imgsz
                    elif self.task == "pose":
                        self.input_w = 192
                if len(sess.get_outputs()) >= 2:
                    self.task = "segment"
                else:
                    osh = sess.get_outputs()[0].shape
                    if len(osh) == 3 and isinstance(osh[1], int) and osh[1] == 56:
                        self.task = "pose"
                    elif len(osh) == 3 and isinstance(osh[2], int) and osh[2] == E2E_POSE_COLS:
                        self.task = "pose"
                with _OV_COMPILED_CACHE_LOCK:
                    _ORT_SESSION_CACHE[ort_key] = (
                        self._ort_session,
                        self._ort_input_name,
                        self.input_h,
                        self.input_w,
                        self.task,
                    )

        if not self.names:
            if "shoplift" in low_name:
                self.names = dict(DEFAULT_SHOP_NAMES)
            elif self.task == "pose":
                self.names = {0: "person"}
            else:
                self.names = dict(DEFAULT_COCO_NAMES)

    def _read_model(self, core: Any) -> Any:
        """The OpenVINO IR, or a dynamic ONNX, at the input size of this network.

        Fuses uint8 NHWC BGR -> f32 NCHW RGB /255 directly into the OpenVINO graph via
        PrePostProcessor so both CPU and `gpu_twin` skip float32 `blobFromImage` copies.
        """
        path = self.artifact_path
        if path.is_dir():
            xml_files = sorted(path.glob("*.xml"))
            if not xml_files:
                raise FileNotFoundError(f"OpenVINO XML bulunamadi: {path}")
            path = xml_files[0]
        model = core.read_model(str(path))
        self._reshape_input(model)
        if os.environ.get("GHOST_DISABLE_OV_PPP", "0").strip() != "1":
            try:
                in_sh = model.inputs[0].partial_shape
                if (
                    len(in_sh) == 4
                    and in_sh[1].is_static
                    and int(in_sh[1].get_length()) == 3
                    and in_sh[2].is_static
                    and in_sh[3].is_static
                ):
                    import openvino as ov
                    from openvino.preprocess import ColorFormat, PrePostProcessor

                    ppp = PrePostProcessor(model)
                    ppp.input().tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")).set_color_format(ColorFormat.BGR)
                    ppp.input().preprocess().convert_color(ColorFormat.RGB).convert_element_type(ov.Type.f32).scale(255.0)
                    ppp.input().model().set_layout(ov.Layout("NCHW"))
                    model = ppp.build()
                    self._ov_u8_nhwc = True
            except Exception:
                self._ov_u8_nhwc = False
        return model

    def _reshape_input(self, model: Any) -> None:
        if self.target_hw is not None:
            shape = [1, 3, self.target_hw[0], self.target_hw[1]]
        elif self.target_imgsz is not None:
            shape = [1, 3, self.target_imgsz, self.target_imgsz]
        else:
            return
        try:
            shp = model.inputs[0].partial_shape
            if (
                len(shp) == 4
                and shp[2].is_static
                and shp[3].is_static
                and int(shp[2].get_length()) == shape[2]
                and int(shp[3].get_length()) == shape[3]
            ):
                return
            model.reshape(shape)
        except Exception:
            pass

    def _forward(self, blob: np.ndarray) -> List[np.ndarray]:
        if self._ov_compiled is not None and self._ov_req is not None:
            twin = None
            if graphics.on:
                key = (str(self.artifact_path), self.target_hw or self.target_imgsz)
                twin = graphics.twin(key, f"{self.artifact_path.stem} {self.input_w}", self._read_model, self._cache_dir)
                outs = twin.answer(blob) if twin is not None else None
                if outs is not None:
                    return outs
            t0 = time.perf_counter()
            with self._ov_lock:
                self._ov_req.infer({0: blob})
                outs = [
                    np.asarray(self._ov_req.get_output_tensor(i).data).copy()
                    for i in range(len(self._ov_compiled.outputs))
                ]
            if twin is not None:
                twin.processor_did(blob, outs, (time.perf_counter() - t0) * 1000.0)
            return outs
        if self._ort_session is not None:
            outs = self._ort_session.run(None, {self._ort_input_name: blob})
            return [np.asarray(o) for o in outs]
        raise RuntimeError("NativeYOLOModel yuklenmedi")

    def _ort_supports_dynamic_batch(self) -> bool:
        if self._ort_session is None:
            return False
        try:
            bdim = self._ort_session.get_inputs()[0].shape[0]
            return not isinstance(bdim, int)
        except Exception:
            return False

    def _ensure_ov_throughput_pool(self) -> Optional[Tuple[Any, List[Any]]]:
        """Lazily compile a true multi-stream OpenVINO THROUGHPUT pool for multi-camera / multi-crop batches."""
        if self._ov_compiled is None:
            return None
        if self._ov_tp_compiled is not None and self._ov_async_pool:
            return self._ov_tp_compiled, self._ov_async_pool
        cache_key = (str(self.artifact_path.resolve()), self.backend + ":tp", self.target_hw or self.target_imgsz)
        with _OV_COMPILED_CACHE_LOCK:
            cached = _OV_THROUGHPUT_CACHE.get(cache_key)
        if cached is not None:
            tp_comp, n_streams = cached
        else:
            import openvino as ov

            core = ov.Core()
            model = self._read_model(core)
            total_cores = os.cpu_count() or 4
            tp_threads = max(inference_threads(), min(total_cores, inference_threads() + 2))
            tp_cfg: Dict[str, str] = {
                "PERFORMANCE_HINT": "THROUGHPUT",
                "INFERENCE_NUM_THREADS": str(tp_threads),
            }
            if self._cache_dir:
                tp_cfg["CACHE_DIR"] = self._cache_dir
            tp_comp = core.compile_model(model, "CPU", tp_cfg)
            try:
                opt_n = int(tp_comp.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS"))
            except Exception:
                opt_n = 2
            n_streams = max(2, min(6, opt_n))
            with _OV_COMPILED_CACHE_LOCK:
                _OV_THROUGHPUT_CACHE[cache_key] = (tp_comp, n_streams)
        self._ov_tp_compiled = tp_comp
        self._ov_async_pool = [tp_comp.create_infer_request() for _ in range(n_streams)]
        return self._ov_tp_compiled, self._ov_async_pool

    def _forward_batch(self, blobs: Sequence[np.ndarray]) -> List[List[np.ndarray]]:
        """Run multi-camera / multi-crop batch inference via dynamic-batch ORT/GPU or true OpenVINO THROUGHPUT pool."""
        n = len(blobs)
        if n == 0:
            return []
        if n == 1:
            return [self._forward(blobs[0])]

        # Path A: True tensor batching on dynamic-batch ONNX Runtime (CUDA / TensorRT / DirectML / CPU)
        if self._ort_session is not None and self._ort_supports_dynamic_batch():
            try:
                stacked = np.concatenate(blobs, axis=0)
                outs = self._ort_session.run(None, {self._ort_input_name: stacked})
                return [[np.asarray(o[i : i + 1]) for o in outs] for i in range(n)]
            except Exception:
                pass

        # Path B: True parallel OpenVINO THROUGHPUT multi-stream InferRequest pool (~1.6x-2.0x faster per cam!)
        if self._ov_compiled is not None:
            try:
                tp_res = self._ensure_ov_throughput_pool()
                if tp_res is not None:
                    tp_comp, pool = tp_res
                    num_outputs = len(tp_comp.outputs)
                    all_outs: List[List[np.ndarray]] = []
                    with self._ov_lock:
                        for offset in range(0, n, len(pool)):
                            chunk = blobs[offset : offset + len(pool)]
                            active_reqs = []
                            for req, b in zip(pool, chunk):
                                req.start_async({0: b}, share_inputs=True)
                                active_reqs.append(req)
                            for req in active_reqs:
                                req.wait()
                                all_outs.append([
                                    np.asarray(req.get_output_tensor(i).data).copy()
                                    for i in range(num_outputs)
                                ])
                    return all_outs
            except Exception:
                pass

        return [self._forward(b) for b in blobs]

    def _decode_outputs(
        self,
        outs: List[np.ndarray],
        conf: float,
        iou: float,
        agnostic_nms: bool,
        classes: Optional[Sequence[int]],
        ratio: float,
        pad_x: float,
        pad_y: float,
        orig_h: int,
        orig_w: int,
    ) -> NativeResult:
        raw = outs[0]
        if raw.ndim == 3:
            raw = raw[0]
        if len(outs) == 1 and _is_e2e_output(raw, self.task):
            return self._decode_e2e(raw, conf, classes, ratio, pad_x, pad_y, orig_h, orig_w)
        pred = raw.T  # (N, C)

        cx = pred[:, 0]
        cy = pred[:, 1]
        bw = pred[:, 2]
        bh = pred[:, 3]
        x1 = cx - bw * 0.5
        y1 = cy - bh * 0.5
        x2 = cx + bw * 0.5
        y2 = cy + bh * 0.5

        if self.task == "pose":
            scores = pred[:, 4]
            mask = scores >= conf
            if not np.any(mask):
                return NativeResult(_BoxesResult(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))), self.names, (orig_h, orig_w))
            boxes_lb = np.stack([x1[mask], y1[mask], x2[mask], y2[mask]], axis=1).astype(np.float32)
            sc_f = scores[mask].astype(np.float32)
            kps_raw = pred[mask, 5:].reshape(-1, 17, 3).astype(np.float32)
            keep = nms_boxes_fast(boxes_lb, sc_f, iou_thr=iou)[:MAX_PEOPLE]
            boxes_lb = boxes_lb[keep]
            sc_f = sc_f[keep]
            kps_raw = kps_raw[keep]

            boxes_orig = boxes_lb.copy()
            boxes_orig[:, [0, 2]] = np.clip((boxes_orig[:, [0, 2]] - pad_x) / ratio, 0, orig_w)
            boxes_orig[:, [1, 3]] = np.clip((boxes_orig[:, [1, 3]] - pad_y) / ratio, 0, orig_h)
            kps_xy = kps_raw[:, :, :2].copy()
            kps_xy[:, :, 0] = np.clip((kps_xy[:, :, 0] - pad_x) / ratio, 0, orig_w)
            kps_xy[:, :, 1] = np.clip((kps_xy[:, :, 1] - pad_y) / ratio, 0, orig_h)
            kps_cf = kps_raw[:, :, 2].copy()
            return NativeResult(
                boxes=_BoxesResult(boxes_orig, sc_f, np.zeros(len(keep), dtype=np.float32)),
                names=self.names,
                orig_shape=(orig_h, orig_w),
                keypoints=_KeypointsResult(kps_xy, kps_cf),
            )

        if self.task == "segment" and len(outs) >= 2:
            protos = outs[1][0] if outs[1].ndim == 4 else outs[1]  # (32, mh, mw)
            nm = protos.shape[0]
            cls_scores = pred[:, 4:-nm]
            mask_coeffs = pred[:, -nm:]
            cls_ids = np.argmax(cls_scores, axis=1)
            scores = cls_scores[np.arange(len(pred)), cls_ids]
            sel = scores >= conf
            if classes is not None:
                cls_set = set(int(c) for c in classes)
                sel &= np.isin(cls_ids, list(cls_set))
            if not np.any(sel):
                return NativeResult(_BoxesResult(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))), self.names, (orig_h, orig_w))
            boxes_lb = np.stack([x1[sel], y1[sel], x2[sel], y2[sel]], axis=1).astype(np.float32)
            sc_f = scores[sel].astype(np.float32)
            cl_f = cls_ids[sel].astype(np.int32)
            mc_f = mask_coeffs[sel].astype(np.float32)
            keep = self._nms_with_class(boxes_lb, sc_f, cl_f, iou, agnostic_nms)[:25]
            boxes_lb = boxes_lb[keep]
            sc_f = sc_f[keep]
            cl_f = cl_f[keep]
            mc_f = mc_f[keep]

            # Decode instance masks in prototype space, crop to box, map to unpadded aspect
            mh, mw = protos.shape[1], protos.shape[2]
            lin = mc_f @ protos.reshape(nm, -1)
            masks_p = (1.0 / (1.0 + np.exp(-np.clip(lin, -20.0, 20.0)))).reshape(-1, mh, mw)
            sx = float(mw) / float(self.input_w)
            sy = float(mh) / float(self.input_h)
            px0 = int(round(pad_x * sx))
            py0 = int(round(pad_y * sy))
            px1 = max(px0 + 1, mw - px0)
            py1 = max(py0 + 1, mh - py0)

            out_masks = []
            for k in range(len(keep)):
                bx1 = max(0, int(np.floor(boxes_lb[k, 0] * sx)))
                by1 = max(0, int(np.floor(boxes_lb[k, 1] * sy)))
                bx2 = min(mw, int(np.ceil(boxes_lb[k, 2] * sx)))
                by2 = min(mh, int(np.ceil(boxes_lb[k, 3] * sy)))
                m_bin = np.zeros((mh, mw), dtype=np.float32)
                if bx2 > bx1 and by2 > by1:
                    m_bin[by1:by2, bx1:bx2] = (masks_p[k, by1:by2, bx1:bx2] >= 0.5).astype(np.float32)
                cropped = m_bin[py0:py1, px0:px1]
                out_masks.append(cv2.resize(cropped, (mw, mh), interpolation=cv2.INTER_NEAREST))
            masks_arr = np.stack(out_masks, axis=0) if out_masks else np.zeros((0, mh, mw), dtype=np.float32)

            boxes_orig = boxes_lb.copy()
            boxes_orig[:, [0, 2]] = np.clip((boxes_orig[:, [0, 2]] - pad_x) / ratio, 0, orig_w)
            boxes_orig[:, [1, 3]] = np.clip((boxes_orig[:, [1, 3]] - pad_y) / ratio, 0, orig_h)
            return NativeResult(
                boxes=_BoxesResult(boxes_orig, sc_f, cl_f),
                names=self.names,
                orig_shape=(orig_h, orig_w),
                masks=_MasksResult(masks_arr),
            )

        # Standard Detect head: [N, 4 + num_classes]
        cls_scores = pred[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(pred)), cls_ids]
        sel = scores >= conf
        if classes is not None:
            sel &= np.isin(cls_ids, [int(c) for c in classes])
        if not np.any(sel):
            return NativeResult(_BoxesResult(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))), self.names, (orig_h, orig_w))
        boxes_lb = np.stack([x1[sel], y1[sel], x2[sel], y2[sel]], axis=1).astype(np.float32)
        sc_f = scores[sel].astype(np.float32)
        cl_f = cls_ids[sel].astype(np.int32)
        keep = self._nms_with_class(boxes_lb, sc_f, cl_f, iou, agnostic_nms)[:MAX_PEOPLE]
        boxes_orig = boxes_lb[keep].copy()
        boxes_orig[:, [0, 2]] = np.clip((boxes_orig[:, [0, 2]] - pad_x) / ratio, 0, orig_w)
        boxes_orig[:, [1, 3]] = np.clip((boxes_orig[:, [1, 3]] - pad_y) / ratio, 0, orig_h)
        return NativeResult(
            boxes=_BoxesResult(boxes_orig, sc_f[keep], cl_f[keep]),
            names=self.names,
            orig_shape=(orig_h, orig_w),
        )

    def _infer_one(
        self,
        frame: np.ndarray,
        conf: float,
        iou: float,
        agnostic_nms: bool,
        classes: Optional[Sequence[int]],
    ) -> NativeResult:
        orig_h, orig_w = frame.shape[:2]
        if self._ov_u8_nhwc:
            blob, ratio, pad_x, pad_y = _letterbox_into(frame, self.input_h, self.input_w)
        else:
            padded, ratio, pad_x, pad_y = _letterbox(frame, self.input_h, self.input_w)
            # Single fused C++ SIMD pass: BGR->RGB + HWC->NCHW + uint8->float32/255 (~3.5x faster, minimal temp RAM)
            blob = cv2.dnn.blobFromImage(padded, scalefactor=1.0 / 255.0, swapRB=True, crop=False)
        outs = self._forward(blob)
        return self._decode_outputs(outs, conf, iou, agnostic_nms, classes, ratio, pad_x, pad_y, orig_h, orig_w)

    def _infer_batch(
        self,
        frames: Sequence[np.ndarray],
        conf: float,
        iou: float,
        agnostic_nms: bool,
        classes: Optional[Sequence[int]],
    ) -> List[NativeResult]:
        if len(frames) == 1:
            return [self._infer_one(frames[0], conf, iou, agnostic_nms, classes)]
        blobs: List[np.ndarray] = []
        metas: List[Tuple[float, float, float, int, int]] = []
        use_u8 = bool(self._ov_u8_nhwc)
        for fr in frames:
            oh, ow = fr.shape[:2]
            if use_u8:
                b, ratio, pad_x, pad_y = _letterbox_into(fr, self.input_h, self.input_w)
                blobs.append(b)
            else:
                padded, ratio, pad_x, pad_y = _letterbox(fr, self.input_h, self.input_w)
                blobs.append(cv2.dnn.blobFromImage(padded, scalefactor=1.0 / 255.0, swapRB=True, crop=False))
            metas.append((ratio, pad_x, pad_y, oh, ow))
        batch_outs = self._forward_batch(blobs)
        return [
            self._decode_outputs(outs, conf, iou, agnostic_nms, classes, r, px, py, oh, ow)
            for outs, (r, px, py, oh, ow) in zip(batch_outs, metas)
        ]

    def _decode_e2e(
        self,
        det: np.ndarray,
        conf: float,
        classes: Optional[Sequence[int]],
        ratio: float,
        pad_x: float,
        pad_y: float,
        orig_h: int,
        orig_w: int,
    ) -> NativeResult:
        """YOLO26 end-to-end (NMS-free) head: rows [x1, y1, x2, y2, score, cls, (17 x (x, y, v))]."""
        sel = det[:, 4] >= conf
        if classes is not None and self.task != "pose":
            sel &= np.isin(det[:, 5].astype(np.int32), [int(c) for c in classes])
        det = det[sel]
        if det.shape[0] == 0:
            return NativeResult(_BoxesResult(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))), self.names, (orig_h, orig_w))
        det = det[np.argsort(-det[:, 4], kind="stable")][:MAX_PEOPLE]
        if self.task == "pose" and len(det) > 1:
            # Now and then the NMS-free head reports one person twice (user's clip: 0.64 and 0.45, IoU 0.99). The second
            # box counted as somebody standing in front of the first and silenced the crop-model note for 3 s.
            det = det[nms_boxes_fast(det[:, :4], det[:, 4], iou_thr=SAME_PERSON_IOU)]
        boxes = det[:, :4].astype(np.float32).copy()
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_x) / ratio, 0, orig_w)
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_y) / ratio, 0, orig_h)
        sc = det[:, 4].astype(np.float32)
        if self.task == "pose":
            kps = det[:, 6:6 + 51].reshape(-1, 17, 3).astype(np.float32)
            kxy = kps[:, :, :2].copy()
            kxy[:, :, 0] = np.clip((kxy[:, :, 0] - pad_x) / ratio, 0, orig_w)
            kxy[:, :, 1] = np.clip((kxy[:, :, 1] - pad_y) / ratio, 0, orig_h)
            return NativeResult(
                boxes=_BoxesResult(boxes, sc, np.zeros(len(det), dtype=np.float32)),
                names=self.names,
                orig_shape=(orig_h, orig_w),
                keypoints=_KeypointsResult(kxy, kps[:, :, 2].copy()),
            )
        return NativeResult(
            boxes=_BoxesResult(boxes, sc, det[:, 5].astype(np.int32)),
            names=self.names,
            orig_shape=(orig_h, orig_w),
        )

    @staticmethod
    def _nms_with_class(boxes: np.ndarray, scores: np.ndarray, clss: np.ndarray, iou_thr: float, agnostic: bool) -> List[int]:
        if agnostic:
            return nms_boxes_fast(boxes, scores, iou_thr=iou_thr)
        offset = clss.astype(np.float32)[:, None] * 4096.0
        return nms_boxes_fast(boxes + offset, scores, iou_thr=iou_thr)

    def predict(
        self,
        source: Any,
        imgsz: int = 480,
        conf: float = 0.25,
        iou: float = 0.50,
        agnostic_nms: bool = True,
        classes: Optional[Sequence[int]] = None,
        half: bool = False,
        verbose: bool = False,
    ) -> List[NativeResult]:
        if isinstance(source, (list, tuple)):
            if len(source) == 0:
                return []
            return self._infer_batch(source, float(conf), float(iou), bool(agnostic_nms), classes)
        return [self._infer_one(source, float(conf), float(iou), bool(agnostic_nms), classes)]


def load_yolo(model_path: str, target_imgsz: Optional[int] = None, target_hw: Optional[Tuple[int, int]] = None):
    prepare_runtime_threads()
    path, backend, half = resolve_weights(model_path, target_imgsz=target_imgsz or (max(target_hw) if target_hw else None))

    if backend in ("openvino", "openvino-int8", "onnxruntime", "onnxruntime-int8"):
        model = NativeYOLOModel(path, backend, target_imgsz=target_imgsz, target_hw=target_hw)
        return model, path, backend, False

    if _dev_ultralytics_enabled():
        from ultralytics import YOLO

        model = YOLO(path)
        return model, path, backend, half

    raise FileNotFoundError(
        f"Model cikarim dosyasi bulunamadi (OpenVINO/ONNX gerekli; '{model_path}'). "
        f"Gelistirme .pt modu icin {DEV_ULTRALYTICS_ENV}=1 ayarlanmalidir."
    )


def predict(
    model: Any,
    frames: Sequence[np.ndarray],
    imgsz: int,
    conf: float,
    half: bool,
    iou: float = 0.50,
    agnostic_nms: bool = True,
):
    """Run inference with explicit NMS IoU and adaptive batching."""
    kwargs: Dict[str, Any] = {
        "imgsz": int(imgsz),
        "conf": float(conf),
        "iou": float(iou),
        "agnostic_nms": bool(agnostic_nms),
        "verbose": False,
    }
    if half:
        kwargs["half"] = True
    if len(frames) == 1:
        return model.predict(frames[0], **kwargs)
    return model.predict(list(frames), **kwargs)


def _extract_det_tuples(res: Any) -> Tuple[List[Tuple[Tuple[float, float, float, float], float, int]], Dict[int, str]]:
    if res is None or res.boxes is None or len(res.boxes) == 0:
        return [], dict(getattr(res, "names", None) or {})
    xyxy = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy().astype(int)
    names = dict(res.names or {})
    dets = [
        ((float(b[0]), float(b[1]), float(b[2]), float(b[3])), float(cf), int(cl))
        for b, cf, cl in zip(xyxy, confs, clss)
    ]
    return dets, names


def predict_with_tta(
    model: Any,
    frame: np.ndarray,
    imgsz: int,
    conf: float,
    half: bool,
    iou: float = 0.50,
    agnostic_nms: bool = True,
    orig_result: Any = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, str]]:
    """Horizontal-Flip Test-Time Augmentation (TTA) with Weighted Box Fusion & NMS."""
    flipped = cv2.flip(frame, 1)
    if orig_result is not None:
        flip_res_list = predict(model, [flipped], imgsz, max(0.20, conf - 0.05), half, iou=iou, agnostic_nms=agnostic_nms)
        res_orig = orig_result
        res_flip = flip_res_list[0] if flip_res_list else None
    else:
        pair = predict(model, [frame, flipped], imgsz, max(0.20, conf - 0.05), half, iou=iou, agnostic_nms=agnostic_nms)
        res_orig = pair[0] if len(pair) > 0 else None
        res_flip = pair[1] if len(pair) > 1 else None

    orig_dets, names = _extract_det_tuples(res_orig)
    flip_dets, flip_names = _extract_det_tuples(res_flip)
    if not names:
        names = flip_names

    fused = merge_tta_boxes(
        orig_dets,
        flip_dets,
        frame_width=int(frame.shape[1]),
        iou_match=max(0.42, iou - 0.05),
        nms_iou=iou,
    )
    fused = [item for item in fused if item[1] >= conf]
    if not fused:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            names,
        )
    xyxy = np.asarray([m[0] for m in fused], dtype=np.float32)
    confs = np.asarray([m[1] for m in fused], dtype=np.float32)
    clss = np.asarray([m[2] for m in fused], dtype=np.int32)
    return xyxy, confs, clss, names


def quantize_onnx_int8(onnx_path: Path) -> Optional[Path]:
    """Quantize an ONNX model to dynamic INT8 weights (~2-3x smaller, faster CPU bandwidth)."""
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        out = onnx_path.with_name(onnx_path.stem + "_int8.onnx")
        quantize_dynamic(
            model_input=str(onnx_path),
            model_output=str(out),
            weight_type=QuantType.QUInt8,
        )
        return out
    except Exception as exc:
        print(f"ONNX INT8 kuantizasyon atlandi ({exc}).")
        return None


def export_for_this_machine(weights: str, imgsz: int = 480, int8: bool = False) -> str:
    """Dev-only exporter (requires GHOST_DEV_ULTRALYTICS=1)."""
    if not _dev_ultralytics_enabled():
        raise RuntimeError(f"Model disa aktarma yalniz gelistirme modunda ({DEV_ULTRALYTICS_ENV}=1) kullanilir.")
    prepare_runtime_threads()
    from ultralytics import YOLO

    model = YOLO(weights)
    gpu = cuda_available()
    if gpu:
        try:
            return str(model.export(format="engine", half=True, imgsz=imgsz, device=0, dynamic=True))
        except Exception:
            pass
        return str(model.export(format="onnx", half=True, imgsz=imgsz, simplify=True, dynamic=True))

    out = model.export(format="onnx", half=False, imgsz=imgsz, simplify=True, dynamic=True)
    if int8:
        quantize_onnx_int8(Path(str(out)))
    try:
        import openvino  # noqa: F401

        return str(model.export(format="openvino", half=False, imgsz=imgsz))
    except Exception:
        return str(out)
