"""Export quantized CPU/GPU models (FP16 / INT8 ONNX & OpenVINO) for Ghost Detection.

`fast_backend.py` automatically loads OpenVINO or INT8/FP16 ONNX when placed next to
the `.pt` weights, cutting memory bandwidth & CPU latency dramatically.

Exports:
  1) temporal_action_model.pt -> temporal_action_model_int8.onnx (~30 MB INT8 CPU)
  2) --yolo (or --all): shoplifting_model.pt -> ONNX (+ INT8 with --int8, OpenVINO if installed)
  3) --pose (or --all): yolov8n-pose.pt -> ONNX (+ INT8 with --int8, OpenVINO if installed)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE_DIR))


def export_temporal_int8() -> Path | None:
    pt_path = ENGINE_DIR / "temporal_action_model.pt"
    int8_onnx = ENGINE_DIR / "temporal_action_model_int8.onnx"
    if not pt_path.is_file():
        if int8_onnx.is_file():
            print(f"temporal_action_model.pt yok ama hazir INT8 ONNX mevcut: {int8_onnx.name}")
            return int8_onnx
        print(f"temporal_action_model.pt yok, atlaniyor: {pt_path}")
        return None

    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from temporal_verifier import TemporalActionVerifier, build_temporal_model

    fp32_onnx = ENGINE_DIR / "_tmp_temporal_fp32.onnx"

    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model = build_temporal_model(num_classes=3, pretrained=False)
    model.load_state_dict(state)
    model.eval()

    dummy = torch.randn(1, 3, 16, 112, 112, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(fp32_onnx),
        input_names=["video"],
        output_names=["logits"],
        dynamic_axes={"video": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        weight_type=QuantType.QUInt8,
    )
    fp32_onnx.unlink(missing_ok=True)
    for sidecar in ENGINE_DIR.glob("_tmp_temporal_fp32.onnx*"):
        sidecar.unlink(missing_ok=True)

    sz_pt = pt_path.stat().st_size / (1024 * 1024)
    sz_int8 = int8_onnx.stat().st_size / (1024 * 1024)
    print(f"EXPORT_OK: {pt_path.name} ({sz_pt:.1f} MB) -> {int8_onnx.name} ({sz_int8:.1f} MB)")

    os.environ["GHOST_TEMPORAL_BACKEND"] = "onnx"
    tv_onnx = TemporalActionVerifier()
    crops = [np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8) for _ in range(16)]
    t0 = time.perf_counter()
    res_onnx = tv_onnx.predict(crops)
    ms_onnx = (time.perf_counter() - t0) * 1000.0
    print(f"CPU ONNX INT8 ({tv_onnx.backend}): {ms_onnx:.1f} ms | pred={res_onnx}")
    return int8_onnx


def export_yolo_cpu(weights_name: str, imgsz: int, int8: bool = True) -> None:
    from fast_backend import export_for_this_machine

    pt = ENGINE_DIR / weights_name
    if not pt.is_file():
        print(f"Model bulunamadi, atlaniyor: {pt}")
        return
    t0 = time.perf_counter()
    out = export_for_this_machine(str(pt), imgsz=imgsz, int8=int8)
    print(f"CPU_EXPORT_OK: {pt.name} (imgsz={imgsz}, int8={int8}) -> {out} ({time.perf_counter() - t0:.1f}s)")
    export_dynamic_onnx(pt, imgsz)


def export_dynamic_onnx(pt: Path, imgsz: int) -> None:
    """Resolution-agnostic ONNX next to the weights. The runtime prefers it whenever a target size is
    requested (performance profiles: eco 256 / balanced 320 / pro 416), because exported OpenVINO IRs
    have their anchor grid baked in and cannot be reshaped. Without it every profile silently runs at
    the IR's export size."""
    from ultralytics import YOLO  # dev-only tooling

    out = YOLO(str(pt)).export(format="onnx", dynamic=True, imgsz=imgsz, simplify=False, opset=17, device="cpu")
    print(f"DYNAMIC_ONNX_OK: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="FP16/INT8 ONNX ve OpenVINO model aktarici")
    parser.add_argument("--yolo", action="store_true", help="shoplifting_model.pt aktar")
    parser.add_argument("--pose", action="store_true", help="yolov8n-pose.pt aktar")
    parser.add_argument("--all", action="store_true", help="Tum modelleri (temporal + yolo + pose) aktar")
    parser.add_argument("--int8", action="store_true", help="CPU ONNX INT8 dinamik kuantizasyon uygula")
    parser.add_argument("--imgsz", type=int, default=480, help="Ana YOLO giris boyutu (480 / 640 / 1280)")
    args = parser.parse_args()

    use_int8 = args.int8 or args.all
    export_temporal_int8()
    if args.yolo or args.all:
        export_yolo_cpu("shoplifting_model.pt", imgsz=args.imgsz, int8=use_int8)
    if args.pose or args.all:
        export_yolo_cpu("yolov8n-pose.pt", imgsz=320, int8=use_int8)


if __name__ == "__main__":
    main()
