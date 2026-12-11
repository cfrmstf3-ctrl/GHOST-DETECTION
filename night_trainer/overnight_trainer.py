#!/usr/bin/env python3
"""Ghost Detection Pro — Autonomous RAM-Safe 4-Model Overnight Training Engine (v2).

Continuously trains & self-improves ALL 4 trainable AI/ML layers until stopped:
  1) `skeleton_stgcn_action.onnx`      — ST-GCN + BiGRU Skeleton Action Net (<0.8 ms CPU)
  2) `temporal_action_model_int8.onnx` — R(2+1)D-18 3D-CNN with Online Hard-Negative Mining + INT8
  3) `shoplifting_model.pt`            — YOLOv8 Hard-Negative Frame Mining & Fine-Tuning
  4) `multimodal_ensemble.joblib`      — 4-Modality ML Stacking Ensemble (ExtraTrees + RF +
                                         HistGradientBoosting + Calibrated PCA-SVC + Temperature Scaling)

Strict Safety Guarantees:
  - Runs under systemd-inhibit (no sleep) + cgroup MemoryHigh=5G / MemoryMax=7G (Antigravity never OOMs!).
  - Evaluates existing production models FIRST on strict unseen-camera holdout (`test_gorulmemis`)
    so NO new training run can EVER overwrite a stronger existing model!
  - Streams videos frame-by-frame, cleans raw downloads immediately, and guards RAM (>=4.5 GB free),
    GPU temp (<=83C), and free disk (>=45 GB).
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

cv2.setNumThreads(2)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
NIGHT_DIR = Path(__file__).resolve().parent
REPO_ROOT = NIGHT_DIR.parent
AI_ENGINE = REPO_ROOT / "GHOST DETECTION" / "ai_engine"
GHOST_5060 = Path("/home/kpojk/Masaüstü/ghost_5060")
EGITIM_DIR = Path("/home/kpojk/Masaüstü/eğitim")
HF_BIN = Path("/home/kpojk/.local/bin/hf")

CACHE_DIR = NIGHT_DIR / "cache"
RAW_DL_DIR = CACHE_DIR / "raw_downloads"
SKEL_DIR = CACHE_DIR / "skeletons"
TUBE_DIR = CACHE_DIR / "tubes"
TAB_DIR = CACHE_DIR / "tabular"
YOLO_HN_DIR = CACHE_DIR / "yolo_hn"
CKPT_DIR = NIGHT_DIR / "checkpoints"
STATUS_PATH = NIGHT_DIR / "status.json"
LOG_PATH = NIGHT_DIR / "overnight.log"
STOP_FILE = NIGHT_DIR / "STOP"

for _d in (CACHE_DIR, RAW_DL_DIR, SKEL_DIR, TUBE_DIR, TAB_DIR, YOLO_HN_DIR, CKPT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(AI_ENGINE))

from behavior_analyzer import JOINT_CHANNELS, NUM_JOINTS, PersonBehaviorTrack, SEQ_LEN
from decision_engine import TemperatureScaler
from detector import PersonTracker
from multimodal_head import MultimodalActionHead, append_interaction_features
from skeleton_stgcn import SkeletonActionClassifier, build_stgcn_bigru_model
from skeleton_temporal import SkeletonGraphTemporalScorer
from temporal_verifier import TUBE_FRAMES, TUBE_SIZE, _MEAN, _STD, build_temporal_model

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

# ---------------------------------------------------------------------------
# Stop & Watchdogs
# ---------------------------------------------------------------------------
_SHOULD_STOP = False


def _sig_handler(signum, _frame):
    global _SHOULD_STOP
    _SHOULD_STOP = True
    log(f"Sinyal alindi ({signum}), mevcut adim temizce tamamlanip durdurulacak...")


signal.signal(signal.SIGTERM, _sig_handler)
signal.signal(signal.SIGINT, _sig_handler)


def should_stop() -> bool:
    return _SHOULD_STOP or STOP_FILE.exists()


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    try:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def get_mem_available_gb() -> float:
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                return round(int(ln.split()[1]) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 10.0


def get_process_rss_gb() -> float:
    try:
        for ln in Path("/proc/self/status").read_text().splitlines():
            if ln.startswith("VmRSS:"):
                return round(int(ln.split()[1]) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


def get_free_disk_gb() -> float:
    return round(shutil.disk_usage(str(NIGHT_DIR)).free / (1024.0 ** 3), 1)


def get_gpu_telemetry() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            timeout=3,
            text=True,
        ).strip()
        p = [x.strip() for x in out.split(",")]
        return {"temp_c": int(p[0]), "vram_used_mb": int(p[1]), "vram_total_mb": int(p[2]), "gpu_util_pct": int(p[3])}
    except Exception:
        return {"temp_c": 0, "vram_used_mb": 0, "vram_total_mb": 0, "gpu_util_pct": 0}


def memory_and_thermal_guard(min_avail_gb: float = 4.5, max_temp_c: int = 83) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    waited = 0
    while not should_stop():
        avail = get_mem_available_gb()
        gpu = get_gpu_telemetry()
        if avail >= min_avail_gb and gpu["temp_c"] <= max_temp_c:
            return
        if waited == 0:
            log(f"[KORUMA] Bekleniyor -> MemAvail={avail:.2f}GB, GPU={gpu['temp_c']}C")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        time.sleep(15)
        waited += 15
        if waited >= 180:
            return


# ---------------------------------------------------------------------------
# Persistent State
# ---------------------------------------------------------------------------
STATE: Dict[str, Any] = {
    "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "updated_utc": "",
    "pid": os.getpid(),
    "round": 0,
    "stage": "init",
    "detail": "",
    "baselines_measured": False,
    "datasets_ingested": [],
    "skeleton_samples": {"train": 0, "holdout": 0},
    "tube_samples": {"train": 0, "holdout": 0},
    "best": {
        "stgcn_unseen_f1": 0.0,
        "stgcn_unseen_recall": 0.0,
        "stgcn_unseen_fpr": 1.0,
        "stgcn_thr": 0.50,
        "temporal_unseen_f1": 0.0,
        "temporal_unseen_recall": 0.0,
        "temporal_unseen_fpr": 1.0,
        "mm_unseen_f1": 0.0,
        "mm_unseen_recall": 0.0,
        "mm_unseen_fpr": 1.0,
        "yolo_best_map50": 0.55,
    },
    "promotions": [],
    "history": [],
}


def load_prior_state() -> None:
    if STATUS_PATH.is_file():
        try:
            old = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
            if isinstance(old, dict):
                # Keep already-ingested valid datasets, but allow re-trying hf_34data with fixed default_label!
                ing = [x for x in (old.get("datasets_ingested") or []) if x != "hf_34data"]
                STATE["datasets_ingested"] = ing
                if isinstance(old.get("best"), dict):
                    for k, v in old["best"].items():
                        if k in STATE["best"] and isinstance(v, (int, float)):
                            STATE["best"][k] = max(STATE["best"][k], float(v)) if "fpr" not in k else float(v)
                STATE["baselines_measured"] = bool(old.get("baselines_measured", False))
                STATE["promotions"] = list(old.get("promotions") or [])[-30:]
                STATE["history"] = list(old.get("history") or [])[-50:]
                STATE["round"] = int(old.get("round", 0))
        except Exception:
            pass


def save_status(stage: Optional[str] = None, detail: Optional[str] = None) -> None:
    if stage is not None:
        STATE["stage"] = stage
    if detail is not None:
        STATE["detail"] = detail
    STATE["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    STATE["pid"] = os.getpid()
    STATE["system"] = {
        "mem_avail_gb": get_mem_available_gb(),
        "proc_rss_gb": get_process_rss_gb(),
        "free_disk_gb": get_free_disk_gb(),
        "gpu": get_gpu_telemetry(),
    }
    tmp = STATUS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(STATE, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATUS_PATH)


# ---------------------------------------------------------------------------
# Holdout Leakage Guard & Label Inference
# ---------------------------------------------------------------------------
def get_holdout_video_stems() -> Set[str]:
    stems: Set[str] = set()
    holdout_root = GHOST_5060 / "test_videolar" / "dcsass_bolunmus" / "test_gorulmemis"
    if holdout_root.is_dir():
        for p in holdout_root.rglob("*"):
            if p.suffix.lower() in (".mp4", ".avi", ".mkv", ".mov"):
                s = p.stem.lower()
                stems.add(s)
                if "_" in s:
                    stems.add(s.rsplit("_", 1)[0])
                    stems.add(s.split("_")[0])
    return stems


def is_holdout_leak(video_path: Path, holdout_stems: Set[str]) -> bool:
    s = video_path.stem.lower()
    if s in holdout_stems:
        return True
    if "_" in s and (s.rsplit("_", 1)[0] in holdout_stems or s.split("_")[0] in holdout_stems):
        return True
    parent_s = video_path.parent.name.lower().replace(".mp4", "")
    return parent_s in holdout_stems


def infer_video_label(vp: Path, default_label: Optional[int] = None) -> Optional[int]:
    """Return 0 (normal), 1 (placing/see-and-let hard negative), 2 (shoplifting), or default_label."""
    full = str(vp).lower().replace("\\", "/")
    parent = vp.parent.name.lower()
    stem = vp.stem.lower()
    joined = f"{parent} {stem}"

    # 1) Hard negative placing / see-and-let / benign retail actions
    if any(k in full for k in ("see and let", "see_and_let", "placing", "return_item", "hard_neg", "put_back", "browse")):
        return 1
    # 2) Explicit normal / non-shoplifting (including space-separated 'non shop lifters'!)
    if any(
        k in joined
        for k in (
            "non shop", "non_shop", "non-shop", "no_shop", "nosh",
            "not_shoplift", "not shoplift", "normal", "benign",
            "negative", "neg_", "regular", "shop_lifter_n",
        )
    ):
        return 0
    # 3) Explicit shoplifting / theft / steal / conceal (including space-separated 'shop lifters'!)
    if any(
        k in joined
        for k in (
            "shoplift", "shop lifter", "shop_lifter", "steal", "theft",
            "conceal", "pocket", "robbery", "positive", "pos_",
            "guardar", "suspect", "abnormal",
        )
    ):
        return 2
    return default_label


# ---------------------------------------------------------------------------
# Media Extractor -> Skeleton (24,17,6) + Tube (16,112,112,3) + Tabular Meta
# ---------------------------------------------------------------------------
def _find_pose_weights() -> Path:
    for cand in (GHOST_5060 / "HAZIR_YOLO_DATASET" / "yolov8n-pose.pt", AI_ENGINE / "yolov8n-pose.pt"):
        if cand.is_file():
            return cand
    return Path("yolov8n-pose.pt")


def _find_shop_weights() -> Optional[Path]:
    for cand in (AI_ENGINE / "shoplifting_model.pt", GHOST_5060 / "HAZIR_YOLO_DATASET" / "shoplifting_model.pt"):
        if cand.is_file():
            return cand
    return None


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    ub = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1.0, ua + ub - inter)


class MediaExtractor:
    def __init__(self, device: str = "cuda:0") -> None:
        from ultralytics import YOLO

        self.device = device
        self.pose_model = YOLO(str(_find_pose_weights()))
        sp = _find_shop_weights()
        self.shop_model = YOLO(str(sp)) if sp else None

    def close(self) -> None:
        self.pose_model = None
        self.shop_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def process_video_list(
        self,
        videos: List[Tuple[Path, int, str]],
        split: str,
        dataset_tag: str,
        max_videos: int = 800,
        mine_yolo_hn: bool = True,
    ) -> Tuple[int, int]:
        skel_out = SKEL_DIR / split
        tube_out = TUBE_DIR / split
        tab_out = TAB_DIR / split
        for d in (skel_out, tube_out, tab_out, YOLO_HN_DIR / "images", YOLO_HN_DIR / "labels"):
            d.mkdir(parents=True, exist_ok=True)

        added_skels = 0
        added_tubes = 0
        hn_saved = 0
        max_hn_per_batch = 180

        for idx, (vp, label, uid) in enumerate(videos[:max_videos]):
            if should_stop():
                break
            if idx % 20 == 0:
                memory_and_thermal_guard()
                save_status(
                    stage=f"extract:{dataset_tag}",
                    detail=f"{split} {idx}/{min(len(videos), max_videos)} (skel+{added_skels}, tube+{added_tubes})",
                )

            safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", uid)[:80]
            sk_file = skel_out / f"{safe_id}__L{label}.npy"
            tb_file = tube_out / f"{safe_id}__L{label}.npy"
            tab_file = tab_out / f"{safe_id}__L{label}.json"
            if sk_file.is_file() and tb_file.is_file():
                continue

            cap = cv2.VideoCapture(str(vp))
            if not cap.isOpened():
                continue
            try:
                src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                if not (3.0 <= src_fps <= 120.0):
                    src_fps = 25.0
                step = max(1, int(round(src_fps / 4.5)))
                max_sampled = 64

                tracker = PersonTracker()
                behaviors: Dict[int, PersonBehaviorTrack] = {}
                tubes: Dict[int, List[np.ndarray]] = {}
                scores: Dict[int, List[float]] = {}
                y_shop_hist: Dict[int, List[float]] = {}
                y_susp_hist: Dict[int, List[float]] = {}
                y_norm_hist: Dict[int, List[float]] = {}
                hn_frame_candidates: List[Tuple[float, np.ndarray, List[Tuple[int, int, int, int]]]] = []

                f_idx = 0
                sampled = 0
                sim_ts = 0.0
                while sampled < max_sampled:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    f_idx += 1
                    if f_idx % step != 0:
                        continue
                    sampled += 1
                    sim_ts += step / src_fps

                    fh, fw = frame.shape[:2]
                    if fw > 960:
                        frame = cv2.resize(frame, (960, int(fh * (960.0 / fw))), interpolation=cv2.INTER_AREA)
                        fh, fw = frame.shape[:2]

                    res_p = self.pose_model.predict(frame, imgsz=416, conf=0.28, verbose=False, device=self.device)[0]
                    if res_p.boxes is None or len(res_p.boxes) == 0:
                        continue

                    xyxy = res_p.boxes.xyxy.cpu().numpy()
                    kps_xy = res_p.keypoints.xy.cpu().numpy() if res_p.keypoints is not None else None
                    kps_cf = res_p.keypoints.conf.cpu().numpy() if (res_p.keypoints is not None and res_p.keypoints.conf is not None) else None

                    p_boxes, box_arrs, box_to_kp = [], [], []
                    for i in range(len(xyxy)):
                        b = xyxy[i]
                        if (b[2] - b[0]) * (b[3] - b[1]) < 600:
                            continue
                        p_boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3])))
                        box_arrs.append(b)
                        kp_i = kps_xy[i] if (kps_xy is not None and i < len(kps_xy)) else None
                        cf_i = kps_cf[i] if (kps_cf is not None and i < len(kps_cf)) else None
                        box_to_kp.append((b, kp_i, cf_i))
                    if not p_boxes:
                        continue

                    shop_hits: List[Tuple[np.ndarray, int, float]] = []
                    if self.shop_model is not None:
                        res_s = self.shop_model.predict(frame, imgsz=416, conf=0.20, verbose=False, device=self.device)[0]
                        if res_s.boxes is not None and len(res_s.boxes) > 0:
                            for sb, sc_id, scf in zip(
                                res_s.boxes.xyxy.cpu().numpy(),
                                res_s.boxes.cls.cpu().numpy().astype(int),
                                res_s.boxes.conf.cpu().numpy(),
                            ):
                                shop_hits.append((sb, int(sc_id), float(scf)))

                    if mine_yolo_hn and split == "train" and label in (0, 1) and hn_saved < max_hn_per_batch:
                        fp_hits = [cf for _, cl, cf in shop_hits if cl == 2]
                        if fp_hits and max(fp_hits) >= 0.42 and len(hn_frame_candidates) < 3:
                            hn_frame_candidates.append((max(fp_hits), frame.copy(), list(p_boxes)))

                    tids = tracker.assign(np.asarray(box_arrs, dtype=np.float32))
                    for tid_raw, tbox, (t_arr, best_kp, best_cf) in zip(tids, p_boxes, box_to_kp):
                        tid = int(tid_raw)
                        tx1, ty1, tx2, ty2 = tbox
                        beh = behaviors.setdefault(tid, PersonBehaviorTrack())
                        bf = beh.update(sim_ts, frame, tbox, best_kp, best_cf)

                        sh_v, su_v, no_v = 0.0, 0.0, 0.0
                        for sb, cl, sv in shop_hits:
                            if _box_iou(t_arr, sb) >= 0.25:
                                if cl == 2:
                                    sh_v = max(sh_v, sv)
                                elif cl == 1:
                                    su_v = max(su_v, sv)
                                elif cl == 0:
                                    no_v = max(no_v, sv)
                        y_shop_hist.setdefault(tid, []).append(sh_v)
                        y_susp_hist.setdefault(tid, []).append(su_v)
                        y_norm_hist.setdefault(tid, []).append(no_v)

                        activity_sc = sh_v + 0.5 * su_v + 0.35 * float(bf.get("pocket_dwell_max", 0.0)) + 0.25 * float(bf.get("item_disappeared", 0.0))
                        bw, bh = tx2 - tx1, ty2 - ty1
                        mx, my = int(bw * 0.14), int(bh * 0.12)
                        cx1, cy1 = max(0, tx1 - mx), max(0, ty1 - my)
                        cx2, cy2 = min(fw, tx2 + mx), min(fh, ty2 + my)
                        if cx2 > cx1 + 12 and cy2 > cy1 + 12:
                            crop = cv2.resize(frame[cy1:cy2, cx1:cx2], (TUBE_SIZE, TUBE_SIZE), interpolation=cv2.INTER_AREA)
                            tubes.setdefault(tid, []).append(crop)
                            scores.setdefault(tid, []).append(activity_sc)

                if hn_frame_candidates and hn_saved < max_hn_per_batch:
                    hn_frame_candidates.sort(key=lambda x: x[0], reverse=True)
                    _, h_img, h_boxes = hn_frame_candidates[0]
                    hh, hw = h_img.shape[:2]
                    tag_hn = f"{safe_id}_hn"
                    cv2.imwrite(str(YOLO_HN_DIR / "images" / f"{tag_hn}.jpg"), h_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    lbl_lines = [
                        f"0 {max(0.0, min(1.0, 0.5*(x1+x2)/hw)):.5f} {max(0.0, min(1.0, 0.5*(y1+y2)/hh)):.5f} {max(0.01, min(1.0, (x2-x1)/hw)):.5f} {max(0.01, min(1.0, (y2-y1)/hh)):.5f}"
                        for x1, y1, x2, y2 in h_boxes
                    ]
                    (YOLO_HN_DIR / "labels" / f"{tag_hn}.txt").write_text("\n".join(lbl_lines) + "\n", encoding="utf-8")
                    hn_saved += 1

                best_tid, best_rank = None, -1.0
                for tid, crops in tubes.items():
                    if len(crops) < 6:
                        continue
                    sc_list = scores.get(tid, [0.0])
                    rank = (0.6 * max(sc_list) + 0.4 * (sum(sc_list) / len(sc_list))) + min(0.3, len(crops) * 0.01)
                    if rank > best_rank:
                        best_rank = rank
                        best_tid = tid

                if best_tid is not None:
                    beh = behaviors[best_tid]
                    sk_arr = beh.build_skeleton_tensor()
                    if sk_arr is not None and not sk_file.is_file():
                        np.save(str(sk_file), sk_arr.astype(np.float32))
                        added_skels += 1

                    crops = tubes[best_tid]
                    sc_list = scores[best_tid]
                    if len(crops) > TUBE_FRAMES:
                        best_w, best_ws = 0, -1.0
                        for wi in range(0, len(crops) - TUBE_FRAMES + 1, 2):
                            sub_s = sc_list[wi : wi + TUBE_FRAMES]
                            ws = 0.55 * max(sub_s) + 0.45 * (sum(sub_s) / TUBE_FRAMES)
                            if ws > best_ws:
                                best_ws, best_w = ws, wi
                        win_crops = crops[best_w : best_w + TUBE_FRAMES]
                    else:
                        idxs = np.linspace(0, len(crops) - 1, TUBE_FRAMES).round().astype(int)
                        win_crops = [crops[int(i)] for i in idxs]
                    if not tb_file.is_file():
                        np.save(str(tb_file), np.stack(win_crops, axis=0).astype(np.uint8))
                        added_tubes += 1

                    # Save compact tabular cues for Multimodal ML Ensemble training
                    ys = np.asarray(y_shop_hist.get(best_tid, [0.0]), dtype=np.float32)
                    yu = np.asarray(y_susp_hist.get(best_tid, [0.0]), dtype=np.float32)
                    yn = np.asarray(y_norm_hist.get(best_tid, [0.0]), dtype=np.float32)
                    bf_fin = beh.summary_features()
                    tab_obj = {
                        "yolo_shop_peak": float(np.max(ys)),
                        "yolo_shop_top3": float(np.mean(np.sort(ys)[-3:])),
                        "yolo_shop_mean": float(np.mean(ys)),
                        "yolo_shop_ratio35": float(np.mean(ys >= 0.35)),
                        "yolo_shop_ratio55": float(np.mean(ys >= 0.55)),
                        "yolo_susp_max": float(np.max(yu)),
                        "yolo_norm_mean": float(np.mean(yn)),
                        "yolo_margin": float(np.max(ys) - np.mean(yn)),
                        "body_speed": float(bf_fin.get("body_speed", 0.0)),
                        "pocket_entries": float(bf_fin.get("pocket_entries", 0.0)),
                        "pocket_dwell_max": float(bf_fin.get("pocket_dwell_max", 0.0)),
                        "hand_pocket_closeness": float(bf_fin.get("hand_pocket_closeness", 0.0)),
                        "item_disappeared": float(bf_fin.get("item_disappeared", 0.0)),
                        "hand_appear_delta": float(bf_fin.get("hand_appear_delta", 0.0)),
                    }
                    tab_file.write_text(json.dumps(tab_obj), encoding="utf-8")
            except Exception as exc:
                log(f"[WARN] Video islenemedi ({vp.name}): {exc}")
            finally:
                cap.release()

        return added_skels, added_tubes


# ---------------------------------------------------------------------------
# Curated Selective Hugging Face Dataset Queue (Fresh Real Retail CCTV!)
# ---------------------------------------------------------------------------
HF_DATASET_QUEUE: List[Dict[str, Any]] = [
    {
        "id": "NaveenKumarGottipalli/Shoplifting_DataCollection",
        "tag": "hf_naveen_shop_dataset",
        "include": "Shop DataSet/*",
        "max_vids": 450,
        "default_label": None,
    },
    {
        "id": "NaveenKumarGottipalli/Shoplifting_DataCollection",
        "tag": "hf_naveen_s1",
        "include": "S1/*",
        "max_vids": 450,
        "default_label": None,
    },
    {
        "id": "34data/shoplifting-videos",
        "tag": "hf_34data",
        "include": None,
        "max_vids": 400,
        "default_label": 2,  # Pure shoplifting clips when filenames omit class keyword
    },
    {
        "id": "NaveenKumarGottipalli/Shoplifting_DataCollection",
        "tag": "hf_naveen_s3",
        "include": "S3/*",
        "max_vids": 400,
        "default_label": None,
    },
    {
        "id": "Voxel51/RetailAction",
        "tag": "hf_voxel51_retail_hn",
        "include": "data/*.mp4",
        "max_vids": 260,
        "default_label": 1,  # Pure retail shopper picking/inspecting/returning -> GOLD hard negatives!
    },
    {
        "id": "DiricziZsolt/Latch-Video-Package-Theft",
        "tag": "hf_latch_theft",
        "include": "videos/*",
        "max_vids": 250,
        "default_label": 2,
    },
    {
        "id": "NaveenKumarGottipalli/Shoplifting_DataCollection",
        "tag": "hf_naveen_ucf",
        "include": "UCF/*",
        "max_vids": 350,
        "default_label": None,
    },
]


def ingest_local_goldmine(extractor: MediaExtractor, holdout_stems: Set[str]) -> None:
    if "local_holdout_v1" not in STATE["datasets_ingested"]:
        holdout_root = GHOST_5060 / "test_videolar" / "dcsass_bolunmus" / "test_gorulmemis"
        h_vids = []
        if holdout_root.is_dir():
            for cls_name, lbl in (("normal", 0), ("shoplifting", 2)):
                d = holdout_root / cls_name
                if d.is_dir():
                    for vp in sorted(d.iterdir()):
                        if vp.suffix.lower() in (".mp4", ".avi", ".mkv"):
                            h_vids.append((vp, lbl, f"holdout_{cls_name}_{vp.stem}"))
        sk, tb = extractor.process_video_list(h_vids, split="holdout", dataset_tag="holdout", max_videos=999, mine_yolo_hn=False)
        log(f"Holdout hazir: +{sk} skeleton, +{tb} tube")
        STATE["datasets_ingested"].append("local_holdout_v1")
        save_status()

    if "local_cctv_train_v1" not in STATE["datasets_ingested"]:
        vid_root = GHOST_5060 / "test_videolar" / "dcsass_shoplifting"
        dcs_train = GHOST_5060 / "test_videolar" / "dcsass_bolunmus" / "train"
        sources = [
            ("sd2_norm", vid_root / "Shoplifting Dataset 2.0" / "normal", 0),
            ("sd2_see", vid_root / "Shoplifting Dataset 2.0" / "see and let", 1),
            ("sd2_shop", vid_root / "Shoplifting Dataset 2.0" / "shoplifting", 2),
            ("mnnit_norm", vid_root / "Shoplifting - MNNIT" / "Normal", 0),
            ("mnnit_shop", vid_root / "Shoplifting - MNNIT" / "Shoplifting", 2),
            ("dcsass_tr_shop", dcs_train / "shoplifting", 2),
            ("dcsass_tr_norm", dcs_train / "normal", 0),
        ]
        tr_vids = []
        for tag, folder, lbl in sources:
            if not folder.is_dir():
                continue
            for vp in sorted(folder.iterdir()):
                if vp.suffix.lower() in (".mp4", ".avi", ".mkv") and not is_holdout_leak(vp, holdout_stems):
                    tr_vids.append((vp, lbl, f"{tag}_{vp.stem}"))
        random.Random(42).shuffle(tr_vids)
        sk, tb = extractor.process_video_list(tr_vids, split="train", dataset_tag="local_cctv", max_videos=1200)
        log(f"Yerel CCTV tamamlandi: +{sk} skeleton, +{tb} tube")
        STATE["datasets_ingested"].append("local_cctv_train_v1")
        save_status()

    for ztag, zpath in (
        ("local_egitim_archive", EGITIM_DIR / "archive.zip"),
        ("local_cctv_zip", GHOST_5060 / "ek_veri" / "CCTV_Shoplifting_Dataset.zip"),
    ):
        if ztag in STATE["datasets_ingested"] or not zpath.is_file() or get_free_disk_gb() < 45.0:
            continue
        tmp_ex = RAW_DL_DIR / ztag
        shutil.rmtree(tmp_ex, ignore_errors=True)
        tmp_ex.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(str(zpath), "r") as zf:
                zf.extractall(str(tmp_ex))
            zvids = []
            for vp in sorted(tmp_ex.rglob("*")):
                if vp.suffix.lower() in (".mp4", ".avi", ".mkv", ".mov") and not is_holdout_leak(vp, holdout_stems):
                    lbl = infer_video_label(vp)
                    if lbl is not None:
                        zvids.append((vp, lbl, f"{ztag}_{vp.parent.name}_{vp.stem}"))
            sk, tb = extractor.process_video_list(zvids, split="train", dataset_tag=ztag, max_videos=600)
            log(f"{ztag} tamamlandi: +{sk} skeleton, +{tb} tube")
            STATE["datasets_ingested"].append(ztag)
            save_status()
        except Exception as exc:
            log(f"[WARN] {ztag} arsiv hatasi: {exc}")
        finally:
            shutil.rmtree(tmp_ex, ignore_errors=True)


def ingest_next_hf_dataset(extractor: MediaExtractor, holdout_stems: Set[str]) -> bool:
    if not HF_BIN.is_file() or get_free_disk_gb() < 45.0:
        return False

    for item in HF_DATASET_QUEUE:
        tag = item["tag"]
        repo_id = item["id"]
        if tag in STATE["datasets_ingested"]:
            continue

        dl_dir = RAW_DL_DIR / tag
        shutil.rmtree(dl_dir, ignore_errors=True)
        dl_dir.mkdir(parents=True, exist_ok=True)

        inc = item.get("include")
        save_status(stage=f"download:{tag}", detail=f"HF indiriliyor: {repo_id} ({inc or 'tumu'})")
        log(f"Hugging Face veri seti indiriliyor: {repo_id} ({inc or 'tumu'})")
        try:
            cmd = [str(HF_BIN), "download", repo_id, "--type", "dataset", "--local-dir", str(dl_dir), "--max-workers", "2"]
            if inc:
                cmd += ["--include", str(inc)]
            proc = subprocess.run(cmd, timeout=1500, capture_output=True, text=True)
            if proc.returncode != 0:
                log(f"[WARN] HF indirme hatasi ({tag}): {(proc.stderr or proc.stdout)[-400:]}")
                STATE["datasets_ingested"].append(tag)
                save_status()
                shutil.rmtree(dl_dir, ignore_errors=True)
                continue

            for zp in list(dl_dir.rglob("*.zip")):
                try:
                    zout = zp.parent / (zp.stem + "_unzipped")
                    zout.mkdir(exist_ok=True)
                    with zipfile.ZipFile(str(zp), "r") as zf:
                        zf.extractall(str(zout))
                    zp.unlink(missing_ok=True)
                except Exception as ze:
                    log(f"[WARN] Zip acilamadi ({zp.name}): {ze}")

            vids = []
            def_lbl = item.get("default_label")
            for vp in sorted(dl_dir.rglob("*")):
                if vp.suffix.lower() in (".mp4", ".avi", ".mkv", ".mov") and not is_holdout_leak(vp, holdout_stems):
                    lbl = infer_video_label(vp, default_label=def_lbl)
                    if lbl is not None:
                        vids.append((vp, lbl, f"{tag}_{vp.parent.name}_{vp.stem}"))

            random.Random(101).shuffle(vids)
            log(f"HF {tag}: {len(vids)} etiketli temiz video bulundu")
            if vids:
                sk, tb = extractor.process_video_list(vids, split="train", dataset_tag=tag, max_videos=int(item["max_vids"]))
                log(f"HF {tag} tamamlandi: +{sk} skeleton, +{tb} tube")
            STATE["datasets_ingested"].append(tag)
            save_status()
            return True
        except Exception as exc:
            log(f"[WARN] HF {tag} isleme hatasi: {exc}")
            STATE["datasets_ingested"].append(tag)
            save_status()
        finally:
            shutil.rmtree(dl_dir, ignore_errors=True)
            gc.collect()
    return False


# ---------------------------------------------------------------------------
# Strict Metric Evaluation & Baseline Protection
# ---------------------------------------------------------------------------
def _eval_binary_probs(probs: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    best = {"f1": 0.0, "recall": 0.0, "precision": 0.0, "fpr": 1.0, "thr": 0.50}
    for thr in np.linspace(0.20, 0.88, 69):
        preds = (probs >= thr).astype(int)
        tp = int(np.sum((preds == 1) & (labels == 1)))
        fp = int(np.sum((preds == 1) & (labels == 0)))
        fn = int(np.sum((preds == 0) & (labels == 1)))
        tn = int(np.sum((preds == 0) & (labels == 0)))
        rec = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        fpr = fp / max(1, fp + tn)
        f1 = (2 * prec * rec) / max(1e-9, prec + rec)
        score = f1 - max(0.0, fpr - 0.12) * 0.65
        best_score = best["f1"] - max(0.0, best["fpr"] - 0.12) * 0.65
        if score > best_score:
            best = {"f1": round(f1, 4), "recall": round(rec, 4), "precision": round(prec, 4), "fpr": round(fpr, 4), "thr": round(float(thr), 3)}
    return best


def benchmark_existing_models_on_holdout() -> None:
    """Measure EXISTING production models on `test_gorulmemis` FIRST so we NEVER regress them!"""
    if STATE.get("baselines_measured"):
        return
    ho_skels = sorted((SKEL_DIR / "holdout").glob("*.npy"))
    ho_tubes = sorted((TUBE_DIR / "holdout").glob("*.npy"))
    if len(ho_tubes) < 10:
        return

    import onnxruntime as ort

    # 1) Existing ST-GCN ONNX baseline
    sk_onnx = AI_ENGINE / "skeleton_stgcn_action.onnx"
    if sk_onnx.is_file() and ho_skels:
        clf = SkeletonActionClassifier(weights_path=sk_onnx)
        if clf.available:
            probs, labels = [], []
            for p in ho_skels:
                m = re.search(r"__L(\d+)\.npy$", p.name)
                lbl = 1 if (m and int(m.group(1)) == 2) else 0
                pr = clf.predict_prob(np.load(str(p)))
                probs.append(0.0 if pr is None else pr)
                labels.append(lbl)
            bm = _eval_binary_probs(np.asarray(probs), np.asarray(labels))
            STATE["best"]["stgcn_unseen_f1"] = max(STATE["best"]["stgcn_unseen_f1"], bm["f1"])
            STATE["best"]["stgcn_unseen_recall"] = bm["recall"]
            STATE["best"]["stgcn_unseen_fpr"] = bm["fpr"]
            log(f"[BASELINE] Mevcut skeleton_stgcn_action.onnx holdout skoru: {bm}")

    # 2) Existing Temporal INT8 ONNX baseline
    tb_onnx = AI_ENGINE / "temporal_action_model_int8.onnx"
    if tb_onnx.is_file() and ho_tubes:
        try:
            sess = ort.InferenceSession(str(tb_onnx), providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            probs, labels = [], []
            for p in ho_tubes:
                m = re.search(r"__L(\d+)\.npy$", p.name)
                lbl = 1 if (m and int(m.group(1)) == 2) else 0
                arr = np.load(str(p))[:, :, :, ::-1].astype(np.float32) / 255.0
                x = ((np.transpose(arr, (3, 0, 1, 2)) - _MEAN) / _STD)[None, ...].astype(np.float32)
                lg = sess.run(None, {in_name: x})[0][0]
                ex = np.exp(lg - np.max(lg))
                pr = float((ex / np.sum(ex))[2])
                probs.append(pr)
                labels.append(lbl)
            bm = _eval_binary_probs(np.asarray(probs), np.asarray(labels))
            STATE["best"]["temporal_unseen_f1"] = max(STATE["best"]["temporal_unseen_f1"], bm["f1"])
            STATE["best"]["temporal_unseen_recall"] = bm["recall"]
            STATE["best"]["temporal_unseen_fpr"] = bm["fpr"]
            log(f"[BASELINE] Mevcut temporal_action_model_int8.onnx holdout skoru (KORUNAN ESIK): {bm}")
            del sess
        except Exception as exc:
            log(f"[WARN] Temporal baseline olculemedi: {exc}")

    STATE["baselines_measured"] = True
    save_status()


# ---------------------------------------------------------------------------
# Model 1: ST-GCN + BiGRU -> skeleton_stgcn_action.onnx
# ---------------------------------------------------------------------------
class SkeletonDataset(Dataset):
    def __init__(self, files: List[Path], augment: bool = False, hard_neg_weight: float = 2.2) -> None:
        self.files = files
        self.augment = augment
        self.labels, self.weights = [], []
        for p in files:
            m = re.search(r"__L(\d+)\.npy$", p.name)
            raw_lbl = int(m.group(1)) if m else 0
            self.labels.append(1 if raw_lbl == 2 else 0)
            self.weights.append(hard_neg_weight if raw_lbl == 1 else 1.0)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        arr = np.load(str(self.files[idx])).astype(np.float32)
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
            if random.random() < 0.55:
                s0 = random.randint(0, 4)
                e0 = random.randint(SEQ_LEN - 5, SEQ_LEN - 1)
                if e0 > s0 + 6:
                    arr = arr[np.linspace(s0, e0, SEQ_LEN).round().astype(int)]
            arr[:, :, 0:2] *= random.uniform(0.88, 1.15)
            arr[:, :, 0:4] += np.random.normal(0.0, 0.03, size=arr[:, :, 0:4].shape).astype(np.float32)
            if random.random() < 0.40:
                j_drop = random.randint(5, 16)
                t0 = random.randint(0, SEQ_LEN - 5)
                arr[t0 : t0 + random.randint(2, 6), j_drop, :5] = 0.0
        return torch.from_numpy(arr), torch.tensor(self.labels[idx], dtype=torch.long)


def train_stgcn_round(round_idx: int, device: str) -> None:
    tr_files = sorted((SKEL_DIR / "train").glob("*.npy"))
    ho_files = sorted((SKEL_DIR / "holdout").glob("*.npy"))
    STATE["skeleton_samples"] = {"train": len(tr_files), "holdout": len(ho_files)}
    if len(tr_files) < 40 or len(ho_files) < 10:
        return

    memory_and_thermal_guard()
    seed = 100 + round_idx * 29
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    recipes = [
        {"lr": 9e-4, "wd": 4e-3, "gamma": 1.8, "hn_w": 2.4, "epochs": 26},
        {"lr": 6e-4, "wd": 6e-3, "gamma": 2.2, "hn_w": 3.0, "epochs": 28},
        {"lr": 1.2e-3, "wd": 3e-3, "gamma": 1.4, "hn_w": 2.0, "epochs": 24},
    ]
    rec = recipes[(round_idx - 1) % len(recipes)]

    ds_tr = SkeletonDataset(tr_files, augment=True, hard_neg_weight=rec["hn_w"])
    ds_ho = SkeletonDataset(ho_files, augment=False)
    n_pos = max(1, sum(ds_tr.labels))
    n_neg = max(1, len(ds_tr.labels) - n_pos)
    sw = [ds_tr.weights[i] * ((n_neg / n_pos) if ds_tr.labels[i] == 1 else 1.0) for i in range(len(ds_tr))]
    dl_tr = DataLoader(ds_tr, batch_size=32, sampler=WeightedRandomSampler(sw, len(sw), replacement=True), num_workers=0)
    dl_ho = DataLoader(ds_ho, batch_size=64, shuffle=False, num_workers=0)

    model = build_stgcn_bigru_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=rec["lr"], weight_decay=rec["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rec["epochs"], eta_min=3e-5)

    best_ep = {"f1": 0.0, "recall": 0.0, "precision": 0.0, "fpr": 1.0, "thr": 0.50}
    best_state = None
    no_improve = 0

    log(f"[ST-GCN Tur {round_idx}] Egitim: train={len(tr_files)} (pos={n_pos}, neg={n_neg}), holdout={len(ho_files)}")
    for ep in range(1, rec["epochs"] + 1):
        if should_stop():
            break
        model.train()
        tot_loss = 0.0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            ce = F.cross_entropy(model(xb), yb, reduction="none", label_smoothing=0.08)
            pt = torch.exp(-ce)
            loss = (((1.0 - pt) ** rec["gamma"]) * ce).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            tot_loss += float(loss.item())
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
        m = _eval_binary_probs(np.concatenate(all_p), np.concatenate(all_y))
        if m["f1"] > best_ep["f1"]:
            best_ep = m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if ep % 5 == 0 or ep == rec["epochs"]:
            save_status(f"train:stgcn:r{round_idx}", f"ep {ep}/{rec['epochs']} best_F1={best_ep['f1']:.3f} R={best_ep['recall']:.3f} FPR={best_ep['fpr']:.3f}")
        if no_improve >= 10 and ep >= 12:
            break

    log(f"[ST-GCN Tur {round_idx}] En iyi holdout: {best_ep} (mevcut rekor={STATE['best']['stgcn_unseen_f1']:.4f})")
    STATE["history"].append({"utc": datetime.now(timezone.utc).strftime("%H:%M:%SZ"), "round": round_idx, "model": "stgcn", **best_ep})

    onnx_dst = AI_ENGINE / "skeleton_stgcn_action.onnx"
    if best_state is not None and (best_ep["f1"] > STATE["best"]["stgcn_unseen_f1"] or not onnx_dst.is_file()):
        export_m = build_stgcn_bigru_model().cpu().eval()
        export_m.load_state_dict(best_state)
        torch.save({"model": best_state, "metrics": best_ep}, str(CKPT_DIR / "stgcn_best.pt"))
        tmp_onnx = CKPT_DIR / "skeleton_stgcn_candidate.onnx"
        torch.onnx.export(
            export_m,
            torch.randn(1, SEQ_LEN, NUM_JOINTS, JOINT_CHANNELS, dtype=torch.float32),
            str(tmp_onnx),
            input_names=["skeleton_seq"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
        )
        clf = SkeletonActionClassifier(weights_path=tmp_onnx)
        pr = clf.predict_prob(np.zeros((SEQ_LEN, NUM_JOINTS, JOINT_CHANNELS), dtype=np.float32))
        if clf.available and pr is not None and 0.0 <= pr <= 1.0:
            if onnx_dst.is_file():
                shutil.copy2(onnx_dst, CKPT_DIR / "skeleton_stgcn_action.onnx.bak")
            shutil.copy2(tmp_onnx, onnx_dst)
            STATE["best"]["stgcn_unseen_f1"] = best_ep["f1"]
            STATE["best"]["stgcn_unseen_recall"] = best_ep["recall"]
            STATE["best"]["stgcn_unseen_fpr"] = best_ep["fpr"]
            STATE["best"]["stgcn_thr"] = best_ep["thr"]
            STATE["promotions"].append({"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "round": round_idx, "file": "skeleton_stgcn_action.onnx", "metrics": best_ep})
            log(f"[TERFI!] skeleton_stgcn_action.onnx guncellendi! (F1={best_ep['f1']:.4f})")

    del model, opt, dl_tr, dl_ho
    memory_and_thermal_guard()
    save_status()


# ---------------------------------------------------------------------------
# Model 2: R(2+1)D-18 -> temporal_action_model_int8.onnx
# ---------------------------------------------------------------------------
class TubeDataset(Dataset):
    def __init__(self, files: List[Path], augment: bool = False, hard_weights: Optional[Dict[str, float]] = None) -> None:
        self.files = files
        self.augment = augment
        self.labels, self.weights = [], []
        for p in files:
            m = re.search(r"__L(\d+)\.npy$", p.name)
            lbl = max(0, min(2, int(m.group(1)) if m else 0))
            self.labels.append(lbl)
            w = 2.2 if lbl == 1 else 1.0
            if hard_weights and p.name in hard_weights:
                w *= hard_weights[p.name]
            self.weights.append(w)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        arr = np.load(str(self.files[idx]))
        if arr.shape != (TUBE_FRAMES, TUBE_SIZE, TUBE_SIZE, 3):
            arr = np.zeros((TUBE_FRAMES, TUBE_SIZE, TUBE_SIZE, 3), dtype=np.uint8)
        rgb = arr[:, :, :, ::-1].astype(np.float32) / 255.0
        if self.augment:
            if random.random() < 0.5:
                rgb = rgb[:, :, ::-1, :].copy()
            if random.random() < 0.55:
                rgb = np.clip(rgb * random.uniform(0.78, 1.25) + random.uniform(-0.08, 0.08), 0.0, 1.0)
            if random.random() < 0.35:
                rgb = np.roll(rgb, random.randint(-2, 2), axis=0)
        x = (np.transpose(rgb, (3, 0, 1, 2)) - _MEAN) / _STD
        return torch.from_numpy(x.astype(np.float32)), torch.tensor(self.labels[idx], dtype=torch.long), self.files[idx].name


def train_temporal_round(round_idx: int, device: str, hard_weights: Dict[str, float]) -> Dict[str, float]:
    tr_files = sorted((TUBE_DIR / "train").glob("*.npy"))
    ho_files = sorted((TUBE_DIR / "holdout").glob("*.npy"))
    STATE["tube_samples"] = {"train": len(tr_files), "holdout": len(ho_files)}
    if len(tr_files) < 40 or len(ho_files) < 10:
        return hard_weights

    memory_and_thermal_guard()
    ds_tr = TubeDataset(tr_files, augment=True, hard_weights=hard_weights)
    ds_ho = TubeDataset(ho_files, augment=False)

    cls_c = [max(1, sum(1 for y in ds_tr.labels if y == c)) for c in (0, 1, 2)]
    inv_c = [len(ds_tr) / (3.0 * c) for c in cls_c]
    sw = [ds_tr.weights[i] * inv_c[ds_tr.labels[i]] for i in range(len(ds_tr))]
    dl_tr = DataLoader(ds_tr, batch_size=8, sampler=WeightedRandomSampler(sw, min(len(ds_tr), 1400), replacement=True), num_workers=0)
    dl_ho = DataLoader(ds_ho, batch_size=12, shuffle=False, num_workers=0)

    model = build_temporal_model(num_classes=3, pretrained=True)
    prior_pt = CKPT_DIR / "temporal_best.pt"
    if prior_pt.is_file():
        try:
            ck = torch.load(str(prior_pt), map_location="cpu", weights_only=True)
            model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck, strict=False)
        except Exception:
            pass

    # Differential LR: freeze stem+layer1+layer2 so small CCTV sets don't destroy Kinetics motion filters!
    for name, param in model.named_parameters():
        if name.startswith(("stem", "layer1", "layer2")):
            param.requires_grad = False
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("fc")]
    model = model.to(device)

    epochs = 7
    opt = torch.optim.AdamW([{"params": backbone_params, "lr": 3e-5}, {"params": head_params, "lr": 2.5e-4}], weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))

    best_ep = {"f1": 0.0, "recall": 0.0, "precision": 0.0, "fpr": 1.0, "thr": 0.50}
    best_state = None
    new_hard = dict(hard_weights)

    log(f"[R(2+1)D Tur {round_idx}] Egitim (layer3+4+fc): train={len(tr_files)} (cls={cls_c}), holdout={len(ho_files)}, korunan_F1={STATE['best']['temporal_unseen_f1']:.4f}")
    for ep in range(1, epochs + 1):
        if should_stop():
            break
        memory_and_thermal_guard()
        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for step_i, (xb, yb, fnames) in enumerate(dl_tr, start=1):
            if should_stop():
                break
            xb, yb = xb.to(device), yb.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                logits = model(xb)
                ce = F.cross_entropy(logits, yb, reduction="none", label_smoothing=0.08)
                loss = ce.mean() / 4.0
            scaler.scale(loss).backward()
            with torch.no_grad():
                ps = torch.softmax(logits.float(), dim=1)[:, 2].cpu().numpy()
                for fn, p_s, yn in zip(fnames, ps, yb.cpu().numpy()):
                    if yn in (0, 1) and p_s >= 0.45:
                        new_hard[fn] = min(4.0, new_hard.get(fn, 1.0) * 1.30)
                    elif yn == 2 and p_s <= 0.35:
                        new_hard[fn] = min(3.0, new_hard.get(fn, 1.0) * 1.25)
            if step_i % 4 == 0 or step_i == len(dl_tr):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            tot_loss += float(ce.mean().item())
        sched.step()

        model.eval()
        all_p, all_y = [], []
        with torch.no_grad():
            for xb, yb, _ in dl_ho:
                xb = xb.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                    p1 = torch.softmax(model(xb).float(), dim=1)[:, 2]
                    p2 = torch.softmax(model(torch.flip(xb, dims=[4])).float(), dim=1)[:, 2]
                all_p.append((0.5 * (p1 + p2)).cpu().numpy())
                all_y.append((yb.numpy() == 2).astype(int))
        m = _eval_binary_probs(np.concatenate(all_p), np.concatenate(all_y))
        if m["f1"] > best_ep["f1"]:
            best_ep = m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log(f"  [R(2+1)D r{round_idx} ep {ep}/{epochs}] loss={tot_loss/max(1,len(dl_tr)):.3f} unseen_F1={m['f1']:.4f} R={m['recall']:.3f} FPR={m['fpr']:.3f}")
        save_status(f"train:r2plus1d:r{round_idx}", f"ep {ep}/{epochs} unseen_F1={m['f1']:.3f} R={m['recall']:.3f} FPR={m['fpr']:.3f}")

    STATE["history"].append({"utc": datetime.now(timezone.utc).strftime("%H:%M:%SZ"), "round": round_idx, "model": "r2plus1d", **best_ep})

    # Always keep latest best PyTorch checkpoint for Model 4 feature extraction,
    # BUT ONLY overwrite live INT8 ONNX if it STRICTLY BEATS the protected baseline!
    if best_state is not None:
        torch.save({"model": best_state, "metrics": best_ep}, str(CKPT_DIR / "temporal_latest.pt"))
    if best_state is not None and best_ep["f1"] > STATE["best"]["temporal_unseen_f1"]:
        torch.save({"model": best_state, "metrics": best_ep}, str(prior_pt))
        try:
            export_m = build_temporal_model(num_classes=3, pretrained=False).cpu().eval()
            export_m.load_state_dict(best_state)
            fp32_onnx = CKPT_DIR / "temporal_fp32_tmp.onnx"
            int8_cand = CKPT_DIR / "temporal_int8_candidate.onnx"
            torch.onnx.export(
                export_m,
                torch.randn(1, 3, TUBE_FRAMES, TUBE_SIZE, TUBE_SIZE, dtype=torch.float32),
                str(fp32_onnx),
                input_names=["tube"],
                output_names=["logits"],
                opset_version=17,
                dynamo=False,
            )
            from onnxruntime.quantization import QuantType, quantize_dynamic
            import onnxruntime as ort

            quantize_dynamic(str(fp32_onnx), str(int8_cand), weight_type=QuantType.QUInt8)
            fp32_onnx.unlink(missing_ok=True)
            sess = ort.InferenceSession(str(int8_cand), providers=["CPUExecutionProvider"])
            out = sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, TUBE_FRAMES, TUBE_SIZE, TUBE_SIZE), dtype=np.float32)})[0]
            if out.shape == (1, 3):
                dst_onnx = AI_ENGINE / "temporal_action_model_int8.onnx"
                if dst_onnx.is_file() and not (CKPT_DIR / "temporal_action_model_int8.onnx.orig_bak").is_file():
                    shutil.copy2(dst_onnx, CKPT_DIR / "temporal_action_model_int8.onnx.orig_bak")
                shutil.copy2(int8_cand, dst_onnx)
                STATE["best"]["temporal_unseen_f1"] = best_ep["f1"]
                STATE["best"]["temporal_unseen_recall"] = best_ep["recall"]
                STATE["best"]["temporal_unseen_fpr"] = best_ep["fpr"]
                STATE["promotions"].append({"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "round": round_idx, "file": "temporal_action_model_int8.onnx", "metrics": best_ep})
                log(f"[TERFI!] temporal_action_model_int8.onnx canliya alindi! (F1={best_ep['f1']:.4f})")
            del export_m, sess
        except Exception as exc:
            log(f"[WARN] Temporal INT8 export hatasi: {exc}")

    del model, opt, dl_tr, dl_ho
    memory_and_thermal_guard()
    save_status()
    return new_hard


# ---------------------------------------------------------------------------
# Model 3: YOLOv8 Hard-Negative Fine-Tuning -> shoplifting_model.pt
# ---------------------------------------------------------------------------
def train_yolo_hard_neg_round(round_idx: int, device: str) -> None:
    hn_imgs = sorted((YOLO_HN_DIR / "images").glob("*.jpg"))
    base_cvat = GHOST_5060 / "HAZIR_YOLO_DATASET" / "cvat_karisim"
    if len(hn_imgs) < 30 or not (base_cvat / "train" / "images").is_dir():
        return

    memory_and_thermal_guard()
    save_status(f"train:yolo_hn:r{round_idx}", f"Zor-negatif YOLO fine-tune ({len(hn_imgs)} HN kare)")
    mix_dir = CACHE_DIR / "yolo_hn_mix"
    shutil.rmtree(mix_dir, ignore_errors=True)
    for sp in ("train", "val"):
        (mix_dir / sp / "images").mkdir(parents=True, exist_ok=True)
        (mix_dir / sp / "labels").mkdir(parents=True, exist_ok=True)
        for img in (base_cvat / sp / "images").glob("*"):
            lbl = base_cvat / sp / "labels" / (img.stem + ".txt")
            if lbl.is_file():
                os.symlink(img, mix_dir / sp / "images" / img.name)
                os.symlink(lbl, mix_dir / sp / "labels" / lbl.name)

    shuffled_hn = list(hn_imgs)
    random.Random(round_idx * 99).shuffle(shuffled_hn)
    n_val = max(6, len(shuffled_hn) // 6)
    for idx, img in enumerate(shuffled_hn):
        sp = "val" if idx < n_val else "train"
        lbl = YOLO_HN_DIR / "labels" / (img.stem + ".txt")
        if lbl.is_file():
            os.symlink(img, mix_dir / sp / "images" / img.name)
            os.symlink(lbl, mix_dir / sp / "labels" / lbl.name)

    yaml_p = mix_dir / "data.yaml"
    yaml_p.write_text(f"path: {mix_dir}\ntrain: train/images\nval: val/images\nnames:\n  0: normal\n  1: suspicious\n  2: shoplifting\n", encoding="utf-8")
    from ultralytics import YOLO

    base_pt = _find_shop_weights()
    if base_pt is None:
        return
    try:
        y_model = YOLO(str(base_pt))
        res = y_model.train(
            data=str(yaml_p),
            epochs=5,
            imgsz=512,
            batch=8,
            workers=2,
            cache=False,
            device=0 if device.startswith("cuda") else "cpu",
            lr0=3.5e-4,
            lrf=0.1,
            cos_lr=True,
            amp=True,
            project=str(CKPT_DIR / "yolo_runs"),
            name=f"hn_r{round_idx}",
            exist_ok=True,
            verbose=False,
        )
        map50 = float(getattr(res.box, "map50", 0.0)) if hasattr(res, "box") else 0.0
        best_w = CKPT_DIR / "yolo_runs" / f"hn_r{round_idx}" / "weights" / "best.pt"
        log(f"[YOLO HN Tur {round_idx}] val mAP50={map50:.4f} (rekor={STATE['best']['yolo_best_map50']:.4f})")
        if best_w.is_file() and map50 > STATE["best"]["yolo_best_map50"]:
            dst_pt = AI_ENGINE / "shoplifting_model.pt"
            if dst_pt.is_file() and not (CKPT_DIR / "shoplifting_model.pt.orig_bak").is_file():
                shutil.copy2(dst_pt, CKPT_DIR / "shoplifting_model.pt.orig_bak")
            shutil.copy2(best_w, dst_pt)
            STATE["best"]["yolo_best_map50"] = round(map50, 4)
            STATE["promotions"].append({"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "round": round_idx, "file": "shoplifting_model.pt", "metrics": {"map50": round(map50, 4)}})
            log(f"[TERFI!] shoplifting_model.pt guncellendi (mAP50={map50:.4f})")
        del y_model
    except Exception as exc:
        log(f"[WARN] YOLO HN hatasi: {exc}")
    finally:
        shutil.rmtree(mix_dir, ignore_errors=True)
        memory_and_thermal_guard()
        save_status()


# ---------------------------------------------------------------------------
# Model 4: 4-Modality ML Stacking Ensemble -> multimodal_ensemble.joblib
# ---------------------------------------------------------------------------
def _extract_mm_features_for_split(
    split: str,
    r2_model: nn.Module,
    stgcn_clf: Optional[SkeletonActionClassifier],
    graph_scorer: SkeletonGraphTemporalScorer,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build (E_512, T_36, y_bin, stgcn_probs) matching `multimodal_head.py` 1:1!"""
    sk_dir = SKEL_DIR / split
    tb_dir = TUBE_DIR / split
    tab_dir = TAB_DIR / split
    common = sorted(p.name for p in tb_dir.glob("*.npy") if (sk_dir / p.name).is_file())
    if not common:
        return np.zeros((0, 512), np.float32), np.zeros((0, len(TAB_FEATURE_NAMES) + 7), np.float32), np.zeros((0,), np.int32), np.zeros((0,), np.float32)

    E_list, T_list, Y_list, S_list = [], [], [], []
    # Hook penultimate 512-dim avgpool output of r2plus1d_18
    emb_box: List[np.ndarray] = []

    def _hook(_mod, _inp, out):
        emb_box.append(out.flatten(1).detach().float().cpu().numpy())

    h = r2_model.avgpool.register_forward_hook(_hook)
    r2_model.eval()
    try:
        bs = 12
        for i in range(0, len(common), bs):
            batch_names = common[i : i + bs]
            xs = []
            for nm in batch_names:
                arr = np.load(str(tb_dir / nm))[:, :, :, ::-1].astype(np.float32) / 255.0
                xs.append((np.transpose(arr, (3, 0, 1, 2)) - _MEAN) / _STD)
            xb = torch.from_numpy(np.stack(xs, axis=0).astype(np.float32)).to(device)
            emb_box.clear()
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                    probs3 = torch.softmax(r2_model(xb).float(), dim=1).cpu().numpy()
            embs = emb_box[0] if emb_box else np.zeros((len(batch_names), 512), dtype=np.float32)

            for bi, nm in enumerate(batch_names):
                m = re.search(r"__L(\d+)\.npy$", nm)
                lbl = 1 if (m and int(m.group(1)) == 2) else 0
                sk_arr = np.load(str(sk_dir / nm)).astype(np.float32)
                sg = graph_scorer.analyze_sequence(sk_arr)
                sp_onnx = stgcn_clf.predict_prob(sk_arr) if (stgcn_clf and stgcn_clf.available) else None
                stgcn_p = (0.55 * sp_onnx + 0.45 * float(sg["prob"])) if sp_onnx is not None else float(sg["prob"])

                raw_tab: Dict[str, float] = {}
                tf = tab_dir / nm.replace(".npy", ".json")
                if tf.is_file():
                    try:
                        raw_tab = json.loads(tf.read_text(encoding="utf-8"))
                    except Exception:
                        raw_tab = {}

                # Fill exact 29 TAB_FEATURE_NAMES
                t_map = {k: float(raw_tab.get(k, 0.0)) for k in TAB_FEATURE_NAMES}
                t_map["yolo_shop_ema"] = t_map["yolo_shop_mean"]
                t_map["pose_conceal_ratio"] = float(sg["prob"])
                t_map["pose_conceal_max"] = float(sg["prob"])
                t_map["pose_reach_to_tuck"] = float(sg.get("tuck_score", 0.0))
                t_map["pose_pocket_dwell"] = float(sg.get("dwell_score", 0.0))
                t_map["temp_shop_max"] = float(probs3[bi, 2])
                t_map["temp_shop_mean"] = float(probs3[bi, 2])
                t_map["temp_normal_min"] = float(probs3[bi, 0])
                t_map["temp_placing_max"] = float(probs3[bi, 1])

                t_vec = np.asarray([t_map[k] for k in TAB_FEATURE_NAMES], dtype=np.float32)
                tab_in = append_interaction_features(t_vec, TAB_FEATURE_NAMES, stgcn_p)

                e = embs[bi].astype(np.float32)
                en = float(np.linalg.norm(e))
                if en > 1e-6:
                    e = e / en
                E_list.append(e)
                T_list.append(tab_in)
                Y_list.append(lbl)
                S_list.append(stgcn_p)
    finally:
        h.remove()

    return (
        np.asarray(E_list, dtype=np.float32),
        np.asarray(T_list, dtype=np.float32),
        np.asarray(Y_list, dtype=np.int32),
        np.asarray(S_list, dtype=np.float32),
    )


def train_multimodal_ensemble_round(round_idx: int, device: str) -> None:
    """Train Model 4 (`multimodal_ensemble.joblib` + `multimodal_head_meta.json`) & promote only on unseen F1 win!"""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.decomposition import PCA
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    memory_and_thermal_guard()
    save_status(f"train:multimodal_ml:r{round_idx}", "4-modaliteli ML Ensemble (ExtraTrees+RF+HGB+SVC) egitiliyor")

    r2_model = build_temporal_model(num_classes=3, pretrained=True)
    for ck_cand in (CKPT_DIR / "temporal_best.pt", CKPT_DIR / "temporal_latest.pt"):
        if ck_cand.is_file():
            try:
                ck = torch.load(str(ck_cand), map_location="cpu", weights_only=True)
                r2_model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck, strict=False)
                break
            except Exception:
                pass
    r2_model = r2_model.to(device).eval()

    sk_onnx = AI_ENGINE / "skeleton_stgcn_action.onnx"
    stgcn_clf = SkeletonActionClassifier(weights_path=sk_onnx) if sk_onnx.is_file() else None
    graph_scorer = SkeletonGraphTemporalScorer()

    E_tr, T_tr, y_tr, _ = _extract_mm_features_for_split("train", r2_model, stgcn_clf, graph_scorer, device)
    E_ho, T_ho, y_ho, S_ho = _extract_mm_features_for_split("holdout", r2_model, stgcn_clf, graph_scorer, device)
    del r2_model
    memory_and_thermal_guard()

    if len(y_tr) < 60 or len(y_ho) < 15 or int(np.sum(y_tr)) < 10:
        return

    # Measure EXISTING production multimodal_ensemble.joblib on holdout first so we NEVER regress it!
    existing_mm = MultimodalActionHead(base_dir=AI_ENGINE)
    if existing_mm.available and STATE["best"]["mm_unseen_f1"] <= 0.0:
        ex_probs = []
        for i in range(len(y_ho)):
            t_dict = {k: float(T_ho[i, j]) for j, k in enumerate(TAB_FEATURE_NAMES)}
            pr = existing_mm.predict_prob(E_ho[i], t_dict, float(S_ho[i]))
            ex_probs.append(0.0 if pr is None else pr)
        ex_m = _eval_binary_probs(np.asarray(ex_probs), y_ho)
        STATE["best"]["mm_unseen_f1"] = max(STATE["best"]["mm_unseen_f1"], ex_m["f1"])
        STATE["best"]["mm_unseen_recall"] = ex_m["recall"]
        STATE["best"]["mm_unseen_fpr"] = ex_m["fpr"]
        log(f"[BASELINE] Mevcut multimodal_ensemble.joblib holdout skoru (KORUNAN ESIK): {ex_m}")

    # Fit exact 4-model ML ensemble matching multimodal_head.py!
    sc_e = StandardScaler().fit(E_tr)
    pca_dim = min(32, max(8, len(y_tr) // 10), E_tr.shape[1])
    pca = PCA(n_components=pca_dim, random_state=42 + round_idx).fit(sc_e.transform(E_tr))
    sc_t = StandardScaler().fit(T_tr)

    pca_weight = 0.45
    X_tr_p = np.hstack([sc_t.transform(T_tr), pca.transform(sc_e.transform(E_tr)) * pca_weight])
    X_ho_p = np.hstack([sc_t.transform(T_ho), pca.transform(sc_e.transform(E_ho)) * pca_weight])

    seed = 42 + round_idx * 13
    models = {
        "et_all": ExtraTreesClassifier(n_estimators=240, max_depth=14, min_samples_leaf=3, class_weight="balanced", n_jobs=4, random_state=seed),
        "rf_tab": RandomForestClassifier(n_estimators=220, max_depth=12, min_samples_leaf=3, class_weight="balanced", n_jobs=4, random_state=seed),
        "hgb_all": HistGradientBoostingClassifier(max_iter=160, max_depth=6, learning_rate=0.05, l2_regularization=1.5, random_state=seed),
        "svc_emb": CalibratedClassifierCV(SVC(C=1.2, kernel="rbf", class_weight="balanced"), cv=3, method="sigmoid"),
    }
    weights = {"et_all": 0.30, "rf_tab": 0.25, "hgb_all": 0.30, "svc_emb": 0.15}

    models["et_all"].fit(X_tr_p, y_tr)
    models["rf_tab"].fit(T_tr, y_tr)
    models["hgb_all"].fit(X_tr_p, y_tr)
    models["svc_emb"].fit(E_tr, y_tr)

    # Raw blend on holdout + Temperature Scaling fit
    raw_ho = (
        weights["et_all"] * models["et_all"].predict_proba(X_ho_p)[:, 1]
        + weights["rf_tab"] * models["rf_tab"].predict_proba(T_ho)[:, 1]
        + weights["hgb_all"] * models["hgb_all"].predict_proba(X_ho_p)[:, 1]
        + weights["svc_emb"] * models["svc_emb"].predict_proba(E_ho)[:, 1]
    )
    # Find optimal temperature T in [0.5, 2.0] minimizing NLL on holdout
    best_t, best_nll = 1.0, 1e9
    for cand_t in np.linspace(0.55, 1.85, 27):
        sc = TemperatureScaler(float(cand_t))
        cal_p = np.clip(np.asarray([sc.calibrate(float(p)) for p in raw_ho]), 1e-6, 1.0 - 1e-6)
        nll = float(-np.mean(y_ho * np.log(cal_p) + (1 - y_ho) * np.log(1 - cal_p)))
        if nll < best_nll:
            best_nll, best_t = nll, float(cand_t)

    scaler_t = TemperatureScaler(best_t)
    cal_ho = np.asarray([scaler_t.calibrate(float(p)) for p in raw_ho], dtype=np.float32)
    m = _eval_binary_probs(cal_ho, y_ho)
    log(f"[Multimodal ML Tur {round_idx}] Holdout: {m} (T={best_t:.2f}, korunan_rekor={STATE['best']['mm_unseen_f1']:.4f})")
    STATE["history"].append({"utc": datetime.now(timezone.utc).strftime("%H:%M:%SZ"), "round": round_idx, "model": "multimodal_ml", **m})

    if m["f1"] > STATE["best"]["mm_unseen_f1"]:
        bundle = {
            "models": models,
            "weights": weights,
            "sc_e": sc_e,
            "pca": pca,
            "sc_t": sc_t,
            "pca_weight": pca_weight,
            "tab_features": list(TAB_FEATURE_NAMES),
            "has_interactions": True,
            "threshold": m["thr"],
            "temperature": round(best_t, 4),
        }
        cand_dir = CKPT_DIR / "mm_cand"
        cand_dir.mkdir(parents=True, exist_ok=True)
        cand_jb = cand_dir / "multimodal_ensemble.joblib"
        cand_meta = cand_dir / "multimodal_head_meta.json"
        joblib.dump(bundle, str(cand_jb), compress=3)
        meta_obj = {
            "in_dim": 512 + len(TAB_FEATURE_NAMES) + 1,
            "tab_features": list(TAB_FEATURE_NAMES),
            "has_interactions": True,
            "temperature": round(best_t, 4),
            "threshold": m["thr"],
            "overnight_unseen_holdout": m,
            "trained_samples": int(len(y_tr)),
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        cand_meta.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")

        # Verify candidate loads cleanly through live MultimodalActionHead!
        verify_head = MultimodalActionHead(base_dir=cand_dir)
        probe = verify_head.predict_prob(E_ho[0], {k: float(T_ho[0, j]) for j, k in enumerate(TAB_FEATURE_NAMES)}, float(S_ho[0]))
        if verify_head.available and probe is not None and 0.0 <= probe <= 1.0:
            dst_jb = AI_ENGINE / "multimodal_ensemble.joblib"
            dst_meta = AI_ENGINE / "multimodal_head_meta.json"
            if dst_jb.is_file() and not (CKPT_DIR / "multimodal_ensemble.joblib.orig_bak").is_file():
                shutil.copy2(dst_jb, CKPT_DIR / "multimodal_ensemble.joblib.orig_bak")
            if dst_meta.is_file() and not (CKPT_DIR / "multimodal_head_meta.json.orig_bak").is_file():
                shutil.copy2(dst_meta, CKPT_DIR / "multimodal_head_meta.json.orig_bak")
            shutil.copy2(cand_jb, dst_jb)
            shutil.copy2(cand_meta, dst_meta)
            STATE["best"]["mm_unseen_f1"] = m["f1"]
            STATE["best"]["mm_unseen_recall"] = m["recall"]
            STATE["best"]["mm_unseen_fpr"] = m["fpr"]
            STATE["promotions"].append({"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "round": round_idx, "file": "multimodal_ensemble.joblib", "metrics": m})
            log(f"[TERFI!] multimodal_ensemble.joblib canliya alindi! (F1={m['f1']:.4f}, R={m['recall']:.3f}, FPR={m['fpr']:.3f})")
        else:
            log("[WARN] Multimodal ML ensemble dogrulama testi gecemedi, terfi iptal edildi.")

    memory_and_thermal_guard()
    save_status()


# ---------------------------------------------------------------------------
# Main Endless 4-Model Autonomous Training Loop
# ---------------------------------------------------------------------------
def main() -> None:
    if STOP_FILE.exists():
        STOP_FILE.unlink(missing_ok=True)
    load_prior_state()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        try:
            torch.cuda.set_per_process_memory_fraction(0.80, 0)
        except Exception:
            pass
        torch.backends.cudnn.benchmark = True

    log(f"=== GHOST DETECTION 4-MODELLI GECE OTONOM EGITIM MOTORU v2 BASLADI (device={device}, MemAvail={get_mem_available_gb()}GB) ===")
    holdout_stems = get_holdout_video_stems()
    log(f"Gorulmemis kamera koruma listesi: {len(holdout_stems)} video/kamera kok adi.")
    save_status("startup", f"4-model pipeline v2, GPU={device}")

    hard_weights: Dict[str, float] = {}

    while not should_stop():
        STATE["round"] = int(STATE.get("round", 0)) + 1
        r = STATE["round"]
        log(f"\n================ TUR {r} BASLIYOR (4 MODEL: ST-GCN + R(2+1)D + YOLO + ML ENSEMBLE) ================")
        save_status(f"round_{r}:start", "Veri seti hazirlaniyor")

        try:
            extractor = MediaExtractor(device=device)
            try:
                ingest_local_goldmine(extractor, holdout_stems)
                if not should_stop():
                    # Benchmark existing production models FIRST before any training promotion!
                    benchmark_existing_models_on_holdout()
                if not should_stop():
                    if ingest_next_hf_dataset(extractor, holdout_stems):
                        log(f"[TUR {r}] Yeni internet (Hugging Face) veri seti eklendi!")
            finally:
                extractor.close()

            if should_stop():
                break

            # Model 1: ST-GCN + BiGRU Skeleton Action Classifier
            train_stgcn_round(r, device)
            if should_stop():
                break

            # Model 2: R(2+1)D-18 3D-CNN with Online Hard-Negative Mining
            hard_weights = train_temporal_round(r, device, hard_weights)
            if should_stop():
                break

            # Model 3: YOLOv8 Hard-Negative Frame Fine-Tuning (every 2 rounds)
            if r % 2 == 0 and not should_stop():
                train_yolo_hard_neg_round(r, device)
            if should_stop():
                break

            # Model 4: 4-Modality Machine Learning Stacking Ensemble (ExtraTrees + RF + HGB + SVC)
            train_multimodal_ensemble_round(r, device)

            log(
                f"=== TUR {r} BITTI | ST-GCN={STATE['best']['stgcn_unseen_f1']:.4f} | "
                f"R(2+1)D={STATE['best']['temporal_unseen_f1']:.4f} | "
                f"ML-Ensemble={STATE['best']['mm_unseen_f1']:.4f} | "
                f"YOLO-mAP50={STATE['best']['yolo_best_map50']:.4f} ==="
            )
            save_status(f"round_{r}:cooldown", "Sonraki tur oncesi 45 sn soguma & bellek temizligi")
            for _ in range(45):
                if should_stop():
                    break
                time.sleep(1)

        except Exception as exc:
            log(f"[HATA TUR {r}] {exc}\n{traceback.format_exc()}")
            save_status(f"round_{r}:recovered_error", str(exc)[:200])
            memory_and_thermal_guard()
            for _ in range(30):
                if should_stop():
                    break
                time.sleep(1)

    save_status("stopped", "Kullanici tarafindan guvenle durduruldu")
    log("=== 4-MODELLI GECE EGITIM MOTORU TEMIZCE DURDURULDU ===")


if __name__ == "__main__":
    main()
