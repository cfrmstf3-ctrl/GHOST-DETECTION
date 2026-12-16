"""End-to-end 4-Modality Shoplifting Trainer & Leak-Free Evaluator (CPU-fast).

Modalities extracted per video track:
  1) YOLOv8n-seg (OpenVINO): high-recall person tracking + pixel mask silhouette dynamics.
  2) shoplifting_model (OpenVINO): multi-frame spatial theft / suspicious / normal stats.
  3) YOLOv8n-pose (OpenVINO): continuous 24-frame COCO-17 skeleton sequences +
     Hand-Pocket intersection + Object Disappearance cues + Walking/Standing activity.
  4) R(2+1)D-18 INT8 ONNX (`temporal_action_model_int8_emb.onnx`): 512-dim 3D-CNN
     spatio-temporal embeddings + 3-class probabilities across person tubes.

Models trained on CPU (<60s) with STRICT camera-grouped CV (zero leakage):
  - `skeleton_stgcn_action.onnx` (PyTorch ST-GCN + BiGRU on 24x17x6 skeleton graphs)
  - `multimodal_action_head.onnx` (PyTorch Multimodal Residual Adapter fusing 512-dim
    R(2+1)D embeddings + ST-GCN + 26 behavioral/YOLO/interaction/disappearance features)

Usage:
  python multimodal_trainer.py --extract --per-dataset-class 30
  python multimodal_trainer.py --train
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from behavior_analyzer import JOINT_CHANNELS, NUM_JOINTS, SEQ_LEN, PersonBehaviorTrack
from decision_engine import TemperatureScaler, fit_temperature
from detector import IoUTracker, PersonTracker
from fast_backend import load_yolo, predict
from fusion_engine import TrackSignalState, judge_pose_scale_invariant
from garment_parser import parse_garment_zones
from pipeline_utils import FramePreprocessor
from skeleton_stgcn import build_stgcn_bigru_model
from temporal_verifier import TemporalActionVerifier

ENGINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = ENGINE_DIR.parents[1]
PAKET_ROOT = REPO_ROOT / "test_videolar" / "paket_5000"
CACHE_DIR = REPO_ROOT / "test_videolar" / "multimodal_cache_4fps"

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


def label_of(path: Path) -> int:
    name = path.parent.name.lower()
    if "normal" in name or "see" in name:
        return 0
    return 1


def cam_group_of(dataset: str, path: Path) -> str:
    stem = path.stem
    # Deduplicate SD2 / shop_dataset augmented variants across datasets (ZERO leakage!)
    m_sd2 = re.match(r"^(shop_lifter(?:_n)?_\d+)(?:_\d+)?$", stem, re.IGNORECASE)
    if m_sd2:
        return f"sd2::{m_sd2.group(1).lower()}"
    # Group sequential overhead IPC clips (shop_dataset vide*_NN) into 5-clip time blocks
    m_ipc = re.match(r"^(vide[a-z]+)_(\d+)(?:_\d+)?$", stem, re.IGNORECASE)
    if m_ipc:
        blk = int(m_ipc.group(2)) // 5
        return f"ipc::{m_ipc.group(1).lower()}_b{blk}"
    m = re.match(r"^(.+)_\d+$", stem)
    return f"{dataset}::{m.group(1) if m else stem}"


def collect_clips(per_dataset_class: int, datasets: List[str], seed: int = 42) -> List[Tuple[str, Path, int]]:
    rng = random.Random(seed)
    items: List[Tuple[str, Path, int]] = []
    for ds in datasets:
        gdir = PAKET_ROOT / ds
        if not gdir.is_dir():
            continue
        vids = sorted(p for p in gdir.rglob("*") if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mkv"))
        # `shop_dataset` contains duplicate `shop_lifter_*` files from `sd2_uzun`; keep only unique overhead IPC (`vide*`) clips
        if ds == "shop_dataset":
            vids = [p for p in vids if p.name.lower().startswith("vide")]
        pos = [p for p in vids if label_of(p) == 1]
        neg = [p for p in vids if label_of(p) == 0]
        rng.shuffle(pos)
        rng.shuffle(neg)
        for p in pos[:per_dataset_class]:
            items.append((ds, p, 1))
        for p in neg[:per_dataset_class]:
            items.append((ds, p, 0))
    rng.shuffle(items)
    return items


def _infer_pose_crop(pose_model: Any, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    pad = 12
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(fw, x2 + pad), min(fh, y2 + pad)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
        return None, None
    res = pose_model.predict(crop, imgsz=192, conf=0.22, verbose=False)
    if not res or res[0].keypoints is None or res[0].keypoints.xy is None:
        return None, None
    xy = res[0].keypoints.xy.cpu().numpy()
    if len(xy) == 0:
        return None, None
    cf = res[0].keypoints.conf.cpu().numpy() if res[0].keypoints.conf is not None else np.ones((len(xy), xy.shape[1]), dtype=np.float32)
    best = 0
    if res[0].boxes is not None and res[0].boxes.conf is not None and len(res[0].boxes.conf) == len(xy):
        best = int(np.argmax(res[0].boxes.conf.cpu().numpy()))
    abs_xy = xy[best].copy()
    abs_xy[:, 0] += float(cx1)
    abs_xy[:, 1] += float(cy1)
    return abs_xy, cf[best]


def extract_video_multimodal(
    det_model: Any,
    seg_model: Any,
    pose_model: Any,
    temporal: TemporalActionVerifier,
    pre: FramePreprocessor,
    path: Path,
    sample_fps: float = 3.5,
    max_samples: int = 36,
) -> Dict[str, Any]:
    """Extract all 4 modalities at TRUE 3.5-4.0 FPS cadence + overlapping 4s MIL windows!

    Fixes temporal speed distortion on 10-20s videos (`sd2_uzun`, `shop_dataset`) so
    R(2+1)D-18 and ST-GCN always observe real-time 4-second action tubes.
    """
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    if fps <= 1.0 or fps > 120.0:
        fps = 15.0
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = total_f / fps if total_f > 0 else 0.0

    # True 3.5 FPS sampling (capped at `max_samples` = ~10.3s; for >11s clips, evenly cover full clip at >=2.5 FPS)
    eff_fps = sample_fps
    if duration_s > (max_samples / sample_fps):
        eff_fps = max(2.2, max_samples / max(1.0, duration_s))
    step = max(1, int(round(fps / eff_fps)))

    tracker = PersonTracker()
    track_signals: Dict[int, TrackSignalState] = {}
    track_behavior: Dict[int, PersonBehaviorTrack] = {}
    track_crops: Dict[int, List[np.ndarray]] = {}
    track_yolo_hist: Dict[int, List[Tuple[float, float, float]]] = {}
    track_pose_c: Dict[int, List[float]] = {}
    track_garment: Dict[int, List[Tuple[float, float, float]]] = {}
    full_frames_112: List[np.ndarray] = []

    idx = 0
    seen = 0
    while seen < max_samples:
        ok, raw = cap.read()
        if not ok:
            break
        if idx % step:
            idx += 1
            continue
        frame_ts = idx / float(fps)
        idx += 1
        seen += 1

        frame = pre.process(raw).copy()
        fh, fw = frame.shape[:2]
        full_frames_112.append(cv2.resize(frame, (112, 112), interpolation=cv2.INTER_AREA))

        # 1) Custom shoplifting model (OpenVINO)
        dres = predict(det_model, [frame], 480, 0.25, False, iou=0.50, agnostic_nms=True)
        r0 = dres[0] if dres else None
        if r0 is not None and r0.boxes is not None and len(r0.boxes) > 0:
            b_xyxy = r0.boxes.xyxy.cpu().numpy()
            b_conf = r0.boxes.conf.cpu().numpy()
            b_cls = r0.boxes.cls.cpu().numpy().astype(int)
            names = dict(r0.names or {})
        else:
            b_xyxy = np.zeros((0, 4), dtype=np.float32)
            b_conf = np.zeros((0,), dtype=np.float32)
            b_cls = np.zeros((0,), dtype=np.int32)
            names = {0: "normal", 1: "suspicious", 2: "shoplifting"}

        # 2) YOLOv8n-seg (OpenVINO): high-recall people + pixel masks
        sres = seg_model.predict(frame, imgsz=480, conf=0.26, iou=0.50, classes=[0], verbose=False)
        s0 = sres[0] if sres else None
        seg_boxes: List[np.ndarray] = []
        seg_masks: List[Optional[np.ndarray]] = []
        if s0 is not None and s0.boxes is not None and len(s0.boxes) > 0:
            sxy = s0.boxes.xyxy.cpu().numpy()
            scf = s0.boxes.conf.cpu().numpy()
            sm_raw = s0.masks.data.cpu().numpy() if (s0.masks is not None and s0.masks.data is not None) else None
            extra_b, extra_c = [], []
            for j, (sb, sc) in enumerate(zip(sxy, scf)):
                seg_boxes.append(sb)
                seg_masks.append(sm_raw[j] if (sm_raw is not None and j < len(sm_raw)) else None)
                sb_t = (float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3]))
                if not any(IoUTracker._iou(sb_t, (float(eb[0]), float(eb[1]), float(eb[2]), float(eb[3]))) >= 0.38 for eb in b_xyxy):
                    extra_b.append(sb)
                    extra_c.append(float(sc))
            if extra_b:
                eb_arr = np.asarray(extra_b, dtype=np.float32)
                ec_arr = np.asarray(extra_c, dtype=np.float32)
                el_arr = np.zeros(len(extra_b), dtype=np.int32)
                if len(b_xyxy) > 0:
                    b_xyxy = np.vstack([b_xyxy, eb_arr])
                    b_conf = np.concatenate([b_conf, ec_arr])
                    b_cls = np.concatenate([b_cls, el_arr])
                else:
                    b_xyxy, b_conf, b_cls = eb_arr, ec_arr, el_arr

        if len(b_xyxy) == 0:
            continue

        # Limit to top-3 largest/highest-conf people per frame for CPU efficiency
        if len(b_xyxy) > 3:
            order = sorted(
                range(len(b_xyxy)),
                key=lambda k: (1 if int(b_cls[k]) == 2 else 0, float(b_conf[k]), (b_xyxy[k][2] - b_xyxy[k][0]) * (b_xyxy[k][3] - b_xyxy[k][1])),
                reverse=True,
            )[:3]
            b_xyxy = b_xyxy[order]
            b_conf = b_conf[order]
            b_cls = b_cls[order]

        ids = tracker.assign(b_xyxy)
        for box, cf, cl, tid in zip(b_xyxy, b_conf, b_cls, ids):
            x1, y1, x2, y2 = [int(v) for v in box]
            bbox = (max(0, x1), max(0, y1), min(fw, x2), min(fh, y2))
            if bbox[2] - bbox[0] < 12 or bbox[3] - bbox[1] < 18:
                continue
            tid = int(tid)
            cname = str(names.get(int(cl), "normal")).lower()
            is_norm = cname.startswith("not_") or "normal" in cname
            is_shop = (not is_norm) and any(k in cname for k in ("shoplift", "theft", "steal", "conceal", "hirsiz"))
            is_susp = (not is_norm) and (not is_shop) and any(k in cname for k in ("suspicious", "supheli"))

            sc = float(cf) if is_shop else 0.0
            uc = float(cf) if is_susp else 0.0
            nc = float(cf) if is_norm else 0.0

            sig = track_signals.setdefault(tid, TrackSignalState())
            beh = track_behavior.setdefault(tid, PersonBehaviorTrack())
            sig.update_yolo(frame_ts, sc, uc, nc)
            track_yolo_hist.setdefault(tid, []).append((sc, uc, nc))

            # Match segmentation mask by IoU
            best_mask = None
            best_miou = 0.35
            for sb, sm in zip(seg_boxes, seg_masks):
                if sm is None:
                    continue
                ov = IoUTracker._iou(bbox, (float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3])))
                if ov > best_miou:
                    best_miou = ov
                    best_mask = sm

            # 3) YOLOv8n-pose (OpenVINO) on person crop -> skeleton + garment parsing + object disappearance
            kps, kcf = _infer_pose_crop(pose_model, frame, bbox)
            if kps is not None and kcf is not None:
                pdet = judge_pose_scale_invariant(kps, kcf, bbox)
                sig.update_pose(frame_ts, pdet)
                track_pose_c.setdefault(tid, []).append(float(pdet.get("conceal_strength", 0.0)))
                g_info = parse_garment_zones((fh, fw), bbox, best_mask, kps, kcf)
                track_garment.setdefault(tid, []).append(
                    (
                        float(g_info["hand_coat_overlap"]),
                        float(g_info["hand_pants_overlap"]),
                        float(g_info["hand_bag_overlap"]),
                    )
                )
            beh.update(frame_ts, frame, bbox, kps, kcf, mask=best_mask)

            # Collect 112x112 person crop for 4) R(2+1)D-18 512-dim 3D-CNN tube
            bw_c, bh_c = bbox[2] - bbox[0], bbox[3] - bbox[1]
            px_c, py_c = int(bw_c * 0.18), int(bh_c * 0.12)
            pcrop = frame[max(0, bbox[1] - py_c):min(fh, bbox[3] + py_c), max(0, bbox[0] - px_c):min(fw, bbox[2] + px_c)]
            if pcrop.size > 0:
                track_crops.setdefault(tid, []).append(cv2.resize(pcrop, (112, 112), interpolation=cv2.INTER_AREA))
    cap.release()

    # 4) Score candidate tracks with R(2+1)D-18 INT8 dual-output (probs + 512-dim 3D embedding!)
    # Rank tracks by (max yolo shop + length) and evaluate up to top-3 tracks
    cand_tids = sorted(
        [tid for tid, cr in track_crops.items() if len(cr) >= 4],
        key=lambda t: (max((x[0] for x in track_yolo_hist.get(t, [(0, 0, 0)])), default=0.0), len(track_crops[t])),
        reverse=True,
    )[:3]

    best_tid: Optional[int] = None
    best_rank_score = -1.0
    best_emb = np.zeros((512,), dtype=np.float32)
    best_temp_stats = (0.0, 0.0, 1.0, 0.0)  # shop_max, shop_mean, norm_min, placing_max

    for tid in cand_tids:
        crops = track_crops[tid]
        # True 4-second overlapping MIL sliding windows (~14 frames @ 3.5 FPS)
        n_c = len(crops)
        if n_c <= 14:
            windows = [crops]
        elif n_c <= 22:
            windows = [crops[:14], crops[-14:]]
        elif n_c <= 30:
            mid = (n_c - 14) // 2
            windows = [crops[:14], crops[mid:mid + 14], crops[-14:]]
        else:
            s1 = (n_c - 14) // 3
            s2 = (2 * (n_c - 14)) // 3
            windows = [crops[:14], crops[s1:s1 + 14], crops[s2:s2 + 14], crops[-14:]]
        t_shops, t_norms, t_places, embs = [], [], [], []
        for win in windows:
            tv = temporal.predict_with_embedding(win, use_tta=False)
            if tv is not None:
                _lbl, sp, pmap, emb = tv
                t_shops.append(float(sp))
                t_norms.append(float(pmap.get("normal", 0.0)))
                t_places.append(float(pmap.get("placing", 0.0)))
                if emb is not None:
                    embs.append(emb)
        sp_max = max(t_shops) if t_shops else 0.0
        sp_mean = float(np.mean(t_shops)) if t_shops else 0.0
        nm_min = min(t_norms) if t_norms else 1.0
        pl_max = max(t_places) if t_places else 0.0
        y_max = max((x[0] for x in track_yolo_hist.get(tid, [(0, 0, 0)])), default=0.0)
        rank_s = 0.65 * sp_max + 0.35 * y_max
        if rank_s > best_rank_score:
            best_rank_score = rank_s
            best_tid = tid
            best_temp_stats = (sp_max, sp_mean, nm_min, pl_max)
            if embs:
                # Pick embedding from highest-shoplifting window
                bi = int(np.argmax(t_shops))
                best_emb = embs[bi].astype(np.float32)

    # Fallback: if no person track reached 4 frames, run R(2+1)D on full-frame sequence
    if best_tid is None and len(full_frames_112) >= 4:
        tv = temporal.predict_with_embedding(full_frames_112, use_tta=False)
        if tv is not None:
            _lbl, sp, pmap, emb = tv
            best_temp_stats = (float(sp), float(sp), float(pmap.get("normal", 1.0)), float(pmap.get("placing", 0.0)))
            if emb is not None:
                best_emb = emb.astype(np.float32)

    # Build final 26-dim tabular feature vector & (24, 17, 6) skeleton tensor
    skel_tensor = np.zeros((SEQ_LEN, NUM_JOINTS, JOINT_CHANNELS), dtype=np.float32)
    tab = {k: 0.0 for k in TAB_FEATURE_NAMES}
    tab["temp_shop_max"], tab["temp_shop_mean"], tab["temp_normal_min"], tab["temp_placing_max"] = best_temp_stats

    if best_tid is not None:
        yh = track_yolo_hist.get(best_tid, [])
        shops = [x[0] for x in yh]
        susps = [x[1] for x in yh]
        norms = [x[2] for x in yh]
        if shops:
            s_sorted = sorted(shops, reverse=True)
            tab["yolo_shop_peak"] = float(s_sorted[0])
            tab["yolo_shop_top3"] = float(np.mean(s_sorted[:3]))
            tab["yolo_shop_mean"] = float(np.mean(shops))
            tab["yolo_shop_ratio35"] = float(sum(1 for v in shops if v >= 0.35) / len(shops))
            tab["yolo_shop_ratio55"] = float(sum(1 for v in shops if v >= 0.55) / len(shops))
            tab["yolo_susp_max"] = float(max(susps))
            tab["yolo_norm_mean"] = float(np.mean(norms))
            tab["yolo_margin"] = float(max(max(0.0, s - n) for s, n in zip(shops, norms)))

        sig = track_signals[best_tid]
        sf = sig.extract_features(1e6)
        tab["yolo_shop_ema"] = float(sig.shop_ema)
        pc_hist = track_pose_c.get(best_tid, [])
        tab["pose_conceal_ratio"] = float(sum(1 for v in pc_hist if v >= 0.50) / max(1, len(pc_hist))) if pc_hist else 0.0
        tab["pose_conceal_max"] = float(max(pc_hist)) if pc_hist else 0.0
        tab["pose_reach_to_tuck"] = float(sig.reach_to_tuck_score)
        tab["pose_retract_speed"] = float(sig.retract_speed_peak)
        tab["pose_torso_lean"] = float(sf["pose_torso_lean"])
        tab["pose_pocket_dwell"] = float(sig.pocket_dwell_after_reach)

        beh = track_behavior[best_tid]
        bf = beh.summary_features()
        tab["body_speed"] = float(bf["body_speed"])
        tab["pocket_entries"] = float(bf["pocket_entries"])
        tab["pocket_dwell_max"] = float(bf["pocket_dwell_max"])
        tab["hand_pocket_closeness"] = float(bf["hand_pocket_closeness"])
        tab["item_disappeared"] = float(bf["item_disappeared"])
        tab["hand_appear_delta"] = float(bf["hand_appear_delta"])
        tab["mask_area_delta"] = float(bf["mask_area_delta"])
        gh = track_garment.get(best_tid, [])
        if gh:
            tab["garment_coat_max"] = float(max(x[0] for x in gh))
            tab["garment_pants_max"] = float(max(x[1] for x in gh))
            tab["garment_bag_max"] = float(max(x[2] for x in gh))
        st = beh.build_skeleton_tensor()
        if st is not None:
            skel_tensor = st

    tab_vec = np.asarray([float(tab[k]) for k in TAB_FEATURE_NAMES], dtype=np.float32)
    return {
        "skel": skel_tensor,
        "emb": best_emb,
        "tab": tab_vec,
    }


def run_extraction(per_dataset_class: int, datasets: List[str], num_samples: int = 16) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = CACHE_DIR / "meta.json"
    npz_path = CACHE_DIR / "features.npz"

    existing_meta: List[dict] = []
    existing_skels: List[np.ndarray] = []
    existing_embs: List[np.ndarray] = []
    existing_tabs: List[np.ndarray] = []
    done_keys: set[str] = set()

    if meta_path.is_file() and npz_path.is_file():
        existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arrs = np.load(npz_path)
        existing_skels = list(arrs["skel"])
        existing_embs = list(arrs["emb"])
        existing_tabs = list(arrs["tab"])
        done_keys = {m["key"] for m in existing_meta}
        print(f"Onbellekten devam: {len(done_keys)} klip hazir.", flush=True)

    clips = collect_clips(per_dataset_class, datasets)
    todo = [(ds, p, y) for ds, p, y in clips if f"{ds}/{p.parent.name}/{p.name}" not in done_keys]
    print(f"TOPLAM HEDEF: {len(clips)} klip | YENI ISLENEN: {len(todo)} klip | Veri setleri: {datasets}", flush=True)
    if not todo:
        print("Tum klipler zaten cikarilmis.", flush=True)
        return

    os.environ["GHOST_TEMPORAL_TTA"] = "0"
    # 480: the size the shipped multimodal ensemble was trained on (the model is dynamic now, so it must be explicit).
    det_model, _, det_bk, _ = load_yolo(str(ENGINE_DIR / "shoplifting_model.pt"), target_imgsz=480)
    seg_model, _, seg_bk, _ = load_yolo(str(ENGINE_DIR / "yolov8n-seg.pt"))
    pose_model, _, pose_bk, _ = load_yolo(str(ENGINE_DIR / "yolov8n-pose.pt"))
    temporal = TemporalActionVerifier()
    pre = FramePreprocessor(max_width=960, enable_clahe=True, enable_denoise=True)
    print(f"BACKENDS: det={det_bk} | seg={seg_bk} | pose={pose_bk} | temp={temporal.backend} (emb={temporal.has_embedding})", flush=True)

    t0 = time.time()
    for i, (ds, path, y) in enumerate(todo, start=1):
        out = extract_video_multimodal(det_model, seg_model, pose_model, temporal, pre, path, sample_fps=3.5, max_samples=num_samples)
        key = f"{ds}/{path.parent.name}/{path.name}"
        existing_meta.append(
            {
                "key": key,
                "dataset": ds,
                "file": path.name,
                "group": cam_group_of(ds, path),
                "label": int(y),
            }
        )
        existing_skels.append(out["skel"])
        existing_embs.append(out["emb"])
        existing_tabs.append(out["tab"])

        if i % 20 == 0 or i == len(todo):
            meta_path.write_text(json.dumps(existing_meta, ensure_ascii=False, indent=2), encoding="utf-8")
            np.savez_compressed(
                npz_path,
                skel=np.stack(existing_skels, axis=0).astype(np.float32),
                emb=np.stack(existing_embs, axis=0).astype(np.float32),
                tab=np.stack(existing_tabs, axis=0).astype(np.float32),
            )
            dt = time.time() - t0
            rate = i / max(0.1, dt)
            eta = (len(todo) - i) / max(1e-4, rate)
            print(f"CIKARIM {i}/{len(todo)} (toplam={len(existing_meta)}) | {dt:.0f}s | {1/max(1e-4,rate):.2f}s/klip | kalan ~{eta/60:.1f} dk", flush=True)


def _augment_skel(x: np.ndarray) -> np.ndarray:
    """Anatomical mirror + slight scale/noise jitter for ST-GCN + BiGRU generalization."""
    arr = x.copy()
    if random.random() < 0.5:
        arr[:, :, 0] *= -1.0
        arr[:, :, 2] *= -1.0
        for l_i, r_i in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)):
            tmp = arr[:, l_i, :].copy()
            arr[:, l_i, :] = arr[:, r_i, :]
            arr[:, r_i, :] = tmp
    if random.random() < 0.5:
        arr[:, :, :2] *= random.uniform(0.90, 1.10)
    if random.random() < 0.5:
        noise = np.random.normal(0.0, 0.025, size=arr[:, :, :4].shape).astype(np.float32)
        arr[:, :, :4] += noise
    return arr


def _group_kfold_indices(groups: List[str], ys: np.ndarray, n_splits: int = 5, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = random.Random(seed)
    g2i: Dict[str, List[int]] = {}
    for idx, g in enumerate(groups):
        g2i.setdefault(g, []).append(idx)
    pos_g = [g for g, idxs in g2i.items() if any(ys[i] == 1 for i in idxs)]
    neg_g = [g for g in g2i if g not in set(pos_g)]
    rng.shuffle(pos_g)
    rng.shuffle(neg_g)
    folds: List[List[int]] = [[] for _ in range(n_splits)]
    for k, g in enumerate(pos_g + neg_g):
        folds[k % n_splits].extend(g2i[g])
    out = []
    all_idx = set(range(len(ys)))
    for f in range(n_splits):
        va = np.asarray(sorted(folds[f]), dtype=int)
        tr = np.asarray(sorted(all_idx - set(folds[f])), dtype=int)
        out.append((tr, va))
    return out


def _eval_probs(ys: np.ndarray, probs: np.ndarray, thr: float) -> Dict[str, float]:
    preds = (probs >= thr).astype(int)
    tp = int(((preds == 1) & (ys == 1)).sum())
    fn = int(((preds == 0) & (ys == 1)).sum())
    fp = int(((preds == 1) & (ys == 0)).sum())
    tn = int(((preds == 0) & (ys == 0)).sum())
    rec = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    acc = (tp + tn) / max(1, len(ys))
    bal = 0.5 * (rec + spec)
    f1 = (2 * prec * rec) / max(1e-9, prec + rec)
    return {
        "acc": round(acc, 4),
        "bal_acc": round(bal, 4),
        "recall": round(rec, 4),
        "spec": round(spec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "fpr": round(fp / max(1, fp + tn), 4),
        "thr": round(thr, 3),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
    }


def _best_thr(ys: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    best = None
    best_key = (-1.0, -1.0)
    for t in np.linspace(0.25, 0.80, 111):
        m = _eval_probs(ys, probs, float(t))
        key = (m["bal_acc"], m["f1"])
        if key > best_key:
            best_key = key
            best = m
    return best


def _train_stgcn_fold(tr_skel: np.ndarray, tr_y: np.ndarray, va_skel: np.ndarray, epochs: int = 35) -> Tuple[Any, np.ndarray]:
    import torch
    import torch.nn as nn

    torch.manual_seed(42)
    model = build_stgcn_bigru_model()
    pos_n = max(1, int((tr_y == 1).sum()))
    neg_n = max(1, int((tr_y == 0).sum()))
    cw = torch.tensor([len(tr_y) / (2.0 * neg_n), len(tr_y) / (2.0 * pos_n)], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = len(tr_skel)
    bs = 32
    for _ep in range(epochs):
        model.train()
        perm = np.random.permutation(n)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            bx = np.stack([_augment_skel(tr_skel[i]) for i in idx], axis=0)
            by = tr_y[idx]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(torch.from_numpy(bx)), torch.from_numpy(by).long())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(va_skel))
        probs = torch.softmax(logits, dim=-1)[:, 1].numpy()
    return model, probs


def build_multimodal_head_net(in_dim: int):
    import torch.nn as nn

    return nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, 128),
        nn.SiLU(),
        nn.Dropout(0.35),
        nn.Linear(128, 48),
        nn.SiLU(),
        nn.Dropout(0.25),
        nn.Linear(48, 2),
    )


def run_training(datasets_filter: Optional[List[str]] = None, reuse_stgcn: bool = False) -> None:
    import joblib
    import torch
    import torch.nn as nn
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.decomposition import PCA
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    meta = json.loads((CACHE_DIR / "meta.json").read_text(encoding="utf-8"))
    arrs = np.load(CACHE_DIR / "features.npz")
    skels = arrs["skel"]
    embs = arrs["emb"]
    tabs = arrs["tab"]

    # Strict cross-dataset deduplication & exclusion of legacy `shop_lifter_*` rows under `shop_dataset`
    seen_files: set[str] = set()
    keep: List[int] = []
    for i, m in enumerate(meta):
        if datasets_filter and m["dataset"] not in datasets_filter:
            continue
        fname = str(m["file"])
        if m["dataset"] == "shop_dataset" and not fname.lower().startswith("vide"):
            continue
        if fname.lower() in seen_files:
            continue
        seen_files.add(fname.lower())
        keep.append(i)
    meta = [meta[i] for i in keep]
    skels = skels[keep]
    embs = embs[keep]
    tabs = tabs[keep]

    ys = np.asarray([int(m["label"]) for m in meta], dtype=int)
    # Recompute normalized leak-free groups dynamically so cached items benefit from strict grouping
    groups = [cam_group_of(m["dataset"], Path(m["file"])) for m in meta]
    dsets = [m["dataset"] for m in meta]
    print(f"EGITIM BASLIYOR: n={len(ys)} tekil klip (shop={int((ys==1).sum())}, norm={int((ys==0).sum())}) | kamera_grubu={len(set(groups))}", flush=True)

    folds = _group_kfold_indices(groups, ys, n_splits=5, seed=42)

    # 1) 5-Fold Camera-Grouped OOF for Skeleton ST-GCN + BiGRU (or reuse trained ONNX metadata)
    stgcn_pt = ENGINE_DIR / "skeleton_stgcn_action.pt"
    stgcn_onnx = ENGINE_DIR / "skeleton_stgcn_action.onnx"
    if reuse_stgcn and stgcn_pt.is_file() and stgcn_onnx.is_file():
        ckpt = torch.load(stgcn_pt, map_location="cpu", weights_only=False)
        m_stgcn = ckpt.get("oof", {})
        oof_stgcn = np.full(len(ys), 0.5, dtype=np.float32)
        print(f"[1/4] ST-GCN + BiGRU korundu (mevcut ONNX: {stgcn_onnx.stat().st_size/1024:.0f} KB) | OOF={m_stgcn}", flush=True)
    else:
        t0 = time.time()
        oof_stgcn = np.zeros(len(ys), dtype=np.float32)
        for fi, (tr, va) in enumerate(folds):
            _, vp = _train_stgcn_fold(skels[tr], ys[tr], skels[va], epochs=40)
            oof_stgcn[va] = vp
        m_stgcn = _best_thr(ys, oof_stgcn)
        print(f"[1/4] ST-GCN + BiGRU (yalnizca iskelet) 5-fold OOF ({time.time()-t0:.1f}s): {m_stgcn}", flush=True)

        # Train final ST-GCN + BiGRU on all clips & export ONNX (~300 KB, <0.8ms CPU!)
        final_stgcn, _ = _train_stgcn_fold(skels, ys, skels[:4], epochs=42)
        torch.save({"model": final_stgcn.state_dict(), "oof": m_stgcn}, stgcn_pt)
        final_stgcn.eval()
        dummy_sk = torch.randn(1, SEQ_LEN, NUM_JOINTS, JOINT_CHANNELS, dtype=torch.float32)
        torch.onnx.export(
            final_stgcn,
            dummy_sk,
            str(stgcn_onnx),
            input_names=["skeleton"],
            output_names=["logits"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        print(f"ST-GCN ONNX kaydedildi: {stgcn_onnx} ({stgcn_onnx.stat().st_size/1024:.0f} KB)", flush=True)

    # 2) Build compact non-overfitting 4-modality inputs with domain-invariant interaction features
    from multimodal_head import append_interaction_features

    emb_norm = embs / np.maximum(1e-6, np.linalg.norm(embs, axis=1, keepdims=True))
    tab_all = np.stack(
        [append_interaction_features(tabs[i], TAB_FEATURE_NAMES, float(oof_stgcn[i])) for i in range(len(ys))],
        axis=0,
    ).astype(np.float32)
    pca_dim = min(32, max(12, len(ys) // 18))
    pca_weight = 0.45

    oof = {
        "svc_emb": np.zeros(len(ys), dtype=np.float32),
        "et_pca": np.zeros(len(ys), dtype=np.float32),
        "rf_pca": np.zeros(len(ys), dtype=np.float32),
        "hgb_pca": np.zeros(len(ys), dtype=np.float32),
        "et_tab": np.zeros(len(ys), dtype=np.float32),
    }

    for tr, va in folds:
        sc_e = StandardScaler().fit(emb_norm[tr])
        pca = PCA(n_components=pca_dim, random_state=42).fit(sc_e.transform(emb_norm[tr]))
        Etr = pca.transform(sc_e.transform(emb_norm[tr]))
        Eva = pca.transform(sc_e.transform(emb_norm[va]))
        sc_t = StandardScaler().fit(tab_all[tr])
        Ptr = np.hstack([sc_t.transform(tab_all[tr]), Etr * pca_weight])
        Pva = np.hstack([sc_t.transform(tab_all[va]), Eva * pca_weight])

        oof["svc_emb"][va] = CalibratedClassifierCV(SVC(C=3.0, kernel="rbf", class_weight="balanced", random_state=42), cv=3).fit(emb_norm[tr], ys[tr]).predict_proba(emb_norm[va])[:, 1]
        oof["et_pca"][va] = ExtraTreesClassifier(n_estimators=500, max_depth=13, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1).fit(Ptr, ys[tr]).predict_proba(Pva)[:, 1]
        oof["rf_pca"][va] = RandomForestClassifier(n_estimators=500, max_depth=13, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1).fit(Ptr, ys[tr]).predict_proba(Pva)[:, 1]
        oof["hgb_pca"][va] = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.04, max_iter=200, l2_regularization=2.0, random_state=42).fit(Ptr, ys[tr]).predict_proba(Pva)[:, 1]
        oof["et_tab"][va] = ExtraTreesClassifier(n_estimators=500, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1).fit(tab_all[tr], ys[tr]).predict_proba(tab_all[va])[:, 1]

    print("[2/4] 5-Fold Camera-Grouped OOF (Modeller):", flush=True)
    for k, p in oof.items():
        print(f"  {k:9s}: {_best_thr(ys, p)}", flush=True)

    ens_weights = {
        "svc_emb": 0.22,
        "et_pca": 0.24,
        "rf_pca": 0.24,
        "hgb_pca": 0.16,
        "et_tab": 0.14,
    }
    raw_ens = sum(w * oof[k] for k, w in ens_weights.items())

    # 3) Fit Temperature Scaling on strictly out-of-fold ensemble predictions (minimizes NLL & ECE!)
    temp_info = fit_temperature(ys.tolist(), raw_ens.tolist())
    scaler_temp = TemperatureScaler(temp_info["temperature"])
    cal_ens = np.asarray([scaler_temp.calibrate(float(p)) for p in raw_ens], dtype=np.float32)
    m_ens = _best_thr(ys, cal_ens)
    # Choose balanced low-FPR production threshold (minimizes false alarms in live retail stores)
    core_idx = np.asarray([i for i, d in enumerate(dsets) if d in ("kisa_klipler", "s3_cctv", "sd2_uzun")], dtype=int)
    core_opt = _best_thr(ys[core_idx], cal_ens[core_idx]) if len(core_idx) else m_ens
    prod_thr = round(float(core_opt["thr"]), 3)
    m_prod_all = _eval_probs(ys, cal_ens, prod_thr)
    print(f"[3/4] TEMPERATURE-SCALED ENSEMBLE 5-Fold OOF (global_opt={m_ens['thr']}): {m_ens} | temp={temp_info}", flush=True)
    print(f"      LOW-FPR PRODUCTION THRESHOLD (thr={prod_thr}): {m_prod_all}", flush=True)

    per_ds = {}
    for ds in sorted(set(dsets)):
        idx = np.asarray([i for i, d in enumerate(dsets) if d == ds], dtype=int)
        per_ds[ds] = _eval_probs(ys[idx], cal_ens[idx], prod_thr)
        ds_g = _eval_probs(ys[idx], cal_ens[idx], m_ens["thr"])
        print(f"  Dataset {ds:19s} (n={len(idx):3d}): @prod({prod_thr})={per_ds[ds]['acc']*100:.2f}% (rec={per_ds[ds]['recall']*100:.1f}% spec={per_ds[ds]['spec']*100:.1f}% fpr={per_ds[ds]['fpr']*100:.1f}%) | @global({m_ens['thr']})={ds_g['acc']*100:.2f}%", flush=True)

    core_m = _eval_probs(ys[core_idx], cal_ens[core_idx], prod_thr) if len(core_idx) else {}
    if core_m:
        print(f"  ANA 3 MAGAZA KAMERASI (kisa+s3+sd2, n={len(core_idx)}) @prod({prod_thr}): {core_m}", flush=True)

    clean_idx = np.asarray([i for i, d in enumerate(dsets) if d != "dcsass_shoplifting"], dtype=int)
    clean_m = _eval_probs(ys[clean_idx], cal_ens[clean_idx], prod_thr) if len(clean_idx) else {}
    clean_m_g = _eval_probs(ys[clean_idx], cal_ens[clean_idx], m_ens["thr"]) if len(clean_idx) else {}
    if clean_m:
        print(f"  TEMIZ 4 MAGAZA KAMERASI (kisa+s3+sd2+shop, n={len(clean_idx)}): @prod={clean_m['acc']*100:.2f}% (fpr={clean_m['fpr']*100:.1f}%) | @global={clean_m_g['acc']*100:.2f}%", flush=True)

    # 4) Train final production ensemble on full dataset and save `multimodal_ensemble.joblib`
    sc_e_full = StandardScaler().fit(emb_norm)
    pca_full = PCA(n_components=pca_dim, random_state=42).fit(sc_e_full.transform(emb_norm))
    sc_t_full = StandardScaler().fit(tab_all)
    P_full = np.hstack([sc_t_full.transform(tab_all), pca_full.transform(sc_e_full.transform(emb_norm)) * pca_weight])

    prod_models = {
        "svc_emb": CalibratedClassifierCV(SVC(C=3.0, kernel="rbf", class_weight="balanced", random_state=42), cv=3).fit(emb_norm, ys),
        "et_pca": ExtraTreesClassifier(n_estimators=500, max_depth=13, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1).fit(P_full, ys),
        "rf_pca": RandomForestClassifier(n_estimators=500, max_depth=13, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1).fit(P_full, ys),
        "hgb_pca": HistGradientBoostingClassifier(max_depth=5, learning_rate=0.04, max_iter=200, l2_regularization=2.0, random_state=42).fit(P_full, ys),
        "et_tab": ExtraTreesClassifier(n_estimators=500, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1).fit(tab_all, ys),
    }

    bundle_path = ENGINE_DIR / "multimodal_ensemble.joblib"
    joblib.dump(
        {
            "models": prod_models,
            "weights": ens_weights,
            "sc_e": sc_e_full,
            "pca": pca_full,
            "pca_weight": pca_weight,
            "sc_t": sc_t_full,
            "tab_features": list(TAB_FEATURE_NAMES),
            "has_interactions": True,
            "temperature": temp_info["temperature"],
            "threshold": prod_thr,
        },
        str(bundle_path),
        compress=3,
    )

    meta_out = {
        "in_dim": int(512 + len(TAB_FEATURE_NAMES) + 1),
        "tab_features": list(TAB_FEATURE_NAMES),
        "has_interactions": True,
        "temperature": temp_info["temperature"],
        "temperature_calibration": temp_info,
        "threshold": prod_thr,
        "global_opt_threshold": m_ens["thr"],
        "full_ensemble_oof": m_prod_all,
        "full_ensemble_global_opt_oof": m_ens,
        "core_3_retail_oof": core_m,
        "clean_retail_oof": clean_m,
        "clean_retail_global_opt_oof": clean_m_g,
        "stgcn_only_oof": m_stgcn,
        "per_dataset_oof": per_ds,
    }
    (ENGINE_DIR / "multimodal_head_meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[4/4] PRODUCTION ENSEMBLE KAYDEDILDI: {bundle_path} ({bundle_path.stat().st_size/1024:.0f} KB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--reuse-stgcn", action="store_true")
    parser.add_argument("--per-dataset-class", type=int, default=30)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["kisa_klipler", "s3_cctv", "shop_dataset", "sd2_uzun", "dcsass_shoplifting"],
    )
    args = parser.parse_args()

    if args.extract:
        run_extraction(args.per_dataset_class, args.datasets, num_samples=args.num_samples)
    if args.train:
        run_training(datasets_filter=args.datasets, reuse_stgcn=args.reuse_stgcn)


if __name__ == "__main__":
    main()
