"""Model Loading, Crop/Multimodal Verification, SAHI Zoom & Pose Geometry Mixin.

Extracted from `detector.py` to keep `ShopliftingDetector` lean and maintainable.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from body_intake_rule import INSERT_RECHECK_SEC, PHONE_MIN_CONF, expand_box_2x, phone_in_use
from detector_models import (
    COCO_CELL_PHONE,
    CONCEAL_FRAMES_TO_ALERT,
    KP_L_ELBOW,
    KP_L_HIP,
    KP_L_SHOULDER,
    KP_L_WRIST,
    KP_NOSE,
    KP_R_ELBOW,
    KP_R_HIP,
    KP_R_SHOULDER,
    KP_R_WRIST,
    PersonTrackState,
)
from fusion_engine import judge_pose_scale_invariant
from garment_parser import COCO_BAG_CLASSES, COCO_RETAIL_ITEMS, parse_garment_zones

CROP_LOOKS_MS = 250.0  # what the looks of the crop model may cost in one picture


class DetectorInferenceMixin:
    """Native OpenVINO/ONNX model loaders, auxiliary verifiers, zoomers, and pose geometry."""

    def _load_aux_brains(self) -> None:
        """Load candidate-triggered 2nd-stage AI models (R(2+1)D-18 INT8 + Multimodal Ensemble + optional ST-GCN).

        Skipped in 'eco' (old-PC) profile so dual-core machines keep minimal RAM/CPU footprint.
        In 'balanced'/'pro', these run ONLY on suspicious/distant candidate tracks (never on idle walkers).
        """
        if self._profile_key == "eco":
            self.temporal_verifier = None
            self.multimodal_head = type("_NoopMM", (), {"available": False, "backend": "eco-disabled", "threshold": 0.63, "predict_prob": lambda *a, **k: None})()
            self.skeleton_clf = type("_NoopStgcn", (), {"available": False, "predict_prob": lambda *a, **k: None})()
            return

        if self.temporal_verifier is None or not getattr(self.temporal_verifier, "available", False):
            try:
                from temporal_verifier import TemporalActionVerifier
                tv = TemporalActionVerifier()
                if tv.available:
                    # Single-view in balanced (~25ms candidate-only), 2-view flip TTA in pro
                    tv.use_tta = (self._profile_key == "pro")
                    self.temporal_verifier = tv
                    self._logger.info("Zamansal eylem modeli yuklendi: %s (emb=%s, tta=%s)", tv.backend, tv.has_embedding, tv.use_tta)
            except Exception as exc:
                self._logger.warning("Zamansal model yuklenemedi: %s", exc)
        else:
            self.temporal_verifier.use_tta = (self._profile_key == "pro")

        if not getattr(self.multimodal_head, "available", False):
            try:
                from multimodal_head import MultimodalActionHead
                mh = MultimodalActionHead()
                if mh.available:
                    self.multimodal_head = mh
                    self._logger.info("Multimodal ensemble yuklendi: %s (thr=%.2f)", mh.backend, mh.threshold)
            except Exception as exc:
                self._logger.warning("Multimodal ensemble yuklenemedi: %s", exc)

        if not getattr(self.skeleton_clf, "available", False):
            try:
                from skeleton_stgcn import SkeletonActionClassifier
                clf = SkeletonActionClassifier()
                if clf.available:
                    self.skeleton_clf = clf
                    self._logger.info("ST-GCN + BiGRU iskelet eylem modeli yuklendi (%s).", clf.backend)
            except Exception as exc:
                self._logger.warning("ST-GCN iskelet modeli yuklenemedi: %s", exc)

    def _load_aux_once(self) -> None:
        if self._aux_loaded_once:
            return
        with self._aux_lock:
            if not self._aux_loaded_once:
                self._load_aux_brains()
                self._sync_aux_stats()
                self._aux_loaded_once = True

    def _closer_look_ready(self) -> bool:
        """False while the models for a closer look at a person are loading; that starts with the first live picture.

        It takes a few seconds, more next to a game or right after the installation. The live analysis must not stand
        still for that long: it goes on following people and leaves out the closer look until the models are there. Every
        other caller waits for them.
        """
        if threading.current_thread() is not self._analysis_thread:
            return True
        if self._closer_look_loader is None:
            self._closer_look_loader = threading.Thread(target=self._load_closer_look, daemon=True, name="ghost-loader")
            self._closer_look_loader.start()
        return not self._closer_look_loader.is_alive()

    def _load_closer_look(self) -> None:
        blank, box = np.zeros((480, 480, 3), dtype=np.uint8), (120, 60, 360, 420)
        self._run_shop_crop_check(blank, box)
        self._run_candidate_crop_check(blank, (240, 300), box)
        if self._profile_key != "eco":
            self._load_aux_once()  # otherwise the first alarm would have to wait for the video models to load

    def _sync_aux_stats(self) -> None:
        t_avail = bool(self.temporal_verifier is not None and getattr(self.temporal_verifier, "available", False))
        m_avail = bool(getattr(self.multimodal_head, "available", False))
        s_avail = bool(getattr(self.skeleton_clf, "available", False))
        self.stats["temporal_loaded"] = t_avail
        self.stats["temporal_backend"] = str(getattr(self.temporal_verifier, "backend", "eco-disabled" if self._profile_key == "eco" else "none")) if t_avail else ("eco-disabled" if self._profile_key == "eco" else "none")
        self.stats["multimodal_loaded"] = m_avail
        self.stats["multimodal_backend"] = str(getattr(self.multimodal_head, "backend", "disabled")) if m_avail else ("eco-disabled" if self._profile_key == "eco" else "none")
        self.stats["stgcn_loaded"] = True  # Always active via SkeletonGraphTemporalScorer (+ ONNX ST-GCN when present)
        self.stats["stgcn_backend"] = "onnx+graph" if s_avail else "graph-kinematics"
        self.stats["calibration"] = self.calibrator.summary()

    def _verify_candidate_multimodal(
        self,
        state: PersonTrackState,
        bf: Dict[str, Any],
        now: float,
        s_score: float = 0.0,
        n_score: float = 0.0,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Run candidate-triggered 2nd-stage Temporal R(2+1)D-18 INT8 + Multimodal Ensemble verification."""
        out: Dict[str, Any] = {
            "ran": False,
            "t_label": state.last_temporal_label,
            "t_shop": float(state.last_temporal_prob),
            "t_place": float(max(list(state.temp_place_hist)[-2:])) if state.temp_place_hist else 0.0,
            "t_norm": float(min(state.temp_norm_hist)) if state.temp_norm_hist else 1.0,
            "mm_prob": None,
            "mm_thr": float(getattr(self.multimodal_head, "threshold", 0.63)),
            "veto_placing": False,
        }
        if self._profile_key == "eco":
            return out
        self._load_aux_once()
        if self.temporal_verifier is None or not getattr(self.temporal_verifier, "available", False):
            return out
        if len(state.crop_tube) < 6:
            return out

        min_interval = 0.65 if self._profile_key == "pro" else 0.95
        if not force and state.last_temporal_ts > 0.0 and (now - state.last_temporal_ts) < min_interval:
            # Return cached recent verdict without re-running ONNX
            out["mm_prob"] = state.last_multimodal_prob if state.last_multimodal_prob > 0.0 else None
            out["veto_placing"] = bool(out["t_place"] >= 0.62 and out["t_shop"] < 0.28)
            return out

        state.last_temporal_ts = now
        newest_ts = max(now, state.insertion.last_frame_ts)  # on the worker thread the tube has grown since `now`
        second = None
        if state.second_model_next and state.main_temporal_prob is not None:
            second = self.temporal_verifier.predict_second(list(state.crop_tube))
        state.second_model_next = second is None and bool(getattr(self.temporal_verifier, "has_second", False))
        if second is not None:
            # The ensemble below was trained on the main model: its histories and embedding stay main-model only.
            state.second_temporal_prob = second
            t_label = state.last_temporal_label
            t_norm = float(state.temp_norm_hist[-1])
            t_place = float(state.temp_place_hist[-1])
        else:
            res = self.temporal_verifier.predict_with_embedding(list(state.crop_tube))
            if res is None:
                return out
            t_label, main_shop, t_map, emb_512 = res
            t_norm = float(t_map.get("normal", 1.0 - main_shop))
            t_place = float(t_map.get("placing", 0.0))
            state.last_temporal_label = str(t_label)
            state.main_temporal_prob = float(main_shop)
            state.temp_shop_hist.append(float(main_shop))
            state.temp_norm_hist.append(t_norm)
            state.temp_place_hist.append(t_place)
            if emb_512 is not None:
                state.last_emb_512 = emb_512
        t_shop = float(state.main_temporal_prob)
        if state.second_temporal_prob is not None:
            share = float(getattr(self.temporal_verifier, "second_share", 0.5))
            t_shop = (1.0 - share) * t_shop + share * state.second_temporal_prob
        state.last_temporal_prob = t_shop

        # Always compute ultra-fast (<0.35 ms) skeleton temporal graph score; blend ONNX ST-GCN if present
        seq = state.behavior.build_skeleton_tensor()
        sg_res = self.skeleton_graph.analyze_sequence(seq)
        stgcn_p = float(sg_res["prob"])
        if getattr(self.skeleton_clf, "available", False):
            sp = self.skeleton_clf.predict_prob(seq, use_flip_tta=(self._profile_key == "pro"))
            if sp is not None:
                stgcn_p = 0.55 * float(sp) + 0.45 * stgcn_p

        # Build exact 29 tabular features for Temperature-Scaled Multimodal Ensemble
        shops_h = list(state.yolo_shop_hist) or [float(s_score)]
        norms_h = list(state.yolo_norm_hist) or [float(n_score)]
        susps_h = list(state.yolo_susp_hist) or [0.0]
        pc_h = list(state.pose_conceal_hist) or [0.0]
        s_sorted = sorted(shops_h, reverse=True)
        tab_feats = {
            "yolo_shop_peak": float(s_sorted[0]),
            "yolo_shop_top3": float(np.mean(s_sorted[:3])),
            "yolo_shop_ema": float(state.signals.shop_ema),
            "yolo_shop_mean": float(np.mean(shops_h)),
            "yolo_shop_ratio35": float(np.mean([1.0 if v >= 0.35 else 0.0 for v in shops_h])),
            "yolo_shop_ratio55": float(np.mean([1.0 if v >= 0.55 else 0.0 for v in shops_h])),
            "yolo_susp_max": float(max(susps_h)),
            "yolo_norm_mean": float(np.mean(norms_h)),
            "yolo_margin": float(s_sorted[0] - np.mean(norms_h)),
            "pose_conceal_ratio": float(np.mean([1.0 if v >= 0.5 else 0.0 for v in pc_h])),
            "pose_conceal_max": float(max(pc_h)),
            "pose_reach_to_tuck": float(state.signals.reach_to_tuck_score),
            "pose_retract_speed": float(state.signals.retract_speed_peak),
            "pose_torso_lean": 0.0,
            "pose_pocket_dwell": float(state.signals.pocket_dwell_after_reach),
            "body_speed": float(bf.get("body_speed", 0.0)),
            "pocket_entries": float(bf.get("pocket_entries", 0.0)),
            "pocket_dwell_max": float(bf.get("pocket_dwell_max", 0.0)),
            "hand_pocket_closeness": float(bf.get("hand_pocket_closeness", 0.0)),
            "item_disappeared": float(bf.get("item_disappeared", 0.0)),
            "hand_appear_delta": float(bf.get("hand_appear_delta", 0.0)),
            "mask_area_delta": float(bf.get("mask_area_delta", 0.0)),
            "garment_coat_max": float(state.garment_coat_max),
            "garment_pants_max": float(state.garment_pants_max),
            "garment_bag_max": float(state.garment_bag_max),
            "temp_shop_max": float(max(state.temp_shop_hist)),
            "temp_shop_mean": float(np.mean(state.temp_shop_hist)),
            "temp_normal_min": float(min(state.temp_norm_hist)),
            "temp_placing_max": float(max(state.temp_place_hist)),
        }

        mm_prob = None
        if getattr(self.multimodal_head, "available", False) and state.last_emb_512 is not None:
            mm_prob = self.multimodal_head.predict_prob(state.last_emb_512, tab_feats, stgcn_p)
            if mm_prob is not None:
                state.last_multimodal_prob = float(mm_prob)
        state.insertion.answered(newest_ts)

        # Sensitivity-adjusted + store-local calibrated multimodal threshold
        base_thr = float(getattr(self.multimodal_head, "threshold", 0.63))
        if self.config.sensitivity <= 0.55:
            eff_thr = min(0.85, base_thr + 0.08)
        elif self.config.sensitivity >= 0.75:
            eff_thr = max(0.45, base_thr - 0.08)
        else:
            eff_thr = base_thr
        eff_thr = max(0.42, min(0.88, eff_thr + self.calibrator.get_threshold_offset(self._active_camera_name)))

        out.update({
            "ran": True,
            "t_label": str(t_label),
            "t_shop": float(t_shop),
            "t_place": t_place,
            "t_norm": t_norm,
            "mm_prob": mm_prob,
            "mm_thr": eff_thr,
            "skel_prob": stgcn_p,
            "veto_placing": bool(t_place >= 0.62 and t_shop < 0.28),
        })
        return out

    def _refine_distant_person_pose_batch(
        self,
        raw_frame: np.ndarray,
        work_shape: Tuple[int, int],
        bboxes: Sequence[Tuple[int, int, int, int]],
    ) -> List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]]:
        """Batched Auto Full-Res Person-Zoom: runs ONE OpenVINO THROUGHPUT batch for all distant shoppers."""
        out: List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = [(None, None) for _ in bboxes]
        if self.model is None or raw_frame is None or raw_frame.size == 0 or not bboxes:
            return out
        fh_w, fw_w = work_shape
        rh, rw = raw_frame.shape[:2]
        if fw_w <= 1 or fh_w <= 1 or rw <= 16 or rh <= 16:
            return out

        sx = rw / float(fw_w)
        sy = rh / float(fh_w)
        crops: List[np.ndarray] = []
        metas: List[Tuple[int, float, int, int, float, float]] = []
        for idx, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox
            bw, bh = max(8.0, float(x2 - x1)), max(8.0, float(y2 - y1))
            pad_x, pad_y = bw * 0.35, bh * 0.25
            rx1 = max(0, int((x1 - pad_x) * sx))
            ry1 = max(0, int((y1 - pad_y) * sy))
            rx2 = min(rw, int((x2 + pad_x) * sx))
            ry2 = min(rh, int((y2 + pad_y) * sy))
            crop = raw_frame[ry1:ry2, rx1:rx2]
            if crop.size == 0 or crop.shape[0] < 32 or crop.shape[1] < 24:
                continue
            up_scale = 1.0
            pose_crop = crop
            if crop.shape[0] < 160 or crop.shape[1] < 120:
                up_scale = 2.0
                up = cv2.resize(
                    crop,
                    (int(crop.shape[1] * 2), int(crop.shape[0] * 2)),
                    interpolation=cv2.INTER_CUBIC,
                )
                blur = cv2.GaussianBlur(up, (0, 0), 0.9)
                pose_crop = cv2.addWeighted(up, 1.25, blur, -0.25, 0)
            crops.append(pose_crop)
            metas.append((idx, up_scale, rx1, ry1, pose_crop.shape[1] * 0.5, pose_crop.shape[0] * 0.5))

        if not crops:
            return out
        try:
            from fast_backend import predict

            results = predict(self.model, crops, min(320, self.config.imgsz), 0.18, self._infer_half, iou=0.50, agnostic_nms=True)
            for res_i, (orig_idx, up_scale, rx1, ry1, ccx, ccy) in zip(results or [], metas):
                if res_i is None or res_i.keypoints is None or res_i.keypoints.xy is None or len(res_i.keypoints.xy) == 0:
                    continue
                kps_all = res_i.keypoints.xy.cpu().numpy()
                kcf_all = res_i.keypoints.conf.cpu().numpy() if res_i.keypoints.conf is not None else np.ones(kps_all.shape[:2], dtype=np.float32)
                best_idx = 0
                if res_i.boxes is not None and len(res_i.boxes) > 1:
                    bxy = res_i.boxes.xyxy.cpu().numpy()
                    best_idx = int(np.argmin([((b[0] + b[2]) * 0.5 - ccx) ** 2 + ((b[1] + b[3]) * 0.5 - ccy) ** 2 for b in bxy]))
                kps_c = kps_all[best_idx].copy()
                kcf_c = kcf_all[best_idx].copy()
                kps_c[:, 0] = (kps_c[:, 0] / up_scale + rx1) / sx
                kps_c[:, 1] = (kps_c[:, 1] / up_scale + ry1) / sy
                out[orig_idx] = (kps_c, kcf_c)
        except Exception:
            pass
        return out

    def _refine_distant_person_pose(
        self,
        raw_frame: np.ndarray,
        work_shape: Tuple[int, int],
        bbox: Tuple[int, int, int, int],
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Auto Full-Res Person-Zoom: crop small/distant person directly
        from original 1080p/720p raw_frame, run OpenVINO pose at crisp detail, map keypoints back."""
        return self._refine_distant_person_pose_batch(raw_frame, work_shape, [bbox])[0]


    def _load_models_async(self) -> None:
        if self._model_loading:
            return
        self._model_loading = True
        try:
            # The pictures are small: splitting them up over all cores made drawing slower and kept a whole core waiting.
            cv2.setNumThreads(1)
            from fast_backend import load_yolo, predict, resolve_weights

            # Single live network at imgsz=320 (OpenVINO LATENCY, single stream, threads = cores - 1).
            # Heavy aux models (seg, obj, temporal, ST-GCN, multimodal) are NOT loaded at startup.
            target_sz = int(self.config.imgsz or 320)
            chosen_path = self.config.model_path
            _, chk_bk, _ = resolve_weights(chosen_path, target_imgsz=target_sz)
            if chk_bk == "missing":
                for fb in ("yolo26n-pose.pt", "yolov8n-pose.pt", "shoplifting_model.pt"):
                    _, fb_bk, _ = resolve_weights(fb, target_imgsz=target_sz)
                    if fb_bk != "missing":
                        chosen_path = fb
                        break

            self._logger.info("Tek ag modeli yukleniyor: %s (imgsz=%d)", chosen_path, target_sz)
            self.model, loaded, backend, half = load_yolo(chosen_path, target_imgsz=target_sz)
            if getattr(self.model, "task", "") == "pose":
                self.config.mode = "pose"
            self._infer_half = backend == "pytorch" and half
            self._loaded_model_path = self.config.model_path
            dummy = np.zeros((target_sz, target_sz, 3), dtype=np.uint8)
            t_w = time.perf_counter()
            predict(self.model, [dummy], target_sz, 0.35, self._infer_half)
            warm_ms = (time.perf_counter() - t_w) * 1000.0
            self.stats["model_loaded"] = True
            self.stats["model_name"] = Path(loaded).name
            self.stats["infer_backend"] = f"{backend}-320"
            self.stats["error"] = None
            self.obj_model = None
            self.seg_model = None
            self.pose_model = self.model if getattr(self.model, "task", "") == "pose" else None
            self._logger.info("Tek ag hazir: %s (backend=%s, task=%s, isinma=%.1f ms)", Path(loaded).name, backend, getattr(self.model, "task", "detect"), warm_ms)
        except Exception as exc:
            err_msg = f"Model yukleme hatasi: {exc}"
            self.stats["error"] = err_msg
            self._logger.error("%s", err_msg)
        finally:
            self._model_loading = False

    def _run_candidate_crop_check(
        self,
        frame: np.ndarray,
        wrist_xy: Optional[Tuple[int, int]],
        bbox: Tuple[int, int, int, int],
        pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Run the object model on a candidate's lower-body context, including the hand trajectory.

        `pose`: keypoints in pixels of `frame` and their scores; "phone" means one this person is using right now."""
        t0 = time.perf_counter()
        if wrist_xy is None or not self._closer_look_ready():
            return {"phone": False, "bag_box": None, "item_found": False, "item_box": None, "ms": 0.0}
        with self._candidate_obj_lock:
            if self._candidate_obj_model is None:
                try:
                    from fast_backend import load_yolo

                    self._candidate_obj_model, _, bk, _ = load_yolo(self.config.object_model_path, target_imgsz=256)
                    self._logger.info("Aday 2. ag (256px) ilk kez yuklendi: %s", bk)
                except Exception as exc:
                    self._logger.warning("Aday 2. ag yuklenemedi: %s", exc)
                    self._candidate_obj_model = False
        if not self._candidate_obj_model:
            return {"phone": False, "bag_box": None, "item_found": False, "item_box": None, "ms": 0.0}

        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in bbox)
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        wx, wy = int(wrist_xy[0]), int(wrist_xy[1])
        # The old 160px wrist-only crop missed bags worn at the hip or beside the body.
        cx = int(round(0.5 * ((x1 + x2) * 0.5 + wx)))
        cy = int(round(0.5 * (y1 + 0.62 * bh + wy)))
        side = int(np.clip(max(256, 0.78 * bh, 1.35 * bw), 256, 448))
        cx1, cy1 = max(0, cx - side // 2), max(0, cy - side // 2)
        cx2, cy2 = min(fw, cx1 + side), min(fh, cy1 + side)
        cx1, cy1 = max(0, cx2 - side), max(0, cy2 - side)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
            return {"phone": False, "bag_box": None, "item_found": False, "item_box": None, "ms": 0.0}

        phone_found = False
        bag_box: Optional[Tuple[int, int, int, int]] = None
        item_box: Optional[Tuple[int, int, int, int]] = None
        best_item_conf = 0.0
        # Per-frame candidate cache: reuse identical yolo26n detections when a second check (bag/item/insertion)
        # probes the same shopper on the same frame and the wrist lies inside the already-inferred crop!
        cand_cache = getattr(self, "_frame_cand_cache", None)
        cache_entry = None
        if isinstance(cand_cache, dict):
            prev = cand_cache.get((id(frame), x1, y1, x2, y2))
            if prev is not None:
                p_cx1, p_cy1, p_cx2, p_cy2, p_oxy, p_ocf, p_ocl = prev
                if (p_cx1 + 12) <= wx <= (p_cx2 - 12) and (p_cy1 + 12) <= wy <= (p_cy2 - 12):
                    cache_entry = prev
        try:
            if cache_entry is not None:
                cx1, cy1, cx2, cy2, oxy, ocf, ocl = cache_entry
                self.stats["cand_cache_hits"] = int(self.stats.get("cand_cache_hits", 0)) + 1
            else:
                target_cls = sorted(COCO_RETAIL_ITEMS | {COCO_CELL_PHONE})
                res = self._candidate_obj_model.predict(crop, imgsz=256, conf=0.18, classes=target_cls, verbose=False)
                if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                    oxy = res[0].boxes.xyxy.cpu().numpy()
                    ocf = res[0].boxes.conf.cpu().numpy()
                    ocl = res[0].boxes.cls.cpu().numpy().astype(int)
                else:
                    oxy = np.zeros((0, 4), dtype=np.float32)
                    ocf = np.zeros((0,), dtype=np.float32)
                    ocl = np.zeros((0,), dtype=np.int32)
                if isinstance(cand_cache, dict):
                    cand_cache[(id(frame), x1, y1, x2, y2)] = (cx1, cy1, cx2, cy2, oxy, ocf, ocl)
            if len(oxy) > 0:
                best_bag_conf = 0.0
                for ob, cf, ol in zip(oxy, ocf, ocl):
                    if int(ol) == COCO_CELL_PHONE:
                        if pose is not None and float(cf) >= PHONE_MIN_CONF:
                            at = (float(ob[0]) + cx1, float(ob[1]) + cy1, float(ob[2]) + cx1, float(ob[3]) + cy1)
                            phone_found = phone_found or phone_in_use(at, pose[0], pose[1], (x1, y1, x2, y2))
                    elif int(ol) in COCO_BAG_CLASSES and float(cf) > best_bag_conf:
                        best_bag_conf = float(cf)
                        bag_box = (int(ob[0]) + cx1, int(ob[1]) + cy1, int(ob[2]) + cx1, int(ob[3]) + cy1)
                    elif int(ol) in COCO_RETAIL_ITEMS:
                        gx1, gy1 = int(ob[0]) + cx1, int(ob[1]) + cy1
                        gx2, gy2 = int(ob[2]) + cx1, int(ob[3]) + cy1
                        dx = max(gx1 - wx, 0, wx - gx2)
                        dy = max(gy1 - wy, 0, wy - gy2)
                        if float(np.hypot(dx, dy)) <= max(20.0, 0.20 * bw) and float(cf) > best_item_conf:
                            best_item_conf = float(cf)
                            item_box = (gx1, gy1, gx2, gy2)
        except Exception as exc:
            self._logger.warning("Aday el/canta kirpintisi hatasi: %s", exc)

        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self._last_candidate_ms = ms
        found = item_box is not None and best_item_conf >= 0.28
        return {"phone": phone_found, "bag_box": bag_box, "item_found": found, "item_box": item_box, "item_conf": best_item_conf, "ms": ms}

    def _pace_video_models(self) -> None:
        """Let the live picture go first, except while an alarm waits for the answer of the video models."""
        threads = getattr(self.temporal_verifier, "threads", None)
        if threads is not None:
            threads.behind(time.time() >= self._alarm_wait_until)

    def _submit_temporal_async(
        self,
        state: PersonTrackState,
        bf: Dict[str, Any],
        now: float,
        s_score: float = 0.0,
        n_score: float = 0.0,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Dispatch heavy 30 MB R(2+1)D-18 temporal + multimodal check on background thread (0 ms stall)."""
        base_thr = float(getattr(self.multimodal_head, "threshold", 0.63))
        if self.config.sensitivity <= 0.55:
            eff_thr = min(0.85, base_thr + 0.08)
        elif self.config.sensitivity >= 0.75:
            eff_thr = max(0.45, base_thr - 0.08)
        else:
            eff_thr = base_thr
        eff_thr = max(0.42, min(0.88, eff_thr + self.calibrator.get_threshold_offset(self._active_camera_name)))
        cached_place = float(max(list(state.temp_place_hist)[-2:])) if state.temp_place_hist else 0.0
        cached_shop = float(state.last_temporal_prob)
        cached_mm = state.last_multimodal_prob if state.last_multimodal_prob > 0.0 else None

        out: Dict[str, Any] = {
            "ran": False,
            "t_label": state.last_temporal_label,
            "t_shop": cached_shop,
            "t_place": cached_place,
            "t_norm": float(min(state.temp_norm_hist)) if state.temp_norm_hist else 1.0,
            "mm_prob": cached_mm,
            "mm_thr": eff_thr,
            "skel_prob": float(bf.get("stgcn_shop_prob", 0.0)),
            "veto_placing": bool(cached_place >= 0.62 and cached_shop < 0.28),
        }
        if self._profile_key == "eco" or len(state.crop_tube) < 6:
            return out

        min_interval = 0.65 if (self._profile_key == "pro" or cached_shop >= 0.45 or state.shop_crop.streak >= 1) else 1.05
        if state.insertion.active(now):
            # One answer refreshes only one of the two models, and the moment is short: keep asking while it is fresh.
            min_interval = INSERT_RECHECK_SEC
        if not force and state.last_temporal_ts > 0.0 and (now - state.last_temporal_ts) < min_interval:
            return out

        if not self._async_temporal:  # measuring tools; like the live job below, the interval is already checked
            return self._verify_candidate_multimodal(state, bf, now, s_score=s_score, n_score=n_score, force=True)

        person = (self._active_camera_name, int(state.track_id))
        with self._temporal_lock:
            if person in self._temporal_inflight:
                return out
            self._temporal_inflight.add(person)
        state.last_temporal_ts = now
        if not self._temporal_worker._running:
            self._temporal_worker.start()

        def _job() -> None:
            try:
                self._pace_video_models()
                self._verify_candidate_multimodal(state, dict(bf), now, s_score=s_score, n_score=n_score, force=True)
            finally:
                with self._temporal_lock:
                    self._temporal_inflight.discard(person)

        if state.insertion.active(now):
            self._temporal_worker.submit_first(_job)  # an alarm is waiting for this answer
        elif not self._temporal_worker.submit(_job):
            with self._temporal_lock:
                self._temporal_inflight.discard(person)
        return out

    def _crop_looks_per_picture(self) -> int:
        """At how many people the crop model may look in one picture: two, and more where it is quick.

        In a full aisle a look at everybody made the pictures come too slowly for the hands to be followed. Each person is
        looked at about as often this way; the others have their turn in the next picture."""
        if len(self._crop_ms) < 3:
            return 3
        return max(2, int(CROP_LOOKS_MS / max(1.0, median(self._crop_ms))))

    def _ensure_shop_crop_model(self) -> Tuple[Any, int]:
        # At 320 px small things in a hand are lost: another verdict in 13 of 72 crops of recorded scenes (30.12.2026).
        crop_sz = 320 if self._profile_key == "eco" else 480
        with self._shop_crop_lock:
            if self._shop_crop_model is not None and getattr(self, "_shop_crop_size", None) != crop_sz:
                self._shop_crop_model = None
            if self._shop_crop_model is None:
                try:
                    from fast_backend import load_yolo

                    self._shop_crop_model, _, bk, _ = load_yolo("shoplifting_model.pt", target_imgsz=crop_sz)
                    self._shop_crop_size = crop_sz
                    self._logger.info("Kisi kirpintisi hirsizlik modeli yuklendi: %s (%d px)", bk, crop_sz)
                except Exception as exc:
                    self._logger.warning("Shoplifting 2x kirpinti modeli yuklenemedi: %s", exc)
                    self._shop_crop_model = False
        return self._shop_crop_model, crop_sz

    def _run_shop_crop_batch(
        self,
        frame: np.ndarray,
        bboxes: Sequence[Tuple[int, int, int, int]],
    ) -> List[Tuple[float, float, float]]:
        """Run shoplifting 2x crop model in ONE OpenVINO THROUGHPUT batch (~1.9x faster per person!)."""
        out: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0) for _ in bboxes]
        if not bboxes or frame is None or frame.size == 0:
            return out
        mdl, crop_sz = self._ensure_shop_crop_model()
        if not mdl:
            return out
        t0 = time.perf_counter()
        fh, fw = frame.shape[:2]
        crops: List[np.ndarray] = []
        valid_idx: List[int] = []
        for idx, bbox in enumerate(bboxes):
            ex1, ey1, ex2, ey2 = expand_box_2x(bbox, fw, fh)
            crop = frame[ey1:ey2, ex1:ex2]
            if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
                continue
            crops.append(crop)
            valid_idx.append(idx)
        if not crops:
            return out
        try:
            src = crops[0] if len(crops) == 1 else crops
            res_list = mdl.predict(src, imgsz=crop_sz, conf=0.15, iou=0.45, verbose=False)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            per_ms = round(total_ms / float(max(1, len(crops))), 1)
            for res_i, orig_idx in zip(res_list or [], valid_idx):
                shop_score = 0.0
                normal_score = 0.0
                if res_i is not None and res_i.boxes is not None and len(res_i.boxes) > 0:
                    confs = res_i.boxes.conf.cpu().numpy()
                    clss = res_i.boxes.cls.cpu().numpy().astype(int)
                    names = res_i.names or {0: "normal", 1: "suspicious", 2: "shoplifting"}
                    for cf, cl in zip(confs, clss):
                        cname = str(names.get(int(cl), "")).lower()
                        val = float(cf)
                        if "normal" in cname or cname.startswith("not_"):
                            if val > normal_score:
                                normal_score = val
                        elif "shoplifting" in cname or "suspicious" in cname or int(cl) in (1, 2):
                            if val > shop_score:
                                shop_score = val
                out[orig_idx] = (shop_score, normal_score, per_ms)
            self._last_candidate_ms = total_ms
            self._crop_ms.append(per_ms)
        except Exception as exc:
            self._logger.warning("Shoplifting toplu kirpinti cikarim hatasi: %s", exc)
        return out

    def _run_shop_crop_check(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Tuple[float, float, float]:
        """Run the shoplifting model on one person (480 px; 320 px on an old PC)."""
        return self._run_shop_crop_batch(frame, [bbox])[0]

    def _maybe_zone_zoom(self, result: Any, frame: np.ndarray, raw_frame: Optional[np.ndarray]) -> Any:
        zoom_every = {"pro": 1, "balanced": 2}.get(self._profile_key, 0)
        if result is None or not zoom_every or raw_frame is None or self.model is None:
            return result
        cam = self._active_camera_name
        zones: List[Any] = []
        drawn_shelf = self.shelves.get(cam)
        if drawn_shelf:
            zones.append(drawn_shelf)
        # Also include any shelf polygons stored in ZoneMaskManager
        try:
            zm_cam = getattr(self.zone_manager, "_zones", {}).get(cam, [])
            for z in zm_cam:
                if str(z.get("kind", "")).lower() == "shelf" and z.get("points"):
                    zones.append(z["points"])
        except Exception:
            pass

        tick = self._pictures.get(cam, 0)
        auto_tile = False
        motion_driven = False
        motion_zoomer = getattr(self, "motion_zoomer", None)
        if not zones:
            # Upgrade #1: Motion-Guided Adaptive HD Zoom (Smart SAHI) on wide/distant CCTV.
            # Keeps background fresh every tick (<0.3 ms) and zooms directly onto tiny movers.
            if raw_frame.shape[1] < 480:
                return result
            motion_crops: List[Any] = []
            if motion_zoomer is not None:
                # 1 laser-focused HD crop/tick on balanced (2x faster FPS), 2 on pro
                motion_crops = motion_zoomer.propose_crops(
                    cam,
                    raw_frame,
                    result,
                    frame.shape[:2],
                    max_crops_override=(2 if self._profile_key == "pro" else 1),
                )
            if motion_crops:
                motion_every = 1 if self._profile_key == "pro" else 2
                if tick % motion_every:
                    return result
                zones = motion_crops
                auto_tile = True
                motion_driven = True
            else:
                if raw_frame.shape[1] < 640:
                    return result
                auto_every = 2 if self._profile_key == "pro" else 3
                if tick % auto_every:
                    return result
                from zone_zoom import AUTO_DISTANT_TILES, has_distant_people

                if not has_distant_people(result, frame.shape[:2]):
                    return result
                tile_idx = (tick // auto_every) % len(AUTO_DISTANT_TILES)
                zones = [AUTO_DISTANT_TILES[tile_idx]]
                auto_tile = True
        elif tick % zoom_every:
            return result
        elif motion_zoomer is not None and raw_frame.shape[1] >= 480:
            # Pilot store safety: even when a shelf zone is drawn on one side, still peek at uncovered distant movers
            extra_every = 2 if self._profile_key == "pro" else 4
            if tick % extra_every == 0:
                extra_m = motion_zoomer.propose_crops(cam, raw_frame, result, frame.shape[:2], max_crops_override=1)
                if extra_m:
                    zones = list(zones) + list(extra_m)
                    motion_driven = True

        try:
            from fast_backend import predict
            from zone_zoom import zone_zoom_pass

            zoom_conf = max(0.18, float(self.config.conf_threshold) - (0.06 if motion_driven else (0.04 if auto_tile else 0.06)))
            merged, ran = zone_zoom_pass(
                lambda crop: predict(
                    self.model, [crop], self.config.imgsz, zoom_conf,
                    self._infer_half, iou=self.config.nms_iou, agnostic_nms=self.config.agnostic_nms,
                ),
                raw_frame,
                frame.shape[:2],
                result,
                zones,
                predict_batch_fn=lambda crops: predict(
                    self.model, crops, self.config.imgsz, zoom_conf,
                    self._infer_half, iou=self.config.nms_iou, agnostic_nms=self.config.agnostic_nms,
                ),
            )
            if ran:
                self.stats["zone_zoom_runs"] = int(self.stats.get("zone_zoom_runs", 0)) + ran
                if motion_driven:
                    self.stats["motion_zoom_runs"] = int(self.stats.get("motion_zoom_runs", 0)) + ran
                return merged
        except Exception as exc:
            self._log_suppressed("Raf yakinlastirma hatasi", exc)
        return result

    def _has_phone_in_box(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
        """On-demand phone check: runs ONLY when theft is suspected -> saves 50% CPU!"""
        if self.obj_model is None:
            return False
        try:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = bbox
            crop = frame[max(0, y1 - 10):min(h, y2 + 10), max(0, x1 - 10):min(w, x2 + 10)]
            if crop.size == 0:
                return False
            res = self.obj_model.predict(crop, imgsz=256, conf=0.28, classes=[COCO_CELL_PHONE], verbose=False)
            return bool(res and res[0].boxes is not None and len(res[0].boxes) > 0)
        except Exception:
            return False

    def _needs_candidate_tta(self, result: Any) -> bool:
        """Trigger flip-TTA on borderline shoplifting/suspicious boxes only (CPU-friendly)."""
        mode = str(self.config.tta_mode or "off").strip().lower()
        if mode == "off" or self.config.mode != "custom" or self.model is None:
            return False
        if mode == "always":
            return True
        if result is None or result.boxes is None or len(result.boxes) == 0:
            return False
        names = result.names or {}
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)
        for cf, cl in zip(confs, clss):
            cname = str(names.get(int(cl), "")).lower()
            is_not = cname.startswith("not_") or "normal" in cname
            if not is_not and 0.30 <= float(cf) <= 0.72:
                return True
        return False

    def _is_closeup_portrait(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
        """Webcam view that fills the picture: a face, a torso, or somebody standing right at the lens.

        The old rule wanted empty space above the head and a nearly square box. The false alerts of this camera
        have the head at the top edge and the body cut off below, so they never counted as close-ups.
        """
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        cut_off = y2 >= fh - 16 or (bh / float(fh)) >= 0.88
        standing = (bh / float(fh)) >= 0.70 and (bw / float(fw)) >= 0.36 and (
            y1 <= int(fh * 0.12) or (bh / float(bw)) < 1.55
        )
        # Sitting at the desk: the head is not at the top edge, but the body is wide and cut off below.
        seated = (bw / float(fw)) >= 0.48 and (bh / float(fh)) >= 0.42
        return bool(cut_off and (standing or seated))

    def _infer_pose(self, image: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if image is None or image.size == 0:
            return None
        if self._pose_backend == "rtmpose":
            try:
                if self._rtmpose is None:
                    from rtmlib import Body
                    self._rtmpose = Body(mode="lightweight", backend="onnxruntime", device="cpu")
                kps_all, scores_all = self._rtmpose(image)
                if kps_all is not None and len(kps_all) > 0:
                    return np.asarray(kps_all[0], dtype=np.float32), np.asarray(scores_all[0], dtype=np.float32)
            except Exception:
                self._pose_backend = "yolo"
        if self.pose_model is None:
            return None
        try:
            res = self.pose_model.predict(image, imgsz=192, conf=0.25, verbose=False)
            if not res or res[0].keypoints is None or res[0].keypoints.xy is None:
                return None
            xy = res[0].keypoints.xy.cpu().numpy()
            if len(xy) == 0:
                return None
            confs = res[0].keypoints.conf
            cf = confs.cpu().numpy() if confs is not None else np.ones((len(xy), xy.shape[1]), dtype=np.float32)
            best = 0
            if res[0].boxes is not None and res[0].boxes.conf is not None and len(res[0].boxes.conf) == len(xy):
                best = int(np.argmax(res[0].boxes.conf.cpu().numpy()))
            return xy[best], cf[best]
        except Exception:
            return None

    @staticmethod
    def _kp_ok(kps: np.ndarray, confs: np.ndarray, idx: int, min_c: float) -> bool:
        if idx >= len(confs) or idx >= len(kps):
            return False
        if float(confs[idx]) < min_c:
            return False
        return float(kps[idx][0]) > 1.0 and float(kps[idx][1]) > 1.0

    @staticmethod
    def _joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        ba = np.array([float(a[0] - b[0]), float(a[1] - b[1])], dtype=np.float32)
        bc = np.array([float(c[0] - b[0]), float(c[1] - b[1])], dtype=np.float32)
        denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-6
        cos = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
        return float(np.degrees(np.arccos(cos)))

    def _judge_keypoints_detail(self, kps: np.ndarray, confs: np.ndarray, bbox: Tuple[int, int, int, int]) -> Dict[str, Any]:
        return judge_pose_scale_invariant(kps, confs, bbox)

    def _judge_keypoints(self, kps: np.ndarray, confs: np.ndarray, bbox: Tuple[int, int, int, int]) -> str:
        """conceal | face | nobody | handface | neutral | unknown"""
        detail = self._judge_keypoints_detail(kps, confs, bbox)
        v = str(detail.get("verdict", "unknown"))
        return "neutral" if v == "reach" else v

    def _concealment_verdict(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        state: Optional[PersonTrackState] = None,
        now: Optional[float] = None,
    ) -> str:
        verdict, _ = self._concealment_detail(frame, bbox, state, now)
        return verdict

    def _concealment_detail(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        state: Optional[PersonTrackState] = None,
        now: Optional[float] = None,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        if self._is_closeup_portrait(frame, bbox):
            return "face", None
        if self.pose_model is None:
            return "unknown", None
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        pad = 12
        crop = frame[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
        if crop.size == 0:
            return "unknown", None
        got = self._infer_pose(crop)
        if got is None:
            return "unknown", None
        kps, confs = got
        detail = self._judge_keypoints_detail(kps, confs, (0, 0, crop.shape[1], crop.shape[0]))
        verdict = str(detail.get("verdict", "unknown"))
        if state is not None and now is not None:
            state.signals.update_pose(now, detail)
            state.pose_conceal_hist.append(float(detail.get("conceal_strength", 0.0)))
            ox, oy = float(max(0, x1 - pad)), float(max(0, y1 - pad))
            absolute = kps.copy()
            absolute[:, 0] += ox
            absolute[:, 1] += oy
            detail["_abs_kps"] = absolute
            detail["_confs"] = confs
            fh, fw = frame.shape[:2]
            shelf_px = self.shelf_pixels(self._active_camera_name, fw, fh)
            shelf_poly = self.shelf_polygon_pixels(self._active_camera_name, fw, fh)
            self._evaluate_shelf_to_pocket(
                state, absolute, confs, bbox, shelf_px or (0, 0, 0, 0), now, shelf_ready=shelf_px is not None, shelf_poly=shelf_poly
            )
            if state.stage == "PLACING":
                return "placing", detail
        return ("neutral" if verdict == "reach" else verdict), detail

    def _track_shelf_origin(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        state: PersonTrackState,
        shelf_px: Tuple[int, int, int, int],
        now: float,
    ) -> None:
        """Update shelf/pocket hand_origin on non-theft frames when a shelf is drawn."""
        if self.pose_model is None or self._is_closeup_portrait(frame, bbox):
            return
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        rx1, ry1, rx2, ry2 = shelf_px
        margin = 48
        near_shelf = not (x2 + margin < rx1 or x1 - margin > rx2 or y2 + margin < ry1 or y1 - margin > ry2)
        if not near_shelf and not state.hand_origin and state.stage == "IDLE":
            return
        pad = 12
        crop = frame[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
        if crop.size == 0:
            return
        got = self._infer_pose(crop)
        if got is None:
            return
        kps, confs = got
        ox, oy = float(max(0, x1 - pad)), float(max(0, y1 - pad))
        absolute = kps.copy()
        absolute[:, 0] += ox
        absolute[:, 1] += oy
        shelf_poly = self.shelf_polygon_pixels(self._active_camera_name, w, h)
        self._evaluate_shelf_to_pocket(state, absolute, confs, bbox, shelf_px, now, shelf_ready=True, shelf_poly=shelf_poly)

    def _evaluate_shelf_to_pocket(
        self,
        state: PersonTrackState,
        kps: np.ndarray,
        confs: np.ndarray,
        bbox: Tuple[int, int, int, int],
        shelf_roi: Tuple[int, int, int, int],
        now: float,
        shelf_ready: bool = False,
        shelf_poly: Optional[np.ndarray] = None,
    ) -> None:
        if now <= state.phone_suppress_until:
            state.suspicion_score = max(0.0, state.suspicion_score - 0.1)
            return
        x1, y1, x2, y2 = bbox
        rx1, ry1, rx2, ry2 = shelf_roi
        bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))

        def valid(idx: int) -> bool:
            return idx < len(confs) and confs[idx] > 0.35 and kps[idx][0] > 0 and kps[idx][1] > 0

        torso_pts = [kps[i] for i in (KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP, KP_R_HIP) if valid(i)]
        if not torso_pts:
            state.suspicion_score = max(0.0, state.suspicion_score - 0.05)
            return
        # Chest-up / face-only shots have no hips. Pocketing cannot be confirmed.
        if not valid(KP_L_HIP) and not valid(KP_R_HIP):
            state.suspicion_score = max(0.0, state.suspicion_score - 0.08)
            state.stage = "IDLE"
            return
        tcx, tcy = float(np.mean([p[0] for p in torso_pts])), float(np.mean([p[1] for p in torso_pts]))
        in_shelf, at_pocket = False, False
        for w_idx in (KP_L_WRIST, KP_R_WRIST):
            if valid(w_idx):
                wx, wy = float(kps[w_idx][0]), float(kps[w_idx][1])
                dx, dy = abs(wx - tcx) / bw, (wy - tcy) / bh
                if shelf_ready and dx > 0.34:
                    if shelf_poly is not None:
                        if cv2.pointPolygonTest(shelf_poly, (wx, wy), False) >= 0:
                            in_shelf = True
                    elif rx1 <= wx <= rx2 and ry1 <= wy <= ry2:
                        in_shelf = True
                if dx < 0.22 and -0.08 < dy < 0.38:
                    at_pocket = True

        zone = "shelf" if in_shelf else "pocket" if at_pocket else ""
        if zone == "":
            state.quiet_frames += 1
            if state.quiet_frames >= 12:
                state.hand_origin = ""
                if state.stage == "PLACING":
                    state.stage = "IDLE"
        else:
            state.quiet_frames = 0
            if state.hand_origin == "":
                state.hand_origin = zone

        # Pocket first, shelf second: item is going back onto the shelf.
        if state.hand_origin == "pocket" and in_shelf:
            state.stage = "PLACING"
            state.shelf_touch_frames = 0
            state.suspicion_score = max(0.0, state.suspicion_score - 0.2)
            return
        if state.stage == "PLACING" and at_pocket and not in_shelf:
            state.quiet_frames += 1
            if state.quiet_frames >= 6:
                state.stage = "IDLE"
                state.hand_origin = ""
                state.quiet_frames = 0
            state.suspicion_score = max(0.0, state.suspicion_score - 0.08)
            return

        if in_shelf and state.stage != "PLACING":
            state.shelf_touch_frames += 1
            if state.shelf_touch_frames >= 3:
                state.stage = "SHELF_TOUCH"
                state.shelf_touch_time = now
                if state.hand_origin == "":
                    state.hand_origin = "shelf"
        else:
            state.shelf_touch_frames = max(0, state.shelf_touch_frames - 1)
        if state.stage == "SHELF_TOUCH" and (now - state.shelf_touch_time) > 4.0:
            state.stage = "IDLE"
            state.hand_origin = ""
        if state.stage == "SHELF_TOUCH" and at_pocket and state.hand_origin == "shelf":
            state.suspicion_score = min(1.0, state.suspicion_score + 0.16)
        else:
            state.suspicion_score = max(0.0, state.suspicion_score - 0.04)
