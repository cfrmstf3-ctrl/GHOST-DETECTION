"""Custom Single-Head Shoplifting Model Analysis Mixin.

Extracted from `detector.py` so the custom-model branch lives independently of the
primary pose + multi-thief pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from body_intake_rule import ALERT_MESSAGE, PHONE_MIN_CONF, phone_in_use
from detector_models import (
    CCTV_FALLBACK_CONF,
    CCTV_FALLBACK_FRAMES,
    COCO_CELL_PHONE,
    CONCEAL_FRAMES_TO_ALERT,
    KP_L_WRIST,
    KP_R_WRIST,
    THEFT_CONF_FLOOR,
    IoUTracker,
    PersonTrackState,
)
from garment_parser import COCO_BAG_CLASSES, COCO_RETAIL_ITEMS, parse_garment_zones
from overlay_renderer import draw_crowd_person, draw_person_overlay
from smart_analytics import FALL_ALERT_MESSAGE


class DetectorCustomModelMixin:
    """Frame analysis pipeline for single-head custom shoplifting ONNX/OpenVINO models."""

    def _analyze_custom_model(
        self,
        frame: np.ndarray,
        annotated: np.ndarray,
        res: Any,
        now: float,
        ids: np.ndarray,
        precomputed: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, str]]] = None,
        seg_boxes: Optional[List[np.ndarray]] = None,
        seg_masks: Optional[List[Optional[np.ndarray]]] = None,
    ) -> np.ndarray:
        if precomputed is not None:
            xyxy_list, confs, clss, names = precomputed
        else:
            boxes = res.boxes
            names = res.names or {}
            xyxy_list = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)

        self.stats["person_count"] = len(xyxy_list)
        fh, fw = frame.shape[:2]
        shelf_px = self.shelf_pixels(self._active_camera_name, fw, fh)
        self._draw_shelf(annotated, shelf_px)
        self.zone_manager.draw(annotated, self._active_camera_name)
        threshold = max(THEFT_CONF_FLOOR, 1.15 - float(self.config.sensitivity))
        propagator_items: List[Dict[str, Any]] = []
        seg_b = seg_boxes or []
        seg_m = seg_masks or []

        # Stage-2 small retail item & bag detection (once per frame when obj_model is loaded)
        frame_items: List[Tuple[Tuple[int, int, int, int], float, int]] = []
        frame_bags: List[Tuple[int, int, int, int]] = []
        if self.obj_model is not None and len(xyxy_list) > 0:
            try:
                ores = self.obj_model.predict(
                    frame,
                    imgsz=min(480, self.config.imgsz),
                    conf=0.25,
                    classes=sorted(COCO_RETAIL_ITEMS),
                    verbose=False,
                )
                if ores and ores[0].boxes is not None and len(ores[0].boxes) > 0:
                    oxy = ores[0].boxes.xyxy.cpu().numpy()
                    ocf = ores[0].boxes.conf.cpu().numpy()
                    ocl = ores[0].boxes.cls.cpu().numpy().astype(int)
                    for ob, oc, ol in zip(oxy, ocf, ocl):
                        ibox = (int(ob[0]), int(ob[1]), int(ob[2]), int(ob[3]))
                        frame_items.append((ibox, float(oc), int(ol)))
                        if int(ol) in COCO_BAG_CLASSES:
                            frame_bags.append(ibox)
            except Exception as exc:
                self._log_suppressed("Nesne/canta modeli hatasi", exc)

        all_bboxes = [(int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in xyxy_list]
        occluded_in_frame = 0

        for i, box in enumerate(xyxy_list):
            x1, y1, x2, y2 = [int(v) for v in box]
            cls_name = str(names.get(clss[i], "unknown")).lower()
            conf = float(confs[i])
            tid = int(ids[i])
            bbox = (x1, y1, x2, y2)

            state = self.tracks.setdefault(tid, PersonTrackState(track_id=tid))
            state.last_seen = now
            state.last_bbox = bbox

            # Zone Masking (ROI): skip masked cashier / staff / blind-spot regions immediately
            zone_status = self.zone_manager.classify_person(self._active_camera_name, fw, fh, bbox)
            if zone_status == "excluded":
                draw_person_overlay(
                    annotated,
                    bbox=bbox,
                    track_id=tid,
                    activity_label="Masked Zone",
                    status_label="Staff / Excluded",
                    alert_state="staff",
                )
                continue

            # Time-normalized (~4-5 FPS -> 16 frames = ~3.5-4.0 s) person crop tube for 2nd-stage temporal verifier
            if self.temporal_verifier is not None and self.temporal_verifier.available:
                if (now - state.signals.last_tube_sample_ts) >= 0.19 or len(state.crop_tube) == 0:
                    bw_c, bh_c = x2 - x1, y2 - y1
                    px_c, py_c = int(bw_c * 0.18), int(bh_c * 0.12)
                    pcrop = frame[max(0, y1 - py_c):min(fh, y2 + py_c), max(0, x1 - px_c):min(fw, x2 + px_c)]
                    if pcrop.size > 0:
                        state.crop_tube.append(cv2.resize(pcrop, (112, 112), interpolation=cv2.INTER_AREA))
                        state.signals.last_tube_sample_ts = now

            is_not_theft = cls_name.startswith("not_") or "normal" in cls_name
            is_theft_class = (not is_not_theft) and any(
                k in cls_name for k in ("shoplift", "theft", "steal", "conceal", "hirsiz")
            )
            is_suspicious_class = (not is_not_theft) and (not is_theft_class) and any(
                k in cls_name for k in ("suspicious", "supheli")
            )

            shop_c = conf if is_theft_class else 0.0
            susp_c = conf if is_suspicious_class else 0.0
            norm_c = conf if is_not_theft else 0.0
            state.signals.update_yolo(now, shop_c, susp_c, norm_c)
            state.yolo_shop_hist.append(shop_c)
            state.yolo_susp_hist.append(susp_c)
            state.yolo_norm_hist.append(norm_c)

            # Match pixel segmentation mask for this tracked person
            person_mask: Optional[np.ndarray] = None
            best_miou = 0.35
            for sb, sm in zip(seg_b, seg_m):
                if sm is None:
                    continue
                ov = IoUTracker._iou(bbox, (float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3])))
                if ov > best_miou:
                    best_miou = ov
                    person_mask = sm

            verdict = "normal"
            temporal_confirmed = False
            is_portrait = self._is_closeup_portrait(frame, bbox)
            hard_veto = False
            pose_abs_kps: Optional[np.ndarray] = None
            pose_confs: Optional[np.ndarray] = None

            if now <= state.phone_suppress_until:
                verdict = "phone"
                hard_veto = True
                state.conceal_window.clear()
                state.cctv_window.clear()
                state.conceal_frames = 0
                state.signals.reset_alarm_evidence()
            elif is_portrait:
                verdict = "face"
                hard_veto = True
                state.conceal_window.clear()
                state.cctv_window.clear()
                state.conceal_frames = 0
                state.signals.reset_alarm_evidence()
            else:
                # Run pose kinematics + skeleton graph tracking (for ST-GCN, Walking/Standing, & overlay)
                run_pose = (
                    self.config.draw_skeleton
                    or self.skeleton_clf.available
                    or (is_theft_class and conf >= 0.35)
                    or (is_suspicious_class and conf >= 0.35)
                    or state.signals.shop_ema >= 0.20
                    or state.signals.susp_ema >= 0.25
                )
                pose_verdict = "normal"
                pose_detail: Optional[Dict[str, Any]] = None
                if run_pose:
                    pose_verdict, pose_detail = self._concealment_detail(frame, bbox, state, now)
                    if pose_detail is not None:
                        raw_kps = pose_detail.get("_abs_kps")
                        pose_confs = pose_detail.get("_confs")
                        # One-Euro Filter (C++17 AVX2): suppress micro-jitter on wrists/elbows
                        if raw_kps is not None and pose_confs is not None:
                            pose_abs_kps = state.pose_filter.filter(raw_kps, pose_confs, now)
                        else:
                            pose_abs_kps = raw_kps
                elif shelf_px is not None:
                    self._track_shelf_origin(frame, bbox, state, shelf_px, now)
                    if state.stage == "PLACING":
                        pose_verdict = "placing"

                # Dynamic Frame Skipping: run heavy garment/ST-GCN every tick when near shelf or active,
                # skip every 2nd tick for calm shoppers walking in the corridor
                state.heavy_tick += 1
                near_shelf_now = False
                if shelf_px is not None:
                    sx1, sy1, sx2, sy2 = shelf_px
                    near_shelf_now = not (x2 < sx1 - 35 or x1 > sx2 + 35 or y2 < sy1 - 35 or y1 > sy2 + 35)
                high_activity = bool(
                    near_shelf_now
                    or is_theft_class
                    or is_suspicious_class
                    or state.item_state.has_item
                    or state.signals.shop_ema >= 0.18
                    or state.behavior.body_speed >= 0.35
                )
                run_heavy_now = (not self.config.dynamic_frame_skip) or high_activity or (state.heavy_tick % 2 == 1)

                # Dual-Stream High-Res Hand Crop: crop native-res patch around active wrist for tiny retail items
                person_items = list(frame_items)
                if (
                    self.config.dual_stream_hand_crop
                    and self.obj_model is not None
                    and high_activity
                    and pose_abs_kps is not None
                    and pose_confs is not None
                    and len(pose_abs_kps) > KP_R_WRIST
                ):
                    for w_idx in (KP_L_WRIST, KP_R_WRIST):
                        if float(pose_confs[w_idx]) >= 0.30:
                            wx, wy = int(pose_abs_kps[w_idx][0]), int(pose_abs_kps[w_idx][1])
                            rad = max(48, int((x2 - x1) * 0.38))
                            hx1, hy1 = max(0, wx - rad), max(0, wy - rad)
                            hx2, hy2 = min(fw, wx + rad), min(fh, wy + rad)
                            hcrop = frame[hy1:hy2, hx1:hx2]
                            if hcrop.size > 0 and hcrop.shape[0] >= 24 and hcrop.shape[1] >= 24:
                                try:
                                    hres = self.obj_model.predict(
                                        hcrop, imgsz=256, conf=0.22, classes=sorted(COCO_RETAIL_ITEMS), verbose=False
                                    )
                                    if hres and hres[0].boxes is not None and len(hres[0].boxes) > 0:
                                        for hb, hc, hl in zip(
                                            hres[0].boxes.xyxy.cpu().numpy(),
                                            hres[0].boxes.conf.cpu().numpy(),
                                            hres[0].boxes.cls.cpu().numpy().astype(int),
                                        ):
                                            person_items.append(
                                                (
                                                    (int(hb[0]) + hx1, int(hb[1]) + hy1, int(hb[2]) + hx1, int(hb[3]) + hy1),
                                                    float(hc),
                                                    int(hl),
                                                )
                                            )
                                except Exception as exc:
                                    self._log_suppressed("El bolgesi yakin cekim hatasi", exc)
                                break

                # Update Walking/Standing + Hand-Pocket + Object Disappearance + 24-frame skeleton graph
                state.behavior.update(now, frame, bbox, pose_abs_kps, pose_confs, mask=person_mask)
                # Garment Parsing (coat pocket / pants pocket / bag pixel overlap)
                if run_heavy_now or not state.last_garment_info:
                    g_info = parse_garment_zones((fh, fw), bbox, person_mask, pose_abs_kps, pose_confs, bag_boxes=frame_bags)
                    state.last_garment_info = g_info
                else:
                    g_info = state.last_garment_info
                state.garment_coat_max = max(state.garment_coat_max * 0.96, float(g_info["hand_coat_overlap"]))
                state.garment_pants_max = max(state.garment_pants_max * 0.96, float(g_info["hand_pants_overlap"]))
                state.garment_bag_max = max(state.garment_bag_max * 0.96, float(g_info["hand_bag_overlap"]))

                # Stage-2 Hand-Object Interaction (`has_item` state machine)
                reach_s = float(pose_detail.get("reach_strength", 0.0)) if pose_detail else 0.0
                state.item_state.update(
                    now=now,
                    bbox=bbox,
                    kps=pose_abs_kps,
                    confs=pose_confs,
                    item_boxes=person_items,
                    garment_info=g_info,
                    shelf_px=shelf_px,
                    hand_energy=state.behavior.pre_pocket_hand_energy,
                    item_disappeared_score=state.behavior.item_disappeared_score,
                    reach_strength=reach_s,
                )

                # Occlusion Guard: if crowded/blocked, mark Uncertain and preserve ID without alarming
                is_occluded = state.vote_state.check_occlusion(bbox, all_bboxes, i, pose_abs_kps, pose_confs)
                if is_occluded:
                    occluded_in_frame += 1
                    verdict = "occluded"
                    hard_veto = True

                if run_heavy_now and self.skeleton_clf.available and len(state.behavior.skeleton_frames) >= 4:
                    sk_prob = self.skeleton_clf.predict_prob(state.behavior.build_skeleton_tensor(), use_flip_tta=True)
                    if sk_prob is not None:
                        state.behavior.stgcn_shop_prob = float(sk_prob)
                        state.behavior.stgcn_available = 1.0

                if pose_verdict in ("face", "nobody", "handface", "placing") or state.stage == "PLACING":
                    verdict = "placing" if state.stage == "PLACING" else pose_verdict
                    hard_veto = True
                    state.conceal_window.clear()
                    state.cctv_window.clear()
                    state.conceal_frames = 0
                    if verdict == "placing":
                        state.signals.reset_alarm_evidence()
                elif is_theft_class and conf >= threshold:
                    strong_fallback = pose_verdict == "unknown" and conf >= max(threshold, 0.70)
                    if pose_verdict == "conceal" or strong_fallback:
                        verdict = "conceal"
                        state.conceal_window.append(1)
                        state.cctv_window.append(1)
                    else:
                        verdict = pose_verdict if pose_verdict != "normal" else "neutral"
                        state.conceal_window.append(0)
                        state.cctv_window.append(1 if conf >= CCTV_FALLBACK_CONF else 0)
                    state.conceal_frames = sum(state.conceal_window)
                else:
                    state.conceal_window.append(0)
                    state.cctv_window.append(0)
                    state.conceal_frames = sum(state.conceal_window)
                    if is_suspicious_class and conf >= 0.35:
                        verdict = "suspicious"
                    elif pose_verdict == "conceal" and state.signals.reach_to_tuck_score >= 0.35:
                        verdict = "conceal"

            role = self._mark_role(tid, bbox, frame, reaching=(verdict in ("conceal", "suspicious")), now=now)
            if role == "personel":
                state.conceal_window.clear()
                state.cctv_window.clear()
                state.conceal_frames = 0
                state.signals.reset_alarm_evidence()
                hard_veto = True
                verdict = "staff"

            # Stage-1 feature extraction & on-demand Stage-2 Temporal ONNX (probs + 512-dim 3D embedding)
            feats = state.signals.extract_features(now)
            if (
                not hard_veto
                and self.temporal_verifier is not None
                and self.temporal_verifier.available
                and self.fusion.should_run_temporal(feats, len(state.crop_tube), now - state.signals.last_temp_ts)
            ):
                tv = self.temporal_verifier.predict_with_embedding(state.crop_tube)
                if tv is not None:
                    t_label, t_shop_prob, t_probs, emb_512 = tv
                    state.last_temporal_label = t_label
                    state.last_temporal_prob = t_shop_prob
                    state.signals.update_temporal(now, t_probs)
                    state.temp_shop_hist.append(float(t_shop_prob))
                    state.temp_norm_hist.append(float(t_probs.get("normal", 0.0)))
                    state.temp_place_hist.append(float(t_probs.get("placing", 0.0)))
                    if emb_512 is not None:
                        state.last_emb_512 = emb_512
                    feats = state.signals.extract_features(now)

            # Multi-signal calibrated fusion decision (upgraded with 4-modality ONNX head when ready!)
            fused = self.fusion.score(feats, sensitivity=self.config.sensitivity) if not hard_veto else {
                "prob": 0.0,
                "confirmed": False,
                "veto": verdict,
                "threshold": self.fusion.threshold,
            }
            fused_prob = float(fused["prob"])

            if (
                not hard_veto
                and fused.get("veto", "") == ""
                and self.multimodal_head.available
                and state.last_emb_512 is not None
            ):
                bf = state.behavior.summary_features()
                shops_h = list(state.yolo_shop_hist)
                susps_h = list(state.yolo_susp_hist)
                norms_h = list(state.yolo_norm_hist)
                pc_h = list(state.pose_conceal_hist)
                s_sorted = sorted(shops_h, reverse=True) if shops_h else [0.0]
                tab_map = {
                    "yolo_shop_peak": float(s_sorted[0]),
                    "yolo_shop_top3": float(np.mean(s_sorted[:3])),
                    "yolo_shop_ema": float(state.signals.shop_ema),
                    "yolo_shop_mean": float(np.mean(shops_h)) if shops_h else 0.0,
                    "yolo_shop_ratio35": float(sum(1 for v in shops_h if v >= 0.35) / max(1, len(shops_h))),
                    "yolo_shop_ratio55": float(sum(1 for v in shops_h if v >= 0.55) / max(1, len(shops_h))),
                    "yolo_susp_max": float(max(susps_h)) if susps_h else 0.0,
                    "yolo_norm_mean": float(np.mean(norms_h)) if norms_h else 0.0,
                    "yolo_margin": float(feats["yolo_margin"]),
                    "pose_conceal_ratio": float(sum(1 for v in pc_h if v >= 0.50) / max(1, len(pc_h))) if pc_h else 0.0,
                    "pose_conceal_max": float(max(pc_h)) if pc_h else 0.0,
                    "pose_reach_to_tuck": float(state.signals.reach_to_tuck_score),
                    "pose_retract_speed": float(state.signals.retract_speed_peak),
                    "pose_torso_lean": float(feats["pose_torso_lean"]),
                    "pose_pocket_dwell": float(state.signals.pocket_dwell_after_reach),
                    "body_speed": float(bf["body_speed"]),
                    "pocket_entries": float(bf["pocket_entries"]),
                    "pocket_dwell_max": float(bf["pocket_dwell_max"]),
                    "hand_pocket_closeness": float(bf["hand_pocket_closeness"]),
                    "item_disappeared": float(bf["item_disappeared"]),
                    "hand_appear_delta": float(bf["hand_appear_delta"]),
                    "mask_area_delta": float(bf["mask_area_delta"]),
                    "garment_coat_max": float(state.garment_coat_max),
                    "garment_pants_max": float(state.garment_pants_max),
                    "garment_bag_max": float(state.garment_bag_max),
                    "temp_shop_max": float(max(state.temp_shop_hist)) if state.temp_shop_hist else float(feats["temp_shop_prob"]),
                    "temp_shop_mean": float(np.mean(state.temp_shop_hist)) if state.temp_shop_hist else float(feats["temp_shop_prob"]),
                    "temp_normal_min": float(min(state.temp_norm_hist)) if state.temp_norm_hist else float(feats["temp_normal_prob"]),
                    "temp_placing_max": float(max(state.temp_place_hist)) if state.temp_place_hist else float(feats["temp_placing_prob"]),
                }
                mm_p = self.multimodal_head.predict_prob(state.last_emb_512, tab_map, float(bf["stgcn_shop_prob"]))
                if mm_p is not None:
                    state.last_multimodal_prob = float(mm_p)
                    fused_prob = float(mm_p)
                    sens_delta = (0.65 - float(self.config.sensitivity)) * 0.25
                    mm_thr = max(0.25, min(0.85, self.multimodal_head.threshold + sens_delta))
                    fused = {"prob": fused_prob, "confirmed": bool(fused_prob >= mm_thr), "veto": "", "threshold": mm_thr}

            state.last_fused_prob = fused_prob
            state.last_features = feats

            if fused.get("veto") == "temporal_placing":
                verdict = "placing"
                state.conceal_window.clear()
                state.cctv_window.clear()
                state.conceal_frames = 0
                hard_veto = True
            elif fused.get("veto") == "temporal_normal":
                state.conceal_window.clear()
                state.conceal_frames = 0
                verdict = "normal"

            # Adaptive Dynamic Thresholding: raise threshold in crowded/occluded rush hours
            base_eff_thr = float(fused.get("threshold", self.fusion.threshold))
            if self.config.adaptive_threshold:
                eff_thr, adap_info = self.adaptive_thr.compute(base_eff_thr, len(xyxy_list), occluded_in_frame)
                self.stats["adaptive_threshold"] = adap_info
            else:
                eff_thr = base_eff_thr

            # Temporal Smoothing (Zamansal Oylama - C++17 AVX2 accelerated)
            smoothed_prob, sustained_ok, _votes = state.vote_state.push_score(
                now=now,
                prob=fused_prob,
                threshold=eff_thr,
                min_votes=max(1, int(self.config.smoothing_votes)),
                window_sec=2.0,
            )

            # Strict 3-Stage Chained Hybrid gate (opt-in): has_item + garment/pocket + disappearance
            stage3_ok = True
            if self.config.strict_three_stage:
                stage3_ok = bool(
                    state.item_state.has_item
                    and (
                        state.item_state.item_concealed_event
                        or float(state.last_garment_info.get("max_garment_overlap", 0.0)) >= 0.22
                        or state.behavior.item_disappeared_score >= 0.20
                    )
                )

            # Confirm either via sustained smoothed multimodal/fusion score OR legacy sustained pose+YOLO
            legacy_confirmed = (
                not hard_veto
                and fused.get("veto") == ""
                and verdict == "conceal"
                and state.conceal_frames >= CONCEAL_FRAMES_TO_ALERT
            )
            raw_confirmed = bool(
                (not hard_veto)
                and stage3_ok
                and (((fused_prob >= eff_thr) and (sustained_ok or self.config.smoothing_votes <= 1)) or legacy_confirmed)
            )

            # 6-State Behavioral Finite State Machine (IDLE -> APPROACHING_SHELF -> HAND_EXTENDED -> ITEM_HELD -> CONCEALED -> ALERT)
            near_shelf_fsm = (shelf_px is None) or (
                not (x2 < shelf_px[0] - 35 or x1 > shelf_px[2] + 35 or y2 < shelf_px[1] - 35 or y1 > shelf_px[3] + 35)
            )
            hand_ext_fsm = bool(
                state.behavior.activity == "Reaching"
                or state.signals.reach_to_tuck_score >= 0.25
                or state.item_state.has_item
            )
            pocket_garment_fsm = bool(
                state.behavior.activity == "Hand in pocket"
                or float(state.last_garment_info.get("max_garment_overlap", 0.0)) >= 0.25
            )
            high_consensus = bool(fused_prob >= max(eff_thr + 0.08, 0.72) or (feats.get("temp_shop_prob", 0.0) >= 0.65 and state.signals.shop_ema >= 0.35))
            fsm_out = state.fsm.update(
                now=now,
                near_shelf=near_shelf_fsm,
                hand_extended=hand_ext_fsm,
                has_item=state.item_state.has_item,
                pocket_or_garment=pocket_garment_fsm,
                item_disappeared=state.behavior.item_disappeared_score >= 0.20,
                model_confirmed=raw_confirmed,
                high_consensus_override=high_consensus,
                placing_back=(verdict == "placing"),
            )
            if fsm_out.get("changed"):
                self.event_bus.publish(
                    "fsm",
                    {"camera": self._active_camera_name, "track_id": tid, "state": fsm_out["state"], "prob": round(fused_prob, 3)},
                )
            if self.config.use_fsm_gating and fsm_out.get("direct_idle_pocket_veto"):
                confirmed = False
            else:
                confirmed = raw_confirmed
            if confirmed and fused["confirmed"] and feats["temp_available"] > 0.5:
                temporal_confirmed = True

            # Active Learning: archive uncertain [0.65, 0.85] clips asynchronously for weekly fine-tuning
            if (
                self.config.active_learning_enabled
                and not hard_veto
                and self.active_learner.should_capture(self._active_camera_name or self.config.camera_name, smoothed_prob, now)
            ):
                cam_n = self._active_camera_name or self.config.camera_name
                ring = self.camera.snapshot_ring_buffer() if self.camera is not None else [frame.copy()]
                f_snap = annotated.copy()
                tel = {
                    "track_id": tid,
                    "prob": smoothed_prob,
                    "raw_prob": fused_prob,
                    "has_item": state.item_state.has_item,
                    "activity": state.behavior.activity,
                    "garment": state.item_state.target_garment,
                }
                self._io_worker.submit(self.active_learner.save_uncertain_sample, cam_n, smoothed_prob, f_snap, ring, tel, now)
                self.stats["active_learning_saved"] = self.active_learner.saved_count

            if confirmed and self._has_phone_in_box(frame, bbox):
                state.phone_suppress_until = now + 4.5
                state.conceal_window.clear()
                state.cctv_window.clear()
                state.conceal_frames = 0
                state.signals.reset_alarm_evidence()
                temporal_confirmed = False
                confirmed = False
                verdict = "phone"

            self._last_frame_signals.append(
                {
                    "track_id": tid,
                    "fused_prob": fused_prob,
                    "confirmed": confirmed,
                    "verdict": verdict,
                    "veto": fused.get("veto", ""),
                    "features": feats,
                }
            )

            disp_conf = max(conf, smoothed_prob) if confirmed else max(conf, fused_prob)
            activity_lbl = state.behavior.activity or "Standing"
            if state.item_state.has_item and not confirmed:
                activity_lbl = f"{activity_lbl} [Item]"
            tz = state.item_state.target_garment or str(state.last_garment_info.get("target_zone", ""))
            pocket_phrase = {
                "coat": "Item in coat pocket",
                "pants": "Item in pants pocket",
                "bag": "Item in bag",
            }.get(tz, "Item in pocket")

            if verdict == "staff":
                alert_state = "staff"
                color = (255, 180, 60)
                label = "Staff (Cashier)"
            elif verdict == "occluded":
                alert_state = "suspicious"
                color = (180, 180, 180)
                label = "Uncertain (Occluded)"
            elif verdict == "phone":
                alert_state = "normal"
                color = (255, 220, 60)
                label = "Normal (Phone)"
            elif confirmed:
                alert_state = "alert"
                color = (40, 40, 255)
                label = f"{pocket_phrase} {int(disp_conf * 100)}%"
            elif verdict == "placing":
                alert_state = "normal"
                color = (75, 220, 95)
                label = "Returning item"
            elif verdict in ("conceal", "suspicious"):
                alert_state = "suspicious"
                color = (0, 180, 255)
                label = f"Checking {int(max(conf, fused_prob) * 100)}%"
            elif verdict in ("face", "nobody", "handface"):
                alert_state = "normal"
                color = (75, 220, 95)
                label = "Normal"
            else:
                alert_state = "normal"
                color = (75, 220, 95)
                label = "Normal"

            draw_person_overlay(
                annotated,
                bbox=bbox,
                track_id=tid,
                activity_label=activity_lbl,
                status_label=label,
                alert_state=alert_state,
                mask=person_mask if self.config.draw_masks else None,
                kps=state.behavior.last_kps if self.config.draw_skeleton else None,
                confs=state.behavior.last_confs if self.config.draw_skeleton else None,
                pocket_box=state.behavior.last_pocket_box,
            )
            propagator_items.append(
                {
                    "track_id": tid,
                    "bbox": bbox,
                    "label": f"ID:{tid} | {activity_lbl} | {label}",
                    "color": color,
                    "confirmed": confirmed,
                    "overlay": {
                        "activity": activity_lbl,
                        "status": label,
                        "state": alert_state,
                        "kps": None if state.behavior.last_kps is None else np.asarray(state.behavior.last_kps, dtype=np.float32).copy(),
                        "kcf": None if state.behavior.last_confs is None else np.asarray(state.behavior.last_confs, dtype=np.float32).copy(),
                        "pocket": state.behavior.last_pocket_box,
                    },
                }
            )

            if confirmed and (now - state.last_alert_time) >= self.config.cooldown_seconds:
                state.last_alert_time = now
                state.conceal_window.clear()
                state.cctv_window.clear()
                state.conceal_frames = 0
                state.signals.reset_alarm_evidence()
                self._emit_alert(frame=frame, bbox=bbox, confidence=disp_conf, reason=ALERT_MESSAGE, track_id=tid)

        if self._active_propagator is not None:
            self._active_propagator.update(propagator_items, now)

        self._save_and_prune_tracks(now)
        return annotated
