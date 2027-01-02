"""Multi-Person Pose, 2x Bag/Shoplifting Scan, Distant CCTV & Multi-Thief Pipeline Mixin.

Extracted from `detector.py` to keep the flagship live pose analysis pipeline isolated
from engine lifecycle, camera I/O, and alert dispatch.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from alert_decision import (
    DOUBT_TRIGGER,
    INSERT_LEAN_TRIGGER,
    INSERT_TRIGGER,
    OWN_ITEM_DISTRUST_SEC,
    SUSTAINED_TRIGGER,
    DecisionInputs,
    covered_share,
    crop_look_due,
    effective_mm_threshold,
    hands_matter,
    held_back,
    insertion_confirmed,
    insertion_suspected,
    phone_escalation,
    placing_block,
    select_trigger,
    sustained_evidence,
    temporal_confirm,
    visual_thresholds,
)
from body_intake_rule import (
    ALERT_MESSAGE,
    INSERT_RECHECK_SEC,
    INSERT_WAIT_SEC,
    expand_box_2x,
    perspective_torso_height,
    should_use_pose_rule,
)
from detector_models import (
    KP_L_HIP,
    KP_L_WRIST,
    KP_R_HIP,
    KP_R_WRIST,
    TEMPORAL_EVAL_EVERY,
    PersonTrackState,
)
from distant_cctv import (
    build_distant_context_crop,
    find_distant_track_bridge,
    should_trigger_departure_check,
)
from evidence_pipeline import head_box, heads_in
from exit_trajectory import EXIT_ALERT_MESSAGE
from last_look import Held
from multi_thief import FramePersonSnapshot, draw_multi_focus_hud
from object_tracker import draw_tracked_items
from overlay_renderer import draw_crowd_person, draw_person_overlay
from pose_track_manager import PoseTrackManagerMixin
from smart_analytics import (
    FALL_ALERT_MESSAGE,
    compute_focus_point,
    render_best_dual_hand_zooms,
    render_dual_hand_zooms,
    render_focus_zoom,
)


class DetectorPosePipelineMixin(PoseTrackManagerMixin):
    """High-recall pose + continuous 2x crop + temporal + distant CCTV + multi-thief pipeline."""

    def _analyze_pose_model(
        self,
        frame: np.ndarray,
        annotated: np.ndarray,
        res: Any,
        now: float,
        ids: np.ndarray,
        raw_frame: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Unified high-recall pose + continuous 2x bag/shoplifting scan + async R(2+1)D + fridge-safe rule."""
        fh, fw = frame.shape[:2]
        hi_frame = raw_frame if (raw_frame is not None and raw_frame.size > 0) else frame
        rh, rw = hi_frame.shape[:2]
        sx_hi, sy_hi = rw / float(max(1, fw)), rh / float(max(1, fh))
        distant_refined_this_tick = 0
        shelf_px = self.shelf_pixels(self._active_camera_name, fw, fh)
        self._draw_shelf(annotated, shelf_px)
        self.zone_manager.draw(annotated, self._active_camera_name)

        # Build user-drawn shelf & cashier polygons ONLY (zero wall-guessing!)
        shelf_polys: List[np.ndarray] = []
        spoly = self.shelf_polygon_pixels(self._active_camera_name, fw, fh)
        if spoly is not None:
            shelf_polys.append(spoly)
        elif shelf_px is not None:
            rx1, ry1, rx2, ry2 = shelf_px
            shelf_polys.append(np.array([[rx1, ry1], [rx2, ry1], [rx2, ry2], [rx1, ry2]], dtype=np.int32))
        cashier_polys = self.zone_manager.get_cashier_polygons(self._active_camera_name, fw, fh)
        exit_polys = self.zone_manager.get_exit_polygons(self._active_camera_name, fw, fh)
        # Evidence threshold for the exit rule follows the live sensitivity + store calibration.
        base_ev = 0.42 if self.config.sensitivity >= 0.75 else (0.60 if self.config.sensitivity <= 0.55 else 0.50)
        self.exit_rule.evidence_threshold = max(0.35, min(0.80, base_ev + self.calibrator.get_threshold_offset(self._active_camera_name)))
        self.exit_rule.prune(now)

        boxes = res.boxes
        keypoints_obj = res.keypoints
        kp_xy = keypoints_obj.xy.cpu().numpy() if keypoints_obj is not None and keypoints_obj.xy is not None else None
        kp_conf = keypoints_obj.conf.cpu().numpy() if keypoints_obj is not None and keypoints_obj.conf is not None else None
        xyxy_list = boxes.xyxy.cpu().numpy()
        confs_box = boxes.conf.cpu().numpy() if boxes.conf is not None else np.ones(len(xyxy_list), dtype=np.float32)
        heads: List[Tuple[int, int, int, int]] = []  # of everybody, in `hi_frame`: hidden in what the cloud AI gets to see
        if self.config.vlm_check_enabled:
            for i, box in enumerate(xyxy_list):
                known = kp_xy is not None and i < len(kp_xy)
                hd = head_box(box, kp_xy[i] if known else None, kp_conf[i] if known and kp_conf is not None else None)
                heads.append((int(hd[0] * sx_hi), int(hd[1] * sy_hi), int(hd[2] * sx_hi), int(hd[3] * sy_hi)))

        # Upgrade #4: Update shopper-free clean shelf background every 2nd analyzed frame (<0.15 ms avg)
        shelf_delta_grid: Optional[np.ndarray] = None
        sd_det = getattr(self, "shelf_delta", None)
        if sd_det is not None and self.config.vlm_check_enabled and self._pictures.get(self._active_camera_name, 1) % 2 == 1:
            all_work_boxes = [tuple(int(v) for v in b) for b in xyxy_list]
            shelf_delta_grid = sd_det.update_background(
                self._active_camera_name or self.config.camera_name,
                frame,
                all_work_boxes,
                (fh, fw),
            )

        propagator_items: List[Dict[str, Any]] = []
        active_foot_bboxes: List[Tuple[int, int, int, int]] = []
        zone_people: List[Tuple[int, Tuple[int, int, int, int], Optional[np.ndarray], Optional[np.ndarray]]] = []
        focus_candidate: Optional[Tuple[int, Tuple[int, int, int, int], Optional[np.ndarray], Optional[np.ndarray], Optional[Tuple[int, int, int, int]], str]] = None
        multi_focus_items: List[Tuple[int, Tuple[int, int, int, int], str]] = []
        frame_snapshots: List[FramePersonSnapshot] = []
        outside_min_sec = 0.15
        if self.config.sensitivity <= 0.55:
            outside_min_sec = 0.24
        elif self.config.sensitivity >= 0.75:
            outside_min_sec = 0.10

        # Prioritize active/high-risk/near-shelf shoppers so Full-Res Distant Pose Zoom budget always goes to them first
        def _person_priority(idx: int) -> float:
            tid_p = int(ids[idx])
            st_p = self.tracks.get(tid_p)
            score = 0.0
            if st_p is not None:
                score += float(st_p.signals.shop_ema) * 3.0
                score += min(1.5, float(st_p.behavior.body_speed))
                ir = st_p.intake
                intake_active = (
                    ir.source == "DISARDAN"
                    or ir.left.state in ("DISARDAN", "GIZLI")
                    or ir.right.state in ("DISARDAN", "GIZLI")
                )
                if st_p.item_state.has_item or intake_active:
                    score += 4.0
            if shelf_px is not None:
                bx1, by1, bx2, by2 = xyxy_list[idx]
                sx1, sy1, sx2, sy2 = shelf_px
                if not (bx2 < sx1 - 35 or bx1 > sx2 + 35 or by2 < sy1 - 35 or by1 > sy2 + 35):
                    score += 2.0
            return score

        person_order = sorted(range(len(xyxy_list)), key=_person_priority, reverse=True)
        on_screen = {int(t) for t in ids}
        cam_co_key = self._active_camera_name or self.config.camera_name
        if hasattr(self, "_frame_co_present"):
            self._frame_co_present[cam_co_key] = set(on_screen)
        # Reset per-frame candidate crop cache so multiple checks for the same shopper reuse 1 yolo26n pass
        self._frame_cand_cache: Dict[Tuple[int, int, int, int, int], Any] = {}
        # Re-ID track restoration: in massive crowds (>32 shoppers in 1 frame), restore top-36 priority shoppers
        # with HSV torso Re-ID and use O(1) direct track allocation for background crowd #37..#100+.
        reid_cap = 36 if len(person_order) > 32 else len(person_order)
        for rank_r, i in enumerate(person_order):
            tid_r = int(ids[i])
            bb_r = tuple(int(v) for v in xyxy_list[i])
            if rank_r < reid_cap:
                self._get_or_restore_track(tid_r, frame, bb_r, now, on_screen)
            elif tid_r not in self.tracks:
                self.tracks[tid_r] = PersonTrackState(track_id=tid_r, first_seen=now, last_seen=now)
        if len(person_order) > 32:
            top_hw = person_order[:32]
            self._watch_hands(
                now,
                frame,
                ids[top_hw],
                xyxy_list[top_hw],
                kp_xy[top_hw] if kp_xy is not None else None,
                kp_conf[top_hw] if kp_conf is not None else None,
            )
        else:
            self._watch_hands(now, frame, ids, xyxy_list, kp_xy, kp_conf)

        # Performance: Pre-batch distant person pose refinement (1 OpenVINO THROUGHPUT batch instead of 3-4 serial passes)
        batched_distant_poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        if self._profile_key != "eco" and len(person_order) >= 2:
            dist_limit = 4 if self._profile_key == "pro" else 3
            dist_cands: List[Tuple[int, Tuple[int, int, int, int]]] = []
            for i_d in person_order:
                if len(dist_cands) >= dist_limit:
                    break
                tid_d = int(ids[i_d])
                bb_d = tuple(int(v) for v in xyxy_list[i_d])
                if self.zone_manager.classify_person(self._active_camera_name, fw, fh, bb_d) == "excluded":
                    continue
                if rw <= fw and (bb_d[3] - bb_d[1]) >= int(fh * 0.34):
                    continue
                if self._is_closeup_portrait(frame, bb_d):
                    continue
                rk_d = kp_xy[i_d] if (kp_xy is not None and i_d < len(kp_xy)) else None
                rc_d = kp_conf[i_d] if (kp_conf is not None and i_d < len(kp_conf)) else None
                use_p_d = should_use_pose_rule(bb_d, fw, fh, rk_d, rc_d)
                max_w_d = max(float(rc_d[KP_L_WRIST]), float(rc_d[KP_R_WRIST])) if (rc_d is not None and len(rc_d) > KP_R_WRIST) else 0.0
                if (not use_p_d) or ((bb_d[3] - bb_d[1]) < int(fh * 0.34) and max_w_d < 0.45):
                    dist_cands.append((tid_d, bb_d))
            if len(dist_cands) >= 2:
                b_poses = self._refine_distant_person_pose_batch(hi_frame, (fh, fw), [b for _, b in dist_cands])
                for (tid_d, _), (pk_d, pc_d) in zip(dist_cands, b_poses):
                    if pk_d is not None and pc_d is not None:
                        batched_distant_poses[tid_d] = (pk_d, pc_d)

        # Performance: Pre-batch 2x shoplifting crop scans across shoppers (~1.9x faster via THROUGHPUT pool).
        # With more people than looks, whoever waited longest comes first; for somebody active the waiting counts double.
        looks_left = self._crop_looks_per_picture()
        batched_shop_scores: Dict[int, Tuple[float, float]] = {}
        if self._closer_look_ready() and len(person_order) >= 2:
            shop_cands: List[Tuple[int, int, Tuple[int, int, int, int]]] = []
            for i_s in person_order:
                tid_s = int(ids[i_s])
                st_s = self.tracks.get(tid_s)
                if st_s is None:
                    continue
                bb_s = tuple(int(v) for v in xyxy_list[i_s])
                if self.zone_manager.classify_person(self._active_camera_name, fw, fh, bb_s) == "excluded":
                    continue
                if self._is_closeup_portrait(frame, bb_s):
                    continue
                pcx_s, pcy_s = 0.5 * (bb_s[0] + bb_s[2]), 0.5 * (bb_s[1] + bb_s[3])
                if any(len(cp) >= 3 and cv2.pointPolygonTest(cp, (float(pcx_s), float(pcy_s)), False) >= 0 for cp in cashier_polys):
                    continue
                s_last = float(st_s.yolo_shop_hist[-1]) if st_s.yolo_shop_hist else 0.0
                act_s = (
                    st_s.shop_crop.streak > 0
                    or s_last >= 0.28
                    or st_s.signals.shop_ema >= 0.22
                    or st_s.intake.candidate_bag_box is not None
                    or st_s.intake.source == "DISARDAN"
                )
                waited = st_s.heavy_tick + 1 - st_s.crop_look_tick
                if crop_look_due(waited, act_s, len(st_s.yolo_shop_hist)):
                    hi_bb_s = (int(bb_s[0] * sx_hi), int(bb_s[1] * sy_hi), int(bb_s[2] * sx_hi), int(bb_s[3] * sy_hi))
                    shop_cands.append((waited * (2 if act_s else 1), tid_s, hi_bb_s))
            shop_cands = sorted(shop_cands, key=lambda c: c[0], reverse=True)[:looks_left]
            if len(shop_cands) >= 2:
                b_shop = self._run_shop_crop_batch(hi_frame, [hb for _, _, hb in shop_cands])
                looks_left -= len(shop_cands)
                for (_, tid_s, _), (ss_v, ns_v, _) in zip(shop_cands, b_shop):
                    batched_shop_scores[tid_s] = (float(ss_v), float(ns_v))

        # 100-person-per-camera crowd tiering: top-24 highest-priority (near-shelf / moving / active-intake)
        # shoppers get full deep AI analysis; background crowd #25..#100+ get ultra-fast <0.04 ms tracking
        # and instant priority promotion if they step toward a shelf. Prevents CPU freeze & OOM on 100-person frames!
        n_cams_active = len(getattr(self, "slots", ()) or ())
        crowd_heavy = len(person_order) > 24
        full_analysis_cap = 20 if (crowd_heavy and n_cams_active >= 20) else (24 if crowd_heavy else len(person_order))
        mem_tight = bool(n_cams_active >= 12 or len(person_order) >= 16)

        for rank_idx, i in enumerate(person_order):
            box = xyxy_list[i]
            tid = int(ids[i])
            x1, y1, x2, y2 = [int(v) for v in box]
            bbox = (x1, y1, x2, y2)
            if rank_idx < reid_cap:
                state = self._get_or_restore_track(tid, frame, bbox, now, on_screen)
            else:
                state = self.tracks.get(tid) or self.tracks.setdefault(tid, PersonTrackState(track_id=tid, first_seen=now, last_seen=now))
            state.last_seen = now
            state.last_bbox = bbox
            state.path.append((now, (x1 / fw, y1 / fh, x2 / fw, y2 / fh)))
            day_k = time.strftime("%Y-%m-%d")
            if day_k != self._visitors_day_key:
                self._visitors_day_key = day_k
                self._seen_visitors_today.clear()
            self._seen_visitors_today.add((self._active_camera_name or self.config.camera_name, tid))

            # Fast crowd tier for background shoppers beyond top-24 active budget (0.04 ms/person, zero OOM!)
            if rank_idx >= full_analysis_cap:
                active_foot_bboxes.append(bbox)
                if len(state.vlm_tube) > 4 and state.last_alert_time < now - 10.0:
                    state.vlm_tube.clear()
                if len(state.crop_tube) > 4 and state.last_alert_time < now - 10.0:
                    state.crop_tube.clear()
                draw_crowd_person(annotated, bbox, "")
                propagator_items.append(
                    {
                        "track_id": tid,
                        "bbox": bbox,
                        "label": "",
                        "color": (90, 195, 110),
                        "confirmed": False,
                        "crowd_visual": True,
                    }
                )
                continue

            # 1) User-drawn exclusion zone veto (personel / kor duvar -> CPU tasarrufu)
            if self.zone_manager.classify_person(self._active_camera_name, fw, fh, bbox) == "excluded":
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (200, 160, 70), 1)
                propagator_items.append({"track_id": tid, "bbox": bbox, "label": f"ID:{tid} | Maskeli", "color": (200, 160, 70), "confirmed": False})
                continue

            # 1b) KVKK-Safe Staff Uniform / Apron Exemption (zero face recognition; skips false alarms & VLM burn on employees)
            sf_mod = getattr(self, "staff_filter", None)
            if sf_mod is not None and sf_mod.is_staff(cam_co_key, tid, now, frame, bbox):
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (235, 165, 65), 1)
                cv2.putText(annotated, f"ID:{tid} | Personel", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 165, 65), 1, cv2.LINE_AA)
                propagator_items.append({"track_id": tid, "bbox": bbox, "label": f"ID:{tid} | Personel", "color": (235, 165, 65), "confirmed": False})
                continue

            active_foot_bboxes.append(bbox)

            # 2) Chest-up webcam view: the crop models misfire on it, so only a hand going into a pocket or jacket counts.
            closeup = self._is_closeup_portrait(frame, bbox)
            closer_look = self._closer_look_ready()

            kps_f: Optional[np.ndarray] = None
            kcf_f: Optional[np.ndarray] = None
            if kp_xy is not None and i < len(kp_xy):
                raw_kps = kp_xy[i]
                kcf_f = kp_conf[i] if kp_conf is not None else np.ones(len(raw_kps), dtype=np.float32)
                kps_f = state.pose_filter.filter(raw_kps, kcf_f, now)

            hips_seen = bool(
                kcf_f is not None
                and (
                    (len(kcf_f) > KP_L_HIP and float(kcf_f[KP_L_HIP]) >= 0.35)
                    or (len(kcf_f) > KP_R_HIP and float(kcf_f[KP_R_HIP]) >= 0.35)
                )
            )
            chest_only = bool(closeup and not hips_seen)

            # 3) Somebody busy with a phone: motion cues are silent (`phone_ok`) and the slow video models rest, but the
            # hands are still followed. (Nothing at all was looked at before, so the next thing that person put into a
            # pocket within 4 seconds went unseen.)
            on_phone = now <= state.phone_suppress_until

            # Auto Full-Res Person-Zoom when person is small (<34% height) or wrists are weak
            use_pose_init = should_use_pose_rule(bbox, fw, fh, kps_f, kcf_f)
            max_wrist_cf = 0.0
            if kcf_f is not None and len(kcf_f) > KP_R_WRIST:
                max_wrist_cf = max(float(kcf_f[KP_L_WRIST]), float(kcf_f[KP_R_WRIST]))
            needs_distant_refine = (not use_pose_init) or (not closeup and (y2 - y1) < int(fh * 0.34) and max_wrist_cf < 0.45)
            if tid in batched_distant_poses:
                rkps, rkcf = batched_distant_poses[tid]
                kps_f = state.pose_filter.filter(rkps, rkcf, now)
                kcf_f = rkcf
                distant_refined_this_tick += 1
            elif (
                needs_distant_refine
                and distant_refined_this_tick < (4 if self._profile_key == "pro" else 3)
                and self._profile_key != "eco"
                and (rw > fw or (y2 - y1) < int(fh * 0.34))
            ):
                rkps, rkcf = self._refine_distant_person_pose(hi_frame, (fh, fw), bbox)
                if rkps is not None and rkcf is not None:
                    kps_f = state.pose_filter.filter(rkps, rkcf, now)
                    kcf_f = rkcf
                    distant_refined_this_tick += 1

            # Refresh torso appearance histogram every 6 ticks for seamless occlusion/ID re-attachment
            state.heavy_tick += 1
            if state.heavy_tick % 6 == 0 or state.torso_hist is None:
                th = self._compute_torso_hist(frame, bbox)
                if th is not None:
                    state.torso_hist = th

            # Lightweight per-track behavioral kinematics (<0.1ms) + Skeleton Graph Temporal (<0.35ms)
            bf = state.behavior.update(now, frame, bbox, kps_f, kcf_f)
            skel_seq = state.behavior.build_skeleton_tensor()
            sg_res = self.skeleton_graph.analyze_sequence(skel_seq)
            skel_prob = float(sg_res["prob"])
            skel_hard_neg = bool(sg_res["phone_veto"] >= 0.62 or sg_res["return_veto"] >= 0.62)

            # High-res 112x112 person-tube ring buffer cropped directly from full-res raw_frame
            if self._profile_key != "eco" or self.config.vlm_check_enabled:
                ex1, ey1, ex2, ey2 = expand_box_2x(bbox, fw, fh)
                hx1, hy1 = max(0, int(ex1 * sx_hi)), max(0, int(ey1 * sy_hi))
                hx2, hy2 = min(rw, int(ex2 * sx_hi)), min(rh, int(ey2 * sy_hi))
                pcrop = hi_frame[hy1:hy2, hx1:hx2]
                if pcrop.size > 0:
                    if self._profile_key != "eco":
                        state.crop_tube.append(cv2.resize(pcrop, (112, 112), interpolation=cv2.INTER_AREA))
                    if self.config.vlm_check_enabled:
                        if now < state.last_vlm_sample_ts:
                            state.last_vlm_sample_ts = -1e9
                            state.vlm_tube.clear()
                        # Any fast wrist swing (even while torso stands still!) forces 10 FPS dense capture!
                        wrist_moved_fast = False
                        if kps_f is not None and kcf_f is not None and len(kcf_f) > KP_R_WRIST:
                            move_thr = max(8.0, 0.045 * float(max(1, y2 - y1)))
                            for wi_v, wt_v in ((KP_L_WRIST, state.intake.left), (KP_R_WRIST, state.intake.right)):
                                if float(kcf_f[wi_v]) >= 0.22 and wt_v.prev_xy is not None:
                                    dx_v = float(kps_f[wi_v][0]) - wt_v.prev_xy[0]
                                    dy_v = float(kps_f[wi_v][1]) - wt_v.prev_xy[1]
                                    if (dx_v * dx_v + dy_v * dy_v) >= (move_thr * move_thr):
                                        wrist_moved_fast = True
                                        break
                        calm_static = (
                            len(state.vlm_tube) >= 2
                            and not wrist_moved_fast
                            and float(bf.get("body_speed", 0.0)) < 0.06
                            and float(bf.get("hand_pocket_closeness", 0.0)) < 0.35
                            and state.signals.shop_ema < 0.14
                            and state.intake.source == ""
                            and state.intake.candidate_bag_box is None
                            and skel_prob < 0.35
                        )
                        vlm_interval = 0.32 if calm_static else 0.08
                        if (now - state.last_vlm_sample_ts) >= vlm_interval or len(state.vlm_tube) == 0:
                            ph_v, pw_v = pcrop.shape[:2]
                            v_max_side = 384 if mem_tight else 512
                            if max(ph_v, pw_v) > v_max_side:
                                sc_v = float(v_max_side) / float(max(ph_v, pw_v))
                                vcrop = cv2.resize(pcrop, (max(16, int(pw_v * sc_v)), max(16, int(ph_v * sc_v))), interpolation=cv2.INTER_AREA)
                            else:
                                vcrop = pcrop.copy()
                            # Compute relative hand/waist/pocket focus box inside pcrop for 2x 'EL/CEP ZOOM'
                            focus_rel: Optional[Tuple[float, float, float, float]] = None
                            cw_hi, ch_hi = float(max(1, hx2 - hx1)), float(max(1, hy2 - hy1))
                            pts_x: List[float] = []
                            pts_y: List[float] = []
                            if kps_f is not None and kcf_f is not None and len(kcf_f) > KP_R_HIP:
                                for kp_i in (KP_L_WRIST, KP_R_WRIST, KP_L_HIP, KP_R_HIP):
                                    if float(kcf_f[kp_i]) >= 0.25:
                                        px_r = (float(kps_f[kp_i][0]) * sx_hi - hx1) / cw_hi
                                        py_r = (float(kps_f[kp_i][1]) * sy_hi - hy1) / ch_hi
                                        if 0.0 <= px_r <= 1.0 and 0.0 <= py_r <= 1.0:
                                            pts_x.append(px_r)
                                            pts_y.append(py_r)
                            b_box = state.intake.candidate_bag_box
                            if b_box is not None:
                                pts_x.extend([(b_box[0] * sx_hi - hx1) / cw_hi, (b_box[2] * sx_hi - hx1) / cw_hi])
                                pts_y.extend([(b_box[1] * sy_hi - hy1) / ch_hi, (b_box[3] * sy_hi - hy1) / ch_hi])
                            if pts_x and pts_y:
                                pad_r = 0.16
                                fx1 = max(0.0, min(pts_x) - pad_r)
                                fy1 = max(0.24, min(pts_y) - pad_r)
                                fx2 = min(1.0, max(pts_x) + pad_r)
                                fy2 = min(1.0, max(pts_y) + pad_r)
                                if (fx2 - fx1) >= 0.18 and (fy2 - fy1) >= 0.18:
                                    focus_rel = (fx1, fy1, fx2, fy2)
                            # Clean, skeleton-free & clutter-free Gemini framing:
                            # Mark ONLY the single target suspect's outer bounds (`target_box`) so in crowded
                            # stores Gemini ignores bystanders and evaluates strictly this person without any
                            # skeleton lines or arrows obscuring hands/pockets/items.
                            tx1_r = max(0.0, min(0.98, (float(x1) * sx_hi - hx1) / cw_hi))
                            ty1_r = max(0.0, min(0.98, (float(y1) * sy_hi - hy1) / ch_hi))
                            tx2_r = max(tx1_r + 0.02, min(1.0, (float(x2) * sx_hi - hx1) / cw_hi))
                            ty2_r = max(ty1_r + 0.02, min(1.0, (float(y2) * sy_hi - hy1) / ch_hi))
                            trail_snap: Optional[Dict[str, Any]] = {
                                "target_box": (round(tx1_r, 3), round(ty1_r, 3), round(tx2_r, 3), round(ty2_r, 3)),
                                "crowded": bool(len(on_screen) > 1),
                            }
                            # Upgrade #1 + #3: For distant shoppers (<34% height, 4-12 m aisles), attach wide KVKK-safe aisle/shelf context crop
                            is_distant_vlm = ((y2 - y1) / float(max(1, fh))) < 0.34
                            ctx_crop: Optional[np.ndarray] = None
                            if is_distant_vlm:
                                hi_pbox = (
                                    max(0, int(x1 * sx_hi)),
                                    max(0, int(y1 * sy_hi)),
                                    min(rw, int(x2 * sx_hi)),
                                    min(rh, int(y2 * sy_hi)),
                                )
                                ctx_crop = build_distant_context_crop(
                                    hi_frame,
                                    hi_pbox,
                                    blur_face=True,
                                    max_side=384,
                                    heads=heads,
                                )
                            seen_heads = heads_in(heads, (hx1, hy1, hx2, hy2), vcrop.shape[:2])
                            state.vlm_tube.append((float(now), vcrop, focus_rel, ctx_crop, trail_snap, seen_heads))
                            # Under 12+ cameras or 16+ people in frame, bound calm-person VLM tube to 18 frames (~2.5x less RAM)
                            if mem_tight and calm_static and len(state.vlm_tube) > 18:
                                while len(state.vlm_tube) > 18:
                                    state.vlm_tube.popleft()
                            state.last_vlm_sample_ts = now

            use_pose = should_use_pose_rule(bbox, fw, fh, kps_f, kcf_f)
            has_usable_wrists = bool(
                kps_f is not None
                and kcf_f is not None
                and len(kcf_f) > KP_R_WRIST
                and (float(kcf_f[KP_L_WRIST]) >= 0.25 or float(kcf_f[KP_R_WRIST]) >= 0.25)
            )
            is_alert = False
            disp_lbl = "Normal"
            det_conf = float(confs_box[i]) if i < len(confs_box) else 0.85
            wait_sec = max(20.0, float(self.config.cooldown_seconds))
            cooldown_ok = state.acts.ready(now, state.last_alert_time, wait_sec) or state.episode.can_fire_next(now)
            # Reported a moment ago: what comes out of the pocket now is what went in, not the person's own item
            reported_lately = 0.0 <= now - state.acts.last <= OWN_ITEM_DISTRUST_SEC
            alert_feats: Dict[str, float] = {
                "raw_conf": det_conf,
                "t_shop": float(state.last_temporal_prob),
                "t_place": float(max(list(state.temp_place_hist)[-2:])) if state.temp_place_hist else 0.0,
                "mm_prob": float(state.last_multimodal_prob),
                "skel_prob": skel_prob,
                "pocket_dwell": float(bf.get("pocket_dwell_max", 0.0)),
                "body_speed": float(bf.get("body_speed", 0.0)),
                "yolo_shop": float(state.signals.shop_ema),
            }

            pose_hi = None if kps_f is None or kcf_f is None else (np.asarray(kps_f, dtype=np.float32)[:, :2] * (sx_hi, sy_hi), kcf_f)
            pcx, pcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            in_cashier_roi = any(
                len(cp) >= 3 and cv2.pointPolygonTest(cp, (float(pcx), float(pcy)), False) >= 0
                for cp in cashier_polys
            )
            near_shelf_roi = True  # drawn shelves rank people (alert_decision.zone_ok), they do not mute the others
            if shelf_polys:
                near_shelf_roi = False
                pad_x, pad_y = int(0.28 * max(1, x2 - x1)), int(0.28 * max(1, y2 - y1))
                test_pts = (
                    (pcx, pcy),
                    (float(x1 - pad_x), pcy),
                    (float(x2 + pad_x), pcy),
                    (pcx, float(y1 - pad_y)),
                )
                for sp in shelf_polys:
                    if len(sp) >= 3 and any(cv2.pointPolygonTest(sp, pt, False) >= 0 for pt in test_pts):
                        near_shelf_roi = True
                        break

            # --- Counter-Surveillance Head-Scan ("Etrafi Kolacan Etme", O(1) keypoints, feeds OwnItemShield too) ---
            cam_active_name = self._active_camera_name or self.config.camera_name
            head_scanning = False
            hs_mon = getattr(self, "head_scan", None)
            if hs_mon is not None and kps_f is not None and kcf_f is not None and not in_cashier_roi:
                head_scanning, hs_sweeps = hs_mon.update(cam_active_name, tid, now, kps_f, kcf_f)
                if head_scanning:
                    alert_feats["head_scan_sweeps"] = float(hs_sweeps)

            # --- Phase 1: Pose intake rule (runs whenever crisp pose OR usable wrists) ---
            rule_alert = False
            fast_snatch_alert = False
            bag_direct_alert = False
            yolo_item_box_work: Optional[Tuple[int, int, int, int]] = None
            yolo_item_side: str = "R"
            out: Dict[str, Any] = {"state": "BOS", "display_label": "Normal", "alert": False, "needs_bag_check": False, "needs_item_check": False}
            if use_pose or has_usable_wrists:
                out = state.intake.update(
                    now=now,
                    kps=kps_f,
                    confs=kcf_f,
                    bbox=bbox,
                    shelf_polys=shelf_polys,
                    cashier_polys=cashier_polys,
                    cooldown_sec=0.0 if reported_lately and cooldown_ok else wait_sec,
                    outside_min_sec=outside_min_sec,
                )
                if reported_lately:
                    state.intake.mark_external_source("L", now)
                    state.intake.mark_external_source("R", now)
                if out.get("own_returned") and not reported_lately:
                    state.own_return_suppress_until = max(state.own_return_suppress_until, now + 2.5)
                    state.own_shown_until = max(state.own_shown_until, now + 2.5)
                elif out.get("state") == "KENDINDEN" and not reported_lately:
                    state.own_shown_until = max(state.own_shown_until, now + 1.5)

                # Wire fridge / shelf / far-external grab promotion when hand began near waist/body before reaching out
                if out.get("needs_item_check"):
                    ic = out.get("item_crop_center")
                    hi_ic = (int(ic[0] * sx_hi), int(ic[1] * sy_hi)) if ic is not None else None
                    hi_bb = (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi))
                    cand_it = self._run_candidate_crop_check(hi_frame, hi_ic, hi_bb, pose_hi)
                    prev_s_now = float(state.yolo_shop_hist[-1]) if state.yolo_shop_hist else 0.0
                    if cand_it["phone"]:
                        state.intake.suppress_phone(now, duration=4.0)
                        state.phone_suppress_until = now + 4.0
                        out["alert"] = False
                        out["display_label"] = "Normal"
                    elif cand_it["item_found"] or cand_it["bag_box"] is not None or (not shelf_polys and prev_s_now >= 0.42):
                        yolo_item_side = str(out.get("active_item_side") or "R")
                        if cand_it.get("item_box") is not None:
                            ix1, iy1, ix2, iy2 = cand_it["item_box"]
                            yolo_item_box_work = (
                                int(round(ix1 / max(1e-6, sx_hi))),
                                int(round(iy1 / max(1e-6, sy_hi))),
                                int(round(ix2 / max(1e-6, sx_hi))),
                                int(round(iy2 / max(1e-6, sy_hi))),
                            )
                        state.intake.mark_external_source(yolo_item_side, now)
                        if cand_it["bag_box"] is not None:
                            bx1, by1, bx2, by2 = cand_it["bag_box"]
                            state.intake.set_episode_bag_box(
                                (
                                    int(round(bx1 / max(1e-6, sx_hi))),
                                    int(round(by1 / max(1e-6, sy_hi))),
                                    int(round(bx2 / max(1e-6, sx_hi))),
                                    int(round(by2 / max(1e-6, sy_hi))),
                                ),
                                kps_f,
                                kcf_f,
                                bbox,
                                active_side=str(out.get("active_item_side") or "R"),
                            )
                        out["state"] = "DISARDAN"
                        out["display_label"] = "Elinde"
                        state.own_shield.reset()
                        state.own_return_suppress_until = -1e9
                        state.own_shown_until = -1e9

                if out["needs_bag_check"] and now > state.phone_suppress_until:
                    state.intake.candidate_checked = True
                    state.intake.candidate_check_attempts += 1
                    state.intake.last_candidate_check_ts = now
                    bc = out["bag_crop_center"]
                    hi_bc = (int(bc[0] * sx_hi), int(bc[1] * sy_hi)) if bc is not None else None
                    hi_bb = (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi))
                    cand = self._run_candidate_crop_check(hi_frame, hi_bc, hi_bb, pose_hi)
                    if cand["phone"]:
                        state.intake.suppress_phone(now, duration=4.0)
                        state.phone_suppress_until = now + 4.0
                        out["alert"] = False
                        out["display_label"] = "Normal"
                        out["state"] = "BOS"
                    elif cand["bag_box"] is not None:
                        bx1, by1, bx2, by2 = cand["bag_box"]
                        mapped_bag = (
                            int(round(bx1 / max(1e-6, sx_hi))),
                            int(round(by1 / max(1e-6, sy_hi))),
                            int(round(bx2 / max(1e-6, sx_hi))),
                            int(round(by2 / max(1e-6, sy_hi))),
                        )
                        state.intake.set_episode_bag_box(
                            mapped_bag,
                            kps_f,
                            kcf_f,
                            bbox,
                            active_side=out.get("active_bag_side", ""),
                        )
                elif out.get("needs_bag_probe") and state.intake.candidate_bag_box is None and now > state.phone_suppress_until and (now - state.intake.last_candidate_check_ts) >= 0.70:
                    state.intake.last_candidate_check_ts = now
                    pb = out.get("bag_probe_wrist_xy")
                    hi_pb = (int(pb[0] * sx_hi), int(pb[1] * sy_hi)) if pb is not None else None
                    hi_bb = (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi))
                    cand_p = self._run_candidate_crop_check(hi_frame, hi_pb, hi_bb, pose_hi)
                    if cand_p["phone"]:
                        state.intake.suppress_phone(now, duration=4.0)
                        state.phone_suppress_until = now + 4.0
                    elif cand_p["bag_box"] is not None:
                        bx1, by1, bx2, by2 = cand_p["bag_box"]
                        mapped_bag = (
                            int(round(bx1 / max(1e-6, sx_hi))),
                            int(round(by1 / max(1e-6, sy_hi))),
                            int(round(bx2 / max(1e-6, sx_hi))),
                            int(round(by2 / max(1e-6, sy_hi))),
                        )
                        probe_side = str(out.get("bag_probe_side") or "")
                        state.intake.set_episode_bag_box(mapped_bag, kps_f, kcf_f, bbox, active_side=probe_side)
                        if probe_side:
                            state.intake.mark_direct_bag_probe(probe_side)

                fast_snatch_alert = bool(out.get("fast_snatch", False)) and cooldown_ok
                # When Cloud VLM is enabled, route 1-frame fast-snatch strictly through silent Gemini verification
                # (never emit unverified local panel alerts on fast empty-hand gestures!).
                rule_alert = bool(out["alert"]) and cooldown_ok and not (fast_snatch_alert and self.config.vlm_check_enabled)
                disp_lbl = str(out.get("display_label") or "Normal")
                pose_c = float(bf.get("hand_pocket_closeness", 0.0))
                state.pose_conceal_hist.append(1.0 if rule_alert else (0.55 if disp_lbl == "Elinde" else pose_c * 0.6))

            # --- Phase 1B: Multi-Signal Own-Item Shield (bidirectional pocket->belly/pocket cycle, phone gaze, visual patch) ---
            shield = state.own_shield.update(
                now=now,
                kps=kps_f,
                confs=kcf_f,
                bbox=bbox,
                frame=frame,
                bag_box=state.intake.candidate_bag_box,
                shelf_polys=shelf_polys,
                intake_state=str(out.get("state") or "BOS"),
                intake_own_returned=bool(out.get("own_returned")),
                reported_lately=reported_lately,
                head_scanning=head_scanning,
            )
            shield_active = bool(shield["active"] and not reported_lately)
            if shield.get("disarmed"):
                # Genuine outward/shelf reach after own-item cycle -> clear ALL own-item cool-offs & prior own_item VLM quiet window!
                state.own_return_suppress_until = -1e9
                state.own_shown_until = -1e9
                if hasattr(self, "questions") and hasattr(self.questions, "clear_person"):
                    self.questions.clear_person(cam_active_name, tid)
            elif out.get("state") == "DISARDAN" and not shield_active:
                state.own_return_suppress_until = -1e9
                state.own_shown_until = -1e9
            if shield_active:
                if float(shield["suppress_until"]) > now:
                    state.own_return_suppress_until = max(state.own_return_suppress_until, float(shield["suppress_until"]))
                state.own_shown_until = max(state.own_shown_until, now + (2.5 if shield["returned"] else 1.5))
                rule_alert = False
                fast_snatch_alert = False
                bag_direct_alert = False
                out["alert"] = False
                disp_lbl = "Kendi esyasi"
                if shield["returned"]:
                    state.shop_crop.reset()
                    state.pending_alert = None
                    state.persistent.cues.clear()
                    state.conceal_window.clear()
                    state.signals.shop_ema = min(float(state.signals.shop_ema), 0.12)

            # Insertion moment: silent while the hand (or the item in it) is only near the pocket, due once it is inside
            bag_r = state.intake.candidate_bag_box
            arrived = state.insertion.update(
                now, kps_f, kcf_f, bbox,
                own_left=not reported_lately and (shield_active or state.intake.left.state == "KENDINDEN" or state.intake.left.just_returned_own),
                own_right=not reported_lately and (shield_active or state.intake.right.state == "KENDINDEN" or state.intake.right.just_returned_own),
                bag=None if bag_r is None else tuple(float(v) for v in bag_r),
                cashier_polys=cashier_polys,
            )
            state.insertion.watch_item(hi_frame, sx_hi, sy_hi)
            inserted_now = False
            if state.insertion.check_xy is not None:
                hx, hy = state.insertion.check_xy
                seen_item = self._run_candidate_crop_check(
                    hi_frame, (int(hx * sx_hi), int(hy * sy_hi)),
                    (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi)),
                )
                inserted_now = state.insertion.note_item(
                    bool(seen_item["item_found"]), now, hi_frame, seen_item["item_box"],
                    float(seen_item.get("item_conf", 0.0)), (sx_hi, sy_hi),
                ) and arrived
                if inserted_now and self._async_temporal:
                    self._alarm_wait_until = time.time() + INSERT_WAIT_SEC
                    self._pace_video_models()

            # --- Phase 2: Continuous 2x Shoplifting Scan & Direct Bag Detection (ALL active tracks!) ---
            s_score = float(state.yolo_shop_hist[-1]) if state.yolo_shop_hist else 0.0
            n_score = float(state.yolo_norm_hist[-1]) if state.yolo_norm_hist else 0.0
            prev_s_peak = max(state.yolo_shop_hist) if state.yolo_shop_hist else 0.0
            active_cand = (
                state.shop_crop.streak > 0
                or disp_lbl == "Elinde"
                or s_score >= 0.28
                or state.signals.shop_ema >= 0.22
                or float(bf.get("hand_pocket_closeness", 0.0)) >= 0.40
                or state.intake.candidate_bag_box is not None
                or skel_prob >= 0.45
            )
            run_shop_now = False
            own_state_active = bool(
                not reported_lately
                and (
                    shield_active
                    or out.get("state") == "KENDINDEN"
                    or out.get("own_returned")
                    or now <= state.own_return_suppress_until
                )
            )
            if closer_look and not in_cashier_roi and not chest_only:
                if tid in batched_shop_scores:
                    run_shop_now = True
                    s_score, n_score = batched_shop_scores[tid]
                elif looks_left > 0 and crop_look_due(state.heavy_tick - state.crop_look_tick, active_cand, len(state.yolo_shop_hist)):
                    run_shop_now = True
                    looks_left -= 1
                    hi_bbox = (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi))
                    s_score, n_score, _ = self._run_shop_crop_check(hi_frame, hi_bbox)
                if run_shop_now:
                    state.crop_look_tick = state.heavy_tick
                    state.yolo_shop_hist.append(float(s_score))
                    state.yolo_norm_hist.append(float(n_score))
                    state.signals.shop_ema = 0.62 * state.signals.shop_ema + 0.38 * float(s_score)
                    # The model sees something being taken: then the hand does not hold the person's own item
                    # (unless OwnItemShield verified an active bidirectional pocket/body cycle or phone-gaze posture).
                    # After own item was ALREADY returned AND hand left the body, a strong concealment spike breaks cool-off so Gemini can verify!
                    post_return_new_act = (
                        shield_active
                        and state.own_shield.cycle_state == "VUCUDA_DONDU"
                        and bool(getattr(state.own_shield, "left_body_after_return", False))
                        and not shield["returned"]
                        and s_score >= 0.56
                        and n_score < 0.20
                    )
                    if post_return_new_act:
                        state.own_shield.reset()
                        state.own_return_suppress_until = -1e9
                        state.own_shown_until = -1e9
                        shield_active = False
                        own_state_active = False
                        if hasattr(self, "questions") and hasattr(self.questions, "clear_person"):
                            self.questions.clear_person(cam_active_name, tid)
                    if not shield_active:
                        if s_score >= 0.52 and n_score < 0.22:
                            state.own_return_suppress_until = -1e9
                        if out.get("state") == "KENDINDEN" and s_score >= 0.45 and n_score < 0.25:
                            state.intake.mark_external_source("R", now)
                            out["state"] = "DISARDAN"
                            disp_lbl = "Elinde"

            # Direct Bag Detection & Wrist-in-Bag Check (catches direct bag insertions even without slow shelf arc)
            if (
                now > state.phone_suppress_until
                and not in_cashier_roi
                and not chest_only
                and state.intake.candidate_bag_box is None
                and (s_score >= 0.34 or state.signals.shop_ema >= 0.26 or skel_prob >= 0.48)
                and (now - state.intake.last_candidate_check_ts) >= 0.90
            ):
                state.intake.last_candidate_check_ts = now
                w_cand = None
                if kps_f is not None and kcf_f is not None and len(kcf_f) > KP_R_WRIST:
                    for wi in (KP_R_WRIST, KP_L_WRIST):
                        if float(kcf_f[wi]) >= 0.22:
                            w_cand = (int(kps_f[wi][0]), int(kps_f[wi][1]))
                            break
                if w_cand is None:
                    w_cand = (int(pcx), int(y1 + 0.55 * max(1, y2 - y1)))
                cand_bag = self._run_candidate_crop_check(
                    hi_frame,
                    (int(w_cand[0] * sx_hi), int(w_cand[1] * sy_hi)),
                    (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi)),
                    pose_hi,
                )
                if cand_bag["phone"]:
                    state.intake.suppress_phone(now, duration=4.0)
                    state.phone_suppress_until = now + 4.0
                    rule_alert = False
                    disp_lbl = "Normal"
                elif cand_bag["bag_box"] is not None:
                    bx1, by1, bx2, by2 = cand_bag["bag_box"]
                    state.intake.set_episode_bag_box(
                        (
                            int(round(bx1 / max(1e-6, sx_hi))),
                            int(round(by1 / max(1e-6, sy_hi))),
                            int(round(bx2 / max(1e-6, sx_hi))),
                            int(round(by2 / max(1e-6, sy_hi))),
                        ),
                        kps_f,
                        kcf_f,
                        bbox,
                    )

            # Retail Shopping Basket / Cart Awareness: never confuse dropping items into an open store basket with bag theft
            torso_h_dyn = perspective_torso_height(kps_f, kcf_f, bbox)
            bf_mod = getattr(self, "basket_filter", None)
            store_basket_box = bf_mod.detect_basket_box(frame, bbox) if (bf_mod is not None and not chest_only) else None
            if store_basket_box is not None and state.intake.candidate_bag_box is not None:
                if bf_mod.boxes_overlap(store_basket_box, state.intake.candidate_bag_box, min_iou=0.22):
                    state.intake.candidate_bag_box = None
            wrist_in_store_basket = False
            if store_basket_box is not None and kps_f is not None and kcf_f is not None and len(kcf_f) > KP_R_WRIST:
                basket_pad = max(5, int(round(0.18 * torso_h_dyn)))
                for w_bk in (KP_L_WRIST, KP_R_WRIST):
                    if float(kcf_f[w_bk]) >= 0.25 and bf_mod.point_in_basket((float(kps_f[w_bk][0]), float(kps_f[w_bk][1])), store_basket_box, pad=basket_pad):
                        wrist_in_store_basket = True
                        break

            bag_box_now = state.intake.candidate_bag_box
            bag_now = False
            if (
                bag_box_now is not None
                and kps_f is not None
                and kcf_f is not None
                and len(kcf_f) > KP_R_WRIST
                and not in_cashier_roi
            ):
                bx1, by1, bx2, by2 = bag_box_now
                pad_b = max(4, int(round(0.14 * torso_h_dyn)))
                wrist_in_bag = False
                for wi in (KP_L_WRIST, KP_R_WRIST):
                    if float(kcf_f[wi]) >= 0.22:
                        wx_b, wy_b = float(kps_f[wi][0]), float(kps_f[wi][1])
                        if (bx1 - pad_b) <= wx_b <= (bx2 + pad_b) and (by1 - pad_b) <= wy_b <= (by2 + pad_b):
                            wrist_in_bag = True
                            break
                if wrist_in_bag and not shield_active and (s_score >= 0.34 or state.signals.shop_ema >= 0.26 or skel_prob >= 0.42 or out.get("state") == "DISARDAN"):
                    state.conceal_window.append(1)
                    bag_now = sum(state.conceal_window) >= 2
                    bag_direct_alert = bag_now and cooldown_ok
                else:
                    state.conceal_window.append(0)

            alert_feats["yolo_shop"] = float(s_score)
            s_peak = max(state.yolo_shop_hist) if state.yolo_shop_hist else s_score

            # --- Phase 3: Non-blocking Background R(2+1)D-18 + Multimodal Verification ---
            mm_p: Optional[float] = state.last_multimodal_prob if state.last_multimodal_prob > 0.0 else None
            t_shop = float(state.last_temporal_prob)
            t_place = float(max(list(state.temp_place_hist)[-2:])) if state.temp_place_hist else 0.0
            mm_thr = 0.63 + self.calibrator.get_threshold_offset(self._active_camera_name)
            veto_placing = False

            # Shelf -> (no till) -> exit trajectory. The person's feet point decides the zone.
            foot_pt = (float(pcx), float(y1 + 0.92 * max(1, y2 - y1)))
            in_exit_roi = any(len(ep) >= 3 and cv2.pointPolygonTest(ep, foot_pt, False) >= 0 for ep in exit_polys)
            exit_fire = self.exit_rule.update(
                self._active_camera_name,
                tid,
                now,
                at_shelf=bool(shelf_polys) and near_shelf_roi,
                in_cashier=in_cashier_roi,
                in_exit=in_exit_roi,
                evidence=max(float(state.last_temporal_prob), 0.9 * float(s_peak)),
            )
            # The temporal video model generalises best to unseen cameras, but the first-stage cues that
            # normally wake it are weak there; so anyone engaging a drawn shelf OR lingering in an aisle
            # without drawn zones gets a low-rate background check (0 ms live stall, skipped on eco).
            shelf_dwell_trigger = bool(shelf_polys) and self.exit_rule.wants_temporal(self._active_camera_name, tid, now)
            aisle_linger_trigger = (
                not in_cashier_roi
                and len(state.crop_tube) >= 8
                and (state.last_temporal_ts <= 0.0 or (now - state.last_temporal_ts) >= 1.4)
                and (skel_prob >= 0.40 or float(bf.get("body_speed", 0.0)) < 0.55)
            )
            need_mm = (
                self._profile_key != "eco"
                and not on_phone
                and len(state.crop_tube) >= 6
                # Pure chest/face-only desk shot without hips: only an insertion can alert there, so leave CPU alone.
                and (not chest_only or state.insertion.active(now))
                and (
                    rule_alert or bag_direct_alert or state.shop_crop.streak >= 1 or s_score >= 0.34
                    or skel_prob >= 0.52 or disp_lbl == "Elinde" or shelf_dwell_trigger
                    or aisle_linger_trigger or state.pending_alert is not None or state.insertion.active(now)
                )
            )
            if need_mm:
                ver = self._submit_temporal_async(state, bf, now, s_score=s_score, n_score=n_score, force=(state.last_temporal_ts <= 0.0 or inserted_now))
                mm_p = ver["mm_prob"]
                mm_thr = float(ver["mm_thr"])
                t_shop = float(ver["t_shop"])
                t_place = float(ver["t_place"])
                veto_placing = bool(ver["veto_placing"])
                alert_feats.update({"t_shop": t_shop, "t_place": t_place, "mm_prob": float(mm_p or 0.0)})

            # With two temporal models only their mean counts as sustained evidence, not the first main-model score.
            dual = bool(getattr(self.temporal_verifier, "has_second", False))
            t_mean, t_checks = state.sustained.update(
                float(now), float(t_shop) if not dual or state.second_temporal_prob is not None else 0.0
            )
            # Staff verdicts on similar movements: less evidence for one like a confirmed theft here, more for one like a
            # false alert in `_raise_alert`, where the act itself is compared and not what came before it.
            learned = min(0.0, self.calibrator.memory.shift(self._active_camera_name, state.last_emb_512))
            t_mean = max(0.0, t_mean - learned) if t_checks else t_mean
            dec_in = DecisionInputs(
                now=float(now), s_score=float(s_score) - learned, n_score=float(n_score), s_peak=float(s_peak) - learned,
                shop_ema=float(state.signals.shop_ema) - learned, hist_len=len(state.yolo_shop_hist),
                t_shop=float(t_shop) - learned if t_shop > 0.0 else 0.0, t_place=float(t_place),
                mm_p=None if mm_p is None else float(mm_p) - learned, learned=learned,
                mm_thr=float(mm_thr), veto_placing=bool(veto_placing), rule_alert=bool(rule_alert),
                bag_alert=bool(bag_direct_alert), skel_prob=float(skel_prob), skel_hard_neg=bool(skel_hard_neg),
                run_shop_now=bool(run_shop_now), cooldown_ok=bool(cooldown_ok),
                phone_ok=bool(now > state.phone_suppress_until),
                own_ok=bool(not shield_active and now > state.own_return_suppress_until),
                in_cashier=bool(in_cashier_roi), near_shelf=bool(near_shelf_roi),
                sensitivity=float(self.config.sensitivity), conf_t=self._temporal_confirm_threshold(),
                t_mean=t_mean, t_checks=t_checks, t_dual=dual, height_frac=(y2 - y1) / float(max(1, fh)),
                inserted=state.insertion.active(now), item_gone=state.insertion.item_gone,
                alarm_ok=state.insertion.known < 2, note_ok=state.insertion.known < 1,
                arrived=bool(inserted_now and state.insertion.event_sure), bag_now=bool(bag_now),
                hand_there=state.insertion.hand_there(),
                only_approach=state.insertion.hands_free(now), closeup=bool(closeup),
                hips_seen=hips_seen,
                covered=covered_share(box, (b for j, b in enumerate(xyxy_list) if j != i)),
            )
            if hands_matter(dec_in):
                dec_in.empty_hands = self.hand_watch.empty(self._active_camera_name, tid, now)
            eff_mm_thr = effective_mm_threshold(mm_thr)
            state.acts.update(dec_in)
            _, ep_ema_thr = visual_thresholds(self.config.sensitivity)
            ep_hand_inside = bool(
                dec_in.inserted
                or dec_in.bag_now
                or out.get("state") == "GIZLI"
                or state.intake.left.state == "GIZLI"
                or state.intake.right.state == "GIZLI"
            )
            ep_shelf_reach = bool(
                out.get("state") == "DISARDAN"
                or (near_shelf_roi and float(getattr(state.intake, "outside_duration", 0.0)) >= 0.25)
            )
            if state.episode.update(
                now,
                hand_inside=ep_hand_inside,
                active_cue=bool(dec_in.bag_now or state.signals.shop_ema >= ep_ema_thr),
                shelf_reach=ep_shelf_reach,
            ):
                # Hands cleanly exited pocket/bag and settled -> re-arm repeat shelf sweep, item-vanish & departure checks
                cam_ep_name = self._active_camera_name or self.config.camera_name
                self.shelf_sweep.reset_track(cam_ep_name, tid)
                iv_det = getattr(self, "item_vanish", None)
                if iv_det is not None:
                    iv_det.reset_track(cam_ep_name, tid)
                obj_tr = getattr(self, "object_tracker", None)
                if obj_tr is not None:
                    obj_tr.reset_track(cam_ep_name, tid)
                for _rst_attr in ("garment_bulge", "head_scan", "risk_aggregator", "open_bag_drop", "package_tamper", "grab_and_run", "waist_crouch"):
                    _rst_obj = getattr(self, _rst_attr, None)
                    if _rst_obj is not None:
                        _rst_obj.reset_track(cam_ep_name, tid)
                state.departure_vlm_checked = False
                state.pinned_shelf_vlm_frame = None
            alert_trigger = select_trigger(dec_in, state.shop_crop)
            first_trigger = alert_trigger
            if alert_trigger == "pose_rule":
                det_conf = max(0.76, self.calibrator.adjust_score(float(max(det_conf, float(mm_p or 0.0), s_score, skel_prob)), alert_feats))
            elif alert_trigger == "bag_rule":
                det_conf = max(0.78, self.calibrator.adjust_score(float(max(s_score, state.signals.shop_ema, float(mm_p or 0.0), skel_prob)), alert_feats))
            elif alert_trigger in ("visual_hit", "visual_sustained"):
                det_conf = max(0.70, self.calibrator.adjust_score(float(max(s_score, s_peak, state.signals.shop_ema, float(mm_p or 0.0))), alert_feats))
            elif alert_trigger == "multimodal":
                det_conf = self.calibrator.adjust_score(float(mm_p or 0.72), alert_feats)
            is_alert = bool(alert_trigger)
            if is_alert:
                disp_lbl = ALERT_MESSAGE

            alert_reason = ALERT_MESSAGE
            if not is_alert and exit_fire is not None and cooldown_ok and now > state.phone_suppress_until:
                det_conf = max(0.70, self.calibrator.adjust_score(float(exit_fire["evidence"]), alert_feats))
                alert_feats.update({"exit_evidence": float(exit_fire["evidence"]), "exit_shelf_dwell": float(exit_fire["shelf_dwell_sec"])})
                is_alert = True
                disp_lbl = ALERT_MESSAGE
                alert_reason = EXIT_ALERT_MESSAGE
                alert_trigger = "exit_without_checkout"

            # Temporal confirmation (tuned with eval_false_alarms.py + tune_alert_rules.py: with the
            # head-finetuned temporal model, 60 normal / 60 theft clips: normal alerts 72% -> 13%,
            # theft 100% -> 90%). See alert_decision.temporal_confirm.
            confirm = temporal_confirm(
                dec_in, alert_trigger if is_alert else "", float(det_conf), state.pending_alert,
                adjust_score=lambda x, feats=alert_feats: self.calibrator.adjust_score(x, feats),
            )
            if is_alert and not confirm.trigger:
                disp_lbl = "Elinde"
            elif confirm.trigger and not is_alert:
                disp_lbl = ALERT_MESSAGE
            is_alert = bool(confirm.trigger)
            unconfirmed = first_trigger if not confirm.trigger else ""
            alert_trigger = confirm.trigger
            det_conf = confirm.conf
            state.pending_alert = confirm.pending
            told_before = state.persistent.last_fired
            lasting = state.persistent.update(dec_in, unconfirmed, state.acts.again(now)) if not is_alert else ""
            doubt = not is_alert and state.persistent.doubt and not chest_only and not state.last_look
            if lasting:
                is_alert = True
                alert_trigger = lasting
                det_conf = max(0.60, min(0.75, self.calibrator.adjust_score(max(float(s_peak), float(mm_p or 0.0)), alert_feats)))
                disp_lbl = ALERT_MESSAGE
            if chest_only:
                is_alert, alert_trigger, lasting, state.pending_alert = False, "", "", None
            moment = insertion_suspected(dec_in)
            if insertion_confirmed(dec_in):
                moment = True
                is_alert, alert_trigger, lasting = True, INSERT_TRIGGER, ""
                det_conf = max(0.75, self.calibrator.adjust_score(max(float(t_shop), float(mm_p or 0.0), det_conf if not closeup else 0.0), alert_feats))
                disp_lbl = ALERT_MESSAGE
            elif not is_alert and moment:
                is_alert, alert_trigger, lasting = True, INSERT_LEAN_TRIGGER, INSERT_LEAN_TRIGGER  # `Held.weak`
                det_conf = max(0.60, min(0.75, self.calibrator.adjust_score(
                    max(float(t_shop), float(mm_p or 0.0), float(s_peak) if inserted_now else 0.0), alert_feats)))
                disp_lbl = ALERT_MESSAGE  # the event stays open: if the second model agrees a moment later the phone still rings
            # Evidence may keep growing after a panel alert; its cooldown must not hold back the phone alarm.
            elif held_back(dec_in, alert_trigger):
                is_alert, alert_trigger, lasting = False, "", ""
                disp_lbl = "Elinde"
            elif not chest_only and not dec_in.only_approach and phone_escalation(
                dec_in, state.last_alarm_time, episode_ready=state.episode.is_consecutive_episode(now)
            ):
                if not is_alert:
                    is_alert = True
                    alert_trigger = SUSTAINED_TRIGGER
                    det_conf = max(0.70, self.calibrator.adjust_score(float(t_mean), alert_feats))
                    disp_lbl = ALERT_MESSAGE

            held: Optional[Held] = None
            if shield_active and not reported_lately:
                is_alert, doubt, alert_trigger, lasting, state.pending_alert = False, False, "", "", None
                disp_lbl = "Kendi esyasi"
            doubt = doubt and not is_alert and self.clip_checks.spare(time.time())
            if doubt:
                alert_trigger = lasting = DOUBT_TRIGGER
                det_conf = max(0.60, min(0.75, self.calibrator.adjust_score(max(float(s_peak), float(mm_p or 0.0)), alert_feats)))
            # Guarantee the exact trigger/concealment moment frame is present in vlm_tube for Gemini
            if (is_alert or doubt or rule_alert or fast_snatch_alert or bag_direct_alert or inserted_now) and self.config.vlm_check_enabled and (now - state.last_vlm_sample_ts) >= 0.05:
                try:
                    ex1_t, ey1_t, ex2_t, ey2_t = expand_box_2x(bbox, fw, fh)
                    hx1_t = max(0, min(rw - 1, int(ex1_t * sx_hi)))
                    hy1_t = max(0, min(rh - 1, int(ey1_t * sy_hi)))
                    hx2_t = max(hx1_t + 1, min(rw, int(ex2_t * sx_hi)))
                    hy2_t = max(hy1_t + 1, min(rh, int(ey2_t * sy_hi)))
                    tcrop = hi_frame[hy1_t:hy2_t, hx1_t:hx2_t]
                    if tcrop.size > 0:
                        th_t, tw_t = tcrop.shape[:2]
                        if max(th_t, tw_t) > 512:
                            sc_t = 512.0 / float(max(th_t, tw_t))
                            tcrop = cv2.resize(tcrop, (max(16, int(tw_t * sc_t)), max(16, int(th_t * sc_t))), interpolation=cv2.INTER_AREA)
                        else:
                            tcrop = tcrop.copy()
                        seen_heads = heads_in(heads, (hx1_t, hy1_t, hx2_t, hy2_t), tcrop.shape[:2])
                        state.vlm_tube.append((float(now), tcrop, None, None, None, seen_heads))
                        state.last_vlm_sample_ts = now
                except Exception:
                    pass
            # Anchor exact wall-clock concealment timestamp so evidence clips are ALWAYS centered on the theft moment
            wall_now = time.time()
            if (
                not shield_active
                and not in_cashier_roi
                and (
                    rule_alert
                    or bag_direct_alert
                    or bag_now
                    or inserted_now
                    or out.get("state") == "GIZLI"
                    or (float(s_score) >= 0.50 and (wall_now - float(state.last_conceal_wall_ts) > 4.0 or float(s_score) >= float(state.last_conceal_peak_score)))
                )
            ):
                state.last_conceal_wall_ts = wall_now
                state.last_conceal_peak_score = max(float(s_score), float(t_shop))

            anchor_wall_ts = (
                float(state.last_conceal_wall_ts)
                if (state.last_conceal_wall_ts > 0.0 and 0.0 <= (wall_now - float(state.last_conceal_wall_ts)) <= 15.0)
                else wall_now
            )
            now_seen = {  # of the alert, if there is one
                "frame": frame, "bbox": bbox, "kps": kps_f, "confs": kcf_f, "bag_box": state.intake.candidate_bag_box,
                "at": anchor_wall_ts, "tube": list(state.crop_tube),
                "vlm_tube": list(state.vlm_tube) or list(state.crop_tube),
                "spare": state.last_emb_512,
            }
            if is_alert or doubt:
                alert_feats.update({
                    "raw_conf": det_conf, "trigger": alert_trigger,
                    "t_shop": float(t_shop), "t_place": float(t_place), "s_peak": float(s_peak),
                    "shop_ema": float(state.signals.shop_ema), "skel_prob": float(skel_prob),
                    "pose_rule": float(bool(rule_alert)), "bag_rule": float(bool(bag_direct_alert)),
                    "in_exit": float(bool(in_exit_roi)), "t_mean": float(t_mean), "t_checks": float(t_checks),
                    "t_dual": float(dual),
                })
                held = Held(float(now), alert_trigger, lasting, dec_in, moment, {
                    **now_seen, "confidence": det_conf, "reason": alert_reason, "track_id": tid, "calib_features": alert_feats,
                    "camera_name": self._active_camera_name or self.config.camera_name, "camera": self.camera,
                    "co_present_tids": sorted(t for t in on_screen if t != tid),
                })
            if doubt:
                self._wonder(state, held)
                held, alert_trigger, lasting = None, "", ""
            if state.last_look.open is not None:  # goes out when the item disappears, with the picture of that moment
                state.last_look.open.alert.update(self._keep_picture(now_seen), before=None)
            # Keep LastLook empty-hand / own-item guard active on pose/bag cues so empty hands never false-alarm!
            sure = alert_trigger == "exit_without_checkout" or sustained_evidence(t_mean, t_checks, dec_in.conf_t, dual)
            if held is not None and self.hand_states.works and not sure:
                state.persistent.last_fired = told_before
                self._hold_alert(state, held)
                is_alert, held, disp_lbl = False, None, "Elinde"
            elif state.pending_alert is not None or dec_in.inserted or state.shop_crop.streak >= 1:
                self.hand_states.ask_ahead(state.hands, now)

            if self._signal_trace is not None:
                # Offline rule tuning (night_trainer/replay_alert_rules.py): exact decision inputs.
                self._signal_trace.append({
                    **dec_in.as_trace(), "tid": int(tid), "first_trigger": first_trigger, "trigger": alert_trigger,
                })

            if not is_alert:
                if now < state.own_shown_until:
                    disp_lbl = "Kendi esyasi"
                elif disp_lbl == "Normal" and (state.shop_crop.streak >= 1 or s_score >= 0.35 or (mm_p is not None and mm_p >= eff_mm_thr - 0.14)):
                    disp_lbl = "Elinde"
                elif now <= state.own_return_suppress_until and out.get("own_returned"):
                    disp_lbl = "Kendi esyasi"

            # Record true continuous suspicion telemetry (matches live HUD & Admin Video Lab identically)
            state.last_person_score = float(min(0.99, max(
                float(det_conf) if is_alert else 0.0,
                float(s_score),
                float(state.signals.shop_ema),
                float(mm_p or 0.0),
                float(t_shop),
                float(skel_prob) * 0.85,
            )))
            state.suspicion_score = max(state.suspicion_score * 0.7, state.last_person_score)

            # 4) Lightweight O(1) Fall / Faint Detection (aspect ratio + head drop + stillness)
            is_fall_alert = False
            is_fallen = False
            if self.config.fall_detection_enabled:
                if self._fall_trace is not None:
                    # Offline fall-rule tuning (night_trainer/replay_fall_rules.py): exact FallDetector inputs.
                    self._fall_trace.append({
                        "tid": int(tid), "now": round(float(now), 3), "bbox": [int(v) for v in bbox], "fs": [int(fh), int(fw)],
                        "kps": None if kps_f is None else np.round(np.asarray(kps_f, dtype=np.float32), 1).tolist(),
                        "kcf": None if kcf_f is None else np.round(np.asarray(kcf_f, dtype=np.float32), 3).tolist(),
                    })
                fall_res = self.fall_detector.update(tid, bbox, (fh, fw), now, kps=kps_f, confs=kcf_f)
                is_fall_alert = bool(fall_res["alert"])
                is_fallen = bool(fall_res["fallen"])

            # Only paint the live box RED & trigger alarm light/focus once an alert is ACTUALLY confirmed & emitted
            # (never flash red/orange warning or ODAK ring before Cloud Gemini VLM verifies!).
            confirmed_red = (is_alert and not self.config.vlm_check_enabled) or now < state.alert_shown_until
            if not confirmed_red and now < state.own_shown_until:
                disp_lbl = "Kendi esyasi"
            if is_fall_alert:
                color = (40, 40, 255)
                label = f"ID:{tid} | DUSME / BAYILMA!"
            elif is_fallen:
                color = (40, 40, 255)
                label = f"ID:{tid} | YERDE HAREKETSIZ"
            elif confirmed_red:
                color = (0, 140, 255)
                label = f"ID:{tid} | {ALERT_MESSAGE} (%{int(det_conf * 100)})"
            elif disp_lbl == "Kendi esyasi":
                color = (140, 200, 140)
                label = f"ID:{tid} | Kendi esyasi"
            elif is_alert and self.config.vlm_check_enabled:
                # Silent verification while Gemini checks: no warning light/flash if Gemini says own_item!
                color = (60, 210, 110)
                label = f"ID:{tid}"
            elif disp_lbl == "Elinde":
                color = (0, 190, 255)
                label = f"ID:{tid} | Elinde"
            else:
                color = (60, 210, 110)
                label = f"ID:{tid}"

            # Holding something, or waiting on silent Gemini verification, is not worth a warning light: only a confirmed alert is.
            show_alert = confirmed_red
            detailed = self.config.overlay_style == "detayli"
            silent_vlm_pending = bool(is_alert and self.config.vlm_check_enabled and not confirmed_red)
            overlay_state = (
                "alert"
                if (show_alert or is_fallen)
                else ("suspicious" if (disp_lbl == "Elinde" and detailed and not silent_vlm_pending) else "normal")
            )
            overlay_status = (
                "DUSME / BAYILMA!"
                if is_fallen
                else (ALERT_MESSAGE if show_alert else ("Normal" if silent_vlm_pending else disp_lbl))
            )
            # Crowd visual declutter: when 8-50+ shoppers are on camera, do NOT draw skeletons/hands on
            # every normal shopper — keep normal shoppers as calm minimal boxes and highlight only active suspects.
            total_people_vis = len(person_order)
            hide_crowd_visual = bool(
                overlay_state == "normal"
                and not is_fallen
                and not show_alert
                and (total_people_vis >= 12 or (total_people_vis >= 8 and rank_idx >= 4))
            )
            if hide_crowd_visual:
                draw_crowd_person(annotated, bbox, "")
            else:
                draw_person_overlay(
                    annotated,
                    bbox=bbox,
                    track_id=tid,
                    activity_label="Normal" if silent_vlm_pending else disp_lbl,
                    status_label=overlay_status,
                    alert_state=overlay_state,
                    mask=None,
                    kps=kps_f if self.config.draw_skeleton else None,
                    confs=kcf_f if self.config.draw_skeleton else None,
                    pocket_box=state.intake.candidate_bag_box,
                )
            zone_people.append((tid, bbox, kps_f, kcf_f))
            propagator_items.append(
                {
                    "track_id": tid,
                    "bbox": bbox,
                    "label": "" if hide_crowd_visual else label,
                    "color": color,
                    "confirmed": show_alert or is_fallen,
                    "crowd_visual": hide_crowd_visual,
                    "overlay": None
                    if hide_crowd_visual
                    else {
                        "activity": "Normal" if silent_vlm_pending else disp_lbl,
                        "status": overlay_status,
                        "state": overlay_state,
                        "kps": None if kps_f is None else np.asarray(kps_f, dtype=np.float32).copy(),
                        "kcf": None if kcf_f is None else np.asarray(kcf_f, dtype=np.float32).copy(),
                        "pocket": state.intake.candidate_bag_box,
                    },
                }
            )

            # Focus circle & Auto-Crop Zoom priority selection (+ Multi-Focus list ONLY for real confirmed/emergency alerts;
            # never draw flickering yellow TAKIP brackets on normal/holding shoppers!)
            if self.config.focus_zoom_enabled:
                if is_fall_alert:
                    self._focus_until[self._active_camera_name, tid] = now + 5.0
                if confirmed_red or is_fall_alert or now < self._focus_until.get((self._active_camera_name, tid), 0.0):
                    tag_m = "ACIL ODAK" if is_fallen else "ODAK"
                    focus_candidate = (tid, bbox, kps_f, kcf_f, state.intake.candidate_bag_box, tag_m)
                    multi_focus_items.append((tid, bbox, tag_m))
                elif disp_lbl == "Elinde" and not silent_vlm_pending and detailed:
                    if focus_candidate is None:
                        focus_candidate = (tid, bbox, kps_f, kcf_f, state.intake.candidate_bag_box, "TAKIP")

            # --- Upgrade #4: "Shelf Reach -> Hand to Waist/Pocket/Bag" physical chain tracker ---
            if now < state.shelf_reach_ts:
                state.shelf_reach_ts = -1e9
            wrist_in_shelf = False
            wrist_at_waist = False
            bw_p, bh_p = float(max(1, x2 - x1)), float(max(1, y2 - y1))
            if kps_f is not None and kcf_f is not None and len(kcf_f) > KP_R_WRIST:
                for w_idx in (KP_L_WRIST, KP_R_WRIST):
                    if float(kcf_f[w_idx]) >= 0.30:
                        wx_p, wy_p = float(kps_f[w_idx][0]), float(kps_f[w_idx][1])
                        if shelf_polys and any(len(sp) >= 3 and cv2.pointPolygonTest(sp, (wx_p, wy_p), False) >= 0 for sp in shelf_polys):
                            wrist_in_shelf = True
                            state.in_shelf_ts = now
                        if (x1 + 0.08 * bw_p) <= wx_p <= (x2 - 0.08 * bw_p) and (y1 + 0.30 * bh_p) <= wy_p <= (y1 + 0.86 * bh_p):
                            wrist_at_waist = True
            if (
                not in_cashier_roi
                and not on_phone
                and dec_in.own_ok
                and (
                    out.get("state") == "DISARDAN"
                    or wrist_in_shelf
                    or (near_shelf_roi and float(getattr(state.intake, "outside_duration", 0.0)) >= 0.12)
                )
            ):
                state.shelf_reach_ts = now
            hand_to_waist_or_bag = bool(
                dec_in.inserted
                or dec_in.hand_there
                or dec_in.bag_now
                or wrist_at_waist
                or out.get("state") == "GIZLI"
            )
            shelf_reach_conceal = bool(
                (0.05 <= (now - state.shelf_reach_ts) <= 5.0)
                and hand_to_waist_or_bag
                and not in_cashier_roi
                and not on_phone
                and dec_in.own_ok
                and not chest_only
            )

            h_in_l = bool(state.intake.left.state == "GIZLI" or dec_in.bag_now or (dec_in.inserted and state.intake.left.state != "BOS"))
            h_in_r = bool(state.intake.right.state == "GIZLI" or dec_in.bag_now or (dec_in.inserted and state.intake.right.state != "BOS"))

            # --- Persistent Object-in-Hand Tracker v2.0 (own-item aware, fast 1x->multiscale, floor-drop veto) ---
            object_conceal_triggered = False
            obj_holding_now = False
            obj_own_holding = False
            obj_hold_sec = 0.0
            own_orig_l = bool(not reported_lately and (shield_active or state.intake.left.state == "KENDINDEN" or state.intake.left.in_own_ready or state.intake.left.just_returned_own))
            own_orig_r = bool(not reported_lately and (shield_active or state.intake.right.state == "KENDINDEN" or state.intake.right.in_own_ready or state.intake.right.just_returned_own))
            obj_tr = getattr(self, "object_tracker", None)
            if obj_tr is not None and kps_f is not None and kcf_f is not None and not chest_only:
                obj_upd = obj_tr.update(
                    cam_active_name,
                    tid,
                    now,
                    frame,
                    bbox,
                    kps_f,
                    kcf_f,
                    bag_box=state.intake.candidate_bag_box,
                    yolo_item_box=yolo_item_box_work,
                    yolo_item_side=yolo_item_side,
                    hand_inside_l=h_in_l,
                    hand_inside_r=h_in_r,
                    own_origin_l=own_orig_l,
                    own_origin_r=own_orig_r,
                    shelf_polys=shelf_polys,
                    eligible=bool(not in_cashier_roi and not on_phone and dec_in.own_ok and not shield_active),
                )
                obj_holding_now = bool(obj_upd.holding_item)
                obj_own_holding = bool(obj_upd.holding_own_item or obj_upd.own_item_returned)
                obj_hold_sec = float(obj_upd.max_hold_sec)
                if obj_upd.own_item_returned and not reported_lately:
                    state.own_return_suppress_until = max(state.own_return_suppress_until, now + 2.5)
                    state.own_shown_until = max(state.own_shown_until, now + 2.5)
                elif obj_upd.holding_own_item and not reported_lately:
                    state.own_shown_until = max(state.own_shown_until, now + 1.5)
                if obj_upd.holding_item:
                    state.item_state.has_item = True
                if obj_upd.placed_back:
                    alert_feats["obj_placed_back"] = 1.0
                if obj_upd.dropped_floor:
                    alert_feats["obj_dropped_floor"] = 1.0
                if obj_upd.concealment is not None and not shield_active:
                    object_conceal_triggered = True
                    alert_feats["obj_tracked_conceal"] = 1.0
                    alert_feats["obj_conceal_conf"] = float(obj_upd.concealment.confidence)
                    alert_feats["obj_frames_tracked"] = float(obj_upd.concealment.frames_tracked)
                # Object tracking runs 100% internally for theft detection; skip drawing raw AI-tick-only
                # yellow item boxes/trails onto live preview so yellow sticks never flicker on/off between frames.

            own_clear_all = bool(dec_in.own_ok and not own_state_active and not shield_active and not obj_own_holding and not wrist_in_store_basket)
            if not own_clear_all:
                shelf_reach_conceal = False
                if wrist_in_store_basket or shield_active:
                    object_conceal_triggered = False

            # --- Garment & Bag Bulge / Volume Delta Detector (Winter Coats & Backpacks) ---
            bulge_triggered = False
            bulge_baseline_frame = None
            gb_mon = getattr(self, "garment_bulge", None)
            if gb_mon is not None and self.config.vlm_check_enabled and not chest_only:
                latest_vf = state.vlm_tube[-1] if len(state.vlm_tube) > 0 else None
                bulge_ev = gb_mon.update(
                    cam_active_name,
                    tid,
                    now,
                    bbox,
                    bag_box=state.intake.candidate_bag_box,
                    had_shelf_interaction=bool(getattr(state, "had_shelf_interaction", False)),
                    latest_vlm_frame=latest_vf,
                    eligible=bool(not in_cashier_roi and not on_phone and own_clear_all),
                )
                if bulge_ev is not None:
                    bulge_triggered = True
                    bulge_baseline_frame = bulge_ev.baseline_frame
                    alert_feats["bulge_ratio"] = float(bulge_ev.ratio)

            # --- Open-Carry Walk-Out Detector & Cashier Payment Clearance ---
            walkout_triggered = False
            checkout_cleared = False
            wo_mon = getattr(self, "walkout_monitor", None)
            if wo_mon is not None and not chest_only:
                wo_ev, checkout_cleared = wo_mon.update(
                    cam_active_name,
                    tid,
                    now,
                    bbox,
                    (fh, fw),
                    in_cashier=bool(in_cashier_roi),
                    in_exit_zone=bool(in_exit_roi),
                    holding_item=obj_holding_now,
                    hold_sec=obj_hold_sec,
                    had_shelf_interaction=bool(getattr(state, "had_shelf_interaction", False)),
                )
                if checkout_cleared and hasattr(self, "cross_camera"):
                    self.cross_camera.mark_cashier_visit(cam_active_name, tid)
                if wo_ev is not None and own_clear_all and self.config.vlm_check_enabled and (obj_holding_now or bool(exit_polys)):
                    walkout_triggered = True
                    alert_feats["walkout_hold_sec"] = float(wo_ev.hold_sec)

            # --- Advanced Retail Loss-Prevention Micro-Engines (Open-Bag Drop, Consumption/Ripping, Grab-and-Run) ---
            had_shelf_or_item = bool(
                getattr(state, "had_shelf_interaction", False)
                or obj_holding_now
                or (0.0 <= (now - state.shelf_reach_ts) <= 8.0)
            )
            open_bag_drop_triggered = False
            obd_mon = getattr(self, "open_bag_drop", None)
            if obd_mon is not None and self.config.vlm_check_enabled and kps_f is not None and kcf_f is not None and not chest_only:
                obd_ev = obd_mon.update(
                    cam_active_name,
                    tid,
                    now,
                    kps_f,
                    kcf_f,
                    bag_box=state.intake.candidate_bag_box,
                    had_shelf_or_item=had_shelf_or_item,
                    eligible=bool(not in_cashier_roi and not on_phone and own_clear_all and not checkout_cleared),
                )
                if obd_ev is not None:
                    open_bag_drop_triggered = True
                    alert_feats["open_bag_drop_conf"] = float(obd_ev.confidence)

            consume_or_tamper_kind = ""
            pt_mon = getattr(self, "package_tamper", None)
            if pt_mon is not None and self.config.vlm_check_enabled and kps_f is not None and kcf_f is not None and not chest_only:
                pt_ev = pt_mon.update(
                    cam_active_name,
                    tid,
                    now,
                    bbox,
                    kps_f,
                    kcf_f,
                    had_shelf_or_item=had_shelf_or_item,
                    on_phone=bool(on_phone),
                    eligible=bool(not in_cashier_roi and own_clear_all and not checkout_cleared),
                )
                if pt_ev is not None:
                    consume_or_tamper_kind = str(pt_ev.kind)
                    alert_feats["consume_tamper_sec"] = float(pt_ev.duration_sec)

            grab_and_run_triggered = False
            gar_mon = getattr(self, "grab_and_run", None)
            if gar_mon is not None and self.config.vlm_check_enabled and not chest_only and own_clear_all:
                gar_ev = gar_mon.update(
                    cam_active_name,
                    tid,
                    now,
                    bbox,
                    had_shelf_or_item=had_shelf_or_item,
                    checkout_cleared=bool(checkout_cleared),
                    in_cashier=bool(in_cashier_roi),
                )
                if gar_ev is not None:
                    grab_and_run_triggered = True
                    alert_feats["sprint_bh_sec"] = float(gar_ev.speed_bh_per_sec)
                    alert_feats["sprint_accel"] = float(gar_ev.accel_ratio)

            waist_or_crouch_kind = ""
            wc_mon = getattr(self, "waist_crouch", None)
            if wc_mon is not None and self.config.vlm_check_enabled and not chest_only:
                wc_ev = wc_mon.update(
                    cam_active_name,
                    tid,
                    now,
                    bbox,
                    kps_f,
                    kcf_f,
                    had_shelf_or_item=had_shelf_or_item,
                    near_shelf=bool(near_shelf_roi),
                    eligible=bool(not in_cashier_roi and not on_phone and own_clear_all and not checkout_cleared),
                )
                if wc_ev is not None:
                    waist_or_crouch_kind = str(wc_ev.kind)
                    alert_feats["waist_crouch_sec"] = float(wc_ev.duration_sec)

            # --- Booster #2: Class-Agnostic Item-in-Hand Vanish Detector (work_frame for 3x speed) ---
            item_vanish_triggered = False
            iv_mon = getattr(self, "item_vanish", None)
            if iv_mon is not None and self.config.vlm_check_enabled and kps_f is not None and kcf_f is not None and not chest_only and own_clear_all:
                vanish_ev = iv_mon.update(
                    cam_active_name,
                    tid,
                    now,
                    frame,
                    bbox,
                    kps_f,
                    kcf_f,
                    hand_inside_l=h_in_l,
                    hand_inside_r=h_in_r,
                    eligible=bool(not in_cashier_roi and not on_phone and own_clear_all),
                )
                if vanish_ev is not None:
                    item_vanish_triggered = True
                    alert_feats["item_vanish_score"] = float(vanish_ev.vanish_score)

            # --- Upgrade #2: Overhead / Distant & Steep-Angle Ceiling CCTV Behavioral VLM Trigger ---
            # Detects top-down/distant shelf dwell + internal torso tuck motion + departure when wrists are occluded.
            # NEVER fires a raw local alarm; only nominates a silent Cloud VLM check (`overhead_conceal`).
            is_distant_person = ((y2 - y1) / float(max(1, fh))) < 0.34
            is_steep_occluded_angle = (not closeup) and (max_wrist_cf < 0.28) and ((y2 - y1) < int(fh * 0.48))
            overhead_triggered = False
            overhead_score = 0.0
            ov_mon = getattr(self, "overhead_monitor", None)
            if ov_mon is not None and (is_distant_person or is_steep_occluded_angle) and self.config.vlm_check_enabled and not chest_only and own_clear_all:
                hi_pbox_ov = (
                    max(0, int(x1 * sx_hi)),
                    max(0, int(y1 * sy_hi)),
                    min(rw, int(x2 * sx_hi)),
                    min(rh, int(y2 * sy_hi)),
                )
                ov_cue = ov_mon.update(
                    cam_active_name,
                    tid,
                    now,
                    hi_frame,
                    hi_pbox_ov,
                    bbox,
                    (fh, fw),
                    kps_f,
                    kcf_f,
                    near_shelf=bool(near_shelf_roi),
                    in_cashier=bool(in_cashier_roi),
                    on_phone=bool(on_phone),
                )
                if ov_cue.triggered:
                    overhead_triggered = True
                    overhead_score = float(ov_cue.score)
                    alert_feats["overhead_score"] = overhead_score
                    alert_feats["overhead_dwell"] = float(ov_cue.dwell_sec)
                    alert_feats["overhead_burst"] = float(ov_cue.torso_burst)

            # --- Upgrade #4: Shelf-Item Disappearance Detector ('Raf Eksilme Dedektoru') ---
            shelf_delta_triggered = False
            if sd_det is not None and shelf_delta_grid is not None and self.config.vlm_check_enabled and not chest_only and own_clear_all:
                sd_hit, sd_frac = sd_det.check_shopper(
                    cam_active_name,
                    tid,
                    now,
                    shelf_delta_grid,
                    bbox,
                    (fh, fw),
                    in_cashier=bool(in_cashier_roi),
                )
                if sd_hit:
                    shelf_delta_triggered = True
                    alert_feats["shelf_delta_frac"] = float(sd_frac)

            # Mark shelf/aisle interaction so Departure & Advanced Detectors catch unlabeled displays too
            if (
                not in_cashier_roi
                and not on_phone
                and own_clear_all
                and (
                    out.get("state") == "DISARDAN"
                    or wrist_in_shelf
                    or (bool(shelf_polys) and near_shelf_roi)
                    or obj_holding_now
                    or bool(state.item_state.has_item)
                    or item_vanish_triggered
                    or overhead_triggered
                    or shelf_delta_triggered
                    or float(s_score) >= 0.42
                )
            ):
                state.had_shelf_interaction = True

            # Upgrade #2: End-of-Dwell / Departure Final VLM Rescue for distant shoppers
            departure_triggered = False
            if is_distant_person and self.config.vlm_check_enabled and not is_alert and not chest_only and not in_cashier_roi and own_clear_all:
                if should_trigger_departure_check(
                    bbox=bbox,
                    frame_shape=(fh, fw),
                    now=now,
                    first_seen=float(state.first_seen),
                    last_vlm_rescue_ts=float(state.last_vlm_rescue_ts),
                    had_shelf_interaction=bool(getattr(state, "had_shelf_interaction", False)),
                    departure_vlm_checked=bool(getattr(state, "departure_vlm_checked", False)),
                    vlm_tube_len=len(state.vlm_tube),
                    shelf_reach_ts=float(state.shelf_reach_ts),
                    path=state.path,
                ):
                    departure_triggered = True
                    state.departure_vlm_checked = True

            # Pin the earliest shelf-grab frame (up to 14s) so Gemini always sees BEFORE (grab) + AFTER (conceal)
            if (
                self.config.vlm_check_enabled
                and len(state.vlm_tube) > 0
                and (out.get("state") == "DISARDAN" or wrist_in_shelf or near_shelf_roi)
                and not in_cashier_roi
            ):
                pinned = getattr(state, "pinned_shelf_vlm_frame", None)
                if pinned is None or not isinstance(pinned, tuple) or (now - float(pinned[0])) > 14.0:
                    state.pinned_shelf_vlm_frame = state.vlm_tube[-1]

            # --- Feature #4: Organized Bulk Shelf-Sweep Tracker (>= 3 rapid shelf->body/bag cycles in 8s) ---
            shelf_reach_now = bool(
                not in_cashier_roi
                and not on_phone
                and own_clear_all
                and (
                    out.get("state") == "DISARDAN"
                    or wrist_in_shelf
                    or (near_shelf_roi and float(getattr(state.intake, "outside_duration", 0.0)) >= 0.30)
                )
            )
            sweep_ev = self.shelf_sweep.update(
                cam_active_name,
                tid,
                now,
                shelf_reach_active=shelf_reach_now,
                conceal_touch=hand_to_waist_or_bag,
                eligible=bool(not in_cashier_roi and not on_phone and own_clear_all and not chest_only),
            )
            if sweep_ev is not None:
                self._focus_until[self._active_camera_name, tid] = now + 8.0
                if self.config.vlm_check_enabled and len(state.vlm_tube) >= 4:
                    self._maybe_cloud_vlm_rescue(
                        state=state,
                        now=now,
                        frame=frame,
                        bbox=bbox,
                        kps=kps_f,
                        confs=kcf_f,
                        bag_box=state.intake.candidate_bag_box,
                        calib_features={**alert_feats, "trigger": "shelf_sweep", "sweep_cycles": float(sweep_ev.cycles)},
                        camera_name=cam_active_name,
                        trigger_kind="shelf_sweep",
                        escalate_borderline=True,
                        custom_prefix=f"KRITIK: TOPLU RAF SUPURME ({sweep_ev.cycles} hizli alim / {sweep_ev.span_sec:.1f} sn)!",
                        inp=dec_in,
                    )
                elif dec_in.bag_now or float(s_score) >= 0.45:
                    self._emit_alert(
                        frame=frame,
                        bbox=bbox,
                        confidence=0.90,
                        reason=f"KRITIK: TOPLU RAF SUPURME ({sweep_ev.cycles} hizli alim)! Videoyu izleyin.",
                        track_id=tid,
                        kps=kps_f,
                        confs=kcf_f,
                        bag_box=state.intake.candidate_bag_box,
                        calib_features={**alert_feats, "trigger": "shelf_sweep", "sweep_cycles": float(sweep_ev.cycles)},
                        level="alarm",
                        camera_name=cam_active_name,
                    )

            # --- Feature #5: KVKK-Safe Cross-Camera Clothing Re-ID (zero face recognition) ---
            if state.torso_hist is not None:
                cc_match = self.cross_camera.match_on_camera(
                    cam_active_name, tid, state.torso_hist, now, in_cashier=bool(in_cashier_roi)
                )
                if cc_match is not None:
                    self._focus_until[self._active_camera_name, tid] = now + 8.0
                    multi_focus_items.append((tid, bbox, "TAKIP"))
                    self._emit_alert(
                        frame=frame,
                        bbox=bbox,
                        confidence=min(0.95, max(0.78, float(cc_match.similarity))),
                        reason=(
                            f"CAPRAZ KAMERA TAKIBI: {cc_match.source_camera} uyarisindaki kisiye (ID:{cc_match.source_track_id}) "
                            f"benzer giyinmis biri {cc_match.elapsed_sec:.0f} sn sonra {cc_match.target_camera} kamerasinda goruldu "
                            f"(%{int(cc_match.similarity * 100)} giysi benzerligi)."
                        ),
                        track_id=tid,
                        kps=kps_f,
                        confs=kcf_f,
                        bag_box=state.intake.candidate_bag_box,
                        calib_features={"trigger": "cross_camera_reid", "reid_sim": float(cc_match.similarity)},
                        level="alarm",
                        event_type="cross_camera",
                        camera_name=cam_active_name,
                    )

            frame_snapshots.append(
                FramePersonSnapshot(
                    tid=tid,
                    bbox=bbox,
                    kps=kps_f,
                    confs=kcf_f,
                    bag_box=state.intake.candidate_bag_box,
                    shelf_reach_ts=state.shelf_reach_ts,
                    near_shelf=bool(near_shelf_roi),
                    in_cashier=bool(in_cashier_roi),
                    on_phone=bool(on_phone),
                    own_ok=bool(own_clear_all),
                    inserted=bool(dec_in.inserted),
                    bag_now=bool(dec_in.bag_now),
                    s_score=float(s_score),
                    covered=float(dec_in.covered),
                    shelf_reach_conceal=bool(shelf_reach_conceal),
                    torso_hist=state.torso_hist,
                    first_seen=float(state.first_seen),
                )
            )

            # --- Multi-Cue Behavioral Risk Aggregator (>= 2 orthogonal micro-cues in 10s -> Priority-0 VLM) ---
            multi_cue_ev = None
            ra_mon = getattr(self, "risk_aggregator", None)
            if ra_mon is not None and self.config.vlm_check_enabled and not chest_only and not checkout_cleared:
                micro_cues: List[str] = []
                if object_conceal_triggered:
                    micro_cues.append("object_conceal")
                if open_bag_drop_triggered:
                    micro_cues.append("open_bag_drop")
                if grab_and_run_triggered:
                    micro_cues.append("grab_and_run")
                if waist_or_crouch_kind:
                    micro_cues.append(waist_or_crouch_kind)
                if consume_or_tamper_kind == "package_tamper_detag":
                    micro_cues.append(consume_or_tamper_kind)
                if item_vanish_triggered:
                    micro_cues.append("item_vanish")
                if bulge_triggered:
                    micro_cues.append("garment_bulge")
                if shelf_delta_triggered:
                    micro_cues.append("shelf_delta")
                if shelf_reach_conceal:
                    micro_cues.append("shelf_reach_pocket")
                if overhead_triggered:
                    micro_cues.append("overhead_tuck")
                if head_scanning:
                    micro_cues.append("head_scan")
                if float(s_score) >= 0.40 or float(t_shop) >= 0.38:
                    micro_cues.append("visual_mid")
                if micro_cues:
                    multi_cue_ev = ra_mon.record_and_evaluate(
                        cam_active_name,
                        tid,
                        now,
                        micro_cues,
                        eligible=bool(not in_cashier_roi and not on_phone and own_clear_all),
                    )
                    if multi_cue_ev is not None:
                        alert_feats["multi_cue_risk"] = float(multi_cue_ev.total_risk)

            if held is not None:
                state.last_look.clear()  # the video models are sure: no need to look at the hands
                self._examine(state, held, now)
            elif is_fall_alert:
                self._emit_alert(
                    frame=frame,
                    bbox=bbox,
                    confidence=0.92,
                    reason=FALL_ALERT_MESSAGE,
                    track_id=tid,
                    kps=kps_f,
                    confs=kcf_f,
                    bag_box=None,
                    event_type="fall",
                )
            elif (
                self.config.vlm_check_enabled
                and not is_alert
                and not chest_only
                and not checkout_cleared
                and not dec_in.in_cashier
                and own_clear_all
                and (
                    dec_in.phone_ok
                    or object_conceal_triggered
                    or open_bag_drop_triggered
                    or grab_and_run_triggered
                    or waist_or_crouch_kind == "waistband_tuck"
                    or multi_cue_ev is not None
                )
                and not dec_in.skel_hard_neg
                and not placing_block(dec_in)
                and len(state.vlm_tube) >= (
                    2
                    if (
                        grab_and_run_triggered
                        or open_bag_drop_triggered
                        or bool(waist_or_crouch_kind)
                        or object_conceal_triggered
                        or multi_cue_ev is not None
                        or inserted_now
                        or dec_in.rule_alert
                        or dec_in.bag_alert
                    )
                    else 3
                )
                and (
                    grab_and_run_triggered
                    or fast_snatch_alert
                    or open_bag_drop_triggered
                    or bool(waist_or_crouch_kind)
                    or bool(consume_or_tamper_kind)
                    or multi_cue_ev is not None
                    or object_conceal_triggered
                    or bulge_triggered
                    or walkout_triggered
                    or item_vanish_triggered
                    or departure_triggered
                    or overhead_triggered
                    or shelf_delta_triggered
                    or shelf_reach_conceal
                    or state.persistent.doubt
                    or dec_in.rule_alert
                    or dec_in.bag_alert
                    or inserted_now
                    or float(s_score) >= 0.56
                    or float(t_shop) >= 0.50
                    or (mm_p is not None and float(mm_p) >= 0.58)
                )
            ):
                rescue_trig = next(
                    name
                    for name, fired in (
                        ("grab_and_run", grab_and_run_triggered),
                        ("fast_snatch_conceal", fast_snatch_alert),
                        ("pose_rule", bool(dec_in.rule_alert)),
                        ("bag_rule", bool(dec_in.bag_alert)),
                        (INSERT_TRIGGER, bool(inserted_now)),
                        ("open_bag_drop", open_bag_drop_triggered),
                        (waist_or_crouch_kind, waist_or_crouch_kind),
                        ("package_tamper_detag", consume_or_tamper_kind == "package_tamper_detag"),
                        ("multi_cue_corroborated", multi_cue_ev is not None),
                        ("object_tracked_conceal", object_conceal_triggered),
                        ("bulge_conceal", bulge_triggered),
                        ("walkout_unpaid_exit", walkout_triggered),
                        ("item_vanish_conceal", item_vanish_triggered),
                        ("departure_final_check", departure_triggered),
                        ("shelf_delta_conceal", shelf_delta_triggered),
                        ("overhead_conceal", overhead_triggered),
                        ("shelf_reach_conceal", shelf_reach_conceal),
                        (consume_or_tamper_kind, consume_or_tamper_kind),  # a hand at the mouth hides nothing
                        ("vlm_candidate", True),
                    )
                    if fired
                )
                high_prio = bool(
                    grab_and_run_triggered
                    or fast_snatch_alert
                    or bool(dec_in.rule_alert)
                    or bool(dec_in.bag_alert)
                    or inserted_now
                    or open_bag_drop_triggered
                    or bool(waist_or_crouch_kind)
                    or bool(consume_or_tamper_kind)
                    or multi_cue_ev is not None
                    or object_conceal_triggered
                    or bulge_triggered
                    or walkout_triggered
                    or item_vanish_triggered
                    or departure_triggered
                    or shelf_delta_triggered
                    or overhead_triggered
                    or shelf_reach_conceal
                    or float(s_score) >= 0.56
                    or float(t_shop) >= 0.50
                )
                adv_prefix = (
                    "ACIL: KAP-KAC / KOSARAK KACIS!"
                    if rescue_trig == "grab_and_run"
                    else (
                        "HIZLI KAPMA / GIZLEME SUPHESI!"
                        if rescue_trig == "fast_snatch_conceal"
                        else (
                            "ACIK CANTAYA URUN BIRAKMA!"
                            if rescue_trig == "open_bag_drop"
                            else (
                                "BEL / MONT ICINE GIZLEME SUPHESI!"
                                if rescue_trig == "waistband_tuck"
                                else (
                                    "ALT RAF COMELEREK GIZLEME SUPHESI!"
                                    if rescue_trig == "crouch_conceal"
                                    else (
                                        "MAGAZA ICI TUKETIM SUPHESI!"
                                        if rescue_trig == "in_store_consumption"
                                        else (
                                            "PAKET ACMA / ALARM SOKME SUPHESI!"
                                            if rescue_trig == "package_tamper_detag"
                                            else ""
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
                cue_note = (
                    f"Corroborated cues ({int(multi_cue_ev.total_risk * 100)}%): {', '.join(multi_cue_ev.cues)}"
                    if multi_cue_ev is not None
                    else ("Shopper scanned left/right around aisle before concealment" if head_scanning else "")
                )
                if (
                    shelf_reach_conceal
                    or object_conceal_triggered
                    or open_bag_drop_triggered
                    or bool(waist_or_crouch_kind)
                    or item_vanish_triggered
                    or bulge_triggered
                    or grab_and_run_triggered
                ):
                    state.last_conceal_wall_ts = time.time()
                extra_base = bulge_baseline_frame
                self._maybe_cloud_vlm_rescue(
                    state=state,
                    now=now,
                    frame=frame,
                    bbox=bbox,
                    kps=kps_f,
                    confs=kcf_f,
                    bag_box=state.intake.candidate_bag_box,
                    calib_features={
                        **alert_feats,
                        "trigger": rescue_trig,
                        "t_shop": float(t_shop),
                        "t_place": float(t_place),
                        "s_peak": float(s_peak),
                        "shop_ema": float(state.signals.shop_ema),
                        "skel_prob": float(skel_prob),
                    },
                    camera_name=self._active_camera_name or self.config.camera_name,
                    trigger_kind=rescue_trig,
                    escalate_borderline=high_prio,
                    custom_prefix=adv_prefix,
                    distant_cctv=bool(is_distant_person or overhead_triggered or shelf_delta_triggered or departure_triggered),
                    min_gap_sec=(
                        3.0
                        if grab_and_run_triggered
                        else (
                            4.0
                            if (
                                fast_snatch_alert
                                or bool(dec_in.rule_alert)
                                or bool(dec_in.bag_alert)
                                or inserted_now
                                or object_conceal_triggered
                                or shelf_reach_conceal
                            )
                            else (4.5 if departure_triggered else 8.0)
                        )
                    ),
                    extra_baseline_frame=extra_base,
                    cue_summary=cue_note,
                    inp=dec_in,
                )

        # --- Features #2 & #3: Coordinated Team Handoff & Shielding (silent Cloud VLM verified) ---
        cam_cur = self._active_camera_name or self.config.camera_name
        if self.config.vlm_check_enabled and len(frame_snapshots) >= 2:
            team_events = self.team_detector.update(cam_cur, frame_snapshots, now, hi_frame, (fh, fw), heads)
            for tev in team_events:
                self._verify_team_event(tev, frame, cam_cur, now)

        # Restricted-area entry & loitering dwell rules (zero-cost when no restricted/loitering zones drawn)
        self._frame_people = (
            [p[0] for p in zone_people],
            [p[1] for p in zone_people],
            [p[2] for p in zone_people],
            [p[3] for p in zone_people],
        )
        self._check_zone_rules(frame, now)

        # Store density heatmap (strided for old-PC efficiency)
        if self._pictures.get(self._active_camera_name, 0) % max(1, self._heatmap_stride) == 0:
            self.heatmap.update(self._active_camera_name, active_foot_bboxes, (fh, fw))
        if self.config.heatmap_enabled:
            self.heatmap.render_overlay(annotated, self._active_camera_name, alpha=0.40)

        # Render green focus circle + magnified PiP auto-crop & dual-hand live zoom insets
        hi_zoom_src = raw_frame if raw_frame is not None else frame
        if self.config.focus_zoom_enabled and focus_candidate is not None and self.config.overlay_style == "detayli":
            f_tid, f_bbox, f_kps, f_confs, f_bag, f_tag = focus_candidate
            render_focus_zoom(
                raw_frame=hi_zoom_src,
                annotated=annotated,
                bbox=f_bbox,
                track_id=f_tid,
                kps=f_kps,
                confs=f_confs,
                bag_box=f_bag,
                now=now,
                tag=f_tag,
            )
        if self.config.focus_zoom_enabled and propagator_items:
            render_best_dual_hand_zooms(
                raw_frame=hi_zoom_src,
                annotated=annotated,
                items=propagator_items,
                now=now,
            )
        # --- Feature #6: Multi-Focus Brackets & Simultaneous Multi-Suspect Banner ---
        if self.config.focus_zoom_enabled:
            draw_multi_focus_hud(
                annotated,
                multi_focus_items,
                simultaneous_ids=self.active_thieves.active_ids(cam_cur, now),
            )

        if self._active_propagator is not None:
            self._active_propagator.update(propagator_items, now)
        self._settle_waiting(now, self._active_camera_name)
        self._save_and_prune_tracks(now)
        ov_mon_prune = getattr(self, "overhead_monitor", None)
        if ov_mon_prune is not None:
            ov_mon_prune.prune(now)
        sd_prune = getattr(self, "shelf_delta", None)
        if sd_prune is not None:
            sd_prune.prune(now)
        self.fall_detector.prune(set(self.tracks.keys()))
        self.stats["person_count"] = len(xyxy_list)
        return annotated
