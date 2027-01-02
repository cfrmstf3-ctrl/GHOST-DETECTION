"""Advanced Retail Micro-Engines, Multi-Cue Aggregation & Frame Finalization Mixin (`pose_advanced_cues.py`).

Extracted from `detector_pose_pipeline.py` to keep the core live pose tracking loop lean
and easy to maintain while isolating:
  - Shelf-reach physical chain, Object-in-Hand tracker, Garment Bulge, Walk-out/Checkout clearance
  - Open-Bag Drop, Stroller/Personal Trolley Drop (`stroller_cart_conceal`), Package Tamper / Consumption
  - Grab-and-Run, Waistband/Crouch, Class-Agnostic Item-Vanish, Overhead Ceiling & Shelf-Delta monitors
  - Departure Check, Bulk Shelf Sweep, Cross-Camera Re-ID, Multi-Cue Risk Aggregator & VLM Rescue routing
  - End-of-frame team behavior, zone rules, heatmap, HUD/focus rendering, pruning & Adaptive RAM Guard
"""

from __future__ import annotations

import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from alert_decision import INSERT_TRIGGER, DecisionInputs, placing_block
from detector_models import KP_L_WRIST, KP_R_WRIST, PersonTrackState
from distant_cctv import should_trigger_departure_check
from multi_thief import FramePersonSnapshot, draw_multi_focus_hud
from smart_analytics import FALL_ALERT_MESSAGE, render_best_dual_hand_zooms, render_focus_zoom


def _pose_sym(name: str, fallback: Any) -> Any:
    """Resolve symbol through `detector_pose_pipeline` when imported so test monkeypatches stay transparent."""
    mod = sys.modules.get("detector_pose_pipeline")
    return getattr(mod, name, fallback) if mod is not None else fallback


class PoseAdvancedCuesMixin:
    """Advanced behavioral micro-engines and frame finalization for `DetectorPosePipelineMixin`."""

    def _evaluate_advanced_cues_and_dispatch(
        self,
        *,
        state: PersonTrackState,
        tid: int,
        now: float,
        frame: np.ndarray,
        hi_frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        fw: int,
        fh: int,
        sx_hi: float,
        sy_hi: float,
        rw: int,
        rh: int,
        kps_f: Optional[np.ndarray],
        kcf_f: Optional[np.ndarray],
        out: Dict[str, Any],
        dec_in: DecisionInputs,
        held: Any,
        is_alert: bool,
        is_fall_alert: bool,
        fast_snatch_alert: bool,
        inserted_now: bool,
        closeup: bool,
        chest_only: bool,
        max_wrist_cf: float,
        in_cashier_roi: bool,
        near_shelf_roi: bool,
        in_exit_roi: bool,
        on_phone: bool,
        shield_active: bool,
        own_state_active: bool,
        reported_lately: bool,
        wrist_in_store_basket: bool,
        head_scanning: bool,
        s_score: float,
        s_peak: float,
        t_shop: float,
        t_place: float,
        mm_p: Optional[float],
        skel_prob: float,
        shelf_polys: List[np.ndarray],
        yolo_item_box_work: Optional[Tuple[int, int, int, int]],
        yolo_item_side: str,
        sd_det: Any,
        shelf_delta_grid: Optional[np.ndarray],
        alert_feats: Dict[str, float],
        cam_active_name: str,
        multi_focus_items: List[Tuple[int, Tuple[int, int, int, int], str]],
        frame_snapshots: List[FramePersonSnapshot],
    ) -> None:
        """Run all lightweight O(1) retail micro-engines for one tracked shopper and dispatch alerts/VLM cues."""
        x1, y1, x2, y2 = bbox

        # --- "Shelf Reach -> Hand to Waist/Pocket/Bag" physical chain tracker ---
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
            if wo_ev is not None and own_clear_all and self.config.vlm_check_enabled and (obj_holding_now or bool(in_exit_roi)):
                walkout_triggered = True
                alert_feats["walkout_hold_sec"] = float(wo_ev.hold_sec)

        # --- Advanced Retail Loss-Prevention Micro-Engines ---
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

        # --- Stroller / Personal Trolley / Low Personal Bag Drop-In Detector ---
        stroller_drop_triggered = False
        st_mon = getattr(self, "stroller_drop", None)
        if st_mon is not None and self.config.vlm_check_enabled and kps_f is not None and kcf_f is not None and not chest_only:
            st_ev = st_mon.update(
                cam_active_name,
                tid,
                now,
                bbox,
                kps_f,
                kcf_f,
                had_shelf_or_item=had_shelf_or_item,
                in_store_basket=bool(wrist_in_store_basket),
                low_container_box=state.intake.candidate_bag_box,
                eligible=bool(not in_cashier_roi and not on_phone and own_clear_all and not checkout_cleared),
            )
            if st_ev is not None:
                stroller_drop_triggered = True
                alert_feats["stroller_drop_depth"] = float(st_ev.drop_depth_th)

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

        # --- Class-Agnostic Item-in-Hand Vanish Detector ---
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

        # --- Overhead / Distant & Steep-Angle Ceiling CCTV Behavioral VLM Trigger ---
        is_distant_person = ((y2 - y1) / float(max(1, fh))) < 0.34
        is_steep_occluded_angle = (not closeup) and (max_wrist_cf < 0.28) and ((y2 - y1) < int(fh * 0.48))
        overhead_triggered = False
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
                alert_feats["overhead_score"] = float(ov_cue.score)
                alert_feats["overhead_dwell"] = float(ov_cue.dwell_sec)
                alert_feats["overhead_burst"] = float(ov_cue.torso_burst)

        # --- Shelf-Item Disappearance Detector ('Raf Eksilme Dedektoru') ---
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

        # Mark genuine shelf/item interaction (strict enough to avoid idle departure_final_check RPM spam!)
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
                or shelf_delta_triggered
                or float(s_score) >= 0.50
            )
        ):
            state.had_shelf_interaction = True

        # --- End-of-Dwell / Departure Final VLM Rescue for distant shoppers ---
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

        # Pin earliest shelf-grab frame (up to 14s) so Gemini sees BEFORE (grab) + AFTER (conceal)
        if (
            self.config.vlm_check_enabled
            and len(state.vlm_tube) > 0
            and (out.get("state") == "DISARDAN" or wrist_in_shelf or near_shelf_roi)
            and not in_cashier_roi
        ):
            pinned = getattr(state, "pinned_shelf_vlm_frame", None)
            if pinned is None or not isinstance(pinned, tuple) or (now - float(pinned[0])) > 14.0:
                state.pinned_shelf_vlm_frame = state.vlm_tube[-1]

        # --- Organized Bulk Shelf-Sweep Tracker (>= 3 rapid shelf->body/bag cycles in 8s) ---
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

        # --- KVKK-Safe Cross-Camera Clothing Re-ID (zero face recognition) ---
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
            if open_bag_drop_triggered or stroller_drop_triggered:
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
            state.last_look.clear()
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
                or stroller_drop_triggered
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
                    or fast_snatch_alert
                    or open_bag_drop_triggered
                    or stroller_drop_triggered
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
                or stroller_drop_triggered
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
                    ("stroller_cart_conceal", stroller_drop_triggered),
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
                    (consume_or_tamper_kind, consume_or_tamper_kind),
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
                or stroller_drop_triggered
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
            adv_prefix_map = {
                "grab_and_run": "ACIL: KAP-KAC / KOSARAK KACIS!",
                "fast_snatch_conceal": "HIZLI KAPMA / GIZLEME SUPHESI!",
                "open_bag_drop": "ACIK CANTAYA URUN BIRAKMA!",
                "stroller_cart_conceal": "BEBEK/PAZAR ARABASINA GIZLEME SUPHESI!",
                "waistband_tuck": "BEL / MONT ICINE GIZLEME SUPHESI!",
                "crouch_conceal": "ALT RAF COMELEREK GIZLEME SUPHESI!",
                "in_store_consumption": "MAGAZA ICI TUKETIM SUPHESI!",
                "package_tamper_detag": "PAKET ACMA / ALARM SOKME SUPHESI!",
            }
            adv_prefix = adv_prefix_map.get(rescue_trig, "")
            cue_note = (
                f"Corroborated cues ({int(multi_cue_ev.total_risk * 100)}%): {', '.join(multi_cue_ev.cues)}"
                if multi_cue_ev is not None
                else ("Shopper scanned left/right around aisle before concealment" if head_scanning else "")
            )
            if (
                shelf_reach_conceal
                or object_conceal_triggered
                or open_bag_drop_triggered
                or stroller_drop_triggered
                or bool(waist_or_crouch_kind)
                or item_vanish_triggered
                or bulge_triggered
                or grab_and_run_triggered
            ):
                state.last_conceal_wall_ts = time.time()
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
                            or stroller_drop_triggered
                        )
                        else (4.5 if departure_triggered else 8.0)
                    )
                ),
                extra_baseline_frame=bulge_baseline_frame,
                cue_summary=cue_note,
                inp=dec_in,
            )

    def _finalize_pose_frame(
        self,
        *,
        frame: np.ndarray,
        annotated: np.ndarray,
        hi_frame: np.ndarray,
        raw_frame: Optional[np.ndarray],
        fw: int,
        fh: int,
        now: float,
        heads: List[Tuple[int, int, int, int]],
        xyxy_count: int,
        frame_snapshots: List[FramePersonSnapshot],
        zone_people: List[Tuple[int, Tuple[int, int, int, int], Optional[np.ndarray], Optional[np.ndarray]]],
        active_foot_bboxes: List[Tuple[int, int, int, int]],
        focus_candidate: Optional[Tuple[int, Tuple[int, int, int, int], Optional[np.ndarray], Optional[np.ndarray], Optional[Tuple[int, int, int, int]], str]],
        multi_focus_items: List[Tuple[int, Tuple[int, int, int, int], str]],
        propagator_items: List[Dict[str, Any]],
    ) -> np.ndarray:
        """Team checks, zone rules, heatmap, HUD rendering, pruning, and Adaptive Memory Guard."""
        cam_cur = self._active_camera_name or self.config.camera_name
        if self.config.vlm_check_enabled and len(frame_snapshots) >= 2:
            team_events = self.team_detector.update(cam_cur, frame_snapshots, now, hi_frame, (fh, fw), heads)
            for tev in team_events:
                self._verify_team_event(tev, frame, cam_cur, now)

        self._frame_people = (
            [p[0] for p in zone_people],
            [p[1] for p in zone_people],
            [p[2] for p in zone_people],
            [p[3] for p in zone_people],
        )
        self._check_zone_rules(frame, now)

        if self._pictures.get(self._active_camera_name, 0) % max(1, self._heatmap_stride) == 0:
            self.heatmap.update(self._active_camera_name, active_foot_bboxes, (fh, fw))
        if self.config.heatmap_enabled:
            self.heatmap.render_overlay(annotated, self._active_camera_name, alpha=0.40)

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
        if self.config.focus_zoom_enabled:
            _pose_sym("draw_multi_focus_hud", draw_multi_focus_hud)(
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
        mem_guard = getattr(self, "memory_guard", None)
        if mem_guard is not None:
            mg = mem_guard.maybe_trim(
                now=now,
                tracks=self.tracks,
                lost_tracks=getattr(self, "_lost_tracks", None),
                slots=getattr(self, "slots", ()),
                mainstream_grabber=getattr(self, "mainstream_grabber", None),
            )
            if mg is not None:
                self.stats["memory_guard"] = mg
        self.stats["person_count"] = xyxy_count
        return annotated
