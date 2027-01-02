"""Distant / Overhead Ceiling CCTV Detection Upgrades (Upgrades #1, #2, #3-helper, #5).

Zero-dependency (OpenCV + NumPy) lightweight helpers designed specifically to raise recall
on wide / ceiling-mounted store CCTV cameras without hurting close-up FPS or raising false alarms:

  1. MotionAdaptiveZoomer (Upgrade #1):
     <0.4 ms background-motion tracker on a 320x180 grid that proposes tight native-HD crops
     around tiny moving shoppers (missed by full-frame 320px pass OR height < 24% with weak wrists).
  2. OverheadBehaviorMonitor (Upgrade #2):
     Detects top-down/distant shelf-dwell + internal torso/pocket-tuck pixel activity + posture
     hunch/departure when wrists are self-occluded from ceiling angles. NEVER fires a raw alarm;
     only nominates a silent Cloud VLM rescue check.
  3. build_distant_context_crop (Upgrade #3 helper):
     Produces a KVKK-safe wide aisle/shelf context crop with a subtle green target box around
     the tracked shopper so Gemini Vision sees shelf + item + body context side-by-side.
  4. find_distant_track_bridge (Upgrade #5):
     Velocity-predicted + KVKK-safe HSV clothing Re-ID bridge across 3.5s shelf/shopper occlusions
     so distant track IDs keep their vlm_tube, crop_tube, and shelf_reach timeline intact.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from evidence_pipeline import _detect_faces_fast, head_box, heads_in, hide_heads, load_yunet_detector

NormRect = Tuple[float, float, float, float]
BBox = Tuple[int, int, int, int]

# COCO keypoint indices
_KP_NOSE = 0
_KP_L_EYE = 1
_KP_R_EYE = 2
_KP_L_SHOULDER = 5
_KP_R_SHOULDER = 6
_KP_L_WRIST = 9
_KP_R_WRIST = 10


def _rect_iou_norm(a: NormRect, b: NormRect) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / max(ua, 1e-6))


def _clamp_norm_crop(
    cx: float,
    cy: float,
    w: float,
    h: float,
    *,
    min_w: float = 0.18,
    min_h: float = 0.24,
    max_w: float = 0.48,
    max_h: float = 0.62,
) -> NormRect:
    w = max(min_w, min(max_w, float(w)))
    h = max(min_h, min(max_h, float(h)))
    x1 = max(0.0, min(1.0 - w, float(cx) - 0.5 * w))
    y1 = max(0.0, min(1.0 - h, float(cy) - 0.5 * h))
    return (round(x1, 4), round(y1, 4), round(min(1.0, x1 + w), 4), round(min(1.0, y1 + h), 4))


class MotionAdaptiveZoomer:
    """Motion-guided Smart SAHI zoomer for distant ceiling CCTV (<0.4 ms/frame on CPU)."""

    def __init__(
        self,
        grid_w: int = 320,
        grid_h: int = 180,
        bg_alpha: float = 0.06,
        diff_thr: int = 18,
        max_crops: int = 2,
    ) -> None:
        self.grid_w = max(96, int(grid_w))
        self.grid_h = max(64, int(grid_h))
        self.bg_alpha = float(bg_alpha)
        self.diff_thr = int(diff_thr)
        self.max_crops = max(1, int(max_crops))
        self._bg: Dict[str, np.ndarray] = {}
        self._frames_seen: Dict[str, int] = {}
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def reset(self, camera_name: Optional[str] = None) -> None:
        if camera_name is None:
            self._bg.clear()
            self._frames_seen.clear()
        else:
            self._bg.pop(camera_name, None)
            self._frames_seen.pop(camera_name, None)

    def propose_crops(
        self,
        camera_name: str,
        raw_frame: np.ndarray,
        main_result: Any,
        work_shape: Tuple[int, int],
        *,
        small_height_frac: float = 0.32,
        max_crops_override: Optional[int] = None,
    ) -> List[NormRect]:
        """Return up to `max_crops` normalized HD crop rectangles around distant/missed movers."""
        if raw_frame is None or raw_frame.size == 0 or raw_frame.shape[1] < 480:
            return []
        eff_max = max(1, int(max_crops_override)) if max_crops_override is not None else self.max_crops

        cam = str(camera_name or "Kamera 1")
        small = cv2.resize(raw_frame, (self.grid_w, self.grid_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        gray = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)

        n_seen = self._frames_seen.get(cam, 0) + 1
        self._frames_seen[cam] = n_seen
        prev_bg = self._bg.get(cam)
        if prev_bg is None or prev_bg.shape != gray.shape:
            self._bg[cam] = gray.copy()
            return []

        diff = cv2.absdiff(gray, prev_bg).astype(np.uint8)
        # Scene cut / new video clip reset: prevent huge full-frame motion artifact
        if float(np.mean(diff)) > 42.0:
            self._bg[cam] = gray.copy()
            self._frames_seen[cam] = 1
            return []
        cv2.accumulateWeighted(gray, prev_bg, self.bg_alpha)
        if n_seen < 3:
            return []

        # Extract existing detections in normalized coords + wrist confidence
        wh = float(max(1, work_shape[0]))
        ww = float(max(1, work_shape[1]))
        existing_boxes: List[NormRect] = []
        small_people: List[Tuple[float, NormRect]] = []
        boxes_obj = getattr(main_result, "boxes", None) if main_result is not None else None
        kps_obj = getattr(main_result, "keypoints", None) if main_result is not None else None
        if boxes_obj is not None and len(boxes_obj) > 0:
            xyxy = np.asarray(boxes_obj.xyxy.cpu().numpy(), dtype=np.float32).reshape(-1, 4)
            kcf = None
            if kps_obj is not None and getattr(kps_obj, "conf", None) is not None and len(kps_obj.conf) == len(xyxy):
                kcf = np.asarray(kps_obj.conf.cpu().numpy(), dtype=np.float32)
            for idx, b in enumerate(xyxy):
                nr = (
                    max(0.0, min(1.0, float(b[0]) / ww)),
                    max(0.0, min(1.0, float(b[1]) / wh)),
                    max(0.0, min(1.0, float(b[2]) / ww)),
                    max(0.0, min(1.0, float(b[3]) / wh)),
                )
                existing_boxes.append(nr)
                bh_f = nr[3] - nr[1]
                bw_f = nr[2] - nr[0]
                if 0.025 <= bh_f <= small_height_frac:
                    wrist_c = 0.0
                    if kcf is not None and kcf.shape[1] > _KP_R_WRIST:
                        wrist_c = 0.5 * (float(kcf[idx, _KP_L_WRIST]) + float(kcf[idx, _KP_R_WRIST]))
                    # Skip already-sharp shoppers with confident wrists to save 50% CPU
                    if wrist_c >= 0.48 and bh_f >= 0.16:
                        continue
                    # Prioritize smaller people with weak wrist visibility
                    prio = (1.0 - wrist_c) * 1.4 + (small_height_frac - bh_f) * 2.0
                    # Tighter native-HD crop on tiny (<14% height) shoppers -> +1.4x effective optical zoom!
                    tight = bh_f < 0.14
                    crop_r = _clamp_norm_crop(
                        0.5 * (nr[0] + nr[2]),
                        0.5 * (nr[1] + nr[3]),
                        max(bw_f * (2.6 if tight else 3.2), bh_f * (1.4 if tight else 1.7)),
                        max(bh_f * (2.1 if tight else 2.4), 0.18 if tight else 0.24),
                        min_w=0.13 if tight else 0.18,
                        min_h=0.18 if tight else 0.24,
                    )
                    small_people.append((prio, crop_r))

        # Motion blobs in grid coordinates -> missed tiny distant shoppers
        _, mask = cv2.threshold(diff, self.diff_thr, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
        mask = cv2.dilate(mask, self._kernel, iterations=1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        grid_area = float(self.grid_w * self.grid_h)
        motion_candidates: List[Tuple[float, NormRect]] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            area_frac = area / grid_area
            if area_frac < 0.0012 or area_frac > 0.10:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            nr = (
                bx / float(self.grid_w),
                by / float(self.grid_h),
                (bx + bw) / float(self.grid_w),
                (by + bh) / float(self.grid_h),
            )
            # Ignore blobs already covered by a close-up person (height > small_height_frac)
            covered_by_existing = False
            for eb in existing_boxes:
                if _rect_iou_norm(nr, eb) >= 0.14 or (
                    eb[0] <= 0.5 * (nr[0] + nr[2]) <= eb[2] and eb[1] <= 0.5 * (nr[1] + nr[3]) <= eb[3]
                ):
                    covered_by_existing = True
                    break
            if covered_by_existing:
                continue
            # Prefer mid/upper aisle movers (distant background CCTV region)
            cy = 0.5 * (nr[1] + nr[3])
            depth_bonus = 1.25 if cy < 0.72 else 0.85
            tiny_blob = (nr[3] - nr[1]) < 0.14
            crop_r = _clamp_norm_crop(
                0.5 * (nr[0] + nr[2]),
                cy,
                max((nr[2] - nr[0]) * 2.6, 0.15 if tiny_blob else 0.22),
                max((nr[3] - nr[1]) * 2.4, 0.20 if tiny_blob else 0.28),
                min_w=0.13 if tiny_blob else 0.18,
                min_h=0.18 if tiny_blob else 0.24,
            )
            motion_candidates.append((depth_bonus * (1.0 + area_frac * 20.0), crop_r))

        # Rank: missed distant movers first, then detected tiny shoppers needing crisp pose zoom
        ranked: List[Tuple[float, NormRect]] = []
        for sc, r in sorted(motion_candidates, key=lambda x: x[0], reverse=True):
            ranked.append((sc + 2.0, r))
        for sc, r in sorted(small_people, key=lambda x: x[0], reverse=True):
            ranked.append((sc, r))

        chosen: List[NormRect] = []
        for _, cand in ranked:
            if any(_rect_iou_norm(cand, prev) >= 0.45 for prev in chosen):
                continue
            chosen.append(cand)
            if len(chosen) >= eff_max:
                break
        return chosen


@dataclass
class OverheadCue:
    triggered: bool = False
    score: float = 0.0
    reason: str = ""
    dwell_sec: float = 0.0
    torso_burst: float = 0.0


@dataclass
class _OverheadState:
    samples: Deque[Tuple[float, float, float, float, float]] = field(default_factory=lambda: deque(maxlen=48))
    prev_torso_gray: Optional[np.ndarray] = None
    prev_torso_ts: float = -1e9
    dwell_start_ts: float = -1e9
    dwell_anchor: Tuple[float, float] = (0.0, 0.0)
    torso_burst_peaks: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=16))
    yaw_signs: Deque[Tuple[float, int]] = field(default_factory=lambda: deque(maxlen=24))
    baseline_aspect: float = 0.0
    last_trigger_ts: float = -1e9
    last_seen: float = 0.0


class OverheadBehaviorMonitor:
    """Detects overhead/distant ceiling shoplifting behavior when wrists are occluded.

    Looks for the classic top-down pattern:
      1) Shopper pauses at a shelf/aisle spot (dwell >= 1.8 s, low centroid drift),
      2) Significant internal torso/waist/pocket pixel motion while standing still
         (tucking an item inside jacket, waistband, or bag even when shoulders hide wrists),
      3) Optional head-yaw "looking around" (etrafı kolaçan etme) OR posture hunch / departure.

    NEVER fires a direct alarm — only nominates a silent Cloud VLM check (`overhead_conceal`).
    """

    def __init__(self, cooldown_sec: float = 18.0, max_height_frac: float = 0.34) -> None:
        self.cooldown_sec = float(cooldown_sec)
        self.max_height_frac = float(max_height_frac)
        self._states: Dict[Tuple[str, int], _OverheadState] = {}

    def transfer_track(self, camera_name: str, old_tid: int, new_tid: int) -> None:
        key_old = (str(camera_name or "Kamera 1"), int(old_tid))
        key_new = (str(camera_name or "Kamera 1"), int(new_tid))
        st = self._states.pop(key_old, None)
        if st is not None:
            self._states[key_new] = st

    def prune(self, now: float, ttl_sec: float = 15.0) -> None:
        stale = [k for k, st in self._states.items() if (now - st.last_seen) > ttl_sec]
        for k in stale:
            self._states.pop(k, None)

    def reset(self) -> None:
        self._states.clear()

    def update(
        self,
        camera_name: str,
        tid: int,
        now: float,
        hi_frame: np.ndarray,
        hi_bbox: BBox,
        work_bbox: BBox,
        work_shape: Tuple[int, int],
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        *,
        near_shelf: bool = False,
        in_cashier: bool = False,
        on_phone: bool = False,
    ) -> OverheadCue:
        if in_cashier or on_phone or hi_frame is None or hi_frame.size == 0:
            return OverheadCue()

        wh = float(max(1, work_shape[0]))
        x1, y1, x2, y2 = work_bbox
        bw = float(max(1, x2 - x1))
        bh = float(max(1, y2 - y1))
        height_frac = bh / wh

        wrists_hidden = True
        if confs is not None and len(confs) > _KP_R_WRIST:
            wrists_hidden = max(float(confs[_KP_L_WRIST]), float(confs[_KP_R_WRIST])) < 0.34

        # Only run on distant shoppers (height <= 36% of frame) OR overhead angles where wrists are occluded
        if height_frac > self.max_height_frac and not wrists_hidden:
            return OverheadCue()

        key = (str(camera_name or "Kamera 1"), int(tid))
        st = self._states.get(key)
        if st is None:
            st = _OverheadState(last_seen=now)
            self._states[key] = st
        if now < st.last_seen:
            st.samples.clear()
            st.torso_burst_peaks.clear()
            st.dwell_start_ts = -1e9
            st.prev_torso_gray = None
            st.last_trigger_ts = -1e9
        st.last_seen = now

        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        aspect = bw / max(1.0, bh)
        if st.baseline_aspect <= 0.0:
            st.baseline_aspect = aspect
        else:
            st.baseline_aspect = 0.92 * st.baseline_aspect + 0.08 * aspect

        # Compute instantaneous normalized speed
        speed = 0.0
        if st.samples:
            pt, pcx, pcy, _, _ = st.samples[-1]
            dt_s = max(0.03, now - pt)
            speed = float(np.hypot(cx - pcx, cy - pcy)) / (max(12.0, bw) * dt_s)
        st.samples.append((now, cx, cy, bw, bh))

        # Dwell tracking: shopper stays within ~0.95 body widths of anchor
        if st.dwell_start_ts < 0.0:
            st.dwell_start_ts = now
            st.dwell_anchor = (cx, cy)
            dwell_sec = 0.0
            departing = False
        else:
            drift = float(np.hypot(cx - st.dwell_anchor[0], cy - st.dwell_anchor[1])) / max(14.0, bw)
            if drift <= 0.95 and speed <= 1.35:
                dwell_sec = now - st.dwell_start_ts
                departing = False
            else:
                dwell_sec = now - st.dwell_start_ts
                departing = dwell_sec >= 1.5 and drift >= 0.75
                if not departing:
                    st.dwell_start_ts = now
                    st.dwell_anchor = (cx, cy)
                    dwell_sec = 0.0

        # Internal torso pixel-change energy (24x24 patch of mid-torso/waist/bag zone — <0.08 ms)
        hx1, hy1, hx2, hy2 = hi_bbox
        hbw, hbh = max(1, hx2 - hx1), max(1, hy2 - hy1)
        tx1 = max(0, int(hx1 + 0.14 * hbw))
        tx2 = min(hi_frame.shape[1], int(hx2 - 0.14 * hbw))
        ty1 = max(0, int(hy1 + 0.24 * hbh))
        ty2 = min(hi_frame.shape[0], int(hy1 + 0.86 * hbh))
        torso_energy = 0.0
        if (tx2 - tx1) >= 8 and (ty2 - ty1) >= 8:
            tpatch = hi_frame[ty1:ty2, tx1:tx2]
            tgray = cv2.cvtColor(tpatch, cv2.COLOR_BGR2GRAY) if tpatch.ndim == 3 else tpatch
            tgray = cv2.resize(tgray, (24, 24), interpolation=cv2.INTER_AREA)
            if st.prev_torso_gray is not None and 0.04 <= (now - st.prev_torso_ts) <= 1.5:
                # Only count torso-internal change when the person is NOT rapidly walking across the background
                if speed <= 0.95:
                    torso_energy = float(np.mean(cv2.absdiff(tgray, st.prev_torso_gray)))
                    if torso_energy >= 14.5:
                        st.torso_burst_peaks.append((now, torso_energy))
            st.prev_torso_gray = tgray
            st.prev_torso_ts = now

        # Head-yaw "looking around" (etrafi kolacan etme) via nose offset vs shoulder midpoint
        if kps is not None and confs is not None and len(confs) > _KP_R_SHOULDER:
            if float(confs[_KP_NOSE]) >= 0.28 and float(confs[_KP_L_SHOULDER]) >= 0.25 and float(confs[_KP_R_SHOULDER]) >= 0.25:
                s_mid_x = 0.5 * (float(kps[_KP_L_SHOULDER][0]) + float(kps[_KP_R_SHOULDER][0]))
                s_span = max(8.0, abs(float(kps[_KP_R_SHOULDER][0]) - float(kps[_KP_L_SHOULDER][0])))
                yaw_norm = (float(kps[_KP_NOSE][0]) - s_mid_x) / s_span
                if abs(yaw_norm) >= 0.26:
                    st.yaw_signs.append((now, 1 if yaw_norm > 0 else -1))
        while st.yaw_signs and (now - st.yaw_signs[0][0]) > 5.0:
            st.yaw_signs.popleft()
        yaw_flips = 0
        for j in range(1, len(st.yaw_signs)):
            if st.yaw_signs[j][1] != st.yaw_signs[j - 1][1]:
                yaw_flips += 1
        looking_around = yaw_flips >= 2

        # Prune torso bursts older than 6.0s
        while st.torso_burst_peaks and (now - st.torso_burst_peaks[0][0]) > 6.0:
            st.torso_burst_peaks.popleft()

        recent_bursts = len(st.torso_burst_peaks)
        peak_burst = max((v for _, v in st.torso_burst_peaks), default=0.0)
        hunch_shift = abs(aspect - st.baseline_aspect) / max(0.15, st.baseline_aspect)

        # Require enough observation history and per-track cooldown
        if (now - st.last_trigger_ts) < self.cooldown_sec:
            if departing:
                st.dwell_start_ts = now
                st.dwell_anchor = (cx, cy)
            return OverheadCue(triggered=False, dwell_sec=dwell_sec, torso_burst=peak_burst)

        # Trigger criteria (feeds SILENT Cloud VLM only, never a raw alarm):
        #   Path A: Paused >= 1.8s at shelf/aisle + >= 2 distinct internal torso-motion bursts (tucking item)
        #   Path B: Paused >= 1.5s + internal torso burst + now turning/departing from shelf
        #   Path C: Near drawn shelf >= 2.2s + visible posture hunch/twist + internal torso burst
        #   Path D: Looking-around scan (etrafi kolacan etme: >=2 head yaw flips in 5s) + torso tuck burst
        triggered = False
        reason = ""
        score = 0.0
        if dwell_sec >= 2.2 and recent_bursts >= 2 and peak_burst >= 16.5:
            triggered = True
            reason = "overhead_dwell_torso_tuck"
            score = min(0.90, 0.55 + 0.015 * peak_burst + 0.06 * min(4, recent_bursts))
        elif departing and recent_bursts >= 1 and peak_burst >= 16.0:
            triggered = True
            reason = "overhead_dwell_depart"
            score = min(0.88, 0.52 + 0.016 * peak_burst + 0.05 * min(3.0, dwell_sec))
        elif looking_around and recent_bursts >= 1 and peak_burst >= 15.0 and dwell_sec >= 1.5:
            triggered = True
            reason = "overhead_lookaround_tuck"
            score = min(0.89, 0.56 + 0.015 * peak_burst + 0.05 * yaw_flips)
        elif near_shelf and dwell_sec >= 2.5 and recent_bursts >= 1 and hunch_shift >= 0.16 and peak_burst >= 15.0:
            triggered = True
            reason = "overhead_shelf_hunch"
            score = min(0.86, 0.50 + 0.014 * peak_burst + 0.4 * hunch_shift)

        if departing:
            st.dwell_start_ts = now
            st.dwell_anchor = (cx, cy)

        if triggered:
            st.last_trigger_ts = now
            st.torso_burst_peaks.clear()
            return OverheadCue(
                triggered=True,
                score=round(score, 3),
                reason=reason,
                dwell_sec=round(dwell_sec, 2),
                torso_burst=round(peak_burst, 2),
            )
        return OverheadCue(triggered=False, dwell_sec=round(dwell_sec, 2), torso_burst=round(peak_burst, 2))


def _context_area(bbox: BBox, rw: int, rh: int) -> BBox:
    """The surroundings of a distant person (~3.8x their size) in a picture of `rw` x `rh`."""
    x1, y1, x2, y2 = bbox
    bw, bh = max(8, x2 - x1), max(8, y2 - y1)
    w = int(min(rw, max(bw * 4.0, bh * 2.4, 240)))
    h = int(min(rh, max(bh * 3.0, bw * 2.6, 200)))
    left = max(0, min(rw - w, int(0.5 * (x1 + x2) - 0.5 * w)))
    top = max(0, min(rh - h, int(0.5 * (y1 + y2) - 0.5 * h)))
    return left, top, min(rw, left + w), min(rh, top + h)


def build_distant_context_crop(
    hi_frame: np.ndarray,
    hi_bbox: BBox,
    *,
    blur_face: bool = True,
    max_side: int = 384,
    heads: Sequence[BBox] = (),
) -> Optional[np.ndarray]:
    """Build a wide aisle/shelf context crop (~3.8x person size) with target marker + KVKK head blur (`heads`: of everybody)."""
    if hi_frame is None or hi_frame.size == 0:
        return None
    x1, y1, x2, y2 = hi_bbox
    cx1, cy1, cx2, cy2 = _context_area(hi_bbox, hi_frame.shape[1], hi_frame.shape[0])
    if (cx2 - cx1) < 32 or (cy2 - cy1) < 32:
        return None

    patch = hi_frame[cy1:cy2, cx1:cx2].copy()
    rx1, ry1 = max(0, x1 - cx1), max(0, y1 - cy1)
    rx2, ry2 = min(patch.shape[1] - 1, x2 - cx1), min(patch.shape[0] - 1, y2 - cy1)

    if blur_face:
        patch = hide_heads(patch, heads_in(heads or [head_box(hi_bbox)], (cx1, cy1, cx2, cy2), patch.shape[:2]))

    # Crisp bright-green outer corner brackets + tiny 'HEDEF' tag so Gemini locks ONLY onto the tracked shopper
    # in crowded aisles without covering their hands, pockets, or held items
    col = (55, 245, 110)
    overlay = patch.copy()
    cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), col, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.38, patch, 0.62, 0, patch)
    bw_p, bh_p = max(1, rx2 - rx1), max(1, ry2 - ry1)
    ax, ay = max(6, min(20, int(bw_p * 0.24))), max(6, min(20, int(bh_p * 0.18)))
    cv2.line(patch, (rx1, ry1), (min(rx2, rx1 + ax), ry1), col, 2, cv2.LINE_AA)
    cv2.line(patch, (rx1, ry1), (rx1, min(ry2, ry1 + ay)), col, 2, cv2.LINE_AA)
    cv2.line(patch, (rx2, ry1), (max(rx1, rx2 - ax), ry1), col, 2, cv2.LINE_AA)
    cv2.line(patch, (rx2, ry1), (rx2, min(ry2, ry1 + ay)), col, 2, cv2.LINE_AA)
    cv2.line(patch, (rx1, ry2), (min(rx2, rx1 + ax), ry2), col, 2, cv2.LINE_AA)
    cv2.line(patch, (rx1, ry2), (rx1, max(ry1, ry2 - ay)), col, 2, cv2.LINE_AA)
    cv2.line(patch, (rx2, ry2), (max(rx1, rx2 - ax), ry2), col, 2, cv2.LINE_AA)
    cv2.line(patch, (rx2, ry2), (rx2, max(ry1, ry2 - ay)), col, 2, cv2.LINE_AA)
    (tw, th), bl = cv2.getTextSize("HEDEF", cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
    lx = max(2, min(patch.shape[1] - tw - 8, rx1))
    ly = ry1 - th - bl - 4 if ry1 >= th + bl + 6 else min(patch.shape[0] - th - bl - 4, ry1 + 2)
    cv2.rectangle(patch, (lx, ly), (lx + tw + 6, ly + th + bl + 3), (12, 95, 42), -1)
    cv2.putText(patch, "HEDEF", (lx + 3, ly + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (240, 255, 245), 1, cv2.LINE_AA)

    ph, pw = patch.shape[:2]
    if max(ph, pw) > max_side:
        sc = float(max_side) / float(max(ph, pw))
        patch = cv2.resize(patch, (max(32, int(round(pw * sc))), max(32, int(round(ph * sc)))), interpolation=cv2.INTER_AREA)
    return patch


def find_distant_track_bridge(
    *,
    bbox: BBox,
    frame_shape: Tuple[int, int],
    now: float,
    new_hist: Optional[np.ndarray],
    candidates: Sequence[Tuple[int, Any]],
    max_gap_sec: float = 3.8,
) -> Optional[int]:
    """Velocity-predicted + HSV clothing Re-ID track bridge for distant occluded shoppers.

    When a small/distant shopper passes behind a shelf gondola or another shopper for up to
    `max_gap_sec` seconds, their track_id often resets. This bridges the old state onto the
    reappearing detection using damped velocity extrapolation + stronger HSV clothing match.
    """
    if new_hist is None or not candidates:
        return None
    fh, fw = max(1, int(frame_shape[0])), max(1, int(frame_shape[1]))
    x1, y1, x2, y2 = bbox
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    sz = max(16.0, float(max(x2 - x1, y2 - y1)))
    if (y2 - y1) / float(fh) > 0.34:
        return None  # Only widen bridge for distant/small shoppers

    best_lid: Optional[int] = None
    best_score = -1.0
    for lid, lst in candidates:
        dt = float(now - getattr(lst, "last_seen", 0.0))
        if dt <= 0.0 or dt > max_gap_sec:
            continue
        lhist = getattr(lst, "torso_hist", None)
        if lhist is None:
            continue
        app_sim = float(np.dot(new_hist, lhist))
        if app_sim < 0.64:
            continue

        lx1, ly1, lx2, ly2 = getattr(lst, "last_bbox", (0, 0, 0, 0))
        lsz = max(16.0, float(max(lx2 - lx1, ly2 - ly1)))
        ratio = sz / max(1.0, lsz)
        if ratio < 0.45 or ratio > 2.25:
            continue

        lcx, lcy = 0.5 * (lx1 + lx2), 0.5 * (ly1 + ly2)
        # Estimate damped velocity from recent path if available
        vx, vy = 0.0, 0.0
        path = getattr(lst, "path", None)
        if path and len(path) >= 2:
            t0, b0 = path[max(0, len(path) - 5)]
            t1, b1 = path[-1]
            pdt = float(t1 - t0)
            if 0.08 <= pdt <= 2.5:
                vx = ((0.5 * (b1[0] + b1[2]) - 0.5 * (b0[0] + b0[2])) * fw) / pdt
                vy = ((0.5 * (b1[1] + b1[3]) - 0.5 * (b0[1] + b0[3])) * fh) / pdt
        extrap_dt = min(dt, 1.8)
        pred_cx = lcx + vx * extrap_dt * 0.65
        pred_cy = lcy + vy * extrap_dt * 0.65

        dist_raw = float(np.hypot(cx - lcx, cy - lcy))
        dist_pred = float(np.hypot(cx - pred_cx, cy - pred_cy))
        dist = min(dist_raw, dist_pred)

        max_dist = max(2.8 * max(sz, lsz), 0.17 * float(fw))
        if dist > max_dist:
            continue

        score = app_sim - 0.22 * (dist / max(1.0, max_dist)) - 0.03 * dt
        if score > best_score:
            best_score = score
            best_lid = int(lid)

    return best_lid


@dataclass
class _ShelfVisit:
    anchor_rect: BBox  # pixel rect in low-res grid around the shopper's shelf interaction
    before_patch: np.ndarray  # clean shelf gray patch BEFORE the shopper arrived
    dwell_start_ts: float
    last_inside_ts: float
    last_trigger_ts: float = -1e9


class ShelfDeltaDetector:
    """Upgrade #4 — Shelf-Item Disappearance Detector ('Raf Eksilme Dedektoru', <0.25 ms/frame).

    Maintains a slow background model of empty aisles/shelves (updating ONLY where no shopper
    stands). When a shopper pauses at a shelf (>= 1.5s) and then steps away (>= 0.8 body widths),
    compares the clean pre-visit shelf patch against the post-departure shelf patch.
    A sharp localized pixel change (an item-sized gap left behind on the shelf) silently nominates
    the shopper for Cloud VLM verification (`shelf_delta_conceal`) — NEVER fires a raw false alarm.
    """

    def __init__(self, grid_w: int = 320, grid_h: int = 180, cooldown_sec: float = 10.0) -> None:
        self.grid_w = max(96, int(grid_w))
        self.grid_h = max(64, int(grid_h))
        self.cooldown_sec = float(cooldown_sec)
        self._bg: Dict[str, np.ndarray] = {}
        self._visits: Dict[Tuple[str, int], _ShelfVisit] = {}

    def reset(self, camera_name: Optional[str] = None) -> None:
        if camera_name is None:
            self._bg.clear()
            self._visits.clear()
        else:
            self._bg.pop(camera_name, None)
            for k in list(self._visits.keys()):
                if k[0] == camera_name:
                    self._visits.pop(k, None)

    def update_background(
        self,
        camera_name: str,
        raw_frame: np.ndarray,
        person_boxes_work: Sequence[BBox],
        work_shape: Tuple[int, int],
    ) -> Optional[np.ndarray]:
        """Update clean shelf background strictly outside active shopper boxes."""
        if raw_frame is None or raw_frame.size == 0:
            return None
        cam = str(camera_name or "Kamera 1")
        small = cv2.resize(raw_frame, (self.grid_w, self.grid_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        gray_f = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)

        prev = self._bg.get(cam)
        if prev is None or prev.shape != gray_f.shape:
            self._bg[cam] = gray_f.copy()
            return gray_f
        if float(np.mean(cv2.absdiff(gray_f, prev))) > 42.0:
            self._bg[cam] = gray_f.copy()
            return gray_f

        # Build mask of pixels FREE of shoppers so people never pollute the clean shelf background
        mask = np.ones((self.grid_h, self.grid_w), dtype=np.uint8)
        wh, ww = float(max(1, work_shape[0])), float(max(1, work_shape[1]))
        for bx1, by1, bx2, by2 in person_boxes_work:
            gx1 = max(0, int((bx1 / ww) * self.grid_w) - 4)
            gy1 = max(0, int((by1 / wh) * self.grid_h) - 4)
            gx2 = min(self.grid_w, int((bx2 / ww) * self.grid_w) + 4)
            gy2 = min(self.grid_h, int((by2 / wh) * self.grid_h) + 4)
            mask[gy1:gy2, gx1:gx2] = 0
        cv2.accumulateWeighted(gray_f, prev, 0.03, mask=mask)
        return gray_f

    def check_shopper(
        self,
        camera_name: str,
        tid: int,
        now: float,
        cur_gray_grid: Optional[np.ndarray],
        work_bbox: BBox,
        work_shape: Tuple[int, int],
        *,
        in_cashier: bool = False,
    ) -> Tuple[bool, float]:
        """Return (triggered, delta_fraction) if a localized shelf item disappeared after visit."""
        if in_cashier or cur_gray_grid is None:
            return False, 0.0
        cam = str(camera_name or "Kamera 1")
        bg = self._bg.get(cam)
        if bg is None:
            return False, 0.0

        wh, ww = float(max(1, work_shape[0])), float(max(1, work_shape[1]))
        bx1, by1, bx2, by2 = work_bbox
        gx1 = max(0, int((bx1 / ww) * self.grid_w))
        gy1 = max(0, int((by1 / wh) * self.grid_h))
        gx2 = min(self.grid_w, int((bx2 / ww) * self.grid_w))
        gy2 = min(self.grid_h, int((by2 / wh) * self.grid_h))
        gw, gh = max(4, gx2 - gx1), max(4, gy2 - gy1)
        gcx, gcy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)

        key = (cam, int(tid))
        vis = self._visits.get(key)
        if vis is None:
            # Capture the clean pre-visit background patch around the shopper's shelf zone
            pad_x, pad_y = max(6, gw // 2), max(4, gh // 4)
            ax1, ay1 = max(0, gx1 - pad_x), max(0, gy1 - pad_y)
            ax2, ay2 = min(self.grid_w, gx2 + pad_x), min(self.grid_h, gy2 + pad_y)
            if (ax2 - ax1) < 10 or (ay2 - ay1) < 10:
                return False, 0.0
            self._visits[key] = _ShelfVisit(
                anchor_rect=(ax1, ay1, ax2, ay2),
                before_patch=bg[ay1:ay2, ax1:ax2].copy(),
                dwell_start_ts=now,
                last_inside_ts=now,
            )
            return False, 0.0

        ax1, ay1, ax2, ay2 = vis.anchor_rect
        acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
        dist = float(np.hypot(gcx - acx, gcy - acy))
        if dist <= max(8.0, 0.85 * gw):
            vis.last_inside_ts = now
            return False, 0.0

        # Shopper stepped away from the shelf patch! Check if they dwelt >= 1.5s and left a clean item-sized gap
        dwell_sec = vis.last_inside_ts - vis.dwell_start_ts
        if dwell_sec >= 1.5 and (now - vis.last_trigger_ts) >= self.cooldown_sec:
            # Ensure shopper box no longer overlaps the anchor patch so we compare real shelf pixels
            ix1, iy1 = max(ax1, gx1), max(ay1, gy1)
            ix2, iy2 = min(ax2, gx2), min(ay2, gy2)
            overlap = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            patch_area = max(1, (ax2 - ax1) * (ay2 - ay1))
            if (overlap / float(patch_area)) < 0.15:
                after_patch = cur_gray_grid[ay1:ay2, ax1:ax2]
                if after_patch.shape == vis.before_patch.shape and after_patch.size > 0:
                    diff = cv2.absdiff(after_patch, vis.before_patch)
                    # Item-sized gap: between 2.2% and 42% of shelf patch changed by >= 22 luma
                    changed_frac = float(np.mean(diff >= 22.0))
                    # Reset visit anchor to new location regardless
                    vis.last_trigger_ts = now
                    vis.dwell_start_ts = now
                    vis.last_inside_ts = now
                    if 0.022 <= changed_frac <= 0.42:
                        return True, round(changed_frac, 4)
        # Re-anchor at new position
        pad_x, pad_y = max(6, gw // 2), max(4, gh // 4)
        nx1, ny1 = max(0, gx1 - pad_x), max(0, gy1 - pad_y)
        nx2, ny2 = min(self.grid_w, gx2 + pad_x), min(self.grid_h, gy2 + pad_y)
        if (nx2 - nx1) >= 10 and (ny2 - ny1) >= 10:
            vis.anchor_rect = (nx1, ny1, nx2, ny2)
            vis.before_patch = bg[ny1:ny2, nx1:nx2].copy()
            vis.dwell_start_ts = now
            vis.last_inside_ts = now
        return False, 0.0

    def prune(self, now: float, ttl_sec: float = 20.0) -> None:
        stale = [k for k, v in self._visits.items() if (now - v.last_inside_ts) > ttl_sec]
        for k in stale:
            self._visits.pop(k, None)


def should_trigger_departure_check(
    *,
    bbox: BBox,
    frame_shape: Tuple[int, int],
    now: float,
    first_seen: float,
    last_vlm_rescue_ts: float,
    had_shelf_interaction: bool,
    departure_vlm_checked: bool,
    vlm_tube_len: int,
    shelf_reach_ts: float,
    path: Optional[Sequence[Any]] = None,
) -> bool:
    """Upgrade #2: End-of-Dwell / Departure Final VLM Check for distant shoppers.

    Catches thefts where an early check happened while the shopper still held the item openly,
    and they pocketed/concealed it 3-6 seconds later right before walking out of the aisle.
    """
    if not had_shelf_interaction or departure_vlm_checked or vlm_tube_len < 6:
        return False
    if (now - first_seen) < 2.6:
        return False
    if last_vlm_rescue_ts > 0.0 and (now - last_vlm_rescue_ts) < 3.4:
        return False
    fh, fw = max(1, int(frame_shape[0])), max(1, int(frame_shape[1]))
    x1, y1, x2, y2 = bbox
    bw = float(max(1, x2 - x1))
    near_border = (x1 < 0.08 * fw) or (x2 > 0.92 * fw) or (y2 > 0.93 * fh) or (y1 < 0.04 * fh)
    if near_border and (now - max(first_seen, shelf_reach_ts if shelf_reach_ts > 0 else first_seen)) >= 2.2:
        return True
    if path and len(path) >= 4:
        t0, b0 = path[0]
        cx0 = 0.5 * (float(b0[0]) + float(b0[2])) * fw
        cy0 = 0.5 * (float(b0[1]) + float(b0[3])) * fh
        cx1 = 0.5 * (x1 + x2)
        cy1 = 0.5 * (y1 + y2)
        if (now - float(t0)) >= 3.2 and float(np.hypot(cx1 - cx0, cy1 - cy0)) >= max(1.35 * bw, 0.09 * fw):
            return True
    return False


# Upgrade #3: Dual RTSP Stream Support (Sub-Stream Live Tracking -> On-Demand 1080p/4K Main-Stream HD Frame)

def infer_rtsp_mainstream_url(source: str) -> Optional[str]:
    """Infer the 1080p/4K Main-Stream RTSP URL from a known NVR Sub-Stream URL (Hikvision, Dahua, Tapo, Uniview, XMeye)."""
    src = str(source or "").strip()
    if not src.lower().startswith("rtsp://"):
        return None

    raw_map = os.environ.get("GHOST_MAINSTREAM_MAP", "").strip()
    if raw_map:
        try:
            mp = json.loads(raw_map)
            if isinstance(mp, dict) and src in mp and str(mp[src]).lower().startswith("rtsp://"):
                return str(mp[src]).strip()
        except Exception:
            pass

    # Hikvision: /Streaming/Channels/102 -> /Streaming/Channels/101
    m_hik = re.sub(r"(/Streaming/Channels/\d+)02(\b|\?|$)", r"\g<1>01\2", src, flags=re.IGNORECASE)
    if m_hik != src:
        return m_hik
    # Dahua / Amcrest: subtype=1 -> subtype=0
    m_dah = re.sub(r"([?&]subtype=)1(\b|&|$)", r"\g<1>0\2", src, flags=re.IGNORECASE)
    if m_dah != src:
        return m_dah
    # TP-Link Tapo / Vigi / Reolink: /stream2 -> /stream1 or h264Preview_01_sub -> _main
    m_tapo = re.sub(r"/stream2(\b|\?|$)", r"/stream1\1", src, flags=re.IGNORECASE)
    if m_tapo != src:
        return m_tapo
    m_reo = re.sub(r"_sub(\b|\.)", r"_main\1", src, flags=re.IGNORECASE)
    if m_reo != src:
        return m_reo
    # Uniview / UNV: /media/video2 -> /media/video1
    m_unv = re.sub(r"(/media/video)2(\b|\?|$)", r"\g<1>1\2", src, flags=re.IGNORECASE)
    if m_unv != src:
        return m_unv
    # Generic: stream=1 -> stream=0 (including XMeye stream=1.sdp) or /sub -> /main
    m_gen = re.sub(r"([?&]stream=)1(\b|&|\.|$)", r"\g<1>0\2", src, flags=re.IGNORECASE)
    if m_gen != src:
        return m_gen
    m_sub = re.sub(r"/sub(\b|\?|$)", r"/main\1", src, flags=re.IGNORECASE)
    if m_sub != src:
        return m_sub
    return None


def infer_rtsp_substream_url(source: str) -> Optional[str]:
    """Infer lightweight RTSP Sub-Stream URL from a Main-Stream HD URL (Hikvision/Dahua/TP-Link/Uniview/XMeye).

    Used on 4+ camera enterprise deployments to cut H.264 decode CPU by ~6x while MainStreamHDGrabber
    still fetches crisp 1080p/4K snapshots on demand for distant zoom & VLM verification.
    """
    src = str(source or "").strip()
    if not src.lower().startswith("rtsp://"):
        return None
    m_hik = re.sub(r"(/Streaming/Channels/\d+)01(\b|\?|$)", r"\g<1>02\2", src, flags=re.IGNORECASE)
    if m_hik != src:
        return m_hik
    m_dah = re.sub(r"([?&]subtype=)0(\b|&|$)", r"\g<1>1\2", src, flags=re.IGNORECASE)
    if m_dah != src:
        return m_dah
    m_tapo = re.sub(r"/stream1(\b|\?|$)", r"/stream2\1", src, flags=re.IGNORECASE)
    if m_tapo != src:
        return m_tapo
    m_reo = re.sub(r"_main(\b|\.)", r"_sub\1", src, flags=re.IGNORECASE)
    if m_reo != src:
        return m_reo
    m_unv = re.sub(r"(/media/video)1(\b|\?|$)", r"\g<1>2\2", src, flags=re.IGNORECASE)
    if m_unv != src:
        return m_unv
    m_gen = re.sub(r"([?&]stream=)0(\b|&|\.|$)", r"\g<1>1\2", src, flags=re.IGNORECASE)
    if m_gen != src:
        return m_gen
    m_main = re.sub(r"/main(\b|\?|$)", r"/sub\1", src, flags=re.IGNORECASE)
    if m_main != src:
        return m_main
    return None


class MainStreamHDGrabber:
    """On-demand 1080p/4K RTSP Main-Stream snapshot grabber for distant VLM confirmations."""

    def __init__(self, cache_ttl_sec: float = 2.5, timeout_ms: int = 1800) -> None:
        self.cache_ttl_sec = float(cache_ttl_sec)
        self.timeout_ms = int(timeout_ms)
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[float, np.ndarray]] = {}

    def grab_frame(self, sub_source: str) -> Optional[np.ndarray]:
        main_url = infer_rtsp_mainstream_url(sub_source)
        if not main_url:
            return None
        now = time.time()
        with self._lock:
            hit = self._cache.get(main_url)
            if hit is not None and (now - hit[0]) <= self.cache_ttl_sec:
                return hit[1].copy()

        params: List[int] = []
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            params += [int(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC), self.timeout_ms]
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params += [int(cv2.CAP_PROP_READ_TIMEOUT_MSEC), self.timeout_ms]
        cap = None
        frame = None
        try:
            ffmpeg_api = getattr(cv2, "CAP_FFMPEG", 1900)
            cap = cv2.VideoCapture(main_url, ffmpeg_api, params) if params else cv2.VideoCapture(main_url, ffmpeg_api)
            if cap and cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                for _ in range(3):
                    ok, img = cap.read()
                    if ok and img is not None and img.size > 0:
                        frame = img
                        break
        except Exception:
            frame = None
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

        if frame is not None and frame.size > 0:
            with self._lock:
                self._cache[main_url] = (time.time(), frame)
            return frame.copy()
        return None

    def grab_hd_person_and_context(
        self,
        sub_source: str,
        norm_bbox: NormRect,
        *,
        blur_face: bool = True,
        prepare: Optional[Callable[[np.ndarray], np.ndarray]] = None,  # mirror and privacy masks of the camera
    ) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
        """Grab a crisp 1080p/4K main-stream frame and slice both person crop + wide shelf context."""
        hd = self.grab_frame(sub_source)
        if hd is None or hd.size == 0:
            return None
        if prepare is not None:
            hd = prepare(hd)
        rh, rw = hd.shape[:2]
        x1 = max(0, int(norm_bbox[0] * rw))
        y1 = max(0, int(norm_bbox[1] * rh))
        x2 = min(rw, int(norm_bbox[2] * rw))
        y2 = min(rh, int(norm_bbox[3] * rh))
        if (x2 - x1) < 16 or (y2 - y1) < 16:
            return None
        bw, bh = x2 - x1, y2 - y1
        ex1, ey1 = max(0, x1 - bw // 2), max(0, y1 - bh // 3)
        ex2, ey2 = min(rw, x2 + bw // 2), min(rh, y2 + bh // 3)
        if blur_face:  # no pose is known here, and they may have moved: the crop's upper part, and every face around them
            left, top, right, bottom = _context_area((x1, y1, x2, y2), rw, rh)
            yunet = load_yunet_detector(Path(__file__).resolve().parent / "models", least=0.5)
            faces = _detect_faces_fast(hd[top:bottom, left:right], yunet=yunet)
            hd = hide_heads(hd, [(ex1, ey1, ex2, y1 + int(0.30 * bh)), *((a + left, b + top, c + left, d + top) for a, b, c, d in faces)])
        pcrop = hd[ey1:ey2, ex1:ex2].copy()
        if max(pcrop.shape[:2]) > 512:
            sc = 512.0 / float(max(pcrop.shape[:2]))
            pcrop = cv2.resize(pcrop, (max(16, int(pcrop.shape[1] * sc)), max(16, int(pcrop.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        return pcrop, build_distant_context_crop(hd, (x1, y1, x2, y2), blur_face=False, max_side=400)
