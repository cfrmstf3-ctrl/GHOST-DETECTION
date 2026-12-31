"""Behavioral Action, Hand-Pocket Interaction, Object Disappearance, & Skeleton Sequence Analyzer.

Tracks per-person temporal behavior across a rolling 24-frame sequence:
  1. Basic posture/locomotion classification: `Walking`, `Standing`, `Reaching`, `Bending`.
  2. Anatomical Hand-Pocket Intersection: defines dynamic pocket/jacket zones from
     shoulder/hip keypoints and tracks continuous wrist-to-pocket proximity + dwell.
  3. Object Disappearance Analysis: compares hand-patch visual/edge/color complexity
     BEFORE pocket entry vs AFTER pocket exit to detect an item vanishing into a pocket/bag.
  4. Normalized Skeleton Tensor Builder: constructs scale- & translation-invariant
     `(T=24, V=17, C=6)` spatio-temporal graph tensors `[x, y, vx, vy, conf, pocket_prox]`
     for the PyTorch/ONNX ST-GCN + BiGRU sequence classifier.
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from body_intake_rule import perspective_torso_height

SEQ_LEN = 24
NUM_JOINTS = 17
JOINT_CHANNELS = 6

KP_NOSE = 0
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_ELBOW = 7
KP_R_ELBOW = 8
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP = 11
KP_R_HIP = 12
KP_L_KNEE = 13
KP_R_KNEE = 14
KP_L_ANKLE = 15
KP_R_ANKLE = 16


def _ok(kps: np.ndarray, confs: np.ndarray, idx: int, min_c: float = 0.28) -> bool:
    return idx < len(confs) and idx < len(kps) and float(confs[idx]) >= min_c and float(kps[idx][0]) > 1.0 and float(kps[idx][1]) > 1.0


def _hand_patch_signature(frame: np.ndarray, wx: float, wy: float, patch_r: int) -> Tuple[float, Optional[np.ndarray]]:
    """Measure local visual/edge/color complexity around a wrist as an object-in-hand proxy."""
    fh, fw = frame.shape[:2]
    r = max(8, min(32, int(patch_r)))
    x1, y1 = max(0, int(wx) - r), max(0, int(wy) - r)
    x2, y2 = min(fw, int(wx) + r), min(fh, int(wy) + r)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return 0.0, None
    patch = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_energy = float(np.mean(np.hypot(gx, gy))) / 60.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    sat_std = float(hsv[:, :, 1].std()) / 64.0
    val_std = float(gray.std()) / 64.0
    energy = float(min(2.0, 0.50 * edge_energy + 0.30 * val_std + 0.20 * sat_std))
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten()
    s = float(hist.sum())
    if s > 1e-6:
        hist = hist / s
    return energy, hist


def compute_pocket_zone(
    kps: np.ndarray,
    confs: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Optional[Tuple[int, int, int, int]]:
    """Estimate anatomical waist/pocket/inside-jacket rectangle in frame pixel coordinates."""
    x1, y1, x2, y2 = bbox
    bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
    sh_pts = [kps[i] for i in (KP_L_SHOULDER, KP_R_SHOULDER) if _ok(kps, confs, i)]
    hip_pts = [kps[i] for i in (KP_L_HIP, KP_R_HIP) if _ok(kps, confs, i)]
    if not hip_pts:
        return None
    hx = float(np.mean([float(p[0]) for p in hip_pts]))
    hy = float(np.mean([float(p[1]) for p in hip_pts]))
    sy = float(np.mean([float(p[1]) for p in sh_pts])) if sh_pts else (y1 + 0.25 * bh)
    span = max(6.0, perspective_torso_height(kps, confs, bbox))
    half_w = max(bw * 0.26, span * 0.42)
    px1 = int(max(x1, hx - half_w))
    px2 = int(min(x2, hx + half_w))
    py1 = int(max(y1, sy + 0.32 * span))
    py2 = int(min(y2, hy + 0.26 * span))
    if px2 <= px1 + 4 or py2 <= py1 + 4:
        return None
    return (px1, py1, px2, py2)


@dataclass
class PersonBehaviorTrack:
    """Per-person temporal sequence & interaction memory for ST-GCN/BiGRU + activity UI."""

    centers: Deque[Tuple[float, float, float, float]] = field(default_factory=lambda: collections.deque(maxlen=20))
    ankles_dx: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=16))
    skeleton_frames: Deque[np.ndarray] = field(default_factory=lambda: collections.deque(maxlen=SEQ_LEN))
    last_norm_xy: Optional[np.ndarray] = None
    last_skel_ts: float = -1e9

    # Hand-pocket & object-disappearance state
    in_pocket_now: bool = False
    pocket_entry_count: int = 0
    pocket_dwell_frames: int = 0
    max_pocket_dwell: int = 0
    min_hand_pocket_dist: float = 1.0
    pre_pocket_hand_energy: float = 0.0
    pre_pocket_hist: Optional[np.ndarray] = None
    item_disappeared_score: float = 0.0
    hand_appear_delta: float = 0.0
    mask_area_history: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=16))

    # Latest computed outputs
    activity: str = "Standing"
    body_speed: float = 0.0
    last_pocket_box: Optional[Tuple[int, int, int, int]] = None
    last_kps: Optional[np.ndarray] = None
    last_confs: Optional[np.ndarray] = None
    stgcn_shop_prob: float = 0.0
    stgcn_available: float = 0.0

    def reset_alarm(self) -> None:
        self.pocket_dwell_frames = 0
        self.item_disappeared_score *= 0.3

    def update(
        self,
        now: float,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        x1, y1, x2, y2 = bbox
        bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        # 1) Locomotion speed (Walking vs Standing)
        if self.centers:
            pt, pcx, pcy, pbw = self.centers[-1]
            dt = max(0.04, now - pt)
            if dt <= 1.5:
                dist = math.hypot(cx - pcx, cy - pcy) / max(12.0, 0.5 * (bw + pbw))
                spd = dist / dt
                self.body_speed = 0.45 * spd + 0.55 * self.body_speed
        self.centers.append((now, cx, cy, bw))

        # Mask silhouette dynamics (optional)
        if mask is not None:
            area = float(np.count_nonzero(mask)) / max(1.0, bw * bh)
            self.mask_area_history.append(area)

        if kps is None or confs is None or len(kps) < 13:
            self.activity = "Walking" if self.body_speed >= 0.28 else "Standing"
            return self.summary_features()

        self.last_kps = kps
        self.last_confs = confs

        # Ankle stride cue for Walking vs Standing
        ankle_motion = 0.0
        if _ok(kps, confs, KP_L_ANKLE) and _ok(kps, confs, KP_R_ANKLE):
            adx = abs(float(kps[KP_L_ANKLE][0]) - float(kps[KP_R_ANKLE][0])) / bw
            self.ankles_dx.append(adx)
            if len(self.ankles_dx) >= 4:
                ankle_motion = max(self.ankles_dx) - min(self.ankles_dx)

        # Torso coordinate frame (scale & translation invariant)
        hip_pts = [kps[i] for i in (KP_L_HIP, KP_R_HIP) if _ok(kps, confs, i)]
        sh_pts = [kps[i] for i in (KP_L_SHOULDER, KP_R_SHOULDER) if _ok(kps, confs, i)]
        if hip_pts:
            ref_x = float(np.mean([float(p[0]) for p in hip_pts]))
            ref_y = float(np.mean([float(p[1]) for p in hip_pts]))
        else:
            ref_x, ref_y = cx, y1 + 0.58 * bh
        sh_y = float(np.mean([float(p[1]) for p in sh_pts])) if sh_pts else (y1 + 0.25 * bh)
        torso_scale = perspective_torso_height(kps, confs, bbox)

        pocket_box = compute_pocket_zone(kps, confs, bbox)
        self.last_pocket_box = pocket_box

        # 2) Hand-pocket proximity & object disappearance check
        hand_in_pocket = False
        reaching = False
        best_prox = 0.0
        best_dist = 1.5
        active_wrist: Optional[Tuple[float, float]] = None

        for w_idx in (KP_L_WRIST, KP_R_WRIST):
            if not _ok(kps, confs, w_idx, 0.30):
                continue
            wx, wy = float(kps[w_idx][0]), float(kps[w_idx][1])
            dx_n = abs(wx - ref_x) / bw
            if dx_n > 0.38:
                reaching = True
            if pocket_box is not None:
                px1, py1, px2, py2 = pocket_box
                pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
                d_norm = math.hypot(wx - pcx, wy - pcy) / torso_scale
                best_dist = min(best_dist, d_norm)
                prox = max(0.0, 1.0 - d_norm / 1.35)
                if prox > best_prox:
                    best_prox = prox
                    active_wrist = (wx, wy)
                if px1 <= wx <= px2 and py1 <= wy <= py2:
                    hand_in_pocket = True

        self.min_hand_pocket_dist = min(self.min_hand_pocket_dist, best_dist)

        # Sample wrist patch appearance before vs after pocket interaction
        if active_wrist is not None:
            energy, hist = _hand_patch_signature(frame, active_wrist[0], active_wrist[1], int(bw * 0.16))
            if not hand_in_pocket and not self.in_pocket_now:
                # Hand outside pocket (approaching / holding item): track rolling max energy
                if reaching or best_dist < 1.1:
                    if energy >= self.pre_pocket_hand_energy * 0.85:
                        self.pre_pocket_hand_energy = 0.6 * energy + 0.4 * self.pre_pocket_hand_energy
                        self.pre_pocket_hist = hist
            elif hand_in_pocket and not self.in_pocket_now:
                self.pocket_entry_count += 1
            elif (not hand_in_pocket) and self.in_pocket_now and self.pocket_dwell_frames >= 2:
                # Hand just exited pocket -> compare visual object energy + color histogram delta!
                drop = max(0.0, self.pre_pocket_hand_energy - energy)
                hist_diff = 0.0
                if hist is not None and self.pre_pocket_hist is not None:
                    hist_diff = float(0.5 * np.sum(np.abs(hist - self.pre_pocket_hist)))
                cue = min(1.0, 0.90 * drop + 0.65 * hist_diff)
                self.item_disappeared_score = max(self.item_disappeared_score * 0.85, cue)
                self.hand_appear_delta = max(self.hand_appear_delta, hist_diff)

        if hand_in_pocket:
            self.pocket_dwell_frames += 1
            self.max_pocket_dwell = max(self.max_pocket_dwell, self.pocket_dwell_frames)
        else:
            self.pocket_dwell_frames = max(0, self.pocket_dwell_frames - 1)
        self.in_pocket_now = hand_in_pocket

        # 3) Activity label (`Walking` / `Standing` / `Reaching` / `Hand in pocket`)
        if hand_in_pocket and self.pocket_dwell_frames >= 2:
            self.activity = "Hand in pocket"
        elif reaching:
            self.activity = "Reaching"
        elif self.body_speed >= 0.25 or ankle_motion >= 0.16:
            self.activity = "Walking"
        else:
            self.activity = "Standing"

        # 4) Append normalized skeleton graph frame (T=24, V=17, C=6) at ~4-6 Hz
        if (now - self.last_skel_ts) >= 0.16 or len(self.skeleton_frames) == 0:
            norm_xy = np.zeros((NUM_JOINTS, 2), dtype=np.float32)
            feat = np.zeros((NUM_JOINTS, JOINT_CHANNELS), dtype=np.float32)
            for j in range(min(NUM_JOINTS, len(kps))):
                c = float(confs[j]) if j < len(confs) else 0.0
                if c >= 0.20 and float(kps[j][0]) > 1.0 and float(kps[j][1]) > 1.0:
                    nx = (float(kps[j][0]) - ref_x) / torso_scale
                    ny = (float(kps[j][1]) - ref_y) / torso_scale
                    norm_xy[j, 0] = max(-4.0, min(4.0, nx))
                    norm_xy[j, 1] = max(-4.0, min(4.0, ny))
                    feat[j, 0] = norm_xy[j, 0]
                    feat[j, 1] = norm_xy[j, 1]
                    feat[j, 4] = min(1.0, max(0.0, c))
                    if pocket_box is not None and j in (KP_L_WRIST, KP_R_WRIST, KP_L_ELBOW, KP_R_ELBOW):
                        px1, py1, px2, py2 = pocket_box
                        pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
                        dn = math.hypot(float(kps[j][0]) - pcx, float(kps[j][1]) - pcy) / torso_scale
                        feat[j, 5] = max(0.0, 1.0 - dn / 1.35)
            if self.last_norm_xy is not None:
                dt_s = max(0.08, min(1.0, now - self.last_skel_ts))
                vel = (norm_xy - self.last_norm_xy) / dt_s
                # Zero velocity where either previous or current joint was unobserved
                valid_mask = (feat[:, 4] > 0.20).astype(np.float32)[:, None]
                feat[:, 2:4] = np.clip(vel, -6.0, 6.0) * valid_mask
            self.last_norm_xy = norm_xy
            self.last_skel_ts = now
            self.skeleton_frames.append(feat)

        return self.summary_features()

    def build_skeleton_tensor(self) -> Optional[np.ndarray]:
        """Return `(SEQ_LEN, NUM_JOINTS, JOINT_CHANNELS)` float32 tensor resampled to 24 steps."""
        n = len(self.skeleton_frames)
        if n < 4:
            return None
        idxs = np.linspace(0, n - 1, SEQ_LEN).round().astype(int)
        return np.stack([self.skeleton_frames[int(i)] for i in idxs], axis=0).astype(np.float32)

    def summary_features(self) -> Dict[str, Any]:
        mask_delta = 0.0
        if len(self.mask_area_history) >= 4:
            mask_delta = max(self.mask_area_history) - min(self.mask_area_history)
        return {
            "activity": self.activity,
            "body_speed": round(float(self.body_speed), 4),
            "pocket_entries": float(min(5, self.pocket_entry_count)) / 5.0,
            "pocket_dwell_max": round(min(1.0, self.max_pocket_dwell / 8.0), 4),
            "hand_pocket_closeness": round(max(0.0, 1.0 - min(1.5, self.min_hand_pocket_dist) / 1.5), 4),
            "item_disappeared": round(float(self.item_disappeared_score), 4),
            "hand_appear_delta": round(float(self.hand_appear_delta), 4),
            "mask_area_delta": round(min(1.0, float(mask_delta)), 4),
            "stgcn_shop_prob": round(float(self.stgcn_shop_prob), 4),
            "stgcn_available": float(self.stgcn_available),
        }
