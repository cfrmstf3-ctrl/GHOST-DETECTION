"""Ultra-fast (<0.35 ms CPU, pure NumPy) Spatio-Temporal Skeleton Graph Action Classifier.

Operates on the exact (T=24, V=17, C=6) COCO-17 normalized skeleton sequence produced by
`behavior_analyzer.PersonBehaviorTrack.build_skeleton_tensor()`:
  channels = [norm_x, norm_y, vx, vy, conf, pocket_prox]

Runs on EVERY tracked person — even on 10-year-old dual-core PCs in 'eco' mode — and
explicitly separates real concealment from retail hard negatives:
  - Concealment signature: outward reach -> inward retract velocity toward hip/pocket/coat
    nodes -> sustained elbow tuck + pocket dwell -> wrist concealment.
  - Hard-negative suppressors:
      1) Phone usage / texting (wrist rises to ear/nose or stays centered at chest)
      2) Natural walking arm-swing (periodic opposite-phase wrist-ankle oscillation)
      3) Returning item to shelf (starts near pocket/body, moves outward and stays out)

If an ONNX `skeleton_stgcn_action.onnx` model is also present, blends its score seamlessly.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

# COCO-17 joint indices
KP_NOSE = 0
KP_L_EAR = 3
KP_R_EAR = 4
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_ELBOW = 7
KP_R_ELBOW = 8
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP = 11
KP_R_HIP = 12
KP_L_ANKLE = 15
KP_R_ANKLE = 16

SEEN_CONF = 0.22  # a joint below this is a zero in the sequence, i.e. it sits on the hip centre, not where the body is


def _sigmoid(x: float) -> float:
    x = max(-12.0, min(12.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def _elbow_angles_seq(seq: np.ndarray, sh_i: int, el_i: int, wr_i: int) -> np.ndarray:
    """Compute interior elbow angle (degrees) across all T frames; NaN where unobserved."""
    sh = seq[:, sh_i, :2]
    el = seq[:, el_i, :2]
    wr = seq[:, wr_i, :2]
    valid = (seq[:, sh_i, 4] > 0.22) & (seq[:, el_i, 4] > 0.22) & (seq[:, wr_i, 4] > 0.22)
    v1 = sh - el
    v2 = wr - el
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    ok = valid & (n1 > 1e-3) & (n2 > 1e-3)
    angles = np.full(len(seq), np.nan, dtype=np.float32)
    if np.any(ok):
        cos_a = np.sum(v1[ok] * v2[ok], axis=1) / (n1[ok] * n2[ok])
        cos_a = np.clip(cos_a, -1.0, 1.0)
        angles[ok] = np.degrees(np.arccos(cos_a))
    return angles


class SkeletonGraphTemporalScorer:
    """Pure-NumPy Spatio-Temporal Skeleton Graph scorer (<0.35 ms on CPU),
    seamlessly blended with overnight-trained `skeleton_stgcn_action.onnx` when present."""

    def __init__(self) -> None:
        self.available = True
        self.backend = "stgcn-graph-kinematics"
        self._onnx_clf: Any = None
        try:
            onnx_path = Path(__file__).resolve().parent / "skeleton_stgcn_action.onnx"
            if onnx_path.is_file():
                from skeleton_stgcn import SkeletonActionClassifier

                clf = SkeletonActionClassifier(onnx_path)
                if clf.available:
                    self._onnx_clf = clf
                    self.backend = f"stgcn-onnx+kinematics ({clf.backend})"
        except Exception:
            self._onnx_clf = None

    def analyze_sequence(self, seq: Optional[np.ndarray]) -> Dict[str, Any]:
        """Score a (T, 17, 6) normalized skeleton sequence.

        Returns:
          {
            "prob": float in [0, 1],
            "phase": str,
            "reach_score": float,
            "tuck_score": float,
            "dwell_score": float,
            "phone_veto": float,
            "walk_veto": float,
            "return_veto": float,
          }
        """
        empty = {
            "prob": 0.0,
            "phase": "Normal",
            "reach_score": 0.0,
            "tuck_score": 0.0,
            "dwell_score": 0.0,
            "phone_veto": 0.0,
            "walk_veto": 0.0,
            "return_veto": 0.0,
        }
        if seq is None or seq.ndim != 3 or seq.shape[0] < 6 or seq.shape[1] < 13 or seq.shape[2] < 6:
            return empty

        T = seq.shape[0]
        half = max(2, T // 2)

        # Torso center per frame in normalized coordinates (already centered near (0,0) in behavior_analyzer)
        hips_valid = (seq[:, KP_L_HIP, 4] > 0.2) | (seq[:, KP_R_HIP, 4] > 0.2)
        if not np.any(hips_valid):
            return empty

        hip_center = 0.5 * (seq[:, KP_L_HIP, :2] + seq[:, KP_R_HIP, :2])
        sh_center = 0.5 * (seq[:, KP_L_SHOULDER, :2] + seq[:, KP_R_SHOULDER, :2])
        head_pos = seq[:, KP_NOSE, :2]
        head_valid = seq[:, KP_NOSE, 4] > 0.25
        # Height of the shoulder line, from the shoulders that are in the picture
        sh_seen = seq[:, (KP_L_SHOULDER, KP_R_SHOULDER), 4] > SEEN_CONF
        sh_any = sh_seen.any(axis=1)
        sh_y = (seq[:, (KP_L_SHOULDER, KP_R_SHOULDER), 1] * sh_seen).sum(axis=1) / np.maximum(1, sh_seen.sum(axis=1))

        best_prob = 0.0
        best_detail = dict(empty)

        for side, (sh_i, el_i, wr_i, hip_i) in (
            ("L", (KP_L_SHOULDER, KP_L_ELBOW, KP_L_WRIST, KP_L_HIP)),
            ("R", (KP_R_SHOULDER, KP_R_ELBOW, KP_R_WRIST, KP_R_HIP)),
        ):
            w_conf = seq[:, wr_i, 4]
            w_ok = w_conf > 0.22
            if int(np.sum(w_ok)) < 4:
                continue

            w_xy = seq[:, wr_i, :2]
            w_vel = seq[:, wr_i, 2:4]
            pocket_prox = seq[:, wr_i, 5]  # [0..1] closeness to pocket/hip box

            # Distance from torso midline & distance to own/opposite hip
            dist_mid = np.linalg.norm(w_xy - sh_center, axis=1)
            dist_hip_same = np.linalg.norm(w_xy - seq[:, hip_i, :2], axis=1)
            dist_hip_mid = np.linalg.norm(w_xy - hip_center, axis=1)
            dist_pocket = np.minimum(dist_hip_same, dist_hip_mid)

            # 1) Phase 1: Outward reach in first ~65% of window
            early_end = max(3, int(T * 0.68))
            early_ok = w_ok[:early_end]
            reach_peak = float(np.max(dist_mid[:early_end][early_ok])) if np.any(early_ok) else 0.0
            reach_idx = int(np.argmax(np.where(early_ok, dist_mid[:early_end], -1.0))) if np.any(early_ok) else 0
            reach_score = max(0.0, min(1.0, (reach_peak - 0.72) / 0.85))

            # 2) Phase 2: Directed inward retract toward pocket/hip AFTER reach peak
            post_start = min(T - 2, reach_idx + 1)
            post_ok = w_ok[post_start:]
            if not np.any(post_ok):
                continue

            # Compute inward projection of wrist velocity toward hip_center
            to_hip = hip_center[post_start:] - w_xy[post_start:]
            to_hip_norm = np.maximum(1e-4, np.linalg.norm(to_hip, axis=1))
            inward_speed = np.sum(w_vel[post_start:] * to_hip, axis=1) / to_hip_norm
            inward_peak = float(np.max(inward_speed[post_ok])) if np.any(post_ok) else 0.0

            # Pocket approach delta: far at reach_idx -> close afterward
            post_min_pocket = float(np.min(dist_pocket[post_start:][post_ok]))
            reach_pocket_d = float(dist_pocket[reach_idx])
            approach_delta = max(0.0, reach_pocket_d - post_min_pocket)
            tuck_score = max(0.0, min(1.0, 0.55 * (approach_delta / 0.85) + 0.45 * max(0.0, inward_peak / 2.2)))

            # 3) Phase 3: Elbow flexion + pocket dwell in latter half
            angles = _elbow_angles_seq(seq, sh_i, el_i, wr_i)
            late_angles = angles[post_start:]
            valid_ang = late_angles[~np.isnan(late_angles)]
            bent_ratio = float(np.mean(valid_ang < 115.0)) if len(valid_ang) >= 2 else 0.4

            late_prox = pocket_prox[post_start:][post_ok]
            late_near_hip = (dist_pocket[post_start:][post_ok] < 0.72) | (late_prox > 0.48)
            dwell_ratio = float(np.mean(late_near_hip))
            # Wrist disappearing right after entering pocket is a classic concealment signal
            tail_drop = float(np.mean(w_conf[max(post_start, T - 5):] < 0.22)) if (reach_score > 0.25 and dwell_ratio > 0.25) else 0.0
            dwell_score = max(0.0, min(1.0, 0.55 * dwell_ratio + 0.25 * bent_ratio + 0.20 * tail_drop))

            # 4) Hard-Negative Suppressors (the key to low false alarms!)
            # 4a) Phone usage: wrist raised close to nose/head or steady at upper chest. Measured over all looks at that
            # hand: a look without head or shoulders shows no phone call. (Unseen shoulders used to count as hip height,
            # so somebody standing close to the camera was on the phone after one look with the head in the picture, and
            # every alert stayed silent until that look had left the window.)
            looks = float(np.sum(w_ok))
            d_head = np.linalg.norm(w_xy - head_pos, axis=1)
            near_head = float(np.sum(head_valid & w_ok & (d_head < 0.58))) / looks
            above_sh = float(np.sum(sh_any & w_ok & (w_xy[:, 1] < sh_y + 0.05))) / looks if np.any(head_valid & w_ok) else 0.0
            phone_veto = max(near_head, 0.75 * above_sh)

            # 4b) Walking arm-swing: wrist vx oscillates across zero while ankles move fast
            vx_ok = w_vel[w_ok, 0]
            sign_flips = int(np.sum(np.diff(np.sign(vx_ok)) != 0)) if len(vx_ok) >= 4 else 0
            ankle_speed = 0.0
            for ak in (KP_L_ANKLE, KP_R_ANKLE):
                a_ok = seq[:, ak, 4] > 0.25
                if np.any(a_ok):
                    ankle_speed = max(ankle_speed, float(np.mean(np.linalg.norm(seq[a_ok, ak, 2:4], axis=1))))
            walk_veto = 0.0
            if ankle_speed > 0.55 and sign_flips >= 3 and bent_ratio < 0.45:
                walk_veto = min(1.0, 0.65 * (ankle_speed / 1.2) + 0.35 * min(1.0, sign_flips / 6.0))

            # 4c) Returning item to shelf (started near pocket/body in early frames, ended far outside!)
            # Far from the pocket as well: a hand resting at the hip is a whole torso away from the shoulders.
            early_pocket = float(np.mean(dist_pocket[:half][w_ok[:half]] < 0.68)) if np.any(w_ok[:half]) else 0.0
            dist_out = np.minimum(dist_mid, dist_pocket)
            late_far = float(np.mean(dist_out[half:][w_ok[half:]] > 0.95)) if np.any(w_ok[half:]) else 0.0
            return_veto = min(1.0, early_pocket * late_far * 1.4)

            # Combine spatio-temporal graph logit
            logit = (
                -2.35
                + 1.65 * reach_score
                + 1.95 * tuck_score
                + 1.80 * dwell_score
                + 0.75 * (reach_score * tuck_score * dwell_score)
                - 2.20 * phone_veto
                - 1.60 * walk_veto
                - 2.10 * return_veto
            )
            prob = _sigmoid(logit)

            if prob > best_prob:
                best_prob = prob
                if phone_veto >= 0.55:
                    phase = "Telefon/Normal"
                elif return_veto >= 0.45:
                    phase = "Rafa Birakma"
                elif walk_veto >= 0.55:
                    phase = "Yuruyor"
                elif prob >= 0.68:
                    phase = "Gizleme Suphesi"
                elif tuck_score >= 0.45 and reach_score >= 0.35:
                    phase = "Cebe Yonelim"
                elif reach_score >= 0.45:
                    phase = "Uzaniyor"
                else:
                    phase = "Normal"
                best_detail = {
                    "prob": round(float(prob), 4),
                    "phase": phase,
                    "reach_score": round(float(reach_score), 3),
                    "tuck_score": round(float(tuck_score), 3),
                    "dwell_score": round(float(dwell_score), 3),
                    "phone_veto": round(float(phone_veto), 3),
                    "walk_veto": round(float(walk_veto), 3),
                    "return_veto": round(float(return_veto), 3),
                }

        # Seamlessly blend overnight-trained ST-GCN ONNX probability (<0.5ms CPU) when available
        if self._onnx_clf is not None and best_detail["phone_veto"] < 0.58 and best_detail["return_veto"] < 0.55:
            try:
                onnx_p = self._onnx_clf.predict_prob(seq, use_flip_tta=False)
                if onnx_p is not None:
                    blended = 0.55 * float(onnx_p) + 0.45 * float(best_detail["prob"])
                    best_detail["onnx_prob"] = round(float(onnx_p), 4)
                    best_detail["prob"] = round(float(blended), 4)
            except Exception:
                pass

        return best_detail

    def predict_prob(self, seq: Optional[np.ndarray], use_flip_tta: bool = False) -> Optional[float]:
        res = self.analyze_sequence(seq)
        return float(res["prob"]) if seq is not None else None
