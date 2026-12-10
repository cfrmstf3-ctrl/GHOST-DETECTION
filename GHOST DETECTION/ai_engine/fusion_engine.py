"""CPU-lightweight Pose Kinematics & Multi-Signal Score Fusion Engine for Ghost Detection.

Why this exists:
  Single-frame YOLO detectors hit a ~55-65% recall ceiling on unseen overhead CCTV
  cameras while still firing false positives on 15-35% of normal shopping clips.
  Hard AND-gates on static single-frame pose kill recall further (e.g. 1.8% on SD2).

This module fuses three complementary, CPU-friendly signals per tracked person:
  1. Spatial appearance trajectory (YOLOv8 shoplifting + suspicious + normal margin)
  2. Scale-invariant pose kinematics (Reach -> Tuck trajectory, pocket dwell,
     wrist retraction velocity, torso lean, plus Pocket -> Shelf placing & face vetoes)
  3. On-demand 2nd-stage temporal action verifier (R(2+1)D-18 INT8 ONNX at 4 FPS)
     used BIDIRECTIONALLY: rescues low-confidence distant CCTV thefts AND vetoes
     high-confidence normal/placing false positives.

Runtime cost: < 0.2 ms per tracked person on CPU (pure math, no heavy model).
Can be calibrated on any CPU in < 5 seconds using `calibrate_fusion.py` -> `fusion_weights.json`.
"""

from __future__ import annotations

import collections
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

# COCO-17 keypoint indices
KP_NOSE = 0
KP_L_EYE = 1
KP_R_EYE = 2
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

FEATURE_NAMES: Tuple[str, ...] = (
    "yolo_shop_peak",        # Max shoplifting class prob in recent window
    "yolo_shop_ema",         # Exponential moving average of shoplifting prob
    "yolo_shop_ratio",       # Fraction of recent frames with shoplifting >= 0.35
    "yolo_susp_ema",         # EMA of suspicious (class 1) prob
    "yolo_margin",           # Best (shop - normal) margin in recent window
    "pose_conceal_ratio",    # Fraction of recent pose frames showing pocket/jacket tuck
    "pose_reach_to_tuck",    # Strength of shelf/extended-arm -> torso/pocket transition
    "pose_retract_speed",    # Normalized inward wrist retraction velocity
    "pose_torso_lean",       # Forward/sideways lean or head-turn scanning signal
    "pose_pocket_dwell",     # Sustained tuck duration after a reach
    "temp_shop_prob",        # 2nd-stage temporal P(shoplifting)
    "temp_normal_prob",      # 2nd-stage temporal P(normal)
    "temp_placing_prob",     # 2nd-stage temporal P(placing)
    "temp_available",        # 1.0 if temporal verifier ran on this track, else 0.0
)

# Careful default priors (used before camera/dataset calibration writes fusion_weights.json).
# Designed for balanced high recall + low FPR on unseen CCTV + close-up clips.
DEFAULT_WEIGHTS: Dict[str, Any] = {
    "version": 1,
    "bias": -2.10,
    "threshold": 0.50,
    "candidate_threshold": 0.18,
    "temporal_veto_normal": 0.78,
    "temporal_veto_placing": 0.55,
    "weights": {
        "yolo_shop_peak": 1.35,
        "yolo_shop_ema": 1.25,
        "yolo_shop_ratio": 0.75,
        "yolo_susp_ema": 0.55,
        "yolo_margin": 0.50,
        "pose_conceal_ratio": 0.95,
        "pose_reach_to_tuck": 1.25,
        "pose_retract_speed": 0.40,
        "pose_torso_lean": 0.20,
        "pose_pocket_dwell": 0.65,
        "temp_shop_prob": 3.40,
        "temp_normal_prob": -2.10,
        "temp_placing_prob": -2.20,
        "temp_available": -0.20,
    },
}


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(50.0, x))
        return 1.0 / (1.0 + z)
    z = math.exp(max(-50.0, x))
    return z / (1.0 + z)


def _clamp01(v: float) -> float:
    return 0.0 if v <= 0.0 else (1.0 if v >= 1.0 else float(v))


def _kp_ok(kps: Any, confs: Any, idx: int, min_c: float) -> bool:
    if idx >= len(confs) or idx >= len(kps):
        return False
    if float(confs[idx]) < min_c:
        return False
    return float(kps[idx][0]) > 1.0 and float(kps[idx][1]) > 1.0


def _joint_angle(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    bax = float(a[0]) - float(b[0])
    bay = float(a[1]) - float(b[1])
    bcx = float(c[0]) - float(b[0])
    bcy = float(c[1]) - float(b[1])
    na = math.hypot(bax, bay)
    nb = math.hypot(bcx, bcy)
    denom = na * nb + 1e-6
    cos_v = max(-1.0, min(1.0, (bax * bcx + bay * bcy) / denom))
    return math.degrees(math.acos(cos_v))


def judge_pose_scale_invariant(
    kps: Any,
    confs: Any,
    bbox: Tuple[int, int, int, int],
) -> Dict[str, Any]:
    """Scale-invariant pose inspection that works on both close-up and distant CCTV.

    Fixes three key bugs from the legacy static check:
      1. `medial` margin scales with body width (`0.035 * bw`) instead of hardcoded 6px.
      2. Pocket/coat/bag zone covers lower-chest to upper-thigh (`hy + 0.22 * span`)
         and side pockets (`dx < 0.28`), not just center-torso.
      3. Tolerates partial elbow occlusion on distant overhead CCTV when wrist is
         clearly tucked into the torso/pocket band.

    Returns a dict with:
      verdict: 'conceal' | 'reach' | 'handface' | 'nobody' | 'neutral' | 'unknown'
      conceal_strength: float in [0, 1]
      reach_strength: float in [0, 1]
      min_wrist_dx: float (normalized distance of closest wrist to torso center)
      max_wrist_dx: float (normalized distance of farthest wrist from torso center)
      torso_lean: float in [0, 1]
    """
    x1, y1, x2, y2 = bbox
    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))

    out: Dict[str, Any] = {
        "verdict": "unknown",
        "conceal_strength": 0.0,
        "reach_strength": 0.0,
        "min_wrist_dx": 1.0,
        "max_wrist_dx": 0.0,
        "torso_lean": 0.0,
    }

    nose_ok = _kp_ok(kps, confs, KP_NOSE, 0.45)
    hip_l = _kp_ok(kps, confs, KP_L_HIP, 0.30)
    hip_r = _kp_ok(kps, confs, KP_R_HIP, 0.30)
    sh_l = _kp_ok(kps, confs, KP_L_SHOULDER, 0.30)
    sh_r = _kp_ok(kps, confs, KP_R_SHOULDER, 0.30)

    if nose_ok and not hip_l and not hip_r and not (sh_l and sh_r):
        out["verdict"] = "nobody"
        return out
    if not hip_l and not hip_r:
        # On overhead CCTV, hips can be hidden by a shelf/counter even when shoulders+wrists show.
        # If nose is prominent and box is short/square, treat as nobody; otherwise unknown.
        if nose_ok and (bh / bw) < 1.35:
            out["verdict"] = "nobody"
            return out
        return out

    torso_pts = []
    for idx in (KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP, KP_R_HIP):
        if _kp_ok(kps, confs, idx, 0.30):
            torso_pts.append((float(kps[idx][0]), float(kps[idx][1])))
    if len(torso_pts) < 2:
        out["verdict"] = "nobody" if nose_ok else "unknown"
        return out

    tcx = sum(p[0] for p in torso_pts) / len(torso_pts)
    sh_pts = [
        (float(kps[i][0]), float(kps[i][1]))
        for i in (KP_L_SHOULDER, KP_R_SHOULDER)
        if _kp_ok(kps, confs, i, 0.30)
    ]
    hip_pts = [
        (float(kps[i][0]), float(kps[i][1]))
        for i in (KP_L_HIP, KP_R_HIP)
        if _kp_ok(kps, confs, i, 0.30)
    ]
    avg_sy = (sum(p[1] for p in sh_pts) / len(sh_pts)) if sh_pts else (y1 + 0.25 * bh)
    avg_hy = (sum(p[1] for p in hip_pts) / len(hip_pts)) if hip_pts else (y1 + 0.60 * bh)
    avg_sx = (sum(p[0] for p in sh_pts) / len(sh_pts)) if sh_pts else tcx
    avg_hx = (sum(p[0] for p in hip_pts) / len(hip_pts)) if hip_pts else tcx
    span = max(8.0, avg_hy - avg_sy)

    # Torso lean (leaning toward shelf / hiding item against body)
    lean_ratio = abs(avg_sx - avg_hx) / max(8.0, span)
    out["torso_lean"] = _clamp01((lean_ratio - 0.12) / 0.35)

    # Shoulder width estimate (scale reference for hand-to-face check)
    sw = bw * 0.45
    if sh_l and sh_r:
        sw = max(bw * 0.20, abs(float(kps[KP_L_SHOULDER][0]) - float(kps[KP_R_SHOULDER][0])))

    # Veto: hand near face/ear (phone call, scratching, adjusting glasses/mask)
    if nose_ok:
        nx, ny = float(kps[KP_NOSE][0]), float(kps[KP_NOSE][1])
        for w_idx in (KP_L_WRIST, KP_R_WRIST):
            if not _kp_ok(kps, confs, w_idx, 0.38):
                continue
            wx, wy = float(kps[w_idx][0]), float(kps[w_idx][1])
            dist = math.hypot(wx - nx, wy - ny)
            if dist < max(0.22 * bw, 0.52 * sw) and wy <= ny + 0.45 * max(sw, 1.0):
                out["verdict"] = "handface"
                return out

    best_conceal = 0.0
    best_reach = 0.0
    min_dx = 1.0
    max_dx = 0.0

    for w_idx, e_idx, h_idx, s_idx in (
        (KP_L_WRIST, KP_L_ELBOW, KP_L_HIP, KP_L_SHOULDER),
        (KP_R_WRIST, KP_R_ELBOW, KP_R_HIP, KP_R_SHOULDER),
    ):
        if not _kp_ok(kps, confs, w_idx, 0.35):
            continue
        wx, wy = float(kps[w_idx][0]), float(kps[w_idx][1])
        dx = abs(wx - tcx) / bw
        min_dx = min(min_dx, dx)
        max_dx = max(max_dx, dx)

        # Arm reach away from torso (e.g. reaching toward a shelf)
        if dx > 0.34:
            reach_s = _clamp01((dx - 0.34) / 0.26)
            best_reach = max(best_reach, reach_s)

        sy = float(kps[s_idx][1]) if _kp_ok(kps, confs, s_idx, 0.30) else avg_sy
        hy = float(kps[h_idx][1]) if _kp_ok(kps, confs, h_idx, 0.30) else avg_hy
        local_span = max(8.0, hy - sy)

        # Expanded pocket / inside-jacket / waist-bag band (scale invariant)
        in_y = (sy + 0.28 * local_span) <= wy <= (hy + 0.22 * local_span)
        in_x = dx < 0.28
        if not (in_y and in_x):
            continue

        elbow_ok = _kp_ok(kps, confs, e_idx, 0.30)
        sh_ok = _kp_ok(kps, confs, s_idx, 0.30)
        if elbow_ok and sh_ok:
            angle = _joint_angle(kps[s_idx], kps[e_idx], kps[w_idx])
            ex = float(kps[e_idx][0])
            # Scale-invariant medial check: wrist closer to torso centerline than elbow
            medial = abs(wx - tcx) + (0.035 * bw) < abs(ex - tcx)
            bent = angle < 132.0
            if bent and medial:
                # Stronger when wrist is deeply tucked and elbow clearly bent
                depth = _clamp01((0.28 - dx) / 0.20)
                bend_s = _clamp01((135.0 - angle) / 65.0)
                score = 0.55 + 0.25 * depth + 0.20 * bend_s
                best_conceal = max(best_conceal, _clamp01(score))
            elif bent and dx < 0.18:
                # Tightly tucked across center torso (side view where elbow overlaps torso)
                best_conceal = max(best_conceal, 0.60)
        elif dx < 0.19 and float(confs[w_idx]) >= 0.45:
            # Partial elbow occlusion on distant overhead CCTV: wrist confidently inside torso band
            best_conceal = max(best_conceal, 0.52)

    out["min_wrist_dx"] = round(min_dx, 4)
    out["max_wrist_dx"] = round(max_dx, 4)
    out["conceal_strength"] = round(best_conceal, 4)
    out["reach_strength"] = round(best_reach, 4)

    if best_conceal >= 0.50:
        out["verdict"] = "conceal"
    elif best_reach >= 0.35:
        out["verdict"] = "reach"
    else:
        out["verdict"] = "neutral"
    return out


@dataclass
class TrackSignalState:
    """Rolling per-person multi-signal temporal state (time-aware, CPU-tiny)."""

    shop_scores: Deque[Tuple[float, float]] = field(default_factory=lambda: collections.deque(maxlen=24))
    susp_scores: Deque[Tuple[float, float]] = field(default_factory=lambda: collections.deque(maxlen=24))
    norm_scores: Deque[Tuple[float, float]] = field(default_factory=lambda: collections.deque(maxlen=24))
    pose_conceal: Deque[Tuple[float, float]] = field(default_factory=lambda: collections.deque(maxlen=16))
    pose_reach: Deque[Tuple[float, float]] = field(default_factory=lambda: collections.deque(maxlen=20))
    wrist_min_dx: Deque[Tuple[float, float]] = field(default_factory=lambda: collections.deque(maxlen=16))
    torso_leans: Deque[Tuple[float, float]] = field(default_factory=lambda: collections.deque(maxlen=12))

    shop_ema: float = 0.0
    susp_ema: float = 0.0
    last_reach_ts: float = -1e9
    peak_reach_strength: float = 0.0
    reach_to_tuck_score: float = 0.0
    pocket_dwell_after_reach: float = 0.0
    retract_speed_peak: float = 0.0

    # Last 2nd-stage temporal verifier reading
    temp_available: float = 0.0
    temp_shop_prob: float = 0.0
    temp_normal_prob: float = 0.0
    temp_placing_prob: float = 0.0
    last_temp_ts: float = -1e9
    last_tube_sample_ts: float = -1e9

    def reset_alarm_evidence(self) -> None:
        self.shop_scores.clear()
        self.susp_scores.clear()
        self.pose_conceal.clear()
        self.shop_ema = 0.0
        self.susp_ema = 0.0
        self.reach_to_tuck_score = 0.0
        self.pocket_dwell_after_reach = 0.0
        self.retract_speed_peak = 0.0
        self.temp_available = 0.0
        self.temp_shop_prob = 0.0
        self.temp_normal_prob = 0.0
        self.temp_placing_prob = 0.0

    def _prune(self, dq: Deque[Tuple[float, float]], now: float, horizon: float = 5.0) -> None:
        while dq and (now - dq[0][0]) > horizon:
            dq.popleft()

    def update_yolo(self, now: float, shop_conf: float, susp_conf: float, norm_conf: float) -> None:
        s = _clamp01(shop_conf)
        u = _clamp01(susp_conf)
        n = _clamp01(norm_conf)
        self.shop_scores.append((now, s))
        self.susp_scores.append((now, u))
        self.norm_scores.append((now, n))
        self._prune(self.shop_scores, now, 4.5)
        self._prune(self.susp_scores, now, 4.5)
        self._prune(self.norm_scores, now, 4.5)
        alpha = 0.35 if s >= self.shop_ema else 0.18
        self.shop_ema = alpha * s + (1.0 - alpha) * self.shop_ema
        alpha_u = 0.30 if u >= self.susp_ema else 0.15
        self.susp_ema = alpha_u * u + (1.0 - alpha_u) * self.susp_ema

    def update_pose(self, now: float, pose_info: Dict[str, Any]) -> None:
        c = _clamp01(float(pose_info.get("conceal_strength", 0.0)))
        r = _clamp01(float(pose_info.get("reach_strength", 0.0)))
        dx = float(pose_info.get("min_wrist_dx", 1.0))
        lean = _clamp01(float(pose_info.get("torso_lean", 0.0)))

        # Compute inward wrist retraction velocity (normalized body-widths / sec)
        if self.wrist_min_dx:
            prev_t, prev_dx = self.wrist_min_dx[-1]
            dt = max(0.05, now - prev_t)
            if dt <= 1.2 and prev_dx > dx:
                inward_v = (prev_dx - dx) / dt
                # Typical fast tuck moves 0.25..0.60 body-widths per second
                v_norm = _clamp01((inward_v - 0.15) / 0.85)
                self.retract_speed_peak = max(self.retract_speed_peak * 0.88, v_norm)
            else:
                self.retract_speed_peak *= 0.90
        self.wrist_min_dx.append((now, dx))
        self.pose_conceal.append((now, c))
        self.pose_reach.append((now, r))
        self.torso_leans.append((now, lean))
        self._prune(self.wrist_min_dx, now, 4.5)
        self._prune(self.pose_conceal, now, 4.5)
        self._prune(self.pose_reach, now, 5.5)
        self._prune(self.torso_leans, now, 4.5)

        if r >= 0.30:
            self.last_reach_ts = now
            self.peak_reach_strength = max(self.peak_reach_strength * 0.85, r)

        # Reach -> Tuck transition within 4.5 seconds is the strongest camera-invariant cue
        since_reach = now - self.last_reach_ts
        if c >= 0.45 and 0.0 <= since_reach <= 4.5:
            recency = 1.0 - (since_reach / 5.5)
            rtt = _clamp01(0.55 * c + 0.45 * self.peak_reach_strength) * recency
            self.reach_to_tuck_score = max(self.reach_to_tuck_score * 0.92, rtt)
            self.pocket_dwell_after_reach = _clamp01(self.pocket_dwell_after_reach + 0.28)
        else:
            self.reach_to_tuck_score *= 0.92
            self.pocket_dwell_after_reach = max(0.0, self.pocket_dwell_after_reach - 0.08)

    def update_temporal(self, now: float, prob_map: Dict[str, float]) -> None:
        self.temp_available = 1.0
        self.temp_shop_prob = _clamp01(float(prob_map.get("shoplifting", 0.0)))
        self.temp_normal_prob = _clamp01(float(prob_map.get("normal", 0.0)))
        self.temp_placing_prob = _clamp01(float(prob_map.get("placing", 0.0)))
        self.last_temp_ts = now

    def extract_features(self, now: float) -> Dict[str, float]:
        self._prune(self.shop_scores, now, 4.5)
        self._prune(self.susp_scores, now, 4.5)
        self._prune(self.norm_scores, now, 4.5)
        self._prune(self.pose_conceal, now, 4.5)

        shop_vals = [v for _, v in self.shop_scores]
        norm_vals = [v for _, v in self.norm_scores]
        conceal_vals = [v for _, v in self.pose_conceal]
        lean_vals = [v for _, v in self.torso_leans]

        shop_peak = max(shop_vals) if shop_vals else 0.0
        shop_ratio = (
            sum(1 for v in shop_vals if v >= 0.35) / max(1, len(shop_vals))
            if shop_vals
            else 0.0
        )
        best_margin = 0.0
        if shop_vals and norm_vals:
            best_margin = max(
                max(0.0, s - n)
                for (_, s), (_, n) in zip(self.shop_scores, self.norm_scores)
            )
        else:
            best_margin = shop_peak

        conceal_ratio = (
            sum(1 for v in conceal_vals if v >= 0.50) / max(1, len(conceal_vals))
            if conceal_vals
            else 0.0
        )
        torso_lean = max(lean_vals) if lean_vals else 0.0

        # Expire stale temporal verdict after 4.0 seconds
        temp_fresh = self.temp_available > 0.5 and (now - self.last_temp_ts) <= 4.0
        return {
            "yolo_shop_peak": round(shop_peak, 4),
            "yolo_shop_ema": round(self.shop_ema, 4),
            "yolo_shop_ratio": round(shop_ratio, 4),
            "yolo_susp_ema": round(self.susp_ema, 4),
            "yolo_margin": round(best_margin, 4),
            "pose_conceal_ratio": round(conceal_ratio, 4),
            "pose_reach_to_tuck": round(self.reach_to_tuck_score, 4),
            "pose_retract_speed": round(self.retract_speed_peak, 4),
            "pose_torso_lean": round(torso_lean, 4),
            "pose_pocket_dwell": round(self.pocket_dwell_after_reach, 4),
            "temp_shop_prob": round(self.temp_shop_prob if temp_fresh else 0.0, 4),
            "temp_normal_prob": round(self.temp_normal_prob if temp_fresh else 0.0, 4),
            "temp_placing_prob": round(self.temp_placing_prob if temp_fresh else 0.0, 4),
            "temp_available": 1.0 if temp_fresh else 0.0,
        }


class FusionScorer:
    """Calibratable multi-signal fusion scorer (loads `fusion_weights.json` if present)."""

    def __init__(self, weights_path: Optional[Path] = None) -> None:
        self.weights_path = weights_path or (Path(__file__).resolve().parent / "fusion_weights.json")
        self.bias: float = float(DEFAULT_WEIGHTS["bias"])
        self.threshold: float = float(DEFAULT_WEIGHTS["threshold"])
        self.candidate_threshold: float = float(DEFAULT_WEIGHTS["candidate_threshold"])
        self.temporal_veto_normal: float = float(DEFAULT_WEIGHTS["temporal_veto_normal"])
        self.temporal_veto_placing: float = float(DEFAULT_WEIGHTS["temporal_veto_placing"])
        self.weights: Dict[str, float] = dict(DEFAULT_WEIGHTS["weights"])
        self.calibrated: bool = False
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if not self.weights_path.is_file():
            return
        try:
            data = json.loads(self.weights_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "weights" not in data:
                return
            self.bias = float(data.get("bias", self.bias))
            self.threshold = float(data.get("threshold", self.threshold))
            self.candidate_threshold = float(data.get("candidate_threshold", self.candidate_threshold))
            self.temporal_veto_normal = float(data.get("temporal_veto_normal", self.temporal_veto_normal))
            self.temporal_veto_placing = float(data.get("temporal_veto_placing", self.temporal_veto_placing))
            loaded_w = data.get("weights", {})
            if isinstance(loaded_w, dict):
                for k in FEATURE_NAMES:
                    if k in loaded_w:
                        self.weights[k] = float(loaded_w[k])
            self.calibrated = True
        except Exception:
            self.calibrated = False

    def candidate_score(self, features: Dict[str, float]) -> float:
        """Fast Stage-1 score (YOLO + Pose only) used to trigger 2nd-stage temporal ONNX on demand."""
        yolo_part = (
            0.48 * features["yolo_shop_peak"]
            + 0.30 * features["yolo_shop_ema"]
            + 0.22 * features["yolo_susp_ema"]
        )
        pose_part = (
            0.45 * features["pose_reach_to_tuck"]
            + 0.35 * features["pose_conceal_ratio"]
            + 0.20 * features["pose_pocket_dwell"]
        )
        return _clamp01(max(yolo_part, 0.65 * yolo_part + 0.55 * pose_part))

    def should_run_temporal(self, features: Dict[str, float], tube_len: int, since_last_temp: float) -> bool:
        """Run CPU INT8 temporal verifier on suspicious tracks (~1.2s) or periodic rescue on tracked people (~1.8s)."""
        if tube_len < 4:
            return False
        if self.candidate_score(features) >= self.candidate_threshold:
            return since_last_temp >= 1.20
        # Direct temporal rescue for short/distant unseen CCTV where single-frame YOLO missed the theft
        return tube_len >= 4 and since_last_temp >= 1.80

    def score(self, features: Dict[str, float], sensitivity: float = 0.65) -> Dict[str, Any]:
        """Compute final fused shoplifting probability and alert decision."""
        # Hard bidirectional temporal vetoes
        if features["temp_available"] > 0.5:
            if features["temp_placing_prob"] >= self.temporal_veto_placing:
                return {
                    "prob": 0.05,
                    "confirmed": False,
                    "veto": "temporal_placing",
                    "threshold": self.threshold,
                }
            # Suppress borderline YOLO/pose false positives when temporal model strongly sees normal
            if (
                features["temp_normal_prob"] >= self.temporal_veto_normal
                and features["yolo_shop_peak"] < 0.85
                and features["pose_reach_to_tuck"] < 0.72
            ):
                return {
                    "prob": 0.12,
                    "confirmed": False,
                    "veto": "temporal_normal",
                    "threshold": self.threshold,
                }

        logit = self.bias
        for k in FEATURE_NAMES:
            logit += self.weights.get(k, 0.0) * float(features.get(k, 0.0))

        # When temporal verifier is unavailable (e.g. short clip < 6 frames or no ONNX),
        # re-center slightly so strong YOLO + pose evidence can still trigger cleanly.
        if features["temp_available"] < 0.5:
            if features["yolo_shop_peak"] >= 0.62 and features["pose_conceal_ratio"] >= 0.50:
                logit += 0.65

        prob = _sigmoid(logit)

        # Map user UI sensitivity (default 0.65) gently around calibrated threshold
        # sensitivity 0.65 -> delta 0.0; higher sensitivity lowers threshold, lower raises it
        sens_delta = (0.65 - float(sensitivity)) * 0.35
        eff_thr = max(0.32, min(0.85, self.threshold + sens_delta))

        # Safety guard: never fire on tiny isolated noise with zero supporting signal
        has_evidence = (
            features["yolo_shop_peak"] >= 0.40
            or features["temp_shop_prob"] >= 0.55
            or (features["pose_reach_to_tuck"] >= 0.55 and features["yolo_susp_ema"] >= 0.30)
        )
        confirmed = bool(has_evidence and prob >= eff_thr)
        return {
            "prob": round(prob, 4),
            "confirmed": confirmed,
            "veto": "",
            "threshold": round(eff_thr, 4),
        }
