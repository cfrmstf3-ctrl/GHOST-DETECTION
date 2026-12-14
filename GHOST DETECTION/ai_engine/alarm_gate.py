"""Learned alarm gate (cascade second stage).

The live pipeline first produces *raw alarm candidates* with high recall: the hand-trajectory rule
(store item -> pocket / bag / coat), direct bag insertion, and the camera models (shop crop model,
R(2+1)D + multimodal head). Each candidate is held for ``CONFIRM_DELAY_SEC``; then a small gradient
boosted model, trained on labelled store clips, looks at the person's last seconds *and* the second
after the candidate and confirms or drops it. The post-event second lets the model see a hand going
back out to the shelf (put-back) or an item still held openly. A camera-model-only spike with no
hand evidence is learned to be weak.

Shared by the live detector and the offline training / evaluation scripts, so the features are
computed by exactly the same code in both places.
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence

import numpy as np

CONFIRM_DELAY_SEC = 1.0
PRE_SEC = 4.0
HISTORY_SEC = PRE_SEC + CONFIRM_DELAY_SEC + 1.0
# Raw candidates are produced with the "high" rule / camera-model settings; the user's sensitivity
# then only moves the gate threshold.
GENERATOR_SENSITIVITY = 0.78

# Candidate bits
CAND_RULE = 1
CAND_BAG = 2
CAND_VISUAL_HIT = 4
CAND_VISUAL_SUSTAINED = 8
CAND_MM = 16
# Weak candidates derived from the record itself (so the gate also sees thefts the rules miss):
CAND_CARRY_END = 32   # a hand that carried a store item stops carrying (hidden somewhere, or put back)
CAND_SHOP_PEAK = 64   # the shop crop model leans to "shoplifting" without reaching its own threshold
CAND_BITS = (CAND_RULE, CAND_BAG, CAND_VISUAL_HIT, CAND_VISUAL_SUSTAINED, CAND_MM, CAND_CARRY_END, CAND_SHOP_PEAK)
SHOP_PEAK_MIN = 0.30

_WRIST_STATE_CODE = {"BOS": 0.0, "KENDINDEN": 1.0, "DISARDAN": 2.0}

ROW_FIELDS: List[str] = (
    ["t", "fw", "fh", "x1", "y1", "x2", "y2"]
    + [f"k{i}{a}" for i in range(17) for a in ("x", "y")]
    + [f"c{i}" for i in range(17)]
    + [
        "st_l", "st_r", "own_l", "own_r", "ext_carry", "bag_box",
        "s_score", "n_score", "shop_ema", "skel_prob", "phone_veto", "return_veto",
        "mm_p", "t_shop", "t_place", "item_found", "phone_found", "cand",
        "near_shelf", "in_cashier", "phone_supp", "n_persons", "refined",
    ]
)
R = {name: i for i, name in enumerate(ROW_FIELDS)}
ROW_LEN = len(ROW_FIELDS)
_KX = R["k0x"]
_KC = R["c0"]


def make_row(
    *,
    t: float,
    frame_wh: Sequence[int],
    bbox: Sequence[float],
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    intake: Any,
    sig: Dict[str, float],
) -> np.ndarray:
    """One per-frame, per-person record (raw pixels; normalisation happens in ``window_features``)."""
    row = np.zeros(ROW_LEN, dtype=np.float32)
    row[R["t"]] = float(t)
    row[R["fw"]], row[R["fh"]] = float(frame_wh[0]), float(frame_wh[1])
    row[R["x1"]:R["y2"] + 1] = [float(v) for v in bbox[:4]]
    if kps is not None and confs is not None and len(kps) >= 17 and len(confs) >= 17:
        row[_KX:_KX + 34] = np.asarray(kps[:17], dtype=np.float32).reshape(-1)
        row[_KC:_KC + 17] = np.asarray(confs[:17], dtype=np.float32)
    if intake is not None:
        row[R["st_l"]] = _WRIST_STATE_CODE.get(str(intake.left.state), 0.0)
        row[R["st_r"]] = _WRIST_STATE_CODE.get(str(intake.right.state), 0.0)
        row[R["own_l"]] = float(bool(getattr(intake.left, "origin_own", False)))
        row[R["own_r"]] = float(bool(getattr(intake.right, "origin_own", False)))
        row[R["ext_carry"]] = float(bool(intake.has_external_carry()))
        row[R["bag_box"]] = float(intake.candidate_bag_box is not None)
    for key in (
        "s_score", "n_score", "shop_ema", "skel_prob", "phone_veto", "return_veto", "mm_p", "t_shop",
        "t_place", "item_found", "phone_found", "cand", "near_shelf", "in_cashier", "phone_supp",
        "n_persons", "refined",
    ):
        if key in sig and sig[key] is not None:
            row[R[key]] = float(sig[key])
    return row


def derived_bits(prev: Optional[np.ndarray], row: np.ndarray) -> int:
    """Weak candidate bits of ``row`` given the person's previous record (same in live and offline)."""
    if row[R["phone_supp"]] > 0 or row[R["in_cashier"]] > 0:
        return 0
    bits = 0
    if prev is not None and 0.0 < float(row[R["t"]] - prev[R["t"]]) <= 0.6:
        for k in ("st_l", "st_r"):
            if prev[R[k]] == 2.0 and row[R[k]] != 2.0:
                bits |= CAND_CARRY_END
    s, n = float(row[R["s_score"]]), float(row[R["n_score"]])
    if s >= SHOP_PEAK_MIN and s > n + 0.05:
        bits |= CAND_SHOP_PEAK
    return bits


def augment_track_rows(rows: np.ndarray) -> np.ndarray:
    """Offline: OR the derived weak bits into the ``cand`` column of one person's time-sorted records."""
    out = rows.copy()
    for i in range(out.shape[0]):
        prev = out[i - 1] if i > 0 else None
        out[i, R["cand"]] = float(int(out[i, R["cand"]]) | derived_bits(prev, out[i]))
    return out


class TrackHistory:
    """Rolling per-person record of the last ``HISTORY_SEC`` seconds."""

    __slots__ = ("rows", "first_t")

    def __init__(self) -> None:
        self.rows: Deque[np.ndarray] = deque()
        self.first_t: Optional[float] = None

    def append(self, row: np.ndarray) -> None:
        t = float(row[R["t"]])
        if self.rows and t < float(self.rows[-1][R["t"]]):
            self.rows.clear()
            self.first_t = None
        if self.first_t is None:
            self.first_t = t
        self.rows.append(row)
        while self.rows and t - float(self.rows[0][R["t"]]) > HISTORY_SEC:
            self.rows.popleft()

    def array(self) -> np.ndarray:
        if not self.rows:
            return np.zeros((0, ROW_LEN), dtype=np.float32)
        return np.stack(list(self.rows))


# --------------------------------------------------------------------------- features

KP_L_SH, KP_R_SH, KP_L_EL, KP_R_EL, KP_L_WR, KP_R_WR, KP_L_HIP, KP_R_HIP = 5, 6, 7, 8, 9, 10, 11, 12
_CONF_OK = 0.30


def _kp(rows: np.ndarray, i: int) -> np.ndarray:
    return rows[:, _KX + 2 * i:_KX + 2 * i + 2]


def _kc(rows: np.ndarray, i: int) -> np.ndarray:
    return rows[:, _KC + i]


def _derived(rows: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-row body-normalised kinematics."""
    x1, y1, x2, y2 = (rows[:, R[k]] for k in ("x1", "y1", "x2", "y2"))
    bh = np.maximum(8.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    sh_ok = (_kc(rows, KP_L_SH) >= _CONF_OK) & (_kc(rows, KP_R_SH) >= _CONF_OK)
    hp_ok = (_kc(rows, KP_L_HIP) >= _CONF_OK) & (_kc(rows, KP_R_HIP) >= _CONF_OK)
    sh_mid = 0.5 * (_kp(rows, KP_L_SH) + _kp(rows, KP_R_SH))
    hp_mid = 0.5 * (_kp(rows, KP_L_HIP) + _kp(rows, KP_R_HIP))
    sh_mid = np.where(sh_ok[:, None], sh_mid, np.stack([cx, y1 + 0.22 * bh], axis=1))
    hp_mid = np.where(hp_ok[:, None], hp_mid, np.stack([cx, y1 + 0.52 * bh], axis=1))
    torso_h = np.linalg.norm(sh_mid - hp_mid, axis=1)
    torso_h = np.maximum(torso_h, 0.18 * bh)
    center = 0.5 * (sh_mid + hp_mid)
    sh_w = np.abs(_kp(rows, KP_L_SH)[:, 0] - _kp(rows, KP_R_SH)[:, 0])
    half_w = 0.5 * np.where(sh_ok, np.maximum(sh_w, 0.25 * torso_h), 0.45 * torso_h)
    t = rows[:, R["t"]]
    out: Dict[str, np.ndarray] = {
        "torso_h": torso_h,
        "torso_vis": (sh_ok.astype(np.float32) + hp_ok.astype(np.float32)) * 0.5,
        "scale": bh / np.maximum(1.0, rows[:, R["fh"]]),
    }
    dt = np.diff(t, prepend=t[:1])
    dt = np.where(dt <= 1e-3, np.nan, dt)
    body_v = np.linalg.norm(np.diff(center, axis=0, prepend=center[:1]), axis=1) / torso_h / dt
    out["body_speed"] = np.nan_to_num(body_v, nan=0.0)
    for side, (wi, ei, si) in (("l", (KP_L_WR, KP_L_EL, KP_L_SH)), ("r", (KP_R_WR, KP_R_EL, KP_R_SH))):
        w = _kp(rows, wi)
        ok = _kc(rows, wi) >= _CONF_OK
        # Reach: how far the hand is outside the torso band sideways plus how far above the shoulders.
        # A hand hanging at the side or below the hips is not a reach.
        side_out = np.maximum(0.0, np.abs(w[:, 0] - center[:, 0]) - half_w)
        up_out = np.maximum(0.0, sh_mid[:, 1] - w[:, 1])
        dist = (side_out + up_out) / torso_h
        hip_d = np.linalg.norm(w - hp_mid, axis=1) / torso_h
        e, s = _kp(rows, ei), _kp(rows, si)
        v1, v2 = s - e, w - e
        cosang = np.sum(v1 * v2, axis=1) / np.maximum(1e-6, np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
        ang = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
        ang_ok = ok & (_kc(rows, ei) >= _CONF_OK) & (_kc(rows, si) >= _CONF_OK)
        spd = np.linalg.norm(np.diff(w, axis=0, prepend=w[:1]), axis=1) / torso_h / dt
        ok_prev = np.concatenate([[False], ok[:-1]])
        out[f"ok_{side}"] = ok
        out[f"dist_{side}"] = np.where(ok, dist, np.nan)
        out[f"hip_{side}"] = np.where(ok, hip_d, np.nan)
        out[f"ang_{side}"] = np.where(ang_ok, ang, np.nan)
        out[f"spd_{side}"] = np.where(ok & ok_prev, np.nan_to_num(spd, nan=np.nan), np.nan)
    both = out["ok_l"] & out["ok_r"]
    hands = np.linalg.norm(_kp(rows, KP_L_WR) - _kp(rows, KP_R_WR), axis=1) / torso_h
    out["hands"] = np.where(both, hands, np.nan)
    return out


def _nanmax(a: np.ndarray, default: float = 0.0) -> float:
    a = a[np.isfinite(a)] if a.size else a
    return float(np.max(a)) if a.size else default


def _nanmin(a: np.ndarray, default: float = 0.0) -> float:
    a = a[np.isfinite(a)] if a.size else a
    return float(np.min(a)) if a.size else default


def _nanmean(a: np.ndarray, default: float = 0.0) -> float:
    a = a[np.isfinite(a)] if a.size else a
    return float(np.mean(a)) if a.size else default


FEATURE_NAMES: List[str] = (
    [f"ev_{b}" for b in CAND_BITS]
    + [f"cnt_{b}" for b in CAND_BITS]
    + [
        "s_max", "s_mean", "n_mean", "n_min", "ema_max", "skel_max", "phone_veto_max", "return_veto_max",
        "mm_max", "tshop_max", "tplace_max", "s_max_post",
        "dis_frac_pre", "ken_frac_pre", "dis_frac_post", "own_pre", "ext_frac_pre", "bag_frac",
        "item_found", "phone_found",
        "reach_max_pre", "reach_max_post", "reach_mean_pre", "reach_at_ev", "reach_post_gain",
        "hip_min_last1", "hip_min_post", "hidden_frac_last1", "hidden_frac_post", "valid_frac_pre",
        "wspd_max_pre", "wspd_mean_pre", "ang_min_pre", "hands_min_pre", "body_spd_pre",
        "body_spd_post", "far_frac_post",
        "scale", "kp_conf", "torso_vis", "age", "n_persons", "near_shelf", "in_cashier", "refined_frac",
        "n_rows_pre", "dur_pre",
    ]
)
N_FEATURES = len(FEATURE_NAMES)


def window_features(rows: np.ndarray, t_event: float, cand_bits: int, first_t: Optional[float] = None) -> np.ndarray:
    """Features of one candidate from the rows of its person (any time span; the window is cut here)."""
    f = np.zeros(N_FEATURES, dtype=np.float32)
    if rows.size == 0:
        return f
    t = rows[:, R["t"]]
    w = rows[(t >= t_event - PRE_SEC) & (t <= t_event + CONFIRM_DELAY_SEC + 1e-6)]
    if w.shape[0] == 0:
        return f
    tw = w[:, R["t"]]
    pre = tw <= t_event + 1e-6
    post = ~pre
    last1 = pre & (tw >= t_event - 1.0)
    d = _derived(w)
    i = 0
    for b in CAND_BITS:
        f[i] = 1.0 if (cand_bits & b) else 0.0
        i += 1
    cand = w[:, R["cand"]].astype(np.int64)
    for b in CAND_BITS:
        f[i] = float(np.count_nonzero(cand & b))
        i += 1

    def col(name: str, mask: Optional[np.ndarray] = None) -> np.ndarray:
        c = w[:, R[name]]
        return c if mask is None else c[mask]

    vals = [
        _nanmax(col("s_score")), _nanmean(col("s_score")), _nanmean(col("n_score")), _nanmin(col("n_score")),
        _nanmax(col("shop_ema")), _nanmax(col("skel_prob")), _nanmax(col("phone_veto")), _nanmax(col("return_veto")),
        _nanmax(col("mm_p")), _nanmax(col("t_shop")), _nanmax(col("t_place")), _nanmax(col("s_score", post)),
    ]
    st_dis = (col("st_l") == 2.0) | (col("st_r") == 2.0)
    st_ken = (col("st_l") == 1.0) | (col("st_r") == 1.0)
    own = ((col("st_l") == 2.0) & (col("own_l") > 0)) | ((col("st_r") == 2.0) & (col("own_r") > 0))
    vals += [
        _nanmean(st_dis[pre].astype(np.float32)), _nanmean(st_ken[pre].astype(np.float32)),
        _nanmean(st_dis[post].astype(np.float32), default=-1.0), _nanmax(own[pre].astype(np.float32)),
        _nanmean(col("ext_carry", pre)), _nanmean(col("bag_box")),
        _nanmax(col("item_found")), _nanmax(col("phone_found")),
    ]
    reach = np.fmax(d["dist_l"], d["dist_r"])
    hip = np.fmin(d["hip_l"], d["hip_r"])
    hidden = (~d["ok_l"]) | (~d["ok_r"])
    valid = d["ok_l"] | d["ok_r"]
    wspd = np.fmax(d["spd_l"], d["spd_r"])
    ang = np.fmin(d["ang_l"], d["ang_r"])
    ev_idx = int(np.nonzero(pre)[0][-1]) if np.any(pre) else 0
    reach_ev = float(reach[ev_idx]) if np.isfinite(reach[ev_idx]) else 0.0
    reach_post = _nanmax(reach[post], default=reach_ev)
    vals += [
        _nanmax(reach[pre]), reach_post, _nanmean(reach[pre]), reach_ev, reach_post - reach_ev,
        _nanmin(hip[last1], default=3.0), _nanmin(hip[post], default=3.0),
        _nanmean(hidden[last1].astype(np.float32)), _nanmean(hidden[post].astype(np.float32), default=-1.0),
        _nanmean(valid[pre].astype(np.float32)),
        _nanmax(wspd[pre]), _nanmean(wspd[pre]), _nanmin(ang[pre], default=180.0), _nanmin(d["hands"][pre], default=3.0),
        _nanmean(d["body_speed"][pre]), _nanmean(d["body_speed"][post], default=-1.0),
        _nanmean((reach[post] > 0.4).astype(np.float32), default=-1.0),
    ]
    kc = w[:, _KC:_KC + 17]
    age = (t_event - first_t) if first_t is not None else (t_event - float(t[0]))
    vals += [
        _nanmean(d["scale"]), float(np.mean(kc)), _nanmean(d["torso_vis"]), float(min(10.0, max(0.0, age))),
        _nanmean(col("n_persons")), _nanmax(col("near_shelf")), _nanmax(col("in_cashier")), _nanmean(col("refined")),
        float(np.count_nonzero(pre)), float(tw[pre][-1] - tw[pre][0]) if np.count_nonzero(pre) > 1 else 0.0,
    ]
    f[i:i + len(vals)] = np.asarray(vals, dtype=np.float32)
    return np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)


# --------------------------------------------------------------------------- model

class AlarmGate:
    """Gradient-boosted trees exported to JSON (no pickle; pure numpy inference)."""

    def __init__(self, spec: Dict[str, Any]) -> None:
        self.spec = spec
        self.features: List[str] = list(spec["features"])
        if self.features != FEATURE_NAMES:
            raise ValueError("alarm gate feature list does not match this engine")
        self.baseline = float(spec["baseline"])
        self.trees = [
            {k: np.asarray(v) for k, v in tree.items()}
            for tree in spec["trees"]
        ]
        self.thresholds: Dict[str, float] = {k: float(v) for k, v in spec["thresholds"].items()}
        self.version = str(spec.get("version", ""))

    @classmethod
    def load(cls, path: Path) -> Optional["AlarmGate"]:
        try:
            spec = json.loads(Path(path).read_text(encoding="utf-8"))
            return cls(spec)
        except Exception:
            return None

    def raw_score(self, x: np.ndarray) -> float:
        s = self.baseline
        for tr in self.trees:
            node = 0
            left, right, feat, thr, leaf, val = tr["left"], tr["right"], tr["feat"], tr["thr"], tr["leaf"], tr["value"]
            while not leaf[node]:
                node = int(left[node]) if float(x[int(feat[node])]) <= float(thr[node]) else int(right[node])
            s += float(val[node])
        return s

    def prob(self, x: np.ndarray) -> float:
        z = self.raw_score(x)
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def threshold_for(self, sensitivity: float) -> float:
        if sensitivity >= 0.75:
            return self.thresholds.get("high", 0.3)
        if sensitivity <= 0.55:
            return self.thresholds.get("low", 0.6)
        return self.thresholds.get("medium", 0.45)


def export_hgb(model: Any, thresholds: Dict[str, float], version: str) -> Dict[str, Any]:
    """Export a fitted sklearn HistGradientBoostingClassifier (binary) to the JSON spec."""
    trees = []
    for it in model._predictors:
        nodes = it[0].nodes
        trees.append({
            "left": nodes["left"].astype(int).tolist(),
            "right": nodes["right"].astype(int).tolist(),
            "feat": nodes["feature_idx"].astype(int).tolist(),
            "thr": [float(v) for v in nodes["num_threshold"]],
            "leaf": nodes["is_leaf"].astype(int).tolist(),
            "value": [float(v) for v in nodes["value"]],
        })
    base = np.asarray(model._baseline_prediction).reshape(-1)
    return {
        "version": version,
        "features": FEATURE_NAMES,
        "baseline": float(base[0]),
        "trees": trees,
        "thresholds": thresholds,
    }
