"""Post-processing Decision Engine for Ghost Detection:
  1. Temperature Scaling: calibrates raw model probabilities (`p = sigmoid(logit / T)`)
     so a 95% confidence truly corresponds to ~95% empirical accuracy (minimizes NLL & ECE).
  2. Temporal Smoothing (Zamansal Oylama): requires sustained high average confidence
     across consecutive frames/time window rather than single-frame spikes.
  3. Zone Masking (ROI & Exclusion Zones): masks cashier counters, staff areas, and
     blind spots so only active store aisles are analyzed (`zones.json`).
  4. Occlusion Management (Oklüzyon Yönetimi): detects heavy customer overlap or sudden
     silhouette/keypoint collapse, marking the track `Uncertain` while preserving ID.
"""

from __future__ import annotations

import collections
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from native_accel import temporal_smooth_vote_fast


def _clip_prob(p: float) -> float:
    return max(1e-6, min(1.0 - 1e-6, float(p)))


def _prob_to_logit(p: float) -> float:
    cp = _clip_prob(p)
    return math.log(cp / (1.0 - cp))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(50.0, x)))
    z = math.exp(max(-50.0, x))
    return z / (1.0 + z)


def expected_calibration_error(ys: Sequence[int], probs: Sequence[float], n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) across probability bins."""
    n = len(ys)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p <= hi if b == n_bins - 1 else lo <= p < hi)]
        if not idxs:
            continue
        avg_conf = sum(probs[i] for i in idxs) / len(idxs)
        avg_acc = sum(int(ys[i]) for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return round(ece, 4)


def fit_temperature(ys: Sequence[int], raw_probs: Sequence[float]) -> Dict[str, float]:
    """Fit scalar Temperature T minimizing validation Negative Log-Likelihood (NLL)."""
    logits = [_prob_to_logit(p) for p in raw_probs]
    y_arr = [int(y) for y in ys]

    def nll(T: float) -> float:
        total = 0.0
        inv_t = 1.0 / max(0.05, T)
        for y, lg in zip(y_arr, logits):
            p = _clip_prob(_sigmoid(lg * inv_t))
            total -= y * math.log(p) + (1 - y) * math.log(1.0 - p)
        return total / max(1, len(y_arr))

    # Coarse + fine search over T in [0.35, 4.50]
    best_t = 1.0
    best_loss = nll(1.0)
    for k in range(35, 451, 5):
        t = k / 100.0
        loss = nll(t)
        if loss < best_loss:
            best_loss = loss
            best_t = t
    lo, hi = max(0.25, best_t - 0.10), min(5.0, best_t + 0.10)
    for k in range(41):
        t = lo + (hi - lo) * (k / 40.0)
        loss = nll(t)
        if loss < best_loss:
            best_loss = loss
            best_t = t

    cal_probs = [_sigmoid(lg / best_t) for lg in logits]
    return {
        "temperature": round(best_t, 4),
        "nll_before": round(nll(1.0), 4),
        "nll_after": round(best_loss, 4),
        "ece_before": expected_calibration_error(y_arr, raw_probs),
        "ece_after": expected_calibration_error(y_arr, cal_probs),
    }


class TemperatureScaler:
    """Applies fitted temperature scaling to calibrate raw confidence into true probabilities."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = max(0.20, float(temperature))

    def calibrate(self, raw_prob: float) -> float:
        if abs(self.temperature - 1.0) < 1e-4:
            return float(max(0.0, min(1.0, raw_prob)))
        return float(_sigmoid(_prob_to_logit(raw_prob) / self.temperature))


@dataclass
class TemporalVoteTrack:
    """Zamansal Oylama (Temporal Smoothing) state per tracked person.

    Prevents single-frame false alarms by requiring sustained elevated rolling mean
    confidence over `min_votes` frames (or `min_window_sec` at higher FPS).
    """

    history: Deque[Tuple[float, float]] = field(default_factory=lambda: collections.deque(maxlen=30))
    ema_area: float = 0.0
    occluded_frames: int = 0
    is_occluded: bool = False

    def push_score(
        self,
        now: float,
        prob: float,
        threshold: float,
        min_votes: int = 4,
        window_sec: float = 2.0,
    ) -> Tuple[float, bool, int]:
        self.history.append((now, float(prob)))
        while self.history and (now - self.history[0][0]) > max(window_sec, 0.8):
            self.history.popleft()
        vals = [v for _, v in self.history]
        ts_arr = [t for t, _ in self.history]
        n = len(vals)
        if n == 0:
            return 0.0, False, 0
        # Use native C++17 AVX2 temporal voting kernel over rolling window
        take = min(n, max(min_votes, 15))
        mean_p, above_n = temporal_smooth_vote_fast(
            vals[-take:], ts_arr[-take:], now, max(window_sec, 0.8), threshold * 0.90
        )
        sustained = (n >= min_votes) and (mean_p >= threshold) and (above_n >= max(2, min_votes - 1))
        return round(mean_p, 4), sustained, above_n

    def reset(self) -> None:
        self.history.clear()

    def check_occlusion(
        self,
        bbox: Tuple[int, int, int, int],
        all_bboxes: Sequence[Tuple[int, int, int, int]],
        self_idx: int,
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
    ) -> bool:
        """Detect crowding overlap or sudden silhouette/keypoint drop -> mark Uncertain."""
        x1, y1, x2, y2 = bbox
        area = float(max(1, (x2 - x1) * (y2 - y1)))
        sudden_drop = False
        if self.ema_area > 0.0:
            if area < 0.48 * self.ema_area:
                sudden_drop = True
            self.ema_area = 0.25 * area + 0.75 * self.ema_area
        else:
            self.ema_area = area

        # Crowding overlap with another tracked person
        crowd_overlap = False
        for j, ob in enumerate(all_bboxes):
            if j == self_idx:
                continue
            ix1, iy1 = max(x1, ob[0]), max(y1, ob[1])
            ix2, iy2 = min(x2, ob[2]), min(y2, ob[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter / area >= 0.55:
                crowd_overlap = True
                break

        kp_lost = False
        if kps is not None and confs is not None and len(confs) >= 13:
            visible = sum(1 for c in confs[:13] if float(c) >= 0.28)
            if visible < 4:
                kp_lost = True

        occluded = (crowd_overlap and (kp_lost or sudden_drop)) or (sudden_drop and kp_lost)
        if occluded:
            self.occluded_frames += 1
        else:
            self.occluded_frames = 0
        self.is_occluded = occluded
        return occluded


class ZoneMaskManager:
    """Manages per-camera ROI inclusion (aisles) and exclusion masks (cashier/staff/blind-spots)."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or (Path(__file__).resolve().parent / "zones.json")
        # camera_name -> {"exclude": [[[x,y], ...], ...], "aisle": [[[x,y], ...], ...]}
        self.zones: Dict[str, Dict[str, List[List[List[float]]]]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.zones = data.get("cameras", data)
        except Exception:
            self.zones = {}

    def save(self) -> None:
        self.path.write_text(json.dumps({"cameras": self.zones}, ensure_ascii=False, indent=2), encoding="utf-8")

    def set_zone(self, camera_name: str, kind: str, polygons: List[List[List[float]]], append: bool = False) -> None:
        cam = (camera_name or "Kamera 1").strip()
        kl = str(kind or "").strip().lower()
        if kl in ("cashier", "kasa"):
            k = "cashier"
        elif kl in ("exit", "cikis", "çıkış"):
            k = "exit"
        elif kl in ("exclude", "staff", "mask"):
            k = "exclude"
        elif kl in ("restricted", "loitering", "privacy"):
            k = kl
        else:
            k = "aisle"
        clean_polys: List[List[List[float]]] = []
        for poly in polygons:
            if len(poly) >= 3:
                clean_polys.append([[round(max(0.0, min(1.0, float(p[0]))), 4), round(max(0.0, min(1.0, float(p[1]))), 4)] for p in poly])
        cam_z = self.zones.setdefault(cam, {"exclude": [], "aisle": [], "cashier": [], "exit": []})
        cam_z[k] = (list(cam_z.get(k) or []) + clean_polys) if append else clean_polys
        self.save()

    def privacy_polygons(self, camera_name: str) -> List[List[List[float]]]:
        return (self.zones.get(camera_name) or {}).get("privacy") or []

    def get_cashier_polygons(self, camera_name: str, fw: int, fh: int) -> List[np.ndarray]:
        return self.get_polygons(camera_name, "cashier", fw, fh)

    def get_exit_polygons(self, camera_name: str, fw: int, fh: int) -> List[np.ndarray]:
        return self.get_polygons(camera_name, "exit", fw, fh)

    def get_polygons(self, camera_name: str, kind: str, fw: int, fh: int) -> List[np.ndarray]:
        cam_z = self.zones.get(camera_name)
        if not cam_z:
            return []
        out: List[np.ndarray] = []
        for poly in cam_z.get(kind) or []:
            if len(poly) >= 3:
                out.append(np.array([[int(p[0] * fw), int(p[1] * fh)] for p in poly], dtype=np.int32))
        return out

    @staticmethod
    def _pt_in_polys(polys: Sequence[Sequence[Sequence[float]]], fw: int, fh: int, x: float, y: float) -> bool:
        for poly in polys:
            pts = np.array([[int(p[0] * fw), int(p[1] * fh)] for p in poly], dtype=np.int32)
            if cv2.pointPolygonTest(pts, (float(x), float(y)), False) >= 0:
                return True
        return False

    def classify_person(self, camera_name: str, fw: int, fh: int, bbox: Tuple[int, int, int, int]) -> str:
        """Return 'excluded' | 'outside_aisle' | 'active'."""
        cam_z = self.zones.get(camera_name)
        if not cam_z:
            return "active"
        cx = 0.5 * (bbox[0] + bbox[2])
        cy = bbox[1] + 0.80 * max(1, bbox[3] - bbox[1])
        excl = cam_z.get("exclude") or []
        if excl and self._pt_in_polys(excl, fw, fh, cx, cy):
            return "excluded"
        aisles = cam_z.get("aisle") or []
        if aisles and not self._pt_in_polys(aisles, fw, fh, cx, cy):
            return "outside_aisle"
        return "active"

    def draw(self, frame: np.ndarray, camera_name: str) -> None:
        """Draw ONLY user-drawn polygons as clean thin lines (zero auto-grid)."""
        cam_z = self.zones.get(camera_name)
        if not cam_z:
            return
        fh, fw = frame.shape[:2]
        for poly in cam_z.get("exclude") or []:
            pts = np.array([[int(p[0] * fw), int(p[1] * fh)] for p in poly], dtype=np.int32)
            cv2.polylines(frame, [pts], True, (90, 90, 210), 1, cv2.LINE_AA)
        for poly in cam_z.get("cashier") or []:
            pts = np.array([[int(p[0] * fw), int(p[1] * fh)] for p in poly], dtype=np.int32)
            cv2.polylines(frame, [pts], True, (60, 190, 255), 1, cv2.LINE_AA)
        for poly in cam_z.get("aisle") or []:
            pts = np.array([[int(p[0] * fw), int(p[1] * fh)] for p in poly], dtype=np.int32)
            cv2.polylines(frame, [pts], True, (80, 230, 160), 1, cv2.LINE_AA)
        for poly in cam_z.get("exit") or []:
            pts = np.array([[int(p[0] * fw), int(p[1] * fh)] for p in poly], dtype=np.int32)
            cv2.polylines(frame, [pts], True, (63, 73, 217), 2, cv2.LINE_AA)
        for poly in cam_z.get("restricted") or []:
            pts = np.array([[int(p[0] * fw), int(p[1] * fh)] for p in poly], dtype=np.int32)
            cv2.polylines(frame, [pts], True, (40, 40, 240), 2, cv2.LINE_AA)
        for poly in cam_z.get("loitering") or []:
            pts = np.array([[int(p[0] * fw), int(p[1] * fh)] for p in poly], dtype=np.int32)
            cv2.polylines(frame, [pts], True, (20, 170, 255), 2, cv2.LINE_AA)


class CustomerFSM:
    """6-State Behavioral Finite State Machine (FSM) per tracked customer ID.

    States:
      IDLE -> APPROACHING_SHELF -> HAND_EXTENDED -> ITEM_HELD -> CONCEALED -> ALERT

    Eliminates false alarms when a shopper walks down the aisle and reaches straight into
    their own pocket (phone/keys) without ever approaching a shelf or acquiring an item.
    """

    STATES = ("IDLE", "APPROACHING_SHELF", "HAND_EXTENDED", "ITEM_HELD", "CONCEALED", "ALERT")

    def __init__(self, item_hold_ttl: float = 12.0, shelf_ttl: float = 10.0) -> None:
        self.state: str = "IDLE"
        self.state_since: float = 0.0
        self.last_shelf_ts: float = -1e9
        self.last_extend_ts: float = -1e9
        self.last_item_ts: float = -1e9
        self.last_conceal_ts: float = -1e9
        self.item_hold_ttl = float(item_hold_ttl)
        self.shelf_ttl = float(shelf_ttl)
        self.history: Deque[Tuple[float, str]] = collections.deque(maxlen=24)

    def _transition(self, new_state: str, now: float) -> bool:
        if new_state != self.state:
            self.state = new_state
            self.state_since = now
            self.history.append((round(now, 3), new_state))
            return True
        return False

    def reset_to_idle(self, now: float) -> None:
        self.last_item_ts = -1e9
        self.last_conceal_ts = -1e9
        self._transition("IDLE", now)

    def update(
        self,
        now: float,
        near_shelf: bool,
        hand_extended: bool,
        has_item: bool,
        pocket_or_garment: bool,
        item_disappeared: bool,
        model_confirmed: bool,
        high_consensus_override: bool = False,
        placing_back: bool = False,
    ) -> Dict[str, Any]:
        """Advance FSM and report whether an alert is behaviorally admissible."""
        if placing_back:
            self.reset_to_idle(now)
            return {"state": self.state, "changed": False, "fsm_allows_alert": False, "reason": "placing_reset"}

        if near_shelf:
            self.last_shelf_ts = now
        if hand_extended:
            self.last_extend_ts = now
        if has_item:
            self.last_item_ts = now

        shelf_recent = (now - self.last_shelf_ts) <= self.shelf_ttl
        extend_recent = (now - self.last_extend_ts) <= self.shelf_ttl
        item_recent = has_item or ((now - self.last_item_ts) <= self.item_hold_ttl)
        concealing_now = pocket_or_garment and (item_disappeared or item_recent or high_consensus_override)

        changed = False
        if model_confirmed and (item_recent or (shelf_recent and extend_recent) or high_consensus_override):
            self.last_conceal_ts = now
            changed = self._transition("ALERT", now)
        elif concealing_now and (item_recent or extend_recent or high_consensus_override):
            self.last_conceal_ts = now
            changed = self._transition("CONCEALED", now)
        elif item_recent:
            changed = self._transition("ITEM_HELD", now)
        elif hand_extended or extend_recent:
            changed = self._transition("HAND_EXTENDED", now)
        elif near_shelf or shelf_recent:
            changed = self._transition("APPROACHING_SHELF", now)
        else:
            changed = self._transition("IDLE", now)

        # Direct IDLE -> pocket suppression (phone/keys without any shelf/item interaction)
        direct_idle_pocket = pocket_or_garment and (not item_recent) and (not extend_recent) and (not shelf_recent)
        allows_alert = bool(
            (not direct_idle_pocket)
            and (self.state in ("ITEM_HELD", "CONCEALED", "ALERT") or high_consensus_override)
        )
        return {
            "state": self.state,
            "changed": changed,
            "fsm_allows_alert": allows_alert,
            "direct_idle_pocket_veto": bool(direct_idle_pocket and not high_consensus_override),
            "item_recent": item_recent,
            "shelf_recent": shelf_recent,
        }


class AdaptiveThresholdController:
    """Dynamic Thresholding based on real-time crowd density & occlusion ratio.

    - Quiet aisle (1-2 shoppers, 0% occlusion): uses base threshold (high sensitivity).
    - Rush hour / dense crowd or heavy occlusion: raises threshold smoothly up to `+max_boost`
      (e.g., `0.85 -> 0.92` or `0.63 -> 0.71`) to prevent crowd-induced false alarms.
    """

    def __init__(
        self,
        crowd_start: int = 3,
        crowd_full: int = 10,
        max_boost: float = 0.08,
        max_ceiling: float = 0.94,
    ) -> None:
        self.crowd_start = max(2, int(crowd_start))
        self.crowd_full = max(self.crowd_start + 1, int(crowd_full))
        self.max_boost = float(max_boost)
        self.max_ceiling = float(max_ceiling)
        self._ema_crowd: float = 1.0
        self._ema_occ: float = 0.0
        self.last_delta: float = 0.0
        self.last_mode: str = "quiet"

    def compute(
        self,
        base_threshold: float,
        person_count: int,
        occluded_count: int = 0,
    ) -> Tuple[float, Dict[str, Any]]:
        self._ema_crowd = 0.20 * float(max(0, person_count)) + 0.80 * self._ema_crowd
        occ_ratio = float(occluded_count) / float(max(1, person_count))
        self._ema_occ = 0.25 * occ_ratio + 0.75 * self._ema_occ

        crowd_frac = max(0.0, min(1.0, (self._ema_crowd - self.crowd_start) / float(self.crowd_full - self.crowd_start)))
        occ_frac = max(0.0, min(1.0, self._ema_occ * 1.5))
        boost = self.max_boost * min(1.0, 0.65 * crowd_frac + 0.35 * occ_frac)
        eff = min(self.max_ceiling, max(0.25, float(base_threshold) + boost))

        self.last_delta = round(boost, 4)
        self.last_mode = "crowded" if boost >= self.max_boost * 0.55 else ("moderate" if boost >= 0.015 else "quiet")
        return round(eff, 4), {
            "mode": self.last_mode,
            "ema_crowd": round(self._ema_crowd, 2),
            "ema_occlusion": round(self._ema_occ, 3),
            "threshold_boost": self.last_delta,
            "effective_threshold": round(eff, 4),
        }
