"""Serverless Store-Local Auto-Calibration & Hard-Negative Feedback Engine.

Works 100% locally on the store PC (zero cloud upload, pure NumPy, < 15 ms):
  1) Every operator verdict ('confirmed' / 'false_alarm') logs the alert's decision
     features (confidence, temporal probs, skeleton temporal prob, tabular features)
     into `%ProgramData%\\Ghost Detection\\config\\store_feedback_log.jsonl`.
  2) Automatically archives evidence crops/videos into `alerts/hard_negatives/false_alarm/`
     and `alerts/hard_negatives/confirmed/` so the store builds its own domain-specific
     hard-negative dataset automatically.
  3) Once >= 6 feedback samples accumulate for a camera (or >= 10 store-wide), computes
     a bounded per-camera threshold offset (`[-0.10, +0.18]`) AND a pure-NumPy L2-regularized
     logistic calibration adjustment to drastically cut recurring false alarms specific
     to that camera angle / lighting!
"""

from __future__ import annotations

import base64
import json
import math
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CALIB_FEATURE_KEYS: Tuple[str, ...] = (
    "raw_conf",
    "t_shop",
    "t_place",
    "mm_prob",
    "skel_prob",
    "pocket_dwell",
    "body_speed",
    "yolo_shop",
)


def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -12.0, 12.0)
    return 1.0 / (1.0 + np.exp(-z))


class VerdictMemory:
    """Learns from every single verdict, at once, by remembering what the judged movement looked like.

    The temporal video model turns each movement into a 512-number vector. On that camera the movement the staff called
    wrong is silent from now on, and one close to it needs more evidence for an alarm (`level_after_verdicts`); one close
    to a confirmed theft needs a little less. Movements that resemble neither are untouched, so a run of 'wrong' verdicts
    cannot switch detection off. All of this stays on the computer where the verdict was given.
    """

    # Cosine similarity at the moment of the alert. A theft and a false alert of one camera: at most 0.922 (71 pairs from
    # the owner's desk and three store cameras). The same movement again: 0.938 to 1.0, all but one of 14 from 0.945 on.
    WRONG_FROM, RIGHT_FROM, SIM_FULL = 0.92, 0.89, 0.94
    MAX_TIGHTEN, MAX_RELAX = 0.20, 0.08
    MAX_VECTORS = 300

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        # alert id -> {"cam", "vec": None while the video model is still looking at it, "label": 0 | 1 | None}
        self._items: Dict[str, Dict[str, Any]] = {}
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        try:
            stored = json.loads(self.path.read_text(encoding="utf-8"))
            for aid, it in stored.get("items", {}).items():
                # Version 1 kept the last answer of the video model before the alert, often what the person did seconds
                # earlier. Owner's desk camera: 0.69 to 0.83 like the theft itself, so no example of one. The wrong ones
                # are repeats of one movement (0.92 to 0.94) and none of the seven thefts comes near them.
                if stored.get("version", 1) < 2 and it.get("label") != 0:
                    continue
                vec = np.frombuffer(base64.b64decode(it["vec"]), dtype=np.float16).astype(np.float32)
                if vec.size and np.isfinite(vec).all():
                    self._items[str(aid)] = {"cam": str(it["cam"]), "vec": vec, "label": it.get("label")}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    @staticmethod
    def _unit(vec: Any) -> Optional[np.ndarray]:
        v = np.asarray(vec, dtype=np.float32).ravel()
        n = float(np.linalg.norm(v)) if v.size else 0.0
        return v / n if np.isfinite(n) and n > 1e-6 else None

    def _save(self) -> None:
        items = {
            aid: {"cam": it["cam"], "label": it["label"], "vec": base64.b64encode(it["vec"].astype(np.float16).tobytes()).decode("ascii")}
            for aid, it in self._items.items()
            if it["vec"] is not None
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"version": 2, "items": items}), encoding="utf-8")
        tmp.replace(self.path)

    def expect(self, alert_id: str, camera_name: str) -> None:
        """The movement of this alert follows in a moment (`remember`); a verdict given until then waits for it."""
        with self._lock:
            self._items.setdefault(str(alert_id), {"cam": str(camera_name), "vec": None, "label": None})

    def remember(self, alert_id: str, camera_name: str, vec: Any) -> None:
        """Keep the movement of a new alert (also on disk: the verdict may come after a restart)."""
        unit = self._unit(vec) if vec is not None else None
        with self._lock:
            known = self._items.get(str(alert_id))
            if unit is None:
                if known is not None and known["vec"] is None:
                    self._items.pop(str(alert_id))  # it never came
                return
            self._items[str(alert_id)] = {"cam": str(camera_name), "vec": unit, "label": known["label"] if known else None}
            self._cache.clear()
            while len(self._items) > self.MAX_VECTORS:
                # The oldest unjudged one goes first, then the oldest judged one
                victim = next((a for a, it in self._items.items() if it["label"] is None), next(iter(self._items)))
                self._items.pop(victim)
            self._save()

    def learn(self, alert_id: str, label: int) -> bool:
        """Apply a verdict; False when this alert has no stored movement."""
        with self._lock:
            it = self._items.get(str(alert_id))
            if it is None:
                return False
            it["label"] = int(bool(label))
            self._cache.clear()
            self._save()
            return True

    def verdict_of(self, alert_id: str) -> Optional[int]:
        """The verdict in force for an alert, None when its movement is not known."""
        with self._lock:
            it = self._items.get(str(alert_id))
        return None if it is None else it["label"]

    def counts(self, camera_name: str) -> Tuple[int, int]:
        """(wrong, confirmed) movements remembered for the camera."""
        with self._lock:
            labels = [it["label"] for it in self._items.values() if it["cam"] == camera_name and it["label"] is not None]
        return labels.count(0), labels.count(1)

    def shift(self, camera_name: str, vec: Any) -> float:
        """How much more (+, up to 0.20) or less (-, up to 0.08) evidence this movement needs."""
        unit = self._unit(vec) if vec is not None else None
        if unit is None:
            return 0.0
        with self._lock:
            if camera_name not in self._cache:
                known = [
                    it for it in self._items.values()
                    if it["cam"] == camera_name and it["label"] is not None and it["vec"] is not None
                ]
                self._cache[camera_name] = (
                    np.stack([it["vec"] for it in known]) if known else np.zeros((0, 0), np.float32),
                    np.array([it["label"] for it in known], dtype=np.int8),
                )
            vecs, labels = self._cache[camera_name]
        if not len(labels) or vecs.shape[1] != unit.size:
            return 0.0
        sims = vecs @ unit
        wrong, right = (float(sims[labels == label].max(initial=0.0)) for label in (0, 1))
        # The nearest example decides
        start, most = (self.WRONG_FROM, self.MAX_TIGHTEN) if wrong > right else (self.RIGHT_FROM, -self.MAX_RELAX)
        return round(most * min(1.0, max(0.0, (max(wrong, right) - start) / (self.SIM_FULL - start))), 4)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._cache.clear()
            self.path.unlink(missing_ok=True)


class StoreAutoCalibrator:
    """Serverless per-camera threshold & logistic score calibrator from operator feedback."""

    def __init__(self, config_dir: Path, alerts_dir: Path) -> None:
        self.config_dir = Path(config_dir)
        self.alerts_dir = Path(alerts_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.config_dir / "store_feedback_log.jsonl"
        self.cal_path = self.config_dir / "store_calibration.json"
        self.hard_neg_dir = self.alerts_dir / "hard_negatives"
        self._lock = threading.RLock()
        self._pending_features: Dict[str, Dict[str, Any]] = {}
        self._calibration: Dict[str, Any] = self._load_calibration()
        self.memory = VerdictMemory(self.config_dir / "verdict_memory.json")

    def _load_calibration(self) -> Dict[str, Any]:
        default = {
            "version": 1,
            "updated_utc": "",
            "total_samples": 0,
            "confirmed_count": 0,
            "false_alarm_count": 0,
            "global_threshold_offset": 0.0,
            "cameras": {},
            "logistic_weights": None,
            "logistic_bias": 0.0,
            "active": False,
        }
        if not self.cal_path.is_file():
            return default
        try:
            raw = json.loads(self.cal_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                default.update(raw)
        except (OSError, json.JSONDecodeError, ValueError):
            pass
        return default

    def _save_calibration(self) -> None:
        tmp = self.cal_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._calibration, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.cal_path)

    def remember_alert_features(self, alert_id: str, camera_name: str, features: Dict[str, float]) -> None:
        """Cache live alert features in memory so operator feedback can bind to them."""
        with self._lock:
            self._pending_features[str(alert_id)] = {
                "camera_name": str(camera_name or "Kamera 1"),
                "features": {k: round(float(features.get(k, 0.0)), 4) for k in CALIB_FEATURE_KEYS},
            }
            if len(self._pending_features) > 250:
                oldest = next(iter(self._pending_features))
                self._pending_features.pop(oldest, None)

    def record_verdict(
        self,
        alert_id: str,
        verdict: str,
        alert_record: Optional[Dict[str, Any]] = None,
        auto_apply: bool = False,
    ) -> Dict[str, Any]:
        """Log verdict, archive hard-negative media locally, and prepare calibration proposal."""
        v_norm = str(verdict or "").strip().lower()
        is_confirmed = v_norm in ("confirmed", "caught", "hirsizlik")
        label = 1 if is_confirmed else 0

        with self._lock:
            cached = self._pending_features.get(str(alert_id))

        cam_name = (
            (cached["camera_name"] if cached else "")
            or (str(alert_record.get("camera_name", "")) if alert_record else "")
            or "Kamera 1"
        )
        feats = dict(cached["features"]) if cached else {k: 0.0 for k in CALIB_FEATURE_KEYS}
        if alert_record and feats.get("raw_conf", 0.0) <= 0.0:
            feats["raw_conf"] = round(float(alert_record.get("confidence", 0.0)) / 100.0, 4)

        entry = {
            "id": str(alert_id),
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "camera_name": cam_name,
            "label": label,
            "verdict": "confirmed" if is_confirmed else "false_alarm",
            "features": feats,
        }

        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        # Archive hard-negative / confirmed evidence locally for future fine-tuning
        if alert_record:
            self._archive_hard_negative_media(alert_id, entry["verdict"], alert_record, entry)

        self.memory.learn(alert_id, label)
        samples = self._load_samples()
        if auto_apply and len(samples) >= 6:
            return self.recalibrate()
        with self._lock:
            self._calibration["total_samples"] = len(samples)
            self._calibration["confirmed_count"] = sum(1 for s in samples if s["label"] == 1)
            self._calibration["false_alarm_count"] = sum(1 for s in samples if s["label"] == 0)
            self._save_calibration()
        return self.summary()

    def _archive_hard_negative_media(
        self,
        alert_id: str,
        bucket: str,
        alert_record: Dict[str, Any],
        meta: Dict[str, Any],
    ) -> None:
        try:
            dst_dir = self.hard_neg_dir / bucket
            dst_dir.mkdir(parents=True, exist_ok=True)
            for key, suffix in (("suspect_image_path", ".jpg"), ("video_path", ".mp4")):
                src_s = str(alert_record.get(key, "") or "").strip()
                if not src_s:
                    continue
                src = Path(src_s)
                if src.is_file():
                    dst = dst_dir / f"{alert_id}_{src.name}"
                    if not dst.exists():
                        shutil.copy2(src, dst)
            (dst_dir / f"{alert_id}_meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _load_samples(self) -> List[Dict[str, Any]]:
        if not self.log_path.is_file():
            return []
        by_id: Dict[str, Dict[str, Any]] = {}
        try:
            for line in self.log_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict) and "id" in obj and "label" in obj:
                    # Latest verdict for an alert_id wins
                    by_id[str(obj["id"])] = obj
        except (OSError, json.JSONDecodeError, ValueError):
            return []
        return list(by_id.values())

    @staticmethod
    def _compute_offset(samples: List[Dict[str, Any]]) -> float:
        """Compute a safe bounded threshold offset in [-0.10, +0.18] from false-alarm rate."""
        n = len(samples)
        if n < 4:
            return 0.0
        n_pos = sum(1 for s in samples if int(s["label"]) == 1)
        n_neg = n - n_pos
        fp_rate = n_neg / float(n)
        # If >55% of alerts are false alarms, tighten threshold smoothly up to +0.18;
        # if >85% are confirmed true thefts, relax slightly up to -0.08 to catch more!
        if fp_rate > 0.50:
            raw_off = (fp_rate - 0.45) * 0.32
        elif fp_rate < 0.20 and n_pos >= 5:
            raw_off = -(0.20 - fp_rate) * 0.35
        else:
            raw_off = 0.0
        # Shrink toward 0 when sample count is small (Bayesian smoothing)
        trust = min(1.0, n / 20.0)
        return round(max(-0.10, min(0.18, raw_off * trust)), 4)

    @staticmethod
    def _fit_logistic_ridge(samples: List[Dict[str, Any]]) -> Tuple[Optional[List[float]], float]:
        """Pure-NumPy L2-regularized logistic regression (gradient descent, <10 ms)."""
        if len(samples) < 12:
            return None, 0.0
        y = np.asarray([float(s["label"]) for s in samples], dtype=np.float64)
        if np.sum(y) < 3 or np.sum(1.0 - y) < 3:
            return None, 0.0

        X = np.asarray(
            [[float(s.get("features", {}).get(k, 0.0)) for k in CALIB_FEATURE_KEYS] for s in samples],
            dtype=np.float64,
        )
        w = np.zeros(X.shape[1], dtype=np.float64)
        b = 0.0
        lr = 0.25
        l2 = 0.35
        n = float(len(samples))
        for _ in range(180):
            p = _sigmoid_arr(X @ w + b)
            err = p - y
            grad_w = (X.T @ err) / n + l2 * w
            grad_b = float(np.sum(err)) / n
            w -= lr * grad_w
            b -= lr * grad_b
        return [round(float(v), 5) for v in w], round(float(b), 5)

    def recalibrate(self) -> Dict[str, Any]:
        """Run full store-local calibration across all logged operator feedback."""
        samples = self._load_samples()
        n = len(samples)
        n_pos = sum(1 for s in samples if int(s["label"]) == 1)
        n_neg = n - n_pos

        by_cam: Dict[str, List[Dict[str, Any]]] = {}
        for s in samples:
            by_cam.setdefault(str(s.get("camera_name", "Kamera 1")), []).append(s)

        global_off = self._compute_offset(samples)
        cam_map: Dict[str, Dict[str, Any]] = {}
        for cname, csamples in by_cam.items():
            cn = len(csamples)
            cpos = sum(1 for s in csamples if int(s["label"]) == 1)
            cam_map[cname] = {
                "samples": cn,
                "confirmed": cpos,
                "false_alarm": cn - cpos,
                "threshold_offset": self._compute_offset(csamples) if cn >= 4 else global_off,
            }

        w_list, bias = self._fit_logistic_ridge(samples)
        with self._lock:
            self._calibration = {
                "version": 1,
                "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "total_samples": n,
                "confirmed_count": n_pos,
                "false_alarm_count": n_neg,
                "global_threshold_offset": global_off,
                "cameras": cam_map,
                "logistic_weights": w_list,
                "logistic_bias": bias,
                "active": bool(n >= 6),
            }
            self._save_calibration()
        return self.summary()

    def reset(self) -> Dict[str, Any]:
        with self._lock:
            if self.log_path.is_file():
                self.log_path.unlink(missing_ok=True)
            self.memory.clear()
            self._calibration = {
                "version": 1,
                "updated_utc": "",
                "total_samples": 0,
                "confirmed_count": 0,
                "false_alarm_count": 0,
                "global_threshold_offset": 0.0,
                "cameras": {},
                "logistic_weights": None,
                "logistic_bias": 0.0,
                "active": False,
            }
            self._save_calibration()
        return self.summary()

    def get_threshold_offset(self, camera_name: str) -> float:
        with self._lock:
            if not self._calibration.get("active", False):
                return 0.0
            cams = self._calibration.get("cameras", {})
            if camera_name in cams:
                return float(cams[camera_name].get("threshold_offset", 0.0))
            return float(self._calibration.get("global_threshold_offset", 0.0))

    def adjust_score(self, base_prob: float, features: Dict[str, float]) -> float:
        """Blend base model probability with store-local logistic head once >= 12 samples exist."""
        with self._lock:
            w = self._calibration.get("logistic_weights")
            b = float(self._calibration.get("logistic_bias", 0.0))
            n = int(self._calibration.get("total_samples", 0))
        if not w or len(w) != len(CALIB_FEATURE_KEYS) or n < 12:
            return float(base_prob)
        x = np.asarray([float(features.get(k, 0.0)) for k in CALIB_FEATURE_KEYS], dtype=np.float64)
        z = float(np.dot(x, np.asarray(w, dtype=np.float64)) + b)
        local_p = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, z))))
        # Gentle trust ramp: max 35% blend weight so store calibration refines without overriding core models
        alpha = min(0.35, (n - 10) / 60.0)
        return float((1.0 - alpha) * float(base_prob) + alpha * local_p)

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            cal = dict(self._calibration)
        return {
            "active": bool(cal.get("active", False)),
            "total_samples": int(cal.get("total_samples", 0)),
            "confirmed_count": int(cal.get("confirmed_count", 0)),
            "false_alarm_count": int(cal.get("false_alarm_count", 0)),
            "global_threshold_offset": float(cal.get("global_threshold_offset", 0.0)),
            "has_local_model": bool(cal.get("logistic_weights")),
            "updated_utc": str(cal.get("updated_utc", "")),
            "cameras": dict(cal.get("cameras", {})),
        }
