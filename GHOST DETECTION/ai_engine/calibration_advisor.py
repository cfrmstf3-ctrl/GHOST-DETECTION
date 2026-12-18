"""Reviewable & Reversible Store Calibration Advisor for Ghost Detection Pro.

Instead of silently mutating live thresholds after operator feedback, this module:
  1) Computes a human-readable threshold adjustment recommendation (diff of current vs proposed
     global & per-camera offsets, plain-Turkish explanation, sample counts).
  2) Lets an admin explicitly APPLY the recommendation (recording before/after + actor + UTC).
  3) Supports 1-click ROLLBACK to any previous calibration revision!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import uuid
from typing import Any, Dict, List, Optional

from store_calibrator import StoreAutoCalibrator


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class CalibrationAdvisor:
    """Preview-before-apply + traceable rollback layer around StoreAutoCalibrator."""

    def __init__(self, calibrator: StoreAutoCalibrator, config_dir: Path) -> None:
        self.calibrator = calibrator
        self.history_path = Path(config_dir) / "calibration_history.json"
        self._lock = threading.RLock()
        self._history: List[Dict[str, Any]] = self._load_history()

    def _load_history(self) -> List[Dict[str, Any]]:
        if not self.history_path.is_file():
            return []
        try:
            raw = json.loads(self.history_path.read_text(encoding="utf-8"))
            return list(raw) if isinstance(raw, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _save_history(self) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.history_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._history[:50], ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.history_path)

    def build_proposal(self) -> Dict[str, Any]:
        """Compute proposed thresholds from logged feedback WITHOUT modifying live calibration."""
        samples = self.calibrator._load_samples()
        n = len(samples)
        n_pos = sum(1 for s in samples if int(s["label"]) == 1)
        n_neg = n - n_pos
        cur = self.calibrator.summary()

        by_cam: Dict[str, List[Dict[str, Any]]] = {}
        for s in samples:
            by_cam.setdefault(str(s.get("camera_name", "Kamera 1")), []).append(s)

        prop_global = self.calibrator._compute_offset(samples)
        cur_global = float(cur.get("global_threshold_offset", 0.0))

        cam_diffs: List[Dict[str, Any]] = []
        proposed_cams: Dict[str, Dict[str, Any]] = {}
        cur_cams = cur.get("cameras", {})
        for cname, csamples in by_cam.items():
            cn = len(csamples)
            cpos = sum(1 for s in csamples if int(s["label"]) == 1)
            c_cur = float(cur_cams.get(cname, {}).get("threshold_offset", 0.0))
            c_prop = self.calibrator._compute_offset(csamples) if cn >= 4 else prop_global
            proposed_cams[cname] = {
                "samples": cn,
                "confirmed": cpos,
                "false_alarm": cn - cpos,
                "threshold_offset": c_prop,
            }
            cam_diffs.append({
                "camera_name": cname,
                "samples": cn,
                "confirmed": cpos,
                "false_alarm": cn - cpos,
                "current_offset": round(c_cur, 4),
                "proposed_offset": round(c_prop, 4),
                "delta": round(c_prop - c_cur, 4),
            })

        ready = n >= 6
        has_change = abs(prop_global - cur_global) >= 0.005 or any(abs(d["delta"]) >= 0.005 for d in cam_diffs)
        if not ready:
            explanation = f"Öneri oluşturmak için en az 6 etiketli personel geri bildirimi gereklidir (şu an: {n}/6)."
        elif prop_global > cur_global + 0.005:
            explanation = (
                f"Yanlış alarm oranı yüksek ({n_neg}/{n}). Eşiğin +{prop_global:.3f} sıkılaştırılması "
                "tekrarlayan yanlış alarmları azaltacaktır."
            )
        elif prop_global < cur_global - 0.005:
            explanation = (
                f"Doğrulama kesinliği yüksek ({n_pos}/{n}). Eşiğin {prop_global:.3f} esnetilmesi "
                "yakalama hassasiyetini artıracaktır."
            )
        else:
            explanation = "Mevcut eşikler personel geri bildirimleriyle dengede; değişiklik gerekmiyor."

        return {
            "ready": ready,
            "has_change": has_change,
            "sample_count": n,
            "confirmed_count": n_pos,
            "false_alarm_count": n_neg,
            "current_global_offset": round(cur_global, 4),
            "proposed_global_offset": round(prop_global, 4),
            "global_delta": round(prop_global - cur_global, 4),
            "camera_diffs": cam_diffs,
            "explanation": explanation,
            "active_calibration": cur,
            "history": list(self._history[:15]),
        }

    def apply_proposal(self, actor: str = "admin", reason: str = "Operatör onayıyla uygulandı") -> Dict[str, Any]:
        """Snapshot current calibration, apply recalculated offsets, and store traceable revision."""
        with self._lock:
            before = dict(self.calibrator._calibration)
            after_summary = self.calibrator.recalibrate()
            after = dict(self.calibrator._calibration)
            rev = {
                "revision_id": f"cal_{uuid.uuid4().hex[:8]}",
                "utc": _utc_now(),
                "actor": (actor or "admin").strip()[:64],
                "action": "apply",
                "reason": (reason or "").strip()[:200],
                "before": before,
                "after": after,
            }
            self._history.insert(0, rev)
            self._save_history()
            return {"ok": True, "revision_id": rev["revision_id"], "calibration": after_summary, "proposal": self.build_proposal()}

    # -- guarded automatic application -------------------------------------
    # Operators only label alerts that fired, so feedback is biased toward false alarms: an
    # unguarded loop would keep tightening thresholds and slowly kill recall. Hence: enough
    # samples, small daily steps, a hard ceiling on tightening, and reported missed thefts
    # on a camera block tightening there (and nudge it the other way).
    AUTO_MIN_SAMPLES = 15
    AUTO_MIN_CAMERA_SAMPLES = 8
    AUTO_MAX_STEP = 0.03
    AUTO_MAX_TIGHTEN = 0.10
    AUTO_MAX_RELAX = -0.10
    AUTO_MIN_INTERVAL_SEC = 24 * 3600
    AUTO_MISSED_BLOCK = 2

    def _last_auto_ts(self) -> float:
        for h in self._history:
            if h.get("action") == "auto_apply":
                try:
                    return datetime.strptime(str(h["utc"]), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
                except (KeyError, ValueError):
                    return 0.0
        return 0.0

    @classmethod
    def _step(cls, current: float, target: float, missed: int) -> float:
        if missed >= cls.AUTO_MISSED_BLOCK:
            target = min(target, current - 0.02)  # thefts were missed here: never tighten, relax a little
        nxt = current + max(-cls.AUTO_MAX_STEP, min(cls.AUTO_MAX_STEP, target - current))
        return round(max(cls.AUTO_MAX_RELAX, min(cls.AUTO_MAX_TIGHTEN, nxt)), 4)

    def auto_apply(self, missed_by_camera: Optional[Dict[str, int]] = None, now_ts: Optional[float] = None) -> Dict[str, Any]:
        """Apply a bounded step toward the feedback-based proposal (at most once per day)."""
        import time as _time

        now = float(now_ts if now_ts is not None else _time.time())
        missed = dict(missed_by_camera or {})
        with self._lock:
            if now - self._last_auto_ts() < self.AUTO_MIN_INTERVAL_SEC:
                return {"ok": True, "applied": False, "reason": "interval"}
            prop = self.build_proposal()
            if prop["sample_count"] < self.AUTO_MIN_SAMPLES:
                return {"ok": True, "applied": False, "reason": "samples"}
            before = json.loads(json.dumps(self.calibrator._calibration))
            cur_global = float(before.get("global_threshold_offset", 0.0))
            cur_cams = dict(before.get("cameras", {}))
            new_global = self._step(cur_global, float(prop["proposed_global_offset"]), sum(missed.values()))
            new_cams: Dict[str, Dict[str, Any]] = {}
            for d in prop["camera_diffs"]:
                name = d["camera_name"]
                cur = float(cur_cams.get(name, {}).get("threshold_offset", cur_global))
                target = float(d["proposed_offset"]) if d["samples"] >= self.AUTO_MIN_CAMERA_SAMPLES else new_global
                new_cams[name] = {
                    "samples": d["samples"],
                    "confirmed": d["confirmed"],
                    "false_alarm": d["false_alarm"],
                    "threshold_offset": self._step(cur, target, int(missed.get(name, 0))),
                }
            changed = abs(new_global - cur_global) >= 0.005 or any(
                abs(v["threshold_offset"] - float(cur_cams.get(k, {}).get("threshold_offset", cur_global))) >= 0.005
                for k, v in new_cams.items()
            )
            if not changed:
                return {"ok": True, "applied": False, "reason": "no_change"}
            self.calibrator.recalibrate()  # refresh counts + store-local logistic head
            with self.calibrator._lock:
                cal = self.calibrator._calibration
                cal["global_threshold_offset"] = new_global
                cal["cameras"] = new_cams
                cal["active"] = True
                self.calibrator._save_calibration()
                after = json.loads(json.dumps(cal))
            rev = {
                "revision_id": f"cal_{uuid.uuid4().hex[:8]}",
                "utc": datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "actor": "otomatik",
                "action": "auto_apply",
                "reason": "Personel geri bildirimine göre sınırlı otomatik ayar (adım ±0,03)",
                "before": before,
                "after": after,
            }
            self._history.insert(0, rev)
            self._save_history()
            return {"ok": True, "applied": True, "revision_id": rev["revision_id"], "global_offset": new_global, "cameras": new_cams}

    def rollback(self, revision_id: Optional[str] = None, actor: str = "admin") -> Dict[str, Any]:
        """Revert active calibration back to the state BEFORE the chosen (or latest) revision."""
        with self._lock:
            if not self._history:
                return {"ok": False, "error": "Geri alınacak kalibrasyon geçmişi bulunamadı."}
            target = None
            if revision_id:
                for h in self._history:
                    if h.get("revision_id") == revision_id:
                        target = h
                        break
            else:
                target = self._history[0]
            if target is None or not isinstance(target.get("before"), dict):
                return {"ok": False, "error": "Belirtilen kalibrasyon revizyonu bulunamadı."}

            prev_state = dict(target["before"])
            cur_state = dict(self.calibrator._calibration)
            with self.calibrator._lock:
                self.calibrator._calibration = prev_state
                self.calibrator._save_calibration()

            rb_rev = {
                "revision_id": f"cal_{uuid.uuid4().hex[:8]}",
                "utc": _utc_now(),
                "actor": (actor or "admin").strip()[:64],
                "action": "rollback",
                "reason": f"{target['revision_id']} revizyonu geri alındı",
                "before": cur_state,
                "after": prev_state,
            }
            self._history.insert(0, rb_rev)
            self._save_history()
            return {"ok": True, "revision_id": rb_rev["revision_id"], "calibration": self.calibrator.summary(), "proposal": self.build_proposal()}
