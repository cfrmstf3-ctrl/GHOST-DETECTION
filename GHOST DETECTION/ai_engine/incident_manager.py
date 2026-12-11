"""Incident Case Grouping (KVKK-Compliant HSV Appearance + Track Session), Team Claiming,
Structured False-Alarm Reasons & Police/Tutanak ZIP Export for Ghost Detection Pro.

Zero face recognition — cross-camera repeat-person grouping uses ONLY coarse torso
clothing HSV color histograms + short session time window (<= 25 min).
"""

from __future__ import annotations

from datetime import datetime, timezone
import io
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import numpy as np

FALSE_ALARM_REASONS: Tuple[str, ...] = (
    "Müşteri kendi telefonunu/eşyasını koydu",
    "Ürünü rafa geri bıraktı",
    "Alışveriş sepetine/poşetine koydu",
    "Personel / kasiyer hareketi",
    "Diğer",
)


def compute_torso_signature(body_bgr: Optional[np.ndarray]) -> Optional[List[float]]:
    """Compute a 48-bin L2-normalized clothing color histogram (zero biometrics, <0.1 ms)."""
    if body_bgr is None or getattr(body_bgr, "size", 0) == 0:
        return None
    try:
        import cv2
        h, w = body_bgr.shape[:2]
        if h < 16 or w < 12:
            return None
        # Focus strictly on central torso clothing (skip head/face top 25% and floor bottom 25%)
        roi = body_bgr[int(h * 0.25):int(h * 0.75), int(w * 0.18):int(w * 0.82)]
        if roi.size == 0:
            return None
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [24], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [12], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [12], [0, 256]).flatten()
        vec = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec /= norm
        return [round(float(x), 4) for x in vec]
    except (ImportError, cv2.error if "cv2" in globals() else OSError, ValueError, TypeError):
        return None


def _cosine_sim(a: Optional[List[float]], b: Optional[List[float]]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 1e-6 else 0.0


class IncidentCaseManager:
    """Manages team claims, structured verdicts, repeat-person Incident Cases, and ZIP export."""

    def __init__(self, config_dir: Path, alerts_dir: Path, session_window_sec: float = 1500.0) -> None:
        self.path = Path(config_dir) / "incidents_state.json"
        self.alerts_dir = Path(alerts_dir)
        self.session_window_sec = float(session_window_sec)  # 25 minutes
        self._lock = threading.Lock()
        self._state = self._load()

    def _load(self) -> Dict[str, Any]:
        default = {"cases": {}, "alert_meta": {}, "seq": 0}
        if not self.path.is_file():
            return default
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                default["cases"] = dict(raw.get("cases") or {})
                default["alert_meta"] = dict(raw.get("alert_meta") or {})
                default["seq"] = int(raw.get("seq") or 0)
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            pass
        return default

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def assign_case(
        self,
        event: Dict[str, Any],
        torso_sig: Optional[List[float]] = None,
        now_ts: Optional[float] = None,
    ) -> str:
        """Attach a new alert to an existing repeat-person Incident Case or create a new one."""
        now = float(now_ts if now_ts is not None else time.time())
        aid = str(event.get("id", ""))
        cam = str(event.get("camera_name", "Kamera 1"))
        tid = int(event.get("track_id", 0) or 0)

        with self._lock:
            matched_case_id: Optional[str] = None
            best_sim = 0.0
            for cid, c in self._state["cases"].items():
                if (now - float(c.get("last_ts", 0.0))) > self.session_window_sec:
                    continue
                # 1) Same camera & same tracker ID within session
                if tid > 0 and c.get("last_camera") == cam and int(c.get("last_track_id", -1)) == tid:
                    matched_case_id = cid
                    break
                # 2) Cross-camera repeat shopper clothing signature match (KVKK-safe, no face ID)
                sim = _cosine_sim(torso_sig, c.get("torso_sig"))
                if sim >= 0.80 and sim > best_sim:
                    best_sim = sim
                    matched_case_id = cid

            if matched_case_id is None:
                self._state["seq"] = int(self._state.get("seq", 0)) + 1
                day = datetime.now().strftime("%Y%m%d")
                matched_case_id = f"VAKA-{day}-{self._state['seq']:03d}"
                self._state["cases"][matched_case_id] = {
                    "case_id": matched_case_id,
                    "created_ts": now,
                    "created_str": str(event.get("timestamp") or datetime.now().strftime("%d.%m.%Y %H:%M:%S")),
                    "last_ts": now,
                    "last_str": str(event.get("timestamp") or datetime.now().strftime("%d.%m.%Y %H:%M:%S")),
                    "last_camera": cam,
                    "last_track_id": tid,
                    "cameras": [cam],
                    "alert_ids": [aid],
                    "torso_sig": torso_sig,
                    "claimed_by": "",
                    "claimed_at": "",
                    "status": "open",
                    "keep_evidence": False,
                }
            else:
                c = self._state["cases"][matched_case_id]
                c["last_ts"] = now
                c["last_str"] = str(event.get("timestamp") or datetime.now().strftime("%d.%m.%Y %H:%M:%S"))
                c["last_camera"] = cam
                c["last_track_id"] = tid
                if cam not in c["cameras"]:
                    c["cameras"].append(cam)
                if aid and aid not in c["alert_ids"]:
                    c["alert_ids"].append(aid)
                if torso_sig and not c.get("torso_sig"):
                    c["torso_sig"] = torso_sig

            # Keep case list bounded to 300 recent cases
            if len(self._state["cases"]) > 300:
                oldest_keys = sorted(self._state["cases"].keys(), key=lambda k: self._state["cases"][k].get("last_ts", 0.0))[:-300]
                for k in oldest_keys:
                    self._state["cases"].pop(k, None)

            self._state["alert_meta"][aid] = {
                "case_id": matched_case_id,
                "claimed_by": self._state["cases"][matched_case_id].get("claimed_by", ""),
                "claimed_at": self._state["cases"][matched_case_id].get("claimed_at", ""),
                "false_alarm_reason": "",
                "keep_evidence": bool(self._state["cases"][matched_case_id].get("keep_evidence", False)),
                "created_ts": now,
            }
            self._save()

        event["case_id"] = matched_case_id
        event["case_alert_count"] = len(self._state["cases"][matched_case_id]["alert_ids"])
        event["claimed_by"] = self._state["alert_meta"][aid]["claimed_by"]
        event["claimed_at"] = self._state["alert_meta"][aid]["claimed_at"]
        event["keep_evidence"] = self._state["alert_meta"][aid]["keep_evidence"]
        event["false_alarm_reason"] = ""
        return matched_case_id

    def enrich_alert(self, event: Dict[str, Any]) -> Dict[str, Any]:
        aid = str(event.get("id", ""))
        with self._lock:
            meta = self._state["alert_meta"].get(aid)
            if meta:
                cid = meta.get("case_id", "")
                c = self._state["cases"].get(cid)
                event["case_id"] = cid
                event["case_alert_count"] = len(c["alert_ids"]) if c else 1
                event["claimed_by"] = meta.get("claimed_by", "")
                event["claimed_at"] = meta.get("claimed_at", "")
                event["false_alarm_reason"] = meta.get("false_alarm_reason", "")
                event["keep_evidence"] = bool(meta.get("keep_evidence", False))
        return event

    def claim_alert(self, alert_id: str, staff_name: str) -> Dict[str, Any]:
        """Team coordination: first guard taps 'Ben Ilgileniyorum' -> syncs to all staff devices."""
        aid = str(alert_id)
        who = (staff_name or "").strip()[:48] or "Mağaza Personeli"
        ts_str = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            meta = self._state["alert_meta"].setdefault(
                aid,
                {"case_id": "", "claimed_by": "", "claimed_at": "", "false_alarm_reason": "", "keep_evidence": False, "created_ts": time.time()},
            )
            meta["claimed_by"] = who
            meta["claimed_at"] = ts_str
            cid = meta.get("case_id", "")
            if cid and cid in self._state["cases"]:
                self._state["cases"][cid]["claimed_by"] = who
                self._state["cases"][cid]["claimed_at"] = ts_str
                # Propagate claim to all alerts in the same Incident Case
                for other_id in self._state["cases"][cid]["alert_ids"]:
                    if other_id in self._state["alert_meta"]:
                        self._state["alert_meta"][other_id]["claimed_by"] = who
                        self._state["alert_meta"][other_id]["claimed_at"] = ts_str
            self._save()
            return {"id": aid, "case_id": cid, "claimed_by": who, "claimed_at": ts_str}

    def record_feedback_meta(self, alert_id: str, verdict: str, reason: str = "") -> Dict[str, Any]:
        aid = str(alert_id)
        v = str(verdict or "").strip().lower()
        with self._lock:
            meta = self._state["alert_meta"].setdefault(
                aid,
                {"case_id": "", "claimed_by": "", "claimed_at": "", "false_alarm_reason": "", "keep_evidence": False, "created_ts": time.time()},
            )
            if v in ("confirmed", "caught", "hirsizlik", "keep_evidence"):
                meta["keep_evidence"] = True
                meta["false_alarm_reason"] = ""
            elif v == "false_alarm":
                meta["false_alarm_reason"] = str(reason or "").strip()[:120]
            cid = meta.get("case_id", "")
            if cid and cid in self._state["cases"]:
                c = self._state["cases"][cid]
                if v in ("confirmed", "caught", "hirsizlik"):
                    c["status"] = "confirmed"
                    c["keep_evidence"] = True
                elif v == "keep_evidence":
                    c["keep_evidence"] = True
                elif v == "false_alarm" and c.get("status") == "open":
                    c["status"] = "false_alarm"
            self._save()
            return dict(meta)

    def is_protected(self, alert_id: str, status: str = "") -> bool:
        if str(status or "").lower() in ("caught", "confirmed", "keep_evidence"):
            return True
        with self._lock:
            meta = self._state["alert_meta"].get(str(alert_id), {})
            return bool(meta.get("keep_evidence", False))

    def list_cases(self, alerts_history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        by_id = {str(a.get("id", "")): a for a in alerts_history}
        with self._lock:
            cases = list(self._state["cases"].values())
        out: List[Dict[str, Any]] = []
        for c in sorted(cases, key=lambda x: float(x.get("last_ts", 0.0)), reverse=True)[:100]:
            ev_list = [by_id[aid] for aid in c.get("alert_ids", []) if aid in by_id]
            out.append(
                {
                    "case_id": c["case_id"],
                    "created_str": c.get("created_str", ""),
                    "last_str": c.get("last_str", ""),
                    "cameras": list(c.get("cameras", [])),
                    "alert_count": len(c.get("alert_ids", [])),
                    "alert_ids": list(c.get("alert_ids", [])),
                    "claimed_by": c.get("claimed_by", ""),
                    "claimed_at": c.get("claimed_at", ""),
                    "status": c.get("status", "open"),
                    "keep_evidence": bool(c.get("keep_evidence", False)),
                    "alerts": ev_list,
                }
            )
        return out

    def build_case_zip(self, case_id: str, alerts_history: List[Dict[str, Any]], store_name: str = "Mağaza") -> Optional[bytes]:
        """Bundle all grouped clips, Oxania focus snapshots, and Turkish incident log into 1 ZIP."""
        with self._lock:
            c = self._state["cases"].get(case_id)
            if c is None:
                return None
            c_copy = dict(c)
            alert_ids = list(c.get("alert_ids", []))

        by_id = {str(a.get("id", "")): a for a in alerts_history}
        buf = io.BytesIO()
        lines = [
            f"GHOST DETECTION PRO — VAKA KANIT DOSYASI ({case_id})",
            f"Magaza: {store_name}",
            f"Olusturma: {c_copy.get('created_str', '')}  |  Son Hareket: {c_copy.get('last_str', '')}",
            f"Kameralar: {', '.join(c_copy.get('cameras', []))}",
            f"Ilgilenen Personel: {c_copy.get('claimed_by') or 'Belirtilmedi'}",
            f"Vaka Durumu: {c_copy.get('status', 'open')}",
            f"Toplam Olay Sayisi: {len(alert_ids)}",
            "-" * 64,
            "NOT: Ghost Detection Pro yari otomatik bir uyari aracidir; hukuki degerlendirme yetkili mercilere aittir.",
            "-" * 64,
        ]
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for idx, aid in enumerate(alert_ids, start=1):
                al = by_id.get(aid)
                if not al:
                    continue
                lines.append(
                    f"[{idx}] ID={aid} | {al.get('timestamp', '')} | {al.get('camera_name', '')} | "
                    f"Guven=%{al.get('confidence', 0)} | Durum={al.get('status', '')} | {al.get('reason', '')}"
                )
                for key, prefix in (("suspect_image_path", f"{idx:02d}_odak_foto_{aid}.jpg"), ("video_path", f"{idx:02d}_kanit_video_{aid}.mp4")):
                    p = Path(str(al.get(key, "") or ""))
                    if p.is_file():
                        zf.write(str(p), arcname=prefix)
            zf.writestr("vaka_tutanagi.txt", "\n".join(lines).encode("utf-8"))
        return buf.getvalue()
