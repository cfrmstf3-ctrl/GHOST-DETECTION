"""Pilot Store Production Suite for Ghost Detection Pro.

Provides all 6 commercial pilot-store features in one zero-dependency module
(stdlib + OpenCV + NumPy only):

  1. StaffUniformFilter (KVKK-safe — ZERO face recognition):
     Identifies store employees strictly by upper-torso uniform/apron color preset
     (red, blue, navy, green, orange, yellow, burgundy) OR 1-click enrolled torso
     HSV color histograms persisted in `config/staff_uniforms.json`.
  2. ShoppingBasketFilter:
     Detects bright retail shopping baskets / carts carried beside the shopper so
     dropping merchandise into an open store basket is never confused with hiding
     an item inside a personal bag/pocket.
  3. Multi-Recipient Telegram Role Routing (`parse_telegram_chat_ids`,
     `resolve_telegram_recipients`):
     Splits Patron/Owner Chat IDs (everything: alarms + 22:00 summary + camera
     outages + weekly report) from Cashier/Security Staff Group Chat IDs (urgent
     live red alarms ONLY).
  4. Executive Loss-Prevention PDF Report (`generate_loss_prevention_pdf`) &
     Weekly Summary (`build_weekly_executive_summary_text`):
     Pure-Python valid PDF 1.4 report with KPI summary, estimated saved TRY value,
     hourly & aisle risk bar charts, camera uptime, and KVKK compliance statement.
  5. Legal/Police KVKK Evidence ZIP (`build_verified_evidence_zip`):
     Bundles KVKK-blurred clip + evidence frames + `manifest.json` + per-file
     SHA-256 verification checksums (`DOGRULAMA_SHA256.txt`).
  6. 1-Click Pilot Preflight Diagnostics (`run_pilot_preflight_diagnostics`):
     5-second scored 0-100 readiness audit for cameras (resolution, FPS, luma,
     sharpness, RTSP Main-Stream HD support, zones), GPU/CPU latency, VDS Hub
     reachability, Telegram roles, and KVKK settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

BBox = Tuple[int, int, int, int]


# ---------------------------------------------------------------------------
# 1. KVKK-Safe Staff Uniform / Apron Filter (Torso Color Only — Zero Face ID)
# ---------------------------------------------------------------------------

# OpenCV HSV ranges: H in [0..179], S in [0..255], V in [0..255]
UNIFORM_COLOR_PRESETS: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    "kirmizi": [((0, 95, 55), (10, 255, 255)), ((168, 95, 55), (179, 255, 255))],
    "red": [((0, 95, 55), (10, 255, 255)), ((168, 95, 55), (179, 255, 255))],
    "bordo": [((0, 85, 35), (10, 255, 165)), ((165, 85, 35), (179, 255, 165))],
    "mavi": [((96, 85, 50), (126, 255, 255))],
    "blue": [((96, 85, 50), (126, 255, 255))],
    "lacivert": [((102, 70, 25), (132, 255, 155))],
    "yesil": [((38, 75, 45), (86, 255, 255))],
    "green": [((38, 75, 45), (86, 255, 255))],
    "turuncu": [((11, 110, 70), (24, 255, 255))],
    "orange": [((11, 110, 70), (24, 255, 255))],
    "sari": [((22, 100, 85), (36, 255, 255))],
    "yellow": [((22, 100, 85), (36, 255, 255))],
    "mor": [((128, 70, 45), (160, 255, 255))],
}

UNIFORM_PRESET_LABELS: Dict[str, str] = {
    "": "Kapalı (yalnızca kayıtlı örnekler)",
    "kirmizi": "Kırmızı Önlük / Yelek",
    "mavi": "Mavi / Turkuaz Üniforma",
    "lacivert": "Lacivert Üniforma",
    "yesil": "Yeşil Önlük / Yelek",
    "turuncu": "Turuncu Yelek",
    "sari": "Sarı Yelek",
    "bordo": "Bordo Önlük",
    "mor": "Mor Üniforma",
}


def extract_torso_hsv_signature(frame: np.ndarray, bbox: BBox) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extract upper-torso HSV patch (strictly below head/neck) + L2-normalized HS histogram."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw, bh = x2 - x1, y2 - y1
    if bw < 14 or bh < 24:
        return None
    # Upper-torso apron/vest region strictly below head (0.24..0.58 height, inner 60% width)
    tx1 = max(0, min(fw - 1, int(x1 + 0.20 * bw)))
    tx2 = max(tx1 + 1, min(fw, int(x2 - 0.20 * bw)))
    ty1 = max(0, min(fh - 1, int(y1 + 0.24 * bh)))
    ty2 = max(ty1 + 1, min(fh, int(y1 + 0.58 * bh)))
    patch = frame[ty1:ty2, tx1:tx2]
    if patch.size == 0 or patch.shape[0] < 6 or patch.shape[1] < 6:
        return None
    if max(patch.shape[:2]) > 48:
        patch = cv2.resize(patch, (32, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).astype(np.float32).ravel()
    norm = float(np.linalg.norm(hist))
    if norm < 1e-6:
        return None
    return hsv, (hist / norm).astype(np.float32)


def _preset_color_ratio(hsv: np.ndarray, preset: str) -> float:
    ranges = UNIFORM_COLOR_PRESETS.get(str(preset or "").strip().lower())
    if not ranges or hsv is None or hsv.size == 0:
        return 0.0
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        m = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
        mask = cv2.bitwise_or(mask, m)
    return float(np.count_nonzero(mask)) / float(max(1, mask.size))


class StaffUniformFilter:
    """KVKK-safe employee exemption using torso uniform color presets + enrolled HS histograms."""

    def __init__(
        self,
        config_dir: Optional[Path] = None,
        *,
        enabled: bool = False,
        preset_color: str = "",
        preset_min_ratio: float = 0.36,
        hist_min_sim: float = 0.85,
        confirm_ticks: int = 2,
    ) -> None:
        self._lock = threading.RLock()
        self._path = (Path(config_dir) / "staff_uniforms.json") if config_dir is not None else None
        self.enabled = bool(enabled)
        self.preset_color = str(preset_color or "").strip().lower()
        self.preset_min_ratio = float(preset_min_ratio)
        self.hist_min_sim = float(hist_min_sim)
        self.confirm_ticks = max(1, int(confirm_ticks))
        self._enrolled: List[Dict[str, Any]] = []
        self._track_hits: Dict[Tuple[str, int], Tuple[int, float, float]] = {}  # (cam, tid) -> (streak, staff_until, last_ts)
        self._load()

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if "enabled" in raw:
                    self.enabled = bool(raw["enabled"])
                if "preset_color" in raw:
                    self.preset_color = str(raw.get("preset_color") or "").strip().lower()
                items = raw.get("enrolled") or []
                clean: List[Dict[str, Any]] = []
                for it in items[:24]:
                    vec = it.get("hist")
                    if isinstance(vec, list) and len(vec) == 144:
                        arr = np.asarray(vec, dtype=np.float32)
                        n = float(np.linalg.norm(arr))
                        if n > 1e-6:
                            clean.append({
                                "id": str(it.get("id") or f"u{len(clean)+1}"),
                                "label": str(it.get("label") or "Personel")[:40],
                                "created_utc": str(it.get("created_utc") or ""),
                                "hist": (arr / n).astype(np.float32),
                            })
                self._enrolled = clean
        except Exception:
            pass

    def _save(self) -> None:
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "enabled": self.enabled,
                "preset_color": self.preset_color,
                "enrolled": [
                    {
                        "id": it["id"],
                        "label": it["label"],
                        "created_utc": it.get("created_utc", ""),
                        "hist": [round(float(v), 5) for v in it["hist"].tolist()],
                    }
                    for it in self._enrolled
                ],
            }
            tmp = self._path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self._path)
        except OSError:
            pass

    def configure(self, *, enabled: Optional[bool] = None, preset_color: Optional[str] = None, clear_enrolled: bool = False) -> Dict[str, Any]:
        with self._lock:
            if enabled is not None:
                self.enabled = bool(enabled)
            if preset_color is not None:
                c = str(preset_color or "").strip().lower()
                self.preset_color = c if (not c or c in UNIFORM_COLOR_PRESETS) else ""
            if clear_enrolled:
                self._enrolled.clear()
            self._track_hits.clear()
            self._save()
            return {
                "enabled": bool(self.enabled),
                "preset_color": self.preset_color,
                "enrolled_count": len(self._enrolled),
                "presets": UNIFORM_PRESET_LABELS,
            }

    def enroll_from_image(self, image: np.ndarray, bbox: Optional[BBox] = None, label: str = "Personel") -> bool:
        """Enroll a staff uniform torso color histogram (KVKK-safe: zero facial data)."""
        if image is None or getattr(image, "size", 0) == 0:
            return False
        h, w = image.shape[:2]
        eff_box = bbox if bbox is not None else (int(w * 0.12), int(h * 0.05), int(w * 0.88), int(h * 0.95))
        sig = extract_torso_hsv_signature(image, eff_box)
        if sig is None:
            return False
        _, hist = sig
        with self._lock:
            self._enrolled.append({
                "id": f"staff_{int(time.time())}_{len(self._enrolled) + 1}",
                "label": str(label or "Personel")[:40],
                "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "hist": hist,
            })
            if len(self._enrolled) > 20:
                self._enrolled = self._enrolled[-20:]
            self.enabled = True
            self._save()
        return True

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": bool(self.enabled),
                "preset_color": self.preset_color,
                "enrolled_count": len(self._enrolled),
                "presets": UNIFORM_PRESET_LABELS,
            }

    def is_staff(self, camera_name: str, tid: int, now: float, frame: np.ndarray, bbox: BBox) -> bool:
        """Return True if tracked person matches configured store staff uniform."""
        with self._lock:
            if not self.enabled or (not self.preset_color and not self._enrolled):
                return False
            preset = self.preset_color
            enrolled_hists = [it["hist"] for it in self._enrolled]

        key = (str(camera_name or "Kamera 1"), int(tid))
        rec = self._track_hits.get(key)
        if rec is not None and now >= rec[2] and now <= rec[1]:
            return True

        sig = extract_torso_hsv_signature(frame, bbox)
        if sig is None:
            return False
        hsv, hist = sig

        matched = False
        if preset and _preset_color_ratio(hsv, preset) >= self.preset_min_ratio:
            matched = True
        if not matched and enrolled_hists:
            best_sim = max(float(np.dot(hist, eh)) for eh in enrolled_hists)
            if best_sim >= self.hist_min_sim:
                matched = True

        with self._lock:
            streak, staff_until, last_ts = self._track_hits.get(key, (0, -1e9, -1e9))
            if now < last_ts:
                streak, staff_until = 0, -1e9
            if matched:
                streak += 1
                if streak >= self.confirm_ticks:
                    staff_until = max(staff_until, now + 3.0)
            else:
                streak = max(0, streak - 1)
            self._track_hits[key] = (streak, staff_until, now)
            if len(self._track_hits) > 256:
                cutoff = now - 60.0
                self._track_hits = {k: v for k, v in self._track_hits.items() if v[2] >= cutoff}
            return now <= staff_until


# ---------------------------------------------------------------------------
# 2. Retail Shopping Basket / Cart Awareness Filter
# ---------------------------------------------------------------------------

BASKET_COLOR_PRESETS: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    "kirmizi": [((0, 115, 65), (10, 255, 255)), ((168, 115, 65), (179, 255, 255))],
    "mavi": [((96, 115, 65), (126, 255, 255))],
    "yesil": [((38, 105, 60), (85, 255, 255))],
    "turuncu": [((10, 125, 80), (23, 255, 255))],
    "sari": [((22, 120, 95), (36, 255, 255))],
}


class ShoppingBasketFilter:
    """Detects brightly colored store shopping baskets carried beside a shopper (<0.25 ms).

    When a shopper drops a shelf item into an open retail shopping basket, this prevents
    false concealment alarms from bag/drop/object detectors while keeping pocket/coat/personal-bag
    concealment detection completely intact.
    """

    def __init__(self, *, enabled: bool = True, basket_color: str = "auto") -> None:
        self.enabled = bool(enabled)
        self.basket_color = str(basket_color or "auto").strip().lower()

    def detect_basket_box(self, frame: np.ndarray, bbox: BBox) -> Optional[BBox]:
        """Return frame pixel bbox of a bright store shopping basket near the shopper's lower side, or None."""
        if not self.enabled or frame is None or getattr(frame, "size", 0) == 0:
            return None
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        if bw < 20 or bh < 36:
            return None

        # Search zone: lower body & immediate left/right carry sides (where hand baskets hang)
        sx1 = max(0, int(x1 - 0.50 * bw))
        sx2 = min(fw, int(x2 + 0.50 * bw))
        sy1 = max(0, int(y1 + 0.44 * bh))
        sy2 = min(fh, min(y2 + int(0.10 * bh), fh))
        if (sx2 - sx1) < 20 or (sy2 - sy1) < 18:
            return None

        roi = frame[sy1:sy2, sx1:sx2]
        rh, rw = roi.shape[:2]
        scale = 1.0
        if max(rh, rw) > 160:
            scale = 160.0 / float(max(rh, rw))
            roi_s = cv2.resize(roi, (max(16, int(rw * scale)), max(16, int(rh * scale))), interpolation=cv2.INTER_AREA)
        else:
            roi_s = roi
        hsv = cv2.cvtColor(roi_s, cv2.COLOR_BGR2HSV)

        # Build mask for configured basket color (or vivid retail red/blue/green/orange when 'auto')
        if self.basket_color in BASKET_COLOR_PRESETS:
            target_keys = [self.basket_color]
        else:
            target_keys = ["kirmizi", "mavi", "yesil", "turuncu"]

        best_box: Optional[BBox] = None
        best_area = 0.0
        min_blob_area = max(36.0, (roi_s.shape[0] * roi_s.shape[1]) * 0.055)
        max_blob_area = (roi_s.shape[0] * roi_s.shape[1]) * 0.65

        for ck in target_keys:
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo, hi in BASKET_COLOR_PRESETS[ck]:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8)))
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = float(cv2.contourArea(c))
                if area < min_blob_area or area > max_blob_area:
                    continue
                bx, by, cw, ch = cv2.boundingRect(c)
                if cw < 10 or ch < 8:
                    continue
                fill_ratio = area / float(max(1, cw * ch))
                aspect = cw / float(max(1, ch))
                # Retail hand-baskets are solid boxy shapes (fill >= 0.42, aspect 0.55..2.6)
                if fill_ratio >= 0.42 and 0.55 <= aspect <= 2.6 and area > best_area:
                    best_area = area
                    fx1 = sx1 + int(round(bx / scale))
                    fy1 = sy1 + int(round(by / scale))
                    fx2 = sx1 + int(round((bx + cw) / scale))
                    fy2 = sy1 + int(round((by + ch) / scale))
                    # Reject blobs purely centered on torso/pants (keep side/front-carried baskets)
                    bcx = 0.5 * (fx1 + fx2)
                    in_inner_torso = (x1 + 0.25 * bw) <= bcx <= (x2 - 0.25 * bw) and fy1 < (y1 + 0.60 * bh)
                    if not in_inner_torso:
                        best_box = (fx1, fy1, fx2, fy2)
        return best_box

    @staticmethod
    def point_in_basket(pt: Optional[Tuple[float, float]], basket_box: Optional[BBox], pad: int = 16) -> bool:
        if pt is None or basket_box is None:
            return False
        bx1, by1, bx2, by2 = basket_box
        return (bx1 - pad) <= pt[0] <= (bx2 + pad) and (by1 - pad) <= pt[1] <= (by2 + pad)

    @staticmethod
    def boxes_overlap(a: Optional[BBox], b: Optional[BBox], min_iou: float = 0.22) -> bool:
        if a is None or b is None:
            return False
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter <= 0:
            return False
        ua = max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
        return (inter / float(ua)) >= min_iou


# ---------------------------------------------------------------------------
# 3. Multi-Recipient Telegram & Role Routing (Patron vs Kasiyer/Güvenlik)
# ---------------------------------------------------------------------------

def parse_telegram_chat_ids(raw: Any) -> List[str]:
    """Parse comma/semicolon/newline/space separated Telegram Chat IDs (supports groups like -100...)."""
    text = str(raw or "").strip()
    if not text:
        return []
    out: List[str] = []
    seen: set[str] = set()
    for tok in re.split(r"[,;\s\r\n]+", text):
        cid = tok.strip()
        if not cid:
            continue
        if re.fullmatch(r"-?\d{5,20}", cid) and cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def resolve_telegram_recipients(
    owner_chat_ids: Any,
    staff_chat_ids: Any = "",
    *,
    role: str = "alarm",
) -> List[str]:
    """Resolve deduplicated Telegram chat IDs by notification role.

    - role == 'alarm' (urgent live theft/fall): Patron/Owner IDs + Cashier/Security Staff IDs.
    - role == 'ops'   (daily boss summary, camera offline, power cut, weekly PDF): Patron/Owner IDs ONLY.
    """
    owners = parse_telegram_chat_ids(owner_chat_ids)
    if str(role or "alarm").lower() != "alarm":
        return owners
    staff = parse_telegram_chat_ids(staff_chat_ids)
    merged: List[str] = list(owners)
    seen = set(merged)
    for cid in staff:
        if cid not in seen:
            seen.add(cid)
            merged.append(cid)
    return merged


# ---------------------------------------------------------------------------
# 4. Executive Loss-Prevention PDF Report (Pure Python PDF 1.4 — Zero Deps)
# ---------------------------------------------------------------------------

_TR_ASCII_MAP = str.maketrans({
    "ç": "c", "Ç": "C", "ğ": "g", "Ğ": "G", "ı": "i", "İ": "I",
    "ö": "o", "Ö": "O", "ş": "s", "Ş": "S", "ü": "u", "Ü": "U",
    "₺": "TL", "—": "-", "–": "-", "•": "*", "“": '"', "”": '"',
})


def _pdf_safe(text: Any) -> str:
    s = str(text or "").translate(_TR_ASCII_MAP)
    s = "".join(ch if 32 <= ord(ch) <= 126 else " " for ch in s)
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def compute_executive_metrics(
    alerts: Sequence[Dict[str, Any]],
    *,
    store_name: str = "Magaza 1",
    days: int = 7,
    avg_item_tl: float = 350.0,
    stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute structured loss-prevention KPIs for PDF & Telegram executive reports."""
    days = max(1, min(90, int(days)))
    avg_tl = max(10.0, float(avg_item_tl))
    cutoff_ts = time.time() - days * 86400.0

    hourly: Dict[str, int] = {f"{h:02d}": 0 for h in range(24)}
    by_camera: Dict[str, Dict[str, int]] = {}
    total = confirmed = false_alarms = pending = 0

    for a in alerts or []:
        ev_ts = float(a.get("created_ts") or 0.0)
        ts_str = str(a.get("timestamp") or "")
        if ev_ts <= 0.0 and ts_str:
            try:
                ev_ts = datetime.strptime(ts_str, "%d.%m.%Y %H:%M:%S").timestamp()
            except ValueError:
                ev_ts = time.time()
        if ev_ts > 0.0 and ev_ts < cutoff_ts:
            continue
        total += 1
        cam = str(a.get("camera_name") or "Kamera 1")
        st = str(a.get("status") or "pending").lower()
        b = by_camera.setdefault(cam, {"total": 0, "confirmed": 0, "false_alarm": 0, "pending": 0})
        b["total"] += 1
        if st in ("caught", "confirmed", "keep_evidence"):
            b["confirmed"] += 1
            confirmed += 1
        elif st == "false_alarm":
            b["false_alarm"] += 1
            false_alarms += 1
        else:
            b["pending"] += 1
            pending += 1

        parts = ts_str.split()
        if len(parts) >= 2 and ":" in parts[1]:
            hr = parts[1].split(":")[0].zfill(2)
            if hr in hourly:
                hourly[hr] += 1

    labeled = confirmed + false_alarms
    precision_pct = round(100.0 * confirmed / labeled, 1) if labeled > 0 else None
    est_saved_tl = round(confirmed * avg_tl, 0)
    peak_hour = max(hourly.items(), key=lambda kv: kv[1])[0] if any(hourly.values()) else "-"
    peak_cam = max(by_camera.items(), key=lambda kv: kv[1]["total"])[0] if by_camera else "-"

    st_d = stats or {}
    cams = st_d.get("camera_statuses") or []
    cam_total = max(1, len(cams)) if cams else int(st_d.get("camera_count") or 1)
    cam_online = sum(1 for c in cams if c.get("connected")) if cams else (1 if st_d.get("camera_connected") else 0)
    uptime_pct = round(100.0 * cam_online / float(cam_total), 1)

    return {
        "store_name": store_name,
        "days": days,
        "generated_at": datetime.now().strftime("%d.%m.%Y %H:%M"),
        "total_alerts": total,
        "confirmed": confirmed,
        "false_alarms": false_alarms,
        "pending": pending,
        "precision_pct": precision_pct,
        "avg_item_tl": avg_tl,
        "estimated_saved_tl": est_saved_tl,
        "peak_hour": peak_hour,
        "peak_camera": peak_cam,
        "cameras_online": cam_online,
        "cameras_total": cam_total,
        "uptime_pct": uptime_pct,
        "hourly": hourly,
        "by_camera": by_camera,
    }


def build_weekly_executive_summary_text(metrics: Dict[str, Any]) -> str:
    """Format crisp Turkish weekly/monthly Telegram executive report for store owner."""
    prec = f"%{metrics['precision_pct']:.1f}" if metrics.get("precision_pct") is not None else "Henüz etiketlenmedi"
    saved = f"{int(metrics.get('estimated_saved_tl', 0)):,}".replace(",", ".")
    return (
        f"📊 HAFTALIK ZARAR ÖNLEME RAPORU — {metrics.get('store_name', 'Mağaza 1')}\n"
        f"Dönem: Son {metrics.get('days', 7)} gün ({metrics.get('generated_at', '')})\n"
        f"────────────────────\n"
        f"🚨 Toplam Alarm: {metrics.get('total_alerts', 0)} "
        f"(✅ {metrics.get('confirmed', 0)} onaylı | ❌ {metrics.get('false_alarm', metrics.get('false_alarms', 0))} yanlış | ⏳ {metrics.get('pending', 0)} bekleyen)\n"
        f"💰 Tahmini Kurtarılan Ciro: ~{saved} TL\n"
        f"🎯 Doğruluk Oranı: {prec}\n"
        f"🔥 En Riskli Saat / Reyon: {metrics.get('peak_hour', '-')}:00 | {metrics.get('peak_camera', '-')}\n"
        f"📹 Kamera Durumu: {metrics.get('cameras_online', 0)}/{metrics.get('cameras_total', 1)} aktif (%{metrics.get('uptime_pct', 0)})\n"
        f"🛡️ KVKK: Yüzler otomatik bulanık, biyometrik kayıt YOK."
    )


def generate_loss_prevention_pdf(metrics: Dict[str, Any]) -> bytes:
    """Generate a clean, single-page A4 executive PDF 1.4 report with vector bar charts."""
    W, H = 595, 842  # A4 portrait in points
    cmds: List[str] = []

    def rect(x: float, y: float, w: float, h: float, r: float, g: float, b: float) -> None:
        cmds.append(f"{r:.3f} {g:.3f} {b:.3f} rg {x:.1f} {y:.1f} {w:.1f} {h:.1f} re f")

    def text(x: float, y: float, txt: str, size: int = 10, bold: bool = False, rgb: Tuple[float, float, float] = (0.12, 0.14, 0.18)) -> None:
        font = "/F2" if bold else "/F1"
        cmds.append(f"BT {font} {size} Tf {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} rg 1 0 0 1 {x:.1f} {y:.1f} Tm ({_pdf_safe(txt)}) Tj ET")

    # Header banner
    rect(0, H - 96, W, 96, 0.07, 0.11, 0.18)
    text(36, H - 42, "GHOST DETECTION PRO - YONETICI ZARAR ONLEME RAPORU", 15, bold=True, rgb=(1.0, 1.0, 1.0))
    text(
        36,
        H - 64,
        f"Magaza: {metrics.get('store_name', 'Magaza 1')}  |  Donem: Son {metrics.get('days', 7)} gun  |  Olusturma: {metrics.get('generated_at', '')}",
        9,
        rgb=(0.76, 0.84, 0.96),
    )
    text(36, H - 80, "KVKK Uyumlu: Yuz tanima yok, kanit goruntuleri yuz-bulanik, yerel PC isleme.", 8, rgb=(0.55, 0.85, 0.72))

    # KPI Cards (4 boxes)
    saved_str = f"{int(metrics.get('estimated_saved_tl', 0)):,} TL".replace(",", ".")
    prec_str = f"%{metrics['precision_pct']:.1f}" if metrics.get("precision_pct") is not None else "N/A"
    kpis = [
        ("TOPLAM ALARM", str(metrics.get("total_alerts", 0)), f"Onayli: {metrics.get('confirmed', 0)} | Yanlis: {metrics.get('false_alarms', 0)}"),
        ("KURTARILAN CIRO", saved_str, f"Ort. sepet: {int(metrics.get('avg_item_tl', 350))} TL"),
        ("DOGRULUK ORANI", prec_str, f"En riskli saat: {metrics.get('peak_hour', '-')}:00"),
        ("KAMERA AKTIF", f"{metrics.get('cameras_online', 0)}/{metrics.get('cameras_total', 1)}", f"Uptime: %{metrics.get('uptime_pct', 0)}"),
    ]
    cw = 124.0
    for idx, (lbl, val, sub) in enumerate(kpis):
        cx = 36.0 + idx * (cw + 9.0)
        cy = H - 182.0
        rect(cx, cy, cw, 68, 0.95, 0.96, 0.98)
        rect(cx, cy + 64, cw, 4, 0.13, 0.50, 0.88)
        text(cx + 8, cy + 48, lbl, 7, bold=True, rgb=(0.38, 0.44, 0.54))
        text(cx + 8, cy + 25, val, 14, bold=True, rgb=(0.08, 0.12, 0.20))
        text(cx + 8, cy + 9, sub, 7, rgb=(0.40, 0.46, 0.55))

    # Section 1: Camera / Aisle Breakdown Table
    y_sec = H - 220.0
    text(36, y_sec, "1. REYON / KAMERA BAZLI OLAY DAGILIMI", 11, bold=True)
    rect(36, y_sec - 22, W - 72, 18, 0.14, 0.20, 0.30)
    text(44, y_sec - 16, "Kamera / Reyon", 8, bold=True, rgb=(1, 1, 1))
    text(260, y_sec - 16, "Toplam", 8, bold=True, rgb=(1, 1, 1))
    text(335, y_sec - 16, "Onayli", 8, bold=True, rgb=(1, 1, 1))
    text(410, y_sec - 16, "Yanlis", 8, bold=True, rgb=(1, 1, 1))
    text(485, y_sec - 16, "Bekleyen", 8, bold=True, rgb=(1, 1, 1))

    by_cam = list((metrics.get("by_camera") or {}).items())[:8]
    if not by_cam:
        by_cam = [("Henuz kayit yok", {"total": 0, "confirmed": 0, "false_alarm": 0, "pending": 0})]
    row_y = y_sec - 40.0
    for r_i, (cname, cd) in enumerate(by_cam):
        if r_i % 2 == 0:
            rect(36, row_y - 4, W - 72, 17, 0.96, 0.97, 0.99)
        text(44, row_y, cname[:34], 8)
        text(268, row_y, str(cd.get("total", 0)), 8, bold=True)
        text(342, row_y, str(cd.get("confirmed", 0)), 8, rgb=(0.08, 0.52, 0.26))
        text(416, row_y, str(cd.get("false_alarm", 0)), 8, rgb=(0.75, 0.20, 0.20))
        text(494, row_y, str(cd.get("pending", 0)), 8)
        row_y -= 18.0

    # Section 2: 24-Hour Risk Bar Chart
    chart_top = min(row_y - 24.0, 380.0)
    text(36, chart_top, "2. SAAT DILIMINE GORE RISK YOGUNLUGU (00:00 - 23:00)", 11, bold=True)
    base_y = chart_top - 120.0
    rect(36, base_y, W - 72, 105, 0.97, 0.98, 0.99)
    hourly = metrics.get("hourly") or {}
    max_h = max([int(hourly.get(f"{h:02d}", 0)) for h in range(24)] + [1])
    bar_w = (W - 96.0) / 24.0
    for h in range(24):
        cnt = int(hourly.get(f"{h:02d}", 0))
        bh_px = (cnt / float(max_h)) * 78.0 if cnt > 0 else 2.0
        bx = 48.0 + h * bar_w
        if cnt > 0:
            rect(bx + 2, base_y + 18, bar_w - 5, bh_px, 0.88, 0.28, 0.22)
        else:
            rect(bx + 2, base_y + 18, bar_w - 5, 2.0, 0.80, 0.84, 0.90)
        if h % 2 == 0:
            text(bx + 2, base_y + 6, f"{h:02d}", 7, rgb=(0.35, 0.40, 0.48))

    # Footer
    rect(36, 44, W - 72, 1, 0.82, 0.85, 0.90)
    text(36, 28, "Ghost Detection Pro - Otomatik Pilot Magaza Raporu | Karar personele aittir, 6698 sayili KVKK uyumludur.", 8, rgb=(0.42, 0.46, 0.54))

    stream_bytes = ("\n".join(cmds) + "\n").encode("latin-1", errors="replace")

    # Assemble minimal valid PDF 1.4 byte stream with accurate xref table
    objs: List[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W} {H}] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>\nendobj\n".encode("ascii"),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n",
        f"6 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii") + stream_bytes + b"endstream\nendobj\n",
    ]
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj in objs:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objs) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 5. SHA-256 Verified Legal / Police KVKK Evidence ZIP Pack
# ---------------------------------------------------------------------------

def build_verified_evidence_zip(alert: Dict[str, Any], store_name: str = "Magaza 1") -> bytes:
    """Package KVKK-blurred video + body/frame photos + cryptographic SHA-256 integrity manifest."""
    aid = str(alert.get("id") or "olay")
    entries: List[Tuple[str, Path]] = []
    for label, key in (
        (f"kanit_video_{aid}.mp4", "video_path"),
        (f"kanit_kisi_{aid}.jpg", "suspect_image_path"),
        (f"kanit_kare_{aid}.jpg", "full_frame_path"),
    ):
        raw_p = str(alert.get(key) or "").strip()
        if raw_p:
            p = Path(raw_p)
            if p.is_file():
                entries.append((label, p))

    buf = io.BytesIO()
    hashes: Dict[str, str] = {}
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc_name, path in entries:
            data = path.read_bytes()
            hashes[arc_name] = hashlib.sha256(data).hexdigest()
            zf.writestr(arc_name, data)

        manifest = {
            "schema": "ghost-evidence-pack-v1",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "store_name": store_name,
            "alert_id": aid,
            "timestamp": str(alert.get("timestamp") or ""),
            "camera_name": str(alert.get("camera_name") or ""),
            "level": str(alert.get("level") or "alarm"),
            "status": str(alert.get("status") or "pending"),
            "confidence_pct": alert.get("confidence", 0),
            "reason": str(alert.get("reason") or ""),
            "kvkk_anonymized": True,
            "files_sha256": hashes,
        }
        manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
        zf.writestr("manifest.json", manifest_bytes)

        verify_lines = [
            f"GHOST DETECTION PRO — SHA-256 KANIT BÜTÜNLÜK DOĞRULAMA",
            f"Mağaza: {store_name} | Olay ID: {aid} | Zaman: {manifest['timestamp']}",
            f"Oluşturma (UTC): {manifest['generated_utc']}",
            "-" * 64,
        ]
        for fname, digest in hashes.items():
            verify_lines.append(f"{digest}  {fname}")
        verify_lines.append(f"{manifest_sha}  manifest.json")
        verify_lines.append("-" * 64)
        verify_lines.append("Herhangi bir dosya değiştirilirse yukarıdaki SHA-256 özeti uyuşmayacaktır.")
        zf.writestr("DOGRULAMA_SHA256.txt", ("\n".join(verify_lines) + "\n").encode("utf-8"))

    return buf.getvalue()


# ---------------------------------------------------------------------------
# 6. 1-Click Pilot Store Preflight Diagnostics (5-Second Site Readiness Audit)
# ---------------------------------------------------------------------------

def run_pilot_preflight_diagnostics(
    *,
    detector: Any,
    config: Dict[str, Any],
    vlm_health_url: str = "http://93.177.102.28/health",
    check_network: bool = True,
) -> Dict[str, Any]:
    """Run a comprehensive pilot-store site readiness audit across cameras, AI, VLM Hub, Telegram & KVKK."""
    from distant_cctv import infer_rtsp_mainstream_url

    checks: List[Dict[str, Any]] = []
    camera_reports: List[Dict[str, Any]] = []
    recommendations: List[str] = []

    slots = list(getattr(detector, "slots", []) or []) if detector is not None else []
    stats = dict(getattr(detector, "stats", {}) or {}) if detector is not None else {}
    zm = getattr(detector, "zone_manager", None) if detector is not None else None
    shelves = getattr(detector, "shelves", {}) or {} if detector is not None else {}

    # 1) Per-camera visual quality, FPS, resolution, RTSP Main-Stream HD & zone check
    connected_cams = 0
    for sl in slots:
        cam_name = str(getattr(sl, "name", "Kamera 1"))
        src = str(getattr(sl, "source", "") or "")
        cam_obj = getattr(sl, "camera", None)
        connected = bool(getattr(cam_obj, "connected", False))
        if connected:
            connected_cams += 1
        view = getattr(sl, "last_view", None)
        w, h, luma, sharp = 0, 0, 0.0, 0.0
        if view is not None and getattr(view, "size", 0) > 0:
            h, w = view.shape[:2]
            small = cv2.resize(view, (160, 90), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
            luma = round(float(np.mean(gray)), 1)
            sharp = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)

        is_rtsp = src.lower().startswith("rtsp://")
        mainstream_ok = bool(infer_rtsp_mainstream_url(src)) if is_rtsp else None
        cam_zones = (getattr(zm, "zones", {}) or {}).get(cam_name, {}) if zm is not None else {}
        has_cashier = bool(cam_zones.get("cashier"))
        has_shelf = bool(shelves.get(cam_name) or cam_zones.get("shelf"))

        issues: List[str] = []
        if not connected:
            issues.append("Kamera bağlı değil")
        else:
            if luma < 45.0:
                issues.append("Görüntü karanlık (otomatik gece görüşü destekli)")
            elif luma > 215.0:
                issues.append("Aşırı parlak / ters ışık")
            if sharp < 18.0 and w > 0:
                issues.append("Görüntü bulanık — lens odağını temizleyin")
            if not has_cashier:
                issues.append("Kasa bölgesi çizilmemiş")
        status_c = "fail" if not connected else ("warn" if issues else "ok")
        camera_reports.append({
            "camera_name": cam_name,
            "connected": connected,
            "resolution": f"{w}x{h}" if w > 0 else "-",
            "luma": luma,
            "sharpness": sharp,
            "rtsp_mainstream_hd": mainstream_ok,
            "has_cashier_zone": has_cashier,
            "has_shelf_zone": has_shelf,
            "status": status_c,
            "issues": issues,
        })
        if not has_cashier and connected:
            recommendations.append(f"{cam_name}: Kasa varsa Kasa poligonunu çizin (sıfır kasa yanlış alarmı).")

    checks.append({
        "id": "cameras",
        "title": "Kamera Bağlantıları",
        "status": "ok" if (slots and connected_cams == len(slots)) else ("warn" if connected_cams > 0 else "fail"),
        "detail": f"{connected_cams}/{len(slots)} kamera aktif",
    })

    # 2) AI Performance & GPU/CPU Latency
    lat_ms = float(stats.get("latency_ms") or 0.0)
    fps_val = float(stats.get("fps") or 0.0)
    backend = str(stats.get("infer_backend") or "-")
    ai_ok = bool(stats.get("model_loaded")) and (lat_ms <= 120.0 or lat_ms == 0.0)
    checks.append({
        "id": "ai_speed",
        "title": "AI Motor Hızı & Donanım",
        "status": "ok" if ai_ok else "warn",
        "detail": f"{backend} | {lat_ms:.1f} ms | {fps_val:.1f} FPS",
    })
    if lat_ms > 120.0:
        recommendations.append("AI gecikmesi yüksek (>120 ms) — çoklu kamerada NVR Sub-Stream (640x360) kullanın.")

    # 3) Cloud VLM Hub Connectivity
    vlm_status = "warn"
    vlm_detail = "Kontrol edilmedi"
    if check_network and bool(config.get("vlm_check_enabled", True)):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(vlm_health_url, timeout=3.5) as resp:
                ms = round((time.perf_counter() - t0) * 1000.0, 0)
                body = json.loads(resp.read().decode("utf-8", "ignore"))
                if resp.status == 200 and body.get("vlm_ready"):
                    vlm_status = "ok"
                    vlm_detail = f"VDS Bulut AI hazır ({int(ms)} ms, bugün {body.get('vlm_calls_today', 0)} kontrol)"
                else:
                    vlm_status = "warn"
                    vlm_detail = f"Hub yanıtladı ama VLM hazır değil ({int(ms)} ms)"
        except Exception as exc:
            vlm_status = "warn"
            vlm_detail = f"VDS erişilemedi ({str(exc)[:60]}) — yedek Vercel/yerel mod devrede"
            recommendations.append("Mağaza internet bağlantısını kontrol edin (Bulut AI yedek moda düştü).")
    elif not bool(config.get("vlm_check_enabled", True)):
        vlm_status = "warn"
        vlm_detail = "Bulut AI doğrulama kapalı"
    checks.append({"id": "cloud_vlm", "title": "Bulut AI (Gemini) Doğrulama", "status": vlm_status, "detail": vlm_detail})

    # 4) Telegram Patron & Staff Role Routing
    tok = str(config.get("telegram_bot_token") or "").strip()
    owners = parse_telegram_chat_ids(config.get("telegram_chat_id"))
    staff = parse_telegram_chat_ids(config.get("telegram_staff_chat_ids"))
    tg_ok = bool(tok and owners)
    checks.append({
        "id": "telegram",
        "title": "Telegram Alarm & Patron Bildirimi",
        "status": "ok" if tg_ok else "fail",
        "detail": (
            f"Bağlı — {len(owners)} patron + {len(staff)} kasiyer/güvenlik alıcısı"
            if tg_ok
            else "Bot Token veya Patron Chat ID eksik"
        ),
    })
    if not tg_ok:
        recommendations.append("Ayarlar → Telegram bölümünden Bot Token ve Chat ID girip Test Gönder'e basın.")

    # 5) KVKK Privacy & Retention Compliance
    kvkk_blur = bool(config.get("kvkk_blur_faces", True))
    face_off = not bool(config.get("save_face_crops", False))
    ret_h = int(config.get("retention_hours", 48) or 48)
    kvkk_ok = kvkk_blur and face_off and (24 <= ret_h <= 72)
    checks.append({
        "id": "kvkk",
        "title": "KVKK Gizlilik & Otomatik Silme",
        "status": "ok" if kvkk_ok else "warn",
        "detail": f"Yüz sansür={'Açık' if kvkk_blur else 'Kapalı'} | Yüz kaydı={'Kapalı' if face_off else 'AÇIK'} | Saklama={ret_h}s",
    })
    if not kvkk_ok:
        recommendations.append("KVKK için yüz bulanıklaştırmayı açık, yüz kırpma kaydını kapalı ve saklamayı 48 saat tutun.")

    # 6) Staff Uniform & Basket Filters
    su_en = bool(config.get("staff_uniform_enabled", False))
    su_col = str(config.get("staff_uniform_color") or "")
    bsk_en = bool(config.get("basket_filter_enabled", True))
    checks.append({
        "id": "store_filters",
        "title": "Personel & Market Sepeti Filtreleri",
        "status": "ok",
        "detail": f"Sepet filtresi={'Açık' if bsk_en else 'Kapalı'} | Personel önlüğü={su_col or ('Kayıtlı' if su_en else 'Opsiyonel')}",
    })

    # Overall readiness score (0..100)
    weights = {"ok": 1.0, "warn": 0.65, "fail": 0.0}
    score = int(round(100.0 * sum(weights.get(c["status"], 0.5) for c in checks) / float(max(1, len(checks)))))
    ready = all(c["status"] != "fail" for c in checks)

    return {
        "ok": True,
        "ready": ready,
        "score_100": score,
        "checked_at": datetime.now().strftime("%d.%m.%Y %H:%M:%S"),
        "checks": checks,
        "cameras": camera_reports,
        "recommendations": recommendations,
    }


# ---------------------------------------------------------------------------
# 7. KVKK-Safe Same-Day Repeat Clothing Memory (RAM-only, Midnight Wipe)
# ---------------------------------------------------------------------------

class RepeatIncidentClothingMemory:
    """Tracks upper-torso clothing HSV histograms of same-day confirmed alarms strictly in RAM.

    KVKK guarantees:
      - ZERO face/biometric data (crops strictly below head/neck via `extract_torso_hsv_signature`).
      - Never persisted to disk; automatically wiped on calendar date rollover (00:00).
      - Detects a repeat shoplifter returning to another aisle within 25s..6h on the same day.
    """

    def __init__(self, min_sim: float = 0.88, min_gap_sec: float = 25.0, max_gap_sec: float = 6 * 3600.0) -> None:
        self._lock = threading.RLock()
        self.min_sim = float(min_sim)
        self.min_gap_sec = float(min_gap_sec)
        self.max_gap_sec = float(max_gap_sec)
        self._day_key: str = ""
        self._entries: List[Dict[str, Any]] = []

    def _rollover_if_needed(self, now: float) -> None:
        dk = datetime.fromtimestamp(now).strftime("%Y-%m-%d")
        if dk != self._day_key:
            self._day_key = dk
            self._entries.clear()

    def check_and_record(
        self,
        frame: np.ndarray,
        bbox: BBox,
        camera_name: str,
        now: float,
    ) -> Dict[str, Any]:
        """Match upper-torso clothing against earlier same-day alarms and record this incident."""
        sig = extract_torso_hsv_signature(frame, bbox)
        if sig is None:
            return {"matched": False, "repeat_count": 1, "last_camera": "", "elapsed_min": 0}
        _, hist = sig
        cam = str(camera_name or "Kamera 1")
        with self._lock:
            self._rollover_if_needed(now)
            best_idx = -1
            best_sim = self.min_sim
            for idx, rec in enumerate(self._entries):
                dt = now - float(rec["last_ts"])
                if dt < self.min_gap_sec or dt > self.max_gap_sec:
                    continue
                sim = float(np.dot(hist, rec["hist"]))
                if sim >= best_sim:
                    best_sim = sim
                    best_idx = idx
            if best_idx >= 0:
                rec = self._entries[best_idx]
                prev_cam = str(rec["camera"])
                elapsed_min = max(1, int(round((now - float(rec["last_ts"])) / 60.0)))
                rec["count"] = int(rec["count"]) + 1
                rec["last_ts"] = float(now)
                rec["camera"] = cam
                # Blend normalized histogram slightly for lighting robustness
                blended = 0.7 * rec["hist"] + 0.3 * hist
                n = float(np.linalg.norm(blended))
                if n > 1e-6:
                    rec["hist"] = (blended / n).astype(np.float32)
                return {
                    "matched": True,
                    "repeat_count": int(rec["count"]),
                    "last_camera": prev_cam,
                    "elapsed_min": elapsed_min,
                    "similarity": round(best_sim, 3),
                }
            self._entries.append({"hist": hist, "camera": cam, "last_ts": float(now), "count": 1})
            if len(self._entries) > 64:
                self._entries = self._entries[-64:]
            return {"matched": False, "repeat_count": 1, "last_camera": "", "elapsed_min": 0}


# ---------------------------------------------------------------------------
# 8. Peak-Hour Automatic Risk & Sensitivity Booster
# ---------------------------------------------------------------------------

class PeakHourAutoBooster:
    """Learns high-risk store hours from confirmed incidents and boosts sensitivity gently during rush hours."""

    def __init__(self, refresh_sec: float = 300.0) -> None:
        self._lock = threading.RLock()
        self.refresh_sec = float(refresh_sec)
        self._last_refresh: float = -1e9
        self._hour_counts: List[int] = [0] * 24
        self._peak_hours: List[int] = []

    def update_from_alerts(self, alerts: Sequence[Dict[str, Any]], now: Optional[float] = None) -> List[int]:
        ts = float(time.time() if now is None else now)
        with self._lock:
            if (ts - self._last_refresh) < self.refresh_sec and self._last_refresh > 0:
                return list(self._peak_hours)
            self._last_refresh = ts
            counts = [0] * 24
            for al in alerts:
                st = str(al.get("status") or "").lower()
                if st in ("false_alarm", "false", "dismissed"):
                    continue
                if str(al.get("level") or "alarm").lower() != "alarm":
                    continue
                at = al.get("timestamp_unix")
                hr = None
                if isinstance(at, (int, float)) and at > 1e8:
                    hr = datetime.fromtimestamp(float(at)).hour
                else:
                    raw_ts = str(al.get("timestamp") or "")
                    m = re.search(r"(\d{2}):\d{2}", raw_ts)
                    if m:
                        hr = int(m.group(1))
                if hr is not None and 0 <= hr <= 23:
                    counts[hr] += 2 if st in ("caught", "confirmed") else 1
            self._hour_counts = counts
            self._peak_hours = [h for h, c in enumerate(counts) if c >= 2]
            return list(self._peak_hours)

    def current_boost(self, hour: Optional[int] = None) -> Tuple[float, bool]:
        hr = int(datetime.now().hour if hour is None else hour) % 24
        with self._lock:
            if hr in self._peak_hours:
                c = self._hour_counts[hr]
                return (0.05 if c >= 4 else 0.03), True
            return 0.0, False

    def context_note(self, hour: Optional[int] = None) -> str:
        boost, is_peak = self.current_boost(hour=hour)
        if not is_peak:
            return ""
        hr = int(datetime.now().hour if hour is None else hour) % 24
        return f"Current hour ({hr:02d}:00) is a historically high-theft peak hour for this store (+{int(boost*100)}% alertness)."
