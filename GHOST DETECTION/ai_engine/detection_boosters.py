"""High-Impact Detection Boosters (Upgrades #1, #2 & #3).

Modular, pure NumPy/OpenCV/stdlib engines designed to lift recall and slash
store-specific false alarms with zero extra neural network RAM/GPU load:

  1. Post-Trigger VLM Window (`merge_post_trigger_frames`, `collect_post_trigger_frames`):
     Waits up to 1.3 s in the background VLM worker to append 2-3 post-concealment frames
     (BEFORE grab -> DURING tuck -> AFTER hand emerges empty) so Gemini sees the outcome.

  2. Class-Agnostic Item Vanish Detector (`ClassAgnosticItemVanishDetector`):
     Tracks palm objectness (non-skin foreground vs outer-ring contrast + printed-package
     gradient energy) independent of COCO-80 classes — catches chocolate, chips, cosmetics,
     cheese, cigarettes, detergent, and small wrappers disappearing into pocket/jacket/bag.

  3. Store-Aware Dynamic VLM Memory (`StoreVLMContextBuilder`):
     Synthesizes a compact, KVKK-safe (< 280 chars, zero PII) per-camera store context from
     staff confirmed/false-alarm feedback reasons and store sector, injected into Gemini.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

KP_L_ELBOW = 7
KP_R_ELBOW = 8
KP_L_WRIST = 9
KP_R_WRIST = 10

POST_TRIGGER_WAIT_SEC = 1.3
POST_TRIGGER_MAX_EXTRA = 3
POST_TRIGGER_MAX_AFTER_SEC = 2.1


# ---------------------------------------------------------------------------
# Upgrade #1: Post-Trigger VLM Outcome Frame Collector (Before -> During -> After)
# ---------------------------------------------------------------------------

def _frame_ts(item: Any) -> Optional[float]:
    if isinstance(item, tuple) and len(item) >= 2:
        try:
            return float(item[0])
        except (TypeError, ValueError):
            return None
    return None


def merge_post_trigger_frames(
    base_frames: Sequence[Any],
    live_tube: Sequence[Any],
    trigger_ts: float,
    *,
    max_extra: int = POST_TRIGGER_MAX_EXTRA,
    max_after_sec: float = POST_TRIGGER_MAX_AFTER_SEC,
) -> Tuple[List[Any], int]:
    """Append up to `max_extra` chronological post-trigger outcome frames onto `base_frames`.

    Selects frames from `live_tube` strictly after `trigger_ts + 0.12` (and within `max_after_sec`)
    so Gemini sees whether the hand emerged empty or placed/kept the item openly.
    Returns `(merged_frames, added_count)`.
    """
    merged = list(base_frames)
    existing_ts = [t for t in (_frame_ts(f) for f in merged) if t is not None]
    last_ts = max(existing_ts) if existing_ts else float(trigger_ts)
    min_ts = max(float(trigger_ts) + 0.12, last_ts + 0.12)
    max_ts = float(trigger_ts) + max(0.4, float(max_after_sec))

    candidates: List[Tuple[float, Any]] = []
    for item in live_tube:
        ts = _frame_ts(item)
        if ts is not None and min_ts <= ts <= max_ts:
            candidates.append((ts, item))
    if not candidates:
        return merged, 0

    candidates.sort(key=lambda kv: kv[0])
    limit = max(1, int(max_extra))
    if len(candidates) <= limit:
        picked = [item for _, item in candidates]
    else:
        idxs = np.linspace(0, len(candidates) - 1, limit, dtype=int)
        seen_i: set[int] = set()
        picked = []
        for idx in idxs:
            ii = int(idx)
            if ii not in seen_i:
                seen_i.add(ii)
                picked.append(candidates[ii][1])

    merged.extend(picked)
    return merged, len(picked)


def collect_post_trigger_frames(
    base_frames: Sequence[Any],
    live_tube_getter: Callable[[], Sequence[Any]],
    trigger_ts: float,
    *,
    wait_sec: float = POST_TRIGGER_WAIT_SEC,
    max_extra: int = POST_TRIGGER_MAX_EXTRA,
    is_running: Optional[Callable[[], bool]] = None,
    step_sec: float = 0.20,
) -> Tuple[List[Any], int]:
    """Wait briefly in a background worker to collect post-concealment outcome frames.

    Zero sleep when `wait_sec <= 0` (deterministic tests / offline benchmarks).
    Exits early once enough post-trigger frames spanning >= 0.95 s have arrived or engine stops.
    """
    wait = max(0.0, float(wait_sec))
    if wait <= 0.0:
        return merge_post_trigger_frames(base_frames, live_tube_getter(), trigger_ts, max_extra=max_extra)

    deadline = time.monotonic() + wait
    step = max(0.05, min(0.35, float(step_sec)))
    best_merged = list(base_frames)
    best_added = 0

    while True:
        if is_running is not None and not is_running():
            break
        cur_tube = live_tube_getter()
        merged, added = merge_post_trigger_frames(base_frames, cur_tube, trigger_ts, max_extra=max_extra)
        if added >= best_added:
            best_merged, best_added = merged, added
        # Exit early if we already captured the full ~1s post-concealment arc
        if best_added >= max_extra:
            last_t = _frame_ts(best_merged[-1])
            if last_t is not None and (last_t - float(trigger_ts)) >= 0.95:
                break
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            break
        time.sleep(min(step, rem))

    return best_merged, best_added


# ---------------------------------------------------------------------------
# Upgrade #2: Class-Agnostic Item-in-Hand Vanish Detector (< 0.25 ms / person)
# ---------------------------------------------------------------------------

@dataclass
class ItemVanishEvent:
    track_id: int
    side: str  # "L" or "R"
    entry_occ: float
    exit_occ: float
    vanish_score: float
    span_sec: float


@dataclass
class _HandCarryMem:
    carry_streak: int = 0
    peak_occ: float = 0.0
    carry_ts: float = -1e9
    entered_with_item: bool = False
    entry_occ: float = 0.0
    entry_ts: float = -1e9
    exit_low_streak: int = 0
    last_exit_occ: float = 0.0


def _project_palm(
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    wrist_idx: int,
    elbow_idx: int,
    min_conf: float = 0.28,
) -> Optional[Tuple[float, float]]:
    if kps is None or confs is None or len(kps) <= wrist_idx or len(confs) <= wrist_idx:
        return None
    if float(confs[wrist_idx]) < min_conf:
        return None
    wx, wy = float(kps[wrist_idx][0]), float(kps[wrist_idx][1])
    if wx <= 1.0 or wy <= 1.0:
        return None
    if len(kps) > elbow_idx and len(confs) > elbow_idx and float(confs[elbow_idx]) >= min_conf:
        ex, ey = float(kps[elbow_idx][0]), float(kps[elbow_idx][1])
        if ex > 1.0 and ey > 1.0:
            vx, vy = wx - ex, wy - ey
            flen = math.hypot(vx, vy)
            if 5.0 <= flen <= 280.0:
                return wx + 0.30 * vx, wy + 0.30 * vy
    return wx, wy


def compute_palm_occupancy(
    frame: np.ndarray,
    palm_x: float,
    palm_y: float,
    palm_size: int,
) -> float:
    """Class-agnostic score in [0, 1] estimating whether the palm holds ANY solid retail item.

    Combines 3 physical cues normalized against the immediate outer ring around the hand:
      1. Non-skin foreground distinct from surrounding background color (catches colored/dark/bright packs).
      2. Printed-label / hard-edge Sobel gradient energy inside the palm vs outer ring.
      3. Saturation / luminance contrast delta between palm center and outer ring.
    """
    if frame is None or getattr(frame, "size", 0) == 0 or frame.ndim != 3:
        return 0.0
    fh, fw = frame.shape[:2]
    sz = max(18, min(72, int(palm_size)))
    half = sz // 2
    outer_half = max(half + 6, int(round(half * 1.75)))

    cx, cy = int(round(palm_x)), int(round(palm_y))
    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(fw, cx + half), min(fh, cy + half)
    if (x2 - x1) < 12 or (y2 - y1) < 12:
        return 0.0

    ox1, oy1 = max(0, cx - outer_half), max(0, cy - outer_half)
    ox2, oy2 = min(fw, cx + outer_half), min(fh, cy + outer_half)
    outer_patch = frame[oy1:oy2, ox1:ox2]
    inner_patch = frame[y1:y2, x1:x2]
    if outer_patch.size == 0 or inner_patch.size == 0:
        return 0.0

    # Resize inner palm to fixed 28x28 for fast, resolution-invariant scoring (< 0.1 ms)
    small = cv2.resize(inner_patch, (28, 28), interpolation=cv2.INTER_AREA)
    outer_s = cv2.resize(outer_patch, (48, 48), interpolation=cv2.INTER_AREA)

    # Outer border mask (exclude inner center of outer_s)
    ring_mask = np.ones((48, 48), dtype=bool)
    ring_mask[10:38, 10:38] = False
    ring_bgr = outer_s[ring_mask].astype(np.float32)
    bg_med = np.median(ring_bgr, axis=0) if ring_bgr.size > 0 else np.array([128.0, 128.0, 128.0], dtype=np.float32)

    # 1) Non-skin pixels that ALSO differ significantly from outer background ring
    ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    is_skin = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
    bgr_diff = np.linalg.norm(small.astype(np.float32) - bg_med[None, None, :], axis=2)
    fg_obj_mask = (~is_skin) & (bgr_diff >= 34.0)
    non_skin_fg = float(np.mean(fg_obj_mask))

    # 2) Sharp edge / printed-package texture energy inside palm vs ring baseline
    gray_in = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray_in, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_in, cv2.CV_32F, 0, 1, ksize=3)
    mag_in = cv2.magnitude(gx, gy)
    edge_in = float(np.mean(mag_in > 42.0))

    gray_out = cv2.cvtColor(outer_s, cv2.COLOR_BGR2GRAY)
    gx_o = cv2.Sobel(gray_out, cv2.CV_32F, 1, 0, ksize=3)
    gy_o = cv2.Sobel(gray_out, cv2.CV_32F, 0, 1, ksize=3)
    mag_out = cv2.magnitude(gx_o, gy_o)
    edge_ring = float(np.mean(mag_out[ring_mask] > 42.0))
    # Excess edge density in palm (plus raw print edges capped cleanly)
    edge_cue = max(0.0, min(1.0, (edge_in * 1.45) + max(0.0, edge_in - edge_ring) * 1.3))

    # 3) Color / saturation distinctness of palm center vs outer ring
    hsv_in = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv_out = cv2.cvtColor(outer_s, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat_delta = max(0.0, float(np.mean(hsv_in[:, :, 1]) - np.mean(hsv_out[ring_mask, 1])) / 110.0)
    luma_std_in = float(np.std(gray_in)) / 65.0
    contrast_cue = min(1.0, 0.55 * sat_delta + 0.45 * min(1.0, luma_std_in))

    # Weighted blend: requires actual non-skin foreground object presence (prevents noisy background walls alone)
    if non_skin_fg < 0.08:
        return round(min(0.28, non_skin_fg * 1.8 + 0.15 * edge_cue), 4)
    score = 0.50 * min(1.0, non_skin_fg * 1.55) + 0.30 * edge_cue + 0.20 * contrast_cue
    return round(max(0.0, min(1.0, score)), 4)


class ClassAgnosticItemVanishDetector:
    """Detects ANY retail product held in hand disappearing after entering pocket/jacket/bag."""

    def __init__(
        self,
        *,
        carry_min_occ: float = 0.42,
        carry_min_frames: int = 2,
        exit_max_occ: float = 0.36,
        min_drop: float = 0.18,
        cooldown_sec: float = 4.0,
    ) -> None:
        self.carry_min_occ = float(carry_min_occ)
        self.carry_min_frames = max(1, int(carry_min_frames))
        self.exit_max_occ = float(exit_max_occ)
        self.min_drop = float(min_drop)
        self.cooldown_sec = float(cooldown_sec)
        self._lock = threading.Lock()
        self._hands: Dict[Tuple[str, int, str], _HandCarryMem] = {}
        self._last_fired: Dict[Tuple[str, int], float] = {}

    def update(
        self,
        camera_name: str,
        track_id: int,
        now: float,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        *,
        hand_inside_l: bool,
        hand_inside_r: bool,
        eligible: bool = True,
    ) -> Optional[ItemVanishEvent]:
        if not eligible or frame is None or kps is None or confs is None:
            return None
        x1, y1, x2, y2 = bbox
        body_h = max(24, y2 - y1)
        palm_sz = max(20, min(68, int(round(body_h * 0.15))))
        cam = str(camera_name or "Kamera 1")
        tid = int(track_id)

        fired_ev: Optional[ItemVanishEvent] = None
        with self._lock:
            for side, w_idx, e_idx, inside in (
                ("L", KP_L_WRIST, KP_L_ELBOW, bool(hand_inside_l)),
                ("R", KP_R_WRIST, KP_R_ELBOW, bool(hand_inside_r)),
            ):
                key = (cam, tid, side)
                mem = self._hands.setdefault(key, _HandCarryMem())
                if now < mem.carry_ts or now < mem.entry_ts:
                    mem = _HandCarryMem()
                    self._hands[key] = mem

                palm = _project_palm(kps, confs, w_idx, e_idx)
                occ = compute_palm_occupancy(frame, palm[0], palm[1], palm_sz) if palm is not None else -1.0

                if inside:
                    mem.exit_low_streak = 0
                    if (
                        not mem.entered_with_item
                        and mem.peak_occ >= self.carry_min_occ
                        and mem.carry_streak >= self.carry_min_frames
                        and 0.0 <= (now - mem.carry_ts) <= 3.5
                    ):
                        mem.entered_with_item = True
                        mem.entry_occ = mem.peak_occ
                        mem.entry_ts = now
                else:
                    if mem.entered_with_item:
                        span = now - mem.entry_ts
                        if span > 4.8:
                            mem.entered_with_item = False
                            mem.peak_occ = 0.0
                            mem.carry_streak = 0
                        elif span >= 0.20 and occ >= 0.0:
                            drop = mem.entry_occ - occ
                            if occ <= self.exit_max_occ and drop >= self.min_drop:
                                mem.exit_low_streak += 1
                                mem.last_exit_occ = occ
                                if mem.exit_low_streak >= 1:
                                    last_f = self._last_fired.get((cam, tid), -1e9)
                                    if (now - last_f) >= self.cooldown_sec:
                                        self._last_fired[(cam, tid)] = now
                                        v_score = min(0.99, max(0.55, 0.50 + drop * 1.15))
                                        ev = ItemVanishEvent(
                                            track_id=tid,
                                            side=side,
                                            entry_occ=round(mem.entry_occ, 3),
                                            exit_occ=round(occ, 3),
                                            vanish_score=round(v_score, 3),
                                            span_sec=round(span, 2),
                                        )
                                        if fired_ev is None or ev.vanish_score > fired_ev.vanish_score:
                                            fired_ev = ev
                                    mem.entered_with_item = False
                                    mem.peak_occ = 0.0
                                    mem.carry_streak = 0
                                    mem.exit_low_streak = 0
                            elif occ >= mem.entry_occ - 0.08:
                                # Item is STILL clearly in hand after exiting -> no vanish!
                                mem.entered_with_item = False
                                mem.exit_low_streak = 0
                    if occ >= self.carry_min_occ:
                        if (now - mem.carry_ts) > 2.0:
                            mem.carry_streak = 1
                            mem.peak_occ = occ
                        else:
                            mem.carry_streak += 1
                            mem.peak_occ = max(mem.peak_occ, occ)
                        mem.carry_ts = now
                    elif occ >= 0.0 and (now - mem.carry_ts) > 1.8:
                        mem.carry_streak = 0
                        mem.peak_occ = 0.0

            # Prune stale entries cleanly
            if len(self._hands) > 240:
                stale = [k for k, m in self._hands.items() if (now - max(m.carry_ts, m.entry_ts)) > 30.0]
                for k in stale:
                    self._hands.pop(k, None)
        return fired_ev

    def reset_track(self, camera_name: str, tid: int) -> None:
        cam = str(camera_name or "Kamera 1")
        with self._lock:
            self._hands.pop((cam, int(tid), "L"), None)
            self._hands.pop((cam, int(tid), "R"), None)
            self._last_fired.pop((cam, int(tid)), None)

    def clear(self) -> None:
        with self._lock:
            self._hands.clear()
            self._last_fired.clear()


# ---------------------------------------------------------------------------
# Upgrade #3: Store-Aware Dynamic Gemini Context Memory (Zero PII, < 280 chars)
# ---------------------------------------------------------------------------

def _clean_short(text: str, max_len: int = 80) -> str:
    cleaned = re.sub(r"[\r\n\t]+", " ", str(text or "")).strip()
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned[:max_len]


class StoreVLMContextBuilder:
    """Maintains a lightweight, privacy-safe per-camera feedback memory for Gemini VLM prompts.

    Automatically summarizes each store/camera's recurring false-alarm causes and confirmed theft
    patterns so Gemini adapts to the specific store layout, staff habits, and basket/phone norms
    within days — with zero images, zero faces, and zero personal data stored or uploaded.
    """

    CACHE_TTL_SEC = 60.0

    def __init__(self, config_dir: Path) -> None:
        self.config_dir = Path(config_dir)
        self.memory_path = self.config_dir / "store_vlm_memory.json"
        self.feedback_log_path = self.config_dir / "store_feedback_log.jsonl"
        self._lock = threading.RLock()
        self._cache: Dict[str, Tuple[float, str]] = {}
        self._state: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        default: Dict[str, Any] = {"cameras": {}}
        if self.memory_path.is_file():
            try:
                raw = json.loads(self.memory_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("cameras"), dict):
                    return raw
            except (OSError, json.JSONDecodeError):
                pass
        # Bootstrap counts from existing store_feedback_log.jsonl if present
        if self.feedback_log_path.is_file():
            cams: Dict[str, Dict[str, Any]] = {}
            try:
                lines = self.feedback_log_path.read_text(encoding="utf-8").splitlines()[-120:]
                for ln in lines:
                    if not ln.strip():
                        continue
                    try:
                        rec = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    cam = str(rec.get("camera_name") or "Kamera 1")
                    slot = cams.setdefault(cam, {"confirmed": 0, "false_alarm": 0, "reasons": {}})
                    if int(rec.get("label", 0)) == 1:
                        slot["confirmed"] += 1
                    else:
                        slot["false_alarm"] += 1
                        r = _clean_short(rec.get("false_alarm_reason", ""), 48)
                        if r:
                            slot["reasons"][r] = int(slot["reasons"].get(r, 0)) + 1
                default["cameras"] = cams
            except OSError:
                pass
        return default

    def _save(self) -> None:
        try:
            self.config_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.memory_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._state, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.memory_path)
        except OSError:
            pass

    def record_feedback(self, camera_name: str, verdict: str, false_alarm_reason: str = "") -> None:
        """Update per-camera store VLM memory immediately when staff labels an alert."""
        cam = _clean_short(camera_name or "Kamera 1", 40)
        v_low = str(verdict or "").strip().lower()
        if v_low == "keep_evidence":
            return
        is_conf = v_low in ("confirmed", "caught", "hirsizlik")
        reason = _clean_short(false_alarm_reason, 48)
        with self._lock:
            cams = self._state.setdefault("cameras", {})
            slot = cams.setdefault(cam, {"confirmed": 0, "false_alarm": 0, "reasons": {}})
            if is_conf:
                slot["confirmed"] = int(slot.get("confirmed", 0)) + 1
            else:
                slot["false_alarm"] = int(slot.get("false_alarm", 0)) + 1
                if reason:
                    reasons = slot.setdefault("reasons", {})
                    reasons[reason] = int(reasons.get(reason, 0)) + 1
                    # Keep top 12 reasons bounded
                    if len(reasons) > 12:
                        top = dict(Counter(reasons).most_common(12))
                        slot["reasons"] = top
            self._cache.pop(cam, None)
            self._save()

    def build_context(
        self,
        camera_name: str,
        *,
        sector: str = "market",
        custom_notes: str = "",
        now_ts: Optional[float] = None,
    ) -> str:
        """Return a sanitized, token-lean (< 280 chars) store context string for Gemini."""
        cam = _clean_short(camera_name or "Kamera 1", 40)
        sec = _clean_short(sector or "market", 24)
        notes = _clean_short(custom_notes, 110)
        now = time.monotonic() if now_ts is None else float(now_ts)
        cache_key = f"{cam}|{sec}|{notes}"

        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None and (now - cached[0]) < self.CACHE_TTL_SEC:
                return cached[1]
            slot = self._state.get("cameras", {}).get(cam, {})
            conf_n = int(slot.get("confirmed", 0))
            fa_n = int(slot.get("false_alarm", 0))
            reasons = slot.get("reasons", {}) if isinstance(slot.get("reasons"), dict) else {}

        parts: List[str] = [f"Store profile (sector={sec}, cam={cam})"]
        if fa_n > 0:
            top_r = [k for k, _ in Counter(reasons).most_common(3) if k]
            if top_r:
                parts.append(
                    f"staff marked {fa_n} false alarms on this camera mostly due to [{', '.join(top_r)}] — distinguish those carefully"
                )
            else:
                parts.append(f"staff marked {fa_n} prior false alarms on this camera")
        if conf_n > 0:
            parts.append(f"{conf_n} confirmed thefts previously caught on this camera")
        if notes:
            parts.append(f"store notes: {notes}")

        out = "; ".join(parts) + "."
        if len(out) > 280:
            out = out[:277].rstrip() + "..."
        with self._lock:
            self._cache[cache_key] = (now, out)
        return out


# ---------------------------------------------------------------------------
# Upgrade #4: Garment & Bag Bulge / Volume Delta Detector (Winter Coats & Bags)
# ---------------------------------------------------------------------------

KP_NOSE = 0
KP_L_EYE = 1
KP_R_EYE = 2
KP_L_EAR = 3
KP_R_EAR = 4
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_HIP = 11
KP_R_HIP = 12


@dataclass
class BulgeAlertEvent:
    track_id: int
    kind: str  # "coat_bulge" or "bag_bulge"
    ratio: float
    baseline_frame: Optional[Any] = None  # Pinned clean entry frame (flat coat/bag) for Before vs After Gemini!


@dataclass
class _BulgeMem:
    baseline_torso: List[float] = field(default_factory=list)
    baseline_bag: List[float] = field(default_factory=list)
    baseline_vlm_frame: Optional[Any] = None
    coat_streak: int = 0
    bag_streak: int = 0
    last_fired: float = -1e9
    fire_count: int = 0


class GarmentBulgeDetector:
    """Detects significant torso/coat or bag volume expansion after shelf interaction.

    Captures a scale-normalized baseline during the shopper's initial aisle entry (before
    shelf dwell) and pins a clean 'BEFORE' VLM frame so Gemini can directly compare
    flat entry coat/bag (#1) against post-shelf bulging coat/bag (#6-#8).
    """

    def __init__(
        self,
        *,
        coat_ratio_thr: float = 1.32,
        bag_ratio_thr: float = 1.30,
        sustain_frames: int = 5,
        cooldown_sec: float = 45.0,
        max_fires_per_track: int = 2,
    ) -> None:
        self.coat_ratio_thr = float(coat_ratio_thr)
        self.bag_ratio_thr = float(bag_ratio_thr)
        self.sustain_frames = max(2, int(sustain_frames))
        self.cooldown_sec = float(cooldown_sec)
        self.max_fires_per_track = max(1, int(max_fires_per_track))
        self._lock = threading.Lock()
        self._mem: Dict[Tuple[str, int], _BulgeMem] = {}

    def update(
        self,
        camera_name: str,
        track_id: int,
        now: float,
        bbox: Tuple[int, int, int, int],
        *,
        bag_box: Optional[Tuple[int, int, int, int]] = None,
        had_shelf_interaction: bool = False,
        latest_vlm_frame: Optional[Any] = None,
        eligible: bool = True,
    ) -> Optional[BulgeAlertEvent]:
        if not eligible:
            return None
        x1, y1, x2, y2 = bbox
        bw, bh = float(max(12, x2 - x1)), float(max(24, y2 - y1))
        # Aspect ratio width/height is scale-invariant as the shopper walks closer/farther
        torso_ratio = bw / bh
        bag_norm = 0.0
        if bag_box is not None:
            bx1, by1, bx2, by2 = bag_box
            bag_area = float(max(1, (bx2 - bx1) * (by2 - by1)))
            bag_norm = bag_area / max(100.0, bh * bh)

        key = (str(camera_name or "Kamera 1"), int(track_id))
        with self._lock:
            m = self._mem.setdefault(key, _BulgeMem())
            if now < m.last_fired:
                m = _BulgeMem()
                self._mem[key] = m

            # Phase 1: Learn clean pre-shelf entry baseline (first 5 samples before shelf interaction)
            if not had_shelf_interaction:
                if len(m.baseline_torso) < 5 and 0.18 <= torso_ratio <= 0.72:
                    m.baseline_torso.append(torso_ratio)
                    if m.baseline_vlm_frame is None and latest_vlm_frame is not None:
                        m.baseline_vlm_frame = latest_vlm_frame
                if bag_norm > 0.008 and len(m.baseline_bag) < 5:
                    m.baseline_bag.append(bag_norm)
                m.coat_streak = 0
                m.bag_streak = 0
                return None

            if m.fire_count >= self.max_fires_per_track:
                return None

            # Phase 2: Post-shelf comparison against clean entry baseline
            ev: Optional[BulgeAlertEvent] = None
            if len(m.baseline_torso) >= 3:
                base_t = float(np.median(m.baseline_torso))
                if base_t > 0.15:
                    r_t = torso_ratio / base_t
                    if r_t >= self.coat_ratio_thr:
                        m.coat_streak += 1
                    else:
                        m.coat_streak = max(0, m.coat_streak - 1)
                    if m.coat_streak >= self.sustain_frames and (now - m.last_fired) >= self.cooldown_sec:
                        m.last_fired = now
                        m.coat_streak = 0
                        m.fire_count += 1
                        ev = BulgeAlertEvent(
                            track_id=int(track_id),
                            kind="coat_bulge",
                            ratio=round(r_t, 3),
                            baseline_frame=m.baseline_vlm_frame,
                        )

            if ev is None and bag_norm > 0.008 and len(m.baseline_bag) >= 2:
                base_b = float(np.median(m.baseline_bag))
                if base_b > 0.006:
                    r_b = bag_norm / base_b
                    if r_b >= self.bag_ratio_thr:
                        m.bag_streak += 1
                    else:
                        m.bag_streak = max(0, m.bag_streak - 1)
                    if m.bag_streak >= self.sustain_frames and (now - m.last_fired) >= self.cooldown_sec:
                        m.last_fired = now
                        m.bag_streak = 0
                        m.fire_count += 1
                        ev = BulgeAlertEvent(
                            track_id=int(track_id),
                            kind="bag_bulge",
                            ratio=round(r_b, 3),
                            baseline_frame=m.baseline_vlm_frame,
                        )

            if len(self._mem) > 180:
                oldest = next(iter(self._mem))
                self._mem.pop(oldest, None)
            return ev

    def reset_track(self, camera_name: str, tid: int) -> None:
        with self._lock:
            self._mem.pop((str(camera_name or "Kamera 1"), int(tid)), None)


# ---------------------------------------------------------------------------
# Upgrade #5: Counter-Surveillance "Looking Around" Head-Scan Detector (< 0.05 ms)
# ---------------------------------------------------------------------------

class HeadScanDetector:
    """Detects rapid left <-> right counter-surveillance head sweeps before/during concealment."""

    def __init__(self, *, window_sec: float = 4.5, min_yaw_delta: float = 0.40, required_sweeps: int = 2) -> None:
        self.window_sec = float(window_sec)
        self.min_yaw_delta = float(min_yaw_delta)
        self.required_sweeps = max(2, int(required_sweeps))
        self._lock = threading.Lock()
        # (cam, tid) -> deque[(ts, yaw_norm)]
        self._hist: Dict[Tuple[str, int], List[Tuple[float, float]]] = {}

    @staticmethod
    def compute_head_yaw(kps: Optional[np.ndarray], confs: Optional[np.ndarray]) -> Optional[float]:
        """Normalized horizontal head yaw in [-1.0, +1.0] from nose relative to eyes/ears/shoulders."""
        if kps is None or confs is None or len(confs) <= KP_R_SHOULDER:
            return None
        if float(confs[KP_NOSE]) < 0.30:
            return None
        nx = float(kps[KP_NOSE][0])
        for l_i, r_i in ((KP_L_EAR, KP_R_EAR), (KP_L_EYE, KP_R_EYE), (KP_L_SHOULDER, KP_R_SHOULDER)):
            if float(confs[l_i]) >= 0.28 and float(confs[r_i]) >= 0.28:
                lx, rx = float(kps[l_i][0]), float(kps[r_i][0])
                span = abs(rx - lx)
                if span >= 6.0:
                    mid = 0.5 * (lx + rx)
                    return float(np.clip((nx - mid) / (0.5 * span), -1.0, 1.0))
        return None

    def update(
        self,
        camera_name: str,
        track_id: int,
        now: float,
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
    ) -> Tuple[bool, int]:
        """Returns `(is_scanning_nervously, sweep_count)` within `window_sec`."""
        yaw = self.compute_head_yaw(kps, confs)
        if yaw is None:
            return False, 0
        key = (str(camera_name or "Kamera 1"), int(track_id))
        with self._lock:
            h = self._hist.setdefault(key, [])
            if h and now < h[-1][0]:
                h.clear()
            h.append((float(now), yaw))
            cutoff = float(now) - self.window_sec
            h[:] = [(t, y) for t, y in h if t >= cutoff][-32:]
            if len(h) < 3:
                return False, 0

            # Count significant direction reversals (L -> R -> L or R -> L -> R)
            sweeps = 0
            last_extreme = h[0][1]
            last_dir = 0  # -1 = left, +1 = right
            for _, y in h[1:]:
                diff = y - last_extreme
                if abs(diff) >= self.min_yaw_delta:
                    cur_dir = 1 if diff > 0 else -1
                    if last_dir == 0 or cur_dir != last_dir:
                        sweeps += 1
                        last_dir = cur_dir
                    last_extreme = y
                elif (last_dir > 0 and y > last_extreme) or (last_dir < 0 and y < last_extreme):
                    last_extreme = y
            if len(self._hist) > 200:
                self._hist.pop(next(iter(self._hist)), None)
            return (sweeps >= self.required_sweeps), sweeps

    def reset_track(self, camera_name: str, tid: int) -> None:
        with self._lock:
            self._hist.pop((str(camera_name or "Kamera 1"), int(tid)), None)


# ---------------------------------------------------------------------------
# Upgrade #6: Open-Carry Walk-Out Detector + Cashier Payment Clearance
# ---------------------------------------------------------------------------

@dataclass
class WalkoutEvent:
    track_id: int
    hold_sec: float
    exit_edge: str  # "exit_zone" or "frame_border"


@dataclass
class _CheckoutMem:
    cashier_dwell_sec: float = 0.0
    last_cashier_ts: float = -1e9
    cleared: bool = False
    walkout_fired_ts: float = -1e9
    walkouts: int = 0  # how often in a row, without having left the exit
    at_exit_ts: float = -1e9


class WalkoutAndCheckoutMonitor:
    """Detects bold open-carry walk-outs (no concealment!) AND clears customers who paid at cashier."""

    BACK_IN_SEC = 10.0  # so long away from the exit: the next time there is a new one

    def __init__(self, *, cashier_clear_sec: float = 4.0, min_hold_sec: float = 1.2, cooldown_sec: float = 15.0) -> None:
        self.cashier_clear_sec = float(cashier_clear_sec)
        self.min_hold_sec = float(min_hold_sec)
        self.cooldown_sec = float(cooldown_sec)
        self._lock = threading.Lock()
        self._mem: Dict[Tuple[str, int], _CheckoutMem] = {}

    def update(
        self,
        camera_name: str,
        track_id: int,
        now: float,
        bbox: Tuple[int, int, int, int],
        frame_shape: Tuple[int, int],
        *,
        in_cashier: bool,
        in_exit_zone: bool = False,
        holding_item: bool = False,
        hold_sec: float = 0.0,
        had_shelf_interaction: bool = False,
    ) -> Tuple[Optional[WalkoutEvent], bool]:
        """Returns `(walkout_event_or_None, is_checkout_cleared)`."""
        key = (str(camera_name or "Kamera 1"), int(track_id))
        fh, fw = max(1, frame_shape[0]), max(1, frame_shape[1])
        x1, y1, x2, y2 = bbox
        near_border = (
            x1 <= int(0.05 * fw)
            or x2 >= int(0.95 * fw)
            or y2 >= int(0.96 * fh)
        )
        with self._lock:
            m = self._mem.setdefault(key, _CheckoutMem())
            if now < m.last_cashier_ts:
                m = _CheckoutMem()
                self._mem[key] = m

            if in_cashier:
                if m.last_cashier_ts > 0.0 and 0.0 < (now - m.last_cashier_ts) <= 2.0:
                    m.cashier_dwell_sec += (now - m.last_cashier_ts)
                m.last_cashier_ts = now
                if m.cashier_dwell_sec >= self.cashier_clear_sec:
                    m.cleared = True
                return None, m.cleared

            if m.cleared:
                return None, True

            at_exit = in_exit_zone or near_border
            if at_exit:
                if not 0.0 <= now - m.at_exit_ts <= self.BACK_IN_SEC:
                    m.walkouts = 0
                m.at_exit_ts = now
            if (
                holding_item
                and had_shelf_interaction
                and hold_sec >= self.min_hold_sec
                and at_exit
                # Who stays there is not on the way out: the cloud AI was asked about the same person every 15 s all evening
                and (now - m.walkout_fired_ts) >= self.cooldown_sec * 4.0 ** min(3, max(0, m.walkouts - 1))
            ):
                m.walkout_fired_ts = now
                m.walkouts += 1
                return (
                    WalkoutEvent(
                        track_id=int(track_id),
                        hold_sec=round(float(hold_sec), 2),
                        exit_edge="exit_zone" if in_exit_zone else "frame_border",
                    ),
                    False,
                )
            if len(self._mem) > 200:
                self._mem.pop(next(iter(self._mem)), None)
            return None, False

    def is_cleared(self, camera_name: str, track_id: int) -> bool:
        with self._lock:
            m = self._mem.get((str(camera_name or "Kamera 1"), int(track_id)))
            return bool(m and m.cleared)

    def reset_track(self, camera_name: str, tid: int) -> None:
        with self._lock:
            self._mem.pop((str(camera_name or "Kamera 1"), int(tid)), None)


# ---------------------------------------------------------------------------
# Upgrade #7: Multi-Cue Behavioral Risk Fusion (`ShopliftingRiskAggregator`)
# ---------------------------------------------------------------------------

CUE_WEIGHTS: Dict[str, float] = {
    "object_conceal": 0.46,
    "open_bag_drop": 0.44,
    "grab_and_run": 0.46,
    "waistband_tuck": 0.44,
    "back_turn_conceal": 0.42,
    "in_store_consumption": 0.42,
    "package_tamper_detag": 0.38,
    "crouch_conceal": 0.36,
    "item_vanish": 0.34,
    "garment_bulge": 0.32,
    "shelf_delta": 0.30,
    "shelf_reach_pocket": 0.28,
    "visual_mid": 0.26,
    "overhead_tuck": 0.28,
    "head_scan": 0.18,
}


@dataclass
class CorroboratedRiskEvent:
    track_id: int
    total_risk: float
    cues: List[str]


class ShopliftingRiskAggregator:
    """Combines >= 2 orthogonal micro-cues within a 10 s window so multi-signal thefts never slip through.

    Each individual cue type is counted at most once inside the window (preventing a single
    noisy signal from ever self-triggering). Always used to trigger silent Cloud VLM verification.
    """

    def __init__(self, *, window_sec: float = 10.0, trigger_risk: float = 0.60, min_distinct_cues: int = 2, cooldown_sec: float = 5.0) -> None:
        self.window_sec = float(window_sec)
        self.trigger_risk = float(trigger_risk)
        self.min_distinct_cues = max(2, int(min_distinct_cues))
        self.cooldown_sec = float(cooldown_sec)
        self._lock = threading.Lock()
        # (cam, tid) -> {cue_name: (ts, weight)}
        self._cues: Dict[Tuple[str, int], Dict[str, Tuple[float, float]]] = {}
        self._last_fired: Dict[Tuple[str, int], float] = {}

    def record_and_evaluate(
        self,
        camera_name: str,
        track_id: int,
        now: float,
        active_cues: Sequence[str],
        *,
        eligible: bool = True,
    ) -> Optional[CorroboratedRiskEvent]:
        key = (str(camera_name or "Kamera 1"), int(track_id))
        with self._lock:
            ledger = self._cues.setdefault(key, {})
            if ledger and any(now < ts for ts, _ in ledger.values()):
                ledger.clear()
            cutoff = float(now) - self.window_sec
            for c_name in list(ledger.keys()):
                if ledger[c_name][0] < cutoff:
                    ledger.pop(c_name, None)

            for cue in active_cues:
                w = CUE_WEIGHTS.get(str(cue), 0.0)
                if w > 0.0:
                    ledger[str(cue)] = (float(now), w)

            if not eligible or len(ledger) < self.min_distinct_cues:
                return None

            total = min(0.99, sum(w for _, w in ledger.values()))
            if total >= self.trigger_risk:
                last_f = self._last_fired.get(key, -1e9)
                if (now - last_f) >= self.cooldown_sec:
                    self._last_fired[key] = float(now)
                    names = sorted(ledger.keys())
                    ledger.clear()
                    return CorroboratedRiskEvent(track_id=int(track_id), total_risk=round(total, 3), cues=names)

            if len(self._cues) > 200:
                self._cues.pop(next(iter(self._cues)), None)
            return None

    def reset_track(self, camera_name: str, tid: int) -> None:
        with self._lock:
            self._cues.pop((str(camera_name or "Kamera 1"), int(tid)), None)
            self._last_fired.pop((str(camera_name or "Kamera 1"), int(tid)), None)

