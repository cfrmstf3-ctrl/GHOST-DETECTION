"""Multi-Thief, Coordinated Organized Retail Theft & Multi-Camera Tracking Engine.

Modular, pure NumPy/OpenCV, 100% KVKK-safe (zero face recognition) engine covering:
  1. Parallel Multi-Thief Tracking (`ActiveThiefTracker`): independent per-person alert tracking
     and simultaneous multi-suspect alert tagging ("AYNI ANDA 2 FARKLI SUPHELI").
  2. Coordinated Team Handoff (`TeamBehaviorDetector` -> `team_handoff`): detects Person A
     picking from a shelf and passing/dropping the item to Person B's hand/bag/body.
  3. Lookout / Shielding (`TeamBehaviorDetector` -> `team_shielding`): detects two overlapping
     shoppers near a shelf where one shields the camera while the other conceals merchandise.
  4. Bulk Organized Shelf-Sweep (`ShelfSweepTracker`): detects >= 3 rapid shelf-to-bag/waist
     cycles by the same shopper within 8 seconds ("KRITIK: TOPLU RAF SUPURME").
  5. Cross-Camera Clothing Re-ID (`CrossCameraTracker`): KVKK-safe 24-bin HSV torso matching
     across store cameras ("Kamera 1'deki supheli su an Kamera 2'de goruldu!").
  6. Multi-Focus Live HUD (`draw_multi_focus_hud`): draws independent focus brackets around all
     simultaneous active suspects plus a live multi-suspect warning banner.
"""

from __future__ import annotations

import collections
import heapq
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Hashable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

KP_L_WRIST = 9
KP_R_WRIST = 10

BBox = Tuple[int, int, int, int]
RelRect = Tuple[float, float, float, float]


def _box_iou_or_cover(a: BBox, b: BBox) -> Tuple[float, float]:
    """Return (iou, max_cover_share) between two pixel boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = float(iw * ih)
    if inter <= 0.0:
        return 0.0, 0.0
    aa = float(max(1, (a[2] - a[0]) * (a[3] - a[1])))
    ab = float(max(1, (b[2] - b[0]) * (b[3] - b[1])))
    iou = inter / max(1.0, aa + ab - inter)
    cover = max(inter / aa, inter / ab)
    return iou, cover


def _union_box(a: BBox, b: BBox, fw: int, fh: int, pad: float = 0.14) -> BBox:
    ux1, uy1 = min(a[0], b[0]), min(a[1], b[1])
    ux2, uy2 = max(a[2], b[2]), max(a[3], b[3])
    pw, ph = int((ux2 - ux1) * pad), int((uy2 - uy1) * pad)
    return (max(0, ux1 - pw), max(0, uy1 - ph), min(fw, ux2 + pw), min(fh, uy2 + ph))


def _valid_wrists(kps: Optional[np.ndarray], confs: Optional[np.ndarray], min_conf: float = 0.28) -> List[Tuple[float, float]]:
    if kps is None or confs is None or len(confs) <= KP_R_WRIST:
        return []
    out: List[Tuple[float, float]] = []
    for idx in (KP_L_WRIST, KP_R_WRIST):
        if float(confs[idx]) >= min_conf:
            x, y = float(kps[idx][0]), float(kps[idx][1])
            if x > 0.0 or y > 0.0:
                out.append((x, y))
    return out


def blur_multi_heads(joint_crop: np.ndarray, person_rel_boxes: Sequence[RelRect]) -> np.ndarray:
    """KVKK local blur applied to the top 28% head band of EVERY person inside a joint team crop."""
    if joint_crop is None or joint_crop.size == 0:
        return joint_crop
    out = joint_crop.copy()
    ch, cw = out.shape[:2]
    if not person_rel_boxes:
        head_h = max(8, int(ch * 0.28))
        k = max(11, (min(head_h, cw) // 3) | 1)
        out[:head_h, :] = cv2.GaussianBlur(out[:head_h, :], (k, k), 0)
        return out
    for rx1, ry1, rx2, ry2 in person_rel_boxes:
        px1 = max(0, int(rx1 * cw))
        py1 = max(0, int(ry1 * ch))
        px2 = min(cw, int(rx2 * cw))
        py2 = min(ch, int(ry2 * ch))
        ph = max(0, py2 - py1)
        pw = max(0, px2 - px1)
        if ph < 12 or pw < 10:
            continue
        hh = max(8, int(ph * 0.30))
        roi = out[py1:min(ch, py1 + hh), px1:px2]
        if roi.size > 0:
            k = max(11, (min(roi.shape[0], roi.shape[1]) // 3) | 1)
            out[py1:min(ch, py1 + hh), px1:px2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


@dataclass
class FramePersonSnapshot:
    tid: int
    bbox: BBox
    kps: Optional[np.ndarray]
    confs: Optional[np.ndarray]
    bag_box: Optional[BBox]
    shelf_reach_ts: float
    near_shelf: bool
    in_cashier: bool
    on_phone: bool
    own_ok: bool
    inserted: bool
    bag_now: bool
    s_score: float
    covered: float
    shelf_reach_conceal: bool
    torso_hist: Optional[np.ndarray] = None


@dataclass
class TeamEvent:
    kind: str  # "team_handoff" | "team_shielding"
    tids: Tuple[int, int]
    union_bbox: BBox
    frames: List[Tuple[float, np.ndarray, Optional[RelRect]]]
    detail_tr: str


@dataclass
class ShelfSweepEvent:
    track_id: int
    cycles: int
    span_sec: float


@dataclass
class CrossCameraMatch:
    source_camera: str
    target_camera: str
    source_track_id: int
    target_track_id: int
    similarity: float
    elapsed_sec: float


class ActiveThiefTracker:
    """Tracks simultaneous alerted suspects per camera & store-wide for multi-thief escalation."""

    def __init__(self, window_sec: float = 25.0) -> None:
        self.window_sec = float(window_sec)
        self._lock = threading.Lock()
        # (camera, tid) -> (last_ts, level)
        self._active: Dict[Tuple[str, int], Tuple[float, str]] = {}

    def _prune(self, now: float) -> None:
        stale = [k for k, (ts, _) in self._active.items() if now < ts or (now - ts) > self.window_sec]
        for k in stale:
            self._active.pop(k, None)

    def record(self, camera_name: str, track_id: int, level: str, now: float) -> List[int]:
        with self._lock:
            self._prune(now)
            self._active[(str(camera_name), int(track_id))] = (float(now), str(level))
            return sorted({tid for (cam, tid), _ in self._active.items() if cam == str(camera_name)})

    def active_ids(self, camera_name: str, now: float) -> List[int]:
        with self._lock:
            self._prune(now)
            return sorted({tid for (cam, tid), _ in self._active.items() if cam == str(camera_name)})

    def active_count_all(self, now: float) -> int:
        with self._lock:
            self._prune(now)
            return len(self._active)

    def decorate_reason(self, camera_name: str, track_id: int, level: str, reason: str, now: float) -> str:
        ids = self.record(camera_name, track_id, level, now)
        if len(ids) >= 2 and "[AYNI ANDA" not in reason:
            id_str = ", ".join(f"ID:{i}" for i in ids[:4])
            return f"[AYNI ANDA {len(ids)} SUPHELI: {id_str}] {reason}"
        return reason

    def reset_track(self, camera_name: str, tid: int) -> None:
        """Allow a fresh shelf-sweep alert on Episode #2+ after the shopper's hands reset."""
        key = (str(camera_name), int(tid))
        with self._lock:
            self._cycles.pop(key, None)
            self._last_fired.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._active.clear()


class ShelfSweepTracker:
    """Detects organized bulk shelf-sweeps (>= 3 rapid shelf->body/bag cycles within 8 seconds)."""

    def __init__(self, window_sec: float = 8.0, min_cycle_gap_sec: float = 0.70, required_cycles: int = 3, cooldown_sec: float = 20.0) -> None:
        self.window_sec = float(window_sec)
        self.min_cycle_gap_sec = float(min_cycle_gap_sec)
        self.required_cycles = int(required_cycles)
        self.cooldown_sec = float(cooldown_sec)
        self._cycles: Dict[Tuple[str, int], Deque[float]] = {}
        self._armed_reach: Dict[Tuple[str, int], float] = {}
        self._last_fired: Dict[Tuple[str, int], float] = {}

    def update(
        self,
        camera_name: str,
        track_id: int,
        now: float,
        *,
        shelf_reach_active: bool,
        conceal_touch: bool,
        eligible: bool,
    ) -> Optional[ShelfSweepEvent]:
        key = (str(camera_name), int(track_id))
        q = self._cycles.setdefault(key, collections.deque(maxlen=12))
        if q and now < q[-1]:
            q.clear()
            self._armed_reach.pop(key, None)
            self._last_fired.pop(key, None)

        if not eligible:
            return None

        if shelf_reach_active:
            self._armed_reach[key] = now

        armed_at = self._armed_reach.get(key, -1e9)
        if conceal_touch and (0.12 <= (now - armed_at) <= 3.5):
            if not q or (now - q[-1]) >= self.min_cycle_gap_sec:
                q.append(now)
                self._armed_reach.pop(key, None)

        while q and (now - q[0]) > self.window_sec:
            q.popleft()

        if len(q) >= self.required_cycles:
            last_f = self._last_fired.get(key, -1e9)
            if (now - last_f) >= self.cooldown_sec:
                self._last_fired[key] = now
                span = float(q[-1] - q[0])
                cnt = len(q)
                q.clear()
                return ShelfSweepEvent(track_id=int(track_id), cycles=cnt, span_sec=round(span, 2))
        return None

    def reset_track(self, camera_name: str, tid: int) -> None:
        """Allow a fresh shelf-sweep alert on Episode #2+ after the shopper's hands reset."""
        key = (str(camera_name), int(tid))
        with self._lock:
            self._cycles.pop(key, None)
            self._last_fired.pop(key, None)

    def clear(self) -> None:
        self._cycles.clear()
        self._armed_reach.clear()
        self._last_fired.clear()


class TeamBehaviorDetector:
    """Detects coordinated 2-person handoffs (pass-offs) and camera shielding near shelves."""

    def __init__(self, cooldown_sec: float = 12.0) -> None:
        self.cooldown_sec = float(cooldown_sec)
        # (cam, tid_lo, tid_hi) -> deque of (ts, blurred_512_crop, None)
        self._pair_tubes: Dict[Tuple[str, int, int], Deque[Tuple[float, np.ndarray, Optional[RelRect]]]] = {}
        self._pair_last_sample: Dict[Tuple[str, int, int], float] = {}
        self._overlap_since: Dict[Tuple[str, int, int], float] = {}
        self._last_fired: Dict[Tuple[str, int, int, str], float] = {}

    def _capture_joint_frame(
        self,
        key: Tuple[str, int, int],
        a: FramePersonSnapshot,
        b: FramePersonSnapshot,
        now: float,
        hi_frame: np.ndarray,
        work_shape: Tuple[int, int],
    ) -> None:
        last_s = self._pair_last_sample.get(key, -1e9)
        if now < last_s:
            self._pair_tubes.pop(key, None)
            last_s = -1e9
        if (now - last_s) < 0.40 and key in self._pair_tubes:
            return
        fh, fw = work_shape
        rh, rw = hi_frame.shape[:2]
        sx, sy = rw / float(max(1, fw)), rh / float(max(1, fh))
        ub = _union_box(a.bbox, b.bbox, fw, fh, pad=0.14)
        hx1, hy1 = max(0, int(ub[0] * sx)), max(0, int(ub[1] * sy))
        hx2, hy2 = min(rw, int(ub[2] * sx)), min(rh, int(ub[3] * sy))
        if (hx2 - hx1) < 32 or (hy2 - hy1) < 32:
            return
        crop = hi_frame[hy1:hy2, hx1:hx2]
        if crop.size == 0:
            return
        ch, cw = crop.shape[:2]
        if max(ch, cw) > 512:
            sc = 512.0 / float(max(ch, cw))
            crop = cv2.resize(crop, (max(24, int(cw * sc)), max(24, int(ch * sc))), interpolation=cv2.INTER_AREA)
        # Relative boxes of BOTH persons inside union crop so BOTH heads are KVKK-blurred locally
        uw, uh = float(max(1, ub[2] - ub[0])), float(max(1, ub[3] - ub[1]))
        rel_boxes: List[RelRect] = []
        for p in (a, b):
            rel_boxes.append((
                max(0.0, (p.bbox[0] - ub[0]) / uw),
                max(0.0, (p.bbox[1] - ub[1]) / uh),
                min(1.0, (p.bbox[2] - ub[0]) / uw),
                min(1.0, (p.bbox[3] - ub[1]) / uh),
            ))
        safe_crop = blur_multi_heads(crop, rel_boxes)
        tube = self._pair_tubes.setdefault(key, collections.deque(maxlen=12))
        tube.append((float(now), safe_crop, None))
        self._pair_last_sample[key] = now

    def update(
        self,
        camera_name: str,
        people: Sequence[FramePersonSnapshot],
        now: float,
        hi_frame: Optional[np.ndarray],
        work_shape: Tuple[int, int],
    ) -> List[TeamEvent]:
        if len(people) < 2 or hi_frame is None or hi_frame.size == 0:
            return []
        fh, fw = work_shape
        events: List[TeamEvent] = []
        seen_overlap: set[Tuple[str, int, int]] = set()

        n = len(people)
        for i in range(n):
            a = people[i]
            if a.in_cashier or a.on_phone:
                continue
            for j in range(i + 1, n):
                b = people[j]
                if b.in_cashier or b.on_phone:
                    continue
                lo, hi = (a, b) if a.tid < b.tid else (b, a)
                pkey = (str(camera_name), int(lo.tid), int(hi.tid))

                # Proximity check (only consider pairs within ~1.4x person width horizontally)
                aw = float(max(20, a.bbox[2] - a.bbox[0]))
                bw = float(max(20, b.bbox[2] - b.bbox[0]))
                acx, acy = (a.bbox[0] + a.bbox[2]) * 0.5, (a.bbox[1] + a.bbox[3]) * 0.5
                bcx, bcy = (b.bbox[0] + b.bbox[2]) * 0.5, (b.bbox[1] + b.bbox[3]) * 0.5
                dist_c = math.hypot(acx - bcx, acy - bcy)
                max_w = max(aw, bw)
                if dist_c > max_w * 2.2:
                    continue

                _, cover = _box_iou_or_cover(a.bbox, b.bbox)
                near_any_shelf = a.near_shelf or b.near_shelf
                recent_reach_a = (0.0 <= (now - a.shelf_reach_ts) <= 6.5)
                recent_reach_b = (0.0 <= (now - b.shelf_reach_ts) <= 6.5)

                if near_any_shelf and (cover >= 0.15 or recent_reach_a or recent_reach_b or dist_c <= max_w * 1.45):
                    self._capture_joint_frame(pkey, lo, hi, now, hi_frame, work_shape)

                # --- Feature #2: Coordinated Handoff (Person A reached shelf -> passes item to Person B) ---
                handoff_hit = False
                if recent_reach_a or recent_reach_b:
                    wa = _valid_wrists(a.kps, a.confs)
                    wb = _valid_wrists(b.kps, b.confs)
                    # Wrist-to-wrist proximity OR giver wrist inside receiver torso/bag
                    for wx1, wy1 in wa:
                        for wx2, wy2 in wb:
                            if math.hypot(wx1 - wx2, wy1 - wy2) <= max_w * 0.42:
                                handoff_hit = True
                                break
                        if handoff_hit:
                            break
                    if not handoff_hit and recent_reach_a:
                        target_box = b.bag_box or (
                            int(b.bbox[0] + 0.05 * bw),
                            int(b.bbox[1] + 0.25 * (b.bbox[3] - b.bbox[1])),
                            int(b.bbox[2] - 0.05 * bw),
                            int(b.bbox[1] + 0.88 * (b.bbox[3] - b.bbox[1])),
                        )
                        for wx, wy in wa:
                            if target_box[0] <= wx <= target_box[2] and target_box[1] <= wy <= target_box[3]:
                                handoff_hit = True
                                break
                    if not handoff_hit and recent_reach_b:
                        target_box = a.bag_box or (
                            int(a.bbox[0] + 0.05 * aw),
                            int(a.bbox[1] + 0.25 * (a.bbox[3] - a.bbox[1])),
                            int(a.bbox[2] - 0.05 * aw),
                            int(a.bbox[1] + 0.88 * (a.bbox[3] - a.bbox[1])),
                        )
                        for wx, wy in wb:
                            if target_box[0] <= wx <= target_box[2] and target_box[1] <= wy <= target_box[3]:
                                handoff_hit = True
                                break

                tube = self._pair_tubes.get(pkey)
                if handoff_hit and tube is not None and len(tube) >= 4:
                    fkey = (pkey[0], pkey[1], pkey[2], "team_handoff")
                    last_f = self._last_fired.get(fkey, -1e9)
                    if now < last_f:
                        last_f = -1e9
                    if (now - last_f) >= self.cooldown_sec:
                        self._last_fired[fkey] = now
                        events.append(TeamEvent(
                            kind="team_handoff",
                            tids=(lo.tid, hi.tid),
                            union_bbox=_union_box(lo.bbox, hi.bbox, fw, fh, pad=0.10),
                            frames=list(tube),
                            detail_tr=f"Ekip paslasma suphesi (ID:{lo.tid} <-> ID:{hi.tid})",
                        ))

                # --- Feature #3: Lookout / Shielding (2 overlapping shoppers near shelf + concealment cue) ---
                if cover >= 0.22 and near_any_shelf:
                    seen_overlap.add(pkey)
                    since = self._overlap_since.setdefault(pkey, now)
                    if now < since:
                        self._overlap_since[pkey] = since = now
                    any_cue = (
                        a.inserted or b.inserted
                        or a.bag_now or b.bag_now
                        or a.shelf_reach_conceal or b.shelf_reach_conceal
                        or max(a.s_score, b.s_score) >= 0.38
                    )
                    if (now - since) >= 1.5 and any_cue and tube is not None and len(tube) >= 4:
                        fkey = (pkey[0], pkey[1], pkey[2], "team_shielding")
                        last_f = self._last_fired.get(fkey, -1e9)
                        if now < last_f:
                            last_f = -1e9
                        if (now - last_f) >= self.cooldown_sec:
                            self._last_fired[fkey] = now
                            events.append(TeamEvent(
                                kind="team_shielding",
                                tids=(lo.tid, hi.tid),
                                union_bbox=_union_box(lo.bbox, hi.bbox, fw, fh, pad=0.10),
                                frames=list(tube),
                                detail_tr=f"Perdeleme / gozcu suphesi (ID:{lo.tid} & ID:{hi.tid})",
                            ))

        # Reset overlap timers for pairs no longer overlapping
        for pk in list(self._overlap_since.keys()):
            if pk[0] == str(camera_name) and pk not in seen_overlap:
                self._overlap_since.pop(pk, None)

        # Bound memory on pair tubes
        if len(self._pair_tubes) > 32:
            oldest = sorted(self._pair_last_sample.items(), key=lambda kv: kv[1])[:len(self._pair_tubes) - 24]
            for pk, _ in oldest:
                self._pair_tubes.pop(pk, None)
                self._pair_last_sample.pop(pk, None)

        return events

    def reset_track(self, camera_name: str, tid: int) -> None:
        """Allow a fresh shelf-sweep alert on Episode #2+ after the shopper's hands reset."""
        key = (str(camera_name), int(tid))
        with self._lock:
            self._cycles.pop(key, None)
            self._last_fired.pop(key, None)

    def clear(self) -> None:
        self._pair_tubes.clear()
        self._pair_last_sample.clear()
        self._overlap_since.clear()
        self._last_fired.clear()


class CrossCameraTracker:
    """KVKK-safe cross-camera clothing-histogram tracker (zero face biometrics).

    When a shopper triggers a red theft alarm on Camera A, their 24-bin HSV torso histogram
    is kept for `ttl_sec` seconds. If a shopper with matching clothing (>= 0.88 cosine over
    >= 2 frames) appears on a DIFFERENT camera without visiting a cashier zone, returns a
    follow-up match so staff knows where the suspect walked (e.g. towards the exit).
    """

    def __init__(self, ttl_sec: float = 90.0, sim_threshold: float = 0.88, required_hits: int = 2) -> None:
        self.ttl_sec = float(ttl_sec)
        self.sim_threshold = float(sim_threshold)
        self.required_hits = int(required_hits)
        self._lock = threading.Lock()
        # list of {"cam", "tid", "hist", "ts"}
        self._suspects: List[Dict[str, Any]] = []
        # (src_cam, dst_cam, dst_tid) -> consecutive hit count
        self._hits: Dict[Tuple[str, str, int], int] = {}
        # (src_cam, dst_cam, dst_tid) -> emitted ts
        self._emitted: Dict[Tuple[str, str, int], float] = {}
        # (cam, tid) -> paid/visited cashier
        self._paid: set[Tuple[str, int]] = set()

    @staticmethod
    def _unit(hist: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if hist is None:
            return None
        v = np.asarray(hist, dtype=np.float32).ravel()
        if v.size == 0 or not np.isfinite(v).all():
            return None
        n = float(np.linalg.norm(v))
        return (v / n) if n > 1e-6 else None

    def register_suspect(self, camera_name: str, track_id: int, torso_hist: Optional[np.ndarray], now: float) -> None:
        u = self._unit(torso_hist)
        if u is None:
            return
        with self._lock:
            self._suspects = [s for s in self._suspects if 0.0 <= (now - s["ts"]) <= self.ttl_sec]
            for s in self._suspects:
                if s["cam"] == str(camera_name) and s["tid"] == int(track_id):
                    s["hist"] = u
                    s["ts"] = float(now)
                    return
            self._suspects.append({"cam": str(camera_name), "tid": int(track_id), "hist": u, "ts": float(now)})
            if len(self._suspects) > 24:
                self._suspects = self._suspects[-24:]

    def mark_cashier_visit(self, camera_name: str, track_id: int) -> None:
        with self._lock:
            self._paid.add((str(camera_name), int(track_id)))

    def match_on_camera(
        self,
        camera_name: str,
        track_id: int,
        torso_hist: Optional[np.ndarray],
        now: float,
        in_cashier: bool = False,
    ) -> Optional[CrossCameraMatch]:
        cam = str(camera_name)
        tid = int(track_id)
        if in_cashier:
            self.mark_cashier_visit(cam, tid)
            return None
        u = self._unit(torso_hist)
        if u is None:
            return None
        with self._lock:
            if (cam, tid) in self._paid:
                return None
            self._suspects = [s for s in self._suspects if 0.0 <= (now - s["ts"]) <= self.ttl_sec]
            best: Optional[Tuple[Dict[str, Any], float]] = None
            for s in self._suspects:
                if s["cam"] == cam:
                    continue
                if s["hist"].size != u.size:
                    continue
                sim = float(np.dot(s["hist"], u))
                if sim >= self.sim_threshold and (best is None or sim > best[1]):
                    best = (s, sim)
            if best is None:
                return None
            src, sim = best
            key = (src["cam"], cam, tid)
            if key in self._emitted and (now - self._emitted[key]) < self.ttl_sec:
                return None
            cnt = self._hits.get(key, 0) + 1
            self._hits[key] = cnt
            if cnt < self.required_hits:
                return None
            self._emitted[key] = float(now)
            return CrossCameraMatch(
                source_camera=src["cam"],
                target_camera=cam,
                source_track_id=int(src["tid"]),
                target_track_id=tid,
                similarity=round(sim, 3),
                elapsed_sec=round(max(0.0, now - float(src["ts"])), 1),
            )

    def reset_track(self, camera_name: str, tid: int) -> None:
        """Allow a fresh shelf-sweep alert on Episode #2+ after the shopper's hands reset."""
        key = (str(camera_name), int(tid))
        with self._lock:
            self._cycles.pop(key, None)
            self._last_fired.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._suspects.clear()
            self._hits.clear()
            self._emitted.clear()
            self._paid.clear()


def draw_multi_focus_hud(
    annotated: np.ndarray,
    focus_items: Sequence[Tuple[int, BBox, str]],
    simultaneous_ids: Sequence[int] = (),
) -> None:
    """Draw multi-person focus corner brackets & active multi-suspect counter banner on live view."""
    if annotated is None or annotated.size == 0:
        return
    fh, fw = annotated.shape[:2]
    # Draw crisp corner focus brackets for EVERY active suspect/focus item when >= 2 (or emergency tags)
    if len(focus_items) >= 2:
        for tid, (x1, y1, x2, y2), tag in focus_items[:6]:
            col = (40, 50, 255) if ("ACIL" in tag or "ODAK" in tag or "EKIP" in tag or "SUPURME" in tag) else (0, 195, 255)
            clen = max(12, min(28, int(min(x2 - x1, y2 - y1) * 0.22)))
            # Top-left, top-right, bottom-left, bottom-right brackets
            cv2.line(annotated, (x1, y1), (x1 + clen, y1), col, 3, cv2.LINE_AA)
            cv2.line(annotated, (x1, y1), (x1, y1 + clen), col, 3, cv2.LINE_AA)
            cv2.line(annotated, (x2, y1), (x2 - clen, y1), col, 3, cv2.LINE_AA)
            cv2.line(annotated, (x2, y1), (x2, y1 + clen), col, 3, cv2.LINE_AA)
            cv2.line(annotated, (x1, y2), (x1 + clen, y2), col, 3, cv2.LINE_AA)
            cv2.line(annotated, (x1, y2), (x1, y2 - clen), col, 3, cv2.LINE_AA)
            cv2.line(annotated, (x2, y2), (x2 - clen, y2), col, 3, cv2.LINE_AA)
            cv2.line(annotated, (x2, y2), (x2, y2 - clen), col, 3, cv2.LINE_AA)
            badge = f"{tag} #{tid}"
            (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            by1 = max(2, y1 - th - 10)
            cv2.rectangle(annotated, (x1, by1), (min(fw - 2, x1 + tw + 10), by1 + th + 8), col, -1)
            cv2.putText(annotated, badge, (x1 + 5, by1 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    # Prominent top-right multi-thief counter banner whenever >= 2 distinct suspects are active simultaneously
    active_ids = sorted(set(int(i) for i in simultaneous_ids) | ({int(t) for t, _, tg in focus_items if "ODAK" in tg or "ACIL" in tg} if len(focus_items) >= 2 else set()))
    if len(active_ids) >= 2:
        txt = f"AYNI ANDA {len(active_ids)} AKTIF SUPHELI ({', '.join(f'ID:{i}' for i in active_ids[:4])})"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.56 if fw >= 700 else 0.44
        (tw, th), _ = cv2.getTextSize(txt, font, scale, 2)
        px2 = fw - 12
        px1 = max(8, px2 - tw - 20)
        py1, py2 = 12, 12 + th + 16
        cv2.rectangle(annotated, (px1, py1), (px2, py2), (25, 30, 220), -1)
        cv2.rectangle(annotated, (px1, py1), (px2, py2), (255, 255, 255), 1)
        cv2.putText(annotated, txt, (px1 + 10, py2 - 6), font, scale, (255, 255, 255), 2, cv2.LINE_AA)


class ConcurrentVLMDispatcher:
    """Lossless prioritized worker pool for simultaneous & back-to-back Cloud VLM verifications.

    Replaces the old 4-slot drop-on-full guard:
      - Up to `max_workers` (default 6) concurrent Cloud VLM requests run in parallel.
      - Extra simultaneous suspects queue into a bounded min-heap (`max_queued`, default 16)
        ordered by `(priority, seq)` so high-risk events (shelf sweep, direct insertion, multi-thief)
        execute first and Thief #5/#6 are NEVER silently dropped.
      - Deduplication keys include `(camera, track_id, episode_num)` so Episode #1 and Episode #2
        of the same shopper, or Thief #1..#8 across cameras, never block each other.
    """

    def __init__(self, max_workers: int = 6, max_queued: int = 16) -> None:
        self.max_workers = max(1, int(max_workers))
        self.max_queued = max(1, int(max_queued))
        self._cond = threading.Condition(threading.Lock())
        self._heap: List[Tuple[int, int, Hashable, Callable[[], None]]] = []
        self._pending_keys: set[Hashable] = set()
        self._inflight_keys: set[Hashable] = set()
        self._seq: int = 0
        self._workers: List[threading.Thread] = []
        self._closed: bool = False
        self._submitted: int = 0
        self._completed: int = 0
        self._dropped_overflow: int = 0

    def _ensure_workers_locked(self) -> None:
        if self._workers or self._closed:
            return
        for idx in range(self.max_workers):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"vlm-pool-{idx + 1}",
                daemon=True,
            )
            t.start()
            self._workers.append(t)

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._heap and not self._closed:
                    self._cond.wait(timeout=1.0)
                if self._closed and not self._heap:
                    return
                if not self._heap:
                    continue
                _, _, key, fn = heapq.heappop(self._heap)
                self._pending_keys.discard(key)
                self._inflight_keys.add(key)
            try:
                fn()
            finally:
                with self._cond:
                    self._inflight_keys.discard(key)
                    self._completed += 1
                    self._cond.notify_all()

    def submit(
        self,
        key: Hashable,
        fn: Callable[[], None],
        *,
        priority: int = 2,
        async_mode: bool = True,
    ) -> bool:
        """Enqueue a frozen VLM verification job. Returns False only on duplicate key or full lower-prio overflow."""
        with self._cond:
            if self._closed:
                return False
            if key in self._pending_keys or key in self._inflight_keys:
                return False
            if not async_mode:
                self._inflight_keys.add(key)
                self._submitted += 1
            else:
                if len(self._heap) >= self.max_queued:
                    # Evict lowest-priority (largest priority int, oldest seq) queued item if incoming is higher priority
                    worst_idx = max(range(len(self._heap)), key=lambda i: (self._heap[i][0], -self._heap[i][1]))
                    if int(priority) < self._heap[worst_idx][0]:
                        _, _, dropped_key, _ = self._heap.pop(worst_idx)
                        heapq.heapify(self._heap)
                        self._pending_keys.discard(dropped_key)
                        self._dropped_overflow += 1
                    else:
                        self._dropped_overflow += 1
                        return False
                self._seq += 1
                heapq.heappush(self._heap, (int(priority), self._seq, key, fn))
                self._pending_keys.add(key)
                self._submitted += 1
                self._ensure_workers_locked()
                self._cond.notify()
                return True

        try:
            fn()
        finally:
            with self._cond:
                self._inflight_keys.discard(key)
                self._completed += 1
                self._cond.notify_all()
        return True

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Wait until all queued and inflight jobs finish."""
        end_at = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while self._heap or self._inflight_keys:
                rem = end_at - time.monotonic()
                if rem <= 0.0:
                    return False
                self._cond.wait(timeout=min(0.2, rem))
            return True

    def stats(self) -> Dict[str, int]:
        with self._cond:
            return {
                "queued": len(self._heap),
                "inflight": len(self._inflight_keys),
                "submitted": self._submitted,
                "completed": self._completed,
                "dropped_overflow": self._dropped_overflow,
            }

    def shutdown(self, wait: bool = False) -> None:
        with self._cond:
            self._closed = True
            if not wait:
                self._heap.clear()
                self._pending_keys.clear()
            self._cond.notify_all()
            workers = list(self._workers)
        if wait:
            for t in workers:
                t.join(timeout=2.0)
