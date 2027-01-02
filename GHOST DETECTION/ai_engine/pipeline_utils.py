"""Real-time CV pipeline primitives for Ghost Detection:
  1. LatestFrameQueue: Producer-Consumer bounded queue that drops stale frames
     so live latency never accumulates even if inference is slower than camera FPS.
  2. FramePreprocessor: Reusable pre-allocated buffers for noise reduction
     (Gaussian blur), CLAHE contrast equalization, motion gating, and resolution
     standardization (minimizes per-frame allocations & CPU copies).
  3. LightweightBoxPropagator: Detect+Track box carry-over for skipped frames
     between heavy YOLO runs using smoothed linear velocity interpolation.
  4. merge_tta_boxes & nms_boxes: Class-agnostic / per-class NMS + Horizontal-Flip
     Test-Time Augmentation (TTA) box fusion for higher precision & stability.
"""

from __future__ import annotations

import collections
import os
import queue
import threading
import time
from typing import Any, Deque, Dict, Generic, List, Optional, Sequence, Tuple, TypeVar

import numpy as np

T = TypeVar("T")

_TURBO_JPEG: Any = None
_TURBO_CHECKED = False


def fast_imencode_jpeg(frame: np.ndarray, quality: int = 75) -> Optional[bytes]:
    """Encode BGR frame to JPEG using SIMD TurboJPEG when installed, else OpenCV cv2.imencode."""
    global _TURBO_JPEG, _TURBO_CHECKED
    q = max(30, min(98, int(quality)))
    if not _TURBO_CHECKED:
        _TURBO_CHECKED = True
        try:
            from turbojpeg import TurboJPEG  # type: ignore

            _TURBO_JPEG = TurboJPEG()
        except Exception:
            _TURBO_JPEG = None
    if _TURBO_JPEG is not None:
        try:
            return bytes(_TURBO_JPEG.encode(frame, quality=q))
        except Exception:
            pass
    import cv2

    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return buf.tobytes() if ok else None


class LatestFrameQueue(Generic[T]):
    """Single-slot Producer-Consumer queue that always drops old frames.

    Unlike an unbounded queue (where FPS looks fine while latency climbs to seconds),
    pushing a new frame atomically discards any unread older frame and tracks `dropped`.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._item: Optional[T] = None
        self._has_item: bool = False
        self._closed: bool = False
        self.dropped: int = 0
        self.pushed: int = 0

    def put_latest(self, item: T) -> None:
        with self._cond:
            if self._closed:
                return
            if self._has_item:
                self.dropped += 1
            self._item = item
            self._has_item = True
            self.pushed += 1
            self._cond.notify()

    def get_latest(self, timeout: float = 0.05) -> Optional[T]:
        with self._cond:
            if not self._has_item and not self._closed and timeout > 0.0:
                self._cond.wait(timeout=timeout)
            if not self._has_item:
                return None
            item = self._item
            self._item = None
            self._has_item = False
            return item

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


# Looks at one camera per second, on every computer. The rules and the video models were measured with five, and their
# memory counts looks, not seconds: at ten a second the video models know only the last 1.6 s instead of 3.2 s. That was
# twice the work for no clear gain: a little less caught in the owner's videos, a little more in the shop recordings.
LOOKS_PER_SEC = 5.0


EARLY_SEC = 0.5 / 30.0  # so much earlier a picture is taken rather than waiting for the next one


def look_due(last: float, now: float, every: float) -> bool:
    """Is it time for the next look at a camera? `last`: what `looked` gave for the one before (after an early look a little
    more than its time); `every`: in seconds."""
    return not -EARLY_SEC <= now - last < every - EARLY_SEC


def looked(last: float, now: float, every: float) -> float:
    """What to keep as the time of a look at `now`.

    Pictures come only every so often, so most looks are a little late, and the next one makes up for it. Otherwise a camera
    with 12 pictures a second was looked at four times instead of five, and one with six pictures three times."""
    return max(last + every, now - every) if now >= last - EARLY_SEC else now  # the clock may be set back


ENOUGH_LOOKS_PER_SEC = 3.0  # with fewer, a hand can be in the pocket before the next look


class SpeedWatch:
    """Can this computer keep up? Looks a second at each camera with somebody in view, over the last minute."""

    def __init__(self) -> None:
        self._rates: Deque[Tuple[float, float]] = collections.deque()

    def too_slow(self, now: float, looks_per_sec: float, cameras_with_people: int) -> bool:
        """Call it about once a second."""
        if cameras_with_people > 0:
            self._rates.append((now, looks_per_sec / cameras_with_people))
        while self._rates and not 0.0 <= now - self._rates[0][0] <= 60.0:
            self._rates.popleft()
        return len(self._rates) >= 15 and sum(r for _, r in self._rates) / len(self._rates) < ENOUGH_LOOKS_PER_SEC


class AsyncTaskWorker:
    """Consumer thread for disk I/O (JPEG/MP4/SQLite) so inference never blocks."""

    def __init__(self, maxsize: int = 64) -> None:
        self._q: "queue.Queue[Optional[Tuple[Any, tuple, dict]]]" = queue.Queue(maxsize=maxsize)
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self.dropped = 0

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, fn: Any, *args: Any, **kwargs: Any) -> bool:
        if not self._running:
            self.start()
        try:
            self._q.put_nowait((fn, args, kwargs))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def submit_first(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        """Run next, ahead of everything that is still waiting; never dropped."""
        if not self._running:
            self.start()
        with self._q.mutex:
            self._q.queue.appendleft((fn, args, kwargs))
            self._q.unfinished_tasks += 1
            self._q.not_empty.notify()

    def _loop(self) -> None:
        while self._running:
            try:
                task = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if task is None:
                break
            fn, args, kwargs = task
            try:
                fn(*args, **kwargs)
            except Exception:
                pass
            finally:
                self._q.task_done()

    def stop(self, timeout: float = 1.5) -> None:
        self._running = False
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)


def box_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    ua = max(1e-6, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    ub = max(1e-6, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1e-6, ua + ub - inter)


def nms_boxes(
    boxes: Sequence[Tuple[float, float, float, float]],
    confs: Sequence[float],
    clss: Sequence[int],
    iou_thr: float = 0.50,
    agnostic: bool = True,
) -> List[int]:
    """Greedy NMS returning kept indices (accelerated via C++17 AVX2 DLL when agnostic)."""
    if not confs:
        return []
    if agnostic:
        try:
            from native_accel import nms_boxes_fast

            return nms_boxes_fast(
                np.asarray(boxes, dtype=np.float32),
                np.asarray(confs, dtype=np.float32),
                iou_thr=iou_thr,
            )
        except Exception:
            pass
    order = sorted(range(len(confs)), key=lambda i: float(confs[i]), reverse=True)
    kept: List[int] = []
    for idx in order:
        b = boxes[idx]
        c = int(clss[idx])
        suppressed = False
        for k in kept:
            if not agnostic and int(clss[k]) != c:
                continue
            if box_iou_xyxy(b, boxes[k]) >= iou_thr:
                suppressed = True
                break
        if not suppressed:
            kept.append(idx)
    return kept


def merge_tta_boxes(
    orig_dets: Sequence[Tuple[Tuple[float, float, float, float], float, int]],
    flip_dets: Sequence[Tuple[Tuple[float, float, float, float], float, int]],
    frame_width: int,
    iou_match: float = 0.50,
    nms_iou: float = 0.50,
    unmatched_penalty: float = 0.85,
) -> List[Tuple[Tuple[float, float, float, float], float, int]]:
    """Fuse original + horizontally-flipped detections (Weighted Box Fusion TTA).

    - Un-flips mirrored box coordinates back to original frame coordinates.
    - Matched boxes across both views get confidence-weighted coordinate average
      and averaged confidence (boosting true positives & stabilizing geometry).
    - Single-view-only detections are penalized by `unmatched_penalty` (killing
      one-view flip-inconsistent false positives!).
    - Applies class-agnostic NMS at `nms_iou` so each person gets one clean box.
    """
    fw = float(max(1, frame_width))
    unflipped: List[Tuple[Tuple[float, float, float, float], float, int]] = []
    for (x1, y1, x2, y2), conf, cls in flip_dets:
        nx1 = max(0.0, fw - float(x2))
        nx2 = min(fw, fw - float(x1))
        if nx2 > nx1:
            unflipped.append(((nx1, float(y1), nx2, float(y2)), float(conf), int(cls)))

    used_flip = set()
    merged: List[Tuple[Tuple[float, float, float, float], float, int]] = []

    for ob, oconf, ocls in orig_dets:
        best_j = -1
        best_iou = iou_match
        for j, (fb, fconf, fcls) in enumerate(unflipped):
            if j in used_flip:
                continue
            ov = box_iou_xyxy(ob, fb)
            if ov >= best_iou:
                best_iou = ov
                best_j = j
        if best_j >= 0:
            used_flip.add(best_j)
            fb, fconf, fcls = unflipped[best_j]
            w_sum = max(1e-6, oconf + fconf)
            mb = (
                (ob[0] * oconf + fb[0] * fconf) / w_sum,
                (ob[1] * oconf + fb[1] * fconf) / w_sum,
                (ob[2] * oconf + fb[2] * fconf) / w_sum,
                (ob[3] * oconf + fb[3] * fconf) / w_sum,
            )
            if ocls == fcls:
                mconf = 0.5 * (oconf + fconf)
                mcls = ocls
            else:
                # Prefer higher-confidence class, mildly dampened for cross-view disagreement
                if oconf >= fconf:
                    mcls, mconf = ocls, oconf * 0.90
                else:
                    mcls, mconf = fcls, fconf * 0.90
            merged.append((mb, mconf, mcls))
        else:
            merged.append((ob, oconf * unmatched_penalty, ocls))

    for j, (fb, fconf, fcls) in enumerate(unflipped):
        if j not in used_flip:
            merged.append((fb, fconf * unmatched_penalty, fcls))

    if not merged:
        return []
    keep = nms_boxes(
        [m[0] for m in merged],
        [m[1] for m in merged],
        [m[2] for m in merged],
        iou_thr=nms_iou,
        agnostic=True,
    )
    return [merged[i] for i in keep]


class LightweightBoxPropagator:
    """Carries detections between network runs so the live view moves at camera FPS.

    The network thread calls `update()` with each analysed frame's people (box, and optionally
    the full overlay: keypoints, status, pocket box). The display thread calls `propagate()` on
    every camera frame: each person's box is extrapolated with a smoothed velocity, and the
    shown box/skeleton glide toward that target instead of snapping when the next detection
    lands. Thread-safe; < 0.2 ms CPU for a dozen people.

    With `frame` given to `propagate()`, joints follow the picture itself (sparse optical flow, ~1 ms for
    two people) instead of a guessed velocity, so the skeleton stays on the body when the network runs slowly.
    A person the network misses briefly keeps the skeleton for `hold` seconds.
    """

    FLOW_WIDTH = 320
    FLOW_HISTORY_SEC = 1.5
    FLOW_MAX_PEOPLE = 6
    MAX_HOLD_SEC = 2.0

    def __init__(self, max_extrapolate_sec: float = 0.35, hold_sec: float = 0.9, smooth_tau: float = 0.045) -> None:
        self.max_extrapolate_sec = max_extrapolate_sec
        self.hold_sec = max(hold_sec, max_extrapolate_sec)
        self.smooth_tau = smooth_tau
        self._lock = threading.Lock()
        # track_id -> {bbox, vx, vy, kp_v, label, color, confirmed, ts, overlay}
        self._tracks: Dict[int, Dict[str, Any]] = {}
        # Display-side state, only touched by propagate(): track_id -> (bbox array, kps array | None, ts)
        self._shown: Dict[int, Tuple[Any, Any, float]] = {}
        self._grays: Any = collections.deque(maxlen=48)  # (ts, small gray picture) of recent camera frames
        self._flow: Dict[int, Dict[str, Any]] = {}
        self._last_update: Dict[str, float] = {}
        self._interval = 0.0  # smoothed time between two network results

    def note_frame(self, frame: Any, now: float) -> Any:
        """Remember one camera frame for optical flow; also call it for the frame handed to the network."""
        import cv2

        if self._grays and self._grays[-1][0] == now:
            return self._grays[-1][1]
        h, w = frame.shape[:2]
        fh = max(8, int(round(h * self.FLOW_WIDTH / float(max(1, w)))))
        gray = cv2.cvtColor(cv2.resize(frame, (self.FLOW_WIDTH, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self._grays and (now < self._grays[-1][0] or self._grays[-1][1].shape != gray.shape):
            self._grays.clear()
            self._flow.clear()
        self._grays.append((float(now), gray))
        while self._grays and now - self._grays[0][0] > self.FLOW_HISTORY_SEC:
            self._grays.popleft()
        return gray

    def _follow(self, people: List[Tuple[int, Dict[str, Any], Any]], gray: Any, now: float, scale: float) -> Dict[int, Tuple[Any, Any]]:
        """track_id -> (joints, box shift), carried from the analysed frame to this one by optical flow."""
        import cv2
        import numpy as np

        found: Dict[int, Tuple[Any, Any]] = {}
        together: Dict[int, List[Tuple[int, Dict[str, Any], Any, Dict[str, Any]]]] = {}
        for tid, st, base_kps in people:
            fl = self._flow.get(tid)
            if fl is None or fl["src"] != st["ts"]:
                src = min(self._grays, key=lambda g: abs(g[0] - float(st["ts"])), default=None)
                if src is None or abs(src[0] - float(st["ts"])) > 0.08:
                    continue
                x1, y1, x2, y2 = st["bbox"]
                # A few extra points on the body: joints on plain clothes have no texture of their own to follow.
                gx = np.linspace(x1 + 0.25 * (x2 - x1), x2 - 0.25 * (x2 - x1), 4)
                gy = np.linspace(y1 + 0.12 * (y2 - y1), y1 + 0.70 * (y2 - y1), 5)
                extra = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2)
                fl = {"src": st["ts"], "ts": src[0], "gray": src[1],
                      "pts": np.concatenate([base_kps, extra]).astype(np.float32) * scale, "shift": np.zeros(2, np.float32)}
            if fl["ts"] < now and fl["gray"] is not gray:
                together.setdefault(id(fl["gray"]), []).append((tid, st, base_kps, fl))
            else:
                self._flow[tid] = fl
                found[tid] = (fl["pts"][: len(base_kps)] / scale, fl["shift"] / scale)

        win = dict(winSize=(17, 17), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03))
        for group in together.values():
            # One call for everybody last seen in the same picture: every call prepares both pictures anew.
            old = group[0][3]["gray"]
            p0 = np.concatenate([fl["pts"] for _, _, _, fl in group]).reshape(-1, 1, 2)
            p1, ok1, _ = cv2.calcOpticalFlowPyrLK(old, gray, p0, None, **win)
            if p1 is None:
                continue
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, old, p1, None, **win)
            moves = (p1 - p0).reshape(-1, 2)
            off = (back - p0).reshape(-1, 2)
            sure = (ok1.reshape(-1) > 0) & (ok2.reshape(-1) > 0) & ((off * off).sum(axis=1) < 1.0)
            end = 0
            for tid, st, base_kps, fl in group:
                n, start, end = len(base_kps), end, end + len(fl["pts"])
                d, good = moves[start:end], sure[start:end]
                good[:n] &= (base_kps > 1.0).all(axis=1)
                known = np.sort(d[good], axis=0)
                k = len(known)
                if k < 5:
                    continue
                body = 0.5 * (known[(k - 1) // 2] + known[k // 2])  # the median
                # Tight anatomical residual cap (8% of body height): prevents a joint from snagging
                # on background shelf textures and bending skeleton limbs crookedly between AI frames.
                reach = 0.08 * max(8.0, float(st["bbox"][3] - st["bbox"][1]) * scale)
                own = d - body
                good &= (own * own).sum(axis=1) < reach * reach
                self._flow[tid] = fl = {**fl, "pts": fl["pts"] + np.where(good[:, None], d, body), "ts": now, "gray": gray,
                                        "shift": fl["shift"] + body}
                found[tid] = (fl["pts"][:n] / scale, fl["shift"] / scale)
        return found

    def update(
        self,
        detections: Sequence[Dict[str, Any]],
        now: float,
        group: str = "pose",
    ) -> None:
        """Replace the people of one `group` ("pose": analysed people, "crowd": tracked-only small
        people from the crowd scan); the other group's people are kept as they are."""
        import numpy as np

        with self._lock:
            old = self._tracks
        fresh: Dict[int, Dict[str, Any]] = {t: st for t, st in old.items() if st.get("group", "pose") != group}
        for d in detections:
            tid = int(d["track_id"])
            bbox = tuple(float(v) for v in d["bbox"])
            cx = 0.5 * (bbox[0] + bbox[2])
            cy = 0.5 * (bbox[1] + bbox[3])
            prev = old.get(tid)
            if prev is not None and prev.get("group", "pose") != group:
                prev = None
            vx = vy = 0.0
            kp_v = None
            ov_new = d.get("overlay")
            kps_new = None
            kcf_new = None
            if ov_new is not None and ov_new.get("kps") is not None:
                kps_new = np.asarray(ov_new["kps"], dtype=np.float32).reshape(-1, 2).copy()
                if ov_new.get("kcf") is not None:
                    kcf_new = np.asarray(ov_new["kcf"], dtype=np.float32).reshape(-1).copy()
            if prev is not None:
                dt = max(0.015, now - float(prev["ts"]))
                if dt <= 1.0:
                    pcx = 0.5 * (prev["bbox"][0] + prev["bbox"][2])
                    pcy = 0.5 * (prev["bbox"][1] + prev["bbox"][3])
                    raw_vx = (cx - pcx) / dt
                    raw_vy = (cy - pcy) / dt
                    vx = 0.60 * raw_vx + 0.40 * float(prev["vx"])
                    vy = 0.60 * raw_vy + 0.40 * float(prev["vy"])
                    prev_ov = prev.get("overlay")
                    prev_kps = None if (prev_ov is None or prev_ov.get("kps") is None) else np.asarray(prev_ov["kps"], dtype=np.float32).reshape(-1, 2)
                    prev_kcf = None if (prev_ov is None or prev_ov.get("kcf") is None) else np.asarray(prev_ov["kcf"], dtype=np.float32).reshape(-1)
                    if kps_new is not None and prev_kps is not None and kps_new.shape == prev_kps.shape:
                        # 1-tick joint hysteresis: if a solid joint momentarily drops below draw threshold
                        # for <=0.35s while the person moves normally, shift the previous joint instead of blinking.
                        bw_c = max(12.0, bbox[2] - bbox[0])
                        bh_c = max(20.0, bbox[3] - bbox[1])
                        body_shift_x, body_shift_y = cx - pcx, cy - pcy
                        if dt <= 0.35 and (body_shift_x * body_shift_x + body_shift_y * body_shift_y) <= (0.35 * max(bw_c, bh_c)) ** 2:
                            if kcf_new is not None and prev_kcf is not None and len(kcf_new) == len(prev_kcf):
                                drop_mask = (
                                    (kcf_new < 0.38)
                                    & (prev_kcf >= 0.42)
                                    & (prev_kps[:, 0] > 1.0)
                                    & (prev_kps[:, 1] > 1.0)
                                )
                                if np.any(drop_mask):
                                    kps_new[drop_mask, 0] = prev_kps[drop_mask, 0] + body_shift_x
                                    kps_new[drop_mask, 1] = prev_kps[drop_mask, 1] + body_shift_y
                                    kcf_new[drop_mask] = prev_kcf[drop_mask] * 0.90
                                    ov_new = {**ov_new, "kps": kps_new, "kcf": kcf_new}
                        # Independent per-joint velocity (clamped to anatomical speed to prevent crooked overshoot)
                        raw_kv = (kps_new - prev_kps) / dt
                        max_spd = max(80.0, 1.4 * float(np.hypot(bw_c, bh_c)))
                        raw_kv = np.clip(raw_kv, -max_spd, max_spd)
                        # Zero velocity on missing/low-conf keypoints so limbs never jump from (0, 0)
                        bad = (kps_new[:, 0] <= 1.0) | (kps_new[:, 1] <= 1.0) | (prev_kps[:, 0] <= 1.0) | (prev_kps[:, 1] <= 1.0)
                        if kcf_new is not None and prev_kcf is not None and len(kcf_new) == len(prev_kcf):
                            bad |= (kcf_new < 0.35) | (prev_kcf < 0.35)
                        raw_kv[bad] = 0.0
                        prev_kv = prev.get("kp_v")
                        if prev_kv is not None and prev_kv.shape == raw_kv.shape:
                            kp_v = 0.50 * raw_kv + 0.50 * prev_kv
                        else:
                            kp_v = raw_kv
            fresh[tid] = {
                "track_id": tid,
                "bbox": bbox,
                "vx": vx,
                "vy": vy,
                "kp_v": kp_v,
                "label": str(d.get("label", "")),
                "color": tuple(d.get("color", (40, 220, 120))),
                "confirmed": bool(d.get("confirmed", False)),
                "thin": bool(d.get("thin", False)),
                "crowd_visual": bool(d.get("crowd_visual", False)),
                "ts": now,
                "overlay": ov_new,
                "group": group,
                "hold": max(self.hold_sec, float(d.get("hold") or 0.0)),
            }
        gap = now - self._last_update.get(group, now)
        self._last_update[group] = now
        if group == "pose" and 0.0 < gap < 3.0:
            self._interval = gap if self._interval <= 0.0 else 0.7 * self._interval + 0.3 * gap
        # One missed detection must not blank the skeleton: keep the person until `hold` runs out, unless
        # somebody else (or the same person under a new id) is now standing there.
        boxes = [st["bbox"] for st in fresh.values()]
        for tid, st in old.items():
            if tid in fresh or st.get("group", "pose") != group or not 0.0 <= now - float(st["ts"]) <= st["hold"]:
                continue
            if all(self._overlap(st["bbox"], b) < 0.30 for b in boxes):
                fresh[tid] = st
        with self._lock:
            self._tracks = fresh

    @staticmethod
    def _overlap(a: Sequence[float], b: Sequence[float]) -> float:
        """Shared area as a fraction of the smaller box."""
        iw = min(a[2], b[2]) - max(a[0], b[0])
        ih = min(a[3], b[3]) - max(a[1], b[1])
        if iw <= 0 or ih <= 0:
            return 0.0
        return iw * ih / max(1.0, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))

    def propagate(self, now: float, frame_w: int, frame_h: int, smooth: bool = True, frame: Any = None) -> List[Dict[str, Any]]:
        import numpy as np

        with self._lock:
            tracks = self._tracks
        # (track_id, person, joints or None) of everybody still shown
        shown_people: List[Tuple[int, Dict[str, Any], Any]] = []
        for tid, st in tracks.items():
            if -0.5 <= now - float(st["ts"]) <= max(st["hold"], min(self.MAX_HOLD_SEC, 3.0 * self._interval)):
                kps = (st.get("overlay") or {}).get("kps")
                shown_people.append((tid, st, None if kps is None else np.asarray(kps, dtype=np.float32).reshape(-1, 2)))
        followed: Dict[int, Tuple[Any, Any]] = {}
        if frame is not None and tracks:
            gray = self.note_frame(frame, now)
            with_joints = [p for p in shown_people if p[2] is not None][: self.FLOW_MAX_PEOPLE]
            followed = self._follow(with_joints, gray, now, self.FLOW_WIDTH / float(max(1, frame_w)))
        corner = np.array([frame_w - 1, frame_h - 1], dtype=np.float32)
        out: List[Dict[str, Any]] = []
        alive: set = set()
        for tid, st, base_kps in shown_people:
            dt = max(0.0, now - float(st["ts"]))
            # Extrapolate briefly, then hold still: a stopped person must not drift off.
            dt_x = min(dt, self.max_extrapolate_sec)
            damp = max(0.35, 1.0 - 0.6 * dt_x)
            dx = float(st["vx"]) * dt_x * damp
            dy = float(st["vy"]) * dt_x * damp
            x1, y1, x2, y2 = st["bbox"]
            bw = x2 - x1
            bh = y2 - y1
            ov = st.get("overlay") or None
            kps_t = None
            moved = followed.get(tid)
            if moved is not None:
                dx, dy = float(moved[1][0]), float(moved[1][1])
            nx1 = max(0.0, min(float(frame_w) - bw, x1 + dx))
            ny1 = max(0.0, min(float(frame_h) - bh, y1 + dy))
            target = np.array([nx1, ny1, min(float(frame_w), nx1 + bw), min(float(frame_h), ny1 + bh)], dtype=np.float32)
            if base_kps is not None:
                kv = st.get("kp_v")
                body_shift = np.array([nx1 - x1, ny1 - y1], dtype=np.float32)
                if moved is not None:
                    kps_t = moved[0]
                elif kv is not None and kv.shape == base_kps.shape and dt_x > 0.0:
                    # Gently extrapolate each joint around body shift, tightly bounded so sticks never distort
                    step_k = kv * (dt_x * damp * 0.35)
                    max_rel = max(6.0, 0.10 * bh)
                    rel = np.clip(step_k - body_shift, -max_rel, max_rel)
                    kps_t = base_kps + body_shift + rel
                if kps_t is None:
                    kps_t = base_kps + body_shift
                else:
                    # Missing joints stay strictly at zero
                    kps_t = np.where((base_kps > 1.0).all(axis=1)[:, None], np.minimum(np.maximum(kps_t, 0.0), corner), base_kps)

            shown = self._shown.get(tid) if smooth else None
            if shown is not None:
                sb, sk, sts = shown
                step = max(0.0, now - sts)
                a = 1.0 - float(np.exp(-step / max(1e-3, self.smooth_tau))) if step > 0 else 0.0
                # Snap on a big jump (ID re-assigned / re-acquired) instead of sliding across the room.
                jump = float(np.max(np.abs(target - sb)))
                if jump > 0.6 * max(bw, bh, 1.0):
                    a = 1.0
                box_s = sb + a * (target - sb)
                if kps_t is not None and sk is not None and sk.shape == kps_t.shape and a < 1.0:
                    # NEVER blend a real joint with a missing (0, 0) coordinate (prevents sticks flying from top-left!)
                    both_valid = (
                        (sk[:, 0] > 1.0) & (sk[:, 1] > 1.0) & (kps_t[:, 0] > 1.0) & (kps_t[:, 1] > 1.0)
                    )
                    # Also snap if a single joint jumped abruptly (> 0.35 * body height) to prevent mid-air crooked lines
                    joint_jump = np.hypot(kps_t[:, 0] - sk[:, 0], kps_t[:, 1] - sk[:, 1])
                    both_valid &= joint_jump <= max(18.0, 0.35 * bh)
                    kps_s = np.where(both_valid[:, None], sk + a * (kps_t - sk), kps_t)
                else:
                    kps_s = kps_t
            else:
                box_s, kps_s = target, kps_t
            self._shown[tid] = (box_s, kps_s, now)
            alive.add(tid)

            item: Dict[str, Any] = {
                "track_id": tid,
                "bbox": tuple(int(round(float(v))) for v in box_s),
                "label": st["label"],
                "color": st["color"],
                "confirmed": st["confirmed"],
                "thin": st.get("thin", False),
                "crowd_visual": bool(st.get("crowd_visual", False)),
                "group": st.get("group", "pose"),
            }
            if ov is not None:
                sx = float(box_s[0]) - x1
                sy = float(box_s[1]) - y1
                pocket = ov.get("pocket")
                if pocket is not None:
                    pocket = (
                        int(round(pocket[0] + sx)),
                        int(round(pocket[1] + sy)),
                        int(round(pocket[2] + sx)),
                        int(round(pocket[3] + sy)),
                    )
                item["overlay"] = {**ov, "kps": kps_s, "pocket": pocket}
            out.append(item)
        for tid in [t for t in self._shown if t not in alive]:
            del self._shown[tid]
        for tid in [t for t in self._flow if t not in alive]:
            del self._flow[tid]
        return out

    def clear(self) -> None:
        with self._lock:
            self._tracks = {}


class FramePreprocessor:
    """Reusable-buffer preprocessor: denoise (Gaussian blur), CLAHE contrast, & standard sizing.

    Pre-allocates scratch buffers for motion downsampling, grayscale, and resized output
    so steady-state streaming minimizes heap allocations and CPU copies.
    """

    def __init__(
        self,
        max_width: int = 960,
        enable_clahe: bool = True,
        enable_denoise: bool = True,
        clahe_clip: float = 2.2,
    ) -> None:
        self.max_width = int(max_width)
        self.enable_clahe = bool(enable_clahe)
        self.enable_denoise = bool(enable_denoise)
        self.clahe_clip = float(clahe_clip)
        self._clahe: Any = None
        self._tiny_bgr: Any = None
        self._tiny_gray: Any = None
        self._work_bgr: Any = None
        self._work_shape: Tuple[int, int] = (0, 0)

    def _ensure_cv2(self) -> Any:
        import cv2
        import numpy as np

        if self._clahe is None:
            self._clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(8, 8))
        if self._tiny_bgr is None:
            self._tiny_bgr = np.empty((120, 160, 3), dtype=np.uint8)
            self._tiny_gray = np.empty((120, 160), dtype=np.uint8)
        return cv2, np

    def downsampled_gray(self, frame: Any) -> Any:
        """Return a reused 120x160 blurred grayscale buffer for fast motion/lighting stats."""
        cv2, _ = self._ensure_cv2()
        cv2.resize(frame, (160, 120), dst=self._tiny_bgr, interpolation=cv2.INTER_AREA)
        cv2.cvtColor(self._tiny_bgr, cv2.COLOR_BGR2GRAY, dst=self._tiny_gray)
        return cv2.GaussianBlur(self._tiny_gray, (5, 5), 0)

    def process(self, frame: Any, force_clahe: bool = False) -> Any:
        """Standardize resolution, denoise analog/low-light noise, and equalize contrast (CLAHE)."""
        cv2, np = self._ensure_cv2()
        fh, fw = frame.shape[:2]

        # 1) Standardized resolution cap (reuses pre-allocated buffer)
        if self.max_width > 0 and fw > self.max_width:
            nw = self.max_width
            nh = max(2, int(round(fh * (nw / float(fw)))))
            if self._work_shape != (nh, nw):
                self._work_bgr = np.empty((nh, nw, 3), dtype=np.uint8)
                self._work_shape = (nh, nw)
            cv2.resize(frame, (nw, nh), dst=self._work_bgr, interpolation=cv2.INTER_AREA)
            out = self._work_bgr
        else:
            out = frame

        # Quick downsampled luminance + noise probe (< 0.25 ms, reuses _tiny buffers)
        cv2.resize(out, (160, 120), dst=self._tiny_bgr, interpolation=cv2.INTER_AREA)
        cv2.cvtColor(self._tiny_bgr, cv2.COLOR_BGR2GRAY, dst=self._tiny_gray)
        mean_val = float(self._tiny_gray.mean())
        std_val = float(self._tiny_gray.std())
        need_clahe = self.enable_clahe and (force_clahe or mean_val < 82.0 or std_val < 40.0)

        # 2) Mild noise reduction on dark/noisy CCTV frames (preserves edges, cuts sensor grain)
        if self.enable_denoise and (mean_val < 78.0 or force_clahe):
            out = cv2.GaussianBlur(out, (3, 3), 0)

        # 3) Luminance-only CLAHE (avoids color shift)
        if need_clahe:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_ch = self._clahe.apply(l_ch)
            out = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        return out


class AdaptiveMemoryGuard:
    """Zero-dependency RAM pressure watchdog for 8 GB store PCs (<0.02 ms amortized).

    Samples real system RAM% every `check_interval_sec` (default 4.0s) via Windows
    `GlobalMemoryStatusEx` (ctypes) or Linux `/proc/meminfo`:
      - RAM >= 76% ("warm"): trims calm tracks' `vlm_tube` (<=16) & `crop_tube` (<=8), drops old `_lost_tracks`.
      - RAM >= 84% ("high"): trims non-alerting `vlm_tube` (<=10), clears calm `pinned_shelf_vlm_frame`,
        purges `_lost_tracks` & MainStream HD cache, trims idle ring buffers, and runs incremental `gc.collect(0)`.
    """

    def __init__(self, *, warn_pct: float = 76.0, high_pct: float = 84.0, check_interval_sec: float = 4.0) -> None:
        self.warn_pct = float(warn_pct)
        self.high_pct = float(high_pct)
        self.check_interval_sec = float(check_interval_sec)
        self._last_check: float = -1e9
        self.last_ram_pct: float = 0.0
        self.last_level: str = "ok"
        self.trims_performed: int = 0

    @staticmethod
    def sample_system_ram_pct() -> float:
        if os.name == "nt":
            try:
                import ctypes

                class _MEMSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                st = _MEMSTATUSEX()
                st.dwLength = ctypes.sizeof(_MEMSTATUSEX)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                    return float(st.dwMemoryLoad)
            except Exception:
                return 0.0
        try:
            info: Dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 2:
                        info[parts[0].rstrip(":")] = int(parts[1])
            tot = max(1, info.get("MemTotal", 1))
            avail = info.get("MemAvailable", info.get("MemFree", 0))
            return round(100.0 * (1.0 - avail / float(tot)), 1)
        except Exception:
            return 0.0

    def maybe_trim(
        self,
        *,
        now: float,
        tracks: Optional[Dict[int, Any]] = None,
        lost_tracks: Optional[Dict[int, Any]] = None,
        slots: Sequence[Any] = (),
        mainstream_grabber: Any = None,
        ram_pct_override: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        if ram_pct_override is None and (now - self._last_check) < self.check_interval_sec:
            return None
        self._last_check = float(now)
        ram_pct = float(ram_pct_override) if ram_pct_override is not None else self.sample_system_ram_pct()
        self.last_ram_pct = round(ram_pct, 1)
        if ram_pct < self.warn_pct:
            self.last_level = "ok"
            return {"level": "ok", "ram_pct": self.last_ram_pct, "trimmed": 0}

        high = ram_pct >= self.high_pct
        self.last_level = "high" if high else "warm"
        trimmed = 0
        vlm_cap = 10 if high else 16
        crop_cap = 6 if high else 10

        if tracks:
            for st in list(tracks.values()):
                is_alerting = (now - float(getattr(st, "last_alert_time", -1e9))) < 12.0
                if is_alerting:
                    continue
                vt = getattr(st, "vlm_tube", None)
                if vt is not None and len(vt) > vlm_cap:
                    while len(vt) > vlm_cap:
                        vt.popleft()
                        trimmed += 1
                ct = getattr(st, "crop_tube", None)
                if ct is not None and len(ct) > crop_cap:
                    while len(ct) > crop_cap:
                        ct.popleft()
                        trimmed += 1
                if high and getattr(st, "pinned_shelf_vlm_frame", None) is not None and not getattr(st, "had_shelf_interaction", False):
                    st.pinned_shelf_vlm_frame = None
                    trimmed += 1

        if lost_tracks:
            if high:
                trimmed += len(lost_tracks)
                lost_tracks.clear()
            else:
                stale = [k for k, v in list(lost_tracks.items()) if (now - float(getattr(v, "last_seen", 0.0))) > 4.0]
                for k in stale:
                    lost_tracks.pop(k, None)
                    trimmed += 1

        if high and mainstream_grabber is not None:
            cache = getattr(mainstream_grabber, "_cache", None)
            if isinstance(cache, dict) and cache:
                trimmed += len(cache)
                cache.clear()

        if high and slots:
            for sl in slots:
                cam = getattr(sl, "camera", None)
                if cam is not None and int(getattr(sl, "person_count", 0)) == 0:
                    rb = getattr(cam, "ring_buffer", None)
                    lk = getattr(cam, "lock", None)
                    if rb is not None and lk is not None and len(rb) > 64:
                        with lk:
                            while len(rb) > 64:
                                rb.popleft()
                                trimmed += 1

        if trimmed > 0 or high:
            self.trims_performed += 1
            if high:
                import gc
                gc.collect(0)
        return {"level": self.last_level, "ram_pct": self.last_ram_pct, "trimmed": trimmed, "trims_total": self.trims_performed}

