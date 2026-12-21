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

import queue
import threading
import time
from typing import Any, Dict, Generic, List, Optional, Sequence, Tuple, TypeVar

import numpy as np

T = TypeVar("T")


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
    """

    def __init__(self, max_extrapolate_sec: float = 0.35, hold_sec: float = 0.9, smooth_tau: float = 0.045) -> None:
        self.max_extrapolate_sec = max_extrapolate_sec
        self.hold_sec = max(hold_sec, max_extrapolate_sec)
        self.smooth_tau = smooth_tau
        self._lock = threading.Lock()
        # track_id -> {bbox, vx, vy, kp_v, label, color, confirmed, ts, overlay}
        self._tracks: Dict[int, Dict[str, Any]] = {}
        # Display-side state, only touched by propagate(): track_id -> (bbox array, kps array | None, ts)
        self._shown: Dict[int, Tuple[Any, Any, float]] = {}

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
            if ov_new is not None and ov_new.get("kps") is not None:
                kps_new = np.asarray(ov_new["kps"], dtype=np.float32).reshape(-1, 2)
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
                    if kps_new is not None and prev_kps is not None and kps_new.shape == prev_kps.shape:
                        # Independent per-joint velocity (critical so wrists glide at 60 FPS even while torso stands still!)
                        raw_kv = (kps_new - prev_kps) / dt
                        # Clamp wild outlier keypoint jumps (> 2.2x body diagonal per second)
                        max_spd = max(120.0, 2.2 * float(np.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1])))
                        raw_kv = np.clip(raw_kv, -max_spd, max_spd)
                        # Zero velocity on missing (<=1px) keypoints
                        bad = (kps_new[:, 0] <= 1.0) | (kps_new[:, 1] <= 1.0) | (prev_kps[:, 0] <= 1.0) | (prev_kps[:, 1] <= 1.0)
                        raw_kv[bad] = 0.0
                        prev_kv = prev.get("kp_v")
                        if prev_kv is not None and prev_kv.shape == raw_kv.shape:
                            kp_v = 0.62 * raw_kv + 0.38 * prev_kv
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
                "ts": now,
                "overlay": ov_new,
                "group": group,
                "hold": max(self.hold_sec, float(d.get("hold") or 0.0)),
            }
        with self._lock:
            self._tracks = fresh

    def propagate(self, now: float, frame_w: int, frame_h: int, smooth: bool = True) -> List[Dict[str, Any]]:
        import numpy as np

        with self._lock:
            tracks = self._tracks
        out: List[Dict[str, Any]] = []
        alive: set = set()
        for tid, st in tracks.items():
            dt = now - float(st["ts"])
            if dt < -0.5 or dt > st["hold"]:
                continue
            dt = max(0.0, dt)
            # Extrapolate briefly, then hold still: a stopped person must not drift off.
            dt_x = min(dt, self.max_extrapolate_sec)
            damp = max(0.35, 1.0 - 0.6 * dt_x)
            dx = float(st["vx"]) * dt_x * damp
            dy = float(st["vy"]) * dt_x * damp
            x1, y1, x2, y2 = st["bbox"]
            bw = x2 - x1
            bh = y2 - y1
            nx1 = max(0.0, min(float(frame_w) - bw, x1 + dx))
            ny1 = max(0.0, min(float(frame_h) - bh, y1 + dy))
            target = np.array([nx1, ny1, min(float(frame_w), nx1 + bw), min(float(frame_h), ny1 + bh)], dtype=np.float32)

            ov = st.get("overlay") or None
            kps_t = None
            if ov is not None and ov.get("kps") is not None:
                base_kps = np.asarray(ov["kps"], dtype=np.float32).reshape(-1, 2)
                kv = st.get("kp_v")
                if kv is not None and kv.shape == base_kps.shape and dt_x > 0.0:
                    # Extrapolate each joint independently (hands track smoothly at 60 FPS even if body is still)
                    kps_t = base_kps + kv * (dt_x * damp * 0.72)
                    kps_t[:, 0] = np.clip(kps_t[:, 0], 0.0, float(frame_w - 1))
                    kps_t[:, 1] = np.clip(kps_t[:, 1], 0.0, float(frame_h - 1))
                    # Preserve zeroed invalid keypoints
                    inv = (base_kps[:, 0] <= 1.0) | (base_kps[:, 1] <= 1.0)
                    kps_t[inv] = base_kps[inv]
                else:
                    kps_t = base_kps + np.array([nx1 - x1, ny1 - y1], dtype=np.float32)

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
                    kps_s = sk + a * (kps_t - sk)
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
