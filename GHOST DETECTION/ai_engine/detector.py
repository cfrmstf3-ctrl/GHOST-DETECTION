"""
Ghost Detection v2.1.0 - Shoplifting Detection Engine
- Native OpenVINO / ONNX Runtime inference (zero ultralytics import in shipping builds)
- Fast camera capture (DSHOW -> MSMF -> ANY on Windows; RTSP TCP low-timeout + Watchdog backoff)
- ProgramData persistent config, DPAPI secret protection, rotating logs, KVKK face-crop opt-in
- Evidence: Body JPEG (+ optional face JPEG when explicitly enabled) + 10s MP4 clip (5s pre + 5s post)
"""

from __future__ import annotations

import base64
import json
import sys
import collections
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from active_learning import ActiveLearningRecorder, CameraQualityMonitor, apply_shutter_tuning
from app_storage import (
    APP_VERSION,
    ensure_data_dirs,
    get_engine_logger,
    redact_secrets,
    send_telegram_alert_async,
)
from behavior_analyzer import PersonBehaviorTrack
from body_intake_rule import (
    ALERT_MESSAGE,
    BodyIntakeState,
    ShopCropRuleState,
    expand_box_2x,
    should_use_pose_rule,
)
from decision_engine import AdaptiveThresholdController, CustomerFSM, TemporalVoteTrack, ZoneMaskManager
from incident_manager import IncidentCaseManager, compute_torso_signature
from skeleton_temporal import SkeletonGraphTemporalScorer
from store_calibrator import StoreAutoCalibrator
from smart_analytics import (
    FALL_ALERT_MESSAGE,
    FallDetector,
    StoreHeatmap,
    compute_focus_point,
    highlight_body_evidence,
    render_oxania_focus_zoom,
    resolve_performance_profile,
)
from fusion_engine import FusionScorer, TrackSignalState, judge_pose_scale_invariant
from garment_parser import (
    COCO_BAG_CLASSES,
    COCO_RETAIL_ITEMS,
    Stage2ItemState,
    parse_garment_zones,
)
from multimodal_head import MultimodalActionHead
from native_accel import OneEuroPoseFilter, greedy_track_assign, native_backend_info
from ops_runtime import ClipRecorderQueue, EventBusPublisher, HardwareLoadBalancer, RamVideoRingBuffer, StreamWatchdog
from overlay_renderer import draw_person_overlay
from pipeline_utils import (
    AsyncTaskWorker,
    FramePreprocessor,
    LatestFrameQueue,
    LightweightBoxPropagator,
)
from skeleton_stgcn import SkeletonActionClassifier

# Prevent 30-second FFmpeg RTSP hangs on old CCTV DVRs
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;4000000|max_delay;500000")

KP_NOSE = 0
KP_L_EYE = 1
KP_R_EYE = 2
KP_L_EAR = 3
KP_R_EAR = 4
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_ELBOW = 7
KP_R_ELBOW = 8
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP = 11
KP_R_HIP = 12
COCO_CELL_PHONE = 67
# Portrait webcam frames score ~0.40 on shoplifting_model.pt. Never treat that band as theft.
THEFT_CONF_FLOOR = 0.50
# Measured on DCSASS (889 clips) + SD2 (276 clips) + kisa_klipler (182 clips):
# K=4 in a 6-frame sliding window tolerates 1-2 frame pose flicker on CCTV while keeping FPR <= 0.3%.
CONCEAL_FRAMES_TO_ALERT = 4
CONCEAL_WINDOW_LEN = 6
# High-recall CCTV path: when pose returns neutral/unknown on distant overhead CCTV,
# >=2 full-body non-vetoed shoplifting boxes (>=0.60) in an 8-frame window trigger an
# on-demand 2nd-stage temporal check (p_shoplifting >= 0.25 confirms, placing >= 0.55 vetoes).
CCTV_FALLBACK_CONF = float(os.environ.get("GHOST_CCTV_CONF", "0.60"))
CCTV_FALLBACK_FRAMES = int(os.environ.get("GHOST_CCTV_K", "2"))
CCTV_WINDOW_LEN = 8
TEMPORAL_CONFIRM_THR = float(os.environ.get("GHOST_TEMPORAL_CONFIRM", "0.25"))
TEMPORAL_DIRECT_ENABLED = os.environ.get("GHOST_TEMPORAL_DIRECT", "0") == "1"
TEMPORAL_DIRECT_THRESHOLD = float(os.environ.get("GHOST_TEMPORAL_THR", "0.82"))
TEMPORAL_EVAL_EVERY = 4


@dataclass
class DetectorConfig:
    source: str = "0"
    camera_name: str = "Kamera 1"
    model_path: str = "yolov8n-pose.pt"
    object_model_path: str = "yolov8n.pt"
    seg_model_path: str = "yolov8n-seg.pt"
    pose_model_path: str = "yolov8n-pose.pt"
    mode: str = "pose"  # "pose" (single-network 320px OpenVINO live path) or "custom"
    draw_masks: bool = False  # Disabled on fast single-net live path
    draw_skeleton: bool = True  # Real-time COCO-17 pose skeleton from single live net
    strict_three_stage: bool = False
    use_fsm_gating: bool = True
    adaptive_threshold: bool = False
    dual_stream_hand_crop: bool = False  # Candidate-only 160px crop replaces per-frame hand crop
    dynamic_frame_skip: bool = True
    smoothing_votes: int = 3
    active_learning_enabled: bool = False
    sensitivity: float = 0.65
    conf_threshold: float = 0.30
    nms_iou: float = 0.50
    agnostic_nms: bool = True
    tta_mode: str = "off"
    imgsz: int = 320
    process_every_n: int = 2
    jpeg_quality: int = 60
    cooldown_seconds: float = 20.0
    use_shelf_zone: bool = True
    shelf_roi: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    legacy_enhance: bool = True
    denoise: bool = False
    preprocess_max_width: int = 960
    motion_gate: bool = True
    clip_pre_seconds: int = 5
    clip_post_seconds: int = 5
    clip_fps: int = 8
    alerts_dir: str = ""
    save_face_crops: bool = False  # KVKK default: do NOT save face close-up crops unless opted in
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    extra_cameras: str = ""
    performance_profile: str = "balanced"  # "eco" (eski PC) | "balanced" | "pro"
    focus_zoom_enabled: bool = True
    fall_detection_enabled: bool = True
    heatmap_enabled: bool = False

    def camera_entries(self) -> List[Tuple[str, str]]:
        entries: List[Tuple[str, str]] = [(self.source.strip(), self.camera_name.strip() or "Kamera 1")]
        for line in self.extra_cameras.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "|" in line:
                name, source = line.split("|", 1)
            else:
                name, source = f"Kamera {len(entries) + 1}", line
            source = source.strip()
            name = name.strip() or f"Kamera {len(entries) + 1}"
            if source:
                entries.append((source, name))
        return entries


@dataclass
class PersonTrackState:
    track_id: int
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    last_alert_time: float = -1e9
    stage: str = "IDLE"
    shelf_touch_time: float = 0.0
    shelf_touch_frames: int = 0
    hide_frames: int = 0
    conceal_frames: int = 0
    conceal_window: Deque[int] = field(default_factory=lambda: collections.deque(maxlen=CONCEAL_WINDOW_LEN))
    cctv_window: Deque[int] = field(default_factory=lambda: collections.deque(maxlen=CCTV_WINDOW_LEN))
    crop_tube: Deque[np.ndarray] = field(default_factory=lambda: collections.deque(maxlen=16))
    alert_frames: Deque[np.ndarray] = field(default_factory=lambda: collections.deque(maxlen=4))
    last_temporal_ts: float = 0.0
    last_temporal_label: str = ""
    last_temporal_prob: float = 0.0
    tube_eval_countdown: int = 0
    hand_origin: str = ""
    quiet_frames: int = 0
    phone_suppress_until: float = 0.0
    suspicion_score: float = 0.0
    last_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    last_reason: str = ""
    signals: TrackSignalState = field(default_factory=TrackSignalState)
    behavior: PersonBehaviorTrack = field(default_factory=PersonBehaviorTrack)
    item_state: Stage2ItemState = field(default_factory=Stage2ItemState)
    vote_state: TemporalVoteTrack = field(default_factory=TemporalVoteTrack)
    pose_filter: OneEuroPoseFilter = field(default_factory=OneEuroPoseFilter)
    fsm: CustomerFSM = field(default_factory=CustomerFSM)
    intake: BodyIntakeState = field(default_factory=BodyIntakeState)
    shop_crop: ShopCropRuleState = field(default_factory=ShopCropRuleState)
    own_return_suppress_until: float = -1e9
    heavy_tick: int = 0
    last_garment_info: Dict[str, Any] = field(default_factory=dict)
    garment_coat_max: float = 0.0
    garment_pants_max: float = 0.0
    garment_bag_max: float = 0.0
    last_fused_prob: float = 0.0
    last_multimodal_prob: float = 0.0
    last_emb_512: Optional[np.ndarray] = None
    yolo_shop_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=24))
    yolo_susp_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=24))
    yolo_norm_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=24))
    pose_conceal_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=24))
    temp_shop_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=8))
    temp_norm_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=8))
    temp_place_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=8))
    last_features: Dict[str, float] = field(default_factory=dict)


class IoUTracker:
    """Stable ids per camera with short-dropout persistence so temporal tubes don't reset."""

    def __init__(self, max_missed: int = 4) -> None:
        self._next = 1
        self._max_missed = max(0, int(max_missed))
        # List of (track_id, bbox, missed_frames)
        self._prev: List[Tuple[int, Tuple[float, float, float, float], int]] = []

    @staticmethod
    def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        union = max(1.0, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
        return inter / union

    def assign(self, boxes: np.ndarray) -> np.ndarray:
        n_det = len(boxes)
        if n_det == 0:
            self._prev = [(pid, prev, m + 1) for pid, prev, m in self._prev if m < self._max_missed]
            return np.zeros((0,), dtype=int)

        det_arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        used: set[int] = set()
        ids: List[int] = []
        fresh: List[Tuple[int, Tuple[float, float, float, float], int]] = []

        if self._prev:
            prev_boxes = np.asarray([p[1] for p in self._prev], dtype=np.float32)
            prev_ids = [int(p[0]) for p in self._prev]
            matched_ids, matched_prev = greedy_track_assign(prev_boxes, prev_ids, det_arr, iou_thr=0.28)
            for j in range(n_det):
                cur = (float(det_arr[j, 0]), float(det_arr[j, 1]), float(det_arr[j, 2]), float(det_arr[j, 3]))
                mp = int(matched_prev[j])
                if mp >= 0:
                    used.add(mp)
                    tid = int(matched_ids[j])
                else:
                    tid = self._next
                    self._next += 1
                ids.append(tid)
                fresh.append((tid, cur, 0))
        else:
            for j in range(n_det):
                cur = (float(det_arr[j, 0]), float(det_arr[j, 1]), float(det_arr[j, 2]), float(det_arr[j, 3]))
                tid = self._next
                self._next += 1
                ids.append(tid)
                fresh.append((tid, cur, 0))

        # Retain recently-missed tracks briefly to survive 1-4 frame detector dropouts
        for j, (pid, prev, missed) in enumerate(self._prev):
            if j not in used and missed < self._max_missed:
                fresh.append((pid, prev, missed + 1))
        self._prev = fresh
        return np.asarray(ids, dtype=int)


class PersonTracker:
    """BoxMOT ByteTrack when the local package imports, otherwise overlap ids."""

    def __init__(self) -> None:
        self._iou = IoUTracker()
        self.backend = "iou"
        self._bt: Any = None
        try:
            root = Path(__file__).resolve().parent / "third_party" / "boxmot-master"
            if root.is_dir() and str(root) not in sys.path:
                sys.path.insert(0, str(root))
            from boxmot.trackers.bytetrack.tracker import ByteTrack

            self._bt = ByteTrack()
            self.backend = "boxmot-bytetrack"
        except Exception:
            self._bt = None

    def assign(self, boxes: np.ndarray) -> np.ndarray:
        n = 0 if boxes is None else len(boxes)
        if self._bt is None or n == 0:
            if self._bt is not None and n == 0:
                try:
                    self._bt.update(np.zeros((0, 6), dtype=np.float32))
                except Exception:
                    self._bt = None
                    self.backend = "iou"
            return self._iou.assign(boxes if n else np.zeros((0, 4), dtype=np.float32))
        dets = np.column_stack(
            [
                boxes.astype(np.float32),
                np.full((n, 1), 0.90, dtype=np.float32),
                np.zeros((n, 1), dtype=np.float32),
            ]
        )
        try:
            out = np.asarray(self._bt.update(dets), dtype=np.float32)
        except Exception:
            self._bt = None
            self.backend = "iou"
            return self._iou.assign(boxes)
        ids = np.full(n, -1, dtype=int)
        if out.ndim == 2 and out.shape[0] and out.shape[1] >= 5:
            det_col = out.shape[1] - 1
            for row in out:
                tid = int(row[4])
                det_i = int(row[det_col])
                if 0 <= det_i < n and ids[det_i] < 0:
                    ids[det_i] = tid
                    continue
                best_i, best = -1, 0.30
                for i, box in enumerate(boxes):
                    score = IoUTracker._iou(
                        (float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                        (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    )
                    if score > best:
                        best, best_i = score, i
                if best_i >= 0:
                    ids[best_i] = tid
        for i in range(n):
            if ids[i] < 0:
                ids[i] = self._iou._next
                self._iou._next += 1
        return ids


class StoreScene:
    """Disabled auto-scene stub: walls are never guessed as REYON and standing people never become KASA.

    Only user-drawn polygons (`set_shelf_polygon` / `ZoneMaskManager`) define shelves and cashiers.
    """

    def __init__(self) -> None:
        self.cols = 8
        self.rows = 6

    def begin_frame(self, now: Optional[float] = None) -> None:
        return

    def maybe_texture(self, frame: np.ndarray, now: Optional[float] = None) -> None:
        return

    def reyon_mask(self) -> np.ndarray:
        return np.zeros((self.rows, self.cols), dtype=bool)

    def observe(self, tid: int, nx: float, ny: float, reaching: bool, now: float) -> str:
        return "musteri"

    def summary(self) -> str:
        return ""

    def draw(self, frame: np.ndarray) -> None:
        return


@dataclass
class CameraSlot:
    source: str
    name: str
    camera: "LegacyCameraAdapter"
    scene: StoreScene = field(default_factory=StoreScene)
    tracker: PersonTracker = field(default_factory=PersonTracker)
    propagator: LightweightBoxPropagator = field(default_factory=LightweightBoxPropagator)
    preprocessor: FramePreprocessor = field(default_factory=FramePreprocessor)
    quality: CameraQualityMonitor = field(default_factory=CameraQualityMonitor)
    tracks: Dict[int, PersonTrackState] = field(default_factory=dict)
    frame_idx: int = 0
    prev_motion_gray: Optional[np.ndarray] = None
    motion_until: float = 0.0
    last_view: Optional[np.ndarray] = None
    person_count: int = 0


class LegacyCameraAdapter:
    """
    Universal camera reader (Producer stage):
    - Modern USB / HD webcams, analog BNC-to-USB cards, RTSP/MJPEG DVRs
    - Pushes into a single-slot LatestFrameQueue that drops stale frames so
      real-time latency never builds up.
    """

    def __init__(self, source: str, pre_seconds: int = 15, buffer_fps: int = 8, logger: Any = None):
        self.source = source.strip()
        self.cap: Optional[cv2.VideoCapture] = None
        self.frame: Optional[np.ndarray] = None
        self.latest_queue: LatestFrameQueue[np.ndarray] = LatestFrameQueue()
        self.lock = threading.Lock()
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.connected = False
        self.backend_name = "NONE"
        self.error: Optional[str] = None
        self._logger = logger

        self.buffer_fps = max(4, int(buffer_fps))
        self.pre_seconds = max(1, int(pre_seconds))
        # Timestamped ring buffer (15s * 8 fps = 120 frames, max width 640); written ONLY by reader thread!
        self.ring_buffer: Deque[Tuple[float, np.ndarray]] = collections.deque(
            maxlen=max(16, (self.pre_seconds + 2) * self.buffer_fps)
        )
        self._last_buf_time = 0.0

    def _open_capture(self) -> bool:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        if self.source.isdigit():
            idx = int(self.source)
            # DirectShow opens USB webcams in ~0.3s on Windows (MSMF often stalls 8-20s)
            backends = [
                ("DSHOW", getattr(cv2, "CAP_DSHOW", 700)),
                ("MSMF", getattr(cv2, "CAP_MSMF", 1400)),
                ("ANY", getattr(cv2, "CAP_ANY", 0)),
            ]
            for name, api in backends:
                cap = cv2.VideoCapture(idx, api)
                if cap and cap.isOpened():
                    # Do NOT force high resolution — old analog capture cards & 20yo webcams reject it!
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    apply_shutter_tuning(cap)
                    ret, test_frame = cap.read()
                    if ret and test_frame is not None and test_frame.size > 0:
                        self.cap = cap
                        self.backend_name = name
                        norm_f = self._normalize_frame(test_frame)
                        with self.lock:
                            self.frame = norm_f
                        self.latest_queue.put_latest(norm_f)
                        self.connected = True
                        self.error = None
                        return True
                    cap.release()
            self.error = f"Kamera acilamadi (ID: {idx}). Baska uygulama kullaniyor olabilir."
            self.connected = False
            return False
        else:
            # RTSP / HTTP MJPEG / Video file (3s open/read timeout so offline RTSP never stalls 30s)
            params: List[int] = []
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                params += [int(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC), 3000]
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                params += [int(cv2.CAP_PROP_READ_TIMEOUT_MSEC), 3000]
            try:
                cap = cv2.VideoCapture(self.source, getattr(cv2, "CAP_FFMPEG", 1900), params) if params else cv2.VideoCapture(self.source, getattr(cv2, "CAP_FFMPEG", 1900))
            except Exception:
                cap = cv2.VideoCapture(self.source, getattr(cv2, "CAP_FFMPEG", 1900))
            if (not cap or not cap.isOpened()) and not self.source.lower().startswith(("rtsp://", "http://", "https://")):
                cap = cv2.VideoCapture(self.source)
            if cap and cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.cap = cap
                self.backend_name = "FFMPEG"
                self.connected = True
                self.error = None
                return True
            self.error = f"Akis/Video acilamadi: {self.source}"
            self.connected = False
            return False

    @staticmethod
    def _normalize_frame(frame: np.ndarray) -> np.ndarray:
        """Handles 1-channel B&W/monochrome, 4-channel BGRA, and tiny legacy frames."""
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return frame

    def start(self) -> None:
        self.running = True
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()

    def _reader_loop(self) -> None:
        min_interval = 1.0 / float(self.buffer_fps)
        backoff_sec = 0.5
        last_ok_ts = time.time()

        while self.running:
            if not self.connected or self.cap is None:
                if not self._open_capture():
                    # Self-healing RTSP recovery: exponential backoff capped at 10s
                    time.sleep(backoff_sec)
                    backoff_sec = min(10.0, backoff_sec * 2.0)
                    continue
                backoff_sec = 0.5
                last_ok_ts = time.time()

            ret, raw = self.cap.read()
            now_r = time.time()
            if not ret or raw is None or raw.size == 0:
                # Loop local video files seamlessly
                if not self.source.isdigit() and not self.source.lower().startswith(("rtsp://", "http://", "https://")):
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.03)
                    continue
                # Self-healing Watchdog: trigger reconnect within 2.0s of RTSP/camera freeze
                if (now_r - last_ok_ts) >= 2.0:
                    if self._logger is not None:
                        self._logger.warning("Kamera akisi 2sn dondu, yeniden baglaniyor: %s", redact_secrets(self.source))
                    self.connected = False
                    if self.cap is not None:
                        try:
                            self.cap.release()
                        except Exception as rel_exc:
                            if self._logger is not None:
                                self._logger.warning("Kamera kapatma hatasi: %s", rel_exc)
                        self.cap = None
                    last_ok_ts = now_r
                time.sleep(0.04)
                continue

            backoff_sec = 0.5
            last_ok_ts = now_r
            frame = self._normalize_frame(raw)
            now = now_r

            with self.lock:
                self.frame = frame
                if now - self._last_buf_time >= min_interval:
                    self._last_buf_time = now
                    h, w = frame.shape[:2]
                    if w > 640:
                        small = cv2.resize(frame, (640, max(2, int(h * (640.0 / w)))), interpolation=cv2.INTER_AREA)
                    else:
                        small = frame.copy()
                    self.ring_buffer.append((now, small))
            # Producer-Consumer: overwrite unread older frame so latency stays bounded
            self.latest_queue.put_latest(frame)

    def read(self) -> Optional[np.ndarray]:
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def read_latest(self, timeout: float = 0.02) -> Optional[np.ndarray]:
        """Pop the freshest frame (dropping stale frames); falls back to last frame if needed."""
        fresh = self.latest_queue.get_latest(timeout=timeout)
        if fresh is not None:
            return fresh
        with self.lock:
            return self.frame

    @property
    def dropped_frames(self) -> int:
        return self.latest_queue.dropped

    def snapshot_ring_buffer(self) -> List[np.ndarray]:
        with self.lock:
            return [f.copy() for _, f in self.ring_buffer]

    def snapshot_ring_buffer_before(self, alert_ts: float, pre_seconds: float = 15.0) -> List[Tuple[float, np.ndarray]]:
        """Thread-safe list copy of timestamped pre-event frames (never tears deque!)."""
        cutoff = float(alert_ts) - max(1.0, float(pre_seconds))
        with self.lock:
            return [(ts, f.copy()) for ts, f in self.ring_buffer if cutoff <= ts <= float(alert_ts)]

    def snapshot_ring_buffer_after(self, alert_ts: float) -> List[Tuple[float, np.ndarray]]:
        """Thread-safe list copy of timestamped post-event frames (zero VideoCapture access!)."""
        with self.lock:
            return [(ts, f.copy()) for ts, f in self.ring_buffer if ts > float(alert_ts)]

    def stop(self) -> None:
        self.running = False
        self.latest_queue.close()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.5)
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.connected = False


class ShopliftingDetector:
    """Ghost Detection v2.1.0 AI engine with Motion Gate, Legacy Enhancer, and 10s (5+5s) MP4 Evidence."""

    def __init__(
        self,
        config: DetectorConfig,
        on_alert: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.config = config
        self.on_alert = on_alert
        self._data_dirs = ensure_data_dirs()
        self._logger = get_engine_logger()
        if str(config.alerts_dir or "").strip():
            self.alerts_path = Path(config.alerts_dir)
        else:
            self.alerts_path = self._data_dirs["alerts"]
            self.config.alerts_dir = str(self.alerts_path)
        self.alerts_path.mkdir(parents=True, exist_ok=True)
        self.shelves = self._load_shelves()
        self._yunet = None

        self.face_cascade = None
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        if cascade_cls is not None and hasattr(cv2, "data"):
            try:
                c = cascade_cls(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
                if not c.empty():
                    self.face_cascade = c
            except Exception:
                self.face_cascade = None

        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self._prev_motion_gray: Optional[np.ndarray] = None
        self._motion_cooldown_until = 0.0

        self.model: Any = None
        self.obj_model: Any = None
        self.seg_model: Any = None
        self.pose_model: Any = None
        self._model_loading = False
        self.camera: Optional[LegacyCameraAdapter] = None
        self.slots: List[CameraSlot] = []
        self._active_scene: Optional[StoreScene] = None
        self._active_camera_name = ""
        self._rr = 0
        self._infer_half = False
        self._loaded_model_path: Optional[str] = None
        self.running = False
        self.worker_thread: Optional[threading.Thread] = None

        self._frame_lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._camera_jpegs: Dict[str, bytes] = {}
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._last_jpeg_ts: float = 0.0
        self._active_recordings = 0
        self._render_queue: LatestFrameQueue[Tuple[np.ndarray, Optional[np.ndarray], str]] = LatestFrameQueue()
        self._render_thread: Optional[threading.Thread] = None
        self._io_worker = AsyncTaskWorker(maxsize=64)
        self.clip_queue = ClipRecorderQueue(max_workers=2, max_pending=8)
        self._candidate_obj_model: Any = None
        self._candidate_obj_lock = threading.Lock()
        self._shop_crop_model: Any = None
        self._shop_crop_lock = threading.Lock()
        self._last_stage_log_ts: float = 0.0
        self._last_candidate_ms: float = 0.0
        self._active_propagator: Optional[LightweightBoxPropagator] = None
        self._default_preprocessor = FramePreprocessor(
            max_width=config.preprocess_max_width,
            enable_clahe=config.legacy_enhance,
            enable_denoise=config.denoise,
        )

        self.tracks: Dict[int, PersonTrackState] = {}
        self.stats: Dict[str, Any] = {
            "version": APP_VERSION,
            "running": False,
            "camera_connected": False,
            "fps": 0.0,
            "analyze_fps": 0.0,
            "latency_ms": 0.0,
            "stage_ms": {"oku": 0.0, "tek_ag": 0.0, "aday_ag": 0.0, "jpeg": 0.0},
            "person_count": 0,
            "total_alerts": 0,
            "recording_clips": 0,
            "clip_queue_pending": 0,
            "dropped_frames": 0,
            "model_loaded": False,
            "model_name": config.model_path,
            "alerts_dir": str(self.alerts_path.resolve()),
            "scene_summary": "",
            "camera_count": 1,
            "camera_names": [n for _, n in config.camera_entries()],
            "camera_statuses": [],
            "save_face_crops": bool(config.save_face_crops),
            "infer_backend": "openvino",
            "tracker": "iou",
            "tta_mode": config.tta_mode,
            "nms_iou": config.nms_iou,
            "conf_threshold": config.conf_threshold,
            "shelf_ready": False,
            "error": None,
        }
        self.alerts_history: List[Dict[str, Any]] = []
        self.alert_store: Any = None
        try:
            from alert_store import AlertStore
            self.alert_store = AlertStore(self.alerts_path, max_age_days=14, max_gb=2.0)
            self.alerts_history = self.alert_store.load_recent(100)
            self.stats["total_alerts"] = len(self.alerts_history)
            threading.Thread(target=self.alert_store.cleanup, daemon=True).start()
        except Exception as exc:
            self.alert_store = None
            self._logger.warning("AlertStore acilamadi: %s", exc)
        self._rtmpose: Any = None
        self._pose_backend = os.environ.get("GHOST_POSE_BACKEND", "yolo").strip().lower()
        self.fusion = FusionScorer()
        prof_key, prof_vals = resolve_performance_profile(config.performance_profile)
        self._profile_key = prof_key
        self._heatmap_stride = int(prof_vals.get("heatmap_stride", 2))
        self._heatmap_tick = 0
        self.fall_detector = FallDetector(still_confirm_sec=2.4, cooldown_sec=30.0)
        self.heatmap = StoreHeatmap(grid_w=64, grid_h=36, decay=0.996)
        self._focus_until: Dict[int, float] = {}
        self.on_video_ready: Optional[Callable[[Dict[str, Any]], None]] = None
        self.incidents = IncidentCaseManager(self._data_dirs["config"], self.alerts_path)
        for al in self.alerts_history:
            self.incidents.enrich_alert(al)
        self.temporal_verifier: Any = None
        self.vlm_verifier: Any = None
        self.skeleton_graph = SkeletonGraphTemporalScorer()
        self.calibrator = StoreAutoCalibrator(self._data_dirs["config"], self.alerts_path)
        self.skeleton_clf: Any = type("_NoopStgcn", (), {"available": False, "predict_prob": lambda *a, **k: None})()
        self.multimodal_head: Any = type("_NoopMM", (), {"available": False, "backend": "disabled", "threshold": 0.63, "predict_prob": lambda *a, **k: None})()
        self._aux_loaded_once = False
        self._aux_lock = threading.Lock()
        self.zone_manager = ZoneMaskManager(path=self._data_dirs["config"] / "zones.json")
        self.active_learner = ActiveLearningRecorder(self.alerts_path)
        self.adaptive_thr = AdaptiveThresholdController()
        self.event_bus = EventBusPublisher()
        self.watchdog = StreamWatchdog(stall_timeout_sec=2.0)
        self.load_balancer = HardwareLoadBalancer(base_fps=25.0)
        nb = native_backend_info()
        self.stats["fusion_calibrated"] = self.fusion.calibrated
        self._sync_aux_stats()
        self.stats["performance_profile"] = self._profile_key
        self.stats["focus_zoom_enabled"] = bool(config.focus_zoom_enabled)
        self.stats["fall_detection_enabled"] = bool(config.fall_detection_enabled)
        self.stats["heatmap_enabled"] = bool(config.heatmap_enabled)
        self.stats["multimodal_loaded"] = False
        self.stats["multimodal_backend"] = "single-net-openvino"
        self.stats["native_cpp_dll"] = nb["native_cpp_dll"]
        self.stats["event_bus"] = self.event_bus.backend
        self.stats["adaptive_threshold"] = {}
        self.stats["hardware_telemetry"] = self.load_balancer.sample(force=True)
        self.stats["watchdog_reconnects"] = 0
        self.stats["camera_fps"] = 0.0
        self.stats["blur_score"] = 100.0
        self.stats["blur_warning"] = False
        self.stats["active_learning_saved"] = 0
        self._last_frame_signals: List[Dict[str, Any]] = []
        self._encode_and_store(self._make_placeholder_frame("Kamera aciliyor..."), None, "")

    def _load_aux_brains(self) -> None:
        """Load candidate-triggered 2nd-stage AI models (R(2+1)D-18 INT8 + Multimodal Ensemble + optional ST-GCN).

        Skipped in 'eco' (old-PC) profile so dual-core machines keep minimal RAM/CPU footprint.
        In 'balanced'/'pro', these run ONLY on suspicious/distant candidate tracks (never on idle walkers).
        """
        if self._profile_key == "eco":
            self.temporal_verifier = None
            self.multimodal_head = type("_NoopMM", (), {"available": False, "backend": "eco-disabled", "threshold": 0.63, "predict_prob": lambda *a, **k: None})()
            self.skeleton_clf = type("_NoopStgcn", (), {"available": False, "predict_prob": lambda *a, **k: None})()
            return

        if self.temporal_verifier is None or not getattr(self.temporal_verifier, "available", False):
            try:
                from temporal_verifier import TemporalActionVerifier
                tv = TemporalActionVerifier()
                if tv.available:
                    # Single-view in balanced (~25ms candidate-only), 2-view flip TTA in pro
                    tv.use_tta = (self._profile_key == "pro")
                    self.temporal_verifier = tv
                    self._logger.info("Zamansal eylem modeli yuklendi: %s (emb=%s, tta=%s)", tv.backend, tv.has_embedding, tv.use_tta)
            except Exception as exc:
                self._logger.warning("Zamansal model yuklenemedi: %s", exc)
        else:
            self.temporal_verifier.use_tta = (self._profile_key == "pro")

        if not getattr(self.multimodal_head, "available", False):
            try:
                from multimodal_head import MultimodalActionHead
                mh = MultimodalActionHead()
                if mh.available:
                    self.multimodal_head = mh
                    self._logger.info("Multimodal ensemble yuklendi: %s (thr=%.2f)", mh.backend, mh.threshold)
            except Exception as exc:
                self._logger.warning("Multimodal ensemble yuklenemedi: %s", exc)

        if not getattr(self.skeleton_clf, "available", False):
            try:
                from skeleton_stgcn import SkeletonActionClassifier
                clf = SkeletonActionClassifier()
                if clf.available:
                    self.skeleton_clf = clf
                    self._logger.info("ST-GCN + BiGRU iskelet eylem modeli yuklendi (%s).", clf.backend)
            except Exception:
                pass

    def _sync_aux_stats(self) -> None:
        t_avail = bool(self.temporal_verifier is not None and getattr(self.temporal_verifier, "available", False))
        m_avail = bool(getattr(self.multimodal_head, "available", False))
        s_avail = bool(getattr(self.skeleton_clf, "available", False))
        self.stats["temporal_loaded"] = t_avail
        self.stats["temporal_backend"] = str(getattr(self.temporal_verifier, "backend", "eco-disabled" if self._profile_key == "eco" else "none")) if t_avail else ("eco-disabled" if self._profile_key == "eco" else "none")
        self.stats["multimodal_loaded"] = m_avail
        self.stats["multimodal_backend"] = str(getattr(self.multimodal_head, "backend", "disabled")) if m_avail else ("eco-disabled" if self._profile_key == "eco" else "none")
        self.stats["stgcn_loaded"] = True  # Always active via SkeletonGraphTemporalScorer (+ ONNX ST-GCN when present)
        self.stats["stgcn_backend"] = "onnx+graph" if s_avail else "graph-kinematics"
        self.stats["calibration"] = self.calibrator.summary()

    def _verify_candidate_multimodal(
        self,
        state: PersonTrackState,
        bf: Dict[str, Any],
        now: float,
        s_score: float = 0.0,
        n_score: float = 0.0,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Run candidate-triggered 2nd-stage Temporal R(2+1)D-18 INT8 + Multimodal Ensemble verification."""
        out: Dict[str, Any] = {
            "ran": False,
            "t_label": state.last_temporal_label,
            "t_shop": float(state.last_temporal_prob),
            "t_place": float(max(state.temp_place_hist)) if state.temp_place_hist else 0.0,
            "t_norm": float(min(state.temp_norm_hist)) if state.temp_norm_hist else 1.0,
            "mm_prob": None,
            "mm_thr": float(getattr(self.multimodal_head, "threshold", 0.63)),
            "veto_placing": False,
        }
        if self._profile_key == "eco":
            return out
        if not self._aux_loaded_once:
            with self._aux_lock:
                if not self._aux_loaded_once:
                    self._load_aux_brains()
                    self._sync_aux_stats()
                    self._aux_loaded_once = True
        if self.temporal_verifier is None or not getattr(self.temporal_verifier, "available", False):
            return out
        if len(state.crop_tube) < 6:
            return out

        min_interval = 0.65 if self._profile_key == "pro" else 0.95
        if not force and state.last_temporal_ts > 0.0 and (now - state.last_temporal_ts) < min_interval:
            # Return cached recent verdict without re-running ONNX
            out["mm_prob"] = state.last_multimodal_prob if state.last_multimodal_prob > 0.0 else None
            out["veto_placing"] = bool(out["t_place"] >= 0.62 and out["t_shop"] < 0.28)
            return out

        state.last_temporal_ts = now
        res = self.temporal_verifier.predict_with_embedding(list(state.crop_tube))
        if res is None:
            return out

        t_label, t_shop, t_map, emb_512 = res
        t_norm = float(t_map.get("normal", 1.0 - t_shop))
        t_place = float(t_map.get("placing", 0.0))
        state.last_temporal_label = str(t_label)
        state.last_temporal_prob = float(t_shop)
        state.temp_shop_hist.append(float(t_shop))
        state.temp_norm_hist.append(t_norm)
        state.temp_place_hist.append(t_place)
        if emb_512 is not None:
            state.last_emb_512 = emb_512

        # Always compute ultra-fast (<0.35 ms) skeleton temporal graph score; blend ONNX ST-GCN if present
        seq = state.behavior.build_skeleton_tensor()
        sg_res = self.skeleton_graph.analyze_sequence(seq)
        stgcn_p = float(sg_res["prob"])
        if getattr(self.skeleton_clf, "available", False):
            sp = self.skeleton_clf.predict_prob(seq, use_flip_tta=(self._profile_key == "pro"))
            if sp is not None:
                stgcn_p = 0.55 * float(sp) + 0.45 * stgcn_p

        # Build exact 29 tabular features for Temperature-Scaled Multimodal Ensemble
        shops_h = list(state.yolo_shop_hist) or [float(s_score)]
        norms_h = list(state.yolo_norm_hist) or [float(n_score)]
        susps_h = list(state.yolo_susp_hist) or [0.0]
        pc_h = list(state.pose_conceal_hist) or [0.0]
        s_sorted = sorted(shops_h, reverse=True)
        tab_feats = {
            "yolo_shop_peak": float(s_sorted[0]),
            "yolo_shop_top3": float(np.mean(s_sorted[:3])),
            "yolo_shop_ema": float(state.signals.shop_ema),
            "yolo_shop_mean": float(np.mean(shops_h)),
            "yolo_shop_ratio35": float(np.mean([1.0 if v >= 0.35 else 0.0 for v in shops_h])),
            "yolo_shop_ratio55": float(np.mean([1.0 if v >= 0.55 else 0.0 for v in shops_h])),
            "yolo_susp_max": float(max(susps_h)),
            "yolo_norm_mean": float(np.mean(norms_h)),
            "yolo_margin": float(s_sorted[0] - np.mean(norms_h)),
            "pose_conceal_ratio": float(np.mean([1.0 if v >= 0.5 else 0.0 for v in pc_h])),
            "pose_conceal_max": float(max(pc_h)),
            "pose_reach_to_tuck": float(state.signals.reach_to_tuck_score),
            "pose_retract_speed": float(state.signals.retract_speed_peak),
            "pose_torso_lean": 0.0,
            "pose_pocket_dwell": float(state.signals.pocket_dwell_after_reach),
            "body_speed": float(bf.get("body_speed", 0.0)),
            "pocket_entries": float(bf.get("pocket_entries", 0.0)),
            "pocket_dwell_max": float(bf.get("pocket_dwell_max", 0.0)),
            "hand_pocket_closeness": float(bf.get("hand_pocket_closeness", 0.0)),
            "item_disappeared": float(bf.get("item_disappeared", 0.0)),
            "hand_appear_delta": float(bf.get("hand_appear_delta", 0.0)),
            "mask_area_delta": float(bf.get("mask_area_delta", 0.0)),
            "garment_coat_max": float(state.garment_coat_max),
            "garment_pants_max": float(state.garment_pants_max),
            "garment_bag_max": float(state.garment_bag_max),
            "temp_shop_max": float(max(state.temp_shop_hist)),
            "temp_shop_mean": float(np.mean(state.temp_shop_hist)),
            "temp_normal_min": float(min(state.temp_norm_hist)),
            "temp_placing_max": float(max(state.temp_place_hist)),
        }

        mm_prob = None
        if getattr(self.multimodal_head, "available", False) and state.last_emb_512 is not None:
            mm_prob = self.multimodal_head.predict_prob(state.last_emb_512, tab_feats, stgcn_p)
            if mm_prob is not None:
                state.last_multimodal_prob = float(mm_prob)

        # Sensitivity-adjusted + store-local calibrated multimodal threshold
        base_thr = float(getattr(self.multimodal_head, "threshold", 0.63))
        if self.config.sensitivity <= 0.55:
            eff_thr = min(0.85, base_thr + 0.08)
        elif self.config.sensitivity >= 0.75:
            eff_thr = max(0.45, base_thr - 0.08)
        else:
            eff_thr = base_thr
        eff_thr = max(0.42, min(0.88, eff_thr + self.calibrator.get_threshold_offset(self._active_camera_name)))

        out.update({
            "ran": True,
            "t_label": str(t_label),
            "t_shop": float(t_shop),
            "t_place": t_place,
            "t_norm": t_norm,
            "mm_prob": mm_prob,
            "mm_thr": eff_thr,
            "skel_prob": stgcn_p,
            "veto_placing": bool(t_place >= 0.62 and t_shop < 0.28),
        })
        return out

    def _refine_distant_person_pose(
        self,
        raw_frame: np.ndarray,
        work_shape: Tuple[int, int],
        bbox: Tuple[int, int, int, int],
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Auto Full-Res Person-Zoom (Oxania/Veesion style): crop small/distant person directly
        from original 1080p/720p raw_frame, run OpenVINO pose at crisp detail, map keypoints back."""
        if self.model is None or raw_frame is None or raw_frame.size == 0:
            return None, None
        fh_w, fw_w = work_shape
        rh, rw = raw_frame.shape[:2]
        if fw_w <= 1 or fh_w <= 1 or rw <= 16 or rh <= 16:
            return None, None

        sx = rw / float(fw_w)
        sy = rh / float(fh_w)
        x1, y1, x2, y2 = bbox
        bw, bh = max(8.0, float(x2 - x1)), max(8.0, float(y2 - y1))
        pad_x, pad_y = bw * 0.35, bh * 0.25
        rx1 = max(0, int((x1 - pad_x) * sx))
        ry1 = max(0, int((y1 - pad_y) * sy))
        rx2 = min(rw, int((x2 + pad_x) * sx))
        ry2 = min(rh, int((y2 + pad_y) * sy))
        crop = raw_frame[ry1:ry2, rx1:rx2]
        if crop.size == 0 or crop.shape[0] < 32 or crop.shape[1] < 24:
            return None, None
        try:
            from fast_backend import predict
            res = predict(self.model, [crop], min(320, self.config.imgsz), 0.20, self._infer_half, iou=0.50, agnostic_nms=True)
            if not res or res[0].keypoints is None or res[0].keypoints.xy is None or len(res[0].keypoints.xy) == 0:
                return None, None
            kps_all = res[0].keypoints.xy.cpu().numpy()
            kcf_all = res[0].keypoints.conf.cpu().numpy() if res[0].keypoints.conf is not None else np.ones(kps_all.shape[:2], dtype=np.float32)
            # Pick person closest to center of crop
            ccx, ccy = crop.shape[1] * 0.5, crop.shape[0] * 0.5
            best_idx = 0
            if res[0].boxes is not None and len(res[0].boxes) > 1:
                bxy = res[0].boxes.xyxy.cpu().numpy()
                best_idx = int(np.argmin([((b[0] + b[2]) * 0.5 - ccx) ** 2 + ((b[1] + b[3]) * 0.5 - ccy) ** 2 for b in bxy]))
            kps_c = kps_all[best_idx].copy()
            kcf_c = kcf_all[best_idx].copy()
            # Map crop pixel coordinates back to work_frame coordinates
            kps_c[:, 0] = (kps_c[:, 0] + rx1) / sx
            kps_c[:, 1] = (kps_c[:, 1] + ry1) / sy
            return kps_c, kcf_c
        except Exception:
            return None, None

    def _shelf_path(self) -> Path:
        return self._data_dirs["config"] / "shelves.json"

    def _load_shelves(self) -> Dict[str, Any]:
        path = self._shelf_path()
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        raw = data.get("cameras", {}) if isinstance(data, dict) else {}
        out: Dict[str, Any] = {}
        if isinstance(raw, dict):
            for name, roi in raw.items():
                if isinstance(roi, (list, tuple)) and len(roi) == 4 and all(isinstance(v, (int, float)) for v in roi):
                    out[str(name)] = [float(v) for v in roi]
                elif isinstance(roi, (list, tuple)) and len(roi) >= 3 and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in roi):
                    out[str(name)] = [[float(p[0]), float(p[1])] for p in roi]
        return out

    def _save_shelves(self) -> None:
        self._shelf_path().write_text(
            json.dumps({"cameras": self.shelves}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def set_shelf(self, camera_name: str, roi: Tuple[float, float, float, float]) -> None:
        name = (camera_name or "").strip() or "Kamera 1"
        x1, x2 = sorted((max(0.0, min(1.0, float(roi[0]))), max(0.0, min(1.0, float(roi[2])))))
        y1, y2 = sorted((max(0.0, min(1.0, float(roi[1]))), max(0.0, min(1.0, float(roi[3])))))
        if x2 - x1 < 0.02 or y2 - y1 < 0.02:
            return
        self.shelves[name] = [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
        self._save_shelves()
        self.stats["shelf_ready"] = True

    def set_shelf_polygon(self, camera_name: str, points: List[Tuple[float, float]]) -> None:
        """Save a normalized polygon [(x, y), ...] for angled perspective store shelves."""
        if len(points) < 3:
            return
        name = (camera_name or "").strip() or "Kamera 1"
        clean = [[round(max(0.0, min(1.0, float(x))), 4), round(max(0.0, min(1.0, float(y))), 4)] for x, y in points]
        self.shelves[name] = clean
        self._save_shelves()
        self.stats["shelf_ready"] = True

    def shelf_polygon_pixels(self, camera_name: str, fw: int, fh: int) -> Optional[np.ndarray]:
        roi = self.shelves.get(camera_name)
        if not roi:
            return None
        if len(roi) >= 3 and isinstance(roi[0], (list, tuple)):
            pts = np.array([[int(p[0] * fw), int(p[1] * fh)] for p in roi], dtype=np.int32)
            return pts
        return None

    def shelf_pixels(self, camera_name: str, fw: int, fh: int) -> Optional[Tuple[int, int, int, int]]:
        roi = self.shelves.get(camera_name)
        if not roi:
            return None
        if len(roi) >= 3 and isinstance(roi[0], (list, tuple)):
            xs = [float(p[0]) for p in roi]
            ys = [float(p[1]) for p in roi]
            if max(xs) - min(xs) < 0.02 or max(ys) - min(ys) < 0.02:
                return None
            return (int(min(xs) * fw), int(min(ys) * fh), int(max(xs) * fw), int(max(ys) * fh))
        x1, y1, x2, y2 = roi
        if x2 - x1 < 0.02 or y2 - y1 < 0.02:
            return None
        return (int(x1 * fw), int(y1 * fh), int(x2 * fw), int(y2 * fh))

    def _point_in_shelf(self, camera_name: str, fw: int, fh: int, x: float, y: float, shelf_roi: Tuple[int, int, int, int]) -> bool:
        poly = self.shelf_polygon_pixels(camera_name, fw, fh)
        if poly is not None:
            return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0
        rx1, ry1, rx2, ry2 = shelf_roi
        return rx1 <= x <= rx2 and ry1 <= y <= ry2

    def _load_yunet(self) -> None:
        if self._yunet is not None or not hasattr(cv2, "FaceDetectorYN"):
            return
        path = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"
        if not path.is_file():
            return
        try:
            self._yunet = cv2.FaceDetectorYN.create(str(path), "", (320, 320), 0.6, 0.3, 5000)
        except Exception:
            self._yunet = None

    def _load_models_async(self) -> None:
        if self._model_loading:
            return
        self._model_loading = True
        try:
            cores = max(1, (os.cpu_count() or 2) - 1)
            cv2.setNumThreads(cores)
            from fast_backend import load_yolo, predict, resolve_weights

            # Single live network at imgsz=320 (OpenVINO LATENCY, single stream, threads = cores - 1).
            # Heavy aux models (seg, obj, temporal, ST-GCN, multimodal) are NOT loaded at startup.
            target_sz = int(self.config.imgsz or 320)
            chosen_path = self.config.model_path
            _, chk_bk, _ = resolve_weights(chosen_path, target_imgsz=target_sz)
            if chk_bk == "missing":
                for fb in ("yolov8n-pose.pt", "shoplifting_model.pt"):
                    _, fb_bk, _ = resolve_weights(fb, target_imgsz=target_sz)
                    if fb_bk != "missing":
                        chosen_path = fb
                        break

            self._logger.info("Tek ag modeli yukleniyor: %s (imgsz=%d)", chosen_path, target_sz)
            self.model, loaded, backend, half = load_yolo(chosen_path, target_imgsz=target_sz)
            if getattr(self.model, "task", "") == "pose":
                self.config.mode = "pose"
            self._infer_half = backend == "pytorch" and half
            self._loaded_model_path = self.config.model_path
            dummy = np.zeros((target_sz, target_sz, 3), dtype=np.uint8)
            t_w = time.perf_counter()
            predict(self.model, [dummy], target_sz, 0.35, self._infer_half)
            warm_ms = (time.perf_counter() - t_w) * 1000.0
            self.stats["model_loaded"] = True
            self.stats["model_name"] = Path(loaded).name
            self.stats["infer_backend"] = f"{backend}-320"
            self.stats["error"] = None
            self.obj_model = None
            self.seg_model = None
            self.pose_model = self.model if getattr(self.model, "task", "") == "pose" else None
            self._logger.info("Tek ag hazir: %s (backend=%s, task=%s, isinma=%.1f ms)", Path(loaded).name, backend, getattr(self.model, "task", "detect"), warm_ms)
        except Exception as exc:
            err_msg = f"Model yukleme hatasi: {exc}"
            self.stats["error"] = err_msg
            self._logger.error("%s", err_msg)
        finally:
            self._model_loading = False

    def _run_candidate_crop_check(
        self,
        frame: np.ndarray,
        wrist_xy: Optional[Tuple[int, int]],
        bbox: Tuple[int, int, int, int],
    ) -> Dict[str, Any]:
        """Second network runs ONCE on candidate ONLY: 160x160 crop around wrist's last outside pos."""
        t0 = time.perf_counter()
        if wrist_xy is None:
            return {"phone": False, "bag_box": None, "ms": 0.0}
        with self._candidate_obj_lock:
            if self._candidate_obj_model is None:
                try:
                    from fast_backend import load_yolo

                    self._candidate_obj_model, _, bk, _ = load_yolo(self.config.object_model_path, target_imgsz=160)
                    self._logger.info("Aday 2. ag (160px) ilk kez yuklendi: %s", bk)
                except Exception as exc:
                    self._logger.warning("Aday 2. ag yuklenemedi: %s", exc)
                    self._candidate_obj_model = False
        if not self._candidate_obj_model:
            return {"phone": False, "bag_box": None, "ms": 0.0}

        fh, fw = frame.shape[:2]
        wx, wy = int(wrist_xy[0]), int(wrist_xy[1])
        half = 80  # 160x160 crop around last outside wrist
        cx1, cy1 = max(0, wx - half), max(0, wy - half)
        cx2, cy2 = min(fw, wx + half), min(fh, wy + half)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
            return {"phone": False, "bag_box": None, "ms": 0.0}

        phone_found = False
        bag_box: Optional[Tuple[int, int, int, int]] = None
        try:
            target_cls = sorted(COCO_RETAIL_ITEMS | {COCO_CELL_PHONE})
            res = self._candidate_obj_model.predict(crop, imgsz=160, conf=0.25, classes=target_cls, verbose=False)
            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                oxy = res[0].boxes.xyxy.cpu().numpy()
                ocl = res[0].boxes.cls.cpu().numpy().astype(int)
                for ob, ol in zip(oxy, ocl):
                    if int(ol) == COCO_CELL_PHONE:
                        phone_found = True
                    elif int(ol) in COCO_BAG_CLASSES and bag_box is None:
                        bag_box = (int(ob[0]) + cx1, int(ob[1]) + cy1, int(ob[2]) + cx1, int(ob[3]) + cy1)
        except Exception as exc:
            self._logger.warning("Aday 160px kirpinti hatasi: %s", exc)

        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self._last_candidate_ms = ms
        return {"phone": phone_found, "bag_box": bag_box, "ms": ms}

    def _run_shop_crop_check(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Tuple[float, float, float]:
        """Rule 2: run shoplifting OpenVINO model ONLY on 2x expanded crop of small/occluded-wrist person."""
        t0 = time.perf_counter()
        with self._shop_crop_lock:
            if self._shop_crop_model is None:
                try:
                    from fast_backend import load_yolo

                    self._shop_crop_model, _, bk, _ = load_yolo("shoplifting_model.pt", target_imgsz=320)
                    self._logger.info("Kucuk/uzak kisi shoplifting 2x kirpinti modeli yuklendi: %s", bk)
                except Exception as exc:
                    self._logger.warning("Shoplifting 2x kirpinti modeli yuklenemedi: %s", exc)
                    self._shop_crop_model = False
        if not self._shop_crop_model:
            return 0.0, 0.0, 0.0

        fh, fw = frame.shape[:2]
        ex1, ey1, ex2, ey2 = expand_box_2x(bbox, fw, fh)
        crop = frame[ey1:ey2, ex1:ex2]
        if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
            return 0.0, 0.0, 0.0

        shop_score = 0.0
        normal_score = 0.0
        try:
            res = self._shop_crop_model.predict(crop, imgsz=320, conf=0.15, iou=0.45, verbose=False)
            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                confs = res[0].boxes.conf.cpu().numpy()
                clss = res[0].boxes.cls.cpu().numpy().astype(int)
                names = res[0].names or {0: "normal", 1: "suspicious", 2: "shoplifting"}
                for cf, cl in zip(confs, clss):
                    cname = str(names.get(int(cl), "")).lower()
                    val = float(cf)
                    if "normal" in cname or cname.startswith("not_"):
                        if val > normal_score:
                            normal_score = val
                    elif "shoplifting" in cname or "suspicious" in cname or int(cl) in (1, 2):
                        if val > shop_score:
                            shop_score = val
        except Exception as exc:
            self._logger.warning("Shoplifting 2x kirpinti cikarim hatasi: %s", exc)
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self._last_candidate_ms = ms
        return shop_score, normal_score, ms

    def start(self) -> bool:
        if self.running:
            self.stop()

        # One reader thread per camera. Inference is shared and round-robin.
        self.slots = []
        for source, name in self.config.camera_entries():
            cam = LegacyCameraAdapter(
                source,
                pre_seconds=self.config.clip_pre_seconds,
                buffer_fps=self.config.clip_fps,
                logger=self._logger,
            )
            cam.start()
            pre = FramePreprocessor(
                max_width=self.config.preprocess_max_width,
                enable_clahe=self.config.legacy_enhance,
                enable_denoise=self.config.denoise,
            )
            self.slots.append(CameraSlot(source=source, name=name, camera=cam, preprocessor=pre))
        self.camera = self.slots[0].camera if self.slots else None
        self.stats["camera_count"] = len(self.slots)
        self.stats["camera_names"] = [s.name for s in self.slots]
        self.stats["save_face_crops"] = bool(self.config.save_face_crops)
        self._logger.info("Motor baslatildi (v%s) | kameralar=%s", APP_VERSION, [s.name for s in self.slots])
        self.stats["tracker"] = self.slots[0].tracker.backend if self.slots else "iou"
        self.stats["tta_mode"] = self.config.tta_mode
        self.stats["nms_iou"] = self.config.nms_iou
        self.stats["conf_threshold"] = self.config.conf_threshold
        self._load_yunet()

        # Non-blocking AI model loading
        if self.model is None or self._loaded_model_path != self.config.model_path:
            self.stats["model_loaded"] = False
            threading.Thread(target=self._load_models_async, daemon=True).start()

        self.tracks.clear()
        self._prev_motion_gray = None
        self._render_queue = LatestFrameQueue()
        self._io_worker = AsyncTaskWorker(maxsize=64)
        self._io_worker.start()
        self.running = True
        self.stats["running"] = True
        self._render_thread = threading.Thread(target=self._render_loop, daemon=True)
        self._render_thread.start()
        self.worker_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.worker_thread.start()
        return True

    def stop(self) -> None:
        self.running = False
        self.stats["running"] = False
        self._render_queue.close()
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)
        if self._render_thread and self._render_thread.is_alive():
            self._render_thread.join(timeout=1.5)
        self._io_worker.stop(timeout=1.5)
        for slot in self.slots:
            slot.camera.stop()
        self.slots = []
        self.camera = None
        self.event_bus.close()
        self.clip_queue.stop()
        self.stats["camera_connected"] = False
        self.stats["camera_count"] = 0
        self._logger.info("Motor durduruldu.")

    def update_config(self, new_config: DetectorConfig) -> bool:
        restart_needed = (
            new_config.source != self.config.source
            or new_config.extra_cameras != self.config.extra_cameras
            or new_config.model_path != self.config.model_path
            or new_config.mode != self.config.mode
            or new_config.camera_name != self.config.camera_name
        )
        self.config = new_config
        prof_key, prof_vals = resolve_performance_profile(new_config.performance_profile)
        prof_changed = (prof_key != self._profile_key)
        self._profile_key = prof_key
        self._heatmap_stride = int(prof_vals.get("heatmap_stride", 2))
        if prof_changed:
            self._load_aux_brains()
        self._sync_aux_stats()
        self.stats["save_face_crops"] = bool(new_config.save_face_crops)
        self.stats["performance_profile"] = self._profile_key
        self.stats["focus_zoom_enabled"] = bool(new_config.focus_zoom_enabled)
        self.stats["fall_detection_enabled"] = bool(new_config.fall_detection_enabled)
        self.stats["heatmap_enabled"] = bool(new_config.heatmap_enabled)
        self.stats["camera_names"] = [n for _, n in new_config.camera_entries()]
        if restart_needed and self.running:
            self._logger.info("Ayar degisikligi ile kameralar yeniden baslatiliyor.")
            return self.start()
        return True

    def get_camera_names(self) -> List[str]:
        return [s.name for s in self.slots] if self.slots else [n for _, n in self.config.camera_entries()]

    def get_latest_jpeg(self, camera_name: Optional[str] = None) -> Optional[bytes]:
        with self._frame_lock:
            if camera_name and camera_name.strip().lower() not in ("", "all", "tumu"):
                cam_jpg = self._camera_jpegs.get(camera_name.strip())
                if cam_jpg:
                    return cam_jpg
            return self._latest_jpeg

    def trigger_test_alert(self) -> Dict[str, Any]:
        with self._frame_lock:
            frame = None if self._latest_raw_frame is None else self._latest_raw_frame.copy()

        if frame is None:
            frame = np.full((540, 960, 3), (24, 30, 44), dtype=np.uint8)
            cv2.rectangle(frame, (310, 60), (650, 500), (0, 0, 255), 3)
            cv2.putText(frame, "TEST SUPHELI GORUNTUSU", (315, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
            bbox = (310, 60, 650, 500)
        else:
            h, w = frame.shape[:2]
            bbox = (int(w * 0.25), int(h * 0.08), int(w * 0.75), int(h * 0.94))

        return self._emit_alert(
            frame=frame,
            bbox=bbox,
            confidence=0.95,
            reason=ALERT_MESSAGE,
            track_id=999,
        )

    def _make_placeholder_frame(self, message: str) -> np.ndarray:
        canvas = np.full((480, 854, 3), (14, 18, 30), dtype=np.uint8)
        cv2.putText(canvas, "GHOST DETECTION PRO", (245, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (80, 200, 255), 2)
        cv2.putText(canvas, message, (180, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 210, 225), 2)
        return canvas

    def _enhance_legacy_frame(self, frame: np.ndarray, preprocessor: Optional[FramePreprocessor] = None) -> np.ndarray:
        """Reusable-buffer preprocessing: standardize size, denoise noisy CCTV, CLAHE luminance."""
        if not self.config.legacy_enhance and not self.config.denoise:
            return frame
        pre = preprocessor or self._default_preprocessor
        return pre.process(frame)

    def _has_motion(self, frame: np.ndarray, slot: CameraSlot) -> bool:
        """ROI-aware Sleep/Wake motion gate (< 0.4ms): ignores masked/excluded zones so AI stays asleep."""
        if not self.config.motion_gate:
            return True
        now = time.time()
        gray = slot.preprocessor.downsampled_gray(frame)
        if slot.prev_motion_gray is None:
            slot.prev_motion_gray = gray.copy()
            slot.motion_until = now + 3.0
            return True
        diff = cv2.absdiff(slot.prev_motion_gray, gray)
        np.copyto(slot.prev_motion_gray, gray)

        # Mask out excluded (staff/cashier/street) polygons so non-retail motion never wakes AI models
        gh, gw = diff.shape[:2]
        cam_zones = self.zone_manager.zones.get(slot.name, {})
        excl_polys = cam_zones.get("exclude") or []
        if excl_polys:
            for poly in excl_polys:
                if len(poly) >= 3:
                    pts = np.array([[int(p[0] * gw), int(p[1] * gh)] for p in poly], dtype=np.int32)
                    cv2.fillPoly(diff, [pts], 0)

        changed = int(np.count_nonzero(diff > 18))
        if changed > 120:  # ~0.6% of active ROI pixels moved
            slot.motion_until = now + 2.5
            return True
        return now < slot.motion_until

    def _render_loop(self) -> None:
        """Consumer stage: JPEG encoding off inference thread, capped at <=10 JPEG/s, quality=60."""
        while self.running:
            item = self._render_queue.get_latest(timeout=0.1)
            if item is None:
                continue
            now_r = time.time()
            wait_s = 0.10 - (now_r - self._last_jpeg_ts)
            if wait_s > 0.005:
                time.sleep(min(wait_s, 0.095))
                newer = self._render_queue.get_latest(timeout=0.0)
                if newer is not None:
                    item = newer
            annotated, raw, updated_cam = item
            self._encode_and_store(annotated, raw, updated_cam)
            self._last_jpeg_ts = time.time()

    def _submit_render(self, annotated: np.ndarray, raw: Optional[np.ndarray], updated_cam: str = "") -> None:
        if self._render_thread is not None and self._render_thread.is_alive():
            self._render_queue.put_latest((annotated, raw, updated_cam))
        else:
            self._encode_and_store(annotated, raw, updated_cam)

    def _scene_summary(self) -> str:
        return ""

    @staticmethod
    def _cap_preview(frame: np.ndarray, max_w: int = 960) -> np.ndarray:
        h, w = frame.shape[:2]
        if w > max_w:
            return cv2.resize(frame, (max_w, max(2, int(h * (max_w / float(w))))), interpolation=cv2.INTER_AREA)
        return frame.copy()

    def get_camera_statuses(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for s in self.slots:
            out.append(
                {
                    "name": s.name,
                    "source": redact_secrets(s.source),
                    "connected": bool(s.camera.connected),
                    "status": "Bagli" if s.camera.connected else "Gelmiyor",
                    "error": s.camera.error or "",
                }
            )
        return out

    def retry_camera(self, camera_name: str) -> bool:
        for s in self.slots:
            if s.name == camera_name or not camera_name:
                s.camera.connected = False
                return True
        return False

    def _compose_views(self) -> np.ndarray:
        views: List[np.ndarray] = []
        for slot in self.slots:
            if slot.last_view is not None:
                tile = slot.last_view
            else:
                tile = self._make_placeholder_frame(slot.name)
            tagged = tile.copy()
            cv2.rectangle(tagged, (0, 0), (min(tagged.shape[1], 360), 28), (12, 16, 28), -1)
            cv2.putText(tagged, slot.name, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 240, 255), 1)
            views.append(tagged)
        if not views:
            return self._make_placeholder_frame("Kamera sinyali bekleniyor...")
        if len(views) == 1:
            return views[0]
        cols = 2
        rows = (len(views) + cols - 1) // cols
        thumb_w = 640
        thumbs: List[np.ndarray] = []
        for view in views:
            h, w = view.shape[:2]
            thumb_h = max(1, int(thumb_w * h / max(1, w)))
            thumbs.append(cv2.resize(view, (thumb_w, thumb_h)))
        row_h = max(im.shape[0] for im in thumbs)
        canvas = np.full((row_h * rows, thumb_w * cols, 3), (14, 18, 30), dtype=np.uint8)
        for i, im in enumerate(thumbs):
            r, c = divmod(i, cols)
            y, x = r * row_h, c * thumb_w
            canvas[y:y + im.shape[0], x:x + im.shape[1]] = im
        return canvas

    def _process_loop(self) -> None:
        fps_timer = time.time()
        preview_counter = 0
        analyze_counter = 0

        while self.running:
            self.stats["camera_count"] = len(self.slots)
            self.stats["camera_connected"] = any(slot.camera.connected for slot in self.slots)
            self.stats["camera_statuses"] = self.get_camera_statuses()
            self.stats["recording_clips"] = self.clip_queue.active_count
            self.stats["clip_queue_pending"] = self.clip_queue.pending_count
            err = next((slot.camera.error for slot in self.slots if slot.camera.error and not slot.camera.connected), None)
            if err and not self.stats["camera_connected"]:
                self.stats["error"] = err
            elif self.stats["camera_connected"] and self.stats["model_loaded"]:
                self.stats["error"] = None

            if not self.slots:
                self._encode_and_store(self._make_placeholder_frame("Kamera tanimli degil"), None, "")
                time.sleep(0.1)
                continue

            if self.model is None:
                for slot in self.slots:
                    raw = slot.camera.read_latest(timeout=0.01) if slot.camera.connected else None
                    if raw is None:
                        continue
                    preview = self._cap_preview(raw, 960)
                    cv2.putText(preview, "AI Modeli Hazirlaniyor...", (18, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 215, 255), 2)
                    slot.last_view = preview
                self._submit_render(self._compose_views(), None, self.slots[0].name if self.slots else "")
                time.sleep(0.03)
                continue

            step = max(1, int(self.config.process_every_n))
            hw_snap = self.load_balancer.sample()
            self.stats["hardware_telemetry"] = hw_snap
            self.stats["watchdog_reconnects"] = self.watchdog.summary()["total_reconnects"]
            now_loop = time.time()

            # Round-robin multi-camera: at most ONE camera runs the neural network per tick!
            active_idx = self._rr % len(self.slots)
            self._rr += 1

            t_read0 = time.perf_counter()
            chosen_due: Optional[Tuple[CameraSlot, np.ndarray, np.ndarray]] = None
            saw_frame = False
            updated_cam_name = ""

            for cam_prio, slot in enumerate(self.slots):
                if not slot.camera.connected:
                    if self.watchdog.check_needs_reconnect(slot.name, now_loop):
                        self._logger.warning("Kamera koptu / yeniden baglaniyor: %s", slot.name)
                        self.event_bus.publish("watchdog", {"camera": slot.name, "status": "reconnecting"})
                    continue

                frame = slot.camera.read_latest(timeout=0.012 if len(self.slots) == 1 else 0.003)
                if frame is None:
                    if self.watchdog.check_needs_reconnect(slot.name, now_loop):
                        self._logger.warning("Kamera akisi dondu, yeniden baglaniyor: %s", slot.name)
                        self.event_bus.publish("watchdog", {"camera": slot.name, "status": "stalled_reconnect"})
                    continue

                self.watchdog.heartbeat(slot.name, now_loop)
                saw_frame = True
                self.camera = slot.camera
                slot.frame_idx += 1

                # Lightweight load-balanced step using measured real latency (never assumes 30 FPS)
                cam_step = step
                if hw_snap.get("throttled") and cam_prio > 0:
                    cam_step = max(step, step + 1)

                is_round_robin_turn = (len(self.slots) == 1) or (cam_prio == active_idx)
                want_analyze = is_round_robin_turn and (slot.frame_idx % cam_step == 0)

                if not want_analyze:
                    # Zero full-res copy: downscale directly to <=960px preview & carry last boxes
                    preview = self._cap_preview(frame, 960)
                    fh_p, fw_p = preview.shape[:2]
                    self._active_camera_name = slot.name
                    self._draw_shelf(preview, self.shelf_pixels(slot.name, fw_p, fh_p))
                    self.zone_manager.draw(preview, slot.name)
                    carried = slot.propagator.propagate(now_loop, fw_p, fh_p)
                    for item in carried:
                        bx1, by1, bx2, by2 = item["bbox"]
                        col = item["color"]
                        cv2.rectangle(preview, (bx1, by1), (bx2, by2), col, 3 if item["confirmed"] else 2)
                        cv2.putText(preview, item["label"], (bx1, max(20, by1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
                    slot.last_view = preview
                    if not updated_cam_name:
                        updated_cam_name = slot.name
                    continue

                # Preview-sized frame (<=960px) used for motion gate + single-net analysis
                work_frame = self._cap_preview(frame, 960)
                if not self._has_motion(work_frame, slot):
                    slot.propagator.clear()
                    slot.person_count = 0
                    fh_w, fw_w = work_frame.shape[:2]
                    self._active_camera_name = slot.name
                    self._draw_shelf(work_frame, self.shelf_pixels(slot.name, fw_w, fh_w))
                    self.zone_manager.draw(work_frame, slot.name)
                    slot.last_view = work_frame
                    updated_cam_name = slot.name
                    continue
                chosen_due = (slot, frame, work_frame)
                updated_cam_name = slot.name

            oku_ms = round((time.perf_counter() - t_read0) * 1000.0, 1)

            if not saw_frame:
                self._submit_render(
                    self._make_placeholder_frame(self.stats.get("error") or "Kamera sinyali bekleniyor (USB / RTSP)..."),
                    None,
                    "",
                )
                time.sleep(0.05)
                continue

            raw_keep: Optional[np.ndarray] = None
            tek_ag_ms = 0.0
            self._last_candidate_ms = 0.0
            if chosen_due is not None:
                from fast_backend import predict

                slot, raw, work_frame = chosen_due
                t_net0 = time.perf_counter()
                results = predict(
                    self.model,
                    [work_frame],
                    self.config.imgsz,
                    self.config.conf_threshold,
                    self._infer_half,
                    iou=self.config.nms_iou,
                    agnostic_nms=self.config.agnostic_nms,
                )
                tek_ag_ms = round((time.perf_counter() - t_net0) * 1000.0, 1)
                self.tracks = slot.tracks
                self.camera = slot.camera
                self._active_scene = slot.scene
                self._active_camera_name = slot.name
                self._active_propagator = slot.propagator
                slot.last_view = self._analyze_frame(work_frame, slot.tracker, results[0] if results else None, raw_frame=raw)
                slot.person_count = int(self.stats.get("person_count") or 0)
                raw_keep = raw
                analyze_counter += 1
                self.stats["latency_ms"] = tek_ag_ms

            self.stats["person_count"] = sum(s.person_count for s in self.slots)
            self.stats["dropped_frames"] = sum(s.camera.dropped_frames for s in self.slots) + self._render_queue.dropped
            self.stats["stage_ms"]["oku"] = oku_ms
            if chosen_due is not None:
                self.stats["stage_ms"]["tek_ag"] = tek_ag_ms
                self.stats["stage_ms"]["aday_ag"] = self._last_candidate_ms

            preview_counter += 1
            now = time.time()
            dt_fps = now - fps_timer
            if dt_fps >= 1.0:
                self.stats["fps"] = round(preview_counter / dt_fps, 1)
                self.stats["analyze_fps"] = round(analyze_counter / dt_fps, 1)
                preview_counter = 0
                analyze_counter = 0
                fps_timer = now

            if (now - self._last_stage_log_ts) >= 30.0:
                self._last_stage_log_ts = now
                st_ms = self.stats["stage_ms"]
                self._logger.info(
                    "asama sureleri (ms): oku=%.1f tek-ag=%.1f aday-ag=%.1f jpeg=%.1f | onizleme=%.1f fps analiz=%.1f fps | kayit kuyrugu aktif=%d bekleyen=%d",
                    st_ms["oku"], st_ms["tek_ag"], st_ms["aday_ag"], st_ms["jpeg"],
                    self.stats["fps"], self.stats["analyze_fps"],
                    self.clip_queue.active_count, self.clip_queue.pending_count,
                )

            self._submit_render(self._compose_views(), raw_keep, updated_cam_name)
            if chosen_due is None:
                time.sleep(0.004)

    def _encode_and_store(self, annotated: np.ndarray, raw: Optional[np.ndarray], updated_cam: str = "") -> None:
        t0 = time.perf_counter()
        q = [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)]
        ok, buf = cv2.imencode(".jpg", annotated, q)
        cam_jpg_entry: Optional[Tuple[str, bytes]] = None
        if len(self.slots) > 1 and updated_cam:
            target_slot = next((s for s in self.slots if s.name == updated_cam), None)
            if target_slot is not None and target_slot.last_view is not None:
                ok_s, buf_s = cv2.imencode(".jpg", target_slot.last_view, q)
                if ok_s:
                    cam_jpg_entry = (target_slot.name, buf_s.tobytes())
        elif len(self.slots) == 1 and ok:
            cam_jpg_entry = (self.slots[0].name, buf.tobytes())

        jpeg_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self.stats["stage_ms"]["jpeg"] = jpeg_ms
        if ok:
            with self._frame_lock:
                self._latest_jpeg = buf.tobytes()
                if cam_jpg_entry is not None:
                    self._camera_jpegs[cam_jpg_entry[0]] = cam_jpg_entry[1]
                if raw is not None:
                    self._latest_raw_frame = raw

    def _has_phone_in_box(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
        """On-demand phone check: runs ONLY when theft is suspected -> saves 50% CPU!"""
        if self.obj_model is None:
            return False
        try:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = bbox
            crop = frame[max(0, y1 - 10):min(h, y2 + 10), max(0, x1 - 10):min(w, x2 + 10)]
            if crop.size == 0:
                return False
            res = self.obj_model.predict(crop, imgsz=256, conf=0.28, classes=[COCO_CELL_PHONE], verbose=False)
            return bool(res and res[0].boxes is not None and len(res[0].boxes) > 0)
        except Exception:
            return False

    def _mark_role(self, tid: int, bbox: Tuple[int, int, int, int], frame: np.ndarray, reaching: bool, now: float) -> str:
        scene = self._active_scene
        if scene is None:
            return ""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        nx = ((x1 + x2) * 0.5) / max(1, w)
        ny = (y1 + 0.82 * max(1, y2 - y1)) / max(1, h)
        return scene.observe(tid, nx, ny, reaching, now)

    def _needs_candidate_tta(self, result: Any) -> bool:
        """Trigger flip-TTA on borderline shoplifting/suspicious boxes only (CPU-friendly)."""
        mode = str(self.config.tta_mode or "off").strip().lower()
        if mode == "off" or self.config.mode != "custom" or self.model is None:
            return False
        if mode == "always":
            return True
        if result is None or result.boxes is None or len(result.boxes) == 0:
            return False
        names = result.names or {}
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)
        for cf, cl in zip(confs, clss):
            cname = str(names.get(int(cl), "")).lower()
            is_not = cname.startswith("not_") or "normal" in cname
            if not is_not and 0.30 <= float(cf) <= 0.72:
                return True
        return False

    def _analyze_frame(
        self,
        frame: np.ndarray,
        tracker: Optional[IoUTracker] = None,
        result: Any = None,
        frame_ts: Optional[float] = None,
        raw_frame: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        annotated = frame.copy()
        now = time.time() if frame_ts is None else float(frame_ts)
        self._last_frame_signals = []
        scene = self._active_scene
        if scene is not None:
            scene.begin_frame(now)
            scene.maybe_texture(frame, now)

        tta_arrays: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, str]]] = None
        if result is None:
            from fast_backend import predict, predict_with_tta

            if self.config.mode == "custom" and str(self.config.tta_mode).lower() == "always":
                tta_arrays = predict_with_tta(
                    self.model,
                    frame,
                    self.config.imgsz,
                    self.config.conf_threshold,
                    self._infer_half,
                    iou=self.config.nms_iou,
                    agnostic_nms=self.config.agnostic_nms,
                )
            else:
                results = predict(
                    self.model,
                    [frame],
                    self.config.imgsz,
                    self.config.conf_threshold,
                    self._infer_half,
                    iou=self.config.nms_iou,
                    agnostic_nms=self.config.agnostic_nms,
                )
                result = results[0] if results else None

        # Candidate-triggered Horizontal-Flip TTA (reuses `result` -> only 1 extra flipped view!)
        if tta_arrays is None and self._needs_candidate_tta(result):
            from fast_backend import predict_with_tta

            tta_arrays = predict_with_tta(
                self.model,
                frame,
                self.config.imgsz,
                self.config.conf_threshold,
                self._infer_half,
                iou=self.config.nms_iou,
                agnostic_nms=self.config.agnostic_nms,
                orig_result=result,
            )

        # Merge missed people + pixel segmentation masks from YOLOv8n-seg (OpenVINO) or yolov8n fallback
        seg_boxes_frame: List[np.ndarray] = []
        seg_masks_frame: List[Optional[np.ndarray]] = []
        person_src_model = self.seg_model if self.seg_model is not None else self.obj_model
        if self.config.mode == "custom" and person_src_model is not None:
            if tta_arrays is not None:
                base_xyxy, base_confs, base_clss, base_names = tta_arrays
            elif result is not None and result.boxes is not None and len(result.boxes) > 0:
                base_xyxy = result.boxes.xyxy.cpu().numpy()
                base_confs = result.boxes.conf.cpu().numpy()
                base_clss = result.boxes.cls.cpu().numpy().astype(int)
                base_names = dict(result.names or {})
            else:
                base_xyxy = np.zeros((0, 4), dtype=np.float32)
                base_confs = np.zeros((0,), dtype=np.float32)
                base_clss = np.zeros((0,), dtype=np.int32)
                base_names = {0: "normal", 1: "suspicious", 2: "shoplifting"}

            try:
                pres = person_src_model.predict(frame, imgsz=self.config.imgsz, conf=0.26, iou=0.50, classes=[0], verbose=False)
                if pres and pres[0].boxes is not None and len(pres[0].boxes) > 0:
                    pxyxy = pres[0].boxes.xyxy.cpu().numpy()
                    pconfs = pres[0].boxes.conf.cpu().numpy()
                    pmasks = (
                        pres[0].masks.data.cpu().numpy()
                        if (getattr(pres[0], "masks", None) is not None and pres[0].masks.data is not None)
                        else None
                    )
                    extra_b: List[np.ndarray] = []
                    extra_c: List[float] = []
                    for j, (pb, pc) in enumerate(zip(pxyxy, pconfs)):
                        seg_boxes_frame.append(pb)
                        seg_masks_frame.append(pmasks[j] if (pmasks is not None and j < len(pmasks)) else None)
                        pb_t = (float(pb[0]), float(pb[1]), float(pb[2]), float(pb[3]))
                        overlaps = any(
                            IoUTracker._iou(pb_t, (float(eb[0]), float(eb[1]), float(eb[2]), float(eb[3]))) >= 0.38
                            for eb in base_xyxy
                        )
                        if not overlaps:
                            extra_b.append(pb)
                            extra_c.append(float(pc))
                    if extra_b:
                        eb_arr = np.asarray(extra_b, dtype=np.float32)
                        ec_arr = np.asarray(extra_c, dtype=np.float32)
                        el_arr = np.zeros(len(extra_b), dtype=np.int32)
                        if len(base_xyxy) > 0:
                            base_xyxy = np.vstack([base_xyxy, eb_arr])
                            base_confs = np.concatenate([base_confs, ec_arr])
                            base_clss = np.concatenate([base_clss, el_arr])
                        else:
                            base_xyxy, base_confs, base_clss = eb_arr, ec_arr, el_arr
                        if 0 not in base_names:
                            base_names[0] = "normal"
                        tta_arrays = (base_xyxy, base_confs, base_clss, base_names)
            except Exception:
                pass

        if tta_arrays is not None:
            xyxy, tta_confs, tta_clss, tta_names = tta_arrays
            if len(xyxy) == 0:
                self.stats["person_count"] = 0
                if self._active_propagator is not None:
                    self._active_propagator.update([], now)
                if scene is not None:
                    scene.draw(annotated)
                return annotated
            ids = tracker.assign(xyxy) if tracker is not None else np.arange(len(xyxy))
            annotated = self._analyze_custom_model(
                frame,
                annotated,
                None,
                now,
                ids,
                precomputed=(xyxy, tta_confs, tta_clss, tta_names),
                seg_boxes=seg_boxes_frame,
                seg_masks=seg_masks_frame,
            )
            if scene is not None:
                scene.draw(annotated)
            return annotated

        if result is None or result.boxes is None or len(result.boxes) == 0:
            self.stats["person_count"] = 0
            if self._active_propagator is not None:
                self._active_propagator.update([], now)
            if scene is not None:
                scene.draw(annotated)
            return annotated

        res = result
        xyxy = res.boxes.xyxy.cpu().numpy()
        ids = tracker.assign(xyxy) if tracker is not None else np.arange(len(xyxy))

        if self.config.mode == "custom":
            annotated = self._analyze_custom_model(
                frame, annotated, res, now, ids, seg_boxes=seg_boxes_frame, seg_masks=seg_masks_frame
            )
        else:
            annotated = self._analyze_pose_model(frame, annotated, res, now, ids, raw_frame=raw_frame)
        if scene is not None:
            scene.draw(annotated)
        return annotated

    def _is_closeup_portrait(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
        """Chest-up webcam view: nearly square, fills the frame, body cut off. Not a store aisle shot."""
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        aspect = bh / float(bw)
        fills = (bh / float(fh)) >= 0.55 and (bw / float(fw)) >= 0.40
        cut_off = y2 >= fh - 6
        head_below_edge = y1 >= int(fh * 0.08)
        return aspect < 1.30 and fills and cut_off and head_below_edge

    def _infer_pose(self, image: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if image is None or image.size == 0:
            return None
        if self._pose_backend == "rtmpose":
            try:
                if self._rtmpose is None:
                    from rtmlib import Body
                    self._rtmpose = Body(mode="lightweight", backend="onnxruntime", device="cpu")
                kps_all, scores_all = self._rtmpose(image)
                if kps_all is not None and len(kps_all) > 0:
                    return np.asarray(kps_all[0], dtype=np.float32), np.asarray(scores_all[0], dtype=np.float32)
            except Exception:
                self._pose_backend = "yolo"
        if self.pose_model is None:
            return None
        try:
            res = self.pose_model.predict(image, imgsz=192, conf=0.25, verbose=False)
            if not res or res[0].keypoints is None or res[0].keypoints.xy is None:
                return None
            xy = res[0].keypoints.xy.cpu().numpy()
            if len(xy) == 0:
                return None
            confs = res[0].keypoints.conf
            cf = confs.cpu().numpy() if confs is not None else np.ones((len(xy), xy.shape[1]), dtype=np.float32)
            best = 0
            if res[0].boxes is not None and res[0].boxes.conf is not None and len(res[0].boxes.conf) == len(xy):
                best = int(np.argmax(res[0].boxes.conf.cpu().numpy()))
            return xy[best], cf[best]
        except Exception:
            return None

    @staticmethod
    def _kp_ok(kps: np.ndarray, confs: np.ndarray, idx: int, min_c: float) -> bool:
        if idx >= len(confs) or idx >= len(kps):
            return False
        if float(confs[idx]) < min_c:
            return False
        return float(kps[idx][0]) > 1.0 and float(kps[idx][1]) > 1.0

    @staticmethod
    def _joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        ba = np.array([float(a[0] - b[0]), float(a[1] - b[1])], dtype=np.float32)
        bc = np.array([float(c[0] - b[0]), float(c[1] - b[1])], dtype=np.float32)
        denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-6
        cos = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
        return float(np.degrees(np.arccos(cos)))

    def _judge_keypoints_detail(self, kps: np.ndarray, confs: np.ndarray, bbox: Tuple[int, int, int, int]) -> Dict[str, Any]:
        return judge_pose_scale_invariant(kps, confs, bbox)

    def _judge_keypoints(self, kps: np.ndarray, confs: np.ndarray, bbox: Tuple[int, int, int, int]) -> str:
        """conceal | face | nobody | handface | neutral | unknown"""
        detail = self._judge_keypoints_detail(kps, confs, bbox)
        v = str(detail.get("verdict", "unknown"))
        return "neutral" if v == "reach" else v

    def _concealment_verdict(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        state: Optional[PersonTrackState] = None,
        now: Optional[float] = None,
    ) -> str:
        verdict, _ = self._concealment_detail(frame, bbox, state, now)
        return verdict

    def _concealment_detail(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        state: Optional[PersonTrackState] = None,
        now: Optional[float] = None,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        if self._is_closeup_portrait(frame, bbox):
            return "face", None
        if self.pose_model is None:
            return "unknown", None
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        pad = 12
        crop = frame[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
        if crop.size == 0:
            return "unknown", None
        got = self._infer_pose(crop)
        if got is None:
            return "unknown", None
        kps, confs = got
        detail = self._judge_keypoints_detail(kps, confs, (0, 0, crop.shape[1], crop.shape[0]))
        verdict = str(detail.get("verdict", "unknown"))
        if state is not None and now is not None:
            state.signals.update_pose(now, detail)
            state.pose_conceal_hist.append(float(detail.get("conceal_strength", 0.0)))
            ox, oy = float(max(0, x1 - pad)), float(max(0, y1 - pad))
            absolute = kps.copy()
            absolute[:, 0] += ox
            absolute[:, 1] += oy
            detail["_abs_kps"] = absolute
            detail["_confs"] = confs
            fh, fw = frame.shape[:2]
            shelf_px = self.shelf_pixels(self._active_camera_name, fw, fh)
            shelf_poly = self.shelf_polygon_pixels(self._active_camera_name, fw, fh)
            self._evaluate_shelf_to_pocket(
                state, absolute, confs, bbox, shelf_px or (0, 0, 0, 0), now, shelf_ready=shelf_px is not None, shelf_poly=shelf_poly
            )
            if state.stage == "PLACING":
                return "placing", detail
        return ("neutral" if verdict == "reach" else verdict), detail

    def _track_shelf_origin(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        state: PersonTrackState,
        shelf_px: Tuple[int, int, int, int],
        now: float,
    ) -> None:
        """Update shelf/pocket hand_origin on non-theft frames when a shelf is drawn."""
        if self.pose_model is None or self._is_closeup_portrait(frame, bbox):
            return
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        rx1, ry1, rx2, ry2 = shelf_px
        margin = 48
        near_shelf = not (x2 + margin < rx1 or x1 - margin > rx2 or y2 + margin < ry1 or y1 - margin > ry2)
        if not near_shelf and not state.hand_origin and state.stage == "IDLE":
            return
        pad = 12
        crop = frame[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
        if crop.size == 0:
            return
        got = self._infer_pose(crop)
        if got is None:
            return
        kps, confs = got
        ox, oy = float(max(0, x1 - pad)), float(max(0, y1 - pad))
        absolute = kps.copy()
        absolute[:, 0] += ox
        absolute[:, 1] += oy
        shelf_poly = self.shelf_polygon_pixels(self._active_camera_name, w, h)
        self._evaluate_shelf_to_pocket(state, absolute, confs, bbox, shelf_px, now, shelf_ready=True, shelf_poly=shelf_poly)

    def _analyze_custom_model(
        self,
        frame: np.ndarray,
        annotated: np.ndarray,
        res: Any,
        now: float,
        ids: np.ndarray,
        precomputed: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, str]]] = None,
        seg_boxes: Optional[List[np.ndarray]] = None,
        seg_masks: Optional[List[Optional[np.ndarray]]] = None,
    ) -> np.ndarray:
        if precomputed is not None:
            xyxy_list, confs, clss, names = precomputed
        else:
            boxes = res.boxes
            names = res.names or {}
            xyxy_list = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)

        self.stats["person_count"] = len(xyxy_list)
        fh, fw = frame.shape[:2]
        shelf_px = self.shelf_pixels(self._active_camera_name, fw, fh)
        self._draw_shelf(annotated, shelf_px)
        self.zone_manager.draw(annotated, self._active_camera_name)
        threshold = max(THEFT_CONF_FLOOR, 1.15 - float(self.config.sensitivity))
        propagator_items: List[Dict[str, Any]] = []
        seg_b = seg_boxes or []
        seg_m = seg_masks or []

        # Stage-2 small retail item & bag detection (once per frame when obj_model is loaded)
        frame_items: List[Tuple[Tuple[int, int, int, int], float, int]] = []
        frame_bags: List[Tuple[int, int, int, int]] = []
        if self.obj_model is not None and len(xyxy_list) > 0:
            try:
                ores = self.obj_model.predict(
                    frame,
                    imgsz=min(480, self.config.imgsz),
                    conf=0.25,
                    classes=sorted(COCO_RETAIL_ITEMS),
                    verbose=False,
                )
                if ores and ores[0].boxes is not None and len(ores[0].boxes) > 0:
                    oxy = ores[0].boxes.xyxy.cpu().numpy()
                    ocf = ores[0].boxes.conf.cpu().numpy()
                    ocl = ores[0].boxes.cls.cpu().numpy().astype(int)
                    for ob, oc, ol in zip(oxy, ocf, ocl):
                        ibox = (int(ob[0]), int(ob[1]), int(ob[2]), int(ob[3]))
                        frame_items.append((ibox, float(oc), int(ol)))
                        if int(ol) in COCO_BAG_CLASSES:
                            frame_bags.append(ibox)
            except Exception:
                pass

        all_bboxes = [(int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in xyxy_list]
        occluded_in_frame = 0

        for i, box in enumerate(xyxy_list):
            x1, y1, x2, y2 = [int(v) for v in box]
            cls_name = str(names.get(clss[i], "unknown")).lower()
            conf = float(confs[i])
            tid = int(ids[i])
            bbox = (x1, y1, x2, y2)

            state = self.tracks.setdefault(tid, PersonTrackState(track_id=tid))
            state.last_seen = now
            state.last_bbox = bbox

            # Zone Masking (ROI): skip masked cashier / staff / blind-spot regions immediately
            zone_status = self.zone_manager.classify_person(self._active_camera_name, fw, fh, bbox)
            if zone_status == "excluded":
                draw_person_overlay(
                    annotated,
                    bbox=bbox,
                    track_id=tid,
                    activity_label="Masked Zone",
                    status_label="Staff / Excluded",
                    alert_state="staff",
                )
                continue

            # Time-normalized (~4-5 FPS -> 16 frames = ~3.5-4.0 s) person crop tube for 2nd-stage temporal verifier
            if self.temporal_verifier is not None and self.temporal_verifier.available:
                if (now - state.signals.last_tube_sample_ts) >= 0.19 or len(state.crop_tube) == 0:
                    bw_c, bh_c = x2 - x1, y2 - y1
                    px_c, py_c = int(bw_c * 0.18), int(bh_c * 0.12)
                    pcrop = frame[max(0, y1 - py_c):min(fh, y2 + py_c), max(0, x1 - px_c):min(fw, x2 + px_c)]
                    if pcrop.size > 0:
                        state.crop_tube.append(cv2.resize(pcrop, (112, 112), interpolation=cv2.INTER_AREA))
                        state.signals.last_tube_sample_ts = now

            is_not_theft = cls_name.startswith("not_") or "normal" in cls_name
            is_theft_class = (not is_not_theft) and any(
                k in cls_name for k in ("shoplift", "theft", "steal", "conceal", "hirsiz")
            )
            is_suspicious_class = (not is_not_theft) and (not is_theft_class) and any(
                k in cls_name for k in ("suspicious", "supheli")
            )

            shop_c = conf if is_theft_class else 0.0
            susp_c = conf if is_suspicious_class else 0.0
            norm_c = conf if is_not_theft else 0.0
            state.signals.update_yolo(now, shop_c, susp_c, norm_c)
            state.yolo_shop_hist.append(shop_c)
            state.yolo_susp_hist.append(susp_c)
            state.yolo_norm_hist.append(norm_c)

            # Match pixel segmentation mask for this tracked person
            person_mask: Optional[np.ndarray] = None
            best_miou = 0.35
            for sb, sm in zip(seg_b, seg_m):
                if sm is None:
                    continue
                ov = IoUTracker._iou(bbox, (float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3])))
                if ov > best_miou:
                    best_miou = ov
                    person_mask = sm

            verdict = "normal"
            temporal_confirmed = False
            is_portrait = self._is_closeup_portrait(frame, bbox)
            hard_veto = False
            pose_abs_kps: Optional[np.ndarray] = None
            pose_confs: Optional[np.ndarray] = None

            if now <= state.phone_suppress_until:
                verdict = "phone"
                hard_veto = True
                state.conceal_window.clear()
                state.cctv_window.clear()
                state.conceal_frames = 0
                state.signals.reset_alarm_evidence()
            elif is_portrait:
                verdict = "face"
                hard_veto = True
                state.conceal_window.clear()
                state.cctv_window.clear()
                state.conceal_frames = 0
                state.signals.reset_alarm_evidence()
            else:
                # Run pose kinematics + skeleton graph tracking (for ST-GCN, Walking/Standing, & overlay)
                run_pose = (
                    self.config.draw_skeleton
                    or self.skeleton_clf.available
                    or (is_theft_class and conf >= 0.35)
                    or (is_suspicious_class and conf >= 0.35)
                    or state.signals.shop_ema >= 0.20
                    or state.signals.susp_ema >= 0.25
                )
                pose_verdict = "normal"
                pose_detail: Optional[Dict[str, Any]] = None
                if run_pose:
                    pose_verdict, pose_detail = self._concealment_detail(frame, bbox, state, now)
                    if pose_detail is not None:
                        raw_kps = pose_detail.get("_abs_kps")
                        pose_confs = pose_detail.get("_confs")
                        # One-Euro Filter (C++17 AVX2): suppress micro-jitter on wrists/elbows
                        if raw_kps is not None and pose_confs is not None:
                            pose_abs_kps = state.pose_filter.filter(raw_kps, pose_confs, now)
                        else:
                            pose_abs_kps = raw_kps
                elif shelf_px is not None:
                    self._track_shelf_origin(frame, bbox, state, shelf_px, now)
                    if state.stage == "PLACING":
                        pose_verdict = "placing"

                # Dynamic Frame Skipping: run heavy garment/ST-GCN every tick when near shelf or active,
                # skip every 2nd tick for calm shoppers walking in the corridor
                state.heavy_tick += 1
                near_shelf_now = False
                if shelf_px is not None:
                    sx1, sy1, sx2, sy2 = shelf_px
                    near_shelf_now = not (x2 < sx1 - 35 or x1 > sx2 + 35 or y2 < sy1 - 35 or y1 > sy2 + 35)
                high_activity = bool(
                    near_shelf_now
                    or is_theft_class
                    or is_suspicious_class
                    or state.item_state.has_item
                    or state.signals.shop_ema >= 0.18
                    or state.behavior.body_speed >= 0.35
                )
                run_heavy_now = (not self.config.dynamic_frame_skip) or high_activity or (state.heavy_tick % 2 == 1)

                # Dual-Stream High-Res Hand Crop: crop native-res patch around active wrist for tiny retail items
                person_items = list(frame_items)
                if (
                    self.config.dual_stream_hand_crop
                    and self.obj_model is not None
                    and high_activity
                    and pose_abs_kps is not None
                    and pose_confs is not None
                    and len(pose_abs_kps) > KP_R_WRIST
                ):
                    for w_idx in (KP_L_WRIST, KP_R_WRIST):
                        if float(pose_confs[w_idx]) >= 0.30:
                            wx, wy = int(pose_abs_kps[w_idx][0]), int(pose_abs_kps[w_idx][1])
                            rad = max(48, int((x2 - x1) * 0.38))
                            hx1, hy1 = max(0, wx - rad), max(0, wy - rad)
                            hx2, hy2 = min(fw, wx + rad), min(fh, wy + rad)
                            hcrop = frame[hy1:hy2, hx1:hx2]
                            if hcrop.size > 0 and hcrop.shape[0] >= 24 and hcrop.shape[1] >= 24:
                                try:
                                    hres = self.obj_model.predict(
                                        hcrop, imgsz=256, conf=0.22, classes=sorted(COCO_RETAIL_ITEMS), verbose=False
                                    )
                                    if hres and hres[0].boxes is not None and len(hres[0].boxes) > 0:
                                        for hb, hc, hl in zip(
                                            hres[0].boxes.xyxy.cpu().numpy(),
                                            hres[0].boxes.conf.cpu().numpy(),
                                            hres[0].boxes.cls.cpu().numpy().astype(int),
                                        ):
                                            person_items.append(
                                                (
                                                    (int(hb[0]) + hx1, int(hb[1]) + hy1, int(hb[2]) + hx1, int(hb[3]) + hy1),
                                                    float(hc),
                                                    int(hl),
                                                )
                                            )
                                except Exception:
                                    pass
                                break

                # Update Walking/Standing + Hand-Pocket + Object Disappearance + 24-frame skeleton graph
                state.behavior.update(now, frame, bbox, pose_abs_kps, pose_confs, mask=person_mask)
                # Garment Parsing (coat pocket / pants pocket / bag pixel overlap)
                if run_heavy_now or not state.last_garment_info:
                    g_info = parse_garment_zones((fh, fw), bbox, person_mask, pose_abs_kps, pose_confs, bag_boxes=frame_bags)
                    state.last_garment_info = g_info
                else:
                    g_info = state.last_garment_info
                state.garment_coat_max = max(state.garment_coat_max * 0.96, float(g_info["hand_coat_overlap"]))
                state.garment_pants_max = max(state.garment_pants_max * 0.96, float(g_info["hand_pants_overlap"]))
                state.garment_bag_max = max(state.garment_bag_max * 0.96, float(g_info["hand_bag_overlap"]))

                # Stage-2 Hand-Object Interaction (`has_item` state machine)
                reach_s = float(pose_detail.get("reach_strength", 0.0)) if pose_detail else 0.0
                state.item_state.update(
                    now=now,
                    bbox=bbox,
                    kps=pose_abs_kps,
                    confs=pose_confs,
                    item_boxes=person_items,
                    garment_info=g_info,
                    shelf_px=shelf_px,
                    hand_energy=state.behavior.pre_pocket_hand_energy,
                    item_disappeared_score=state.behavior.item_disappeared_score,
                    reach_strength=reach_s,
                )

                # Occlusion Guard: if crowded/blocked, mark Uncertain and preserve ID without alarming
                is_occluded = state.vote_state.check_occlusion(bbox, all_bboxes, i, pose_abs_kps, pose_confs)
                if is_occluded:
                    occluded_in_frame += 1
                    verdict = "occluded"
                    hard_veto = True

                if run_heavy_now and self.skeleton_clf.available and len(state.behavior.skeleton_frames) >= 4:
                    sk_prob = self.skeleton_clf.predict_prob(state.behavior.build_skeleton_tensor(), use_flip_tta=True)
                    if sk_prob is not None:
                        state.behavior.stgcn_shop_prob = float(sk_prob)
                        state.behavior.stgcn_available = 1.0

                if pose_verdict in ("face", "nobody", "handface", "placing") or state.stage == "PLACING":
                    verdict = "placing" if state.stage == "PLACING" else pose_verdict
                    hard_veto = True
                    state.conceal_window.clear()
                    state.cctv_window.clear()
                    state.conceal_frames = 0
                    if verdict == "placing":
                        state.signals.reset_alarm_evidence()
                elif is_theft_class and conf >= threshold:
                    strong_fallback = pose_verdict == "unknown" and conf >= max(threshold, 0.70)
                    if pose_verdict == "conceal" or strong_fallback:
                        verdict = "conceal"
                        state.conceal_window.append(1)
                        state.cctv_window.append(1)
                    else:
                        verdict = pose_verdict if pose_verdict != "normal" else "neutral"
                        state.conceal_window.append(0)
                        state.cctv_window.append(1 if conf >= CCTV_FALLBACK_CONF else 0)
                    state.conceal_frames = sum(state.conceal_window)
                else:
                    state.conceal_window.append(0)
                    state.cctv_window.append(0)
                    state.conceal_frames = sum(state.conceal_window)
                    if is_suspicious_class and conf >= 0.35:
                        verdict = "suspicious"
                    elif pose_verdict == "conceal" and state.signals.reach_to_tuck_score >= 0.35:
                        verdict = "conceal"

            role = self._mark_role(tid, bbox, frame, reaching=(verdict in ("conceal", "suspicious")), now=now)
            if role == "personel":
                state.conceal_window.clear()
                state.cctv_window.clear()
                state.conceal_frames = 0
                state.signals.reset_alarm_evidence()
                hard_veto = True
                verdict = "staff"

            # Stage-1 feature extraction & on-demand Stage-2 Temporal ONNX (probs + 512-dim 3D embedding)
            feats = state.signals.extract_features(now)
            if (
                not hard_veto
                and self.temporal_verifier is not None
                and self.temporal_verifier.available
                and self.fusion.should_run_temporal(feats, len(state.crop_tube), now - state.signals.last_temp_ts)
            ):
                tv = self.temporal_verifier.predict_with_embedding(state.crop_tube)
                if tv is not None:
                    t_label, t_shop_prob, t_probs, emb_512 = tv
                    state.last_temporal_label = t_label
                    state.last_temporal_prob = t_shop_prob
                    state.signals.update_temporal(now, t_probs)
                    state.temp_shop_hist.append(float(t_shop_prob))
                    state.temp_norm_hist.append(float(t_probs.get("normal", 0.0)))
                    state.temp_place_hist.append(float(t_probs.get("placing", 0.0)))
                    if emb_512 is not None:
                        state.last_emb_512 = emb_512
                    feats = state.signals.extract_features(now)

            # Multi-signal calibrated fusion decision (upgraded with 4-modality ONNX head when ready!)
            fused = self.fusion.score(feats, sensitivity=self.config.sensitivity) if not hard_veto else {
                "prob": 0.0,
                "confirmed": False,
                "veto": verdict,
                "threshold": self.fusion.threshold,
            }
            fused_prob = float(fused["prob"])

            if (
                not hard_veto
                and fused.get("veto", "") == ""
                and self.multimodal_head.available
                and state.last_emb_512 is not None
            ):
                bf = state.behavior.summary_features()
                shops_h = list(state.yolo_shop_hist)
                susps_h = list(state.yolo_susp_hist)
                norms_h = list(state.yolo_norm_hist)
                pc_h = list(state.pose_conceal_hist)
                s_sorted = sorted(shops_h, reverse=True) if shops_h else [0.0]
                tab_map = {
                    "yolo_shop_peak": float(s_sorted[0]),
                    "yolo_shop_top3": float(np.mean(s_sorted[:3])),
                    "yolo_shop_ema": float(state.signals.shop_ema),
                    "yolo_shop_mean": float(np.mean(shops_h)) if shops_h else 0.0,
                    "yolo_shop_ratio35": float(sum(1 for v in shops_h if v >= 0.35) / max(1, len(shops_h))),
                    "yolo_shop_ratio55": float(sum(1 for v in shops_h if v >= 0.55) / max(1, len(shops_h))),
                    "yolo_susp_max": float(max(susps_h)) if susps_h else 0.0,
                    "yolo_norm_mean": float(np.mean(norms_h)) if norms_h else 0.0,
                    "yolo_margin": float(feats["yolo_margin"]),
                    "pose_conceal_ratio": float(sum(1 for v in pc_h if v >= 0.50) / max(1, len(pc_h))) if pc_h else 0.0,
                    "pose_conceal_max": float(max(pc_h)) if pc_h else 0.0,
                    "pose_reach_to_tuck": float(state.signals.reach_to_tuck_score),
                    "pose_retract_speed": float(state.signals.retract_speed_peak),
                    "pose_torso_lean": float(feats["pose_torso_lean"]),
                    "pose_pocket_dwell": float(state.signals.pocket_dwell_after_reach),
                    "body_speed": float(bf["body_speed"]),
                    "pocket_entries": float(bf["pocket_entries"]),
                    "pocket_dwell_max": float(bf["pocket_dwell_max"]),
                    "hand_pocket_closeness": float(bf["hand_pocket_closeness"]),
                    "item_disappeared": float(bf["item_disappeared"]),
                    "hand_appear_delta": float(bf["hand_appear_delta"]),
                    "mask_area_delta": float(bf["mask_area_delta"]),
                    "garment_coat_max": float(state.garment_coat_max),
                    "garment_pants_max": float(state.garment_pants_max),
                    "garment_bag_max": float(state.garment_bag_max),
                    "temp_shop_max": float(max(state.temp_shop_hist)) if state.temp_shop_hist else float(feats["temp_shop_prob"]),
                    "temp_shop_mean": float(np.mean(state.temp_shop_hist)) if state.temp_shop_hist else float(feats["temp_shop_prob"]),
                    "temp_normal_min": float(min(state.temp_norm_hist)) if state.temp_norm_hist else float(feats["temp_normal_prob"]),
                    "temp_placing_max": float(max(state.temp_place_hist)) if state.temp_place_hist else float(feats["temp_placing_prob"]),
                }
                mm_p = self.multimodal_head.predict_prob(state.last_emb_512, tab_map, float(bf["stgcn_shop_prob"]))
                if mm_p is not None:
                    state.last_multimodal_prob = float(mm_p)
                    fused_prob = float(mm_p)
                    sens_delta = (0.65 - float(self.config.sensitivity)) * 0.25
                    mm_thr = max(0.25, min(0.85, self.multimodal_head.threshold + sens_delta))
                    fused = {"prob": fused_prob, "confirmed": bool(fused_prob >= mm_thr), "veto": "", "threshold": mm_thr}

            state.last_fused_prob = fused_prob
            state.last_features = feats

            if fused.get("veto") == "temporal_placing":
                verdict = "placing"
                state.conceal_window.clear()
                state.cctv_window.clear()
                state.conceal_frames = 0
                hard_veto = True
            elif fused.get("veto") == "temporal_normal":
                state.conceal_window.clear()
                state.conceal_frames = 0
                verdict = "normal"

            # Adaptive Dynamic Thresholding: raise threshold in crowded/occluded rush hours
            base_eff_thr = float(fused.get("threshold", self.fusion.threshold))
            if self.config.adaptive_threshold:
                eff_thr, adap_info = self.adaptive_thr.compute(base_eff_thr, len(xyxy_list), occluded_in_frame)
                self.stats["adaptive_threshold"] = adap_info
            else:
                eff_thr = base_eff_thr

            # Temporal Smoothing (Zamansal Oylama - C++17 AVX2 accelerated)
            smoothed_prob, sustained_ok, _votes = state.vote_state.push_score(
                now=now,
                prob=fused_prob,
                threshold=eff_thr,
                min_votes=max(1, int(self.config.smoothing_votes)),
                window_sec=2.0,
            )

            # Strict 3-Stage Chained Hybrid gate (opt-in): has_item + garment/pocket + disappearance
            stage3_ok = True
            if self.config.strict_three_stage:
                stage3_ok = bool(
                    state.item_state.has_item
                    and (
                        state.item_state.item_concealed_event
                        or float(state.last_garment_info.get("max_garment_overlap", 0.0)) >= 0.22
                        or state.behavior.item_disappeared_score >= 0.20
                    )
                )

            # Confirm either via sustained smoothed multimodal/fusion score OR legacy sustained pose+YOLO
            legacy_confirmed = (
                not hard_veto
                and fused.get("veto") == ""
                and verdict == "conceal"
                and state.conceal_frames >= CONCEAL_FRAMES_TO_ALERT
            )
            raw_confirmed = bool(
                (not hard_veto)
                and stage3_ok
                and (((fused_prob >= eff_thr) and (sustained_ok or self.config.smoothing_votes <= 1)) or legacy_confirmed)
            )

            # 6-State Behavioral Finite State Machine (IDLE -> APPROACHING_SHELF -> HAND_EXTENDED -> ITEM_HELD -> CONCEALED -> ALERT)
            near_shelf_fsm = (shelf_px is None) or (
                not (x2 < shelf_px[0] - 35 or x1 > shelf_px[2] + 35 or y2 < shelf_px[1] - 35 or y1 > shelf_px[3] + 35)
            )
            hand_ext_fsm = bool(
                state.behavior.activity == "Reaching"
                or state.signals.reach_to_tuck_score >= 0.25
                or state.item_state.has_item
            )
            pocket_garment_fsm = bool(
                state.behavior.activity == "Hand in pocket"
                or float(state.last_garment_info.get("max_garment_overlap", 0.0)) >= 0.25
            )
            high_consensus = bool(fused_prob >= max(eff_thr + 0.08, 0.72) or (feats.get("temp_shop_prob", 0.0) >= 0.65 and state.signals.shop_ema >= 0.35))
            fsm_out = state.fsm.update(
                now=now,
                near_shelf=near_shelf_fsm,
                hand_extended=hand_ext_fsm,
                has_item=state.item_state.has_item,
                pocket_or_garment=pocket_garment_fsm,
                item_disappeared=state.behavior.item_disappeared_score >= 0.20,
                model_confirmed=raw_confirmed,
                high_consensus_override=high_consensus,
                placing_back=(verdict == "placing"),
            )
            if fsm_out.get("changed"):
                self.event_bus.publish(
                    "fsm",
                    {"camera": self._active_camera_name, "track_id": tid, "state": fsm_out["state"], "prob": round(fused_prob, 3)},
                )
            if self.config.use_fsm_gating and fsm_out.get("direct_idle_pocket_veto"):
                confirmed = False
            else:
                confirmed = raw_confirmed
            if confirmed and fused["confirmed"] and feats["temp_available"] > 0.5:
                temporal_confirmed = True

            # Active Learning: archive uncertain [0.65, 0.85] clips asynchronously for weekly fine-tuning
            if (
                self.config.active_learning_enabled
                and not hard_veto
                and self.active_learner.should_capture(self._active_camera_name or self.config.camera_name, smoothed_prob, now)
            ):
                cam_n = self._active_camera_name or self.config.camera_name
                ring = self.camera.snapshot_ring_buffer() if self.camera is not None else [frame.copy()]
                f_snap = annotated.copy()
                tel = {
                    "track_id": tid,
                    "prob": smoothed_prob,
                    "raw_prob": fused_prob,
                    "has_item": state.item_state.has_item,
                    "activity": state.behavior.activity,
                    "garment": state.item_state.target_garment,
                }
                self._io_worker.submit(self.active_learner.save_uncertain_sample, cam_n, smoothed_prob, f_snap, ring, tel, now)
                self.stats["active_learning_saved"] = self.active_learner.saved_count

            if confirmed and self._has_phone_in_box(frame, bbox):
                state.phone_suppress_until = now + 4.5
                state.conceal_window.clear()
                state.cctv_window.clear()
                state.conceal_frames = 0
                state.signals.reset_alarm_evidence()
                temporal_confirmed = False
                confirmed = False
                verdict = "phone"

            self._last_frame_signals.append(
                {
                    "track_id": tid,
                    "fused_prob": fused_prob,
                    "confirmed": confirmed,
                    "verdict": verdict,
                    "veto": fused.get("veto", ""),
                    "features": feats,
                }
            )

            disp_conf = max(conf, smoothed_prob) if confirmed else max(conf, fused_prob)
            activity_lbl = state.behavior.activity or "Standing"
            if state.item_state.has_item and not confirmed:
                activity_lbl = f"{activity_lbl} [Item]"
            tz = state.item_state.target_garment or str(state.last_garment_info.get("target_zone", ""))
            pocket_phrase = {
                "coat": "Item in coat pocket",
                "pants": "Item in pants pocket",
                "bag": "Item in bag",
            }.get(tz, "Item in pocket")

            if verdict == "staff":
                alert_state = "staff"
                color = (255, 180, 60)
                label = "Staff (Cashier)"
            elif verdict == "occluded":
                alert_state = "suspicious"
                color = (180, 180, 180)
                label = "Uncertain (Occluded)"
            elif verdict == "phone":
                alert_state = "normal"
                color = (255, 220, 60)
                label = "Normal (Phone)"
            elif confirmed:
                alert_state = "alert"
                color = (40, 40, 255)
                label = f"{pocket_phrase} {int(disp_conf * 100)}%"
            elif verdict == "placing":
                alert_state = "normal"
                color = (75, 220, 95)
                label = "Returning item"
            elif verdict in ("conceal", "suspicious"):
                alert_state = "suspicious"
                color = (0, 180, 255)
                label = f"Checking {int(max(conf, fused_prob) * 100)}%"
            elif verdict in ("face", "nobody", "handface"):
                alert_state = "normal"
                color = (75, 220, 95)
                label = "Normal"
            else:
                alert_state = "normal"
                color = (75, 220, 95)
                label = "Normal"

            draw_person_overlay(
                annotated,
                bbox=bbox,
                track_id=tid,
                activity_label=activity_lbl,
                status_label=label,
                alert_state=alert_state,
                mask=person_mask if self.config.draw_masks else None,
                kps=state.behavior.last_kps if self.config.draw_skeleton else None,
                confs=state.behavior.last_confs if self.config.draw_skeleton else None,
                pocket_box=state.behavior.last_pocket_box,
            )
            propagator_items.append(
                {"track_id": tid, "bbox": bbox, "label": f"ID:{tid} | {activity_lbl} | {label}", "color": color, "confirmed": confirmed}
            )

            if confirmed and (now - state.last_alert_time) >= self.config.cooldown_seconds:
                vlm_block = False
                if self.vlm_verifier is not None and self.vlm_verifier.enabled:
                    state.alert_frames.append(annotated.copy())
                    vlm_res = self.vlm_verifier.verify(state.alert_frames)
                    if vlm_res.get("verdict") in ("placing", "normal"):
                        vlm_block = True
                        state.conceal_window.clear()
                        state.conceal_frames = 0
                if not vlm_block:
                    state.last_alert_time = now
                    state.conceal_window.clear()
                    state.cctv_window.clear()
                    state.conceal_frames = 0
                    state.signals.reset_alarm_evidence()
                    reason_txt = ALERT_MESSAGE
                    self._emit_alert(
                        frame=frame,
                        bbox=bbox,
                        confidence=disp_conf,
                        reason=reason_txt,
                        track_id=tid,
                    )
            elif verdict in ("conceal", "suspicious") and self.vlm_verifier is not None and self.vlm_verifier.enabled:
                state.alert_frames.append(annotated.copy())

        if self._active_propagator is not None:
            self._active_propagator.update(propagator_items, now)

        stale = [tid for tid, st in self.tracks.items() if now - st.last_seen > 8.0]
        for tid in stale:
            del self.tracks[tid]
        return annotated

    def _analyze_pose_model(
        self,
        frame: np.ndarray,
        annotated: np.ndarray,
        res: Any,
        now: float,
        ids: np.ndarray,
        raw_frame: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """4-layer pose + auto full-res person-zoom + temporal R(2+1)D + multimodal + store calibrator path."""
        fh, fw = frame.shape[:2]
        hi_frame = raw_frame if (raw_frame is not None and raw_frame.size > 0) else frame
        rh, rw = hi_frame.shape[:2]
        sx_hi, sy_hi = rw / float(max(1, fw)), rh / float(max(1, fh))
        distant_refined_this_tick = False
        shelf_px = self.shelf_pixels(self._active_camera_name, fw, fh)
        self._draw_shelf(annotated, shelf_px)
        self.zone_manager.draw(annotated, self._active_camera_name)

        # Build user-drawn shelf & cashier polygons ONLY (zero wall-guessing!)
        shelf_polys: List[np.ndarray] = []
        spoly = self.shelf_polygon_pixels(self._active_camera_name, fw, fh)
        if spoly is not None:
            shelf_polys.append(spoly)
        elif shelf_px is not None:
            rx1, ry1, rx2, ry2 = shelf_px
            shelf_polys.append(np.array([[rx1, ry1], [rx2, ry1], [rx2, ry2], [rx1, ry2]], dtype=np.int32))
        cashier_polys = self.zone_manager.get_cashier_polygons(self._active_camera_name, fw, fh)

        boxes = res.boxes
        keypoints_obj = res.keypoints
        kp_xy = keypoints_obj.xy.cpu().numpy() if keypoints_obj is not None and keypoints_obj.xy is not None else None
        kp_conf = keypoints_obj.conf.cpu().numpy() if keypoints_obj is not None and keypoints_obj.conf is not None else None
        xyxy_list = boxes.xyxy.cpu().numpy()
        confs_box = boxes.conf.cpu().numpy() if boxes.conf is not None else np.ones(len(xyxy_list), dtype=np.float32)

        propagator_items: List[Dict[str, Any]] = []
        active_foot_bboxes: List[Tuple[int, int, int, int]] = []
        focus_candidate: Optional[Tuple[int, Tuple[int, int, int, int], Optional[np.ndarray], Optional[np.ndarray], Optional[Tuple[int, int, int, int]], str]] = None
        outside_min_sec = 0.35
        if self.config.sensitivity <= 0.55:
            outside_min_sec = 0.50
        elif self.config.sensitivity >= 0.75:
            outside_min_sec = 0.30

        for i, box in enumerate(xyxy_list):
            tid = int(ids[i])
            x1, y1, x2, y2 = [int(v) for v in box]
            bbox = (x1, y1, x2, y2)
            state = self.tracks.setdefault(tid, PersonTrackState(track_id=tid))
            state.last_seen = now
            state.last_bbox = bbox

            # 1) User-drawn exclusion zone veto (personel / kor duvar -> CPU tasarrufu)
            if self.zone_manager.classify_person(self._active_camera_name, fw, fh, bbox) == "excluded":
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (200, 160, 70), 1)
                propagator_items.append({"track_id": tid, "bbox": bbox, "label": f"ID:{tid} | Maskeli", "color": (200, 160, 70), "confirmed": False})
                continue

            active_foot_bboxes.append(bbox)

            # 2) Close-up face portrait veto
            if self._is_closeup_portrait(frame, bbox):
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (90, 200, 120), 1)
                propagator_items.append({"track_id": tid, "bbox": bbox, "label": f"ID:{tid}", "color": (90, 200, 120), "confirmed": False})
                continue

            # 3) Phone cooldown veto
            if now <= state.phone_suppress_until:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (200, 200, 90), 1)
                propagator_items.append({"track_id": tid, "bbox": bbox, "label": f"ID:{tid}", "color": (200, 200, 90), "confirmed": False})
                continue

            kps_f: Optional[np.ndarray] = None
            kcf_f: Optional[np.ndarray] = None
            if kp_xy is not None and i < len(kp_xy):
                raw_kps = kp_xy[i]
                kcf_f = kp_conf[i] if kp_conf is not None else np.ones(len(raw_kps), dtype=np.float32)
                kps_f = state.pose_filter.filter(raw_kps, kcf_f, now)

            # Auto Full-Res Person-Zoom (Oxania/Veesion style — ZERO shelf drawing required!):
            # When a person is distant/small (<28% frame height) or wrists are blurry, crop directly
            # from original 1080p/720p raw_frame and refine pose (max 1 distant person per tick for old PCs!)
            use_pose_init = should_use_pose_rule(bbox, fw, fh, kps_f, kcf_f)
            if (
                not use_pose_init
                and not distant_refined_this_tick
                and self._profile_key != "eco"
                and (rw > fw or (y2 - y1) < int(fh * 0.28))
            ):
                rkps, rkcf = self._refine_distant_person_pose(hi_frame, (fh, fw), bbox)
                if rkps is not None and rkcf is not None:
                    kps_f = state.pose_filter.filter(rkps, rkcf, now)
                    kcf_f = rkcf
                    distant_refined_this_tick = True

            # Lightweight per-track behavioral kinematics (<0.1ms) + Skeleton Graph Temporal (<0.35ms)
            bf = state.behavior.update(now, frame, bbox, kps_f, kcf_f)
            skel_seq = state.behavior.build_skeleton_tensor()
            sg_res = self.skeleton_graph.analyze_sequence(skel_seq)
            skel_prob = float(sg_res["prob"])
            skel_hard_neg = bool(sg_res["phone_veto"] >= 0.58 or sg_res["return_veto"] >= 0.55)

            # High-res 112x112 person-tube ring buffer cropped directly from crisp full-res raw_frame (every tick, <0.2ms)
            state.heavy_tick += 1
            if self._profile_key != "eco":
                ex1, ey1, ex2, ey2 = expand_box_2x(bbox, fw, fh)
                hx1, hy1 = max(0, int(ex1 * sx_hi)), max(0, int(ey1 * sy_hi))
                hx2, hy2 = min(rw, int(ex2 * sx_hi)), min(rh, int(ey2 * sy_hi))
                pcrop = hi_frame[hy1:hy2, hx1:hx2]
                if pcrop.size > 0:
                    state.crop_tube.append(cv2.resize(pcrop, (112, 112), interpolation=cv2.INTER_AREA))

            use_pose = should_use_pose_rule(bbox, fw, fh, kps_f, kcf_f)
            is_alert = False
            disp_lbl = "Normal"
            det_conf = float(confs_box[i]) if i < len(confs_box) else 0.85
            cooldown_ok = (now - state.last_alert_time) >= max(20.0, float(self.config.cooldown_seconds))
            alert_feats: Dict[str, float] = {
                "raw_conf": det_conf,
                "t_shop": float(state.last_temporal_prob),
                "t_place": float(max(state.temp_place_hist)) if state.temp_place_hist else 0.0,
                "mm_prob": float(state.last_multimodal_prob),
                "skel_prob": skel_prob,
                "pocket_dwell": float(bf.get("pocket_dwell_max", 0.0)),
                "body_speed": float(bf.get("body_speed", 0.0)),
                "yolo_shop": float(state.signals.shop_ema),
            }

            if use_pose:
                # Rule 1: Crisp pose (either close camera OR auto full-res zoomed distant person!)
                state.shop_crop.reset()
                out = state.intake.update(
                    now=now,
                    kps=kps_f,
                    confs=kcf_f,
                    bbox=bbox,
                    shelf_polys=shelf_polys,
                    cashier_polys=cashier_polys,
                    cooldown_sec=max(20.0, float(self.config.cooldown_seconds)),
                    outside_min_sec=outside_min_sec,
                )
                if out.get("own_returned") or out.get("state") == "KENDINDEN":
                    state.own_return_suppress_until = max(state.own_return_suppress_until, now + 4.0)
                    state.shop_crop.reset()

                if out["needs_bag_check"]:
                    state.intake.candidate_checked = True
                    # Lever 1 (Mainstream Full-Res Crop): crop 160px directly from full-res hi_frame
                    bc = out["bag_crop_center"]
                    hi_bc = (int(bc[0] * sx_hi), int(bc[1] * sy_hi)) if bc is not None else None
                    hi_bb = (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi))
                    cand = self._run_candidate_crop_check(hi_frame, hi_bc, hi_bb)
                    if cand["phone"]:
                        state.intake.suppress_phone(now, duration=4.0)
                        state.phone_suppress_until = now + 4.0
                        out["alert"] = False
                        out["display_label"] = "Normal"
                        out["state"] = "BOS"
                    elif cand["bag_box"] is not None:
                        bx1, by1, bx2, by2 = cand["bag_box"]
                        mapped_bag = (
                            int(round(bx1 / max(1e-6, sx_hi))),
                            int(round(by1 / max(1e-6, sy_hi))),
                            int(round(bx2 / max(1e-6, sx_hi))),
                            int(round(by2 / max(1e-6, sy_hi))),
                        )
                        state.intake.set_episode_bag_box(
                            mapped_bag,
                            kps_f,
                            kcf_f,
                            bbox,
                            active_side=out.get("active_bag_side", ""),
                        )

                rule_alert = bool(out["alert"]) and cooldown_ok
                disp_lbl = str(out.get("display_label") or "Normal")
                state.pose_conceal_hist.append(1.0 if rule_alert else (0.55 if disp_lbl == "Elinde" else 0.0))

                # Lever 2 (High-Precision Multimodal Gate): NEVER let unverified single-signal alert fire!
                if self._profile_key != "eco":
                    if len(state.crop_tube) >= 6 and (rule_alert or ((disp_lbl == "Elinde" or skel_prob >= 0.65) and now > state.own_return_suppress_until)):
                        ver = self._verify_candidate_multimodal(state, bf, now, force=rule_alert)
                        mm_p = ver["mm_prob"]
                        mm_thr_1 = float(ver["mm_thr"])
                        t_shop_1 = float(ver["t_shop"])
                        t_place_1 = float(ver["t_place"])
                        alert_feats.update({"t_shop": t_shop_1, "t_place": t_place_1, "mm_prob": float(mm_p or 0.0)})
                        if rule_alert:
                            # Require calibrated Multimodal + Temporal video confirmation (blocks normal pocket/shelf touches!)
                            mm_ok = (mm_p is not None and mm_p >= max(0.58, mm_thr_1 - 0.05) and t_shop_1 >= 0.40 and t_place_1 < 0.30)
                            if ver["veto_placing"] or skel_hard_neg or not mm_ok:
                                is_alert = False
                                disp_lbl = "Normal"
                            else:
                                det_conf = self.calibrator.adjust_score(float(mm_p), alert_feats)
                                is_alert = True
                        elif cooldown_ok and not skel_hard_neg and not ver["veto_placing"]:
                            # Occluded-wrist rescue: Multimodal + Temporal must BOTH be strongly confident
                            if mm_p is not None and mm_p >= (mm_thr_1 + 0.08) and t_shop_1 >= 0.62 and t_place_1 < 0.25:
                                det_conf = self.calibrator.adjust_score(float(mm_p), alert_feats)
                                is_alert = True
                                disp_lbl = ALERT_MESSAGE
                    else:
                        # Waiting for >=6 video tube frames before confirming Rule 1
                        is_alert = False
                else:
                    if rule_alert and skel_hard_neg:
                        is_alert = False
                        disp_lbl = "Normal"
                    else:
                        is_alert = rule_alert
            else:
                # Rule 2 (Mainstream 2x Full-Res Crop + Strict Calibrated Multimodal Precision Gate + ROI Gate)
                pcx, pcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                in_cashier_roi = any(
                    len(cp) >= 3 and cv2.pointPolygonTest(cp, (float(pcx), float(pcy)), False) >= 0
                    for cp in cashier_polys
                )
                near_shelf_roi = True
                if shelf_polys:
                    near_shelf_roi = False
                    pad_x, pad_y = int(0.25 * max(1, x2 - x1)), int(0.25 * max(1, y2 - y1))
                    test_pts = (
                        (pcx, pcy),
                        (float(x1 - pad_x), pcy),
                        (float(x2 + pad_x), pcy),
                        (pcx, float(y1 - pad_y)),
                    )
                    for sp in shelf_polys:
                        if len(sp) >= 3 and any(cv2.pointPolygonTest(sp, pt, False) >= 0 for pt in test_pts):
                            near_shelf_roi = True
                            break

                if now > state.own_return_suppress_until and not in_cashier_roi and near_shelf_roi:
                    # Run mainstream 2x shoplifting crop every 2nd tick (or during active streak) -> ~2x faster CPU!
                    if state.heavy_tick % 2 == 1 or state.shop_crop.streak > 0 or len(state.yolo_shop_hist) < 2:
                        hi_bbox = (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi))
                        s_score, n_score, _ = self._run_shop_crop_check(hi_frame, hi_bbox)
                        state.yolo_shop_hist.append(float(s_score))
                        state.yolo_norm_hist.append(float(n_score))
                        state.signals.shop_ema = 0.65 * state.signals.shop_ema + 0.35 * float(s_score)
                        hit2_dual = state.shop_crop.update(s_score, n_score, threshold=0.32, required_consecutive=2)
                    else:
                        s_score = float(state.yolo_shop_hist[-1]) if state.yolo_shop_hist else 0.0
                        n_score = float(state.yolo_norm_hist[-1]) if state.yolo_norm_hist else 0.0
                        hit2_dual = False

                    alert_feats["yolo_shop"] = float(s_score)
                    s_peak = max(state.yolo_shop_hist) if state.yolo_shop_hist else s_score

                    if self._profile_key != "eco":
                        # Strictly require >= 6 video tube frames + Calibrated Multimodal Ensemble + Temporal agreement!
                        # Trigger R(2+1)D ONLY on active current visual/pose candidates (never sticky s_peak!) -> 3x faster CPU
                        need_mm = (
                            len(state.crop_tube) >= 6
                            and (hit2_dual or s_score >= 0.34 or skel_prob >= 0.65)
                        )
                        ver = self._verify_candidate_multimodal(state, bf, now, s_score=s_score, n_score=n_score, force=(state.last_temporal_ts <= 0.0)) if need_mm else None
                        mm_p = ver["mm_prob"] if ver else None
                        mm_thr = float(ver["mm_thr"]) if ver else (0.63 + self.calibrator.get_threshold_offset(self._active_camera_name))
                        veto_placing = bool(ver["veto_placing"]) if ver else False
                        t_shop = float(ver["t_shop"]) if ver else 0.0
                        t_place = float(ver["t_place"]) if ver else 0.0
                        alert_feats.update({"t_shop": t_shop, "t_place": t_place, "mm_prob": float(mm_p or 0.0)})

                        # High-Precision Operating Point (Precision >= 90% target):
                        # Multimodal calibrated prob >= (mm_thr + 0.05) AND Temporal R(2+1)D >= 0.50 AND Visual/Pose support
                        eff_mm_thr = min(0.88, mm_thr + 0.05)
                        visual_support = (s_peak >= 0.32 or state.signals.shop_ema >= 0.25 or skel_prob >= 0.48)
                        mm_confirmed = bool(
                            mm_p is not None
                            and mm_p >= eff_mm_thr
                            and t_shop >= 0.50
                            and t_place < 0.28
                            and visual_support
                        )

                        if cooldown_ok and not veto_placing and not skel_hard_neg and mm_confirmed:
                            det_conf = self.calibrator.adjust_score(float(mm_p), alert_feats)
                            is_alert = True
                            disp_lbl = ALERT_MESSAGE
                        else:
                            if state.shop_crop.streak == 1 or (mm_p is not None and mm_p >= eff_mm_thr - 0.14):
                                disp_lbl = "Elinde"
                            # Lever 3 (Active Learning): archive borderline/uncertain candidates for pilot fine-tuning
                            cand_p = float(mm_p) if mm_p is not None else float(s_score * 0.75)
                            if (
                                self.config.active_learning_enabled
                                and not veto_placing
                                and not skel_hard_neg
                                and self.active_learner.should_capture(self._active_camera_name or self.config.camera_name, cand_p, now)
                            ):
                                cam_n = self._active_camera_name or self.config.camera_name
                                ring_pairs = self.camera.snapshot_ring_buffer_before(now, 4.0) if self.camera is not None else []
                                ring_frs = [fr for _, fr in ring_pairs] if ring_pairs else [frame.copy()]
                                self._io_worker.submit(
                                    self.active_learner.save_uncertain_sample,
                                    cam_n,
                                    cand_p,
                                    annotated.copy(),
                                    ring_frs,
                                    {"track_id": tid, "s_score": round(s_score, 3), "n_score": round(n_score, 3), "skel_prob": round(skel_prob, 3), "t_shop": round(t_shop, 3), "mm_prob": round(float(mm_p or 0.0), 3)},
                                    now,
                                )
                                self.stats["active_learning_saved"] = self.active_learner.saved_count
                    else:
                        # Eco profile fallback (dual-core PCs without R(2+1)D)
                        eco_hit = state.shop_crop.update(s_score, n_score, threshold=0.62, required_consecutive=3)
                        if cooldown_ok and not skel_hard_neg and eco_hit and n_score < 0.25:
                            det_conf = self.calibrator.adjust_score(float(s_score), alert_feats)
                            is_alert = True
                            disp_lbl = ALERT_MESSAGE
                else:
                    state.shop_crop.reset()
                    disp_lbl = "Kendi esyasi" if now <= state.own_return_suppress_until else "Normal"

            # 4) Lightweight O(1) Fall / Faint Detection (aspect ratio + head drop + stillness)
            is_fall_alert = False
            is_fallen = False
            if self.config.fall_detection_enabled:
                fall_res = self.fall_detector.update(tid, bbox, (fh, fw), now, kps=kps_f, confs=kcf_f)
                is_fall_alert = bool(fall_res["alert"])
                is_fallen = bool(fall_res["fallen"])

            if is_fall_alert:
                color = (40, 40, 255)
                label = f"ID:{tid} | DUSME / BAYILMA!"
            elif is_fallen:
                color = (40, 40, 255)
                label = f"ID:{tid} | YERDE HAREKETSIZ"
            elif is_alert:
                color = (0, 140, 255)
                label = f"ID:{tid} | {ALERT_MESSAGE} (%{int(det_conf * 100)})"
            elif disp_lbl == "Elinde":
                color = (0, 190, 255)
                label = f"ID:{tid} | Elinde"
            elif disp_lbl == "Kendi esyasi":
                color = (140, 200, 140)
                label = f"ID:{tid} | Kendi esyasi"
            else:
                color = (60, 210, 110)
                label = f"ID:{tid}"

            overlay_state = "alert" if (is_alert or is_fallen) else ("suspicious" if disp_lbl == "Elinde" else "normal")
            overlay_status = "DUSME / BAYILMA!" if is_fallen else (ALERT_MESSAGE if is_alert else disp_lbl)
            draw_person_overlay(
                annotated,
                bbox=bbox,
                track_id=tid,
                activity_label=disp_lbl,
                status_label=overlay_status,
                alert_state=overlay_state,
                mask=None,
                kps=kps_f if self.config.draw_skeleton else None,
                confs=kcf_f if self.config.draw_skeleton else None,
                pocket_box=state.intake.candidate_bag_box,
            )
            propagator_items.append({"track_id": tid, "bbox": bbox, "label": label, "color": color, "confirmed": is_alert or is_fallen})

            # Oxania Focus Circle & Auto-Crop Zoom priority selection
            if self.config.focus_zoom_enabled:
                if is_alert or is_fall_alert:
                    self._focus_until[tid] = now + 5.0
                if is_alert or is_fall_alert or now < self._focus_until.get(tid, 0.0):
                    focus_candidate = (tid, bbox, kps_f, kcf_f, state.intake.candidate_bag_box, "ACIL ODAK" if is_fallen else "ODAK")
                elif focus_candidate is None and disp_lbl == "Elinde":
                    focus_candidate = (tid, bbox, kps_f, kcf_f, state.intake.candidate_bag_box, "TAKIP")

            if is_alert:
                state.last_alert_time = now
                alert_feats["raw_conf"] = det_conf
                self._emit_alert(
                    frame=frame,
                    bbox=bbox,
                    confidence=det_conf,
                    reason=ALERT_MESSAGE,
                    track_id=tid,
                    kps=kps_f,
                    confs=kcf_f,
                    bag_box=state.intake.candidate_bag_box,
                    calib_features=alert_feats,
                )
            elif is_fall_alert:
                self._emit_alert(
                    frame=frame,
                    bbox=bbox,
                    confidence=0.92,
                    reason=FALL_ALERT_MESSAGE,
                    track_id=tid,
                    kps=kps_f,
                    confs=kcf_f,
                    bag_box=None,
                )

        # Store density heatmap (strided for old-PC efficiency)
        self._heatmap_tick += 1
        if self._heatmap_tick % max(1, self._heatmap_stride) == 0:
            self.heatmap.update(self._active_camera_name, active_foot_bboxes, (fh, fw))
        if self.config.heatmap_enabled:
            self.heatmap.render_overlay(annotated, self._active_camera_name, alpha=0.40)

        # Render Oxania green focus circle + magnified PiP auto-crop on top of live frame
        if self.config.focus_zoom_enabled and focus_candidate is not None:
            f_tid, f_bbox, f_kps, f_confs, f_bag, f_tag = focus_candidate
            render_oxania_focus_zoom(
                raw_frame=frame,
                annotated=annotated,
                bbox=f_bbox,
                track_id=f_tid,
                kps=f_kps,
                confs=f_confs,
                bag_box=f_bag,
                now=now,
                tag=f_tag,
            )

        if self._active_propagator is not None:
            self._active_propagator.update(propagator_items, now)
        stale = [tid for tid, st in self.tracks.items() if now - st.last_seen > 8.0]
        for tid in stale:
            del self.tracks[tid]
            self._focus_until.pop(tid, None)
        self.fall_detector.prune(set(self.tracks.keys()))
        self.stats["person_count"] = len(xyxy_list)
        return annotated

    def _draw_shelf(self, annotated: np.ndarray, shelf_px: Optional[Tuple[int, int, int, int]]) -> None:
        """Draw ONLY user-drawn shelf polygon/rect as a thin line; draw NOTHING if undrawn."""
        fh, fw = annotated.shape[:2]
        poly = self.shelf_polygon_pixels(self._active_camera_name, fw, fh)
        if poly is not None:
            cv2.polylines(annotated, [poly], isClosed=True, color=(255, 180, 40), thickness=1, lineType=cv2.LINE_AA)
            self.stats["shelf_ready"] = True
            return
        if shelf_px is None:
            self.stats["shelf_ready"] = False
            return
        rx1, ry1, rx2, ry2 = shelf_px
        cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (255, 180, 40), 1, cv2.LINE_AA)
        self.stats["shelf_ready"] = True

    def _evaluate_shelf_to_pocket(
        self,
        state: PersonTrackState,
        kps: np.ndarray,
        confs: np.ndarray,
        bbox: Tuple[int, int, int, int],
        shelf_roi: Tuple[int, int, int, int],
        now: float,
        shelf_ready: bool = False,
        shelf_poly: Optional[np.ndarray] = None,
    ) -> None:
        if now <= state.phone_suppress_until:
            state.suspicion_score = max(0.0, state.suspicion_score - 0.1)
            return
        x1, y1, x2, y2 = bbox
        rx1, ry1, rx2, ry2 = shelf_roi
        bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))

        def valid(idx: int) -> bool:
            return idx < len(confs) and confs[idx] > 0.35 and kps[idx][0] > 0 and kps[idx][1] > 0

        torso_pts = [kps[i] for i in (KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP, KP_R_HIP) if valid(i)]
        if not torso_pts:
            state.suspicion_score = max(0.0, state.suspicion_score - 0.05)
            return
        # Chest-up / face-only shots have no hips. Pocketing cannot be confirmed.
        if not valid(KP_L_HIP) and not valid(KP_R_HIP):
            state.suspicion_score = max(0.0, state.suspicion_score - 0.08)
            state.stage = "IDLE"
            return
        tcx, tcy = float(np.mean([p[0] for p in torso_pts])), float(np.mean([p[1] for p in torso_pts]))
        in_shelf, at_pocket = False, False
        for w_idx in (KP_L_WRIST, KP_R_WRIST):
            if valid(w_idx):
                wx, wy = float(kps[w_idx][0]), float(kps[w_idx][1])
                dx, dy = abs(wx - tcx) / bw, (wy - tcy) / bh
                if shelf_ready and dx > 0.34:
                    if shelf_poly is not None:
                        if cv2.pointPolygonTest(shelf_poly, (wx, wy), False) >= 0:
                            in_shelf = True
                    elif rx1 <= wx <= rx2 and ry1 <= wy <= ry2:
                        in_shelf = True
                if dx < 0.22 and -0.08 < dy < 0.38:
                    at_pocket = True

        zone = "shelf" if in_shelf else "pocket" if at_pocket else ""
        if zone == "":
            state.quiet_frames += 1
            if state.quiet_frames >= 12:
                state.hand_origin = ""
                if state.stage == "PLACING":
                    state.stage = "IDLE"
        else:
            state.quiet_frames = 0
            if state.hand_origin == "":
                state.hand_origin = zone

        # Pocket first, shelf second: item is going back onto the shelf.
        if state.hand_origin == "pocket" and in_shelf:
            state.stage = "PLACING"
            state.shelf_touch_frames = 0
            state.suspicion_score = max(0.0, state.suspicion_score - 0.2)
            return
        if state.stage == "PLACING" and at_pocket and not in_shelf:
            state.quiet_frames += 1
            if state.quiet_frames >= 6:
                state.stage = "IDLE"
                state.hand_origin = ""
                state.quiet_frames = 0
            state.suspicion_score = max(0.0, state.suspicion_score - 0.08)
            return

        if in_shelf and state.stage != "PLACING":
            state.shelf_touch_frames += 1
            if state.shelf_touch_frames >= 3:
                state.stage = "SHELF_TOUCH"
                state.shelf_touch_time = now
                if state.hand_origin == "":
                    state.hand_origin = "shelf"
        else:
            state.shelf_touch_frames = max(0, state.shelf_touch_frames - 1)
        if state.stage == "SHELF_TOUCH" and (now - state.shelf_touch_time) > 4.0:
            state.stage = "IDLE"
            state.hand_origin = ""
        if state.stage == "SHELF_TOUCH" and at_pocket and state.hand_origin == "shelf":
            state.suspicion_score = min(1.0, state.suspicion_score + 0.16)
        else:
            state.suspicion_score = max(0.0, state.suspicion_score - 0.04)

    def _extract_face_crop(self, body_crop: np.ndarray) -> np.ndarray:
        bh, bw = body_crop.shape[:2]
        got = self._infer_pose(body_crop)
        if got is not None:
            kps, confs = got
            pts = []
            for idx in (KP_NOSE, KP_L_EYE, KP_R_EYE, KP_L_EAR, KP_R_EAR):
                if self._kp_ok(kps, confs, idx, 0.35):
                    pts.append((float(kps[idx][0]), float(kps[idx][1])))
            if len(pts) >= 2:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                span_x = max(24.0, max(xs) - min(xs))
                span_y = max(24.0, max(ys) - min(ys))
                pad_x = span_x * 0.55
                pad_y = span_y * 0.90
                x1 = int(max(0, min(xs) - pad_x))
                y1 = int(max(0, min(ys) - pad_y))
                x2 = int(min(bw, max(xs) + pad_x))
                y2 = int(min(bh, max(ys) + pad_y * 1.2))
                crop = body_crop[y1:y2, x1:x2]
                if crop.size > 0 and crop.shape[0] >= 20 and crop.shape[1] >= 20:
                    return crop
        upper_h = max(32, int(bh * 0.45))
        upper = body_crop[0:upper_h, 0:bw]
        if self._yunet is not None and bw >= 20 and bh >= 20:
            try:
                self._yunet.setInputSize((bw, bh))
                _, faces = self._yunet.detect(body_crop)
                if faces is not None and len(faces) > 0:
                    fx, fy, fw, fh = max(faces, key=lambda f: float(f[14]) if len(f) > 14 else float(f[2] * f[3]))[:4]
                    pad_x, pad_y = int(fw * 0.25), int(fh * 0.25)
                    x1, y1 = max(0, int(fx) - pad_x), max(0, int(fy) - pad_y)
                    x2, y2 = min(bw, int(fx + fw) + pad_x), min(bh, int(fy + fh) + pad_y)
                    crop = body_crop[y1:y2, x1:x2]
                    if crop.size > 0 and crop.shape[0] >= 20 and crop.shape[1] >= 20:
                        return crop
            except Exception:
                pass
        try:
            if self.face_cascade is not None and not self.face_cascade.empty():
                gray = cv2.cvtColor(upper, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(28, 28))
                if len(faces) > 0:
                    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                    x1, y1 = max(0, fx - int(fw * 0.35)), max(0, fy - int(fh * 0.35))
                    x2, y2 = min(bw, fx + fw + int(fw * 0.35)), min(upper_h, fy + fh + int(fh * 0.35))
                    crop = upper[y1:y2, x1:x2]
                    if crop.size > 0:
                        return crop
        except Exception:
            pass
        cx1, cx2 = int(bw * 0.15), int(bw * 0.85)
        head_h = max(32, int(bh * 0.38))
        fb = body_crop[0:head_h, cx1:cx2]
        return fb if fb.size > 0 else upper

    def _record_30s_clip_worker(self, event: Dict[str, Any], pre_frames: List[np.ndarray], out_path: Path) -> None:
        self._active_recordings += 1
        self.stats["recording_clips"] = self._active_recordings
        try:
            fps = max(5, self.config.clip_fps)
            post_frames: List[np.ndarray] = []
            post_count = self.config.clip_post_seconds * fps
            interval = 1.0 / float(fps)
            for _ in range(post_count):
                if not self.running:
                    break
                t_start = time.time()
                f = self.camera.read() if self.camera and self.camera.connected else None
                if f is not None:
                    h, w = f.shape[:2]
                    if w > 640:
                        f = cv2.resize(f, (640, int(h * (640.0 / w))))
                    post_frames.append(f)
                elapsed = time.time() - t_start
                if elapsed < interval:
                    time.sleep(interval - elapsed)

            all_frames = pre_frames + post_frames
            if not all_frames:
                event["video_status"] = "failed"
                return

            fh, fw = all_frames[0].shape[:2]
            writer, used_codec = RamVideoRingBuffer._open_writer(out_path, fw, fh, float(fps))
            if writer is None:
                event["video_status"] = "failed"
                return
            for fr in all_frames:
                if fr.shape[1] != fw or fr.shape[0] != fh:
                    fr = cv2.resize(fr, (fw, fh))
                cv2.putText(fr, f"GHOST DETECTION | {event['timestamp']} | {event['camera_name']}", (10, fh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
                writer.write(fr)
            writer.release()
            event["video_status"] = "ready"
            event["video_codec"] = used_codec
            event["video_duration_sec"] = round(len(all_frames) / float(fps), 1)
        except Exception:
            event["video_status"] = "failed"
        finally:
            if self.alert_store is not None:
                try:
                    self.alert_store.update_video(
                        str(event.get("id", "")),
                        str(event.get("video_status", "failed")),
                        float(event.get("video_duration_sec", 0.0)),
                    )
                except Exception:
                    pass
            self._active_recordings = max(0, self._active_recordings - 1)
            self.stats["recording_clips"] = self._active_recordings

    def record_alert_feedback(self, alert_id: str, verdict: str, false_alarm_reason: str = "") -> Optional[Dict[str, Any]]:
        v_low = str(verdict or "").strip().lower()
        store_verdict = "confirmed" if v_low == "keep_evidence" else verdict
        result = self.alert_store.record_feedback(alert_id, store_verdict) if self.alert_store is not None else None
        new_status = "keep_evidence" if v_low == "keep_evidence" else (
            result["status"] if result else ("caught" if v_low in ("confirmed", "caught", "hirsizlik") else "false_alarm")
        )
        matched: Optional[Dict[str, Any]] = None
        for item in self.alerts_history:
            if str(item.get("id", "")) == str(alert_id):
                item["status"] = new_status
                if false_alarm_reason:
                    item["false_alarm_reason"] = false_alarm_reason
                if v_low in ("confirmed", "caught", "hirsizlik", "keep_evidence"):
                    item["keep_evidence"] = True
                matched = item
                break
        # Update Incident Case + structured false-alarm reason metadata
        try:
            self.incidents.record_feedback_meta(alert_id, verdict, reason=false_alarm_reason)
        except Exception:
            pass
        # Feed Serverless Store-Local Auto-Calibrator & Pilot Active-Learning Labeled Archive
        if v_low != "keep_evidence":
            try:
                cal_sum = self.calibrator.record_verdict(alert_id, verdict, alert_record=matched)
                self.stats["calibration"] = cal_sum
            except Exception as exc:
                self._logger.warning("Magaza kalibrasyonu guncellenemedi: %s", exc)
            try:
                self.active_learner.record_operator_label(matched, verdict, false_alarm_reason=false_alarm_reason)
            except Exception:
                pass
        return result or {"id": alert_id, "status": new_status}

    def _emit_alert(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        confidence: float,
        reason: str,
        track_id: int,
        kps: Optional[np.ndarray] = None,
        confs: Optional[np.ndarray] = None,
        bag_box: Optional[Tuple[int, int, int, int]] = None,
        calib_features: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        pad_x, pad_y = int((x2 - x1) * 0.22), int((y2 - y1) * 0.14)
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        body_crop = frame[cy1:cy2, cx1:cx2]
        if body_crop.size == 0:
            body_crop = frame
            cx1, cy1 = 0, 0
        # KVKK: face close-up crop is OFF by default; only extract & save when explicitly enabled
        save_face = bool(self.config.save_face_crops)
        face_crop = self._extract_face_crop(body_crop) if save_face else None

        alert_id = str(uuid.uuid4())[:8]
        ts = datetime.now()
        ts_str = ts.strftime("%Y%m%d_%H%M%S")
        body_file = self.alerts_path / f"body_{ts_str}_{alert_id}.jpg"
        face_file = (self.alerts_path / f"face_{ts_str}_{alert_id}.jpg") if save_face else None
        full_file = self.alerts_path / f"frame_{ts_str}_{alert_id}.jpg"
        clip_file = self.alerts_path / f"clip_{ts_str}_{alert_id}.mp4"

        if self.config.focus_zoom_enabled and body_crop.size > 0:
            body_copy = highlight_body_evidence(body_crop, bbox, (cx1, cy1), kps=kps, confs=confs, bag_box=bag_box)
        else:
            body_copy = body_crop.copy()
        face_copy = face_crop.copy() if face_crop is not None else None
        frame_copy = frame.copy()

        _, crop_buf = cv2.imencode(".jpg", body_copy, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        event = {
            "id": alert_id,
            "timestamp": ts.strftime("%d.%m.%Y %H:%M:%S"),
            "camera_name": self._active_camera_name or self.config.camera_name,
            "track_id": track_id,
            "confidence": round(confidence * 100, 1),
            "reason": reason,
            "suspect_image_base64": base64.b64encode(crop_buf.tobytes()).decode("ascii"),
            "suspect_image_path": str(body_file.resolve()),
            "face_image_path": str(face_file.resolve()) if face_file is not None else "",
            "full_frame_path": str(full_file.resolve()),
            "video_path": str(clip_file.resolve()),
            "video_status": "recording",
            "video_duration_sec": 0.0,
            "status": "pending",
        }

        # Group into KVKK-safe Incident Case (same shopper across aisles/session)
        torso_sig = compute_torso_signature(body_crop)
        self.incidents.assign_case(event, torso_sig=torso_sig)

        self.alerts_history.insert(0, event)
        if len(self.alerts_history) > 100:
            self.alerts_history.pop()
        self.stats["total_alerts"] = len(self.alerts_history)
        if calib_features is not None:
            self.calibrator.remember_alert_features(alert_id, event["camera_name"], calib_features)

        # Offload all disk JPEG writes + SQLite persistence + optional Telegram body-only alert
        def _persist_evidence() -> None:
            try:
                cv2.imwrite(str(body_file), body_copy, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if face_file is not None and face_copy is not None:
                    cv2.imwrite(str(face_file), face_copy, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
                cv2.imwrite(str(full_file), frame_copy, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            except Exception as exc:
                self._logger.warning("Kanit goruntusu kaydedilemedi: %s", exc)
            if self.alert_store is not None:
                try:
                    self.alert_store.save_alert(event)
                    if len(self.alerts_history) % 10 == 0:
                        self.alert_store.cleanup()
                except Exception as exc:
                    self._logger.warning("Alarm DB kaydi basarisiz: %s", exc)
            # Optional Telegram notification: body JPEG ONLY (never face JPEG!)
            if self.config.telegram_bot_token and self.config.telegram_chat_id:
                send_telegram_alert_async(
                    self.config.telegram_bot_token,
                    self.config.telegram_chat_id,
                    event,
                    body_image_path=body_file,
                    logger=self._logger,
                )

        self._io_worker.submit(_persist_evidence)

        alert_ts = time.time()
        cam_ref = self.camera
        pre_pairs = (
            cam_ref.snapshot_ring_buffer_before(alert_ts, float(self.config.clip_pre_seconds))
            if cam_ref is not None
            else [(alert_ts, frame_copy)]
        )
        if not pre_pairs:
            h0, w0 = frame_copy.shape[:2]
            small_ref = cv2.resize(frame_copy, (640, max(2, int(h0 * (640.0 / w0))))) if w0 > 640 else frame_copy
            pre_pairs = [(alert_ts, small_ref)]

        def _update_db(ev_done: Dict[str, Any]) -> None:
            if self.alert_store is not None:
                try:
                    self.alert_store.update_video(
                        str(ev_done.get("id", "")),
                        str(ev_done.get("video_status", "failed")),
                        float(ev_done.get("video_duration_sec", 0.0)),
                    )
                except Exception as db_exc:
                    self._logger.warning("kayit kuyrugu DB guncelleme hatasi: %s", db_exc)
            if self.on_video_ready is not None:
                try:
                    self.on_video_ready(ev_done)
                except Exception:
                    pass

        focus_norm: Optional[Tuple[float, float, float]] = None
        if self.config.focus_zoom_enabled and w > 1 and h > 1:
            fcx, fcy, frad = compute_focus_point(bbox, kps=kps, confs=confs, bag_box=bag_box)
            focus_norm = (fcx / float(w), fcy / float(h), frad / float(min(w, h)))

        self.clip_queue.submit(
            event=event,
            pre_frames=pre_pairs,
            out_path=clip_file,
            alert_ts=alert_ts,
            post_seconds=float(self.config.clip_post_seconds),
            clip_fps=float(self.config.clip_fps),
            get_post_frames=(cam_ref.snapshot_ring_buffer_after if cam_ref is not None else None),
            on_finish=_update_db,
            on_drop=_update_db,
            logger=self._logger,
            focus_norm=focus_norm,
        )
        self.stats["recording_clips"] = self.clip_queue.active_count
        self.stats["clip_queue_pending"] = self.clip_queue.pending_count

        # Sub-millisecond event-driven pub/sub (ZeroMQ PUB + optional Redis Streams)
        self.event_bus.publish(
            "alert",
            {
                "id": alert_id,
                "camera_name": event["camera_name"],
                "track_id": track_id,
                "confidence": event["confidence"],
                "reason": reason,
                "video_path": event["video_path"],
            },
        )
        if self.on_alert is not None:
            self.on_alert(event)
        return event
