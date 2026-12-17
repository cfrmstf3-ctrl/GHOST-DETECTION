"""Core Detector Data Models, Configuration & Multi-Person Trackers.

Extracted from `detector.py` so data contracts, tracking, and scene stubs live
in a concise, independently testable module.
"""

from __future__ import annotations

import collections
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from active_learning import CameraQualityMonitor
from alarm_gate import TrackHistory
from behavior_analyzer import PersonBehaviorTrack
from body_intake_rule import BodyIntakeState, ShopCropRuleState
from camera_adapter import LegacyCameraAdapter
from decision_engine import CustomerFSM, TemporalVoteTrack
from fusion_engine import TrackSignalState
from garment_parser import Stage2ItemState
from native_accel import OneEuroPoseFilter, greedy_track_assign
from pipeline_utils import FramePreprocessor, LightweightBoxPropagator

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
CONCEAL_FRAMES_TO_ALERT = 4
CONCEAL_WINDOW_LEN = 6
CCTV_FALLBACK_CONF = float(os.environ.get("GHOST_CCTV_CONF", "0.60"))
CCTV_FALLBACK_FRAMES = int(os.environ.get("GHOST_CCTV_K", "2"))
CCTV_WINDOW_LEN = 8
TEMPORAL_CONFIRM_THR = float(os.environ.get("GHOST_TEMPORAL_CONFIRM", "0.25"))
# Temporal sentinel: a second candidate source that watches every person's whole-body movement with
# the R(2+1)D model, so concealment the hand rule cannot see (back to the camera, hands hidden) still
# alarms. Fires when two consecutive windows agree above the threshold.
TEMPORAL_DIRECT_ENABLED = os.environ.get("GHOST_TEMPORAL_DIRECT", "0") == "1"
TEMPORAL_DIRECT_THRESHOLD = float(os.environ.get("GHOST_TEMPORAL_THR", "0.82"))
SENTINEL_INTERVAL_SEC = float(os.environ.get("GHOST_SENTINEL_EVERY", "1.2"))
# "train" = the padding the model was trained with (20 % / 14 %); "live2x" = the 2x box of the crop tube.
SENTINEL_CROP = os.environ.get("GHOST_SENTINEL_CROP", "train").strip().lower()
SENTINEL_ALERT_MESSAGE = "Supheli gizleme hareketi (govde). Cikista kontrol edin."
TEMPORAL_EVAL_EVERY = 4
# Motion gate: the longest a camera may skip analysis while no motion is seen (see _has_motion).
MOTION_PROBE_SEC = 1.0
# ...and how long it stays awake after its last analysis that saw a person.
PERSON_HOLD_SEC = 3.0


# YOLO26 nano family (NMS-free end-to-end head). YOLOv8 weights are no longer shipped.
DEFAULT_POSE_MODEL = "yolo26n-pose.pt"
DEFAULT_OBJECT_MODEL = "yolo26n.pt"
DEFAULT_SEG_MODEL = "yolo26n-seg.pt"


def migrate_model_path(saved: Any) -> str:
    """Settings saved by older versions point at YOLOv8 weights that are no longer installed."""
    name = str(saved or "").strip()
    if not name:
        return DEFAULT_POSE_MODEL
    low = Path(name).name.lower()
    if low.startswith("yolov8") or low.startswith("yolo11"):
        return DEFAULT_POSE_MODEL
    return name


@dataclass
class DetectorConfig:
    source: str = "0"
    camera_name: str = "Kamera 1"
    model_path: str = DEFAULT_POSE_MODEL
    object_model_path: str = DEFAULT_OBJECT_MODEL
    seg_model_path: str = DEFAULT_SEG_MODEL
    pose_model_path: str = DEFAULT_POSE_MODEL
    mode: str = "pose"
    draw_masks: bool = False
    draw_skeleton: bool = True
    strict_three_stage: bool = False
    use_fsm_gating: bool = True
    adaptive_threshold: bool = False
    dual_stream_hand_crop: bool = False
    dynamic_frame_skip: bool = True
    smoothing_votes: int = 3
    active_learning_enabled: bool = False
    sensitivity: float = 0.65
    conf_threshold: float = 0.30
    nms_iou: float = 0.50
    agnostic_nms: bool = True
    tta_mode: str = "off"
    imgsz: int = 448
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
    save_face_crops: bool = False
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    notify_from: str = "09:00"
    notify_until: str = "22:00"
    email_sender: str = ""
    email_password: str = field(default="", repr=False)
    email_receiver: str = ""
    smtp_server: str = ""
    smtp_port: int = 587
    loiter_seconds: float = 60.0
    extra_cameras: str = ""
    performance_profile: str = "balanced"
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
    sentinel_tube: Deque[np.ndarray] = field(default_factory=lambda: collections.deque(maxlen=24))
    sentinel_probs: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=3))
    sentinel_ts: float = 0.0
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
    last_person_score: float = 0.0
    torso_hist: Optional[np.ndarray] = None
    last_emb_512: Optional[np.ndarray] = None
    yolo_shop_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=24))
    yolo_susp_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=24))
    yolo_norm_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=24))
    pose_conceal_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=24))
    temp_shop_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=8))
    temp_norm_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=8))
    temp_place_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=8))
    last_features: Dict[str, float] = field(default_factory=dict)
    # Learned alarm gate: per-person rolling record + the candidate waiting for confirmation.
    gate_hist: TrackHistory = field(default_factory=TrackHistory)
    gate_pending: Optional[Dict[str, Any]] = None
    last_refine_ts: float = -1e9


class IoUTracker:
    """Stable track IDs per camera with occlusion/ID-loss re-association."""

    def __init__(self, max_missed: int = 20, start_id: int = 1, reassoc_scale: float = 0.72) -> None:
        self._next = int(start_id)
        self._max_missed = max(0, int(max_missed))
        # Centre distance (x box size) within which a box with no IoU overlap still keeps its ID.
        self._reassoc_scale = float(reassoc_scale)
        self._prev: List[Tuple[int, Tuple[float, float, float, float], int]] = []

    def alive_ids(self) -> set:
        return {int(p[0]) for p in self._prev}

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
        ids: List[int] = [-1] * n_det
        cur_boxes = [
            (float(det_arr[j, 0]), float(det_arr[j, 1]), float(det_arr[j, 2]), float(det_arr[j, 3]))
            for j in range(n_det)
        ]

        if self._prev:
            prev_boxes = np.asarray([p[1] for p in self._prev], dtype=np.float32)
            prev_ids = [int(p[0]) for p in self._prev]
            matched_ids, matched_prev = greedy_track_assign(prev_boxes, prev_ids, det_arr, iou_thr=0.22)
            for j in range(n_det):
                mp = int(matched_prev[j])
                if mp >= 0:
                    used.add(mp)
                    ids[j] = int(matched_ids[j])

            # Soft spatial re-association when shopper bends behind a shelf or briefly loses IoU overlap
            for j in range(n_det):
                if ids[j] >= 0:
                    continue
                ax1, ay1, ax2, ay2 = cur_boxes[j]
                acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
                asz = max(24.0, max(ax2 - ax1, ay2 - ay1))
                best_k = -1
                best_d = self._reassoc_scale * asz
                for k, (pid, pbox, _m) in enumerate(self._prev):
                    if k in used:
                        continue
                    px1, py1, px2, py2 = pbox
                    psz = max(24.0, max(px2 - px1, py2 - py1))
                    ratio = asz / max(1.0, psz)
                    if ratio < 0.45 or ratio > 2.2:
                        continue
                    dist = float(np.hypot(acx - 0.5 * (px1 + px2), acy - 0.5 * (py1 + py2)))
                    if dist < best_d:
                        best_d = dist
                        best_k = k
                if best_k >= 0:
                    used.add(best_k)
                    ids[j] = int(self._prev[best_k][0])

        fresh: List[Tuple[int, Tuple[float, float, float, float], int]] = []
        for j in range(n_det):
            if ids[j] < 0:
                ids[j] = self._next
                self._next += 1
            fresh.append((ids[j], cur_boxes[j], 0))

        for j, (pid, prev, missed) in enumerate(self._prev):
            if j not in used and missed < self._max_missed:
                fresh.append((pid, prev, missed + 1))
        self._prev = fresh
        return np.asarray(ids, dtype=int)


class PersonTracker:
    """BoxMOT ByteTrack when present locally, otherwise occlusion-tolerant IoU overlap tracking."""

    def __init__(self, max_missed: int = 20) -> None:
        self._iou = IoUTracker(max_missed=max_missed)
        self.backend = "iou"
        self._bt: Any = None
        try:
            root = Path(__file__).resolve().parent / "third_party" / "boxmot-master"
            if root.is_dir() and str(root) not in sys.path:
                sys.path.insert(0, str(root))
            from boxmot.trackers.bytetrack.tracker import ByteTrack  # type: ignore

            self._bt = ByteTrack()
            self.backend = "boxmot-bytetrack"
        except (ImportError, OSError, RuntimeError):
            self._bt = None

    def assign(self, boxes: np.ndarray) -> np.ndarray:
        n = 0 if boxes is None else len(boxes)
        if self._bt is None or n == 0:
            if self._bt is not None and n == 0:
                try:
                    self._bt.update(np.zeros((0, 6), dtype=np.float32))
                except (ValueError, RuntimeError, IndexError):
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
        except (ValueError, RuntimeError, IndexError):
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
    """Disabled auto-scene stub: walls are never guessed as REYON and standing people never become KASA."""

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
    camera: LegacyCameraAdapter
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
    # Display thread -> network thread hand-off (newest camera frame, full-res and <=960 px work size)
    # (seq, raw frame, work frame), replaced as one tuple so readers never see a torn pair
    latest: Optional[Tuple[int, np.ndarray, np.ndarray]] = None
    analyzed_seq: int = 0
    drawn_seq: int = 0
    # Per-camera analysis rate: every camera should be watched at the same rate, so measure each.
    analyze_count: int = 0
    analyze_fps: float = 0.0
    last_analyzed_ts: float = 0.0
    last_picked_ts: float = 0.0  # stage A serves the camera waited on longest first
    # Focus-zoom target chosen by the network thread: (track_id, tag, until_ts)
    focus: Optional[Tuple[int, str, float]] = None
    # Crowd scan (people too small for the pose network): own IDs, scan schedule, sightings per ID
    # Small walking people move far between scans: wider re-association than the pose tracker.
    crowd_tracker: IoUTracker = field(default_factory=lambda: IoUTracker(max_missed=6, start_id=1, reassoc_scale=1.25))
    crowd_next_ts: float = 0.0
    crowd_rest_until: float = 0.0
    crowd_hot_until: float = 0.0
    crowd_hits: Dict[int, int] = field(default_factory=dict)
    crowd_last: Dict[int, Tuple[Tuple[int, int, int, int], float]] = field(default_factory=dict)
    crowd_count: int = 0
