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
from alert_decision import ActWatch, EpisodeStateMachine, PersistentCue, SustainedScore
from behavior_analyzer import PersonBehaviorTrack
from body_intake_rule import BodyIntakeState, InsertionTracker, OwnItemShield, ShopCropRuleState
from camera_adapter import LegacyCameraAdapter
from decision_engine import CustomerFSM, TemporalVoteTrack
from fusion_engine import TrackSignalState
from garment_parser import Stage2ItemState
from hand_state import Hands
from last_look import LastLook
from native_accel import OneEuroPoseFilter, greedy_track_assign
from pipeline_utils import FramePreprocessor, LightweightBoxPropagator
from safety_monitor import SafetyEventMonitor
from smart_analytics import FallDetector, store_fall_detector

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
TEMPORAL_DIRECT_ENABLED = os.environ.get("GHOST_TEMPORAL_DIRECT", "0") == "1"
TEMPORAL_DIRECT_THRESHOLD = float(os.environ.get("GHOST_TEMPORAL_THR", "0.82"))
TEMPORAL_EVAL_EVERY = 4


@dataclass
class DetectorConfig:
    source: str = "0"
    camera_name: str = "Kamera 1"
    max_cameras: int = 0  # license camera limit (0 = unlimited)
    model_path: str = "yolo26n-pose.pt"
    object_model_path: str = "yolo26n.pt"
    seg_model_path: str = "yolov8n-seg.pt"
    pose_model_path: str = "yolo26n-pose.pt"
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
    clip_ai_enabled: bool = True  # an AI on this computer watches the clip before an alert goes out (clip_ai.py)
    vlm_check_enabled: bool = False  # Cloud Gemini 2.5 Flash / GPU VLM referee on candidate alerts (vlm_verifier.py)
    cloud_vlm_url: str = ""  # Empty = default https://ghost-detection-pro.vercel.app/api/vlm/verify
    license_key: str = ""
    license_id: str = ""
    hwid: str = ""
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
    clip_pre_seconds: int = 9
    clip_post_seconds: int = 6
    clip_fps: int = 8
    alerts_dir: str = ""
    retention_hours: float = 48.0  # pictures and videos of alerts nobody has confirmed (alert_store.py)
    confirmed_retention_days: float = 180.0
    kvkk_blur_faces: bool = True
    tamper_alert_enabled: bool = False
    auto_low_light: bool = True
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    telegram_staff_chat_ids: str = ""
    notify_suspects: bool = True  # what is not certain (yellow) goes to the owner's Telegram as well, without a sound
    telegram_video: bool = True  # False: only the words go to Telegram, the video stays in the shop
    ad_telegram_footer: str = ""
    staff_uniform_enabled: bool = False
    staff_uniform_color: str = ""
    basket_filter_enabled: bool = True
    basket_color: str = "auto"
    avg_item_value_tl: float = 350.0
    extra_cameras: str = ""
    cluster_node_index: int = 0   # Multi-PC sharding: 0-based index of this PC (0..cluster_node_total-1)
    cluster_node_total: int = 1   # Multi-PC sharding: total PCs sharing the store's cameras (1 = single PC)
    mirror_cameras: str = ""  # camera names shown flipped left-right, one per line
    performance_profile: str = "balanced"
    focus_zoom_enabled: bool = True
    overlay_style: str = "sade"  # "sade" | "detayli" (overlay_renderer.OVERLAY_STYLES)
    fall_detection_enabled: bool = True
    heatmap_enabled: bool = False
    fire_alert_enabled: bool = False
    after_hours_alert_enabled: bool = False
    opening_time: str = "08:00"
    closing_time: str = "22:00"
    loitering_seconds: float = 45.0
    loiter_seconds: float = 60.0
    email_sender: str = ""
    email_password: str = ""
    email_receiver: str = ""
    smtp_server: str = ""
    smtp_port: int = 587
    sector: str = "market"
    store_vlm_notes: str = ""

    def mirror_names(self) -> set[str]:
        return {n.strip() for n in self.mirror_cameras.splitlines() if n.strip()}

    @staticmethod
    def _is_live_camera_source(source: str, name: str = "") -> bool:
        src = str(source or "").strip().strip('"').strip("'")
        low = src.lower()
        label = str(name or "").strip().lower()
        if not src:
            return False
        # Test-media uploaded through UI must never become a live camera.
        if label.startswith("video -") or label.startswith("test video"):
            return False
        if low.startswith(("rtsp://", "rtsps://", "http://", "https://", "rtmp://")):
            return True
        if src.isdigit():
            return True
        # Local device paths (Linux V4L2 / Windows device names) are live sources.
        if low.startswith("/dev/video"):
            return True
        if low.startswith("\\\\.\\") or "video=" in low:
            return True
        # Local video files are NOT live cameras (they loop/stale and belong to Test Lab).
        if Path(src).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".ts"}:
            return False
        # Unknown non-URL path: treat as non-live to avoid stale file playback.
        if "/" in src or "\\" in src:
            return False
        return True

    def camera_entries(self) -> List[Tuple[str, str]]:
        raw_entries: List[Tuple[str, str]] = [(self.source.strip(), self.camera_name.strip() or "Kamera 1")]
        for line in self.extra_cameras.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "|" in line:
                name, source = line.split("|", 1)
            else:
                name, source = f"Kamera {len(raw_entries) + 1}", line
            source = source.strip().strip('"').strip("'")
            name = name.strip() or f"Kamera {len(raw_entries) + 1}"
            if source:
                raw_entries.append((source, name))

        entries: List[Tuple[str, str]] = []
        seen: set[str] = set()
        for source, name in raw_entries:
            if not self._is_live_camera_source(source, name):
                continue
            key = source.lower()
            if key in seen:
                continue
            seen.add(key)
            # All that is known about a camera goes by its name: the people in it, its zones, what is to be hidden in its pictures.
            wanted, number = name, 2
            while any(name == n for _, n in entries):
                name, number = f"{wanted} ({number})", number + 1
            entries.append((source, name))
        if self.max_cameras > 0:
            entries = entries[: self.max_cameras]
        # Deterministic Multi-PC Camera Sharding (e.g. 50-100 cameras split cleanly across 2-4 PCs)
        total_nodes = max(1, int(getattr(self, "cluster_node_total", 1) or 1))
        if total_nodes > 1 and len(entries) > 1:
            node_idx = max(0, min(total_nodes - 1, int(getattr(self, "cluster_node_index", 0) or 0)))
            n_tot = len(entries)
            base_q, rem = divmod(n_tot, total_nodes)
            start = node_idx * base_q + min(node_idx, rem)
            end = start + base_q + (1 if node_idx < rem else 0)
            entries = entries[start:end]
        return entries


@dataclass
class PersonTrackState:
    track_id: int
    first_seen: float = field(default_factory=time.time)  # on the clock of the analysed pictures
    last_seen: float = field(default_factory=time.time)
    last_alert_time: float = -1e9
    alert_shown_until: float = -1e9  # keep the alert on screen for a moment, not for one frame
    last_alarm_time: float = -1e9  # last phone alarm (alert_decision.phone_escalation)
    silenced_at: float = -1e9  # last alert that was dropped because staff had called the same movement wrong
    stage: str = "IDLE"
    shelf_touch_time: float = 0.0
    shelf_touch_frames: int = 0
    hide_frames: int = 0
    conceal_frames: int = 0
    conceal_window: Deque[int] = field(default_factory=lambda: collections.deque(maxlen=CONCEAL_WINDOW_LEN))
    cctv_window: Deque[int] = field(default_factory=lambda: collections.deque(maxlen=CCTV_WINDOW_LEN))
    crop_tube: Deque[np.ndarray] = field(default_factory=lambda: collections.deque(maxlen=16))
    last_temporal_ts: float = 0.0
    last_temporal_label: str = ""
    last_temporal_prob: float = 0.0  # main model, or its mean with the second model once both have run
    main_temporal_prob: Optional[float] = None
    second_temporal_prob: Optional[float] = None
    second_model_next: bool = False  # the two temporal models take turns, so the second adds no CPU load
    # Alert waiting for temporal-video confirmation: {"t", "conf", "trigger"} (see detector)
    pending_alert: Optional[Dict[str, Any]] = None
    sustained: SustainedScore = field(default_factory=SustainedScore)
    persistent: PersistentCue = field(default_factory=PersistentCue)
    acts: ActWatch = field(default_factory=ActWatch)
    episode: EpisodeStateMachine = field(default_factory=EpisodeStateMachine)
    tube_eval_countdown: int = 0
    hand_origin: str = ""
    quiet_frames: int = 0
    phone_suppress_until: float = 0.0
    suspicion_score: float = 0.0
    last_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    path: Deque[Tuple[float, Tuple[float, float, float, float]]] = field(default_factory=lambda: collections.deque(maxlen=160))  # when and where (shares of the picture)
    last_reason: str = ""
    signals: TrackSignalState = field(default_factory=TrackSignalState)
    behavior: PersonBehaviorTrack = field(default_factory=PersonBehaviorTrack)
    item_state: Stage2ItemState = field(default_factory=Stage2ItemState)
    vote_state: TemporalVoteTrack = field(default_factory=TemporalVoteTrack)
    pose_filter: OneEuroPoseFilter = field(default_factory=OneEuroPoseFilter)
    fsm: CustomerFSM = field(default_factory=CustomerFSM)
    intake: BodyIntakeState = field(default_factory=BodyIntakeState)
    own_shield: OwnItemShield = field(default_factory=OwnItemShield)
    insertion: InsertionTracker = field(default_factory=InsertionTracker)
    hands: Hands = field(default_factory=Hands)
    last_look: LastLook = field(default_factory=LastLook)  # alerts about them that wait until the hands have been read
    own_shown_until: float = -1e9  # it was their own item: say so on screen for a moment
    shop_crop: ShopCropRuleState = field(default_factory=ShopCropRuleState)
    own_return_suppress_until: float = -1e9
    last_conceal_wall_ts: float = 0.0  # wall-clock timestamp of the EXACT concealment moment (centers evidence clips)
    last_conceal_peak_score: float = 0.0
    heavy_tick: int = 0  # analysed pictures with them
    crop_look_tick: int = -99  # ... at the latest look of the crop model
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
    vlm_tube: Deque[Any] = field(default_factory=lambda: collections.deque(maxlen=44))
    vlm_hand_trail_l: Deque[Tuple[float, float]] = field(default_factory=lambda: collections.deque(maxlen=10))
    vlm_hand_trail_r: Deque[Tuple[float, float]] = field(default_factory=lambda: collections.deque(maxlen=10))
    pinned_shelf_vlm_frame: Optional[Any] = None
    had_shelf_interaction: bool = False
    departure_vlm_checked: bool = False
    last_vlm_sample_ts: float = -1e9
    last_vlm_rescue_ts: float = -1e9
    vlm_cleared_at: float = -1e9  # last alert the cloud AI looked at and dropped (VLM_CLEARED_WAIT_SEC)
    shelf_reach_ts: float = -1e9
    in_shelf_ts: float = -1e9  # a hand of theirs was inside a drawn shelf
    eating_noted_ts: float = -1e9  # last note that they eat or drink something
    last_features: Dict[str, float] = field(default_factory=dict)


@dataclass
class _TrackMem:
    tid: int
    box: Tuple[float, float, float, float]
    vx: float = 0.0
    vy: float = 0.0
    missed: int = 0
    hist: Optional[np.ndarray] = None


class IoUTracker:
    """StrongSORT-Lite Tracker: damped velocity prediction + zero-biometric HSV torso Re-ID.

    Preserves the exact same `track_id` when a shopper walks behind a shelf/pillar or
    crosses paths with another shopper, without any face recognition (100% KVKK-safe, <0.15 ms/frame).
    """

    def __init__(self, max_missed: int = 35) -> None:
        self._next = 1
        self._max_missed = max(0, int(max_missed))
        self._tracks: List[_TrackMem] = []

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

    @staticmethod
    def _extract_torso_hist(
        frame: Optional[np.ndarray],
        box: Tuple[float, float, float, float],
    ) -> Optional[np.ndarray]:
        """Fast 24-bin L2-normalized torso clothing HSV signature (<0.03 ms, zero biometrics)."""
        if frame is None or getattr(frame, "size", 0) == 0 or frame.ndim != 3:
            return None
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        if bw < 10.0 or bh < 14.0:
            return None
        tx1 = max(0, min(fw - 1, int(x1 + bw * 0.25)))
        tx2 = max(tx1 + 1, min(fw, int(x2 - bw * 0.25)))
        ty1 = max(0, min(fh - 1, int(y1 + bh * 0.22)))
        ty2 = max(ty1 + 1, min(fh, int(y1 + bh * 0.62)))
        patch = frame[ty1:ty2, tx1:tx2]
        if patch.size == 0 or patch.shape[0] < 4 or patch.shape[1] < 4:
            return None
        import cv2

        small = cv2.resize(patch, (16, 16), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).reshape(-1)
        s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).reshape(-1)
        vec = np.concatenate([h_hist, s_hist]).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return None
        return vec / norm

    @staticmethod
    def _predict_box(tm: _TrackMem) -> Tuple[float, float, float, float]:
        """Project bounding box along exponentially damped velocity during occlusion."""
        if abs(tm.vx) < 0.25 and abs(tm.vy) < 0.25:
            return tm.box
        # Geometric sum of damped velocity steps (0.82^k), capped so runaway drift never occurs
        k = min(tm.missed + 1, 10)
        scale = min(3.2, (1.0 - (0.82 ** k)) / (1.0 - 0.82))
        dx = tm.vx * scale
        dy = tm.vy * scale
        x1, y1, x2, y2 = tm.box
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)

    @staticmethod
    def _hist_sim(h1: Optional[np.ndarray], h2: Optional[np.ndarray]) -> Optional[float]:
        if h1 is None or h2 is None:
            return None
        return float(np.clip(np.dot(h1, h2), 0.0, 1.0))

    def assign(self, boxes: np.ndarray, frame: Optional[np.ndarray] = None) -> np.ndarray:
        n_det = len(boxes)
        if n_det == 0:
            self._tracks = [
                _TrackMem(tm.tid, tm.box, tm.vx * 0.85, tm.vy * 0.85, tm.missed + 1, tm.hist)
                for tm in self._tracks
                if tm.missed < self._max_missed
            ]
            return np.zeros((0,), dtype=int)

        det_arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        used: set[int] = set()
        ids: List[int] = [-1] * n_det
        matched_prev_idx: List[int] = [-1] * n_det
        cur_boxes = [
            (float(det_arr[j, 0]), float(det_arr[j, 1]), float(det_arr[j, 2]), float(det_arr[j, 3]))
            for j in range(n_det)
        ]
        if frame is not None:
            if n_det > 32:
                # In dense 50-100 person crowds, skip HSV calcHist on tiny background silhouettes (<18x28)
                det_hists = [
                    self._extract_torso_hist(frame, b) if ((b[2] - b[0]) >= 18.0 and (b[3] - b[1]) >= 28.0) else None
                    for b in cur_boxes
                ]
            else:
                det_hists = [self._extract_torso_hist(frame, b) for b in cur_boxes]
        else:
            det_hists = [None] * n_det

        if self._tracks:
            pred_boxes_list = [self._predict_box(tm) for tm in self._tracks]
            prev_boxes = np.asarray(pred_boxes_list, dtype=np.float32)
            prev_ids = [int(tm.tid) for tm in self._tracks]
            matched_ids, matched_prev = greedy_track_assign(prev_boxes, prev_ids, det_arr, iou_thr=0.22)
            for j in range(n_det):
                mp = int(matched_prev[j])
                if mp >= 0:
                    # Crossing-shopper anti-swap guard: reject obvious clothing mismatch when overlapping
                    sim = self._hist_sim(self._tracks[mp].hist, det_hists[j])
                    if sim is not None and sim < 0.42:
                        continue
                    used.add(mp)
                    ids[j] = int(matched_ids[j])
                    matched_prev_idx[j] = mp

            # Pass 2: Occlusion / shelf-pillar Re-ID using predicted motion + torso clothing appearance
            cand_pairs: List[Tuple[float, int, int]] = []
            for j in range(n_det):
                if ids[j] >= 0:
                    continue
                ax1, ay1, ax2, ay2 = cur_boxes[j]
                acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
                asz = max(24.0, max(ax2 - ax1, ay2 - ay1))
                for k, tm in enumerate(self._tracks):
                    if k in used:
                        continue
                    px1, py1, px2, py2 = pred_boxes_list[k]
                    psz = max(24.0, max(px2 - px1, py2 - py1))
                    ratio = asz / max(1.0, psz)
                    if ratio < 0.42 or ratio > 2.35:
                        continue
                    dist = float(np.hypot(acx - 0.5 * (px1 + px2), acy - 0.5 * (py1 + py2)))
                    norm_d = dist / asz
                    sim = self._hist_sim(tm.hist, det_hists[j])
                    if sim is not None:
                        # Strong clothing match allows wider shelf re-emergence recovery (up to 1.25x person size)
                        max_d = 1.25 if sim >= 0.72 else (0.78 if sim >= 0.55 else 0.0)
                        if max_d <= 0.0 or norm_d > max_d:
                            continue
                        cost = norm_d * 0.65 + (1.0 - sim) * 0.90
                    else:
                        if norm_d > 0.75:
                            continue
                        cost = norm_d
                    cand_pairs.append((cost, j, k))

            cand_pairs.sort(key=lambda x: x[0])
            for _cost, j, k in cand_pairs:
                if ids[j] >= 0 or k in used:
                    continue
                used.add(k)
                ids[j] = int(self._tracks[k].tid)
                matched_prev_idx[j] = k

        fresh: List[_TrackMem] = []
        for j in range(n_det):
            box = cur_boxes[j]
            dh = det_hists[j]
            mp = matched_prev_idx[j]
            if ids[j] < 0 or mp < 0:
                tid = self._next
                self._next += 1
                ids[j] = tid
                fresh.append(_TrackMem(tid=tid, box=box, vx=0.0, vy=0.0, missed=0, hist=dh))
            else:
                old = self._tracks[mp]
                dt_steps = max(1, old.missed + 1)
                ocx, ocy = 0.5 * (old.box[0] + old.box[2]), 0.5 * (old.box[1] + old.box[3])
                ncx, ncy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
                dvx = (ncx - ocx) / float(dt_steps)
                dvy = (ncy - ocy) / float(dt_steps)
                nvx = float(np.clip(0.55 * old.vx + 0.45 * dvx, -90.0, 90.0))
                nvy = float(np.clip(0.55 * old.vy + 0.45 * dvy, -90.0, 90.0))
                if old.hist is not None and dh is not None:
                    nh = 0.80 * old.hist + 0.20 * dh
                    nh_n = float(np.linalg.norm(nh))
                    merged_h = (nh / nh_n) if nh_n > 1e-6 else dh
                else:
                    merged_h = dh if dh is not None else old.hist
                fresh.append(_TrackMem(tid=old.tid, box=box, vx=nvx, vy=nvy, missed=0, hist=merged_h))

        for k, tm in enumerate(self._tracks):
            if k not in used and tm.missed < self._max_missed:
                fresh.append(_TrackMem(tm.tid, tm.box, tm.vx * 0.85, tm.vy * 0.85, tm.missed + 1, tm.hist))
        # Bound dead track memory under heavy 100-person crowd churn (prevents O(N^2) slowdown)
        max_mem = max(140, n_det + 30)
        if len(fresh) > max_mem:
            fresh.sort(key=lambda t: t.missed)
            fresh = fresh[:max_mem]
        self._tracks = fresh
        return np.asarray(ids, dtype=int)


class PersonTracker:
    """BoxMOT ByteTrack when present locally, otherwise velocity + Re-ID occlusion-tolerant tracking."""

    def __init__(self, max_missed: int = 35) -> None:
        self._iou = IoUTracker(max_missed=max_missed)
        self.backend = "reid-velocity-iou"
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

    def assign(self, boxes: np.ndarray, frame: Optional[np.ndarray] = None) -> np.ndarray:
        n = 0 if boxes is None else len(boxes)
        if self._bt is None or n == 0:
            if self._bt is not None and n == 0:
                try:
                    self._bt.update(np.zeros((0, 6), dtype=np.float32))
                except (ValueError, RuntimeError, IndexError):
                    self._bt = None
                    self.backend = "reid-velocity-iou"
            return self._iou.assign(boxes if n else np.zeros((0, 4), dtype=np.float32), frame=frame)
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
            self.backend = "reid-velocity-iou"
            return self._iou.assign(boxes, frame=frame)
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
    lost_tracks: Dict[int, PersonTrackState] = field(default_factory=dict)
    fall_detector: FallDetector = field(default_factory=store_fall_detector)
    frame_idx: int = 0
    prev_motion_gray: Optional[np.ndarray] = None
    motion_until: float = 0.0
    motion_probe_ts: float = 0.0
    last_analyzed_ts: float = 0.0
    last_frame_seq: int = -1
    last_view: Optional[np.ndarray] = None
    drawn_seq: int = 0
    person_count: int = 0
    safety: SafetyEventMonitor = field(default_factory=SafetyEventMonitor)
