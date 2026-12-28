"""
Ghost Detection Pro — Shoplifting Detection Engine
- Native OpenVINO / ONNX Runtime inference (zero ultralytics import in shipping builds)
- Modular components: `camera_adapter.py`, `detector_models.py`, `evidence_pipeline.py`
- ProgramData persistent config, DPAPI secret protection, rotating logs, KVKK face-crop opt-in
- Evidence: Body JPEG (+ optional face JPEG when explicitly enabled) + MP4 clip + Signal Timeline
"""

from __future__ import annotations

import base64
import collections
import os
import threading
import time
import uuid
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from active_learning import ActiveLearningRecorder
from app_storage import (
    APP_VERSION,
    ensure_data_dirs,
    get_engine_logger,
    redact_secrets,
    send_email_alert_async,
    send_telegram_alert_async,
    send_telegram_tamper_async,
)
from body_intake_rule import (
    ALERT_MESSAGE,
    INSERT_GAP_SEC,
    INSERT_MERGE_SEC,
    INSERT_RECHECK_SEC,
    INSERT_WAIT_SEC,
    PHONE_MIN_CONF,
    expand_box_2x,
    phone_in_use,
    should_use_pose_rule,
)
from alert_decision import (
    CAMERA_ALERT_MERGE_SEC,
    DOUBT_TRIGGER,
    INSERT_LEAN_TRIGGER,
    INSERT_TRIGGER,
    OWN_ITEM_DISTRUST_SEC,
    PERSIST_COOLDOWN_SEC,
    REARM_GAP_SEC,
    SUSTAINED_TRIGGER,
    CameraPacer,
    DecisionInputs,
    NoteBudget,
    alert_level,
    covered_share,
    effective_mm_threshold,
    format_episode_reason,
    hands_matter,
    held_back,
    insertion_confirmed,
    insertion_suspected,
    level_after_verdicts,
    phone_escalation,
    placing_block,
    select_trigger,
    sustained_evidence,
    temporal_confirm,
    visual_thresholds,
)
from camera_adapter import LegacyCameraAdapter, restart_engine
from clip_ai import BEFORE_SEC, CONFIRMED, HARMLESS, Check, ClipChecks, find_folder
from decision_engine import AdaptiveThresholdController, ZoneMaskManager
from exit_trajectory import EXIT_ALERT_MESSAGE, ExitWithoutCheckoutRule
from detector_models import (
    CCTV_FALLBACK_CONF,
    CCTV_FALLBACK_FRAMES,
    CCTV_WINDOW_LEN,
    COCO_CELL_PHONE,
    CONCEAL_FRAMES_TO_ALERT,
    CONCEAL_WINDOW_LEN,
    KP_L_EAR,
    KP_L_ELBOW,
    KP_L_EYE,
    KP_L_HIP,
    KP_L_SHOULDER,
    KP_L_WRIST,
    KP_NOSE,
    KP_R_EAR,
    KP_R_ELBOW,
    KP_R_EYE,
    KP_R_HIP,
    KP_R_SHOULDER,
    KP_R_WRIST,
    TEMPORAL_CONFIRM_THR,
    TEMPORAL_DIRECT_ENABLED,
    TEMPORAL_DIRECT_THRESHOLD,
    TEMPORAL_EVAL_EVERY,
    THEFT_CONF_FLOOR,
    CameraSlot,
    DetectorConfig,
    IoUTracker,
    PersonTracker,
    PersonTrackState,
    StoreScene,
)
from evidence_pipeline import (
    blur_faces_for_kvkk,
    build_signal_timeline,
    cap_preview,
    compose_slot_views,
    create_kvkk_blurred_video,
    estimate_head_box_pixels,
    extract_face_crop_safe,
    load_shelves_file,
    load_yunet_detector,
    make_placeholder_frame,
    point_in_shelf,
    save_shelves_file,
    shelf_pixels,
    shelf_polygon_pixels,
    shelf_polygons_norm,
    shelf_polygons_pixels,
)
from fusion_engine import FusionScorer, judge_pose_scale_invariant
from gpu_twin import graphics
from hand_item import HandWatch
from hand_state import HandStates
from last_look import Held
from garment_parser import (
    COCO_BAG_CLASSES,
    COCO_RETAIL_ITEMS,
    parse_garment_zones,
)
from incident_manager import IncidentCaseManager, compute_torso_signature
from multimodal_head import MultimodalActionHead
from native_accel import native_backend_info
from ops_runtime import ClipRecorderQueue, EventBusPublisher, HardwareLoadBalancer, RamVideoRingBuffer, StreamWatchdog
from overlay_renderer import draw_crowd_person, draw_person_overlay, set_overlay_style
from pipeline_utils import (
    LOOKS_PER_SEC,
    AsyncTaskWorker,
    FramePreprocessor,
    LatestFrameQueue,
    LightweightBoxPropagator,
    SpeedWatch,
    analysis_due,
)
from skeleton_stgcn import SkeletonActionClassifier
from skeleton_temporal import SkeletonGraphTemporalScorer
from smart_analytics import (
    CameraHealthGuard,
    FALL_ALERT_MESSAGE,
    FallDetector,
    StoreHeatmap,
    compute_focus_point,
    enhance_low_light_if_needed,
    highlight_body_evidence,
    render_best_dual_hand_zooms,
    render_dual_hand_zooms,
    render_oxania_focus_zoom,
    resolve_performance_profile,
)
from store_calibrator import StoreAutoCalibrator
from telegram_bot import build_alert_inline_keyboard
from zone_rules import ZoneRuleTracker, apply_privacy_masks

# Prevent 30-second FFmpeg RTSP hangs on old CCTV DVRs
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;4000000|max_delay;500000")

# How long an alert may wait for the video model to compare it with what staff called wrong before. Next to two games one
# answer takes a second and two others can be ahead of it; with 2.5 s the same false movement was reported again.
TRACE_WAIT_SEC = 5.0
CAMERA_QUIET_SEC = 6.0  # no picture of a camera analysed for so long: it has stopped, or nothing moves in front of it
ALERT_SHOWN_SEC = 4.0  # an alert stays on the screen, not only for one picture
CONFIRMED_NOTE = " Yapay zeka 10 saniyelik klibi izledi ve dogruladi."
# Why an alert did not go out after the last look at the hands (`LastLook.dropped`), for the log
HAND_SKIPS = {"own": "kendi esyasi yerine konmus", "empty": "eller bos", "held": "esya elde kalmis"}

# Per-camera alert pacing. Tracker ID churn on busy CCTV re-fires one incident under new track IDs,
# which the per-track cooldown cannot see (real UCF store footage: 13 alerts in 60 s on one camera).


class ShopliftingDetector:
    """Ghost Detection Pro AI engine with Motion Gate, Legacy Enhancer, and MP4 Evidence."""

    def __init__(
        self,
        config: DetectorConfig,
        on_alert: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.config = config
        self.on_alert = on_alert
        self._data_dirs = ensure_data_dirs()
        self._logger = get_engine_logger()
        self._suppressed_log_ts: Dict[str, float] = {}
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
        self._camera_alert_times: Dict[str, Tuple[float, float]] = {}  # camera -> (last alert, last alarm)
        self._rr = 0
        self._infer_half = False
        self._loaded_model_path: Optional[str] = None
        self.running = False
        self.worker_thread: Optional[threading.Thread] = None

        self._frame_lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._view_jpeg_cache: Dict[Tuple[int, int], Tuple[int, bytes]] = {}  # (camera, max width) -> (frame, JPEG)
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._last_jpeg_ts: float = 0.0
        self._active_recordings = 0
        self._render_queue: LatestFrameQueue[Tuple[np.ndarray, Optional[np.ndarray], str]] = LatestFrameQueue()
        self._render_thread: Optional[threading.Thread] = None
        # Network stage runs off the display loop so the live view keeps camera FPS while a frame is analysed.
        # Accepts either a single camera tuple or a multi-camera batch list for enterprise GPU/OpenVINO batching.
        self._analysis_queue: LatestFrameQueue[Any] = LatestFrameQueue()
        self._analysis_thread: Optional[threading.Thread] = None
        self._analysis_busy = False
        self._analyze_count = 0
        self._io_worker = AsyncTaskWorker(maxsize=64)
        self._temporal_worker = AsyncTaskWorker(maxsize=4)
        self._temporal_inflight: set[int] = set()
        self._temporal_lock = threading.Lock()
        self._async_temporal = True
        self._alarm_wait_until = 0.0  # a hand went into a pocket: the answer of the video models is urgent until then
        self.clip_queue = ClipRecorderQueue(max_workers=4, max_pending=8)
        self._candidate_obj_model: Any = None
        self._candidate_obj_lock = threading.Lock()
        self._shop_crop_model: Any = None
        self._shop_crop_lock = threading.Lock()
        self._last_stage_log_ts: float = 0.0
        self._last_analyze_err_ts: float = -1e9
        self._last_candidate_ms: float = 0.0
        self._active_propagator: Optional[LightweightBoxPropagator] = None
        self._lost_tracks: Dict[int, PersonTrackState] = {}
        from distant_cctv import MainStreamHDGrabber, MotionAdaptiveZoomer, OverheadBehaviorMonitor, ShelfDeltaDetector
        from enterprise_scale import PriorityCameraScheduler
        from multi_thief import (
            ActiveThiefTracker,
            ConcurrentVLMDispatcher,
            CrossCameraTracker,
            ShelfSweepTracker,
            TeamBehaviorDetector,
        )
        from vlm_verifier import CloudVLMVerifier
        self.vlm_verifier = CloudVLMVerifier(
            url=str(getattr(config, "cloud_vlm_url", "") or ""),
            license_key=str(getattr(config, "license_key", "") or ""),
            license_id=str(getattr(config, "license_id", "") or ""),
            hwid=str(getattr(config, "hwid", "") or ""),
        )
        self.motion_zoomer = MotionAdaptiveZoomer()
        self.overhead_monitor = OverheadBehaviorMonitor()
        self.shelf_delta = ShelfDeltaDetector()
        self.mainstream_grabber = MainStreamHDGrabber()
        self.cam_scheduler = PriorityCameraScheduler()
        self._visitors_day_key: str = ""
        self._seen_visitors_today: set[Tuple[str, int]] = set()
        self._vlm_rescue_inflight: set[int] = set()
        self._vlm_rescue_lock = threading.Lock()
        self._vlm_dispatcher = ConcurrentVLMDispatcher(max_workers=6, max_queued=16)
        self._camera_vlm_rescue_ts: Dict[str, float] = {}
        self._camera_last_alert_tid: Dict[str, int] = {}
        self._camera_recent_alarms: Dict[str, List[Tuple[float, Optional[int], Optional[Tuple[int, int, int, int]]]]] = {}
        self._frame_co_present: Dict[str, set[int]] = {}
        self._team_vlm_inflight: set[Tuple[str, int, int, str]] = set()
        self.active_thieves = ActiveThiefTracker(window_sec=25.0)
        self.shelf_sweep = ShelfSweepTracker()
        self.team_detector = TeamBehaviorDetector(cooldown_sec=12.0)
        self.cross_camera = CrossCameraTracker(ttl_sec=90.0)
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
            "too_slow": False,
            "latency_ms": 0.0,
            "stage_ms": {"oku": 0.0, "tek_ag": 0.0, "aday_ag": 0.0, "jpeg": 0.0},
            "person_count": 0,
            "total_alerts": 0,
            "recording_clips": 0,
            "clip_queue_pending": 0,
            "clip_ai": "",  # state of the AI that watches the clips (`ClipChecks.state`)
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
        # Store-CCTV guards (night_trainer/replay_fall_rules.py; UR Fall frontal clips + 37 UCF store videos):
        # false fall alarms 15 -> 1 (14.5 -> 1.0 per hour), real falls caught 9/30 -> 7/30. Most missed falls
        # are people the person detector no longer finds once they lie down, not rule misses.
        self.fall_detector = FallDetector(
            still_confirm_sec=2.4, cooldown_sec=30.0, require_head_drop=True, max_bottom_rise=0.25,
            min_torso_tilt=50.0, ignore_bottom_edge=True, require_standing_baseline=True,
            require_visible_torso=True, max_head_height=0.40,
        )
        self.heatmap = StoreHeatmap(grid_w=64, grid_h=36, decay=0.996)
        self.camera_guard = CameraHealthGuard(sustain_sec=4.0, signal_loss_sec=20.0, cooldown_sec=300.0)
        self._telegram_muted_until: float = 0.0
        self._note_budget = NoteBudget()
        self._last_alarm: Dict[str, Tuple[int, float]] = {}  # camera -> (person, wall time) of its latest alarm
        self._focus_until: Dict[int, float] = {}
        self.on_video_ready: Optional[Callable[[Dict[str, Any]], None]] = None
        self.on_new_picture: Optional[Callable[[], None]] = None  # a new live picture is ready to be sent
        self.looks_per_sec = LOOKS_PER_SEC
        self.incidents = IncidentCaseManager(self._data_dirs["config"], self.alerts_path)
        for al in self.alerts_history:
            self.incidents.enrich_alert(al)
        self.temporal_verifier: Any = None
        self.clip_checks = ClipChecks(
            self._logger, find_folder(), lambda: graphics.for_others, self._data_dirs["logs"] / "clip_ai.log", graphics.lend
        )
        self.clip_checks.enabled = bool(config.clip_ai_enabled)
        self.skeleton_graph = SkeletonGraphTemporalScorer()
        self.calibrator = StoreAutoCalibrator(self._data_dirs["config"], self.alerts_path)
        self.skeleton_clf: Any = type("_NoopStgcn", (), {"available": False, "predict_prob": lambda *a, **k: None})()
        self.multimodal_head: Any = type("_NoopMM", (), {"available": False, "backend": "disabled", "threshold": 0.63, "predict_prob": lambda *a, **k: None})()
        self._aux_loaded_once = False
        self._aux_lock = threading.Lock()
        self._closer_look_loader: Optional[threading.Thread] = None
        self.zone_manager = ZoneMaskManager(path=self._data_dirs["config"] / "zones.json")
        self.zone_rules = ZoneRuleTracker()
        self.exit_rule = ExitWithoutCheckoutRule()
        self.hand_watch = HandWatch()
        self.hand_states = HandStates()
        self._waiting: List[PersonTrackState] = []  # somebody with an alert in `last_look`
        self._looked: Dict[str, float] = {}  # per camera: when its last analysed picture was taken
        self._frame_people: Optional[Tuple[Any, Any, Any, Any]] = None
        self._signal_trace: Optional[List[Dict[str, Any]]] = None  # set to [] by eval tooling only
        self._fall_trace: Optional[List[Dict[str, Any]]] = None  # set to [] by eval tooling only
        self.active_learner = ActiveLearningRecorder(self.alerts_path)
        self.adaptive_thr = AdaptiveThresholdController()
        self.event_bus = EventBusPublisher()
        self.watchdog = StreamWatchdog(stall_timeout_sec=2.0)
        self.load_balancer = HardwareLoadBalancer(base_fps=25.0)
        self.speed_watch = SpeedWatch()
        nb = native_backend_info()
        self.stats["fusion_calibrated"] = self.fusion.calibrated
        self._sync_aux_stats()
        self.stats["performance_profile"] = self._profile_key
        self.stats["focus_zoom_enabled"] = bool(config.focus_zoom_enabled)
        self.stats["fall_detection_enabled"] = bool(config.fall_detection_enabled)
        set_overlay_style(config.overlay_style)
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
        self.stats["low_light_active"] = False
        self.stats["tamper_warning"] = ""
        self.stats["active_learning_saved"] = 0
        self._last_frame_signals: List[Dict[str, Any]] = []
        self._encode_and_store(self._make_placeholder_frame("Kamera aciliyor..."), None, "")

    def set_telegram_muted_until(self, until_ts: float) -> None:
        self._telegram_muted_until = max(0.0, float(until_ts))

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
            except Exception as exc:
                self._logger.warning("ST-GCN iskelet modeli yuklenemedi: %s", exc)

    def _load_aux_once(self) -> None:
        if self._aux_loaded_once:
            return
        with self._aux_lock:
            if not self._aux_loaded_once:
                self._load_aux_brains()
                self._sync_aux_stats()
                self._aux_loaded_once = True

    def _closer_look_ready(self) -> bool:
        """False while the models for a closer look at a person are loading; that starts with the first live picture.

        It takes a few seconds, more next to a game or right after the installation. The live analysis must not stand
        still for that long: it goes on following people and leaves out the closer look until the models are there. Every
        other caller waits for them.
        """
        if threading.current_thread() is not self._analysis_thread:
            return True
        if self._closer_look_loader is None:
            self._closer_look_loader = threading.Thread(target=self._load_closer_look, daemon=True, name="ghost-loader")
            self._closer_look_loader.start()
        return not self._closer_look_loader.is_alive()

    def _load_closer_look(self) -> None:
        blank, box = np.zeros((480, 480, 3), dtype=np.uint8), (120, 60, 360, 420)
        self._run_shop_crop_check(blank, box)
        self._run_candidate_crop_check(blank, (240, 300), box)
        if self._profile_key != "eco":
            self._load_aux_once()  # otherwise the first alarm would have to wait for the video models to load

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
            "t_place": float(max(list(state.temp_place_hist)[-2:])) if state.temp_place_hist else 0.0,
            "t_norm": float(min(state.temp_norm_hist)) if state.temp_norm_hist else 1.0,
            "mm_prob": None,
            "mm_thr": float(getattr(self.multimodal_head, "threshold", 0.63)),
            "veto_placing": False,
        }
        if self._profile_key == "eco":
            return out
        self._load_aux_once()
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
        newest_ts = max(now, state.insertion.last_frame_ts)  # on the worker thread the tube has grown since `now`
        second = None
        if state.second_model_next and state.main_temporal_prob is not None:
            second = self.temporal_verifier.predict_second(list(state.crop_tube))
        state.second_model_next = second is None and bool(getattr(self.temporal_verifier, "has_second", False))
        if second is not None:
            # The ensemble below was trained on the main model: its histories and embedding stay main-model only.
            state.second_temporal_prob = second
            t_label = state.last_temporal_label
            t_norm = float(state.temp_norm_hist[-1])
            t_place = float(state.temp_place_hist[-1])
        else:
            res = self.temporal_verifier.predict_with_embedding(list(state.crop_tube))
            if res is None:
                return out
            t_label, main_shop, t_map, emb_512 = res
            t_norm = float(t_map.get("normal", 1.0 - main_shop))
            t_place = float(t_map.get("placing", 0.0))
            state.last_temporal_label = str(t_label)
            state.main_temporal_prob = float(main_shop)
            state.temp_shop_hist.append(float(main_shop))
            state.temp_norm_hist.append(t_norm)
            state.temp_place_hist.append(t_place)
            if emb_512 is not None:
                state.last_emb_512 = emb_512
        t_shop = float(state.main_temporal_prob)
        if state.second_temporal_prob is not None:
            t_shop = 0.5 * (t_shop + state.second_temporal_prob)
        state.last_temporal_prob = t_shop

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
        state.insertion.answered(newest_ts)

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

    def mirror_zones(self, camera_name: str) -> None:
        """Flip the drawn shelf and zones of one camera left-right, so they stay on the same real places."""
        shelf = self.shelves.get(camera_name)
        if isinstance(shelf, (list, tuple)) and len(shelf) == 4 and not isinstance(shelf[0], (list, tuple)):
            x1, y1, x2, y2 = (float(v) for v in shelf)
            self.shelves[camera_name] = [round(1.0 - x2, 4), y1, round(1.0 - x1, 4), y2]
        elif shelf:
            runs = shelf_polygons_norm(shelf)
            flipped = [[[round(1.0 - float(p[0]), 4), float(p[1])] for p in run] for run in runs]
            self.shelves[camera_name] = flipped[0] if len(flipped) == 1 else flipped
        if shelf:
            self._save_shelves()
        zones = self.zone_manager.zones.get(camera_name)
        if zones:
            self.zone_manager.zones[camera_name] = {
                kind: [[[round(1.0 - float(p[0]), 4), float(p[1])] for p in poly] for poly in polys]
                for kind, polys in zones.items()
            }
            self.zone_manager.save()

    def _load_shelves(self) -> Dict[str, Any]:
        return load_shelves_file(self._shelf_path(), logger=self._logger)

    def _save_shelves(self) -> None:
        save_shelves_file(self._shelf_path(), self.shelves)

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
        if len(points) < 3:
            return
        name = (camera_name or "").strip() or "Kamera 1"
        clean = [[round(max(0.0, min(1.0, float(x))), 4), round(max(0.0, min(1.0, float(y))), 4)] for x, y in points]
        self.shelves[name] = clean
        self._save_shelves()
        self.stats["shelf_ready"] = True

    def set_shelf_polygons(self, camera_name: str, polygons: List[List[Tuple[float, float]]]) -> None:
        """Several shelf runs on one camera (wall shelves, an island, a display table)."""
        clean = [
            [[round(max(0.0, min(1.0, float(x))), 4), round(max(0.0, min(1.0, float(y))), 4)] for x, y in pts]
            for pts in polygons
            if len(pts) >= 3
        ]
        if not clean:
            return
        name = (camera_name or "").strip() or "Kamera 1"
        self.shelves[name] = clean[0] if len(clean) == 1 else clean
        self._save_shelves()
        self.stats["shelf_ready"] = True

    def add_shelf_polygon(self, camera_name: str, points: List[Tuple[float, float]]) -> int:
        """Append one more shelf run to the camera; an old rectangle is kept as a polygon. Returns the run count."""
        name = (camera_name or "").strip() or "Kamera 1"
        if len(points) < 3:
            return len(shelf_polygons_norm(self.shelves.get(name)))
        old = self.shelves.get(name)
        runs = shelf_polygons_norm(old)
        if not runs and isinstance(old, (list, tuple)) and len(old) == 4:
            x1, y1, x2, y2 = (float(v) for v in old)
            runs = [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]
        self.set_shelf_polygons(name, [*runs, points])
        return len(runs) + 1

    def shelf_polygon_pixels(self, camera_name: str, fw: int, fh: int) -> Optional[np.ndarray]:
        return shelf_polygon_pixels(self.shelves, camera_name, fw, fh)

    def shelf_pixels(self, camera_name: str, fw: int, fh: int) -> Optional[Tuple[int, int, int, int]]:
        return shelf_pixels(self.shelves, camera_name, fw, fh)

    def _point_in_shelf(self, camera_name: str, fw: int, fh: int, x: float, y: float, shelf_roi: Tuple[int, int, int, int]) -> bool:
        return point_in_shelf(self.shelves, camera_name, fw, fh, x, y, shelf_roi)

    def _load_yunet(self) -> None:
        if self._yunet is None:
            self._yunet = load_yunet_detector(Path(__file__).resolve().parent / "models", logger=self._logger)

    def _load_models_async(self) -> None:
        if self._model_loading:
            return
        self._model_loading = True
        try:
            # The pictures are small: splitting them up over all cores made drawing slower and kept a whole core waiting.
            cv2.setNumThreads(1)
            from fast_backend import load_yolo, predict, resolve_weights

            # Single live network at imgsz=320 (OpenVINO LATENCY, single stream, threads = cores - 1).
            # Heavy aux models (seg, obj, temporal, ST-GCN, multimodal) are NOT loaded at startup.
            target_sz = int(self.config.imgsz or 320)
            chosen_path = self.config.model_path
            _, chk_bk, _ = resolve_weights(chosen_path, target_imgsz=target_sz)
            if chk_bk == "missing":
                for fb in ("yolo26n-pose.pt", "yolov8n-pose.pt", "shoplifting_model.pt"):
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
        pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Run the object model on a candidate's lower-body context, including the hand trajectory.

        `pose`: keypoints in pixels of `frame` and their scores; "phone" means one this person is using right now."""
        t0 = time.perf_counter()
        if wrist_xy is None or not self._closer_look_ready():
            return {"phone": False, "bag_box": None, "item_found": False, "item_box": None, "ms": 0.0}
        with self._candidate_obj_lock:
            if self._candidate_obj_model is None:
                try:
                    from fast_backend import load_yolo

                    self._candidate_obj_model, _, bk, _ = load_yolo(self.config.object_model_path, target_imgsz=256)
                    self._logger.info("Aday 2. ag (256px) ilk kez yuklendi: %s", bk)
                except Exception as exc:
                    self._logger.warning("Aday 2. ag yuklenemedi: %s", exc)
                    self._candidate_obj_model = False
        if not self._candidate_obj_model:
            return {"phone": False, "bag_box": None, "item_found": False, "item_box": None, "ms": 0.0}

        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in bbox)
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        wx, wy = int(wrist_xy[0]), int(wrist_xy[1])
        # The old 160px wrist-only crop missed bags worn at the hip or beside the body.
        cx = int(round(0.5 * ((x1 + x2) * 0.5 + wx)))
        cy = int(round(0.5 * (y1 + 0.62 * bh + wy)))
        side = int(np.clip(max(256, 0.78 * bh, 1.35 * bw), 256, 448))
        cx1, cy1 = max(0, cx - side // 2), max(0, cy - side // 2)
        cx2, cy2 = min(fw, cx1 + side), min(fh, cy1 + side)
        cx1, cy1 = max(0, cx2 - side), max(0, cy2 - side)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
            return {"phone": False, "bag_box": None, "item_found": False, "item_box": None, "ms": 0.0}

        phone_found = False
        bag_box: Optional[Tuple[int, int, int, int]] = None
        item_box: Optional[Tuple[int, int, int, int]] = None
        best_item_conf = 0.0
        try:
            target_cls = sorted(COCO_RETAIL_ITEMS | {COCO_CELL_PHONE})
            res = self._candidate_obj_model.predict(crop, imgsz=256, conf=0.18, classes=target_cls, verbose=False)
            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                oxy = res[0].boxes.xyxy.cpu().numpy()
                ocf = res[0].boxes.conf.cpu().numpy()
                ocl = res[0].boxes.cls.cpu().numpy().astype(int)
                best_bag_conf = 0.0
                for ob, cf, ol in zip(oxy, ocf, ocl):
                    if int(ol) == COCO_CELL_PHONE:
                        if pose is not None and float(cf) >= PHONE_MIN_CONF:
                            at = (float(ob[0]) + cx1, float(ob[1]) + cy1, float(ob[2]) + cx1, float(ob[3]) + cy1)
                            phone_found = phone_found or phone_in_use(at, pose[0], pose[1], (x1, y1, x2, y2))
                    elif int(ol) in COCO_BAG_CLASSES and float(cf) > best_bag_conf:
                        best_bag_conf = float(cf)
                        bag_box = (int(ob[0]) + cx1, int(ob[1]) + cy1, int(ob[2]) + cx1, int(ob[3]) + cy1)
                    elif int(ol) in COCO_RETAIL_ITEMS:
                        gx1, gy1 = int(ob[0]) + cx1, int(ob[1]) + cy1
                        gx2, gy2 = int(ob[2]) + cx1, int(ob[3]) + cy1
                        dx = max(gx1 - wx, 0, wx - gx2)
                        dy = max(gy1 - wy, 0, wy - gy2)
                        if float(np.hypot(dx, dy)) <= max(20.0, 0.20 * bw) and float(cf) > best_item_conf:
                            best_item_conf = float(cf)
                            item_box = (gx1, gy1, gx2, gy2)
        except Exception as exc:
            self._logger.warning("Aday el/canta kirpintisi hatasi: %s", exc)

        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self._last_candidate_ms = ms
        found = item_box is not None and best_item_conf >= 0.28
        return {"phone": phone_found, "bag_box": bag_box, "item_found": found, "item_box": item_box, "item_conf": best_item_conf, "ms": ms}

    def _pace_video_models(self) -> None:
        """Let the live picture go first, except while an alarm waits for the answer of the video models."""
        threads = getattr(self.temporal_verifier, "threads", None)
        if threads is not None:
            threads.behind(time.time() >= self._alarm_wait_until)

    def _submit_temporal_async(
        self,
        state: PersonTrackState,
        bf: Dict[str, Any],
        now: float,
        s_score: float = 0.0,
        n_score: float = 0.0,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Dispatch heavy 30 MB R(2+1)D-18 temporal + multimodal check on background thread (0 ms stall)."""
        base_thr = float(getattr(self.multimodal_head, "threshold", 0.63))
        if self.config.sensitivity <= 0.55:
            eff_thr = min(0.85, base_thr + 0.08)
        elif self.config.sensitivity >= 0.75:
            eff_thr = max(0.45, base_thr - 0.08)
        else:
            eff_thr = base_thr
        eff_thr = max(0.42, min(0.88, eff_thr + self.calibrator.get_threshold_offset(self._active_camera_name)))
        cached_place = float(max(list(state.temp_place_hist)[-2:])) if state.temp_place_hist else 0.0
        cached_shop = float(state.last_temporal_prob)
        cached_mm = state.last_multimodal_prob if state.last_multimodal_prob > 0.0 else None

        out: Dict[str, Any] = {
            "ran": False,
            "t_label": state.last_temporal_label,
            "t_shop": cached_shop,
            "t_place": cached_place,
            "t_norm": float(min(state.temp_norm_hist)) if state.temp_norm_hist else 1.0,
            "mm_prob": cached_mm,
            "mm_thr": eff_thr,
            "skel_prob": float(bf.get("stgcn_shop_prob", 0.0)),
            "veto_placing": bool(cached_place >= 0.62 and cached_shop < 0.28),
        }
        if self._profile_key == "eco" or len(state.crop_tube) < 6:
            return out

        min_interval = 0.65 if (self._profile_key == "pro" or cached_shop >= 0.45 or state.shop_crop.streak >= 1) else 1.05
        if state.insertion.active(now):
            # One answer refreshes only one of the two models, and the moment is short: keep asking while it is fresh.
            min_interval = INSERT_RECHECK_SEC
        if not force and state.last_temporal_ts > 0.0 and (now - state.last_temporal_ts) < min_interval:
            return out

        if not self._async_temporal:  # measuring tools; like the live job below, the interval is already checked
            return self._verify_candidate_multimodal(state, bf, now, s_score=s_score, n_score=n_score, force=True)

        tid = int(state.track_id)
        with self._temporal_lock:
            if tid in self._temporal_inflight:
                return out
            self._temporal_inflight.add(tid)
        state.last_temporal_ts = now
        if not self._temporal_worker._running:
            self._temporal_worker.start()

        def _job() -> None:
            try:
                self._pace_video_models()
                self._verify_candidate_multimodal(state, dict(bf), now, s_score=s_score, n_score=n_score, force=True)
            finally:
                with self._temporal_lock:
                    self._temporal_inflight.discard(tid)

        if state.insertion.active(now):
            self._temporal_worker.submit_first(_job)  # an alarm is waiting for this answer
        elif not self._temporal_worker.submit(_job):
            with self._temporal_lock:
                self._temporal_inflight.discard(tid)
        return out

    def _run_shop_crop_check(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Tuple[float, float, float]:
        """Run the shoplifting model (480 px, eco: 320 px) on the 2x expanded crop of a tracked person."""
        t0 = time.perf_counter()
        # The crop model was trained at 480 px; smaller inputs change its verdicts (~14% of decisions
        # flip at 320 px), so only the eco profile trades that for ~2x speed.
        crop_sz = 320 if self._profile_key == "eco" else 480
        with self._shop_crop_lock:
            if self._shop_crop_model is not None and getattr(self, "_shop_crop_size", None) != crop_sz:
                self._shop_crop_model = None
            if self._shop_crop_model is None:
                try:
                    from fast_backend import load_yolo

                    self._shop_crop_model, _, bk, _ = load_yolo("shoplifting_model.pt", target_imgsz=crop_sz)
                    self._shop_crop_size = crop_sz
                    self._logger.info("Kisi kirpintisi hirsizlik modeli yuklendi: %s (%d px)", bk, crop_sz)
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
            res = self._shop_crop_model.predict(crop, imgsz=crop_sz, conf=0.15, iou=0.45, verbose=False)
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

    def _temporal_confirm_threshold(self) -> Optional[float]:
        """Temporal P(shoplifting) an alert needs before it is sent; None = no confirmation step."""
        if self._profile_key == "eco" or not getattr(self.temporal_verifier, "available", False):
            return None
        sens = float(self.config.sensitivity)
        base = 0.44 if sens >= 0.75 else (0.72 if sens <= 0.55 else 0.52)
        return max(0.38, min(0.90, base + self.calibrator.get_threshold_offset(self._active_camera_name)))

    def _camera_paced_level(
        self,
        level: str,
        now: float,
        trigger: str = "",
        merge_sec: Optional[float] = None,
        cam: str = "",
        *,
        track_id: Optional[int] = None,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        next_episode: bool = False,
    ) -> Optional[str]:
        """Per-camera pacing with spatial multi-thief separation and consecutive-episode bypass."""
        cam = cam or self._active_camera_name or self.config.camera_name
        recent_alarms = getattr(self, "_camera_recent_alarms", None)
        if recent_alarms is None:
            recent_alarms = {}
            self._camera_recent_alarms = recent_alarms
        pacer = CameraPacer(times=self._camera_alert_times, recent_alarms=recent_alarms)
        if trigger == INSERT_TRIGGER:
            pacer.alarm_gap_sec = INSERT_GAP_SEC
        return pacer.pace(
            cam,
            level,
            now,
            merge_sec,
            track_id=track_id,
            bbox=bbox,
            next_episode=next_episode,
        )

    def _merge_window(self, state: PersonTrackState, moment: bool, cam: str = "") -> Optional[float]:
        """How soon after the last alert on this camera this person may be reported; None = the usual time."""
        if moment:
            return INSERT_MERGE_SEC  # a hand that has just gone in is an act of its own, whoever was reported before it
        cam_key = cam or self._active_camera_name or self.config.camera_name
        last_tid = getattr(self, "_camera_last_alert_tid", {}).get(cam_key)
        cur_tid = getattr(state, "track_id", None)
        if last_tid is not None and cur_tid is not None and int(cur_tid) != int(last_tid):
            # Different person on the same camera: allow parallel multi-thief alerts without merging into Thief #1
            return INSERT_MERGE_SEC
        last_on_camera = self._camera_alert_times.get(cam_key, (float("inf"), 0.0))[0]
        next_act = state.acts.over and state.acts.last > 0.0
        # Somebody who came into the picture after that alert was no part of it (also: the same person under a new id)
        return REARM_GAP_SEC if next_act or state.first_seen > last_on_camera else None

    def _maybe_zone_zoom(self, result: Any, frame: np.ndarray, raw_frame: Optional[np.ndarray]) -> Any:
        zoom_every = {"pro": 1, "balanced": 2}.get(self._profile_key, 0)
        if result is None or not zoom_every or raw_frame is None or self.model is None:
            return result
        cam = self._active_camera_name
        zones: List[Any] = []
        drawn_shelf = self.shelves.get(cam)
        if drawn_shelf:
            zones.append(drawn_shelf)
        # Also include any shelf polygons stored in ZoneMaskManager
        try:
            zm_cam = getattr(self.zone_manager, "_zones", {}).get(cam, [])
            for z in zm_cam:
                if str(z.get("kind", "")).lower() == "shelf" and z.get("points"):
                    zones.append(z["points"])
        except Exception:
            pass

        self._zoom_tick = getattr(self, "_zoom_tick", 0) + 1
        auto_tile = False
        motion_driven = False
        motion_zoomer = getattr(self, "motion_zoomer", None)
        if not zones:
            # Upgrade #1: Motion-Guided Adaptive HD Zoom (Smart SAHI) on wide/distant CCTV.
            # Keeps background fresh every tick (<0.3 ms) and zooms directly onto tiny movers.
            if raw_frame.shape[1] < 480:
                return result
            motion_crops: List[Any] = []
            if motion_zoomer is not None:
                # 1 laser-focused HD crop/tick on balanced (2x faster FPS), 2 on pro
                motion_crops = motion_zoomer.propose_crops(
                    cam,
                    raw_frame,
                    result,
                    frame.shape[:2],
                    max_crops_override=(2 if self._profile_key == "pro" else 1),
                )
            if motion_crops:
                motion_every = 1 if self._profile_key == "pro" else 2
                if self._zoom_tick % motion_every:
                    return result
                zones = motion_crops
                auto_tile = True
                motion_driven = True
            else:
                if raw_frame.shape[1] < 640:
                    return result
                auto_every = 2 if self._profile_key == "pro" else 3
                if self._zoom_tick % auto_every:
                    return result
                from zone_zoom import AUTO_DISTANT_TILES, has_distant_people

                if not has_distant_people(result, frame.shape[:2]):
                    return result
                tile_idx = (self._zoom_tick // auto_every) % len(AUTO_DISTANT_TILES)
                zones = [AUTO_DISTANT_TILES[tile_idx]]
                auto_tile = True
        elif self._zoom_tick % zoom_every:
            return result

        try:
            from fast_backend import predict
            from zone_zoom import zone_zoom_pass

            zoom_conf = max(0.18, float(self.config.conf_threshold) - (0.06 if motion_driven else (0.04 if auto_tile else 0.06)))
            merged, ran = zone_zoom_pass(
                lambda crop: predict(
                    self.model, [crop], self.config.imgsz, zoom_conf,
                    self._infer_half, iou=self.config.nms_iou, agnostic_nms=self.config.agnostic_nms,
                ),
                raw_frame,
                frame.shape[:2],
                result,
                zones,
            )
            if ran:
                self.stats["zone_zoom_runs"] = int(self.stats.get("zone_zoom_runs", 0)) + ran
                if motion_driven:
                    self.stats["motion_zoom_runs"] = int(self.stats.get("motion_zoom_runs", 0)) + ran
                return merged
        except Exception as exc:
            self._log_suppressed("Raf yakinlastirma hatasi", exc)
        return result

    def _log_suppressed(self, tag: str, exc: BaseException, interval_sec: float = 60.0) -> None:
        """Log a recoverable error without flooding the log from per-frame code paths."""
        now = time.time()
        if now - self._suppressed_log_ts.get(tag, 0.0) >= interval_sec:
            self._suppressed_log_ts[tag] = now
            self._logger.warning("%s: %s: %s", tag, type(exc).__name__, exc)

    def start(self) -> bool:
        if self.running:
            self.stop()

        # One reader thread per camera. Inference is shared and round-robin.
        self.slots = []
        self._view_jpeg_cache.clear()
        with self._frame_lock:
            self._latest_jpeg = None
            self._latest_raw_frame = None
        for source, name in self.config.camera_entries():
            cam = LegacyCameraAdapter(
                source,
                pre_seconds=self.config.clip_pre_seconds,
                buffer_fps=self.config.clip_fps,
                logger=self._logger,
                loop_file=False,
                compressed_buffer=True,
            )
            cam.mirror = name in self.config.mirror_names()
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
        self._lost_tracks.clear()
        self._waiting.clear()
        self._looked.clear()
        self.zone_rules.reset()
        self._prev_motion_gray = None
        self._render_queue = LatestFrameQueue()
        self._io_worker = AsyncTaskWorker(maxsize=64)
        self._io_worker.start()
        self._temporal_worker = AsyncTaskWorker(maxsize=4)
        self._temporal_worker.start()
        self.running = True
        self.stats["running"] = True
        self._render_thread = threading.Thread(target=self._render_loop, daemon=True)
        self._render_thread.start()
        self._analysis_queue = LatestFrameQueue()
        self._analysis_busy = False
        self._analysis_thread = threading.Thread(target=self._analysis_loop, daemon=True, name="ghost-analysis")
        self._analysis_thread.start()
        self.worker_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.worker_thread.start()
        return True

    def stop(self) -> None:
        self.running = False
        self.stats["running"] = False
        self._render_queue.close()
        self._analysis_queue.close()
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)
        if self._analysis_thread and self._analysis_thread.is_alive():
            self._analysis_thread.join(timeout=3.0)
        if self._render_thread and self._render_thread.is_alive():
            self._render_thread.join(timeout=1.5)
        for check in self.clip_checks.close():  # nobody is going to watch these clips any more
            self._report(check.person, check.held, check.at)
        self._temporal_worker.stop(timeout=1.5)
        self._io_worker.stop(timeout=1.5)
        vlm_disp = getattr(self, "_vlm_dispatcher", None)
        if vlm_disp is not None:
            vlm_disp.shutdown(wait=False)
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
            or new_config.max_cameras != self.config.max_cameras
        )
        self.config = new_config
        for slot in self.slots:
            slot.camera.mirror = slot.name in new_config.mirror_names()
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
        set_overlay_style(new_config.overlay_style)
        self.stats["heatmap_enabled"] = bool(new_config.heatmap_enabled)
        self.clip_checks.enabled = bool(new_config.clip_ai_enabled)
        self.stats["camera_names"] = [n for _, n in new_config.camera_entries()]
        if restart_needed and self.running:
            self._logger.info("Ayar degisikligi ile kameralar yeniden baslatiliyor.")
            return self.start()
        return True

    def get_camera_names(self) -> List[str]:
        return [s.name for s in self.slots] if self.slots else [n for _, n in self.config.camera_entries()]

    def get_latest_jpeg(self, camera_name: Optional[str] = None) -> Optional[bytes]:
        """Combined view, or the full-size view of one camera (encoded only for cameras someone is watching)."""
        cam = (camera_name or "").strip()
        if cam and len(self.slots) > 1:
            index = next((i for i, s in enumerate(self.slots) if s.name == cam), -1)
            jpg, _ = self.get_camera_view_jpeg(index, max_width=0, quality=int(self.config.jpeg_quality))
            if jpg is not None:
                return jpg
        with self._frame_lock:
            return self._latest_jpeg

    def get_clean_jpeg(self, camera_name: Optional[str], max_width: int = 960) -> Optional[bytes]:
        """Newest camera frame without anything drawn into it; privacy masks stay."""
        slot = next((s for s in self.slots if s.name == camera_name), self.slots[0] if self.slots and not camera_name else None)
        if slot is None or not slot.camera.connected:
            return None
        with slot.camera.lock:
            frame = slot.camera.frame
        if frame is None:
            return None
        view = self._cap_preview(frame, max_width).copy()
        polys = self.zone_manager.privacy_polygons(slot.name)
        if polys:
            apply_privacy_masks(view, polys)
        ok, buf = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return buf.tobytes() if ok else None

    def get_camera_view_jpeg(self, index: int, max_width: int = 640, quality: int = 70) -> Tuple[Optional[bytes], int]:
        """JPEG of one camera's latest drawn live view, encoded on request (cached per drawn frame).

        `max_width=0` keeps the view's own size.
        """
        slots = list(self.slots)
        if index < 0 or index >= len(slots):
            return None, -1
        slot = slots[index]
        view = slot.last_view
        seq = int(slot.drawn_seq)
        if view is None:
            return None, -1
        cache = self._view_jpeg_cache.get((index, max_width))
        if cache is not None and cache[0] == seq:
            return cache[1], seq
        h, w = view.shape[:2]
        if 0 < max_width < w:
            view = cv2.resize(view, (max_width, max(2, int(h * max_width / float(w)))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return None, -1
        jpg = buf.tobytes()
        self._view_jpeg_cache[(index, max_width)] = (seq, jpg)
        return jpg, seq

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
        return make_placeholder_frame(message)

    def _enhance_legacy_frame(self, frame: np.ndarray, preprocessor: Optional[FramePreprocessor] = None) -> np.ndarray:
        """Reusable-buffer preprocessing: standardize size, denoise noisy CCTV, CLAHE luminance."""
        if not self.config.legacy_enhance and not self.config.denoise:
            return frame
        pre = preprocessor or self._default_preprocessor
        return pre.process(frame)

    def _has_motion(self, frame: np.ndarray, slot: CameraSlot) -> bool:
        """ROI-aware Sleep/Wake motion gate (< 0.4ms): ignores masked zones and never sleeps blind."""
        if not self.config.motion_gate:
            return True
        now = time.time()
        if slot.person_count > 0:
            slot.motion_until = max(slot.motion_until, now + 3.0)
        gray = slot.preprocessor.downsampled_gray(frame)
        if slot.prev_motion_gray is None:
            slot.prev_motion_gray = gray.copy()
            slot.motion_until = now + 3.0
            slot.motion_probe_ts = now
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
            slot.motion_until = max(slot.motion_until, now + 2.5)
            slot.motion_probe_ts = now
            return True
        if now < slot.motion_until:
            return True
        # Periodic 1 Hz wake probe so distant/slow shoppers entering a quiet camera are never missed
        if (now - slot.motion_probe_ts) >= 1.0:
            slot.motion_probe_ts = now
            return True
        return False

    def _run_analysis(
        self, slot: CameraSlot, raw: np.ndarray, work_frame: np.ndarray, now_loop: float, view_seq: Optional[int] = None
    ) -> None:
        """Network stage for one frame: single-net detection + full per-person analysis.

        `view_seq` is the slot's drawn sequence at hand-off; the annotated result is shown only if no
        newer preview frame was drawn meanwhile (otherwise the live view would jump back in time)."""
        from fast_backend import predict

        t_net0 = time.perf_counter()
        self.tracks = slot.tracks
        self.camera = slot.camera
        self._active_scene = slot.scene
        self._active_camera_name = slot.name
        self._active_propagator = slot.propagator
        self._last_candidate_ms = 0.0
        try:
            self._closer_look_ready()  # load now: the first person in view must not get away while the models load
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
            # `now_loop` is when this frame was taken. Stamping the result with the finish time instead made the
            # box/skeleton trail a moving person by the whole network latency (60-300 ms).
            view = self._analyze_frame(
                work_frame, slot.tracker, results[0] if results else None, frame_ts=now_loop, raw_frame=raw
            )
        except Exception:
            # One bad frame must never kill the 24/7 pipeline (a dead loop freezes the live view
            # and silently stops all detection). Show the raw frame and keep going.
            tek_ag_ms = round((time.perf_counter() - t_net0) * 1000.0, 1)
            view = work_frame
            self.stats["analyze_errors"] = int(self.stats.get("analyze_errors", 0)) + 1
            if now_loop - self._last_analyze_err_ts >= 30.0:
                self._last_analyze_err_ts = now_loop
                self._logger.exception("Kare analizi hatasi (dongu devam ediyor): %s", slot.name)
        if view_seq is None or slot.drawn_seq == view_seq:
            slot.last_view = view
            slot.drawn_seq += 1
        slot.person_count = int(self.stats.get("person_count") or 0)
        self._analyze_count += 1
        self.stats["latency_ms"] = tek_ag_ms
        self.stats["stage_ms"]["tek_ag"] = tek_ag_ms
        self.stats["stage_ms"]["aday_ag"] = self._last_candidate_ms
        with self._frame_lock:
            self._latest_raw_frame = raw

    def _run_analysis_batch(
        self, batch_jobs: List[Tuple[CameraSlot, np.ndarray, np.ndarray, float, Optional[int]]]
    ) -> None:
        """Enterprise multi-camera batched network pass: runs ONE batched `predict()` across active cameras."""
        if not batch_jobs:
            return
        if len(batch_jobs) == 1:
            self._run_analysis(*batch_jobs[0])
            return

        from fast_backend import predict

        t_net0 = time.perf_counter()
        self._closer_look_ready()
        work_frames = [j[2] for j in batch_jobs]
        try:
            batch_results = predict(
                self.model,
                work_frames,
                self.config.imgsz,
                self.config.conf_threshold,
                self._infer_half,
                iou=self.config.nms_iou,
                agnostic_nms=self.config.agnostic_nms,
            )
        except Exception:
            for job in batch_jobs:
                self._run_analysis(*job)
            return

        per_cam_ms = round(((time.perf_counter() - t_net0) * 1000.0) / float(max(1, len(batch_jobs))), 1)
        for idx, (slot, raw, work_frame, now_loop, view_seq) in enumerate(batch_jobs):
            self.tracks = slot.tracks
            self.camera = slot.camera
            self._active_scene = slot.scene
            self._active_camera_name = slot.name
            self._active_propagator = slot.propagator
            self._last_candidate_ms = 0.0
            res_i = batch_results[idx] if idx < len(batch_results) else None
            try:
                view = self._analyze_frame(work_frame, slot.tracker, res_i, frame_ts=now_loop, raw_frame=raw)
            except Exception:
                view = work_frame
                self.stats["analyze_errors"] = int(self.stats.get("analyze_errors", 0)) + 1
                if now_loop - self._last_analyze_err_ts >= 30.0:
                    self._last_analyze_err_ts = now_loop
                    self._logger.exception("Toplu kare analizi hatasi (dongu devam ediyor): %s", slot.name)
            if view_seq is None or slot.drawn_seq == view_seq:
                slot.last_view = view
                slot.drawn_seq += 1
            slot.person_count = int(self.stats.get("person_count") or 0)
            self._analyze_count += 1
        self.stats["latency_ms"] = per_cam_ms
        self.stats["stage_ms"]["tek_ag"] = per_cam_ms
        self.stats["stage_ms"]["aday_ag"] = self._last_candidate_ms
        with self._frame_lock:
            self._latest_raw_frame = batch_jobs[-1][1]

    def _analysis_loop(self) -> None:
        """Network consumer: analyses the newest single frame or multi-camera batch handed over by the display loop."""
        while self.running:
            job = self._analysis_queue.get_latest(timeout=0.05)
            if job is None:
                self._settle_idle()
                continue
            try:
                if isinstance(job, list):
                    self._run_analysis_batch(job)
                else:
                    self._run_analysis(*job)
            finally:
                self._analysis_busy = False

    def _render_loop(self) -> None:
        """Consumer stage: JPEG encoding off inference thread, smooth up to 60 FPS."""
        while self.running:
            item = self._render_queue.get_latest(timeout=0.05)
            if item is None:
                continue
            now_r = time.perf_counter()
            min_gap = 0.85 / 60.0
            wait_s = min_gap - (now_r - self._last_jpeg_ts)
            if wait_s > 0.0015:
                time.sleep(min(wait_s, min_gap))
                newer = self._render_queue.get_latest(timeout=0.0)
                if newer is not None:
                    item = newer
            annotated, raw, updated_cam = item
            self._encode_and_store(annotated, raw, updated_cam)
            self._last_jpeg_ts = time.perf_counter()

    def _submit_render(self, annotated: np.ndarray, raw: Optional[np.ndarray], updated_cam: str = "") -> None:
        if self._render_thread is not None and self._render_thread.is_alive():
            self._render_queue.put_latest((annotated, raw, updated_cam))
        else:
            self._encode_and_store(annotated, raw, updated_cam)

    def _scene_summary(self) -> str:
        return ""

    @staticmethod
    def _cap_preview(frame: np.ndarray, max_w: int = 960) -> np.ndarray:
        return cap_preview(frame, max_w=max_w)

    def get_camera_statuses(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for s in self.slots:
            hs = s.camera.health_snapshot()
            out.append(
                {
                    "name": s.name,
                    "source": redact_secrets(s.source),
                    "connected": bool(s.camera.connected),
                    "status": "Bagli" if s.camera.connected else "Gelmiyor",
                    "error": s.camera.error or "",
                    "backend": hs["backend"],
                    "measured_fps": hs["measured_fps"],
                    "last_frame_ts": hs["last_frame_ts"],
                    "last_frame_age_sec": hs["last_frame_age_sec"],
                    "frames_read": hs["frames_read"],
                    "dropped_frames": hs["dropped_frames"],
                    "reconnect_count": hs["reconnect_count"],
                    "downtime_sec": hs["downtime_sec"],
                    "person_count": int(s.person_count),
                    "mirror": bool(s.camera.mirror),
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
        return compose_slot_views(self.slots, self._make_placeholder_frame)

    def _process_loop(self) -> None:
        fps_timer = time.time()
        preview_counter = 0
        analyze_counter = 0
        last_view_seq_sum = -1

        while self.running:
            self.stats["camera_count"] = len(self.slots)
            self.stats["camera_connected"] = any(slot.camera.connected for slot in self.slots)
            self.stats["camera_statuses"] = self.get_camera_statuses()
            self.stats["visitors_today"] = len(self._seen_visitors_today)
            self.stats["vlm_calls_today"] = int(getattr(self.vlm_verifier, "calls_today", 0) or 0)
            self.stats["recording_clips"] = self.clip_queue.active_count
            self.stats["clip_queue_pending"] = self.clip_queue.pending_count
            self.stats["clip_ai"] = self.clip_checks.state
            err = next((slot.camera.error for slot in self.slots if slot.camera.error and not slot.camera.connected), None)
            if err and not self.stats["camera_connected"]:
                self.stats["error"] = err
            elif self.stats["camera_connected"] and self.stats["model_loaded"]:
                self.stats["error"] = None

            for slot in self.slots:
                slot.camera.revive()
            if self.slots and all(slot.camera.needs_new_process for slot in self.slots):
                self._logger.error("Hicbir kamera yanit vermiyor, motor yeniden baslatiliyor.")
                restart_engine()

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
                    slot.drawn_seq += 1
                self._submit_render(self._compose_views(), None, self.slots[0].name if self.slots else "")
                time.sleep(0.03)
                continue

            step = max(1, int(self.config.process_every_n), round(30.0 / self.looks_per_sec))
            self.stats["hardware_telemetry"] = self.load_balancer.sample()
            self.stats["watchdog_reconnects"] = self.watchdog.summary()["total_reconnects"]
            now_loop = time.time()

            # Fair multi-camera scheduling: pick the connected camera waited on longest (equal rate across all cameras)
            oldest_slot = min(
                (s for s in self.slots if s.camera.connected),
                key=lambda s: s.last_analyzed_ts,
                default=None,
            )

            t_read0 = time.perf_counter()
            chosen_due: Optional[Tuple[CameraSlot, np.ndarray, np.ndarray]] = None
            multi_cam_ready: List[Tuple[str, Tuple[CameraSlot, np.ndarray, np.ndarray]]] = []
            multi_mode = len(self.slots) > 1 and getattr(self, "cam_scheduler", None) is not None
            saw_frame = False
            updated_cam_name = ""
            own_thread = self._analysis_thread is not None and self._analysis_thread.is_alive()

            for cam_prio, slot in enumerate(self.slots):
                if not slot.camera.connected:
                    if self.watchdog.check_needs_reconnect(slot.name, now_loop):
                        self._logger.warning("Kamera koptu / yeniden baglaniyor: %s", slot.name)
                        self.event_bus.publish("watchdog", {"camera": slot.name, "status": "reconnecting"})
                    if self.config.tamper_alert_enabled:
                        lost_ev = self.camera_guard.check_signal_lost(slot.name, now_loop)
                        if lost_ev is not None:
                            self.stats["tamper_warning"] = f"{slot.name}: {lost_ev['reason']}"
                            self._logger.warning("KAMERA SABOTAJ / KOPMA: %s — %s", slot.name, lost_ev["reason"])
                            if self.config.telegram_bot_token and self.config.telegram_chat_id:
                                send_telegram_tamper_async(
                                    self.config.telegram_bot_token,
                                    self.config.telegram_chat_id,
                                    slot.name,
                                    str(lost_ev["reason"]),
                                    logger=self._logger,
                                )
                    continue

                frame = slot.camera.read_latest(timeout=0.012 if len(self.slots) == 1 else 0.003)
                if frame is None:
                    if self.watchdog.check_needs_reconnect(slot.name, now_loop):
                        self._logger.warning("Kamera akisi dondu, yeniden baglaniyor: %s", slot.name)
                        self.event_bus.publish("watchdog", {"camera": slot.name, "status": "stalled_reconnect"})
                    continue

                saw_frame = True
                frame_q = getattr(slot.camera, "latest_queue", None)
                seq = int(frame_q.pushed) if frame_q is not None else slot.last_frame_seq + 1
                if seq == slot.last_frame_seq:
                    continue  # camera alive, no new frame yet: never redraw/re-encode the same image
                slot.last_frame_seq = seq
                self.watchdog.heartbeat(slot.name, now_loop)
                slot.frame_idx += 1

                priv_polys = self.zone_manager.privacy_polygons(slot.name)
                preview = self._cap_preview(frame, 960)
                if preview is frame:
                    preview = frame.copy()  # the camera's own picture stays clean for the zone editor and the hand close-ups
                if priv_polys:
                    apply_privacy_masks(preview, priv_polys)

                if multi_mode:
                    # Enterprise Priority Scheduler: classify camera into alert/active/idle in <0.15 ms
                    self.cam_scheduler.observe_frame(slot.name, preview, now_loop, person_count=slot.person_count)
                    want_analyze = not self._analysis_busy
                else:
                    is_fair_turn = (len(self.slots) == 1) or (slot is oldest_slot)
                    due = analysis_due(step, now_loop - slot.last_analyzed_ts) if own_thread else slot.frame_idx % step == 0
                    want_analyze = (chosen_due is None) and is_fair_turn and not self._analysis_busy and due

                if not want_analyze:
                    self._draw_live_view(slot, frame, preview, now_loop)
                    preview_counter += 1
                    if not updated_cam_name:
                        updated_cam_name = slot.name
                    continue

                work_frame = preview.copy()
                slot.propagator.note_frame(preview, now_loop)
                self._draw_live_view(slot, frame, preview, now_loop)
                preview_counter += 1
                if self.config.tamper_alert_enabled:
                    tamper_ev = self.camera_guard.update(slot.name, work_frame, now_loop)
                    if tamper_ev is not None:
                        self._active_camera_name = slot.name
                        self.stats["tamper_warning"] = f"{slot.name}: {tamper_ev['reason']}"
                        fh_t, fw_t = work_frame.shape[:2]
                        self._emit_alert(
                            frame=work_frame,
                            bbox=(0, 0, fw_t, fh_t),
                            confidence=0.95,
                            reason=f"KAMERA SABOTAJI: {tamper_ev['reason']}",
                            track_id=0,
                            calib_features={"trigger": f"tamper_{tamper_ev['kind']}"},
                            level="alarm",
                            event_type="camera_tamper",
                        )
                        if self.config.telegram_bot_token and self.config.telegram_chat_id:
                            send_telegram_tamper_async(
                                self.config.telegram_bot_token,
                                self.config.telegram_chat_id,
                                slot.name,
                                str(tamper_ev["reason"]),
                                logger=self._logger,
                            )
                    elif self.stats["tamper_warning"].startswith(f"{slot.name}: ") and self.camera_guard.view_is_back(slot.name):
                        self.stats["tamper_warning"] = ""
                work_frame, low_light_on, _ = enhance_low_light_if_needed(
                    work_frame, enabled=bool(self.config.auto_low_light)
                )
                self.stats["low_light_active"] = bool(low_light_on)
                if self.config.fire_alert_enabled or self.config.after_hours_alert_enabled:
                    excl_p = (self.zone_manager.zones.get(slot.name) or {}).get("exclude") or ()
                    safety_evs = slot.safety.update(
                        work_frame,
                        timestamp=now_loop,
                        opening_time=self.config.opening_time,
                        closing_time=self.config.closing_time,
                        after_hours_enabled=bool(self.config.after_hours_alert_enabled),
                        fire_detection_enabled=bool(self.config.fire_alert_enabled),
                        excluded_polygons=excl_p,
                    )
                    if safety_evs:
                        self._active_camera_name = slot.name
                        fh_s, fw_s = work_frame.shape[:2]
                        for sev in safety_evs:
                            s_msg = (
                                "Olasi yangin/alev hareketi! Acil kontrol edin."
                                if sev == "possible_fire"
                                else "Mesai disi hareket tespit edildi! Kontrol edin."
                            )
                            self._emit_alert(
                                frame=work_frame,
                                bbox=(0, 0, fw_s, fh_s),
                                confidence=0.90,
                                reason=s_msg,
                                track_id=0,
                                calib_features={"trigger": sev},
                                level="alarm",
                            )
                updated_cam_name = slot.name
                if multi_mode:
                    multi_cam_ready.append((slot.name, (slot, frame, work_frame)))
                else:
                    slot.last_analyzed_ts = now_loop
                    if not self._has_motion(work_frame, slot):
                        slot.propagator.clear()
                        slot.person_count = 0
                        continue
                    chosen_due = (slot, frame, work_frame)

            oku_ms = round((time.perf_counter() - t_read0) * 1000.0, 1)

            if not saw_frame:
                self._submit_render(
                    self._make_placeholder_frame(self.stats.get("error") or "Kamera sinyali bekleniyor (USB / RTSP)..."),
                    None,
                    "",
                )
                time.sleep(0.05)
                continue

            if multi_mode and multi_cam_ready and not self._analysis_busy:
                from enterprise_scale import recommended_batch_size

                max_b = recommended_batch_size(len(self.slots), str(self.stats.get("infer_backend", "")))
                picked = self.cam_scheduler.select_batch(multi_cam_ready, now_loop, max_batch=max_b)
                batch_jobs: List[Tuple[CameraSlot, np.ndarray, np.ndarray, float, Optional[int]]] = []
                for _, (sl_b, raw_b, wf_b) in picked:
                    sl_b.last_analyzed_ts = now_loop
                    batch_jobs.append((sl_b, raw_b, wf_b, now_loop, sl_b.drawn_seq))
                if batch_jobs:
                    if own_thread:
                        self._analysis_busy = True
                        self._analysis_queue.put_latest(batch_jobs)
                    else:
                        self._run_analysis_batch(batch_jobs)
                elif not own_thread:
                    self._settle_idle()
            elif chosen_due is not None:
                slot, raw, work_frame = chosen_due
                if own_thread:
                    self._analysis_busy = True
                    self._analysis_queue.put_latest((slot, raw, work_frame, now_loop, slot.drawn_seq))
                else:
                    self._run_analysis(slot, raw, work_frame, now_loop)
            elif not own_thread:
                self._settle_idle()

            self.stats["person_count"] = sum(s.person_count for s in self.slots)
            self.stats["dropped_frames"] = sum(s.camera.dropped_frames for s in self.slots) + self._render_queue.dropped
            self.stats["ring_buffer_mb"] = round(sum(s.camera.ring_buffer_bytes() for s in self.slots) / (1024.0 * 1024.0), 2)
            if getattr(self, "cam_scheduler", None) is not None and len(self.slots) > 1:
                self.stats["enterprise_scheduler"] = self.cam_scheduler.summary()
            self.stats["stage_ms"]["oku"] = oku_ms

            now = time.time()
            dt_fps = now - fps_timer
            if dt_fps >= 1.0:
                # Camera pictures shown per second and connected camera
                self.stats["fps"] = round(preview_counter / dt_fps / max(1, sum(s.camera.connected for s in self.slots)), 1)
                self.stats["analyze_fps"] = round((self._analyze_count - analyze_counter) / dt_fps, 1)
                self.stats["too_slow"] = self.speed_watch.too_slow(
                    now, self.stats["analyze_fps"], sum(s.person_count > 0 for s in self.slots)
                )
                preview_counter = 0
                analyze_counter = self._analyze_count
                fps_timer = now

            if (now - self._last_stage_log_ts) >= 30.0:
                self._last_stage_log_ts = now
                # 24/7 Memory & Temp-File Leak Guard: prune expired tracks, focus timers, and sent Telegram copies
                self._focus_until = {k: v for k, v in self._focus_until.items() if v > now - 30.0}
                for sl in self.slots:
                    stale_tids = [tid for tid, st_t in sl.tracks.items() if (now - st_t.last_seen) > 45.0]
                    for tid in stale_tids:
                        sl.tracks.pop(tid, None)
                try:
                    cutoff_tg = now - 3600.0
                    for tmp_tg in self.alerts_path.glob("tg_*"):
                        if tmp_tg.is_file() and tmp_tg.stat().st_mtime < cutoff_tg:
                            tmp_tg.unlink(missing_ok=True)
                except OSError:
                    pass
                st_ms = self.stats["stage_ms"]
                self._logger.info(
                    "asama sureleri (ms): oku=%.1f tek-ag=%.1f aday-ag=%.1f jpeg=%.1f | onizleme=%.1f fps analiz=%.1f fps | kayit kuyrugu aktif=%d bekleyen=%d",
                    st_ms["oku"], st_ms["tek_ag"], st_ms["aday_ag"], st_ms["jpeg"],
                    self.stats["fps"], self.stats["analyze_fps"],
                    self.clip_queue.active_count, self.clip_queue.pending_count,
                )

            # Encode only when some view actually changed (new camera frame or a finished analysis).
            view_seq_sum = sum(s.drawn_seq for s in self.slots)
            if view_seq_sum != last_view_seq_sum:
                last_view_seq_sum = view_seq_sum
                self._submit_render(self._compose_views(), None, updated_cam_name)
            else:
                time.sleep(0.001)

    def _draw_live_view(self, slot: CameraSlot, frame: np.ndarray, preview: np.ndarray, now: float) -> None:
        """Draw zones and the carried-over people into `preview` and make it the camera's live view."""
        fh, fw = preview.shape[:2]
        carried = slot.propagator.propagate(now, fw, fh, frame=preview)  # first: it follows the picture, not the lines
        self._draw_shelf(preview, self.shelf_pixels(slot.name, fw, fh), slot.name)
        self.zone_manager.draw(preview, slot.name)
        if self.config.heatmap_enabled:
            self.heatmap.render_overlay(preview, slot.name, alpha=0.40)
        draw_kps = bool(self.config.draw_skeleton)
        for item in carried:
            bx1, by1, bx2, by2 = item["bbox"]
            if item.get("group") == "crowd":
                draw_crowd_person(preview, (bx1, by1, bx2, by2), str(item.get("label", "")))
                continue
            ov = item.get("overlay")
            if ov is not None:
                draw_person_overlay(
                    preview,
                    bbox=(bx1, by1, bx2, by2),
                    track_id=int(item["track_id"]),
                    activity_label=str(ov.get("activity") or ""),
                    status_label=str(ov.get("status") or ""),
                    alert_state=str(ov.get("state") or "normal"),
                    mask=None,
                    kps=ov.get("kps") if draw_kps else None,
                    confs=ov.get("kcf") if draw_kps else None,
                    pocket_box=ov.get("pocket"),
                )
            else:
                col = item["color"]
                cv2.rectangle(preview, (bx1, by1), (bx2, by2), col, 3 if item["confirmed"] else 2)
                cv2.putText(preview, item["label"], (bx1, max(20, by1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        if self.config.focus_zoom_enabled and carried:
            render_best_dual_hand_zooms(raw_frame=frame, annotated=preview, items=carried, now=now)
        slot.last_view = preview
        slot.drawn_seq += 1

    def _encode_and_store(self, annotated: np.ndarray, raw: Optional[np.ndarray], updated_cam: str = "") -> None:
        t0 = time.perf_counter()
        q = [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)]
        ok, buf = cv2.imencode(".jpg", annotated, q)

        jpeg_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self.stats["stage_ms"]["jpeg"] = jpeg_ms
        if ok:
            with self._frame_lock:
                self._latest_jpeg = buf.tobytes()
                if raw is not None:
                    self._latest_raw_frame = raw
            if self.on_new_picture is not None:
                self.on_new_picture()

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

        # Shelf-zone zoom (shared by live cameras and the Admin video test): re-detect on the
        # full-resolution crop around the drawn shelf so distant shoppers (a few px tall at the live
        # network size) are still found. Balanced: every 2nd analysed frame, pro: every frame, eco: off.
        result = self._maybe_zone_zoom(result, frame, raw_frame)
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
            except Exception as exc:
                self._log_suppressed("TTA birlestirme hatasi", exc)

        if tta_arrays is not None:
            xyxy, tta_confs, tta_clss, tta_names = tta_arrays
            if len(xyxy) == 0:
                self.stats["person_count"] = 0
                if self._active_propagator is not None:
                    self._active_propagator.update([], now)
                if scene is not None:
                    scene.draw(annotated)
                return annotated
            ids = tracker.assign(xyxy, frame=frame) if tracker is not None else np.arange(len(xyxy))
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
            self._watch_hands(now, frame)  # the place without anybody
            self._settle_waiting(now, self._active_camera_name)
            if self._active_propagator is not None:
                self._active_propagator.update([], now)
            if scene is not None:
                scene.draw(annotated)
            return annotated

        res = result
        xyxy = res.boxes.xyxy.cpu().numpy()
        ids = tracker.assign(xyxy, frame=frame) if tracker is not None else np.arange(len(xyxy))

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
        """Webcam view that fills the picture: a face, a torso, or somebody standing right at the lens.

        The old rule wanted empty space above the head and a nearly square box. The false alerts of this camera
        have the head at the top edge and the body cut off below, so they never counted as close-ups.
        """
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        cut_off = y2 >= fh - 16 or (bh / float(fh)) >= 0.88
        standing = (bh / float(fh)) >= 0.70 and (bw / float(fw)) >= 0.36 and (
            y1 <= int(fh * 0.12) or (bh / float(bw)) < 1.55
        )
        # Sitting at the desk: the head is not at the top edge, but the body is wide and cut off below.
        seated = (bw / float(fw)) >= 0.48 and (bh / float(fh)) >= 0.42
        return bool(cut_off and (standing or seated))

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
            except Exception as exc:
                self._log_suppressed("Nesne/canta modeli hatasi", exc)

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
                                except Exception as exc:
                                    self._log_suppressed("El bolgesi yakin cekim hatasi", exc)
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
                {
                    "track_id": tid,
                    "bbox": bbox,
                    "label": f"ID:{tid} | {activity_lbl} | {label}",
                    "color": color,
                    "confirmed": confirmed,
                    "overlay": {
                        "activity": activity_lbl,
                        "status": label,
                        "state": alert_state,
                        "kps": None if state.behavior.last_kps is None else np.asarray(state.behavior.last_kps, dtype=np.float32).copy(),
                        "kcf": None if state.behavior.last_confs is None else np.asarray(state.behavior.last_confs, dtype=np.float32).copy(),
                        "pocket": state.behavior.last_pocket_box,
                    },
                }
            )

            if confirmed and (now - state.last_alert_time) >= self.config.cooldown_seconds:
                state.last_alert_time = now
                state.conceal_window.clear()
                state.cctv_window.clear()
                state.conceal_frames = 0
                state.signals.reset_alarm_evidence()
                self._emit_alert(frame=frame, bbox=bbox, confidence=disp_conf, reason=ALERT_MESSAGE, track_id=tid)

        if self._active_propagator is not None:
            self._active_propagator.update(propagator_items, now)

        self._save_and_prune_tracks(now)
        return annotated

    @staticmethod
    def _compute_torso_hist(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        tx1 = max(0, int(x1 + 0.20 * bw))
        tx2 = min(fw, int(x2 - 0.20 * bw))
        ty1 = max(0, int(y1 + 0.16 * bh))
        ty2 = min(fh, int(y1 + 0.58 * bh))
        crop = frame[ty1:ty2, tx1:tx2]
        if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
            return None
        small = cv2.resize(crop, (16, 16), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        h_h = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten()
        h_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
        h_v = cv2.calcHist([hsv], [2], None, [4], [0, 256]).flatten()
        vec = np.concatenate([h_h, h_s, h_v]).astype(np.float32)
        nrm = float(np.linalg.norm(vec))
        return (vec / nrm) if nrm > 1e-6 else None

    def _get_or_restore_track(
        self,
        tid: int,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        now: float,
        on_screen: Set[int],
    ) -> PersonTrackState:
        """State of this track id; a new id takes over the state of a similar person who just vanished nearby.

        `on_screen` = every track id in the current frame: their state is never handed to someone else.
        """
        st = self.tracks.get(tid)
        if st is not None:
            return st
        x1, y1, x2, y2 = bbox
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        sz = max(24.0, float(max(x2 - x1, y2 - y1)))
        new_hist = self._compute_torso_hist(frame, bbox)

        best_lost_id: Optional[int] = None
        best_score = -1.0
        # The tracker often gives the same person a new id after a short miss. Their old state is then still in
        # self.tracks (it moves to _lost_tracks only after 8 s), so look there too.
        missing = [(k, v) for k, v in self.tracks.items() if k not in on_screen]
        for lid, lst in list(self._lost_tracks.items()) + missing:
            dt = now - lst.last_seen
            if dt < 0.0 or dt > 10.0:
                self._lost_tracks.pop(lid, None)
                continue
            lx1, ly1, lx2, ly2 = lst.last_bbox
            lsz = max(24.0, float(max(lx2 - lx1, ly2 - ly1)))
            ratio = sz / max(1.0, lsz)
            if ratio < 0.42 or ratio > 2.35:
                continue
            dist = float(np.hypot(cx - 0.5 * (lx1 + lx2), cy - 0.5 * (ly1 + ly2)))
            if dist > 1.75 * max(sz, lsz):
                continue
            app_sim = 0.70
            if new_hist is not None and lst.torso_hist is not None:
                app_sim = float(np.dot(new_hist, lst.torso_hist))
                if app_sim < 0.52:
                    continue
            comb = app_sim - 0.25 * (dist / max(1.0, max(sz, lsz)))
            if comb > best_score:
                best_score = comb
                best_lost_id = lid

        # Upgrade #5: Distant-CCTV Velocity + HSV Clothing Bridge across 3.8s shelf/shopper occlusions
        bridged_distant = False
        if best_lost_id is None and new_hist is not None:
            from distant_cctv import find_distant_track_bridge

            bridge_id = find_distant_track_bridge(
                bbox=bbox,
                frame_shape=frame.shape[:2],
                now=now,
                new_hist=new_hist,
                candidates=list(self._lost_tracks.items()) + missing,
                max_gap_sec=3.8,
            )
            if bridge_id is not None:
                best_lost_id = bridge_id
                bridged_distant = True

        if best_lost_id is not None:
            restored = self._lost_tracks.pop(best_lost_id, None) or self.tracks.pop(best_lost_id)
            restored.track_id = tid
            restored.last_seen = now
            restored.last_bbox = bbox
            if new_hist is not None:
                restored.torso_hist = new_hist
            self.tracks[tid] = restored
            ov_mon = getattr(self, "overhead_monitor", None)
            if ov_mon is not None:
                ov_mon.transfer_track(self._active_camera_name or self.config.camera_name, best_lost_id, tid)
            if bridged_distant:
                self.stats["distant_track_bridges"] = int(self.stats.get("distant_track_bridges", 0)) + 1
            return restored

        created = PersonTrackState(track_id=tid, first_seen=now, last_seen=now, torso_hist=new_hist)
        self.tracks[tid] = created
        return created

    def _save_and_prune_tracks(self, now: float) -> None:
        stale = [tid for tid, st in self.tracks.items() if now - st.last_seen > 8.0]
        for tid in stale:
            st = self.tracks.pop(tid, None)
            if st is not None and (
                st.signals.shop_ema >= 0.15
                or st.intake.source
                or len(st.crop_tube) >= 3
                or len(st.vlm_tube) >= 2
            ):
                self._lost_tracks[tid] = st
            self._focus_until.pop(tid, None)
        for lid in list(self._lost_tracks.keys()):
            if (now - self._lost_tracks[lid].last_seen) > 10.0:
                self._lost_tracks.pop(lid, None)
        if len(self._lost_tracks) > 16:
            oldest = sorted(self._lost_tracks.items(), key=lambda kv: kv[1].last_seen)[: len(self._lost_tracks) - 16]
            for lid, _ in oldest:
                self._lost_tracks.pop(lid, None)
        # Hard cap for crowded scenes to keep weak PCs stable.
        max_tracks = 60 if self._profile_key == "eco" else 100
        if len(self.tracks) > max_tracks:
            ranked = sorted(
                self.tracks.items(),
                key=lambda kv: (
                    1 if (kv[1].signals.shop_ema >= 0.15 or kv[1].intake.source) else 0,
                    kv[1].last_seen,
                ),
            )
            for tid, _ in ranked[: len(self.tracks) - max_tracks]:
                self.tracks.pop(tid, None)

    def _watch_hands(self, now: float, frame: np.ndarray, *people: Any) -> None:
        """Keep what the hands of everybody in view look like, for the last look before an alert."""
        seen = self.hand_watch.add(self._active_camera_name, now, frame, *people)
        self.hand_states.add(
            now, frame, seen, {tid: state.hands for tid, state in self.tracks.items()},
            {tid: state.intake.candidate_bag_box for tid, state in self.tracks.items()},
        )

    def _hold_alert(self, state: PersonTrackState, held: Held) -> None:
        """Nobody is told before the hands have been looked at (`LastLook`)."""
        if not state.last_look.hold(held):
            return
        held.alert = self._keep_picture(held.alert)
        if self.camera is not None:  # it forgets its pictures after seven seconds
            held.alert["before"] = self.camera.snapshot_ring_buffer_before(held.alert["at"], float(self.config.clip_pre_seconds))
        self.hand_states.ask(state.hands, held.ts, wait=not self._async_temporal)
        if state not in self._waiting:
            self._waiting.append(state)

    @staticmethod
    def _keep_picture(alert: Dict[str, Any]) -> Dict[str, Any]:
        """The arrays belong to the picture analysed now and may be used for the next one."""
        return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in alert.items()}

    def _settle_waiting(self, now: float, camera: str = "") -> None:
        """Alerts whose last look is done go out, or not. `camera`: a picture of this one has just been analysed."""
        if camera:
            self._looked[camera] = now
        for state in list(self._waiting):
            look = state.last_look
            if look:
                self._settle(state, now)
            if not look:
                self._waiting.remove(state)
        self._settle_checks()

    def _settle(self, state: PersonTrackState, now: float) -> None:
        look = state.last_look
        # Several cameras take turns, so a person not seen for a moment may simply not have been looked at. A camera that
        # sends nothing any more, or in whose picture nothing moves, is another matter: then the person counts as gone.
        looked = self._looked.get((look.open or look.queue[0]).alert["camera_name"], now)
        looked = now if now - looked > CAMERA_QUIET_SEC else looked
        try:
            if look.open is not None:
                self.hand_states.ask(state.hands, looked, wait=not self._async_temporal)
            held = look.settle(looked, state.hands, state.last_seen, self.hand_states.works)
        except Exception:
            self.hand_states.failed("Eldeki esya degerlendirilemedi")
            held = look.settle(looked, state.hands, state.last_seen, False)
        if held is not None:
            self._examine(state, held, now)
        elif look.dropped and not look:
            state.pending_alert = None  # what was seen up to now came from the same harmless movement
            state.persistent.cues.clear()
            if look.dropped == "own":
                state.own_shown_until = now + 2.0
            self._logger.info("Uyari gonderilmedi: %s (kisi %s)", HAND_SKIPS.get(look.dropped, HAND_SKIPS["held"]), state.track_id)
            if look.dropped == "empty" and look.lost is not None:
                self._wonder(state, look.lost)
        look.lost = None  # it holds pictures

    def finish_recording(self, now: float) -> None:
        """A recording has ended: alerts that still wait are settled as if everybody had left the picture."""
        for _ in range(40):
            if not self._waiting:
                break
            now += 0.5
            self._settle_waiting(now, self._active_camera_name)

    def _settle_idle(self) -> None:
        """No new picture right now. An answer may have come all the same, or whoever caused an alert has left."""
        if not self._waiting and not self.clip_checks.waiting:
            return
        try:
            self._settle_waiting(time.time())
        except Exception:
            self._logger.exception("Bekleyen uyari gonderilemedi")

    def _examine(self, state: PersonTrackState, held: Held, now: float) -> None:
        """Before anybody is told, the AI on this computer watches the whole clip (`clip_ai`)."""
        alert, checks = held.alert, self.clip_checks
        camera, at = alert["camera"], float(alert["at"])
        if camera is None or held.trigger == "exit_without_checkout" or not checks.open:
            self._report(state, held, now)
            return
        same = checks.same_clip(state, at, held.moment)
        if same is not None:
            if same.held.weak and not held.weak:  # the stronger of the two
                same.held = replace(held, moment=held.moment or same.held.moment, alert=self._keep_picture(alert))
            return
        held.alert = self._keep_picture(alert)
        before = alert.get("before") or camera.snapshot_ring_buffer_before(at, BEFORE_SEC)
        if not checks.add(Check(state, held, camera, at, before)):
            self._report(state, held, now)
        elif held.trigger == INSERT_TRIGGER:
            state.insertion.consume()

    def _wonder(self, state: PersonTrackState, held: Held) -> None:
        """Something was noticed that is not worth an alert. The AI may watch the clip, and only if it is sure somebody is told."""
        alert = held.alert
        camera, at = alert["camera"], float(alert["at"])
        if camera is None or not self.clip_checks.spare(time.time()):
            return
        held.alert = self._keep_picture(alert)
        before = alert.get("before") or camera.snapshot_ring_buffer_before(at, BEFORE_SEC)
        if self.clip_checks.add(Check(state, held, camera, at, before, sure_only=True)):
            self.hand_states.ask(state.hands, held.ts, wait=not self._async_temporal)

    def _settle_checks(self) -> None:
        """Alerts whose clip has been watched go out, or not."""
        clock = time.time()
        for check in self.clip_checks.waiting:  # the hands are forgotten after a while
            if check.sure_only and check.hands is None and check.person.hands.known_until(check.held.ts) >= check.held.ts:
                check.hands = check.person.hands.say(check.held.ts)
        for check in self.clip_checks.step(clock) if self.clip_checks.waiting else ():
            state, held = check.person, check.held
            if check.sure_only and (check.verdict != CONFIRMED or check.hands == "own"):  # whose it is, the AI cannot know
                self._logger.info("Yapay zeka supheli ani dogrulamadi, uyari yok (kisi %s)", state.track_id)
            elif check.verdict == HARMLESS:
                self._logger.info("Uyari gonderilmedi: yapay zeka klipte gizleme gormedi (kisi %s)", state.track_id)
            elif not held.weak or held.moment or not 0.0 <= check.at - state.persistent.last_fired < PERSIST_COOLDOWN_SEC:
                held.alert.update(at=check.at, before=check.before, after=check.after, check=check)
                self._report(state, held, check.at)  # by the time it happened: the answers may come close together
                state.alert_shown_until = clock + ALERT_SHOWN_SEC
                self._focus_until[state.track_id] = clock + 5.0

    def _report(self, state: PersonTrackState, held: Held, now: float) -> None:
        """Tell the staff, unless it belongs to an alert they already have."""
        alert, trigger, cam = held.alert, held.trigger, held.alert["camera_name"]
        if held.weak:
            state.persistent.last_fired = now
        else:  # a weak panel note must not hold back a confirmed alert after it
            state.last_alert_time = now
            state.shop_crop.reset()
        if trigger == INSERT_TRIGGER:
            state.insertion.consume()
        paced = self._camera_alert_times.get(cam)
        level = alert_level(trigger, alert["calib_features"], held.inp.conf_t)
        if alert.get("check") is not None and alert["check"].verdict == CONFIRMED:
            level = "alarm"  # the rules saw it, and the AI that watched the whole clip as well
        next_ep = bool(
            state.episode.is_consecutive_episode(now)
            or (state.acts.over and state.acts.last > 0.0 and (now - state.acts.last) >= REARM_GAP_SEC)
        )
        window = self._merge_window(state, held.moment, cam)
        if 0.0 <= now - state.silenced_at < (INSERT_MERGE_SEC if level == "alarm" else window or CAMERA_ALERT_MERGE_SEC):
            level = None  # still the movement that was compared and dropped a moment ago
        else:
            level = self._camera_paced_level(
                level,
                now,
                trigger,
                window,
                cam,
                track_id=int(state.track_id),
                bbox=alert.get("bbox"),
                next_episode=next_ep,
            )
        state.acts.reported(now)
        if level is not None or held.moment:  # merged: the video of the alert just before shows the hand going in
            state.insertion.reported(now, 2 if level == "alarm" or trigger == INSERT_TRIGGER else 1)
        state.alert_shown_until = now + ALERT_SHOWN_SEC
        self._focus_until[state.track_id] = now + 5.0
        if level == "alarm":
            state.last_alarm_time = now
        if level is not None:
            # Slice vlm_tube to the current episode BEFORE advancing episode_start_ts
            raw_vlm_tube = alert.get("vlm_tube")
            if raw_vlm_tube is not None and state.episode.episode_num >= 1:
                sliced_vlm = state.episode.slice_vlm_frames(raw_vlm_tube, getattr(state, "pinned_shelf_vlm_frame", None))
                if len(sliced_vlm) >= 2:
                    alert["vlm_tube"] = sliced_vlm
            ep_num = state.episode.record_alert(now)
            alert["episode_num"] = ep_num
            alert["reason"] = format_episode_reason(str(alert.get("reason", "")), ep_num)
            last_tids = getattr(self, "_camera_last_alert_tid", None)
            if isinstance(last_tids, dict):
                last_tids[cam] = int(state.track_id)
            self._raise_alert(state, held.inp, trigger, paced, level=level, **alert)

    def _analyze_pose_model(
        self,
        frame: np.ndarray,
        annotated: np.ndarray,
        res: Any,
        now: float,
        ids: np.ndarray,
        raw_frame: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Unified high-recall pose + continuous 2x bag/shoplifting scan + async R(2+1)D + fridge-safe rule."""
        fh, fw = frame.shape[:2]
        hi_frame = raw_frame if (raw_frame is not None and raw_frame.size > 0) else frame
        rh, rw = hi_frame.shape[:2]
        sx_hi, sy_hi = rw / float(max(1, fw)), rh / float(max(1, fh))
        distant_refined_this_tick = 0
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
        exit_polys = self.zone_manager.get_exit_polygons(self._active_camera_name, fw, fh)
        # Evidence threshold for the exit rule follows the live sensitivity + store calibration.
        base_ev = 0.42 if self.config.sensitivity >= 0.75 else (0.60 if self.config.sensitivity <= 0.55 else 0.50)
        self.exit_rule.evidence_threshold = max(0.35, min(0.80, base_ev + self.calibrator.get_threshold_offset(self._active_camera_name)))
        self.exit_rule.prune(now)

        boxes = res.boxes
        keypoints_obj = res.keypoints
        kp_xy = keypoints_obj.xy.cpu().numpy() if keypoints_obj is not None and keypoints_obj.xy is not None else None
        kp_conf = keypoints_obj.conf.cpu().numpy() if keypoints_obj is not None and keypoints_obj.conf is not None else None
        xyxy_list = boxes.xyxy.cpu().numpy()
        confs_box = boxes.conf.cpu().numpy() if boxes.conf is not None else np.ones(len(xyxy_list), dtype=np.float32)

        # Upgrade #4: Update shopper-free clean shelf background once per frame (<0.25 ms)
        shelf_delta_grid: Optional[np.ndarray] = None
        sd_det = getattr(self, "shelf_delta", None)
        if sd_det is not None and self.config.vlm_check_enabled:
            all_work_boxes = [tuple(int(v) for v in b) for b in xyxy_list]
            shelf_delta_grid = sd_det.update_background(
                self._active_camera_name or self.config.camera_name,
                hi_frame,
                all_work_boxes,
                (fh, fw),
            )

        propagator_items: List[Dict[str, Any]] = []
        active_foot_bboxes: List[Tuple[int, int, int, int]] = []
        zone_people: List[Tuple[int, Tuple[int, int, int, int], Optional[np.ndarray], Optional[np.ndarray]]] = []
        focus_candidate: Optional[Tuple[int, Tuple[int, int, int, int], Optional[np.ndarray], Optional[np.ndarray], Optional[Tuple[int, int, int, int]], str]] = None
        multi_focus_items: List[Tuple[int, Tuple[int, int, int, int], str]] = []
        from multi_thief import FramePersonSnapshot, draw_multi_focus_hud
        frame_snapshots: List[FramePersonSnapshot] = []
        outside_min_sec = 0.35
        if self.config.sensitivity <= 0.55:
            outside_min_sec = 0.50
        elif self.config.sensitivity >= 0.75:
            outside_min_sec = 0.28

        # Prioritize active/high-risk/near-shelf shoppers so Full-Res Distant Pose Zoom budget always goes to them first
        def _person_priority(idx: int) -> float:
            tid_p = int(ids[idx])
            st_p = self.tracks.get(tid_p)
            score = 0.0
            if st_p is not None:
                score += float(st_p.signals.shop_ema) * 3.0
                score += min(1.5, float(st_p.behavior.body_speed))
                ir = st_p.intake
                intake_active = (
                    ir.source == "DISARDAN"
                    or ir.left.state in ("DISARDAN", "GIZLI")
                    or ir.right.state in ("DISARDAN", "GIZLI")
                )
                if st_p.item_state.has_item or intake_active:
                    score += 4.0
            if shelf_px is not None:
                bx1, by1, bx2, by2 = xyxy_list[idx]
                sx1, sy1, sx2, sy2 = shelf_px
                if not (bx2 < sx1 - 35 or bx1 > sx2 + 35 or by2 < sy1 - 35 or by1 > sy2 + 35):
                    score += 2.0
            return score

        person_order = sorted(range(len(xyxy_list)), key=_person_priority, reverse=True)
        on_screen = {int(t) for t in ids}
        cam_co_key = self._active_camera_name or self.config.camera_name
        if hasattr(self, "_frame_co_present"):
            self._frame_co_present[cam_co_key] = set(on_screen)
        for i in person_order:  # whoever got a new number from the tracker takes over what was known about them
            self._get_or_restore_track(int(ids[i]), frame, tuple(int(v) for v in xyxy_list[i]), now, on_screen)
        self._watch_hands(now, frame, ids, xyxy_list, kp_xy, kp_conf)
        for i in person_order:
            box = xyxy_list[i]
            tid = int(ids[i])
            x1, y1, x2, y2 = [int(v) for v in box]
            bbox = (x1, y1, x2, y2)
            state = self._get_or_restore_track(tid, frame, bbox, now, on_screen)
            state.last_seen = now
            state.last_bbox = bbox
            state.path.append((now, (x1 / fw, y1 / fh, x2 / fw, y2 / fh)))
            day_k = time.strftime("%Y-%m-%d")
            if day_k != self._visitors_day_key:
                self._visitors_day_key = day_k
                self._seen_visitors_today.clear()
            self._seen_visitors_today.add((self._active_camera_name or self.config.camera_name, tid))

            # 1) User-drawn exclusion zone veto (personel / kor duvar -> CPU tasarrufu)
            if self.zone_manager.classify_person(self._active_camera_name, fw, fh, bbox) == "excluded":
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (200, 160, 70), 1)
                propagator_items.append({"track_id": tid, "bbox": bbox, "label": f"ID:{tid} | Maskeli", "color": (200, 160, 70), "confirmed": False})
                continue

            active_foot_bboxes.append(bbox)

            # 2) Chest-up webcam view: the crop models misfire on it, so only a hand going into a pocket or jacket counts.
            closeup = self._is_closeup_portrait(frame, bbox)
            closer_look = self._closer_look_ready()

            kps_f: Optional[np.ndarray] = None
            kcf_f: Optional[np.ndarray] = None
            if kp_xy is not None and i < len(kp_xy):
                raw_kps = kp_xy[i]
                kcf_f = kp_conf[i] if kp_conf is not None else np.ones(len(raw_kps), dtype=np.float32)
                kps_f = state.pose_filter.filter(raw_kps, kcf_f, now)

            hips_seen = bool(
                kcf_f is not None
                and (
                    (len(kcf_f) > KP_L_HIP and float(kcf_f[KP_L_HIP]) >= 0.35)
                    or (len(kcf_f) > KP_R_HIP and float(kcf_f[KP_R_HIP]) >= 0.35)
                )
            )
            chest_only = bool(closeup and not hips_seen)

            # 3) Somebody busy with a phone: motion cues are silent (`phone_ok`) and the slow video models rest, but the
            # hands are still followed. (Nothing at all was looked at before, so the next thing that person put into a
            # pocket within 4 seconds went unseen.)
            on_phone = now <= state.phone_suppress_until

            # Auto Full-Res Person-Zoom when person is small (<34% height) or wrists are weak
            use_pose_init = should_use_pose_rule(bbox, fw, fh, kps_f, kcf_f)
            max_wrist_cf = 0.0
            if kcf_f is not None and len(kcf_f) > KP_R_WRIST:
                max_wrist_cf = max(float(kcf_f[KP_L_WRIST]), float(kcf_f[KP_R_WRIST]))
            needs_distant_refine = (not use_pose_init) or (not closeup and (y2 - y1) < int(fh * 0.34) and max_wrist_cf < 0.45)
            if (
                needs_distant_refine
                and distant_refined_this_tick < (4 if self._profile_key == "pro" else 3)
                and self._profile_key != "eco"
                and (rw > fw or (y2 - y1) < int(fh * 0.34))
            ):
                rkps, rkcf = self._refine_distant_person_pose(hi_frame, (fh, fw), bbox)
                if rkps is not None and rkcf is not None:
                    kps_f = state.pose_filter.filter(rkps, rkcf, now)
                    kcf_f = rkcf
                    distant_refined_this_tick += 1

            # Refresh torso appearance histogram every 6 ticks for seamless occlusion/ID re-attachment
            state.heavy_tick += 1
            if state.heavy_tick % 6 == 0 or state.torso_hist is None:
                th = self._compute_torso_hist(frame, bbox)
                if th is not None:
                    state.torso_hist = th

            # Lightweight per-track behavioral kinematics (<0.1ms) + Skeleton Graph Temporal (<0.35ms)
            bf = state.behavior.update(now, frame, bbox, kps_f, kcf_f)
            skel_seq = state.behavior.build_skeleton_tensor()
            sg_res = self.skeleton_graph.analyze_sequence(skel_seq)
            skel_prob = float(sg_res["prob"])
            skel_hard_neg = bool(sg_res["phone_veto"] >= 0.62 or sg_res["return_veto"] >= 0.62)

            # High-res 112x112 person-tube ring buffer cropped directly from full-res raw_frame
            if self._profile_key != "eco" or self.config.vlm_check_enabled:
                ex1, ey1, ex2, ey2 = expand_box_2x(bbox, fw, fh)
                hx1, hy1 = max(0, int(ex1 * sx_hi)), max(0, int(ey1 * sy_hi))
                hx2, hy2 = min(rw, int(ex2 * sx_hi)), min(rh, int(ey2 * sy_hi))
                pcrop = hi_frame[hy1:hy2, hx1:hx2]
                if pcrop.size > 0:
                    if self._profile_key != "eco":
                        state.crop_tube.append(cv2.resize(pcrop, (112, 112), interpolation=cv2.INTER_AREA))
                    if self.config.vlm_check_enabled:
                        if now < state.last_vlm_sample_ts:
                            state.last_vlm_sample_ts = -1e9
                            state.vlm_tube.clear()
                        if (now - state.last_vlm_sample_ts) >= 0.38 or len(state.vlm_tube) == 0:
                            ph_v, pw_v = pcrop.shape[:2]
                            if max(ph_v, pw_v) > 512:
                                sc_v = 512.0 / float(max(ph_v, pw_v))
                                vcrop = cv2.resize(pcrop, (max(16, int(pw_v * sc_v)), max(16, int(ph_v * sc_v))), interpolation=cv2.INTER_AREA)
                            else:
                                vcrop = pcrop.copy()
                            # Compute relative hand/waist/pocket focus box inside pcrop for 2x 'EL/CEP ZOOM'
                            focus_rel: Optional[Tuple[float, float, float, float]] = None
                            cw_hi, ch_hi = float(max(1, hx2 - hx1)), float(max(1, hy2 - hy1))
                            pts_x: List[float] = []
                            pts_y: List[float] = []
                            if kps_f is not None and kcf_f is not None and len(kcf_f) > KP_R_HIP:
                                for kp_i in (KP_L_WRIST, KP_R_WRIST, KP_L_HIP, KP_R_HIP):
                                    if float(kcf_f[kp_i]) >= 0.25:
                                        px_r = (float(kps_f[kp_i][0]) * sx_hi - hx1) / cw_hi
                                        py_r = (float(kps_f[kp_i][1]) * sy_hi - hy1) / ch_hi
                                        if 0.0 <= px_r <= 1.0 and 0.0 <= py_r <= 1.0:
                                            pts_x.append(px_r)
                                            pts_y.append(py_r)
                            b_box = state.intake.candidate_bag_box
                            if b_box is not None:
                                pts_x.extend([(b_box[0] * sx_hi - hx1) / cw_hi, (b_box[2] * sx_hi - hx1) / cw_hi])
                                pts_y.extend([(b_box[1] * sy_hi - hy1) / ch_hi, (b_box[3] * sy_hi - hy1) / ch_hi])
                            if pts_x and pts_y:
                                pad_r = 0.16
                                fx1 = max(0.0, min(pts_x) - pad_r)
                                fy1 = max(0.24, min(pts_y) - pad_r)
                                fx2 = min(1.0, max(pts_x) + pad_r)
                                fy2 = min(1.0, max(pts_y) + pad_r)
                                if (fx2 - fx1) >= 0.18 and (fy2 - fy1) >= 0.18:
                                    focus_rel = (fx1, fy1, fx2, fy2)
                            # Upgrade #1 + #3: For distant shoppers (<28% height), attach wide KVKK-safe
                            # aisle/shelf context crop + Set-of-Mark wrist motion trajectory trails.
                            is_distant_vlm = ((y2 - y1) / float(max(1, fh))) < 0.28
                            if is_distant_vlm:
                                from distant_cctv import build_distant_context_crop

                                hi_pbox = (
                                    max(0, int(x1 * sx_hi)),
                                    max(0, int(y1 * sy_hi)),
                                    min(rw, int(x2 * sx_hi)),
                                    min(rh, int(y2 * sy_hi)),
                                )
                                ctx_crop = build_distant_context_crop(
                                    hi_frame,
                                    hi_pbox,
                                    blur_face=bool(getattr(self.config, "kvkk_blur_faces", True)),
                                    max_side=384,
                                )
                                tl = getattr(state, "vlm_hand_trail_l", None)
                                tr = getattr(state, "vlm_hand_trail_r", None)
                                if kps_f is not None and kcf_f is not None and len(kcf_f) > KP_R_WRIST:
                                    if tl is not None and float(kcf_f[KP_L_WRIST]) >= 0.24:
                                        lx_r = (float(kps_f[KP_L_WRIST][0]) * sx_hi - hx1) / cw_hi
                                        ly_r = (float(kps_f[KP_L_WRIST][1]) * sy_hi - hy1) / ch_hi
                                        if 0.0 <= lx_r <= 1.0 and 0.24 <= ly_r <= 1.0:
                                            tl.append((round(lx_r, 3), round(ly_r, 3)))
                                    if tr is not None and float(kcf_f[KP_R_WRIST]) >= 0.24:
                                        rx_r = (float(kps_f[KP_R_WRIST][0]) * sx_hi - hx1) / cw_hi
                                        ry_r = (float(kps_f[KP_R_WRIST][1]) * sy_hi - hy1) / ch_hi
                                        if 0.0 <= rx_r <= 1.0 and 0.24 <= ry_r <= 1.0:
                                            tr.append((round(rx_r, 3), round(ry_r, 3)))
                                trail_snap: Optional[Dict[str, List[Tuple[float, float]]]] = None
                                l_pts = list(tl)[-6:] if tl is not None else []
                                r_pts = list(tr)[-6:] if tr is not None else []
                                if len(l_pts) >= 2 or len(r_pts) >= 2:
                                    trail_snap = {"L": l_pts, "R": r_pts}
                                state.vlm_tube.append((float(now), vcrop, focus_rel, ctx_crop, trail_snap))
                            else:
                                state.vlm_tube.append((float(now), vcrop, focus_rel))
                            state.last_vlm_sample_ts = now

            use_pose = should_use_pose_rule(bbox, fw, fh, kps_f, kcf_f)
            has_usable_wrists = bool(
                kps_f is not None
                and kcf_f is not None
                and len(kcf_f) > KP_R_WRIST
                and (float(kcf_f[KP_L_WRIST]) >= 0.25 or float(kcf_f[KP_R_WRIST]) >= 0.25)
            )
            is_alert = False
            disp_lbl = "Normal"
            det_conf = float(confs_box[i]) if i < len(confs_box) else 0.85
            wait_sec = max(20.0, float(self.config.cooldown_seconds))
            cooldown_ok = state.acts.ready(now, state.last_alert_time, wait_sec) or state.episode.can_fire_next(now)
            # Reported a moment ago: what comes out of the pocket now is what went in, not the person's own item
            reported_lately = 0.0 <= now - state.acts.last <= OWN_ITEM_DISTRUST_SEC
            alert_feats: Dict[str, float] = {
                "raw_conf": det_conf,
                "t_shop": float(state.last_temporal_prob),
                "t_place": float(max(list(state.temp_place_hist)[-2:])) if state.temp_place_hist else 0.0,
                "mm_prob": float(state.last_multimodal_prob),
                "skel_prob": skel_prob,
                "pocket_dwell": float(bf.get("pocket_dwell_max", 0.0)),
                "body_speed": float(bf.get("body_speed", 0.0)),
                "yolo_shop": float(state.signals.shop_ema),
            }

            pose_hi = None if kps_f is None or kcf_f is None else (np.asarray(kps_f, dtype=np.float32)[:, :2] * (sx_hi, sy_hi), kcf_f)
            pcx, pcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            in_cashier_roi = any(
                len(cp) >= 3 and cv2.pointPolygonTest(cp, (float(pcx), float(pcy)), False) >= 0
                for cp in cashier_polys
            )
            near_shelf_roi = True  # drawn shelves rank people (alert_decision.zone_ok), they do not mute the others
            if shelf_polys:
                near_shelf_roi = False
                pad_x, pad_y = int(0.28 * max(1, x2 - x1)), int(0.28 * max(1, y2 - y1))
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

            # --- Phase 1: Pose intake rule (runs whenever crisp pose OR usable wrists) ---
            rule_alert = False
            bag_direct_alert = False
            out: Dict[str, Any] = {"state": "BOS", "display_label": "Normal", "alert": False, "needs_bag_check": False, "needs_item_check": False}
            if use_pose or has_usable_wrists:
                out = state.intake.update(
                    now=now,
                    kps=kps_f,
                    confs=kcf_f,
                    bbox=bbox,
                    shelf_polys=shelf_polys,
                    cashier_polys=cashier_polys,
                    cooldown_sec=0.0 if reported_lately and cooldown_ok else wait_sec,
                    outside_min_sec=outside_min_sec,
                )
                if reported_lately:
                    state.intake.mark_external_source("L", now)
                    state.intake.mark_external_source("R", now)
                # Suppress ONLY on explicit own_returned (NOT merely transient KENDINDEN before fridge/shelf reach!)
                if out.get("own_returned") and not reported_lately:
                    state.own_return_suppress_until = max(state.own_return_suppress_until, now + 1.5)

                # Wire fridge / shelf grab promotion when hand began near waist/body before reaching out
                if out.get("needs_item_check"):
                    ic = out.get("item_crop_center")
                    hi_ic = (int(ic[0] * sx_hi), int(ic[1] * sy_hi)) if ic is not None else None
                    hi_bb = (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi))
                    cand_it = self._run_candidate_crop_check(hi_frame, hi_ic, hi_bb, pose_hi)
                    if cand_it["phone"]:
                        state.intake.suppress_phone(now, duration=4.0)
                        state.phone_suppress_until = now + 4.0
                        out["alert"] = False
                        out["display_label"] = "Normal"
                    elif cand_it["item_found"] or cand_it["bag_box"] is not None:
                        state.intake.mark_external_source(str(out.get("active_item_side") or "R"), now)
                        if cand_it["bag_box"] is not None:
                            bx1, by1, bx2, by2 = cand_it["bag_box"]
                            state.intake.set_episode_bag_box(
                                (
                                    int(round(bx1 / max(1e-6, sx_hi))),
                                    int(round(by1 / max(1e-6, sy_hi))),
                                    int(round(bx2 / max(1e-6, sx_hi))),
                                    int(round(by2 / max(1e-6, sy_hi))),
                                ),
                                kps_f,
                                kcf_f,
                                bbox,
                                active_side=str(out.get("active_item_side") or "R"),
                            )
                        out["state"] = "DISARDAN"
                        out["display_label"] = "Elinde"

                if out["needs_bag_check"] and now > state.phone_suppress_until:
                    state.intake.candidate_checked = True
                    state.intake.candidate_check_attempts += 1
                    state.intake.last_candidate_check_ts = now
                    bc = out["bag_crop_center"]
                    hi_bc = (int(bc[0] * sx_hi), int(bc[1] * sy_hi)) if bc is not None else None
                    hi_bb = (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi))
                    cand = self._run_candidate_crop_check(hi_frame, hi_bc, hi_bb, pose_hi)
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
                elif out.get("needs_bag_probe") and state.intake.candidate_bag_box is None and now > state.phone_suppress_until and (now - state.intake.last_candidate_check_ts) >= 0.70:
                    state.intake.last_candidate_check_ts = now
                    pb = out.get("bag_probe_wrist_xy")
                    hi_pb = (int(pb[0] * sx_hi), int(pb[1] * sy_hi)) if pb is not None else None
                    hi_bb = (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi))
                    cand_p = self._run_candidate_crop_check(hi_frame, hi_pb, hi_bb, pose_hi)
                    if cand_p["phone"]:
                        state.intake.suppress_phone(now, duration=4.0)
                        state.phone_suppress_until = now + 4.0
                    elif cand_p["bag_box"] is not None:
                        bx1, by1, bx2, by2 = cand_p["bag_box"]
                        mapped_bag = (
                            int(round(bx1 / max(1e-6, sx_hi))),
                            int(round(by1 / max(1e-6, sy_hi))),
                            int(round(bx2 / max(1e-6, sx_hi))),
                            int(round(by2 / max(1e-6, sy_hi))),
                        )
                        probe_side = str(out.get("bag_probe_side") or "")
                        state.intake.set_episode_bag_box(mapped_bag, kps_f, kcf_f, bbox, active_side=probe_side)
                        if probe_side:
                            state.intake.mark_direct_bag_probe(probe_side)

                rule_alert = bool(out["alert"]) and cooldown_ok
                disp_lbl = str(out.get("display_label") or "Normal")
                pose_c = float(bf.get("hand_pocket_closeness", 0.0))
                state.pose_conceal_hist.append(1.0 if rule_alert else (0.55 if disp_lbl == "Elinde" else pose_c * 0.6))

            # Insertion moment: silent while the hand (or the item in it) is only near the pocket, due once it is inside
            bag_r = state.intake.candidate_bag_box
            arrived = state.insertion.update(
                now, kps_f, kcf_f, bbox,
                own_left=not reported_lately and (state.intake.left.state == "KENDINDEN" or state.intake.left.just_returned_own),
                own_right=not reported_lately and (state.intake.right.state == "KENDINDEN" or state.intake.right.just_returned_own),
                bag=None if bag_r is None else tuple(float(v) for v in bag_r),
                cashier_polys=cashier_polys,
            )
            state.insertion.watch_item(hi_frame, sx_hi, sy_hi)
            inserted_now = False
            if state.insertion.check_xy is not None:
                hx, hy = state.insertion.check_xy
                seen_item = self._run_candidate_crop_check(
                    hi_frame, (int(hx * sx_hi), int(hy * sy_hi)),
                    (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi)),
                )
                inserted_now = state.insertion.note_item(
                    bool(seen_item["item_found"]), now, hi_frame, seen_item["item_box"],
                    float(seen_item.get("item_conf", 0.0)), (sx_hi, sy_hi),
                ) and arrived
                if inserted_now and self._async_temporal:
                    self._alarm_wait_until = time.time() + INSERT_WAIT_SEC
                    self._pace_video_models()

            # --- Phase 2: Continuous 2x Shoplifting Scan & Direct Bag Detection (ALL active tracks!) ---
            s_score = float(state.yolo_shop_hist[-1]) if state.yolo_shop_hist else 0.0
            n_score = float(state.yolo_norm_hist[-1]) if state.yolo_norm_hist else 0.0
            prev_s_peak = max(state.yolo_shop_hist) if state.yolo_shop_hist else 0.0
            active_cand = (
                state.shop_crop.streak > 0
                or disp_lbl == "Elinde"
                or s_score >= 0.28
                or state.signals.shop_ema >= 0.22
                or float(bf.get("hand_pocket_closeness", 0.0)) >= 0.40
                or state.intake.candidate_bag_box is not None
                or skel_prob >= 0.45
            )
            run_shop_now = False
            if closer_look and not in_cashier_roi and not chest_only:
                run_shop_now = (
                    active_cand
                    or (state.heavy_tick % 2 == 1)
                    or len(state.yolo_shop_hist) < 2
                )
                if run_shop_now:
                    hi_bbox = (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi))
                    s_score, n_score, _ = self._run_shop_crop_check(hi_frame, hi_bbox)
                    state.yolo_shop_hist.append(float(s_score))
                    state.yolo_norm_hist.append(float(n_score))
                    state.signals.shop_ema = 0.62 * state.signals.shop_ema + 0.38 * float(s_score)
                    # Clear own-return transient suppression if live visual shoplifting is strong
                    if s_score >= 0.52 and n_score < 0.22:
                        state.own_return_suppress_until = -1e9
                    # If trapped in KENDINDEN while shoplifting crop fires strongly on fridge/shelf, promote!
                    if out.get("state") == "KENDINDEN" and s_score >= 0.45 and n_score < 0.25:
                        state.intake.mark_external_source("R", now)
                        out["state"] = "DISARDAN"
                        disp_lbl = "Elinde"

            # Direct Bag Detection & Wrist-in-Bag Check (catches direct bag insertions even without slow shelf arc)
            if (
                now > state.phone_suppress_until
                and not in_cashier_roi
                and not chest_only
                and state.intake.candidate_bag_box is None
                and (s_score >= 0.34 or state.signals.shop_ema >= 0.26 or skel_prob >= 0.48)
                and (now - state.intake.last_candidate_check_ts) >= 0.90
            ):
                state.intake.last_candidate_check_ts = now
                w_cand = None
                if kps_f is not None and kcf_f is not None and len(kcf_f) > KP_R_WRIST:
                    for wi in (KP_R_WRIST, KP_L_WRIST):
                        if float(kcf_f[wi]) >= 0.22:
                            w_cand = (int(kps_f[wi][0]), int(kps_f[wi][1]))
                            break
                if w_cand is None:
                    w_cand = (int(pcx), int(y1 + 0.55 * max(1, y2 - y1)))
                cand_bag = self._run_candidate_crop_check(
                    hi_frame,
                    (int(w_cand[0] * sx_hi), int(w_cand[1] * sy_hi)),
                    (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi)),
                    pose_hi,
                )
                if cand_bag["phone"]:
                    state.intake.suppress_phone(now, duration=4.0)
                    state.phone_suppress_until = now + 4.0
                    rule_alert = False
                    disp_lbl = "Normal"
                elif cand_bag["bag_box"] is not None:
                    bx1, by1, bx2, by2 = cand_bag["bag_box"]
                    state.intake.set_episode_bag_box(
                        (
                            int(round(bx1 / max(1e-6, sx_hi))),
                            int(round(by1 / max(1e-6, sy_hi))),
                            int(round(bx2 / max(1e-6, sx_hi))),
                            int(round(by2 / max(1e-6, sy_hi))),
                        ),
                        kps_f,
                        kcf_f,
                        bbox,
                    )

            bag_box_now = state.intake.candidate_bag_box
            bag_now = False
            if (
                bag_box_now is not None
                and kps_f is not None
                and kcf_f is not None
                and len(kcf_f) > KP_R_WRIST
                and not in_cashier_roi
            ):
                bx1, by1, bx2, by2 = bag_box_now
                pad_b = max(10, int(0.14 * max(1, x2 - x1)))
                wrist_in_bag = False
                for wi in (KP_L_WRIST, KP_R_WRIST):
                    if float(kcf_f[wi]) >= 0.22:
                        wx_b, wy_b = float(kps_f[wi][0]), float(kps_f[wi][1])
                        if (bx1 - pad_b) <= wx_b <= (bx2 + pad_b) and (by1 - pad_b) <= wy_b <= (by2 + pad_b):
                            wrist_in_bag = True
                            break
                if wrist_in_bag and (s_score >= 0.34 or state.signals.shop_ema >= 0.26 or skel_prob >= 0.42 or out.get("state") == "DISARDAN"):
                    state.conceal_window.append(1)
                    bag_now = sum(state.conceal_window) >= 2
                    bag_direct_alert = bag_now and cooldown_ok
                else:
                    state.conceal_window.append(0)

            alert_feats["yolo_shop"] = float(s_score)
            s_peak = max(state.yolo_shop_hist) if state.yolo_shop_hist else s_score

            # --- Phase 3: Non-blocking Background R(2+1)D-18 + Multimodal Verification ---
            mm_p: Optional[float] = state.last_multimodal_prob if state.last_multimodal_prob > 0.0 else None
            t_shop = float(state.last_temporal_prob)
            t_place = float(max(list(state.temp_place_hist)[-2:])) if state.temp_place_hist else 0.0
            mm_thr = 0.63 + self.calibrator.get_threshold_offset(self._active_camera_name)
            veto_placing = False

            # Shelf -> (no till) -> exit trajectory. The person's feet point decides the zone.
            foot_pt = (float(pcx), float(y1 + 0.92 * max(1, y2 - y1)))
            in_exit_roi = any(len(ep) >= 3 and cv2.pointPolygonTest(ep, foot_pt, False) >= 0 for ep in exit_polys)
            exit_fire = self.exit_rule.update(
                self._active_camera_name,
                tid,
                now,
                at_shelf=bool(shelf_polys) and near_shelf_roi,
                in_cashier=in_cashier_roi,
                in_exit=in_exit_roi,
                evidence=max(float(state.last_temporal_prob), 0.9 * float(s_peak)),
            )
            # The temporal video model generalises best to unseen cameras, but the first-stage cues that
            # normally wake it are weak there; so anyone engaging a drawn shelf OR lingering in an aisle
            # without drawn zones gets a low-rate background check (0 ms live stall, skipped on eco).
            shelf_dwell_trigger = bool(shelf_polys) and self.exit_rule.wants_temporal(self._active_camera_name, tid, now)
            aisle_linger_trigger = (
                not in_cashier_roi
                and len(state.crop_tube) >= 8
                and (state.last_temporal_ts <= 0.0 or (now - state.last_temporal_ts) >= 1.4)
                and (skel_prob >= 0.40 or float(bf.get("body_speed", 0.0)) < 0.55)
            )
            need_mm = (
                self._profile_key != "eco"
                and not on_phone
                and len(state.crop_tube) >= 6
                # Pure chest/face-only desk shot without hips: only an insertion can alert there, so leave CPU alone.
                and (not chest_only or state.insertion.active(now))
                and (
                    rule_alert or bag_direct_alert or state.shop_crop.streak >= 1 or s_score >= 0.34
                    or skel_prob >= 0.52 or disp_lbl == "Elinde" or shelf_dwell_trigger
                    or aisle_linger_trigger or state.pending_alert is not None or state.insertion.active(now)
                )
            )
            if need_mm:
                ver = self._submit_temporal_async(state, bf, now, s_score=s_score, n_score=n_score, force=(state.last_temporal_ts <= 0.0 or inserted_now))
                mm_p = ver["mm_prob"]
                mm_thr = float(ver["mm_thr"])
                t_shop = float(ver["t_shop"])
                t_place = float(ver["t_place"])
                veto_placing = bool(ver["veto_placing"])
                alert_feats.update({"t_shop": t_shop, "t_place": t_place, "mm_prob": float(mm_p or 0.0)})

            # With two temporal models only their mean counts as sustained evidence, not the first main-model score.
            dual = bool(getattr(self.temporal_verifier, "has_second", False))
            t_mean, t_checks = state.sustained.update(
                float(now), float(t_shop) if not dual or state.second_temporal_prob is not None else 0.0
            )
            # Staff verdicts on similar movements: less evidence for one like a confirmed theft here, more for one like a
            # false alert in `_raise_alert`, where the act itself is compared and not what came before it.
            learned = min(0.0, self.calibrator.memory.shift(self._active_camera_name, state.last_emb_512))
            t_mean = max(0.0, t_mean - learned) if t_checks else t_mean
            dec_in = DecisionInputs(
                now=float(now), s_score=float(s_score) - learned, n_score=float(n_score), s_peak=float(s_peak) - learned,
                shop_ema=float(state.signals.shop_ema) - learned, hist_len=len(state.yolo_shop_hist),
                t_shop=float(t_shop) - learned if t_shop > 0.0 else 0.0, t_place=float(t_place),
                mm_p=None if mm_p is None else float(mm_p) - learned, learned=learned,
                mm_thr=float(mm_thr), veto_placing=bool(veto_placing), rule_alert=bool(rule_alert),
                bag_alert=bool(bag_direct_alert), skel_prob=float(skel_prob), skel_hard_neg=bool(skel_hard_neg),
                run_shop_now=bool(run_shop_now), cooldown_ok=bool(cooldown_ok),
                phone_ok=bool(now > state.phone_suppress_until), own_ok=bool(now > state.own_return_suppress_until),
                in_cashier=bool(in_cashier_roi), near_shelf=bool(near_shelf_roi),
                sensitivity=float(self.config.sensitivity), conf_t=self._temporal_confirm_threshold(),
                t_mean=t_mean, t_checks=t_checks, t_dual=dual, height_frac=(y2 - y1) / float(max(1, fh)),
                inserted=state.insertion.active(now), item_gone=state.insertion.item_gone,
                alarm_ok=state.insertion.known < 2, note_ok=state.insertion.known < 1,
                arrived=bool(inserted_now and state.insertion.event_sure), bag_now=bool(bag_now),
                hand_there=state.insertion.hand_there(),
                only_approach=state.insertion.hands_free(now), closeup=bool(closeup),
                hips_seen=hips_seen,
                covered=covered_share(box, (b for j, b in enumerate(xyxy_list) if j != i)),
            )
            if hands_matter(dec_in):
                dec_in.empty_hands = self.hand_watch.empty(self._active_camera_name, tid, now)
            eff_mm_thr = effective_mm_threshold(mm_thr)
            state.acts.update(dec_in)
            _, ep_ema_thr = visual_thresholds(self.config.sensitivity)
            ep_hand_inside = bool(
                dec_in.inserted
                or dec_in.bag_now
                or out.get("state") == "GIZLI"
                or state.intake.left.state == "GIZLI"
                or state.intake.right.state == "GIZLI"
            )
            ep_shelf_reach = bool(
                out.get("state") == "DISARDAN"
                or (near_shelf_roi and float(getattr(state.intake, "outside_duration", 0.0)) >= 0.25)
            )
            if state.episode.update(
                now,
                hand_inside=ep_hand_inside,
                active_cue=bool(dec_in.bag_now or state.signals.shop_ema >= ep_ema_thr),
                shelf_reach=ep_shelf_reach,
            ):
                # Hands cleanly exited pocket/bag and settled -> re-arm repeat shelf sweep & departure checks
                self.shelf_sweep.reset_track(self._active_camera_name or self.config.camera_name, tid)
                state.departure_vlm_checked = False
                state.pinned_shelf_vlm_frame = None
            alert_trigger = select_trigger(dec_in, state.shop_crop)
            first_trigger = alert_trigger
            if alert_trigger == "pose_rule":
                det_conf = max(0.76, self.calibrator.adjust_score(float(max(det_conf, float(mm_p or 0.0), s_score, skel_prob)), alert_feats))
            elif alert_trigger == "bag_rule":
                det_conf = max(0.78, self.calibrator.adjust_score(float(max(s_score, state.signals.shop_ema, float(mm_p or 0.0), skel_prob)), alert_feats))
            elif alert_trigger in ("visual_hit", "visual_sustained"):
                det_conf = max(0.70, self.calibrator.adjust_score(float(max(s_score, s_peak, state.signals.shop_ema, float(mm_p or 0.0))), alert_feats))
            elif alert_trigger == "multimodal":
                det_conf = self.calibrator.adjust_score(float(mm_p or 0.72), alert_feats)
            is_alert = bool(alert_trigger)
            if is_alert:
                disp_lbl = ALERT_MESSAGE

            alert_reason = ALERT_MESSAGE
            if not is_alert and exit_fire is not None and cooldown_ok and now > state.phone_suppress_until:
                det_conf = max(0.70, self.calibrator.adjust_score(float(exit_fire["evidence"]), alert_feats))
                alert_feats.update({"exit_evidence": float(exit_fire["evidence"]), "exit_shelf_dwell": float(exit_fire["shelf_dwell_sec"])})
                is_alert = True
                disp_lbl = ALERT_MESSAGE
                alert_reason = EXIT_ALERT_MESSAGE
                alert_trigger = "exit_without_checkout"

            # Temporal confirmation (tuned with eval_false_alarms.py + tune_alert_rules.py: with the
            # head-finetuned temporal model, 60 normal / 60 theft clips: normal alerts 72% -> 13%,
            # theft 100% -> 90%). See alert_decision.temporal_confirm.
            confirm = temporal_confirm(
                dec_in, alert_trigger if is_alert else "", float(det_conf), state.pending_alert,
                adjust_score=lambda x, feats=alert_feats: self.calibrator.adjust_score(x, feats),
            )
            if is_alert and not confirm.trigger:
                disp_lbl = "Elinde"
            elif confirm.trigger and not is_alert:
                disp_lbl = ALERT_MESSAGE
            is_alert = bool(confirm.trigger)
            unconfirmed = first_trigger if not confirm.trigger else ""
            alert_trigger = confirm.trigger
            det_conf = confirm.conf
            state.pending_alert = confirm.pending
            told_before = state.persistent.last_fired
            lasting = state.persistent.update(dec_in, unconfirmed, state.acts.again(now)) if not is_alert else ""
            doubt = not is_alert and state.persistent.doubt and not chest_only and not state.last_look
            if lasting:
                is_alert = True
                alert_trigger = lasting
                det_conf = max(0.60, min(0.75, self.calibrator.adjust_score(max(float(s_peak), float(mm_p or 0.0)), alert_feats)))
                disp_lbl = ALERT_MESSAGE
            if chest_only:
                is_alert, alert_trigger, lasting, state.pending_alert = False, "", "", None
            moment = insertion_suspected(dec_in)
            if insertion_confirmed(dec_in):
                moment = True
                is_alert, alert_trigger, lasting = True, INSERT_TRIGGER, ""
                det_conf = max(0.75, self.calibrator.adjust_score(max(float(t_shop), float(mm_p or 0.0), det_conf if not closeup else 0.0), alert_feats))
                disp_lbl = ALERT_MESSAGE
            elif not is_alert and moment:
                is_alert, alert_trigger, lasting = True, INSERT_LEAN_TRIGGER, INSERT_LEAN_TRIGGER  # `Held.weak`
                det_conf = max(0.60, min(0.75, self.calibrator.adjust_score(
                    max(float(t_shop), float(mm_p or 0.0), float(s_peak) if inserted_now else 0.0), alert_feats)))
                disp_lbl = ALERT_MESSAGE  # the event stays open: if the second model agrees a moment later the phone still rings
            # Evidence may keep growing after a panel alert; its cooldown must not hold back the phone alarm.
            elif held_back(dec_in, alert_trigger):
                is_alert, alert_trigger, lasting = False, "", ""
                disp_lbl = "Elinde"
            elif not chest_only and not dec_in.only_approach and phone_escalation(
                dec_in, state.last_alarm_time, episode_ready=state.episode.is_consecutive_episode(now)
            ):
                if not is_alert:
                    is_alert = True
                    alert_trigger = SUSTAINED_TRIGGER
                    det_conf = max(0.70, self.calibrator.adjust_score(float(t_mean), alert_feats))
                    disp_lbl = ALERT_MESSAGE

            held: Optional[Held] = None
            doubt = doubt and not is_alert and self.clip_checks.spare(time.time())
            if doubt:
                alert_trigger = lasting = DOUBT_TRIGGER
                det_conf = max(0.60, min(0.75, self.calibrator.adjust_score(max(float(s_peak), float(mm_p or 0.0)), alert_feats)))
            now_seen = {  # of the alert, if there is one
                "frame": frame, "bbox": bbox, "kps": kps_f, "confs": kcf_f, "bag_box": state.intake.candidate_bag_box,
                "at": time.time(), "tube": list(state.crop_tube),
                "vlm_tube": list(state.vlm_tube) if len(state.vlm_tube) >= 3 else list(state.crop_tube),
                "spare": state.last_emb_512,
            }
            if is_alert or doubt:
                alert_feats.update({
                    "raw_conf": det_conf, "trigger": alert_trigger,
                    "t_shop": float(t_shop), "t_place": float(t_place), "s_peak": float(s_peak),
                    "shop_ema": float(state.signals.shop_ema), "skel_prob": float(skel_prob),
                    "pose_rule": float(bool(rule_alert)), "bag_rule": float(bool(bag_direct_alert)),
                    "in_exit": float(bool(in_exit_roi)), "t_mean": float(t_mean), "t_checks": float(t_checks),
                    "t_dual": float(dual),
                })
                held = Held(float(now), alert_trigger, lasting, dec_in, moment, {
                    **now_seen, "confidence": det_conf, "reason": alert_reason, "track_id": tid, "calib_features": alert_feats,
                    "camera_name": self._active_camera_name or self.config.camera_name, "camera": self.camera,
                    "co_present_tids": sorted(t for t in on_screen if t != tid),
                })
            if doubt:
                self._wonder(state, held)
                held, alert_trigger, lasting = None, "", ""
            if state.last_look.open is not None:  # goes out when the item disappears, with the picture of that moment
                state.last_look.open.alert.update(self._keep_picture(now_seen), before=None)
            sure = alert_trigger == "exit_without_checkout" or sustained_evidence(t_mean, t_checks, dec_in.conf_t, dual)
            if held is not None and self.hand_states.works and not sure:
                state.persistent.last_fired = told_before
                self._hold_alert(state, held)
                is_alert, held, disp_lbl = False, None, "Elinde"
            elif state.pending_alert is not None or dec_in.inserted or state.shop_crop.streak >= 1:
                self.hand_states.ask_ahead(state.hands, now)

            if self._signal_trace is not None:
                # Offline rule tuning (night_trainer/replay_alert_rules.py): exact decision inputs.
                self._signal_trace.append({
                    **dec_in.as_trace(), "tid": int(tid), "first_trigger": first_trigger, "trigger": alert_trigger,
                })

            if not is_alert:
                if now < state.own_shown_until:
                    disp_lbl = "Kendi esyasi"
                elif disp_lbl == "Normal" and (state.shop_crop.streak >= 1 or s_score >= 0.35 or (mm_p is not None and mm_p >= eff_mm_thr - 0.14)):
                    disp_lbl = "Elinde"
                elif now <= state.own_return_suppress_until and out.get("own_returned"):
                    disp_lbl = "Kendi esyasi"

            # Record true continuous suspicion telemetry (matches live HUD & Admin Video Lab identically)
            state.last_person_score = float(min(0.99, max(
                float(det_conf) if is_alert else 0.0,
                float(s_score),
                float(state.signals.shop_ema),
                float(mm_p or 0.0),
                float(t_shop),
                float(skel_prob) * 0.85,
            )))
            state.suspicion_score = max(state.suspicion_score * 0.7, state.last_person_score)

            # 4) Lightweight O(1) Fall / Faint Detection (aspect ratio + head drop + stillness)
            is_fall_alert = False
            is_fallen = False
            if self.config.fall_detection_enabled:
                if self._fall_trace is not None:
                    # Offline fall-rule tuning (night_trainer/replay_fall_rules.py): exact FallDetector inputs.
                    self._fall_trace.append({
                        "tid": int(tid), "now": round(float(now), 3), "bbox": [int(v) for v in bbox], "fs": [int(fh), int(fw)],
                        "kps": None if kps_f is None else np.round(np.asarray(kps_f, dtype=np.float32), 1).tolist(),
                        "kcf": None if kcf_f is None else np.round(np.asarray(kcf_f, dtype=np.float32), 3).tolist(),
                    })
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

            # Holding something, or bringing it near a pocket, is not worth a colour change: only an alert is.
            show_alert = is_alert or now < state.alert_shown_until
            detailed = self.config.overlay_style == "detayli"
            overlay_state = "alert" if (show_alert or is_fallen) else ("suspicious" if disp_lbl == "Elinde" and detailed else "normal")
            overlay_status = "DUSME / BAYILMA!" if is_fallen else (ALERT_MESSAGE if show_alert else disp_lbl)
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
            zone_people.append((tid, bbox, kps_f, kcf_f))
            propagator_items.append(
                {
                    "track_id": tid,
                    "bbox": bbox,
                    "label": label,
                    "color": color,
                    "confirmed": is_alert or is_fallen,
                    "overlay": {
                        "activity": disp_lbl,
                        "status": overlay_status,
                        "state": overlay_state,
                        "kps": None if kps_f is None else np.asarray(kps_f, dtype=np.float32).copy(),
                        "kcf": None if kcf_f is None else np.asarray(kcf_f, dtype=np.float32).copy(),
                        "pocket": state.intake.candidate_bag_box,
                    },
                }
            )

            # Oxania Focus Circle & Auto-Crop Zoom priority selection (+ Multi-Focus list for simultaneous thieves)
            if self.config.focus_zoom_enabled:
                if is_fall_alert:
                    self._focus_until[tid] = now + 5.0
                if is_alert or is_fall_alert or now < self._focus_until.get(tid, 0.0):
                    tag_m = "ACIL ODAK" if is_fallen else "ODAK"
                    focus_candidate = (tid, bbox, kps_f, kcf_f, state.intake.candidate_bag_box, tag_m)
                    multi_focus_items.append((tid, bbox, tag_m))
                elif disp_lbl == "Elinde":
                    if focus_candidate is None:
                        focus_candidate = (tid, bbox, kps_f, kcf_f, state.intake.candidate_bag_box, "TAKIP")
                    multi_focus_items.append((tid, bbox, "TAKIP"))

            # --- Upgrade #4: "Shelf Reach -> Hand to Waist/Pocket/Bag" physical chain tracker ---
            if now < state.shelf_reach_ts:
                state.shelf_reach_ts = -1e9
            wrist_in_shelf = False
            wrist_at_waist = False
            bw_p, bh_p = float(max(1, x2 - x1)), float(max(1, y2 - y1))
            if kps_f is not None and kcf_f is not None and len(kcf_f) > KP_R_WRIST:
                for w_idx in (KP_L_WRIST, KP_R_WRIST):
                    if float(kcf_f[w_idx]) >= 0.30:
                        wx_p, wy_p = float(kps_f[w_idx][0]), float(kps_f[w_idx][1])
                        if shelf_polys and any(len(sp) >= 3 and cv2.pointPolygonTest(sp, (wx_p, wy_p), False) >= 0 for sp in shelf_polys):
                            wrist_in_shelf = True
                        if (x1 + 0.08 * bw_p) <= wx_p <= (x2 - 0.08 * bw_p) and (y1 + 0.30 * bh_p) <= wy_p <= (y1 + 0.86 * bh_p):
                            wrist_at_waist = True
            if (
                not in_cashier_roi
                and not on_phone
                and dec_in.own_ok
                and (
                    out.get("state") == "DISARDAN"
                    or wrist_in_shelf
                    or (near_shelf_roi and float(getattr(state.intake, "outside_duration", 0.0)) >= 0.30)
                )
            ):
                state.shelf_reach_ts = now
            hand_to_waist_or_bag = bool(
                dec_in.inserted
                or dec_in.hand_there
                or dec_in.bag_now
                or wrist_at_waist
                or out.get("state") == "GIZLI"
            )
            shelf_reach_conceal = bool(
                (0.20 <= (now - state.shelf_reach_ts) <= 5.0)
                and hand_to_waist_or_bag
                and not in_cashier_roi
                and not on_phone
                and dec_in.own_ok
                and not chest_only
            )

            cam_active_name = self._active_camera_name or self.config.camera_name
            # --- Upgrade #2: Overhead / Distant Ceiling CCTV Behavioral VLM Trigger ---
            # Detects top-down shelf dwell + internal torso tuck motion + departure when wrists are occluded.
            # NEVER fires a raw local alarm; only nominates a silent Cloud VLM check (`overhead_conceal`).
            is_distant_person = ((y2 - y1) / float(max(1, fh))) < 0.28
            overhead_triggered = False
            overhead_score = 0.0
            ov_mon = getattr(self, "overhead_monitor", None)
            if ov_mon is not None and self.config.vlm_check_enabled and not chest_only:
                hi_pbox_ov = (
                    max(0, int(x1 * sx_hi)),
                    max(0, int(y1 * sy_hi)),
                    min(rw, int(x2 * sx_hi)),
                    min(rh, int(y2 * sy_hi)),
                )
                ov_cue = ov_mon.update(
                    cam_active_name,
                    tid,
                    now,
                    hi_frame,
                    hi_pbox_ov,
                    bbox,
                    (fh, fw),
                    kps_f,
                    kcf_f,
                    near_shelf=bool(near_shelf_roi),
                    in_cashier=bool(in_cashier_roi),
                    on_phone=bool(on_phone),
                )
                if ov_cue.triggered:
                    overhead_triggered = True
                    overhead_score = float(ov_cue.score)
                    alert_feats["overhead_score"] = overhead_score
                    alert_feats["overhead_dwell"] = float(ov_cue.dwell_sec)
                    alert_feats["overhead_burst"] = float(ov_cue.torso_burst)

            # --- Upgrade #4: Shelf-Item Disappearance Detector ('Raf Eksilme Dedektoru') ---
            shelf_delta_triggered = False
            if sd_det is not None and shelf_delta_grid is not None and self.config.vlm_check_enabled and not chest_only:
                sd_hit, sd_frac = sd_det.check_shopper(
                    cam_active_name,
                    tid,
                    now,
                    shelf_delta_grid,
                    bbox,
                    (fh, fw),
                    in_cashier=bool(in_cashier_roi),
                )
                if sd_hit:
                    shelf_delta_triggered = True
                    alert_feats["shelf_delta_frac"] = float(sd_frac)

            # Mark shelf/aisle interaction so Departure Final VLM Check can catch delayed concealments
            if (
                not in_cashier_roi
                and not on_phone
                and (
                    out.get("state") == "DISARDAN"
                    or wrist_in_shelf
                    or near_shelf_roi
                    or overhead_triggered
                    or shelf_delta_triggered
                    or float(s_score) >= 0.36
                )
            ):
                state.had_shelf_interaction = True

            # Upgrade #2: End-of-Dwell / Departure Final VLM Rescue for distant shoppers
            departure_triggered = False
            if is_distant_person and self.config.vlm_check_enabled and not is_alert and not chest_only and not in_cashier_roi:
                from distant_cctv import should_trigger_departure_check

                if should_trigger_departure_check(
                    bbox=bbox,
                    frame_shape=(fh, fw),
                    now=now,
                    first_seen=float(state.first_seen),
                    last_vlm_rescue_ts=float(state.last_vlm_rescue_ts),
                    had_shelf_interaction=bool(getattr(state, "had_shelf_interaction", False)),
                    departure_vlm_checked=bool(getattr(state, "departure_vlm_checked", False)),
                    vlm_tube_len=len(state.vlm_tube),
                    shelf_reach_ts=float(state.shelf_reach_ts),
                    path=state.path,
                ):
                    departure_triggered = True
                    state.departure_vlm_checked = True

            # Pin the earliest shelf-grab frame (up to 14s) so Gemini always sees BEFORE (grab) + AFTER (conceal)
            if (
                self.config.vlm_check_enabled
                and len(state.vlm_tube) > 0
                and (out.get("state") == "DISARDAN" or wrist_in_shelf or near_shelf_roi)
                and not in_cashier_roi
            ):
                pinned = getattr(state, "pinned_shelf_vlm_frame", None)
                if pinned is None or not isinstance(pinned, tuple) or (now - float(pinned[0])) > 14.0:
                    state.pinned_shelf_vlm_frame = state.vlm_tube[-1]

            # --- Feature #4: Organized Bulk Shelf-Sweep Tracker (>= 3 rapid shelf->body/bag cycles in 8s) ---
            shelf_reach_now = bool(
                not in_cashier_roi
                and not on_phone
                and dec_in.own_ok
                and (
                    out.get("state") == "DISARDAN"
                    or wrist_in_shelf
                    or (near_shelf_roi and float(getattr(state.intake, "outside_duration", 0.0)) >= 0.30)
                )
            )
            sweep_ev = self.shelf_sweep.update(
                cam_active_name,
                tid,
                now,
                shelf_reach_active=shelf_reach_now,
                conceal_touch=hand_to_waist_or_bag,
                eligible=bool(not in_cashier_roi and not on_phone and dec_in.own_ok and not chest_only),
            )
            if sweep_ev is not None:
                self._focus_until[tid] = now + 8.0
                if self.config.vlm_check_enabled and len(state.vlm_tube) >= 4:
                    self._maybe_cloud_vlm_rescue(
                        state=state,
                        now=now,
                        frame=frame,
                        bbox=bbox,
                        kps=kps_f,
                        confs=kcf_f,
                        bag_box=state.intake.candidate_bag_box,
                        calib_features={**alert_feats, "trigger": "shelf_sweep", "sweep_cycles": float(sweep_ev.cycles)},
                        camera_name=cam_active_name,
                        trigger_kind="shelf_sweep",
                        escalate_borderline=True,
                        custom_prefix=f"KRITIK: TOPLU RAF SUPURME ({sweep_ev.cycles} hizli alim / {sweep_ev.span_sec:.1f} sn)!",
                    )
                elif dec_in.bag_now or float(s_score) >= 0.45:
                    self._emit_alert(
                        frame=frame,
                        bbox=bbox,
                        confidence=0.90,
                        reason=f"KRITIK: TOPLU RAF SUPURME ({sweep_ev.cycles} hizli alim)! Cikista kontrol edin.",
                        track_id=tid,
                        kps=kps_f,
                        confs=kcf_f,
                        bag_box=state.intake.candidate_bag_box,
                        calib_features={**alert_feats, "trigger": "shelf_sweep", "sweep_cycles": float(sweep_ev.cycles)},
                        level="alarm",
                        camera_name=cam_active_name,
                    )

            # --- Feature #5: KVKK-Safe Cross-Camera Clothing Re-ID (zero face recognition) ---
            if state.torso_hist is not None:
                cc_match = self.cross_camera.match_on_camera(
                    cam_active_name, tid, state.torso_hist, now, in_cashier=bool(in_cashier_roi)
                )
                if cc_match is not None:
                    self._focus_until[tid] = now + 8.0
                    multi_focus_items.append((tid, bbox, "TAKIP"))
                    self._emit_alert(
                        frame=frame,
                        bbox=bbox,
                        confidence=min(0.95, max(0.78, float(cc_match.similarity))),
                        reason=(
                            f"CAPRAZ KAMERA TAKIBI: {cc_match.source_camera} (ID:{cc_match.source_track_id}) "
                            f"suphelisi {cc_match.elapsed_sec:.0f} sn sonra {cc_match.target_camera} kamerasinda goruldu "
                            f"(%{int(cc_match.similarity * 100)} kiyafet eslesmesi)!"
                        ),
                        track_id=tid,
                        kps=kps_f,
                        confs=kcf_f,
                        bag_box=state.intake.candidate_bag_box,
                        calib_features={"trigger": "cross_camera_reid", "reid_sim": float(cc_match.similarity)},
                        level="alarm",
                        event_type="cross_camera",
                        camera_name=cam_active_name,
                    )

            frame_snapshots.append(
                FramePersonSnapshot(
                    tid=tid,
                    bbox=bbox,
                    kps=kps_f,
                    confs=kcf_f,
                    bag_box=state.intake.candidate_bag_box,
                    shelf_reach_ts=state.shelf_reach_ts,
                    near_shelf=bool(near_shelf_roi),
                    in_cashier=bool(in_cashier_roi),
                    on_phone=bool(on_phone),
                    own_ok=bool(dec_in.own_ok),
                    inserted=bool(dec_in.inserted),
                    bag_now=bool(dec_in.bag_now),
                    s_score=float(s_score),
                    covered=float(dec_in.covered),
                    shelf_reach_conceal=bool(shelf_reach_conceal),
                    torso_hist=state.torso_hist,
                )
            )

            if held is not None:
                state.last_look.clear()  # the video models are sure: no need to look at the hands
                self._examine(state, held, now)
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
                    event_type="fall",
                )
            elif (
                self.config.vlm_check_enabled
                and not is_alert
                and not chest_only
                and not dec_in.in_cashier
                and dec_in.own_ok
                and dec_in.phone_ok
                and not dec_in.skel_hard_neg
                and not placing_block(dec_in)
                and len(state.vlm_tube) >= (4 if (overhead_triggered or shelf_delta_triggered) else (5 if shelf_reach_conceal else 6))
                and (
                    departure_triggered
                    or overhead_triggered
                    or shelf_delta_triggered
                    or shelf_reach_conceal
                    or state.persistent.doubt
                    or dec_in.rule_alert
                    or dec_in.bag_alert
                    or inserted_now
                    or float(s_score) >= 0.44
                    or float(t_shop) >= 0.40
                    or (mm_p is not None and float(mm_p) >= 0.45)
                )
            ):
                rescue_trig = (
                    "departure_final_check"
                    if departure_triggered
                    else (
                        "shelf_delta_conceal"
                        if shelf_delta_triggered
                        else (
                            "overhead_conceal"
                            if overhead_triggered
                            else ("shelf_reach_conceal" if shelf_reach_conceal else "vlm_candidate")
                        )
                    )
                )
                high_prio = bool(
                    departure_triggered
                    or shelf_delta_triggered
                    or overhead_triggered
                    or shelf_reach_conceal
                    or inserted_now
                    or dec_in.bag_alert
                    or float(s_score) >= 0.55
                    or float(t_shop) >= 0.48
                )
                self._maybe_cloud_vlm_rescue(
                    state=state,
                    now=now,
                    frame=frame,
                    bbox=bbox,
                    kps=kps_f,
                    confs=kcf_f,
                    bag_box=state.intake.candidate_bag_box,
                    calib_features={
                        **alert_feats,
                        "trigger": rescue_trig,
                        "t_shop": float(t_shop),
                        "t_place": float(t_place),
                        "s_peak": float(s_peak),
                        "shop_ema": float(state.signals.shop_ema),
                        "skel_prob": float(skel_prob),
                    },
                    camera_name=self._active_camera_name or self.config.camera_name,
                    trigger_kind=rescue_trig,
                    escalate_borderline=high_prio,
                    distant_cctv=bool(is_distant_person or overhead_triggered or shelf_delta_triggered or departure_triggered),
                    min_gap_sec=(3.4 if departure_triggered else 5.0),
                )

        # --- Features #2 & #3: Coordinated Team Handoff & Shielding (silent Cloud VLM verified) ---
        cam_cur = self._active_camera_name or self.config.camera_name
        if self.config.vlm_check_enabled and len(frame_snapshots) >= 2:
            team_events = self.team_detector.update(cam_cur, frame_snapshots, now, hi_frame, (fh, fw))
            for tev in team_events:
                self._verify_team_event(tev, frame, cam_cur, now)

        # Restricted-area entry & loitering dwell rules (zero-cost when no restricted/loitering zones drawn)
        self._frame_people = (
            [p[0] for p in zone_people],
            [p[1] for p in zone_people],
            [p[2] for p in zone_people],
            [p[3] for p in zone_people],
        )
        self._check_zone_rules(frame, now)

        # Store density heatmap (strided for old-PC efficiency)
        self._heatmap_tick += 1
        if self._heatmap_tick % max(1, self._heatmap_stride) == 0:
            self.heatmap.update(self._active_camera_name, active_foot_bboxes, (fh, fw))
        if self.config.heatmap_enabled:
            self.heatmap.render_overlay(annotated, self._active_camera_name, alpha=0.40)

        # Render Oxania green focus circle + magnified PiP auto-crop & dual-hand live zoom insets
        hi_zoom_src = raw_frame if raw_frame is not None else frame
        if self.config.focus_zoom_enabled and focus_candidate is not None and self.config.overlay_style == "detayli":
            f_tid, f_bbox, f_kps, f_confs, f_bag, f_tag = focus_candidate
            render_oxania_focus_zoom(
                raw_frame=hi_zoom_src,
                annotated=annotated,
                bbox=f_bbox,
                track_id=f_tid,
                kps=f_kps,
                confs=f_confs,
                bag_box=f_bag,
                now=now,
                tag=f_tag,
            )
        if self.config.focus_zoom_enabled and propagator_items:
            render_best_dual_hand_zooms(
                raw_frame=hi_zoom_src,
                annotated=annotated,
                items=propagator_items,
                now=now,
            )
        # --- Feature #6: Multi-Focus Brackets & Simultaneous Multi-Suspect Banner ---
        if self.config.focus_zoom_enabled:
            draw_multi_focus_hud(
                annotated,
                multi_focus_items,
                simultaneous_ids=self.active_thieves.active_ids(cam_cur, now),
            )

        if self._active_propagator is not None:
            self._active_propagator.update(propagator_items, now)
        self._settle_waiting(now, self._active_camera_name)
        self._save_and_prune_tracks(now)
        ov_mon_prune = getattr(self, "overhead_monitor", None)
        if ov_mon_prune is not None:
            ov_mon_prune.prune(now)
        sd_prune = getattr(self, "shelf_delta", None)
        if sd_prune is not None:
            sd_prune.prune(now)
        self.fall_detector.prune(set(self.tracks.keys()))
        self.stats["person_count"] = len(xyxy_list)
        return annotated

    def _draw_shelf(
        self, annotated: np.ndarray, shelf_px: Optional[Tuple[int, int, int, int]], camera_name: Optional[str] = None
    ) -> None:
        """Draw ONLY user-drawn shelf polygon(s)/rect as a thin line; draw NOTHING if undrawn."""
        fh, fw = annotated.shape[:2]
        polys = shelf_polygons_pixels(self.shelves, camera_name or self._active_camera_name, fw, fh)
        if polys:
            cv2.polylines(annotated, polys, isClosed=True, color=(255, 180, 40), thickness=1, lineType=cv2.LINE_AA)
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
        return extract_face_crop_safe(
            body_crop,
            infer_pose_fn=self._infer_pose,
            kp_ok_fn=self._kp_ok,
            yunet=self._yunet,
            face_cascade=self.face_cascade,
        )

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
                except Exception as exc:
                    self._logger.warning("Video durumu veritabanina yazilamadi: %s", exc)
            self._active_recordings = max(0, self._active_recordings - 1)
            self.stats["recording_clips"] = self._active_recordings

    def record_alert_feedback(self, alert_id: str, verdict: str, false_alarm_reason: str = "") -> Optional[Dict[str, Any]]:
        v_low = str(verdict or "").strip().lower()
        store_verdict = "confirmed" if v_low == "keep_evidence" else verdict
        matched: Optional[Dict[str, Any]] = None
        for item in self.alerts_history:
            if str(item.get("id", "")) == str(alert_id):
                matched = item
                break
        result = self.alert_store.record_feedback(alert_id, store_verdict) if self.alert_store is not None else None
        if result is None and matched is not None and self.alert_store is not None:
            try:
                self.alert_store.save_alert(matched)
                result = self.alert_store.record_feedback(alert_id, store_verdict)
            except OSError:
                result = None
        new_status = "keep_evidence" if v_low == "keep_evidence" else (
            result["status"] if result else ("caught" if v_low in ("confirmed", "caught", "hirsizlik") else "false_alarm")
        )
        if matched is not None:
            matched["status"] = new_status
            if false_alarm_reason:
                matched["false_alarm_reason"] = false_alarm_reason
            if v_low in ("confirmed", "caught", "hirsizlik", "keep_evidence"):
                matched["keep_evidence"] = True
        # Update Incident Case + structured false-alarm reason metadata
        try:
            self.incidents.record_feedback_meta(alert_id, verdict, reason=false_alarm_reason)
        except Exception as exc:
            self._logger.warning("Vaka geri bildirimi kaydedilemedi (%s): %s", alert_id, exc)
        # Feed Serverless Store-Local Auto-Calibrator & Pilot Active-Learning Labeled Archive (theft events ONLY)
        # Alerts read back from the database after a restart carry no event_type, only the reason text
        kind, why = str((matched or {}).get("event_type") or ""), str((matched or {}).get("reason") or "")
        is_theft_event = kind == "theft" or (not kind and why != FALL_ALERT_MESSAGE and not why.startswith("KAMERA SABOTAJ"))
        if v_low != "keep_evidence" and is_theft_event:
            try:
                cal_sum = self.calibrator.record_verdict(alert_id, verdict, alert_record=matched)
                self.stats["calibration"] = cal_sum
            except Exception as exc:
                self._logger.warning("Magaza kalibrasyonu guncellenemedi: %s", exc)
            try:
                self.active_learner.record_operator_label(matched, verdict, false_alarm_reason=false_alarm_reason)
            except Exception as exc:
                self._logger.warning("Aktif ogrenme etiketi kaydedilemedi (%s): %s", alert_id, exc)
        out = dict(result or {"id": alert_id, "status": new_status})
        out["learned"] = self._learned_note(alert_id, v_low, matched, is_theft_event)
        return out

    def _learned_note(self, alert_id: str, verdict: str, alert: Optional[Dict[str, Any]], is_theft: bool) -> Dict[str, Any]:
        """What the verdict changed, in words for the person who gave it."""
        if verdict == "keep_evidence":
            return {"applied": False, "text": "Kanıt saklandı."}
        if not is_theft:
            return {"applied": False, "text": "Karar kaydedildi."}
        cam = str((alert or {}).get("camera_name") or "")
        if self.calibrator.memory.verdict_of(alert_id) is None:
            return {"applied": False, "text": "Karar kaydedildi. Bu uyarının hareket izi olmadığı için hemen ayar yapılamadı."}
        wrong, right = self.calibrator.memory.counts(cam)
        what = (
            "Öğrenildi: aynı hareket bu kamerada artık uyarı vermez."
            if verdict in ("false_alarm", "false", "yanlis")
            else "Öğrenildi: bu harekete benzeyenler bu kamerada artık daha kolay yakalanır."
        )
        return {"applied": True, "text": f"{what} ({cam}: {right} doğru, {wrong} yanlış örnek)"}

    def _check_zone_rules(self, frame: np.ndarray, now: float) -> None:
        cam_z_rules = self.zone_manager.zones.get(self._active_camera_name) or {}
        if not (cam_z_rules.get("restricted") or cam_z_rules.get("loitering")) or self._frame_people is None:
            return
        ids, boxes, kps_seq, confs_seq = self._frame_people
        people = []
        for idx, (tid, box) in enumerate(zip(ids, boxes)):
            kp = kps_seq[idx] if (kps_seq is not None and idx < len(kps_seq)) else None
            cf = confs_seq[idx] if (confs_seq is not None and idx < len(confs_seq)) else None
            people.append((int(tid), box, kp, cf))
        if not people:
            return
        fh, fw = frame.shape[:2]
        loiter_sec = float(self.config.loiter_seconds if self.config.loiter_seconds != 60.0 else self.config.loitering_seconds)
        z_events = self.zone_rules.update(
            self._active_camera_name,
            cam_z_rules,
            people,
            (fw, fh),
            now,
            loiter_seconds=max(1.0, loiter_sec),
        )
        for zev in z_events:
            self._emit_alert(
                frame=frame,
                bbox=tuple(int(v) for v in zev["bbox"]),
                confidence=0.88,
                reason=str(zev["reason"]),
                track_id=int(zev["track_id"]),
                calib_features={"trigger": str(zev["event_type"]), "dwell_sec": float(zev.get("dwell_sec", 0.0))},
                level="alarm",
                event_type=str(zev["event_type"]),
            )

    def _goes_to_telegram(self, level: str, event_type: str) -> bool:
        """Every catch, also the ones that are not certain (marked in the message), unless the owner wants alarms only."""
        if event_type == "camera_tamper" or time.time() < self._telegram_muted_until:
            return False  # tamper alerts have their own message (send_telegram_tamper_async)
        wanted = level == "alarm" or self.config.notify_suspects
        return bool(wanted and self.config.telegram_bot_token and self.config.telegram_chat_id)

    def _alarm_followed(self, camera: str, track_id: int, alert_ts: float) -> bool:
        """A note turned into an alarm while its clip was recording: the alarm brings its own video, one message is enough."""
        person, ts = self._last_alarm.get(camera, (-1, 0.0))
        return person == track_id and 0.0 < ts - alert_ts < REARM_GAP_SEC

    def _movement_trace(self, tube: List[np.ndarray], spare: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """The movement in these pictures as the main video model sees it; `spare`: its last answer about this person."""
        self._load_aux_once()
        while 0 < len(tube) < 4:  # the model takes four pictures or more
            tube = [p for p in tube for _ in range(2)]
        ready = bool(tube) and self.temporal_verifier is not None and getattr(self.temporal_verifier, "available", False)
        res = self.temporal_verifier.predict_with_embedding(tube) if ready else None
        return spare if res is None or res[3] is None else res[3]

    def _raise_alert(
        self, state: PersonTrackState, inp: DecisionInputs, trigger: str, paced: Optional[Tuple[float, float]], **alert: Any
    ) -> None:
        """Send out an alert about a person and keep what the movement looked like, so that a verdict can teach something.

        The last answer of the video model about them will not do: a quick alert comes before the first one, and otherwise
        it may show what they did seconds before the act. So the model is asked about the pictures up to now. Where staff
        called an alert of this camera wrong, the new one waits for that answer (TRACE_WAIT_SEC at most, meanwhile its
        video goes on) and is dropped when it is the same movement again (`level_after_verdicts`).

        `paced`: last alert times of this camera before this one; a dropped alert must not hold back the next person's.
        """
        tube, spare = alert.pop("tube"), alert.pop("spare")
        vlm_tube = alert.pop("vlm_tube", None) or tube
        if self._profile_key == "eco":
            self._emit_alert(**alert)  # no video model, nothing to compare movements with
            return
        cam, camera, memory = alert["camera_name"], alert["camera"], self.calibrator.memory
        reserved = self._camera_alert_times.get(cam)
        use_cloud_vlm = bool(getattr(self.config, "vlm_check_enabled", False)) and trigger != "exit_without_checkout"
        waits = memory.counts(cam)[0] > 0 or use_cloud_vlm
        if waits:
            alert = self._keep_picture(alert)
        if waits and camera is not None and alert.get("before") is None:  # it forgets its pictures after seven seconds
            alert["before"] = camera.snapshot_ring_buffer_before(alert["at"], float(self.config.clip_pre_seconds))
        turn, sent = threading.Lock(), []  # the id of the alert once it is out, "" when it was dropped

        def _go_on(vec: Optional[np.ndarray] = None, answered: bool = False, vlm_res: Optional[Dict[str, Any]] = None) -> None:
            with turn:  # the answer and the end of the waiting time may come together
                if not sent:
                    level = alert["level"]
                    if memory.counts(cam)[0] > 0 and vec is not None:
                        level = level_after_verdicts(inp, trigger, level, memory.shift(cam, vec))
                    if level is not None and use_cloud_vlm and vlm_res is not None:
                        from vlm_verifier import apply_vlm_verdict
                        level, new_reason = apply_vlm_verdict(vlm_res, level, trigger, str(alert.get("reason", "")))
                        alert["reason"] = new_reason
                        if vlm_res.get("available"):
                            cf = alert.get("calib_features")
                            if isinstance(cf, dict):
                                cf["vlm_verdict"] = str(vlm_res.get("verdict", ""))
                                cf["vlm_conf"] = float(vlm_res.get("confidence") or 0.0)
                    if level != alert["level"] and self._camera_alert_times.get(cam) == reserved:
                        before = paced or (float("-inf"), float("-inf"))
                        self._camera_alert_times[cam] = before if level is None else (reserved[0], before[1])
                    if level is None:
                        sent.append("")
                        dropped_by_vlm = bool(use_cloud_vlm and vlm_res and vlm_res.get("available"))
                        if dropped_by_vlm:
                            if abs(state.last_alert_time - inp.now) < 1.0:
                                state.last_alert_time = float("-inf")
                            if abs(state.persistent.last_fired - inp.now) < 1.0:
                                state.persistent.last_fired = float("-inf")
                            if abs(state.episode.last_alert_ts - inp.now) < 1.0:
                                state.episode.episode_num = max(0, state.episode.episode_num - 1)
                                state.episode.rearmed = True
                                state.episode.last_alert_ts = float("-inf") if state.episode.episode_num == 0 else state.episode.last_alert_ts
                        else:
                            state.silenced_at = inp.now
                        state.alert_shown_until = -1e9
                        self.stats["learned_skips"] = int(self.stats.get("learned_skips", 0)) + 1
                        skip_src = f"VLM:{(vlm_res or {}).get('verdict', 'normal')}" if dropped_by_vlm else "verdict_memory"
                        self._logger.info("Uyari gonderilmedi (%s): %s, %s", skip_src, cam, trigger)
                        return
                    alert["level"] = level
                    sent.append(str(self._emit_alert(**alert).get("id", "")))
                    memory.expect(sent[0], cam)
                if answered and sent[0]:
                    try:
                        memory.remember(sent[0], cam, vec)
                    except OSError as exc:
                        self._logger.warning("Hareket izi kaydedilemedi: %s", exc)

        def _ask() -> None:
            vec: Optional[np.ndarray] = None
            vlm_res: Optional[Dict[str, Any]] = None
            try:
                self._pace_video_models()
                vec = self._movement_trace(tube, spare)
            except Exception as exc:
                self._logger.warning("Hareket izi alinamadi: %s", exc)
            if use_cloud_vlm:
                try:
                    vlm_res = self.vlm_verifier.verify(
                        vlm_tube,
                        trigger=trigger,
                        camera_name=cam,
                        blur_faces=bool(getattr(self.config, "kvkk_blur_faces", True)),
                        escalate_borderline=True,
                        distant_cctv=bool(float(getattr(inp, "height_frac", 1.0)) < 0.28),
                    )
                except Exception as exc:
                    self._logger.warning("Bulut VLM dogrulama hatasi: %s", exc)
            _go_on(vec, True, vlm_res)

        if waits:
            wait_limit = max(TRACE_WAIT_SEC, 10.5) if use_cloud_vlm else TRACE_WAIT_SEC
            self._alarm_wait_until = time.time() + wait_limit
            limit = threading.Timer(wait_limit, _go_on)
            limit.daemon = True
            limit.start()
        else:
            _go_on()
        if self._async_temporal:
            self._temporal_worker.submit_first(_ask)
        else:  # measuring tools
            _ask()

    def _maybe_cloud_vlm_rescue(
        self,
        *,
        state: PersonTrackState,
        now: float,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        bag_box: Optional[Tuple[int, int, int, int]],
        calib_features: Dict[str, float],
        camera_name: str,
        trigger_kind: str = "vlm_candidate",
        escalate_borderline: bool = False,
        custom_prefix: str = "",
        distant_cctv: bool = False,
        min_gap_sec: float = 5.0,
    ) -> None:
        """Silently asks Cloud VLM (2-stage Gemini with Pro reasoning) about mid-confidence local cues.

        Uses the lossless prioritized `ConcurrentVLMDispatcher` (6 parallel workers + 16-slot queue
        keyed by `(camera, track_id, episode_num)`) so simultaneous thieves and back-to-back episodes
        after hand reset are NEVER dropped and NEVER contaminated with Episode #1's stale frames.
        """
        tid = int(state.track_id)
        if now < state.last_vlm_rescue_ts:
            state.last_vlm_rescue_ts = -1e9
        if now - state.last_vlm_rescue_ts < float(min_gap_sec):
            return
        ep_gap = min(REARM_GAP_SEC, float(min_gap_sec))
        ep_ready = state.episode.can_fire_next(now, min_gap_sec=ep_gap)
        long_cd = max(15.0, float(self.config.cooldown_seconds))
        since_last = now - max(state.last_alert_time, state.last_alarm_time)
        if state.episode.episode_num > 0:
            if not ep_ready and since_last < long_cd:
                return
        elif since_last < long_cd and not state.acts.again(now):
            return

        # Slice vlm_tube strictly to the current episode so Episode #2 never sees Episode #1's frames
        pinned_f = getattr(state, "pinned_shelf_vlm_frame", None)
        vlm_frames = state.episode.slice_vlm_frames(list(state.vlm_tube), pinned_f)
        if len(vlm_frames) < 2:
            return

        next_ep_idx = int(state.episode.episode_num) + 1
        job_key = (str(camera_name), tid, next_ep_idx)
        if trigger_kind == "shelf_sweep":
            prio = 0
        elif escalate_borderline or trigger_kind in (INSERT_TRIGGER, "bag_rule"):
            prio = 1
        elif distant_cctv:
            prio = 2
        else:
            prio = 3

        crop_frames = list(state.crop_tube)
        spare_emb = state.last_emb_512
        frame_copy = frame.copy()
        kps_copy = None if kps is None else np.asarray(kps, dtype=np.float32).copy()
        confs_copy = None if confs is None else np.asarray(confs, dtype=np.float32).copy()
        co_present_copy = sorted(
            t for t in getattr(self, "_frame_co_present", {}).get(camera_name, set()) if int(t) != tid
        )
        at_ts = time.time()
        cam_ref = self.camera
        before = cam_ref.snapshot_ring_buffer_before(at_ts, float(self.config.clip_pre_seconds)) if cam_ref is not None else None
        memory = self.calibrator.memory

        def _worker() -> None:
            with self._vlm_rescue_lock:
                self._vlm_rescue_inflight.add(tid)
                self._camera_vlm_rescue_ts[camera_name] = now
            try:
                eff_frames = list(vlm_frames)
                # Upgrade #3: On low-res RTSP Sub-Stream cameras, grab 1 crisp 1080p/4K Main-Stream HD keyframe on demand
                ms_grab = getattr(self, "mainstream_grabber", None)
                cam_src = str(getattr(cam_ref, "source", "") or "")
                if (
                    distant_cctv
                    and ms_grab is not None
                    and cam_src.lower().startswith("rtsp://")
                    and frame_copy.shape[1] <= 720
                ):
                    fh_f, fw_f = max(1, frame_copy.shape[0]), max(1, frame_copy.shape[1])
                    nb = (
                        bbox[0] / float(fw_f),
                        bbox[1] / float(fh_f),
                        bbox[2] / float(fw_f),
                        bbox[3] / float(fh_f),
                    )
                    hd_pair = ms_grab.grab_hd_person_and_context(
                        cam_src, nb, blur_face=bool(getattr(self.config, "kvkk_blur_faces", True))
                    )
                    if hd_pair is not None:
                        eff_frames.append((float(now) + 0.15, hd_pair[0], None, hd_pair[1], None))

                res = self.vlm_verifier.verify(
                    eff_frames,
                    trigger=trigger_kind,
                    camera_name=camera_name,
                    blur_faces=bool(getattr(self.config, "kvkk_blur_faces", True)),
                    escalate_borderline=escalate_borderline,
                    distant_cctv=distant_cctv,
                )
                verdict = str(res.get("verdict") or "").lower()
                conf = float(res.get("confidence") or 0.0)
                reason_tr = str(res.get("reason_tr") or "").strip()
                if res.get("available") and verdict == "theft" and conf >= 0.80:
                    vec: Optional[np.ndarray] = None
                    try:
                        vec = self._movement_trace(crop_frames, spare_emb)
                    except Exception as exc:
                        self._logger.warning("VLM aday hareket izi alinamadi: %s", exc)
                    if memory.counts(camera_name)[0] > 0 and vec is not None and memory.shift(camera_name, vec) >= 0.14:
                        self.stats["learned_skips"] = int(self.stats.get("learned_skips", 0)) + 1
                        self._logger.info("Uyari gonderilmedi (verdict_memory/vlm_candidate): %s", camera_name)
                        return
                    feats = dict(calib_features)
                    feats["vlm_verdict"] = verdict
                    feats["vlm_conf"] = conf
                    ep_num = state.episode.record_alert(now)
                    base_msg = f"{custom_prefix} {ALERT_MESSAGE}".strip() if custom_prefix else ALERT_MESSAGE
                    msg = f"{base_msg} [AI Dogrulama: {reason_tr}]" if reason_tr else base_msg
                    msg = format_episode_reason(msg, ep_num)
                    state.last_alert_time = now
                    state.last_alarm_time = now
                    state.acts.reported(now)
                    state.alert_shown_until = now + ALERT_SHOWN_SEC
                    self._focus_until[tid] = now + 5.0
                    self._camera_last_alert_tid[camera_name] = tid
                    CameraPacer(
                        times=self._camera_alert_times,
                        recent_alarms=self._camera_recent_alarms,
                    ).record_external_alarm(camera_name, now, track_id=tid, bbox=bbox)
                    ev = self._emit_alert(
                        frame=frame_copy,
                        bbox=bbox,
                        confidence=max(0.82, min(0.99, conf)),
                        reason=msg,
                        track_id=tid,
                        kps=kps_copy,
                        confs=confs_copy,
                        bag_box=bag_box,
                        calib_features=feats,
                        level="alarm",
                        camera_name=camera_name,
                        camera=cam_ref,
                        at=at_ts,
                        before=before,
                        episode_num=ep_num,
                        co_present_tids=co_present_copy,
                    )
                    aid = str(ev.get("id", ""))
                    if aid and vec is not None:
                        try:
                            memory.remember(aid, camera_name, vec)
                        except OSError as exc:
                            self._logger.warning("VLM aday hareket izi kaydedilemedi: %s", exc)
            except Exception as exc:
                self._logger.warning("Bulut VLM aday dogrulama hatasi: %s", exc)
            finally:
                with self._vlm_rescue_lock:
                    self._vlm_rescue_inflight.discard(tid)

        dispatcher = getattr(self, "_vlm_dispatcher", None)
        if dispatcher is not None:
            submitted = dispatcher.submit(job_key, _worker, priority=prio, async_mode=bool(self._async_temporal))
            if submitted:
                state.last_vlm_rescue_ts = now
                self.stats["vlm_queue"] = dispatcher.stats()
        else:
            state.last_vlm_rescue_ts = now
            if self._async_temporal:
                threading.Thread(target=_worker, name=f"vlm-rescue-{tid}", daemon=True).start()
            else:
                _worker()

    def _verify_team_event(self, tev: Any, frame: np.ndarray, camera_name: str, now: float) -> None:
        """Silently verifies a 2-person coordinated handoff or shielding event via Cloud VLM."""
        key = (str(camera_name), int(tev.tids[0]), int(tev.tids[1]), str(tev.kind))
        with self._vlm_rescue_lock:
            if key in self._team_vlm_inflight or len(self._team_vlm_inflight) >= 3:
                return
            self._team_vlm_inflight.add(key)

        frame_copy = frame.copy()
        at_ts = time.time()
        cam_ref = self.camera
        before = cam_ref.snapshot_ring_buffer_before(at_ts, float(self.config.clip_pre_seconds)) if cam_ref is not None else None

        def _worker() -> None:
            try:
                # Joint frames already had EVERY person's head locally blurred via blur_multi_heads()
                res = self.vlm_verifier.verify(
                    tev.frames,
                    trigger=tev.kind,
                    camera_name=camera_name,
                    blur_faces=False,
                    hand_zoom=False,
                    escalate_borderline=True,
                )
                verdict = str(res.get("verdict") or "").lower()
                conf = float(res.get("confidence") or 0.0)
                reason_tr = str(res.get("reason_tr") or "").strip()
                if res.get("available") and verdict == "theft" and conf >= 0.80:
                    label = "EKIP PASLASMA HIRSIZLIGI" if tev.kind == "team_handoff" else "PERDELEME / GOZCU HIRSIZLIGI"
                    msg = f"KRITIK: {label} (ID:{tev.tids[0]} & ID:{tev.tids[1]})!"
                    if reason_tr:
                        msg += f" [AI Dogrulama: {reason_tr}]"
                    for t_id in tev.tids:
                        self._focus_until[int(t_id)] = now + 8.0
                    self._emit_alert(
                        frame=frame_copy,
                        bbox=tev.union_bbox,
                        confidence=max(0.84, min(0.99, conf)),
                        reason=msg,
                        track_id=int(tev.tids[0]),
                        calib_features={
                            "trigger": tev.kind,
                            "vlm_verdict": verdict,
                            "vlm_conf": conf,
                            "team_partner_id": float(tev.tids[1]),
                        },
                        level="alarm",
                        camera_name=camera_name,
                        camera=cam_ref,
                        at=at_ts,
                        before=before,
                    )
            except Exception as exc:
                self._logger.warning("Ekip VLM dogrulama hatasi: %s", exc)
            finally:
                with self._vlm_rescue_lock:
                    self._team_vlm_inflight.discard(key)

        if self._async_temporal:
            threading.Thread(target=_worker, name=f"vlm-team-{tev.tids[0]}-{tev.tids[1]}", daemon=True).start()
        else:
            _worker()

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
        level: str = "alarm",
        event_type: str = "theft",
        camera_name: str = "",
        camera: Any = None,
        at: float = 0.0,
        before: Optional[List[Tuple[float, np.ndarray]]] = None,
        after: Optional[List[Tuple[float, np.ndarray]]] = None,
        check: Optional[Check] = None,
        episode_num: int = 1,
        co_present_tids: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """`camera_name`, `camera`, `at` (clock time), `before` and `after` (pictures up to then and since): for an alert
        that waited; by default the camera analysed now. `check`: the AI has watched its clip."""
        cam_ref = camera or self.camera
        cam_emit_name = camera_name or self._active_camera_name or self.config.camera_name
        alert_ts = at or time.time()
        cam_sched = getattr(self, "cam_scheduler", None)
        if cam_sched is not None:
            cam_sched.boost_camera(cam_emit_name, alert_ts)
        if event_type == "theft" and level == "alarm":
            active_th = getattr(self, "active_thieves", None)
            if active_th is not None:
                reason = active_th.decorate_reason(cam_emit_name, track_id, level, reason, alert_ts)
            cc_tr = getattr(self, "cross_camera", None)
            tracks_d = getattr(self, "tracks", None)
            if cc_tr is not None and isinstance(tracks_d, dict):
                st_ref = tracks_d.get(int(track_id))
                if st_ref is not None and st_ref.torso_hist is not None:
                    cc_tr.register_suspect(cam_emit_name, int(track_id), st_ref.torso_hist, alert_ts)
        if check is not None and check.verdict == CONFIRMED:
            reason += CONFIRMED_NOTE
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
        alert_ts = at or time.time()
        ts = datetime.fromtimestamp(alert_ts)
        ts_str = ts.strftime("%Y%m%d_%H%M%S")
        body_file = self.alerts_path / f"body_{ts_str}_{alert_id}.jpg"
        face_file = (self.alerts_path / f"face_{ts_str}_{alert_id}.jpg") if save_face else None
        full_file = self.alerts_path / f"frame_{ts_str}_{alert_id}.jpg"
        clip_file = self.alerts_path / f"clip_{ts_str}_{alert_id}.mp4"

        if self.config.focus_zoom_enabled and body_crop.size > 0:
            body_copy = highlight_body_evidence(body_crop, bbox, (cx1, cy1), kps=kps, confs=confs, bag_box=bag_box)
        else:
            body_copy = body_crop.copy()
        kvkk_blur = bool(getattr(self.config, "kvkk_blur_faces", True)) and event_type != "camera_tamper"
        tg_body_file = (self.alerts_path / f"tg_body_{ts_str}_{alert_id}.jpg") if kvkk_blur else body_file
        tg_body_copy = (
            blur_faces_for_kvkk(body_copy, bbox=bbox, crop_origin=(cx1, cy1), kps=kps, confs=confs)
            if kvkk_blur
            else body_copy
        )
        head_px = estimate_head_box_pixels(bbox, (h, w), crop_origin=(0, 0), kps=kps, confs=confs) if kvkk_blur else None
        head_norm: Optional[Tuple[float, float, float, float]] = (
            (head_px[0] / float(w), head_px[1] / float(h), head_px[2] / float(w), head_px[3] / float(h))
            if (head_px is not None and w > 1 and h > 1)
            else None
        )
        face_copy = face_crop.copy() if face_crop is not None else None
        frame_copy = frame.copy()

        _, crop_buf = cv2.imencode(".jpg", body_copy, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        event = {
            "id": alert_id,
            "timestamp": ts.strftime("%d.%m.%Y %H:%M:%S"),
            "camera_name": camera_name or self._active_camera_name or self.config.camera_name,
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
            "signal_timeline": build_signal_timeline(
                confidence, reason, calib_features=calib_features, ts_str=ts.strftime("%d.%m.%Y %H:%M:%S"),
                clip_score=None if check is None else check.score,
            ),
            "calib_features": dict(calib_features) if calib_features else {},
            "level": level,
            "event_type": str(event_type or "theft"),
            "episode_num": int(max(1, episode_num)),
            "co_present_tids": sorted(
                {
                    int(t)
                    for t in (
                        co_present_tids
                        if co_present_tids is not None
                        else getattr(self, "_frame_co_present", {}).get(cam_emit_name, ())
                    )
                    if int(t) > 0 and int(t) != int(track_id)
                }
            ),
            "detect_latency_ms": float(self.stats.get("latency_ms", 0.0)),
        }

        # Group into KVKK-safe Incident Case (same shopper across aisles/session; NEVER merges co-present distinct people)
        torso_sig = compute_torso_signature(body_crop)
        self.incidents.assign_case(event, torso_sig=torso_sig, co_present_tids=event["co_present_tids"])

        self.alerts_history.insert(0, event)
        if len(self.alerts_history) > 100:
            self.alerts_history.pop()
        self.stats["total_alerts"] = len(self.alerts_history)
        if calib_features is not None:
            self.calibrator.remember_alert_features(alert_id, event["camera_name"], calib_features)

        # Offload all disk JPEG writes + SQLite persistence + optional Telegram body-only alert
        tg_markup = build_alert_inline_keyboard(alert_id)

        def _persist_evidence() -> None:
            try:
                cv2.imwrite(str(body_file), body_copy, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if kvkk_blur and tg_body_file != body_file:
                    cv2.imwrite(str(tg_body_file), tg_body_copy, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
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
            # Optional SMTP E-Mail notification: body JPEG ONLY (KVKK face-blurred when enabled!)
            if level == "alarm" and self.config.email_sender and self.config.email_password and self.config.email_receiver:
                send_email_alert_async(
                    self.config.email_sender,
                    self.config.email_password,
                    self.config.email_receiver,
                    self.config.smtp_server,
                    int(self.config.smtp_port or 587),
                    event,
                    body_image_path=tg_body_file if tg_body_file.is_file() else body_file,
                    logger=self._logger,
                )

        self._io_worker.submit(_persist_evidence)

        if level == "alarm":
            self._last_alarm[event["camera_name"]] = (track_id, alert_ts)
        pre_pairs = before or (
            cam_ref.snapshot_ring_buffer_before(alert_ts, float(self.config.clip_pre_seconds))
            if cam_ref is not None
            else [(alert_ts, frame_copy)]
        )
        if not pre_pairs:
            h0, w0 = frame_copy.shape[:2]
            small_ref = cv2.resize(frame_copy, (640, max(2, int(h0 * (640.0 / w0))))) if w0 > 640 else frame_copy
            pre_pairs = [(alert_ts, small_ref)]

        def _since(ts: float) -> List[Tuple[float, np.ndarray]]:
            later = cam_ref.snapshot_ring_buffer_after(ts) if cam_ref is not None else []
            return [*after, *(p for p in later if p[0] > after[-1][0])] if after else later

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
                except Exception as exc:
                    self._logger.warning("Video hazir bildirimi gonderilemedi: %s", exc)

        to_telegram, hint = self._goes_to_telegram(level, event_type), ""
        if to_telegram and level != "alarm":
            notes_left = self._note_budget.take(event["camera_name"], alert_ts)
            to_telegram = notes_left >= 0
            if notes_left == 0:
                hint = (
                    "Bu kameradan kısa sürede çok sayıda kesin olmayan olay geldi. Bir süre bunların 2 dakikada yalnız biri "
                    "gönderilecek; hepsi Olaylar sayfasında. 🚨 kesin alarmlar her zaman gelir."
                )

        def _send_telegram(clip: Optional[Path]) -> None:
            """The short clip is ready about 2 s after the alert; with face blurring on, only a blurred copy may leave."""
            if clip is not None and kvkk_blur:
                blurred = clip.with_name(clip.name.replace("tg_raw_", "tg_clip_"))
                ok = head_norm is not None and create_kvkk_blurred_video(clip, blurred, head_norm)
                clip.unlink(missing_ok=True)
                clip = blurred if ok else None
            if time.time() < self._telegram_muted_until or (level != "alarm" and self._alarm_followed(event["camera_name"], track_id, alert_ts)):
                if clip is not None:
                    clip.unlink(missing_ok=True)
                return
            send_telegram_alert_async(
                self.config.telegram_bot_token,
                self.config.telegram_chat_id,
                event,
                video_path=clip,
                logger=self._logger,
                ad_footer=self.config.ad_telegram_footer,
                reply_markup=tg_markup,
                hint=hint,
            )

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
            get_post_frames=_since if after or cam_ref is not None else None,
            on_finish=_update_db,
            on_drop=_update_db,
            logger=self._logger,
            focus_norm=focus_norm,
            quick_path=self.alerts_path / f"tg_raw_{ts_str}_{alert_id}.mp4" if to_telegram else None,
            quick_post_seconds=float(self.config.clip_post_seconds) if after else 2.0,  # all of it is there already
            on_quick=_send_telegram if to_telegram else None,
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
