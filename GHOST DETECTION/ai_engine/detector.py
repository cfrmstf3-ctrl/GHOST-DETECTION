"""
Ghost Detection Pro — Shoplifting Detection Engine Orchestrator
- Native OpenVINO / ONNX Runtime inference (zero ultralytics import in shipping builds)
- Modular architecture:
    * `detector_models.py`        — config, track states, IoU/StrongSORT trackers
    * `detector_inference.py`     — model loading, crop/multimodal checks, SAHI zoom, pose geometry
    * `detector_pose_pipeline.py` — multi-person pose, distant CCTV & multi-thief analysis
    * `detector_custom_mode.py`   — single-head custom shoplifting model branch
    * `detector_alerts.py`        — pacing, Cloud VLM rescue, Clip AI, KVKK clips & emission
    * `camera_adapter.py` / `evidence_pipeline.py` / `alert_decision.py` / `multi_thief.py`
"""

from __future__ import annotations

import collections
import os
import threading
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from active_learning import ActiveLearningRecorder
from alert_decision import NoteBudget
from app_storage import (
    APP_VERSION,
    ensure_data_dirs,
    get_engine_logger,
    redact_secrets,
)
from camera_adapter import LegacyCameraAdapter, restart_engine
from camera_trial import CameraTrials
from clip_ai import ClipChecks, find_folder
from decision_engine import AdaptiveThresholdController, ZoneMaskManager
from detector_alerts import (
    ALERT_SHOWN_SEC,
    CAMERA_QUIET_SEC,
    CONFIRMED_NOTE,
    HAND_SKIPS,
    TRACE_WAIT_SEC,
    Cue,
    DetectorAlertDispatchMixin,
)
from detector_custom_mode import DetectorCustomModelMixin
from detector_inference import DetectorInferenceMixin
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
from advanced_blindspots import GlassReflectionGuard, StrollerAndCartDropDetector
from detector_pose_pipeline import DetectorPosePipelineMixin
from evidence_pipeline import (
    cap_preview,
    compose_slot_views,
    load_shelves_file,
    make_placeholder_frame,
    point_in_shelf,
    save_shelves_file,
    shelf_pixels,
    shelf_polygon_pixels,
    shelf_polygons_norm,
)
from exit_trajectory import ExitWithoutCheckoutRule
from fusion_engine import FusionScorer
from gpu_twin import graphics
from hand_item import HandWatch
from hand_state import HandStates
from incident_manager import IncidentCaseManager
from multimodal_head import MultimodalActionHead
from native_accel import native_backend_info
from ops_runtime import ClipRecorderQueue, EventBusPublisher, HardwareLoadBalancer, RamVideoRingBuffer, StreamWatchdog
from overlay_renderer import draw_crowd_person, draw_person_overlay, set_overlay_style
from pipeline_utils import (
    LOOKS_PER_SEC,
    AdaptiveMemoryGuard,
    AsyncTaskWorker,
    FramePreprocessor,
    LatestFrameQueue,
    LightweightBoxPropagator,
    SpeedWatch,
    fast_imencode_jpeg,
    look_due,
    looked,
)
from skeleton_stgcn import SkeletonActionClassifier
from skeleton_temporal import SkeletonGraphTemporalScorer
from smart_analytics import (
    StoreHeatmap,
    enhance_low_light_if_needed,
    render_best_dual_hand_zooms,
    resolve_performance_profile,
    store_fall_detector,
)
from store_calibrator import StoreAutoCalibrator
from zone_rules import ZoneRuleTracker, apply_privacy_masks

# Prevent 30-second FFmpeg RTSP hangs on old CCTV DVRs
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;4000000|max_delay;500000")


class ShopliftingDetector(
    DetectorInferenceMixin,
    DetectorCustomModelMixin,
    DetectorPosePipelineMixin,
    DetectorAlertDispatchMixin,
):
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
        self._last_viewer_ts: float = time.monotonic()
        self._last_headless_render_ts: float = 0.0
        self._last_stats_refresh_ts: float = 0.0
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
        self._temporal_inflight: set[Tuple[str, int]] = set()  # camera, person
        self._temporal_lock = threading.Lock()
        self._async_temporal = True
        self._alarm_wait_until = 0.0  # a hand went into a pocket: the answer of the video models is urgent until then
        self._open_queues()
        self._candidate_obj_model: Any = None
        self._candidate_obj_lock = threading.Lock()
        self._shop_crop_model: Any = None
        self._shop_crop_lock = threading.Lock()
        self._last_stage_log_ts: float = 0.0
        self._last_analyze_err_ts: float = -1e9
        self._last_candidate_ms: float = 0.0
        self._crop_ms: collections.deque[float] = collections.deque(maxlen=9)  # per person, the latest looks of the crop model
        self._active_propagator: Optional[LightweightBoxPropagator] = None
        self._lost_tracks: Dict[int, PersonTrackState] = {}
        from detection_boosters import (
            ClassAgnosticItemVanishDetector,
            GarmentBulgeDetector,
            HeadScanDetector,
            ShopliftingRiskAggregator,
            StoreVLMContextBuilder,
            WalkoutAndCheckoutMonitor,
        )
        from distant_cctv import MainStreamHDGrabber, MotionAdaptiveZoomer, OverheadBehaviorMonitor, ShelfDeltaDetector
        from enterprise_scale import PriorityCameraScheduler
        from multi_thief import (
            ActiveThiefTracker,
            CrossCameraTracker,
            ShelfSweepTracker,
            TeamBehaviorDetector,
        )
        from object_tracker import ObjectInHandTracker
        from pilot_store_features import (
            PeakHourAutoBooster,
            RepeatIncidentClothingMemory,
            ShoppingBasketFilter,
            StaffUniformFilter,
        )
        from retail_advanced import (
            GrabAndRunDetector,
            OpenBagDropDetector,
            PackageTamperAndConsumptionDetector,
            WaistbandAndCrouchDetector,
        )
        from vlm_verifier import CloudVLMVerifier, IncidentQuestions
        self.vlm_verifier = CloudVLMVerifier(
            url=str(getattr(config, "cloud_vlm_url", "") or ""),
            license_key=str(getattr(config, "license_key", "") or ""),
            license_id=str(getattr(config, "license_id", "") or ""),
            hwid=str(getattr(config, "hwid", "") or ""),
        )
        self.questions = IncidentQuestions()
        self._cues: List[Cue] = []  # what the cloud AI is asked about once its turn has come (`_settle_cues`)
        self.item_vanish = ClassAgnosticItemVanishDetector()
        self.object_tracker = ObjectInHandTracker()
        self.staff_filter = StaffUniformFilter(
            self._data_dirs["config"],
            enabled=bool(getattr(config, "staff_uniform_enabled", False)),
            preset_color=str(getattr(config, "staff_uniform_color", "") or ""),
        )
        self.basket_filter = ShoppingBasketFilter(
            enabled=bool(getattr(config, "basket_filter_enabled", True)),
            basket_color=str(getattr(config, "basket_color", "auto") or "auto"),
        )
        self.repeat_clothing = RepeatIncidentClothingMemory()
        self.peak_hour_booster = PeakHourAutoBooster()
        self.open_bag_drop = OpenBagDropDetector()
        self.stroller_drop = StrollerAndCartDropDetector()
        self.reflection_guard = GlassReflectionGuard()
        self.memory_guard = AdaptiveMemoryGuard()
        self.package_tamper = PackageTamperAndConsumptionDetector()
        self.grab_and_run = GrabAndRunDetector()
        self.waist_crouch = WaistbandAndCrouchDetector()
        self.garment_bulge = GarmentBulgeDetector()
        self.head_scan = HeadScanDetector()
        self.walkout_monitor = WalkoutAndCheckoutMonitor()
        self.risk_aggregator = ShopliftingRiskAggregator()
        self.vlm_context = StoreVLMContextBuilder(self._data_dirs["config"])
        self.motion_zoomer = MotionAdaptiveZoomer()
        self.overhead_monitor = OverheadBehaviorMonitor()
        self.shelf_delta = ShelfDeltaDetector()
        self.mainstream_grabber = MainStreamHDGrabber()
        self.cam_scheduler = PriorityCameraScheduler()
        self._visitors_day_key: str = ""
        self._seen_visitors_today: set[Tuple[str, int]] = set()
        self._vlm_rescue_inflight: set[int] = set()
        self._vlm_rescue_lock = threading.Lock()
        self._camera_vlm_rescue_ts: Dict[str, float] = {}
        self._camera_last_alert_tid: Dict[str, int] = {}
        self._camera_recent_alarms: Dict[str, List[Tuple[float, Optional[int], Optional[Tuple[int, int, int, int]]]]] = {}
        self._frame_co_present: Dict[str, set[int]] = {}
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
            self.alert_store = AlertStore(
                self.alerts_path,
                retention_hours=config.retention_hours,
                confirmed_days=config.confirmed_retention_days,
                archive=config.active_learning_enabled,
            )
            self.alerts_history = self.alert_store.load_recent(100)
            self.stats["total_alerts"] = len(self.alerts_history)
        except Exception as exc:
            self.alert_store = None
            self._logger.warning("AlertStore acilamadi: %s", exc)
        self._rtmpose: Any = None
        self._pose_backend = os.environ.get("GHOST_POSE_BACKEND", "yolo").strip().lower()
        self.fusion = FusionScorer()
        prof_key, prof_vals = resolve_performance_profile(config.performance_profile)
        self._profile_key = prof_key
        self._heatmap_stride = int(prof_vals.get("heatmap_stride", 2))
        self.fall_detector = store_fall_detector()
        self.heatmap = StoreHeatmap(grid_w=64, grid_h=36, decay=0.996)
        self._telegram_muted_until: float = 0.0
        self._note_budget = NoteBudget()
        self._last_alarm: Dict[str, Tuple[int, float]] = {}  # camera -> (person, wall time) of its latest alarm
        # Whose box is marked in the live picture, until when. The camera belongs to it: in every one the people are numbered from
        # 1, and after an alert in one of them somebody else was marked in the others.
        self._focus_until: Dict[Tuple[str, int], float] = {}
        self.on_video_ready: Optional[Callable[[Dict[str, Any]], None]] = None
        self.on_new_picture: Optional[Callable[[], None]] = None  # a new live picture is ready to be sent
        self.looks_per_sec = LOOKS_PER_SEC
        # A test (video lab, exam) keeps its alerts in a folder of its own: its cases must not touch those of the shop.
        of_the_shop = self.alerts_path.resolve() == self._data_dirs["alerts"].resolve()
        self.incidents = IncidentCaseManager(
            self._data_dirs["config"] if of_the_shop else self.alerts_path / "cases", self.alerts_path
        )
        for al in self.alerts_history:
            self.incidents.enrich_alert(al)
        self.on_verdict: Optional[Callable[[str, str], None]] = None  # staff judged an alert: its id and the new status
        self.on_alerts_gone: Optional[Callable[[List[str], bool], None]] = None  # their pictures are gone; True: deleted by hand
        self._deleted_alerts: Deque[str] = collections.deque(maxlen=50)
        self._saved_alerts = 0
        threading.Thread(target=self.clean_records, daemon=True, name="ghost-cleanup").start()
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
        self.camera_trials = CameraTrials(self._data_dirs["config"] / "camera_trials.json")
        self.zone_rules = ZoneRuleTracker()
        self.exit_rule = ExitWithoutCheckoutRule()
        self.hand_watch = HandWatch()
        self.hand_states = HandStates()
        self._waiting: List[PersonTrackState] = []  # somebody with an alert in `last_look`
        self._looked: Dict[str, float] = {}  # per camera: when its last analysed picture was taken
        # Per camera: how many pictures have been analysed. What is done in every second one only goes by this: with one count for
        # all of them, two cameras that take turns gave every closer look at far people to the same one.
        self._pictures: Dict[str, int] = {}
        self._frame_people: Optional[Tuple[Any, Any, Any, Any]] = None
        self._signal_trace: Optional[List[Dict[str, Any]]] = None  # set to [] by eval tooling only
        self._fall_trace: Optional[List[Dict[str, Any]]] = None  # set to [] by eval tooling only
        self.active_learner = ActiveLearningRecorder(self.alerts_path)
        self.adaptive_thr = AdaptiveThresholdController()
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
        self._last_frame_signals: List[Dict[str, Any]] = []
        self._encode_and_store(self._make_placeholder_frame("Kamera aciliyor..."), None, "")

    def set_telegram_muted_until(self, until_ts: float) -> None:
        self._telegram_muted_until = max(0.0, float(until_ts))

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

    def _open_queues(self) -> None:
        from multi_thief import ConcurrentVLMDispatcher

        n_cams = len(self.config.camera_entries())
        large_store = n_cams >= 12
        self.clip_queue = ClipRecorderQueue(
            max_workers=3 if large_store else 2,
            max_pending=16 if large_store else 8,
            max_writers=2 if large_store else 1,
        )
        self._vlm_dispatcher = ConcurrentVLMDispatcher(
            max_workers=8 if large_store else 6,
            max_queued=32 if large_store else 16,
        )
        self.event_bus = EventBusPublisher()
        self._queues_closed = False

    def _hide_private(self, camera_name: str, frame: np.ndarray) -> np.ndarray:
        """Black out the shop's privacy masks as soon as the picture arrives: nothing behind them is analysed, stored or sent."""
        polygons = self.zone_manager.privacy_polygons(camera_name)
        return apply_privacy_masks(frame, polygons) if polygons else frame

    def start(self) -> bool:
        if self.running:
            self.stop("Kamera aciliyor...")
        if self._queues_closed:  # started again: other cameras in the settings, a renewed licence
            self._open_queues()

        # One reader thread per camera. Inference is shared and round-robin.
        self.slots = []
        self._view_jpeg_cache.clear()
        with self._frame_lock:
            self._latest_jpeg = None
            self._latest_raw_frame = None
        cam_entries = list(self.config.camera_entries())
        n_cams = len(cam_entries)
        rtsp_count = sum(1 for src, _ in cam_entries if str(src).strip().lower().startswith("rtsp://"))
        auto_dual = (rtsp_count >= 4) or (os.environ.get("GHOST_DUAL_STREAM", "0").strip() == "1")
        # 50-camera RAM/CPU auto-tuning: keeps full 15s (9s pre + 6s post) clip buffer (~110 MB total across 50 cams)
        # while avoiding NVR SYN storms on startup
        if n_cams >= 24:
            eff_buf_fps = max(4, min(int(self.config.clip_fps), 5))
            eff_buf_q = 62
            eff_pre_sec = int(self.config.clip_pre_seconds)
            eff_pre_w = min(int(self.config.preprocess_max_width), 640)
        elif n_cams >= 12:
            eff_buf_fps = max(5, min(int(self.config.clip_fps), 6))
            eff_buf_q = 70
            eff_pre_sec = int(self.config.clip_pre_seconds)
            eff_pre_w = min(int(self.config.preprocess_max_width), 768)
        else:
            eff_buf_fps = int(self.config.clip_fps)
            eff_buf_q = 78
            eff_pre_sec = int(self.config.clip_pre_seconds)
            eff_pre_w = int(self.config.preprocess_max_width)
        for cam_idx, (source, name) in enumerate(cam_entries):
            cam = LegacyCameraAdapter(
                source,
                pre_seconds=eff_pre_sec,
                buffer_fps=eff_buf_fps,
                logger=self._logger,
                loop_file=False,
                compressed_buffer=True,
                buffer_jpeg_quality=eff_buf_q,
                frame_filter=partial(self._hide_private, name),
                auto_sub_stream=auto_dual,
            )
            cam.mirror = name in self.config.mirror_names()
            cam.start()
            if n_cams >= 12 and cam_idx + 1 < n_cams and str(source).strip().lower().startswith("rtsp://"):
                time.sleep(0.04)  # gentle stagger prevents 50-cam simultaneous NVR handshake burst
            pre = FramePreprocessor(
                max_width=eff_pre_w,
                enable_clahe=self.config.legacy_enhance,
                enable_denoise=self.config.denoise,
            )
            self.slots.append(CameraSlot(source=source, name=name, camera=cam, preprocessor=pre))
        self.camera = self.slots[0].camera if self.slots else None
        self.stats["camera_count"] = len(self.slots)
        self.stats["camera_names"] = [s.name for s in self.slots]

        self._logger.info("Motor baslatildi (v%s) | kameralar=%s", APP_VERSION, [s.name for s in self.slots])
        self.stats["tracker"] = self.slots[0].tracker.backend if self.slots else "iou"
        self.stats["tta_mode"] = self.config.tta_mode
        self.stats["nms_iou"] = self.config.nms_iou
        self.stats["conf_threshold"] = self.config.conf_threshold

        # Non-blocking AI model loading
        if self.model is None or self._loaded_model_path != self.config.model_path:
            self.stats["model_loaded"] = False
            threading.Thread(target=self._load_models_async, daemon=True).start()

        self.tracks.clear()
        self._lost_tracks.clear()
        self._waiting.clear()
        self._cues.clear()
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

    def stop(self, picture: str = "Izleme durdu") -> None:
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
        self._vlm_dispatcher.shutdown(wait=False)
        for slot in self.slots:
            slot.camera.stop()
        self.slots = []
        self.camera = None
        self.event_bus.close()
        self.clip_queue.stop()
        self._queues_closed = True
        self.stats["camera_connected"] = False
        self.stats["camera_count"] = 0
        self._encode_and_store(self._make_placeholder_frame(picture), None, "")  # the last picture of the camera would look live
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
        mirror_set = new_config.mirror_names()
        for slot in self.slots:
            want_m = slot.name in mirror_set
            if bool(slot.camera.mirror) != want_m:
                slot.camera.mirror = want_m
                if hasattr(slot.camera, "clear_ring_buffer"):
                    slot.camera.clear_ring_buffer()
                self._view_jpeg_cache.pop(slot.name, None)
        prof_key, prof_vals = resolve_performance_profile(new_config.performance_profile)
        prof_changed = (prof_key != self._profile_key)
        self._profile_key = prof_key
        self._heatmap_stride = int(prof_vals.get("heatmap_stride", 2))
        if prof_changed:
            self._load_aux_brains()
        self._sync_aux_stats()
        if self.alert_store is not None:
            self.alert_store.keep_for(new_config.retention_hours, new_config.confirmed_retention_days)
            self.alert_store.archive = bool(new_config.active_learning_enabled)
        self.stats["performance_profile"] = self._profile_key
        self.stats["focus_zoom_enabled"] = bool(new_config.focus_zoom_enabled)
        self.stats["fall_detection_enabled"] = bool(new_config.fall_detection_enabled)
        set_overlay_style(new_config.overlay_style)
        self.stats["heatmap_enabled"] = bool(new_config.heatmap_enabled)
        self.clip_checks.enabled = bool(new_config.clip_ai_enabled)
        if getattr(self, "staff_filter", None) is not None:
            self.staff_filter.configure(
                enabled=bool(getattr(new_config, "staff_uniform_enabled", False)),
                preset_color=str(getattr(new_config, "staff_uniform_color", "") or ""),
            )
        if getattr(self, "basket_filter", None) is not None:
            self.basket_filter.enabled = bool(getattr(new_config, "basket_filter_enabled", True))
            self.basket_filter.basket_color = str(getattr(new_config, "basket_color", "auto") or "auto").strip().lower()
        self.stats["camera_names"] = [n for _, n in new_config.camera_entries()]
        if restart_needed and self.running:
            self._logger.info("Ayar degisikligi ile kameralar yeniden baslatiliyor.")
            return self.start()
        return True

    def get_camera_names(self) -> List[str]:
        return [s.name for s in self.slots] if self.slots else [n for _, n in self.config.camera_entries()]

    def get_latest_jpeg(self, camera_name: Optional[str] = None) -> Optional[bytes]:
        """Combined view, or the full-size view of one camera (encoded only for cameras someone is watching)."""
        self._last_viewer_ts = time.monotonic()
        cam = (camera_name or "").strip()
        if cam and len(self.slots) > 1:
            index = next((i for i, s in enumerate(self.slots) if s.name == cam), -1)
            jpg, _ = self.get_camera_view_jpeg(index, max_width=0, quality=int(self.config.jpeg_quality))
            if jpg is not None:
                return jpg
        with self._frame_lock:
            return self._latest_jpeg

    def get_clean_jpeg(self, camera_name: Optional[str], max_width: int = 960) -> Optional[bytes]:
        """Newest camera frame without anything drawn into it."""
        self._last_viewer_ts = time.monotonic()
        slot = next((s for s in self.slots if s.name == camera_name), self.slots[0] if self.slots and not camera_name else None)
        if slot is None or not slot.camera.connected:
            return None
        with slot.camera.lock:
            frame = slot.camera.frame
        if frame is None:
            return None
        jpg = fast_imencode_jpeg(self._cap_preview(frame, max_width), 85)
        return jpg if jpg is not None else None

    def get_camera_view_jpeg(self, index: int, max_width: int = 640, quality: int = 70) -> Tuple[Optional[bytes], int]:
        """JPEG of one camera's latest drawn live view, encoded on request (cached per drawn frame).

        `max_width=0` keeps the view's own size.
        """
        self._last_viewer_ts = time.monotonic()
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
        jpg = fast_imencode_jpeg(view, quality)
        if jpg is None:
            return None, -1
        self._view_jpeg_cache[(index, max_width)] = (seq, jpg)
        return jpg, seq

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

    def _turn_to(self, slot: CameraSlot) -> None:
        """What is known about the people in this camera. Their numbers start at 1 in every one."""
        self.tracks, self._lost_tracks, self.fall_detector = slot.tracks, slot.lost_tracks, slot.fall_detector
        self.camera = slot.camera
        self._active_scene = slot.scene
        self._active_camera_name = slot.name
        self._active_propagator = slot.propagator
        self._last_candidate_ms = 0.0

    def _run_analysis(
        self, slot: CameraSlot, raw: np.ndarray, work_frame: np.ndarray, now_loop: float, view_seq: Optional[int] = None
    ) -> None:
        """Network stage for one frame: single-net detection + full per-person analysis.

        `view_seq` is the slot's drawn sequence at hand-off; the annotated result is shown only if no
        newer preview frame was drawn meanwhile (otherwise the live view would jump back in time)."""
        from fast_backend import predict

        t_net0 = time.perf_counter()
        self._turn_to(slot)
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
            self._turn_to(slot)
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

    def _target_preview_fps(self) -> float:
        """Adaptive dashboard preview FPS cap (20 single, 15 small multi, 10 for 16+ cams, 8 for 32+ cams)."""
        env = os.environ.get("GHOST_PREVIEW_FPS", "").strip()
        if env:
            try:
                return max(5.0, min(60.0, float(env)))
            except ValueError:
                pass
        n = len(self.slots)
        if n >= 32:
            return 8.0
        if n >= 16:
            return 10.0
        return 15.0 if n > 1 else 20.0

    def _render_loop(self) -> None:
        """Consumer stage: JPEG encoding off inference thread, capped to smooth adaptive preview FPS."""
        while self.running:
            item = self._render_queue.get_latest(timeout=0.05)
            if item is None:
                continue
            now_r = time.perf_counter()
            min_gap = 1.0 / max(5.0, self._target_preview_fps())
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
                    "hw_decode": bool(getattr(s.camera, "hw_decode_active", False)),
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
            now_mono = time.monotonic()
            viewer_active = (now_mono - getattr(self, "_last_viewer_ts", now_mono)) <= 5.0
            stats_due = (now_mono - getattr(self, "_last_stats_refresh_ts", 0.0)) >= 0.50

            self.stats["camera_count"] = len(self.slots)
            self.stats["camera_connected"] = any(slot.camera.connected for slot in self.slots)
            if stats_due:
                self._last_stats_refresh_ts = now_mono
                self.stats["camera_statuses"] = self.get_camera_statuses()
                self.stats["visitors_today"] = len(self._seen_visitors_today)
                self.stats["vlm_calls_today"] = int(getattr(self.vlm_verifier, "calls_today", 0) or 0)
                self.stats["vlm_no_answer"] = str(getattr(self.vlm_verifier, "no_answer", "") or "")
                self.stats["active_tracks_total"] = sum(len(s.tracks) for s in self.slots)
                self.stats["recording_clips"] = self.clip_queue.active_count
                self.stats["clip_queue_pending"] = self.clip_queue.pending_count
                self.stats["clip_ai"] = self.clip_checks.state
                self.stats["hardware_telemetry"] = self.load_balancer.sample()
                self.stats["watchdog_reconnects"] = self.watchdog.summary()["total_reconnects"]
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

            # On 1-4 cameras (non-eco), analyze at 8-10 FPS (100-125ms resolution) so ultra-fast 0.25s grabs/tucks
            # span multiple crisp frames; 5-50 camera stores stay on `looks_per_sec` + priority scheduler.
            n_slots = len(self.slots)
            eff_looks = (
                max(self.looks_per_sec, 10.0)
                if (n_slots <= 2 and self._profile_key != "eco")
                else (max(self.looks_per_sec, 8.0) if (n_slots <= 4 and self._profile_key != "eco") else self.looks_per_sec)
            )
            step = max(1, int(self.config.process_every_n), round(30.0 / eff_looks))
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

                preview = self._cap_preview(frame, 960)
                if preview is frame:
                    preview = frame.copy()  # the camera's own picture stays clean for the zone editor and the hand close-ups

                draw_due = viewer_active or (now_mono - getattr(slot, "_last_draw_mono", -1e9)) >= 1.0

                if multi_mode:
                    # Enterprise Priority Scheduler: classify camera into alert/active/idle in <0.15 ms.
                    # NEVER copy preview or run guards/CLAHE here; wait until select_batch() actually picks this camera!
                    tier = self.cam_scheduler.observe_frame(slot.name, preview, now_loop, person_count=slot.person_count)
                    if hasattr(slot.camera, "set_activity_hint"):
                        slot.camera.set_activity_hint(slot.person_count > 0 or str(tier) != "idle", now=now_loop)
                    if draw_due:
                        setattr(slot, "_last_draw_mono", now_mono)
                        self._draw_live_view(slot, frame, preview, now_loop, viewer_active=viewer_active)
                    preview_counter += 1
                    if not updated_cam_name:
                        updated_cam_name = slot.name
                    if not self._analysis_busy:
                        multi_cam_ready.append((slot.name, (slot, frame, preview)))
                    continue
                else:
                    is_fair_turn = (len(self.slots) == 1) or (slot is oldest_slot)
                    due = look_due(slot.last_analyzed_ts, now_loop, step / 30.0) if own_thread else slot.frame_idx % step == 0
                    want_analyze = (chosen_due is None) and is_fair_turn and not self._analysis_busy and due

                if not want_analyze:
                    if draw_due:
                        setattr(slot, "_last_draw_mono", now_mono)
                        self._draw_live_view(slot, frame, preview, now_loop, viewer_active=viewer_active)
                    preview_counter += 1
                    if not updated_cam_name:
                        updated_cam_name = slot.name
                    continue

                # Single-camera idle fast path: run lightweight motion gate BEFORE copying frame & full-frame CLAHE
                if not self._has_motion(preview, slot):
                    if hasattr(slot.camera, "set_activity_hint"):
                        slot.camera.set_activity_hint(False, now=now_loop)
                    slot.last_analyzed_ts = looked(slot.last_analyzed_ts, now_loop, step / 30.0)
                    slot.propagator.clear()
                    slot.person_count = 0
                    if draw_due:
                        setattr(slot, "_last_draw_mono", now_mono)
                        self._draw_live_view(slot, frame, preview, now_loop, viewer_active=viewer_active)
                    preview_counter += 1
                    updated_cam_name = slot.name
                    # Still check tamper/angle/fire at 1 Hz in empty rooms so sabotage or fire is never missed
                    if (now_mono - getattr(slot, "_last_idle_guard_ts", -1e9)) >= 1.0:
                        setattr(slot, "_last_idle_guard_ts", now_mono)
                        self._run_frame_guards(slot, preview, now_loop)
                    continue

                if hasattr(slot.camera, "set_activity_hint"):
                    slot.camera.set_activity_hint(True, now=now_loop)
                work_frame = preview.copy()
                slot.propagator.note_frame(preview, now_loop)
                if draw_due:
                    setattr(slot, "_last_draw_mono", now_mono)
                    self._draw_live_view(slot, frame, preview, now_loop, viewer_active=viewer_active)
                preview_counter += 1
                if (now_mono - getattr(slot, "_last_guard_ts", -1e9)) >= 0.50:
                    setattr(slot, "_last_guard_ts", now_mono)
                    self._run_frame_guards(slot, work_frame, now_loop)
                work_frame, low_light_on, _ = enhance_low_light_if_needed(
                    work_frame, enabled=bool(self.config.auto_low_light)
                )
                self.stats["low_light_active"] = bool(low_light_on)
                updated_cam_name = slot.name
                slot.last_analyzed_ts = looked(slot.last_analyzed_ts, now_loop, step / 30.0)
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

                max_b = recommended_batch_size(len(self.slots), str(self.stats.get("infer_backend", ""))) if own_thread else 1
                picked = self.cam_scheduler.select_batch(multi_cam_ready, now_loop, max_batch=max_b)
                batch_jobs: List[Tuple[CameraSlot, np.ndarray, np.ndarray, float, Optional[int]]] = []
                for _, (sl_b, raw_b, prev_b) in picked:
                    wf_b = prev_b.copy()
                    sl_b.propagator.note_frame(prev_b, now_loop)
                    if (now_mono - getattr(sl_b, "_last_guard_ts", -1e9)) >= 0.50:
                        setattr(sl_b, "_last_guard_ts", now_mono)
                        self._run_frame_guards(sl_b, wf_b, now_loop)
                    wf_b, low_light_on, _ = enhance_low_light_if_needed(
                        wf_b, enabled=bool(self.config.auto_low_light)
                    )
                    self.stats["low_light_active"] = bool(low_light_on)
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
            if stats_due:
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

            # Encode only when some view actually changed; throttle to 1 FPS when headless (no UI viewer)
            view_seq_sum = sum(s.drawn_seq for s in self.slots)
            if view_seq_sum != last_view_seq_sum:
                if viewer_active or (now_mono - getattr(self, "_last_headless_render_ts", 0.0)) >= 1.0:
                    last_view_seq_sum = view_seq_sum
                    if not viewer_active:
                        self._last_headless_render_ts = now_mono
                    self._submit_render(self._compose_views(), None, updated_cam_name)
                else:
                    time.sleep(0.002)
            else:
                time.sleep(0.001)

    def _run_frame_guards(self, slot: CameraSlot, work_frame: np.ndarray, now_loop: float) -> None:
        """Run fire and after-hours safety guards without mutating `work_frame`."""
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

    def _draw_live_view(
        self,
        slot: CameraSlot,
        frame: np.ndarray,
        preview: np.ndarray,
        now: float,
        *,
        viewer_active: bool = True,
    ) -> None:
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
            if item.get("group") == "crowd" or item.get("crowd_visual"):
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
        if viewer_active and self.config.focus_zoom_enabled and carried:
            render_best_dual_hand_zooms(raw_frame=frame, annotated=preview, items=carried, now=now)
        slot.last_view = preview
        slot.drawn_seq += 1

    def _encode_and_store(self, annotated: np.ndarray, raw: Optional[np.ndarray], updated_cam: str = "") -> None:
        t0 = time.perf_counter()
        jpg = fast_imencode_jpeg(annotated, int(self.config.jpeg_quality))

        jpeg_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self.stats["stage_ms"]["jpeg"] = jpeg_ms
        if jpg is not None:
            with self._frame_lock:
                self._latest_jpeg = jpg
                if raw is not None:
                    self._latest_raw_frame = raw
            if self.on_new_picture is not None:
                self.on_new_picture()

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
        self._pictures[self._active_camera_name] = self._pictures.get(self._active_camera_name, 0) + 1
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
