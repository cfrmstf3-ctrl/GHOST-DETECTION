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
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from active_learning import ActiveLearningRecorder
from alarm_gate import (
    CAND_BAG,
    CAND_MM,
    CAND_RULE,
    CAND_VISUAL_HIT,
    CAND_VISUAL_SUSTAINED,
    CONFIRM_DELAY_SEC,
    GENERATOR_SENSITIVITY,
    AlarmGate,
    derived_bits,
    make_row,
    window_features,
)
from alarm_gate import R as GATE_ROW
from app_storage import (
    APP_VERSION,
    ensure_data_dirs,
    get_engine_logger,
    redact_secrets,
    send_email_alert_async,
    send_telegram_alert_async,
)
from body_intake_rule import (
    ALERT_MESSAGE,
    expand_box_2x,
    should_use_pose_rule,
)
from camera_adapter import LegacyCameraAdapter
from decision_engine import AdaptiveThresholdController, ZoneMaskManager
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
    SENTINEL_ALERT_MESSAGE,
    SENTINEL_CROP,
    SENTINEL_INTERVAL_SEC,
    TEMPORAL_DIRECT_ENABLED,
    TEMPORAL_DIRECT_THRESHOLD,
    TEMPORAL_EVAL_EVERY,
    MOTION_PROBE_SEC,
    PERSON_HOLD_SEC,
    THEFT_CONF_FLOOR,
    CameraSlot,
    DetectorConfig,
    IoUTracker,
    PersonTracker,
    PersonTrackState,
    StoreScene,
)
from evidence_pipeline import (
    build_signal_timeline,
    cap_preview,
    compose_slot_views,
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
from garment_parser import (
    COCO_BAG_CLASSES,
    COCO_RETAIL_ITEMS,
    parse_garment_zones,
)
from incident_manager import IncidentCaseManager, compute_torso_signature
from multimodal_head import MultimodalActionHead
from native_accel import native_backend_info
from ops_runtime import ClipRecorderQueue, EventBusPublisher, HardwareLoadBalancer, RamVideoRingBuffer, StreamWatchdog
from overlay_renderer import draw_crowd_person, draw_person_overlay
from pipeline_utils import (
    AsyncTaskWorker,
    FramePreprocessor,
    LatestFrameQueue,
)
from skeleton_stgcn import SkeletonActionClassifier
from skeleton_temporal import SkeletonGraphTemporalScorer
from gesture_vocab import episode_of
from pose_sequence import WRIST_CONF_MIN, pose_sequence_of
from smart_analytics import (
    FALL_ALERT_MESSAGE,
    FallDetector,
    StoreHeatmap,
    compute_focus_point,
    highlight_body_evidence,
    render_dual_hand_zooms,
    render_oxania_focus_zoom,
    resolve_performance_profile,
)
from store_calibrator import StoreAutoCalibrator
from zone_rules import ZONE_EVENT_TYPES, ZoneRuleTracker, apply_privacy_masks

# Prevent 30-second FFmpeg RTSP hangs on old CCTV DVRs
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;4000000|max_delay;500000")

# Crowd scan person detector (YOLO26n, COCO). Low threshold: a box must also show up in two scans.
CROWD_MODEL_NAME = "yolo26n.pt"
CROWD_CONF = 0.10
CROWD_COAST_SEC = 0.8
CROWD_REST_FACTOR = 4.0  # rest 4x the scan's own cost: at most ~20% of analysis time
CROWD_MAX_REST_SEC = 4.0
# Person-zoom pose input (h, w): portrait, like a padded person crop. See _ensure_refine_model.
REFINE_HW = (384, 224)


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
        self._camera_jpegs_seq: Dict[str, int] = {}  # slot name -> drawn_seq last encoded (skip re-encode)
        self._view_jpeg_cache: Dict[int, Tuple[int, bytes]] = {}
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._last_jpeg_ts: float = 0.0
        self._active_recordings = 0
        self._render_queue: LatestFrameQueue[Tuple[np.ndarray, Optional[np.ndarray], str]] = LatestFrameQueue()
        self._render_thread: Optional[threading.Thread] = None
        self._io_worker = AsyncTaskWorker(maxsize=64)
        self._temporal_worker = AsyncTaskWorker(maxsize=4)
        self._temporal_inflight: set[int] = set()
        self._sentinel_inflight: set[int] = set()
        self._temporal_lock = threading.Lock()
        self._async_temporal = True
        self.clip_queue = ClipRecorderQueue(max_workers=2, max_pending=8)
        self._candidate_obj_model: Any = None
        self._candidate_obj_lock = threading.Lock()
        self._shop_crop_model: Any = None
        self._refine_model: Any = None
        self._live_model_src: str = ""
        self._shop_crop_lock = threading.Lock()
        self._last_stage_log_ts: float = 0.0
        self._last_candidate_ms: float = 0.0
        self._active_propagator: Optional[LightweightBoxPropagator] = None
        self._active_slot: Optional[CameraSlot] = None
        # Live view runs in its own thread at camera FPS (capped); the network never blocks it.
        self._display_thread: Optional[threading.Thread] = None
        self._display_overlays = False
        self._display_fps = 30.0
        self._frame_event = threading.Event()
        self._lost_tracks: Dict[int, PersonTrackState] = {}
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
            "stage_ms": {"oku": 0.0, "tek_ag": 0.0, "aday_ag": 0.0, "kalabalik": 0.0, "jpeg": 0.0},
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
        self._crowd_px = self._crowd_scan_px(prof_vals)
        self._crowd_models: Dict[Tuple[int, int], Any] = {}
        self._crowd_failed = False
        self._cam_last_alert_ts: Dict[str, float] = {}  # camera name -> last alert time (drives the live grid alarm glow)
        self.fall_detector = FallDetector(still_confirm_sec=3.2, cooldown_sec=45.0)
        self.heatmap = StoreHeatmap(grid_w=64, grid_h=36, decay=0.996)
        self._focus_until: Dict[int, float] = {}
        # Cascade: high-recall raw candidates -> learned alarm gate (models/alarm_gate.json).
        # Without the model file the engine keeps the classic immediate-alarm behaviour.
        self.alarm_gate: Optional[AlarmGate] = None
        if os.environ.get("GHOST_ALARM_GATE", "1").strip() != "0":
            self.alarm_gate = AlarmGate.load(Path(__file__).resolve().parent / "models" / "alarm_gate.json")
        # Offline tools: called with (track_id, row) for every analysed person (see alarm_gate.make_row).
        self.row_sink: Optional[Callable[[int, np.ndarray], None]] = None
        self._force_generator = False
        self._cooldown_floor = 20.0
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
        self.zone_rules = ZoneRuleTracker()
        # (track ids, boxes, keypoints, keypoint confidences) of the frame analysed last
        self._frame_people: Optional[Tuple[Any, Any, Any, Any]] = None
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

    def _ensure_candidate_obj_model(self) -> None:
        with self._candidate_obj_lock:
            if self._candidate_obj_model is None:
                try:
                    from fast_backend import load_yolo

                    self._candidate_obj_model, _, bk, _ = load_yolo(self.config.object_model_path, target_imgsz=256)
                    self._logger.info("Aday 2. ag (256px) yuklendi: %s", bk)
                except Exception as exc:
                    self._logger.warning("Aday 2. ag yuklenemedi: %s", exc)
                    self._candidate_obj_model = False

    def _ensure_refine_model(self) -> Any:
        """Pose net for the person-zoom crops, compiled portrait (REFINE_HW): a padded person crop is
        ~2:1 tall, so a square input is half grey padding. Measured on 196 real crops from 30
        labelled clips: same arm-keypoint confidence as the 448 square (4.55 vs 4.54), wrist within
        2.8% of crop height (p90), 19.7 ms instead of 40 ms. None -> callers use the live model."""
        if self._refine_model is None:
            with self._shop_crop_lock:
                if self._refine_model is None:
                    try:
                        from fast_backend import load_yolo

                        m = load_yolo(self._live_model_src or self.config.model_path, target_hw=REFINE_HW)[0]
                        self._refine_model = m if getattr(m, "task", "") == "pose" else False
                    except Exception as exc:
                        self._logger.warning("Yakinlastirma poz agi yuklenemedi (canli ag kullanilacak): %s", exc)
                        self._refine_model = False
        return self._refine_model or None

    def _ensure_shop_crop_model(self) -> None:
        with self._shop_crop_lock:
            if self._shop_crop_model is None:
                try:
                    from fast_backend import load_yolo

                    self._shop_crop_model, _, bk, _ = load_yolo("shoplifting_model.pt", target_imgsz=256)
                    self._logger.info("Kucuk/uzak kisi shoplifting 2x kirpinti modeli yuklendi: %s", bk)
                except Exception as exc:
                    self._logger.warning("Shoplifting 2x kirpinti modeli yuklenemedi: %s", exc)
                    self._shop_crop_model = False

    def _preload_stage2(self, delay_sec: float = 3.0) -> None:
        """Load the candidate-stage models shortly after start instead of at the first suspicious move.

        Loading them on demand (sklearn/scipy imports + OpenVINO compiles, ~1.5 s) froze the whole
        process -- live view included -- exactly while a theft was happening. Skipped in 'eco'.
        """
        t0 = time.time()
        while self.running and (self.model is None or (time.time() - t0) < delay_sec):
            time.sleep(0.2)
        if not self.running or self._profile_key == "eco":
            return
        try:
            if not self._aux_loaded_once:
                with self._aux_lock:
                    if not self._aux_loaded_once:
                        self._load_aux_brains()
                        self._sync_aux_stats()
                        self._aux_loaded_once = True
            self._ensure_refine_model()
            self._ensure_candidate_obj_model()
            self._ensure_shop_crop_model()
            self._logger.info("2. asama modelleri onceden yuklendi (ilk supheli harekette donma olmaz).")
        except Exception as exc:
            self._logger.warning("2. asama on yukleme hatasi: %s", exc)

    # ------------------------------------------------------------------
    # Crowd scan: people too small for the pose network (5-15% of frame height)
    # ------------------------------------------------------------------
    @staticmethod
    def _crowd_scan_px(prof_vals: Dict[str, Any]) -> int:
        env = os.environ.get("GHOST_CROWD_SCAN_PX", "").strip()
        if env.isdigit():
            return int(env)
        return int(prof_vals.get("crowd_scan_px", 1280) or 0)

    def _crowd_model_for(self, raw_h: int, raw_w: int) -> Any:
        """Person detector compiled for this camera's aspect ratio (no grey padding to compute:
        1280x736 costs ~40% of a 1280x1280 square on a 16:9 camera)."""
        px = int(self._crowd_px)
        if px <= 0 or self._crowd_failed or raw_h <= 0 or raw_w <= 0:
            return None
        # Never upscale: a 640x480 camera is scanned at 640 (upscaling adds cost, not detail).
        px = min(px, max(320, int(np.ceil(max(raw_h, raw_w) / 32.0)) * 32))
        if raw_w >= raw_h:
            hw = (max(32, int(np.ceil(px * raw_h / float(raw_w) / 32.0)) * 32), px)
        else:
            hw = (px, max(32, int(np.ceil(px * raw_w / float(raw_h) / 32.0)) * 32))
        model = self._crowd_models.get(hw)
        if model is None:
            try:
                from fast_backend import load_yolo

                model = load_yolo(CROWD_MODEL_NAME, target_hw=hw)[0]
                self._crowd_models[hw] = model
                self._logger.info("Kalabalik taramasi hazir: %s, giris %dx%d", CROWD_MODEL_NAME, hw[1], hw[0])
            except Exception as exc:
                self._crowd_failed = True
                self._logger.warning("Kalabalik taramasi kapatildi (model yok): %s", exc)
                return None
        return model

    def _crowd_scan(
        self,
        slot: CameraSlot,
        raw: np.ndarray,
        work: np.ndarray,
        pose_result: Any,
        now: float,
    ) -> Optional[List[Tuple[int, int, int, int]]]:
        """People the pose network missed, in work-frame pixels. None = no scan this tick.

        Runs often while the scene has such people, otherwise once a second to look. It never takes more
        than about a fifth of the time: on a busy PC one scan costs as much as several behaviour analyses,
        and only those raise alarms.
        With 3+ cameras each camera gets an analysis tick only every few seconds, so "every tick" would
        double the cost of every tick; there the scan runs once per 0.75 s x cameras per camera. These
        people are counted and drawn only (no behaviour analysis), so alarms do not depend on it.
        """
        n_cams = len(self.slots)
        hot = now < slot.crowd_hot_until and n_cams <= 2
        if now < (slot.crowd_rest_until if hot else slot.crowd_next_ts):
            return None
        src = raw if (raw is not None and raw.size > 0) else work
        rh, rw = src.shape[:2]
        model = self._crowd_model_for(rh, rw)
        if model is None:
            return None
        t0 = time.perf_counter()
        try:
            res = model.predict(src, imgsz=max(model.input_h, model.input_w), conf=CROWD_CONF, iou=0.50, classes=[0])[0]
        except Exception as exc:
            self._logger.debug("Kalabalik taramasi hatasi: %s", exc)
            return None
        cost = time.perf_counter() - t0
        slot.crowd_rest_until = now + cost + min(CROWD_MAX_REST_SEC, CROWD_REST_FACTOR * cost)
        slot.crowd_next_ts = max(slot.crowd_rest_until, now + (1.0 if n_cams <= 2 else 0.75 * n_cams))
        fh, fw = work.shape[:2]
        sx, sy = fw / float(max(1, rw)), fh / float(max(1, rh))
        pose_boxes: List[Tuple[float, float, float, float]] = []
        if pose_result is not None and pose_result.boxes is not None and len(pose_result.boxes) > 0:
            pose_boxes = [tuple(float(v) for v in b) for b in pose_result.boxes.xyxy.cpu().numpy()]
        extras: List[Tuple[int, int, int, int]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            for b in res.boxes.xyxy.cpu().numpy():
                cb = (float(b[0]) * sx, float(b[1]) * sy, float(b[2]) * sx, float(b[3]) * sy)
                if (cb[3] - cb[1]) < 8.0:
                    continue
                ccx, ccy = 0.5 * (cb[0] + cb[2]), 0.5 * (cb[1] + cb[3])
                if any(
                    IoUTracker._iou(cb, pb) >= 0.25 or (pb[0] <= ccx <= pb[2] and pb[1] <= ccy <= pb[3])
                    for pb in pose_boxes
                ):
                    continue
                extras.append((int(cb[0]), int(cb[1]), int(cb[2]), int(cb[3])))
        if extras:
            slot.crowd_hot_until = max(now + 3.0, slot.crowd_rest_until + 1.0)
        return extras

    def _crowd_publish(
        self,
        slot: CameraSlot,
        extras: Optional[List[Tuple[int, int, int, int]]],
        frame_shape: Tuple[int, int],
        pose_count: int,
        now: float,
    ) -> None:
        """Track crowd-scan people and hand them to the live view, people count and heatmap.

        Tracked only (box, ID, heatmap): too few pixels for a reliable skeleton, so no behaviour
        analysis. A person is shown once seen in two scans, so a one-off false box never appears.
        """
        if extras is None:
            return
        arr = np.asarray(extras, dtype=np.float32).reshape(-1, 4)
        ids = slot.crowd_tracker.assign(arr)
        alive = slot.crowd_tracker.alive_ids()
        hits = {t: n for t, n in slot.crowd_hits.items() if t in alive}
        last = {t: v for t, v in slot.crowd_last.items() if t in alive}
        for cid, box in zip(ids, extras):
            cid = int(cid)
            hits[cid] = hits.get(cid, 0) + 1
            last[cid] = (box, now)
        coast = CROWD_COAST_SEC + max(0.0, slot.crowd_rest_until - now)
        items: List[Dict[str, Any]] = []
        shown_boxes: List[Tuple[int, int, int, int]] = []
        for cid, n in hits.items():
            box, seen_ts = last[cid]
            # Confirmed people missed by one scan keep their last box briefly instead of blinking out.
            if n < 2 or (now - seen_ts) > coast:
                continue
            if seen_ts == now:
                shown_boxes.append(box)
            items.append(
                {
                    # Negative keys: crowd IDs never collide with analysed people's IDs.
                    "track_id": -cid,
                    "bbox": box,
                    "label": f"K{cid}",
                    "hold": coast,  # scans are spaced out on a slow PC: stay visible until the next one
                    "color": (90, 200, 120),
                    "confirmed": False,
                    "overlay": {"activity": "", "status": f"K{cid}", "state": "normal", "kps": None, "kcf": None, "pocket": None},
                }
            )
        slot.crowd_hits = hits
        slot.crowd_last = last
        slot.crowd_count = len(items)
        slot.propagator.update(items, now, group="crowd")
        if shown_boxes:
            self.heatmap.update(slot.name, shown_boxes, frame_shape, apply_decay=(pose_count == 0))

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
        if self._cand_sens() <= 0.55:
            eff_thr = min(0.85, base_thr + 0.08)
        elif self._cand_sens() >= 0.75:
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

    def _cand_sens(self) -> float:
        """Sensitivity used to generate raw alarm candidates.

        With the learned gate the candidates are always generated with the high-recall settings and
        the user's sensitivity moves only the gate threshold.
        """
        if self.alarm_gate is not None or self._force_generator:
            return GENERATOR_SENSITIVITY
        return float(self.config.sensitivity)

    def _gate_decide(self, state: PersonTrackState, now: float) -> Optional[float]:
        """Decide a held candidate once its confirmation second has passed.

        Returns the gate probability when the alarm is confirmed (the caller emits it and clears the
        pending candidate); a rejected candidate is dropped and the hand rule may fire again.
        """
        gate = self.alarm_gate
        pend = state.gate_pending
        if gate is None or pend is None or now < float(pend["t"]) + CONFIRM_DELAY_SEC:
            return None
        try:
            x = window_features(state.gate_hist.array(), float(pend["t"]), int(pend["bits"]), state.gate_hist.first_t)
            p = gate.prob(x)
        except Exception as exc:
            self._logger.warning("Alarm kapisi hesaplanamadi: %s", exc)
            p = 1.0  # fail open: never lose an alarm to a gate error
        if p >= gate.threshold_for(float(self.config.sensitivity)):
            return float(p)
        state.gate_pending = None
        if int(pend["bits"]) & CAND_RULE:
            state.intake.last_alert_ts = -1e9
        return None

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
            refine_model = self._ensure_refine_model() or self.model
            res = predict(refine_model, [crop], REFINE_HW[0], 0.20, self._infer_half, iou=0.50, agnostic_nms=True)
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

    def add_shelf_polygon(self, camera_name: str, points: List[Tuple[float, float]]) -> int:
        """Append one more shelf run to the camera; an old rectangle is kept as a polygon. Returns the run count."""
        if len(points) < 3:
            return len(shelf_polygons_norm(self.shelves.get((camera_name or "").strip() or "Kamera 1")))
        name = (camera_name or "").strip() or "Kamera 1"
        old = self.shelves.get(name)
        runs = shelf_polygons_norm(old)
        if not runs and isinstance(old, (list, tuple)) and len(old) == 4:
            x1, y1, x2, y2 = (float(v) for v in old)
            runs = [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]
        self.set_shelf_polygons(name, [*runs, points])
        return len(runs) + 1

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

    def shelf_polygon_pixels(self, camera_name: str, fw: int, fh: int) -> Optional[np.ndarray]:
        return shelf_polygon_pixels(self.shelves, camera_name, fw, fh)

    def shelf_polygons_pixels(self, camera_name: str, fw: int, fh: int) -> List[np.ndarray]:
        return shelf_polygons_pixels(self.shelves, camera_name, fw, fh)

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
            # OpenCV work here is small (resize, crops, JPEG); 2 threads keep it from fighting the network.
            cv2.setNumThreads(2)
            from fast_backend import load_yolo, predict, resolve_weights

            # Single live network at imgsz=320 (OpenVINO LATENCY, single stream, threads = cores - 1).
            # Heavy aux models (seg, obj, temporal, ST-GCN, multimodal) are NOT loaded at startup.
            target_sz = int(self.config.imgsz or 320)
            chosen_path = self.config.model_path
            # The admin video lab tracks people with the pose net (boxes, skeleton, zoom). A saved
            # shoplifting classifier has no keypoints, so live view looks like tracking is off.
            # That classifier stays the second-stage crop; it must not replace the person tracker.
            if str(self.config.mode).lower() == "custom" or Path(str(chosen_path)).name.lower().startswith("shoplifting"):
                self._logger.info(
                    "Canli izleme poz agina alindi (kisi takibi ve yakinlastirma). Hirsizlik modeli 2. asamada."
                )
                chosen_path = "yolo26n-pose.pt"
                self.config.mode = "pose"
            _, chk_bk, _ = resolve_weights(chosen_path, target_imgsz=target_sz)
            if chk_bk == "missing":
                for fb in ("yolo26n-pose.pt", "shoplifting_model.pt"):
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
            self._live_model_src = chosen_path
            self._refine_model = None
            dummy = np.zeros((target_sz, target_sz, 3), dtype=np.uint8)
            t_w = time.perf_counter()
            predict(self.model, [dummy], target_sz, 0.35, self._infer_half)
            warm_ms = (time.perf_counter() - t_w) * 1000.0
            self.stats["model_loaded"] = True
            self.stats["model_name"] = Path(loaded).name
            self.stats["infer_backend"] = f"{backend}-{target_sz}"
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
        """Run the object model on a candidate's lower-body context, including the hand trajectory."""
        t0 = time.perf_counter()
        if wrist_xy is None:
            return {"phone": False, "bag_box": None, "item_found": False, "item_box": None, "ms": 0.0}
        self._ensure_candidate_obj_model()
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
        # Only a confident phone IN the hand counts as "the shopper's phone". Small boxed products on a
        # shelf are often scored as low-confidence phones and must never silence an episode.
        phone_reach = max(28.0, 0.35 * bw)
        try:
            target_cls = sorted(COCO_RETAIL_ITEMS | {COCO_CELL_PHONE})
            res = self._candidate_obj_model.predict(crop, imgsz=256, conf=0.18, classes=target_cls, verbose=False)
            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                oxy = res[0].boxes.xyxy.cpu().numpy()
                ocf = res[0].boxes.conf.cpu().numpy()
                ocl = res[0].boxes.cls.cpu().numpy().astype(int)
                best_bag_conf = 0.0
                best_item_conf = 0.0
                for ob, cf, ol in zip(oxy, ocf, ocl):
                    if int(ol) == COCO_CELL_PHONE:
                        if float(cf) >= 0.40:
                            px1, py1 = int(ob[0]) + cx1, int(ob[1]) + cy1
                            px2, py2 = int(ob[2]) + cx1, int(ob[3]) + cy1
                            pdx = max(px1 - wx, 0, wx - px2)
                            pdy = max(py1 - wy, 0, wy - py2)
                            if float(np.hypot(pdx, pdy)) <= phone_reach:
                                phone_found = True
                    elif int(ol) in COCO_BAG_CLASSES and float(cf) > best_bag_conf:
                        best_bag_conf = float(cf)
                        bag_box = (int(ob[0]) + cx1, int(ob[1]) + cy1, int(ob[2]) + cx1, int(ob[3]) + cy1)
                    elif int(ol) in COCO_RETAIL_ITEMS and float(cf) >= 0.28:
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
        return {"phone": phone_found, "bag_box": bag_box, "item_found": item_box is not None, "item_box": item_box, "ms": ms}

    def _sentinel_step(
        self,
        state: PersonTrackState,
        hi_frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        sx_hi: float,
        sy_hi: float,
        now: float,
    ) -> None:
        """Feed one person's whole-body crop to the temporal sentinel and score it off the hot path.

        Runs for every tracked person (not only ones another signal already flagged), every
        SENTINEL_INTERVAL_SEC, on the background temporal worker; results land in state.sentinel_probs.
        """
        if not self._aux_loaded_once:  # live: already preloaded ~3 s after start, so this never stalls
            with self._aux_lock:
                if not self._aux_loaded_once:
                    self._load_aux_brains()
                    self._sync_aux_stats()
                    self._aux_loaded_once = True
        tv = self.temporal_verifier
        if tv is None or not getattr(tv, "available", False):
            return
        rh, rw = hi_frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = float(x2 - x1), float(y2 - y1)
        if SENTINEL_CROP == "live2x":
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            ex1, ey1, ex2, ey2 = cx - bw, cy - bh, cx + bw, cy + bh
        else:  # the padding the model was trained with
            ex1, ey1, ex2, ey2 = x1 - 0.20 * bw, y1 - 0.14 * bh, x2 + 0.20 * bw, y2 + 0.14 * bh
        hx1, hy1 = max(0, int(ex1 * sx_hi)), max(0, int(ey1 * sy_hi))
        hx2, hy2 = min(rw, int(ex2 * sx_hi)), min(rh, int(ey2 * sy_hi))
        if hx2 - hx1 < 12 or hy2 - hy1 < 24:
            return
        state.sentinel_tube.append(cv2.resize(hi_frame[hy1:hy2, hx1:hx2], (112, 112), interpolation=cv2.INTER_AREA))
        if len(state.sentinel_tube) < 16 or (now - state.sentinel_ts) < SENTINEL_INTERVAL_SEC:
            return
        tid = int(state.track_id)
        with self._temporal_lock:
            if tid in self._sentinel_inflight:
                return
            self._sentinel_inflight.add(tid)
        state.sentinel_ts = now
        tube = list(state.sentinel_tube)
        if not self._temporal_worker._running:
            self._temporal_worker.start()

        def _job() -> None:
            try:
                res = tv.predict_with_embedding(tube, use_tta=False)
                if res is not None:
                    state.sentinel_probs.append(float(res[1]))
            except Exception as exc:
                self._logger.debug("Zamansal nobetci hatasi: %s", exc)
            finally:
                with self._temporal_lock:
                    self._sentinel_inflight.discard(tid)

        if not self._temporal_worker.submit(_job):
            with self._temporal_lock:
                self._sentinel_inflight.discard(tid)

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
        if self._cand_sens() <= 0.55:
            eff_thr = min(0.85, base_thr + 0.08)
        elif self._cand_sens() >= 0.75:
            eff_thr = max(0.45, base_thr - 0.08)
        else:
            eff_thr = base_thr
        eff_thr = max(0.42, min(0.88, eff_thr + self.calibrator.get_threshold_offset(self._active_camera_name)))
        cached_place = float(max(state.temp_place_hist)) if state.temp_place_hist else 0.0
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

        min_interval = 0.85 if self._profile_key == "pro" else 1.25
        if not force and state.last_temporal_ts > 0.0 and (now - state.last_temporal_ts) < min_interval:
            return out

        if not self._async_temporal:
            return self._verify_candidate_multimodal(state, bf, now, s_score=s_score, n_score=n_score, force=force)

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
                self._verify_candidate_multimodal(state, dict(bf), now, s_score=s_score, n_score=n_score, force=True)
            finally:
                with self._temporal_lock:
                    self._temporal_inflight.discard(tid)

        if not self._temporal_worker.submit(_job):
            with self._temporal_lock:
                self._temporal_inflight.discard(tid)
        return out

    def _run_shop_crop_check(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Tuple[float, float, float]:
        """Run shoplifting OpenVINO model (256px) on 2x expanded crop of tracked person."""
        t0 = time.perf_counter()
        self._ensure_shop_crop_model()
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
            res = self._shop_crop_model.predict(crop, imgsz=256, conf=0.15, iou=0.45, verbose=False)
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
                frame_filter=lambda f, n=name: apply_privacy_masks(f, self.zone_manager.privacy_polygons(n)),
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
        self._lost_tracks.clear()
        self.zone_rules.reset()  # track ids start again
        self._prev_motion_gray = None
        self._render_queue = LatestFrameQueue()
        self._io_worker = AsyncTaskWorker(maxsize=64)
        self._io_worker.start()
        self._temporal_worker = AsyncTaskWorker(maxsize=4)
        self._temporal_worker.start()
        self._start_pipeline_threads()
        return True

    def _start_pipeline_threads(self) -> None:
        """Three stages: display (camera FPS) -> JPEG encode, and the network beside them on the newest frame."""
        self.running = True
        self.stats["running"] = True
        self._display_overlays = True
        self._frame_event.clear()
        # The network thread runs long stretches of Python; with the default 5 ms GIL slice the display
        # thread waits up to 5 ms at every OpenCV call it makes, which shows up as stutter.
        sys.setswitchinterval(0.0007)
        self._render_thread = threading.Thread(target=self._render_loop, daemon=True, name="ghost-jpeg")
        self._render_thread.start()
        self._display_thread = threading.Thread(target=self._display_loop, daemon=True, name="ghost-display")
        self._display_thread.start()
        self.worker_thread = threading.Thread(target=self._process_loop, daemon=True, name="ghost-infer")
        self.worker_thread.start()
        threading.Thread(target=self._preload_stage2, daemon=True, name="ghost-preload").start()

    def stop(self) -> None:
        self.running = False
        self.stats["running"] = False
        self._render_queue.close()
        self._frame_event.set()
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)
        if self._display_thread and self._display_thread.is_alive():
            self._display_thread.join(timeout=1.5)
        self._display_overlays = False
        if self._render_thread and self._render_thread.is_alive():
            self._render_thread.join(timeout=1.5)
        self._temporal_worker.stop(timeout=1.5)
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
        self._crowd_px = self._crowd_scan_px(prof_vals)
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
                # A specific camera: its own frame, or None until the first one is drawn — never the montage.
                return self._camera_jpegs.get(camera_name.strip())
            return self._latest_jpeg

    def get_camera_view_jpeg(self, index: int, max_width: int = 640) -> Tuple[Optional[bytes], int]:
        """JPEG of one camera's latest drawn live view, encoded on request (cached per drawn frame).

        The render thread encodes only the composed grid plus one camera per tick; a page that shows
        every camera in its own window asks here instead. Returns (jpeg, frame seq)."""
        slots = list(self.slots)
        if index < 0 or index >= len(slots):
            return None, -1
        slot = slots[index]
        view = slot.last_view
        seq = int(slot.drawn_seq)
        if view is None:
            return None, -1
        cache = self._view_jpeg_cache.get(index)
        if cache is not None and cache[0] == seq:
            return cache[1], seq
        h, w = view.shape[:2]
        if w > max_width:
            view = cv2.resize(view, (max_width, max(2, int(h * max_width / float(w)))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            return None, -1
        jpg = buf.tobytes()
        self._view_jpeg_cache[index] = (seq, jpg)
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

    def _within_notify_hours(self) -> bool:
        """Staff are pinged only while the store is open. Night restock stays quiet."""
        def _mins(text: str, fallback: int) -> int:
            try:
                hour, minute = str(text or "").split(":", 1)
                return max(0, min(24 * 60 - 1, int(hour) * 60 + int(minute)))
            except (TypeError, ValueError):
                return fallback

        start = _mins(getattr(self.config, "notify_from", "09:00"), 9 * 60)
        end = _mins(getattr(self.config, "notify_until", "22:00"), 22 * 60)
        now = datetime.now()
        cur = now.hour * 60 + now.minute
        if start <= end:
            return start <= cur <= end
        return cur >= start or cur <= end

    def _make_placeholder_frame(self, message: str) -> np.ndarray:
        return make_placeholder_frame(message)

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
        # Sleep only in an empty scene: a person standing almost still (at a counter, slowly
        # pocketing an item) changes few pixels but must stay tracked and analysed.
        if slot.person_count > 0:
            return True
        # Never sleep blind. A distant or slow person changes too few of these 160x120 pixels to wake the
        # gate, and the person count that would keep the camera awake only comes from an analysis -- so a
        # camera could sleep forever with someone in it. Probe each camera at least once a second.
        if (now - slot.last_analyzed_ts) >= MOTION_PROBE_SEC:
            return True
        return now < slot.motion_until

    def _render_loop(self) -> None:
        """Consumer stage: JPEG encoding off the display and network threads, at the display rate."""
        while self.running:
            item = self._render_queue.get_latest(timeout=0.1)
            if item is None:
                continue
            now_r = time.time()
            min_gap = 0.85 / max(1.0, float(self._display_fps))
            wait_s = min_gap - (now_r - self._last_jpeg_ts)
            if wait_s > 0.003:
                time.sleep(min(wait_s, min_gap))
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
                    "alarm_active": (time.time() - self._cam_last_alert_ts.get(s.name, 0.0)) < 10.0,
                    "analyze_fps": float(s.analyze_fps),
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

    def _draw_live_view(self, slot: CameraSlot, work: np.ndarray, now: float) -> np.ndarray:
        """One live picture: user zones, heatmap, every tracked person glided to this instant, focus zoom."""
        view = work.copy()
        fh, fw = view.shape[:2]
        if self.model is None:
            cv2.putText(view, "AI Modeli Hazirlaniyor...", (18, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 215, 255), 2)
            return view
        self._draw_shelf(view, self.shelf_pixels(slot.name, fw, fh), camera_name=slot.name)
        self.zone_manager.draw(view, slot.name)
        if self.config.heatmap_enabled:
            self.heatmap.render_overlay(view, slot.name, alpha=0.40)
        items = slot.propagator.propagate(now, fw, fh)
        draw_kps = bool(self.config.draw_skeleton)
        for it in items:
            x1, y1, x2, y2 = it["bbox"]
            if it.get("group") == "crowd":
                draw_crowd_person(view, (x1, y1, x2, y2), str(it["label"]))
                continue
            ov = it.get("overlay")
            if ov is None:
                col = it["color"]
                if it.get("thin"):
                    cv2.rectangle(view, (x1, y1), (x2, y2), col, 1)
                else:
                    cv2.rectangle(view, (x1, y1), (x2, y2), col, 3 if it["confirmed"] else 2)
                    cv2.putText(view, it["label"], (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
                continue
            draw_person_overlay(
                view,
                bbox=(x1, y1, x2, y2),
                track_id=int(it["track_id"]),
                activity_label=str(ov.get("activity") or ""),
                status_label=str(ov.get("status") or ""),
                alert_state=str(ov.get("state") or "normal"),
                mask=None,
                kps=ov.get("kps") if draw_kps else None,
                confs=ov.get("kcf") if draw_kps else None,
                pocket_box=ov.get("pocket"),
            )
        watched = None
        for it in items:
            if it.get("group") == "crowd" or not it.get("overlay"):
                continue
            stt = str((it.get("overlay") or {}).get("state") or "")
            rank = 2 if (stt == "alert" or it.get("confirmed")) else (1 if stt == "suspicious" else 0)
            x1, y1, x2, y2 = it["bbox"]
            area = max(1, (x2 - x1) * (y2 - y1))
            if watched is None or rank > watched[0] or (rank == watched[0] and area > watched[1]):
                watched = (rank, area, it)
        if watched is not None and self.config.focus_zoom_enabled:
            ovw = watched[2].get("overlay") or {}
            try:
                render_dual_hand_zooms(
                    raw_frame=work,
                    annotated=view,
                    bbox=watched[2]["bbox"],
                    kps=ovw.get("kps"),
                    confs=ovw.get("kcf"),
                    alert=watched[0] >= 1,
                )
            except Exception as exc:
                self._logger.debug("El yakinlastirma cizilemedi: %s", exc)
        focus = slot.focus
        if self.config.focus_zoom_enabled and focus is not None and now <= focus[2] and watched is not None and watched[0] >= 2:
            hit = next((i for i in items if int(i["track_id"]) == focus[0]), None)
            if hit is not None:
                ov = hit.get("overlay") or {}
                try:
                    render_oxania_focus_zoom(
                        raw_frame=work,
                        annotated=view,
                        bbox=hit["bbox"],
                        track_id=focus[0],
                        kps=ov.get("kps"),
                        confs=ov.get("kcf"),
                        bag_box=ov.get("pocket"),
                        now=now,
                        tag=focus[1],
                    )
                except Exception as exc:
                    self._logger.debug("Odak yakinlastirma cizilemedi: %s", exc)
        return view

    def _display_loop(self) -> None:
        """Live view at camera FPS (capped at `_display_fps`): the only camera reader.

        Every new camera frame is handed to the network thread (newest wins) and drawn at once with
        the latest tracked people, so the picture never waits for the network.
        """
        fps_timer = time.time()
        shown = 0
        next_due = 0.0
        while self.running:
            slots = list(self.slots)
            if not slots:
                self._submit_render(self._make_placeholder_frame("Kamera tanimli degil"), None, "")
                time.sleep(0.1)
                continue
            # Drawing a frame costs a few ms, so the view is never throttled with the network: a camera at
            # or below the cap shows every frame; a faster one is thinned to the cap.
            period = 1.0 / max(1.0, float(self._display_fps))
            single = len(slots) == 1
            now_loop = time.time()
            t_read0 = time.perf_counter()
            saw_frame = False
            any_new = False
            for slot in slots:
                cam = slot.camera
                if not cam.connected:
                    if self.watchdog.check_needs_reconnect(slot.name, now_loop):
                        self._logger.warning("Kamera koptu / yeniden baglaniyor: %s", slot.name)
                        self.event_bus.publish("watchdog", {"camera": slot.name, "status": "reconnecting"})
                    continue
                fresh = cam.latest_queue.get_latest(timeout=0.04 if single else 0.0)
                if fresh is None and slot.latest is None:
                    with cam.lock:
                        fresh = cam.frame
                if fresh is None:
                    if slot.latest is None:
                        if self.watchdog.check_needs_reconnect(slot.name, now_loop):
                            self._logger.warning("Kamera akisi dondu, yeniden baglaniyor: %s", slot.name)
                            self.event_bus.publish("watchdog", {"camera": slot.name, "status": "stalled_reconnect"})
                        continue
                    saw_frame = True
                    self.watchdog.heartbeat(slot.name, now_loop)
                    continue
                saw_frame = True
                any_new = True
                self.watchdog.heartbeat(slot.name, now_loop)
                seq = (slot.latest[0] + 1) if slot.latest is not None else 1
                slot.latest = (seq, fresh, self._cap_preview(fresh, 960))
                slot.frame_idx += 1
                self._frame_event.set()

            if not saw_frame:
                self._submit_render(
                    self._make_placeholder_frame(self.stats.get("error") or "Kamera sinyali bekleniyor (USB / RTSP)..."),
                    None,
                    "",
                )
                time.sleep(0.05)
                continue
            self.stats["stage_ms"]["oku"] = round((time.perf_counter() - t_read0) * 1000.0, 1)

            now_p = time.perf_counter()
            if not any_new or now_p < next_due:
                if not single:
                    time.sleep(0.004)
                continue
            next_due = now_p + 0.7 * period

            ts_draw = time.time()
            updated_cam = ""
            raw_keep: Optional[np.ndarray] = None
            for slot in slots:
                pack = slot.latest
                if pack is None or pack[0] == slot.drawn_seq:
                    continue
                slot.drawn_seq = pack[0]
                try:
                    slot.last_view = self._draw_live_view(slot, pack[2], ts_draw)
                except Exception as exc:
                    self._logger.warning("Canli goruntu cizilemedi (%s): %s", slot.name, exc)
                    slot.last_view = pack[2]
                if not updated_cam:
                    updated_cam = slot.name
                    raw_keep = pack[1]
            self._submit_render(self._compose_views(), raw_keep, updated_cam)

            shown += 1
            dt_fps = ts_draw - fps_timer
            if dt_fps >= 1.0:
                self.stats["fps"] = round(shown / dt_fps, 1)
                shown = 0
                fps_timer = ts_draw

    def _infer_once(self) -> Optional[Dict[str, Any]]:
        """Network step: pick the camera waited on longest, run the pose network (+ crowd scan) on its newest frame.

        Fair by construction: every camera with a due frame is served oldest-first, and under CPU throttling
        every camera is slowed by the same step (the first camera used to keep its rate while others dropped).
        """
        slots = list(self.slots)
        if not slots or self.model is None:
            return None
        step = max(1, int(self.config.process_every_n))
        hw_snap = self.load_balancer.sample()
        self.stats["hardware_telemetry"] = hw_snap
        cam_step = step + 1 if hw_snap.get("throttled") else step
        best: Optional[Tuple[CameraSlot, Tuple[int, np.ndarray, np.ndarray]]] = None
        for slot in slots:
            pack = slot.latest
            if pack is None or pack[0] - slot.analyzed_seq < cam_step:
                continue
            if best is None or slot.last_picked_ts < best[0].last_picked_ts:
                best = (slot, pack)
        if best is None:
            return None
        slot, (seq, raw, work_frame) = best
        slot.analyzed_seq = seq
        slot.last_picked_ts = time.time()
        # Same theft path as the admin video lab: every due frame is analysed. The motion gate used to
        # skip a person standing still while pocketing an item, so live never saw the motion the lab did.
        frame_ts = time.time()

        from fast_backend import predict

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
        t_crowd0 = time.perf_counter()
        pose_res = results[0] if results else None
        crowd_extras = self._crowd_scan(slot, raw, work_frame, pose_res, time.time())
        crowd_ms = round((time.perf_counter() - t_crowd0) * 1000.0, 1) if crowd_extras is not None else None
        return {
            "slot": slot,
            "raw": raw,
            "work": work_frame,
            "pose_res": pose_res,
            "crowd_extras": crowd_extras,
            "tek_ag_ms": tek_ag_ms,
            "crowd_ms": crowd_ms,
            "frame_ts": frame_ts,
        }

    def _analyze_packet(self, pkt: Dict[str, Any], slots: List[CameraSlot]) -> bool:
        """Analysis step: tracking, rules, gate and overlays for one network result. Returns True when analysed."""
        slot: CameraSlot = pkt["slot"]
        if pkt.get("no_motion"):
            slot.propagator.clear()
            slot.person_count = 0
            slot.crowd_count = 0
            self.stats["person_count"] = sum(s.person_count for s in slots)
            return False
        self._last_candidate_ms = 0.0
        if pkt["crowd_ms"] is not None:
            self.stats["stage_ms"]["kalabalik"] = pkt["crowd_ms"]
        self.tracks = slot.tracks
        self.camera = slot.camera
        self._active_scene = slot.scene
        self._active_camera_name = slot.name
        self._active_propagator = slot.propagator
        self._active_slot = slot
        t_an0 = time.perf_counter()
        self._analyze_frame(
            pkt["work"], slot.tracker, pkt["pose_res"], frame_ts=pkt.get("frame_ts"), raw_frame=pkt["raw"]
        )
        try:
            self._check_zone_rules(pkt["work"], time.time())
        except Exception as exc:  # an extra feature must never stop theft analysis
            self._logger.warning("Bolge kurali calismadi (%s): %s", slot.name, exc)
        self.stats["stage_ms"]["analiz"] = round((time.perf_counter() - t_an0) * 1000.0, 1)
        pose_count = int(self.stats.get("person_count") or 0)
        self._crowd_publish(slot, pkt["crowd_extras"], pkt["work"].shape[:2], pose_count, time.time())
        slot.person_count = pose_count + int(slot.crowd_count)
        slot.analyze_count += 1
        slot.last_analyzed_ts = time.time()
        if slot.person_count > 0:
            # A small/distant person is missed on some frames; keep the camera awake through those gaps
            # instead of letting the motion gate drop it to the 1 s probe the moment one frame misses.
            slot.motion_until = max(slot.motion_until, slot.last_analyzed_ts + PERSON_HOLD_SEC)
        self.stats["latency_ms"] = pkt["tek_ag_ms"]
        self.stats["person_count"] = sum(s.person_count for s in slots)
        self.stats["dropped_frames"] = sum(s.camera.dropped_frames for s in slots) + self._render_queue.dropped
        self.stats["stage_ms"]["tek_ag"] = pkt["tek_ag_ms"]
        self.stats["stage_ms"]["aday_ag"] = self._last_candidate_ms
        return True

    def _check_zone_rules(self, frame: np.ndarray, now: float) -> None:
        """Restricted-area and loitering alerts for the people of the frame just analysed."""
        zones = self.zone_manager.zones.get(self._active_camera_name) or {}
        if self._frame_people is None or not (zones.get("restricted") or zones.get("loitering")):
            return
        ids, boxes, kps, confs = self._frame_people
        people = [
            (int(tid), boxes[i], None if kps is None else kps[i], None if confs is None else confs[i])
            for i, tid in enumerate(ids)
        ]
        h, w = frame.shape[:2]
        for ev in self.zone_rules.update(
            self._active_camera_name, zones, people, (w, h), now, float(self.config.loiter_seconds)
        ):
            self._emit_alert(frame, ev["bbox"], 1.0, ev["reason"], ev["track_id"], event_type=ev["event_type"])

    def _process_loop(self) -> None:
        """Network + analysis loop, one camera per tick. (A two-thread split of these steps was measured and
        gave no throughput gain: the networks already saturate the CPU, so they stay in one loop.)"""
        fps_timer = time.time()
        analyze_counter = 0
        status_ts = 0.0

        while self.running:
            now_s = time.time()
            if (now_s - status_ts) >= 0.2:  # camera health/status is display data: 5 Hz is plenty
                status_ts = now_s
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
                self.stats["watchdog_reconnects"] = self.watchdog.summary()["total_reconnects"]

            slots = list(self.slots)
            if not slots or self.model is None:
                time.sleep(0.05)
                continue

            pkt = self._infer_once()
            if pkt is None:
                self._frame_event.wait(0.03)
                self._frame_event.clear()
                continue

            if self._analyze_packet(pkt, slots):
                analyze_counter += 1

            now = time.time()
            dt_fps = now - fps_timer
            if dt_fps >= 1.0:
                self.stats["analyze_fps"] = round(analyze_counter / dt_fps, 1)
                for s_ in slots:
                    inst = s_.analyze_count / dt_fps
                    # Smoothed for display: per-second counts of a few analyses jump around.
                    s_.analyze_fps = round(inst if s_.analyze_fps <= 0.0 else 0.6 * s_.analyze_fps + 0.4 * inst, 1)
                    s_.analyze_count = 0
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

    def _encode_and_store(self, annotated: np.ndarray, raw: Optional[np.ndarray], updated_cam: str = "") -> None:
        t0 = time.perf_counter()
        q = [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)]
        ok, buf = cv2.imencode(".jpg", annotated, q)
        # Every camera needs its OWN current frame: the live grid shows one <img> per camera, so a tile
        # must never fall back to the composed montage. Encode each slot's view, skipping unchanged ones.
        cam_entries: List[Tuple[str, bytes]] = []
        if len(self.slots) == 1 and ok:
            cam_entries.append((self.slots[0].name, buf.tobytes()))
        else:
            for slot in list(self.slots):
                view = slot.last_view
                if view is None:
                    continue
                seq = int(slot.drawn_seq)
                if self._camera_jpegs_seq.get(slot.name) == seq and slot.name in self._camera_jpegs:
                    continue
                ok_s, buf_s = cv2.imencode(".jpg", view, q)
                if ok_s:
                    cam_entries.append((slot.name, buf_s.tobytes()))
                    self._camera_jpegs_seq[slot.name] = seq

        jpeg_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self.stats["stage_ms"]["jpeg"] = jpeg_ms
        if ok:
            with self._frame_lock:
                self._latest_jpeg = buf.tobytes()
                for name, data in cam_entries:
                    self._camera_jpegs[name] = data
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
        self._frame_people = None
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
            self._frame_people = (ids, xyxy, None, None)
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
        kp = getattr(res, "keypoints", None)
        kp_conf = getattr(kp, "conf", None)
        self._frame_people = (
            ids, xyxy,
            None if kp is None else kp.xy.cpu().numpy(),
            None if kp_conf is None else kp_conf.cpu().numpy(),
        )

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
            shelf_polys = self.shelf_polygons_pixels(self._active_camera_name, fw, fh)
            self._evaluate_shelf_to_pocket(
                state, absolute, confs, bbox, shelf_px or (0, 0, 0, 0), now, shelf_ready=shelf_px is not None, shelf_polys=shelf_polys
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
        shelf_polys = self.shelf_polygons_pixels(self._active_camera_name, w, h)
        self._evaluate_shelf_to_pocket(state, absolute, confs, bbox, shelf_px, now, shelf_ready=True, shelf_polys=shelf_polys)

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
                        "kps": state.behavior.last_kps,
                        "kcf": state.behavior.last_confs,
                        "pocket": state.behavior.last_pocket_box,
                    },
                }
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
        current_ids: Optional[set] = None,
    ) -> PersonTrackState:
        st = self.tracks.get(tid)
        if st is not None:
            return st
        x1, y1, x2, y2 = bbox
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        sz = max(24.0, float(max(x2 - x1, y2 - y1)))
        new_hist = self._compute_torso_hist(frame, bbox)

        # Candidates: tracks pruned earlier, plus (ID switch while bending to a bag / turning away)
        # live tracks that are absent from this frame and are in the middle of a hand episode.
        candidates: List[Tuple[str, int, PersonTrackState]] = [("lost", lid, lst) for lid, lst in self._lost_tracks.items()]
        if current_ids is not None:
            for otid, ost in self.tracks.items():
                if otid in current_ids or otid == tid:
                    continue
                if not (ost.intake.source or ost.intake.candidate_bag_box is not None):
                    continue
                if 0.0 <= now - ost.last_seen <= 3.0:
                    candidates.append(("live", otid, ost))

        best: Optional[Tuple[str, int]] = None
        best_score = -1.0
        for kind, lid, lst in candidates:
            dt = now - lst.last_seen
            if dt < 0.0 or dt > 10.0:
                if kind == "lost":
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
                best = (kind, lid)

        if best is not None:
            kind, lid = best
            restored = self._lost_tracks.pop(lid) if kind == "lost" else self.tracks.pop(lid)
            self._focus_until.pop(lid, None)
            restored.track_id = tid
            restored.last_seen = now
            restored.last_bbox = bbox
            if new_hist is not None:
                restored.torso_hist = new_hist
            self.tracks[tid] = restored
            return restored

        created = PersonTrackState(track_id=tid, torso_hist=new_hist)
        self.tracks[tid] = created
        return created

    def _save_and_prune_tracks(self, now: float) -> None:
        stale = [tid for tid, st in self.tracks.items() if now - st.last_seen > 8.0]
        for tid in stale:
            st = self.tracks.pop(tid, None)
            if st is not None and (st.signals.shop_ema >= 0.15 or st.intake.source or len(st.crop_tube) >= 3):
                self._lost_tracks[tid] = st
            self._focus_until.pop(tid, None)
        # Also keep recently-missing (>= 1.2s unseen) high-interest tracks backed up in case ID flips
        for lid in list(self._lost_tracks.keys()):
            if (now - self._lost_tracks[lid].last_seen) > 10.0:
                self._lost_tracks.pop(lid, None)
        if len(self._lost_tracks) > 16:
            oldest = sorted(self._lost_tracks.items(), key=lambda kv: kv[1].last_seen)[: len(self._lost_tracks) - 16]
            for lid, _ in oldest:
                self._lost_tracks.pop(lid, None)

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
        distant_refined_this_tick = False
        shelf_px = self.shelf_pixels(self._active_camera_name, fw, fh)
        self._draw_shelf(annotated, shelf_px)
        self.zone_manager.draw(annotated, self._active_camera_name)

        # Build user-drawn shelf & cashier polygons ONLY (zero wall-guessing!)
        shelf_polys: List[np.ndarray] = self.shelf_polygons_pixels(self._active_camera_name, fw, fh)
        if not shelf_polys and shelf_px is not None:
            rx1, ry1, rx2, ry2 = shelf_px
            shelf_polys.append(np.array([[rx1, ry1], [rx2, ry1], [rx2, ry2], [rx1, ry2]], dtype=np.int32))
        cashier_polys = self.zone_manager.get_cashier_polygons(self._active_camera_name, fw, fh)

        boxes = res.boxes
        # People the pose net saw this frame (the analysis loop adds crowd-scan extras on top).
        self.stats["person_count"] = len(boxes.xyxy) if boxes is not None else 0
        keypoints_obj = res.keypoints
        kp_xy = keypoints_obj.xy.cpu().numpy() if keypoints_obj is not None and keypoints_obj.xy is not None else None
        kp_conf = keypoints_obj.conf.cpu().numpy() if keypoints_obj is not None and keypoints_obj.conf is not None else None
        xyxy_list = boxes.xyxy.cpu().numpy()
        confs_box = boxes.conf.cpu().numpy() if boxes.conf is not None else np.ones(len(xyxy_list), dtype=np.float32)

        propagator_items: List[Dict[str, Any]] = []
        active_foot_bboxes: List[Tuple[int, int, int, int]] = []
        focus_candidate: Optional[Tuple[int, Tuple[int, int, int, int], Optional[np.ndarray], Optional[np.ndarray], Optional[Tuple[int, int, int, int]], str]] = None
        # Minimum slow dwell of a hand at a shelf / cabinet before it counts as a grasp.
        cand_sens = self._cand_sens()
        gate = self.alarm_gate
        cooldown_sec = max(self._cooldown_floor, float(self.config.cooldown_seconds))
        outside_min_sec = 0.25
        if cand_sens <= 0.55:
            outside_min_sec = 0.35
        elif cand_sens >= 0.75:
            outside_min_sec = 0.18
        current_ids = {int(t) for t in ids}
        n_persons = int(len(xyxy_list))

        # Person zoom: a person who is small in the 320 px network input is re-run on a tight crop of
        # the full-resolution frame (about 2x more pixels on the hands). Budget per tick; people
        # in an active hand episode first, then the one refined longest ago.
        refine_budget = 0 if self._profile_key == "eco" else (3 if self._profile_key == "pro" else 2)
        refine_tids: set = set()
        if refine_budget > 0 and self.model is not None:
            net_scale = float(int(self.config.imgsz or 448)) / float(max(fw, fh))
            cands_r = []
            for j, b in enumerate(xyxy_list):
                bh_in = float(b[3] - b[1]) * net_scale
                if bh_in >= 170.0 or float(b[3] - b[1]) < 40.0:
                    continue
                tj = int(ids[j])
                st_j = self.tracks.get(tj)
                active = bool(st_j is not None and (st_j.intake.source or st_j.intake.candidate_bag_box is not None or st_j.gate_pending is not None))
                last_r = st_j.last_refine_ts if st_j is not None else -1e9
                cands_r.append((0 if active else 1, last_r, tj))
            cands_r.sort()
            refine_tids = {c[2] for c in cands_r[:refine_budget]}

        for i, box in enumerate(xyxy_list):
            tid = int(ids[i])
            x1, y1, x2, y2 = [int(v) for v in box]
            bbox = (x1, y1, x2, y2)
            state = self._get_or_restore_track(tid, frame, bbox, now, current_ids=current_ids)
            state.last_seen = now
            state.last_bbox = bbox

            # 1) User-drawn exclusion zone veto (personel / kor duvar -> CPU tasarrufu)
            if self.zone_manager.classify_person(self._active_camera_name, fw, fh, bbox) == "excluded":
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (200, 160, 70), 1)
                propagator_items.append({"track_id": tid, "bbox": bbox, "label": f"ID:{tid} | Maskeli", "color": (200, 160, 70), "confirmed": False, "thin": True})
                continue

            active_foot_bboxes.append(bbox)

            # 2) Close-up face portrait veto
            if self._is_closeup_portrait(frame, bbox):
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (90, 200, 120), 1)
                propagator_items.append({"track_id": tid, "bbox": bbox, "label": f"ID:{tid}", "color": (90, 200, 120), "confirmed": False, "thin": True})
                continue

            # 3) Phone cooldown veto
            if now <= state.phone_suppress_until:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (200, 200, 90), 1)
                propagator_items.append({"track_id": tid, "bbox": bbox, "label": f"ID:{tid}", "color": (200, 200, 90), "confirmed": False, "thin": True})
                continue

            kps_f: Optional[np.ndarray] = None
            kcf_f: Optional[np.ndarray] = None
            raw_kps: Optional[np.ndarray] = None
            raw_kcf: Optional[np.ndarray] = None
            if kp_xy is not None and i < len(kp_xy):
                raw_kps = kp_xy[i]
                raw_kcf = kp_conf[i] if kp_conf is not None else np.ones(len(raw_kps), dtype=np.float32)

            # Person zoom (see refine_tids): keep the crop result only when it sees the arms at least as
            # well as the full-frame pass and lands on this person.
            refined_now = False
            if tid in refine_tids:
                state.last_refine_ts = now
                rkps, rkcf = self._refine_distant_person_pose(hi_frame, (fh, fw), bbox)
                if rkps is not None and rkcf is not None and len(rkcf) > KP_R_WRIST:
                    arm = (5, 6, 7, 8, KP_L_WRIST, KP_R_WRIST)
                    r_arm = float(np.sum(rkcf[list(arm)]))
                    o_arm = float(np.sum(raw_kcf[list(arm)])) if raw_kcf is not None and len(raw_kcf) > KP_R_WRIST else 0.0
                    bwp, bhp = max(1, x2 - x1), max(1, y2 - y1)
                    sh_c = 0.5 * (rkps[5] + rkps[6])
                    inside = (x1 - 0.3 * bwp) <= float(sh_c[0]) <= (x2 + 0.3 * bwp) and (y1 - 0.2 * bhp) <= float(sh_c[1]) <= (y2 + 0.2 * bhp)
                    if inside and r_arm >= o_arm - 0.15:
                        raw_kps, raw_kcf = rkps, rkcf
                        refined_now = True
                        distant_refined_this_tick = True
            if raw_kps is not None and raw_kcf is not None:
                # A wrist the nano model is only guessing does not enter the decision.
                kcf_f = np.array(raw_kcf, dtype=np.float32, copy=True)
                for wi in (9, 10):
                    if wi < len(kcf_f) and float(kcf_f[wi]) < WRIST_CONF_MIN:
                        kcf_f[wi] = 0.0
                kps_f = state.pose_filter.filter(raw_kps, kcf_f, now)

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
            if self._profile_key != "eco":
                ex1, ey1, ex2, ey2 = expand_box_2x(bbox, fw, fh)
                hx1, hy1 = max(0, int(ex1 * sx_hi)), max(0, int(ey1 * sy_hi))
                hx2, hy2 = min(rw, int(ex2 * sx_hi)), min(rh, int(ey2 * sy_hi))
                pcrop = hi_frame[hy1:hy2, hx1:hx2]
                if pcrop.size > 0:
                    state.crop_tube.append(cv2.resize(pcrop, (112, 112), interpolation=cv2.INTER_AREA))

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
            cooldown_ok = (now - state.last_alert_time) >= cooldown_sec
            item_found_now = 0.0
            phone_found_now = 0.0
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

            pcx, pcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            in_cashier_roi = any(
                len(cp) >= 3 and cv2.pointPolygonTest(cp, (float(pcx), float(pcy)), False) >= 0
                for cp in cashier_polys
            )
            near_shelf_roi = True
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
            rule_raw = False
            bag_direct_alert = False
            bag_raw = False
            out: Dict[str, Any] = {"state": "BOS", "display_label": "Normal", "alert": False, "needs_bag_check": False, "needs_item_check": False}
            if use_pose or has_usable_wrists:
                out = state.intake.update(
                    now=now,
                    kps=kps_f,
                    confs=kcf_f,
                    bbox=bbox,
                    shelf_polys=shelf_polys,
                    cashier_polys=cashier_polys,
                    cooldown_sec=cooldown_sec,
                    outside_min_sec=outside_min_sec,
                    sensitivity=cand_sens,
                )
                # Suppress ONLY on explicit own_returned (NOT merely transient KENDINDEN before fridge/shelf reach!)
                if out.get("own_returned"):
                    state.own_return_suppress_until = max(state.own_return_suppress_until, now + 1.2)
                    state.gate_pending = None
                    state.shop_crop.reset()

                hi_bb = (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi))
                cand_it: Optional[Dict[str, Any]] = None
                # A hand that started at the body reached a store item (or slowed outside next to the body):
                # one object check. A phone in THAT hand is the person's own phone -> silent. Any detected
                # item or bag keeps / promotes the episode as a store item.
                if out.get("needs_item_check"):
                    ic = out.get("item_crop_center")
                    hi_ic = (int(ic[0] * sx_hi), int(ic[1] * sy_hi)) if ic is not None else None
                    cand_it = self._run_candidate_crop_check(hi_frame, hi_ic, hi_bb)
                    item_found_now = max(item_found_now, 1.0 if cand_it["item_found"] else 0.0)
                    phone_found_now = max(phone_found_now, 1.0 if cand_it["phone"] else 0.0)
                    item_side = str(out.get("active_item_side") or "R")
                    if cand_it["phone"] and not out.get("external_carry"):
                        state.intake.suppress_phone(now, duration=4.0)
                        state.phone_suppress_until = now + 4.0
                        out["alert"] = False
                        out["display_label"] = "Normal"
                        out["state"] = "BOS"
                    elif cand_it["item_found"] or cand_it["bag_box"] is not None:
                        # A product seen in the hand promotes it; the shopper's own handbag alone does not.
                        if cand_it["item_found"]:
                            state.intake.mark_external_source(item_side, now)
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
                                active_side=item_side,
                            )
                        if state.intake.is_carrying():
                            out["state"] = "DISARDAN"
                            out["display_label"] = "Elinde"

                if out["needs_bag_check"] and now > state.phone_suppress_until:
                    state.intake.candidate_checked = True
                    state.intake.candidate_check_attempts += 1
                    state.intake.last_candidate_check_ts = now
                    if cand_it is not None:
                        cand = cand_it  # same frame, same hand: reuse the object check
                    else:
                        bc = out["bag_crop_center"]
                        hi_bc = (int(bc[0] * sx_hi), int(bc[1] * sy_hi)) if bc is not None else None
                        cand = self._run_candidate_crop_check(hi_frame, hi_bc, hi_bb)
                        item_found_now = max(item_found_now, 1.0 if cand["item_found"] else 0.0)
                        phone_found_now = max(phone_found_now, 1.0 if cand["phone"] else 0.0)
                    # A phone-like object in a hand that just grasped at a shelf is merchandise, not the
                    # shopper's phone: only an own-origin hand is silenced.
                    if cand["phone"] and out.get("active_origin_own") and not out.get("external_carry"):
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

                rule_raw = bool(out["alert"])
                rule_alert = rule_raw and cooldown_ok
                disp_lbl = str(out.get("display_label") or "Normal")
                pose_c = float(bf.get("hand_pocket_closeness", 0.0))
                state.pose_conceal_hist.append(1.0 if rule_alert else (0.55 if disp_lbl == "Elinde" else pose_c * 0.6))

            # --- Phase 2: Continuous 2x Shoplifting Scan & Direct Bag Detection (ALL active tracks!) ---
            # The admin video lab has no shelf polygon, so this model runs on every person and is what
            # catches the theft. A shelf drawn on a live camera must not turn that same model off.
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
            if not in_cashier_roi and now > state.phone_suppress_until:
                run_shop_now = (
                    (active_cand and state.heavy_tick % 2 == 1)
                    or (state.heavy_tick % 3 == 1)
                    or len(state.yolo_shop_hist) < 2
                )
                if run_shop_now:
                    hi_bbox = (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi))
                    s_score, n_score, _ = self._run_shop_crop_check(hi_frame, hi_bbox)
                    state.yolo_shop_hist.append(float(s_score))
                    state.yolo_norm_hist.append(float(n_score))
                    state.signals.shop_ema = 0.62 * state.signals.shop_ema + 0.38 * float(s_score)
                    # A strong shelf score can override a brief own-item label. Off the shelf, a hand
                    # that came out of the person's pocket is still their own item.
                    if near_shelf_roi and s_score >= 0.52 and n_score < 0.22:
                        state.own_return_suppress_until = -1e9
                    if near_shelf_roi and out.get("state") == "KENDINDEN" and s_score >= 0.45 and n_score < 0.25:
                        own_side = "L" if state.intake.left.state == "KENDINDEN" else "R"
                        state.intake.mark_external_source(own_side, now)
                        out["state"] = "DISARDAN"
                        disp_lbl = "Elinde"

            # Direct Bag Detection & Wrist-in-Bag Check (catches direct bag insertions even without slow shelf arc).
            # Also runs while a hand carries a store item, so the bag it goes into is known.
            carrying = state.intake.is_carrying()
            if (
                now > state.phone_suppress_until
                and not in_cashier_roi
                and state.intake.candidate_bag_box is None
                and (carrying or s_score >= 0.34 or state.signals.shop_ema >= 0.26 or skel_prob >= 0.48)
                and (now - state.intake.last_candidate_check_ts) >= 0.90
            ):
                state.intake.last_candidate_check_ts = now
                w_cand = None
                if kps_f is not None and kcf_f is not None and len(kcf_f) > KP_R_WRIST:
                    # Center the check on the hand that carries the item (it is the one going into the bag).
                    wrist_order = (KP_R_WRIST, KP_L_WRIST)
                    if carrying and state.intake.left.state == "DISARDAN" and state.intake.right.state != "DISARDAN":
                        wrist_order = (KP_L_WRIST, KP_R_WRIST)
                    for wi in wrist_order:
                        if float(kcf_f[wi]) >= 0.22:
                            w_cand = (int(kps_f[wi][0]), int(kps_f[wi][1]))
                            break
                if w_cand is None:
                    w_cand = (int(pcx), int(y1 + 0.55 * max(1, y2 - y1)))
                cand_bag = self._run_candidate_crop_check(
                    hi_frame,
                    (int(w_cand[0] * sx_hi), int(w_cand[1] * sy_hi)),
                    (int(x1 * sx_hi), int(y1 * sy_hi), int(x2 * sx_hi), int(y2 * sy_hi)),
                )
                item_found_now = max(item_found_now, 1.0 if cand_bag["item_found"] else 0.0)
                phone_found_now = max(phone_found_now, 1.0 if cand_bag["phone"] else 0.0)
                if cand_bag["phone"] and not state.intake.has_external_carry():
                    state.intake.suppress_phone(now, duration=4.0)
                    state.phone_suppress_until = now + 4.0
                    rule_alert = False
                    rule_raw = False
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
                    if sum(state.conceal_window) >= 2:
                        bag_raw = True
                        bag_direct_alert = cooldown_ok
                else:
                    state.conceal_window.append(0)

            alert_feats["yolo_shop"] = float(s_score)
            s_peak = max(state.yolo_shop_hist) if state.yolo_shop_hist else s_score

            # --- Phase 3: Non-blocking Background R(2+1)D-18 + Multimodal Verification ---
            mm_p: Optional[float] = state.last_multimodal_prob if state.last_multimodal_prob > 0.0 else None
            t_shop = float(state.last_temporal_prob)
            t_place = float(max(state.temp_place_hist)) if state.temp_place_hist else 0.0
            mm_thr = 0.63 + self.calibrator.get_threshold_offset(self._active_camera_name)
            veto_placing = False

            need_mm = (
                self._profile_key != "eco"
                and len(state.crop_tube) >= 6
                and (rule_alert or bag_direct_alert or state.shop_crop.streak >= 1 or s_score >= 0.34 or skel_prob >= 0.60 or disp_lbl == "Elinde")
            )
            if need_mm:
                ver = self._submit_temporal_async(state, bf, now, s_score=s_score, n_score=n_score, force=(state.last_temporal_ts <= 0.0))
                mm_p = ver["mm_prob"]
                mm_thr = float(ver["mm_thr"])
                t_shop = float(ver["t_shop"])
                t_place = float(ver["t_place"])
                veto_placing = bool(ver["veto_placing"])
                alert_feats.update({"t_shop": t_shop, "t_place": t_place, "mm_prob": float(mm_p or 0.0)})

            # Sensitivity-calibrated visual shoplifting thresholds
            if cand_sens >= 0.75:
                shop_thr, ema_thr = 0.44, 0.36
            elif cand_sens <= 0.55:
                shop_thr, ema_thr = 0.60, 0.50
            else:
                shop_thr, ema_thr = 0.50, 0.42

            # Evaluate 2-sample consecutive streak OR strong sustained EMA (allows fridge/bag/distant theft without being vetoed by low R(2+1)D!)
            visual_hit = False
            visual_sustained = False
            if now > state.own_return_suppress_until and now > state.phone_suppress_until and not in_cashier_roi:
                if run_shop_now:
                    visual_hit = state.shop_crop.update(s_score, n_score, threshold=shop_thr, required_consecutive=2)
                visual_sustained = bool(
                    len(state.yolo_shop_hist) >= 2
                    and s_peak >= (shop_thr + 0.08)
                    and state.signals.shop_ema >= ema_thr
                    and n_score < 0.25
                )

            eff_mm_thr = min(0.86, mm_thr + 0.02)
            mm_confirmed = bool(
                mm_p is not None
                and mm_p >= eff_mm_thr
                and t_shop >= 0.45
                and t_place < 0.30
                and (s_peak >= 0.30 or skel_prob >= 0.48 or state.signals.shop_ema >= 0.24)
            )
            placing_block = bool((veto_placing or t_place >= 0.60) and s_score < 0.48 and t_shop < 0.32)

            # The hand-trajectory rule (store item -> bag / pocket / coat) is direct geometric evidence: it is
            # never vetoed by the shelf zone (items are often hidden after walking away from the shelf), by
            # the skeleton "phone / put-back" heuristics (a high shelf reach looks like a raised phone) or by
            # the temporal "placing" class. Those vetoes only guard the camera-model-only alerts below.
            base_ok = cooldown_ok and now > state.phone_suppress_until and not in_cashier_roi
            # The camera model only confirms theft at a shelf or while a store item is already in the hand.
            # A normal walk down the aisle must not become an alarm by itself.
            visual_scene = near_shelf_roi or state.intake.has_external_carry()
            visual_ok = base_ok and visual_scene and not skel_hard_neg and not placing_block

            # Raw alarm candidates of this frame (cooldown not applied: the gate handles that).
            gate_ctx_ok = now > state.phone_suppress_until and not in_cashier_roi
            cand_bits = 0
            own_item = state.intake.own_item_episode() or now <= state.own_return_suppress_until
            if own_item:
                state.gate_pending = None
            if gate_ctx_ok and not own_item:
                if rule_raw:
                    cand_bits |= CAND_RULE
                if bag_raw:
                    cand_bits |= CAND_BAG
                # A shelf glance that merely looks like shoplifting is not enough. The hand has to be
                # carrying, at a bag, or already on the conceal path.
                hand_evidence = rule_raw or bag_raw or disp_lbl == "Elinde" or state.intake.has_external_carry()
                if visual_scene and hand_evidence and not skel_hard_neg and not placing_block:
                    if visual_hit:
                        cand_bits |= CAND_VISUAL_HIT
                    if visual_sustained:
                        cand_bits |= CAND_VISUAL_SUSTAINED
                    if mm_confirmed and now > state.own_return_suppress_until:
                        cand_bits |= CAND_MM
            emit_frame, emit_bbox, emit_kps, emit_kcf = frame, bbox, kps_f, kcf_f
            emit_bag = state.intake.candidate_bag_box
            if gate is not None or self.row_sink is not None:
                g_row = make_row(
                    t=now,
                    frame_wh=(fw, fh),
                    bbox=bbox,
                    kps=kps_f,
                    confs=kcf_f,
                    intake=state.intake,
                    sig={
                        "s_score": s_score,
                        "n_score": n_score,
                        "shop_ema": float(state.signals.shop_ema),
                        "skel_prob": skel_prob,
                        "phone_veto": float(sg_res.get("phone_veto", 0.0)),
                        "return_veto": float(sg_res.get("return_veto", 0.0)),
                        "mm_p": float(mm_p or 0.0),
                        "t_shop": t_shop,
                        "t_place": t_place,
                        "item_found": item_found_now,
                        "phone_found": phone_found_now,
                        "cand": float(cand_bits),
                        "near_shelf": 1.0 if near_shelf_roi else 0.0,
                        "in_cashier": 1.0 if in_cashier_roi else 0.0,
                        "phone_supp": 1.0 if now <= state.phone_suppress_until else 0.0,
                        "n_persons": float(n_persons),
                        "refined": 1.0 if refined_now else 0.0,
                    },
                )
                if self.row_sink is not None:
                    try:
                        self.row_sink(tid, g_row)
                    except Exception:
                        pass
                if gate is not None:
                    prev_row = state.gate_hist.rows[-1] if state.gate_hist.rows else None
                    extra_bits = derived_bits(prev_row, g_row)
                    if extra_bits:
                        cand_bits |= extra_bits
                        g_row[GATE_ROW["cand"]] = float(cand_bits)
                    state.gate_hist.append(g_row)

            if gate is not None:
                # Cascade: hold the first candidate, decide CONFIRM_DELAY_SEC later on the learned score.
                # (Decide a due candidate first, exactly as the offline replay used for training.)
                gate_p = self._gate_decide(state, now)
                # A lone camera-score spike (looking at a product, adjusting a sleeve) must not open an alarm.
                # It may only add evidence to a concealment that already started.
                strong_cand = cand_bits & (CAND_RULE | CAND_BAG | CAND_VISUAL_HIT | CAND_VISUAL_SUSTAINED | CAND_MM)
                if gate_p is None and strong_cand:
                    if state.gate_pending is None and cooldown_ok:
                        state.gate_pending = {
                            "t": now,
                            "bits": int(cand_bits),
                            "frame": frame.copy(),
                            "bbox": bbox,
                            "kps": None if kps_f is None else np.array(kps_f, copy=True),
                            "kcf": None if kcf_f is None else np.array(kcf_f, copy=True),
                            "bag": state.intake.candidate_bag_box,
                            "feats": dict(alert_feats),
                        }
                    elif state.gate_pending is not None:
                        state.gate_pending["bits"] = int(state.gate_pending["bits"]) | int(cand_bits)
                if gate_p is not None:
                    pend = state.gate_pending or {}
                    state.gate_pending = None
                    is_alert = True
                    disp_lbl = ALERT_MESSAGE
                    det_conf = float(max(0.70, min(0.99, 0.55 + 0.45 * gate_p)))
                    alert_feats = dict(pend.get("feats") or alert_feats)
                    alert_feats["gate_p"] = float(gate_p)
                    emit_frame = pend.get("frame", frame)
                    emit_bbox = pend.get("bbox", bbox)
                    emit_kps, emit_kcf = pend.get("kps", kps_f), pend.get("kcf", kcf_f)
                    emit_bag = pend.get("bag", emit_bag)
            elif base_ok:
                if rule_alert:
                    det_conf = max(0.76, self.calibrator.adjust_score(float(max(det_conf, float(mm_p or 0.0), s_score, skel_prob)), alert_feats))
                    is_alert = True
                    disp_lbl = ALERT_MESSAGE
                elif bag_direct_alert:
                    det_conf = max(0.78, self.calibrator.adjust_score(float(max(s_score, state.signals.shop_ema, float(mm_p or 0.0), skel_prob)), alert_feats))
                    is_alert = True
                    disp_lbl = ALERT_MESSAGE
            if gate is None and visual_ok and not is_alert:
                if visual_hit or visual_sustained:
                    det_conf = max(0.70, self.calibrator.adjust_score(float(max(s_score, s_peak, state.signals.shop_ema, float(mm_p or 0.0))), alert_feats))
                    is_alert = True
                    disp_lbl = ALERT_MESSAGE
                elif mm_confirmed and now > state.own_return_suppress_until:
                    det_conf = self.calibrator.adjust_score(float(mm_p or 0.72), alert_feats)
                    is_alert = True
                    disp_lbl = ALERT_MESSAGE

            if not is_alert:
                if disp_lbl == "Normal" and (state.shop_crop.streak >= 1 or s_score >= 0.35 or (mm_p is not None and mm_p >= eff_mm_thr - 0.14)):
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
            if not self._display_overlays:
                # Offline callers (video lab, benchmarks) get the drawing here; live, the display thread draws.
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
                        "kps": kps_f,
                        "kcf": kcf_f,
                        "pocket": state.intake.candidate_bag_box,
                    },
                }
            )

            # Oxania Focus Circle & Auto-Crop Zoom priority selection
            if self.config.focus_zoom_enabled:
                if is_alert or is_fall_alert:
                    self._focus_until[tid] = now + 5.0
                if is_alert or is_fall_alert or now < self._focus_until.get(tid, 0.0):
                    focus_candidate = (tid, bbox, kps_f, kcf_f, state.intake.candidate_bag_box, "ACIL ODAK" if is_fallen else "ODAK")
                elif focus_candidate is None and disp_lbl == "Elinde":
                    focus_candidate = (tid, bbox, kps_f, kcf_f, state.intake.candidate_bag_box, "TAKIP")

            # Second candidate source: the whole-body temporal sentinel. It bypasses the learned gate
            # (the gate cannot take a new candidate type without retraining), so it uses its own bar:
            # two consecutive windows above TEMPORAL_DIRECT_THRESHOLD, same cooldown/cashier/phone rules.
            sentinel_alert = False
            sentinel_p = 0.0
            if TEMPORAL_DIRECT_ENABLED and self._profile_key != "eco" and not is_alert and not is_fall_alert:
                self._sentinel_step(state, hi_frame, bbox, sx_hi, sy_hi, now)
                sp = list(state.sentinel_probs)
                if (
                    len(sp) >= 2
                    and min(sp[-1], sp[-2]) >= TEMPORAL_DIRECT_THRESHOLD
                    and cooldown_ok
                    and gate_ctx_ok
                    and state.gate_pending is None
                ):
                    sentinel_p = float(min(sp[-1], sp[-2]))
                    state.sentinel_probs.clear()
                    sentinel_alert = True

            gesture = episode_of(state)
            took_store = bool(state.intake.left.took_store_item or state.intake.right.took_store_item)
            cam_zones = self.zone_manager.zones.get(self._active_camera_name) or {}
            in_restricted = False
            if cam_zones.get("restricted"):
                pcx, pcy = 0.5 * (x1 + x2), float(y2)
                in_restricted = any(
                    len(poly) >= 3 and cv2.pointPolygonTest(
                        np.array([[int(p[0] * fw), int(p[1] * fh)] for p in poly], dtype=np.int32),
                        (pcx, pcy),
                        False,
                    ) >= 0
                    for poly in cam_zones.get("restricted") or []
                )
            at_mouth = False
            if kps_f is not None and kcf_f is not None and len(kps_f) > 10 and len(kcf_f) > 0:
                nose_y = float(kps_f[0][1]) if float(kcf_f[0]) >= 0.3 else float(y1 + 0.15 * max(1, y2 - y1))
                for wi in (9, 10):
                    if float(kcf_f[wi]) >= 0.25 and abs(float(kps_f[wi][1]) - nose_y) < 0.18 * max(1, y2 - y1):
                        at_mouth = True
            pose_p = pose_sequence_of(state).observe(now, kps_f, kcf_f, bbox)
            gstat = gesture.update(
                now,
                near_shelf=bool(near_shelf_roi and shelf_polys),
                took_store=took_store,
                concealing=bool(rule_raw or bag_raw or disp_lbl == "Elinde"),
                in_bag=bool(bag_raw or state.intake.candidate_bag_box is not None and (rule_raw or disp_lbl == "Elinde")),
                hand_empty=not state.intake.has_external_carry() and not (rule_raw or bag_raw),
                in_cashier=bool(in_cashier_roi),
                in_restricted=in_restricted,
                at_mouth=at_mouth and took_store,
                item_gone=bool(took_store and not state.intake.has_external_carry() and disp_lbl != "Elinde" and (rule_raw or bag_raw)),
            )
            # The gesture list proposes. The pose window must agree, or a one-frame jitter stays silent.
            if gstat["notify"] and pose_p < 0.62:
                gstat = {**gstat, "notify": False, "band": "mid", "score": min(float(gstat["score"]), 0.55)}
            if (is_alert or sentinel_alert) and not gstat["notify"]:
                is_alert = False
                sentinel_alert = False
                if gstat["band"] == "mid" and disp_lbl == "Normal":
                    disp_lbl = "Belirsiz"
            elif gstat["notify"]:
                disp_lbl = str(gstat["gesture"])

            if is_alert:
                state.last_alert_time = now
                state.shop_crop.reset()
                alert_feats["raw_conf"] = det_conf
                alert_feats["gesture"] = str(gstat.get("gesture") or "")
                self._emit_alert(
                    frame=emit_frame,
                    bbox=emit_bbox,
                    confidence=max(det_conf, float(gstat.get("score") or 0.0)),
                    reason=str(gstat.get("gesture") or ALERT_MESSAGE),
                    track_id=tid,
                    kps=emit_kps,
                    confs=emit_kcf,
                    bag_box=emit_bag,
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
            elif sentinel_alert:
                state.last_alert_time = now
                feats_s = dict(alert_feats)
                feats_s.update({"sentinel_p": sentinel_p, "raw_conf": sentinel_p})
                self._emit_alert(
                    frame=frame,
                    bbox=bbox,
                    confidence=float(max(0.70, min(0.99, sentinel_p))),
                    reason=SENTINEL_ALERT_MESSAGE,
                    track_id=tid,
                    kps=kps_f,
                    confs=kcf_f,
                    bag_box=None,
                    calib_features=feats_s,
                )

        # A held candidate of a person who left the picture is still decided on time.
        if gate is not None:
            for g_tid, g_state in list(self.tracks.items()):
                if g_tid in current_ids or g_state.gate_pending is None:
                    continue
                g_p = self._gate_decide(g_state, now)
                if g_p is None:
                    continue
                pend = g_state.gate_pending
                g_state.gate_pending = None
                g_state.last_alert_time = now
                g_state.shop_crop.reset()
                g_conf = float(max(0.70, min(0.99, 0.55 + 0.45 * g_p)))
                g_feats = dict(pend.get("feats") or {})
                g_feats.update({"gate_p": float(g_p), "raw_conf": g_conf})
                self._emit_alert(
                    frame=pend["frame"],
                    bbox=pend["bbox"],
                    confidence=g_conf,
                    reason=ALERT_MESSAGE,
                    track_id=g_tid,
                    kps=pend.get("kps"),
                    confs=pend.get("kcf"),
                    bag_box=pend.get("bag"),
                    calib_features=g_feats,
                )

        # Store density heatmap (strided for old-PC efficiency)
        self._heatmap_tick += 1
        if self._heatmap_tick % max(1, self._heatmap_stride) == 0:
            self.heatmap.update(self._active_camera_name, active_foot_bboxes, (fh, fw))
        if self._display_overlays:
            # Live: the display thread draws heatmap + focus zoom on every camera frame.
            slot_now = self._active_slot
            if slot_now is not None:
                slot_now.focus = (
                    (int(focus_candidate[0]), str(focus_candidate[5]), now + 1.0)
                    if (self.config.focus_zoom_enabled and focus_candidate is not None)
                    else None
                )
        elif self.config.heatmap_enabled:
            self.heatmap.render_overlay(annotated, self._active_camera_name, alpha=0.40)

        # Same alert picture as a store clip: orange skeleton above, two hand zooms on the floor.
        if not self._display_overlays and self.config.focus_zoom_enabled and propagator_items:
            best_zoom = None
            for it in propagator_items:
                ovz = it.get("overlay") or {}
                stz = str(ovz.get("state") or "")
                rank = 2 if (stz == "alert" or it.get("confirmed")) else (1 if stz == "suspicious" else 0)
                bx = it.get("bbox")
                if not bx:
                    continue
                area = max(1, (bx[2] - bx[0]) * (bx[3] - bx[1]))
                if best_zoom is None or rank > best_zoom[0] or (rank == best_zoom[0] and area > best_zoom[1]):
                    best_zoom = (rank, area, it)
            if best_zoom is not None:
                oz = best_zoom[2].get("overlay") or {}
                render_dual_hand_zooms(
                    raw_frame=frame,
                    annotated=annotated,
                    bbox=best_zoom[2]["bbox"],
                    kps=oz.get("kps"),
                    confs=oz.get("kcf"),
                    alert=best_zoom[0] >= 1,
                )

        if self._active_propagator is not None:
            self._active_propagator.update(propagator_items, now)
        self._save_and_prune_tracks(now)
        self.fall_detector.prune(set(self.tracks.keys()))
        self.stats["person_count"] = len(xyxy_list)
        return annotated

    def _draw_shelf(
        self,
        annotated: np.ndarray,
        shelf_px: Optional[Tuple[int, int, int, int]],
        camera_name: Optional[str] = None,
    ) -> None:
        """Draw ONLY user-drawn shelf polygon/rect as a thin line; draw NOTHING if undrawn."""
        fh, fw = annotated.shape[:2]
        polys = self.shelf_polygons_pixels(camera_name if camera_name is not None else self._active_camera_name, fw, fh)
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
        shelf_polys: Sequence[np.ndarray] = (),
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
                    if shelf_polys:
                        if any(cv2.pointPolygonTest(sp, (wx, wy), False) >= 0 for sp in shelf_polys):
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
                except Exception:
                    pass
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
        except Exception:
            pass
        # Feed Serverless Store-Local Auto-Calibrator & Pilot Active-Learning Labeled Archive.
        # A confirmed zone entry is not a theft example, so it must not reach theft training data.
        is_zone_event = matched is not None and matched.get("event_type") in ZONE_EVENT_TYPES
        if v_low != "keep_evidence" and not is_zone_event:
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
        event_type: str = "theft",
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
            "event_type": event_type,
            "suspect_image_base64": base64.b64encode(crop_buf.tobytes()).decode("ascii"),
            "suspect_image_path": str(body_file.resolve()),
            "face_image_path": str(face_file.resolve()) if face_file is not None else "",
            "full_frame_path": str(full_file.resolve()),
            "video_path": str(clip_file.resolve()),
            "video_status": "recording",
            "video_duration_sec": 0.0,
            "status": "pending",
            "signal_timeline": build_signal_timeline(confidence, reason, calib_features=calib_features, ts_str=ts.strftime("%d.%m.%Y %H:%M:%S")),
            "calib_features": dict(calib_features) if calib_features else {},
            "detect_latency_ms": float(self.stats.get("latency_ms", 0.0)),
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
            if self.config.telegram_bot_token and self.config.telegram_chat_id and self._within_notify_hours():
                send_telegram_alert_async(
                    self.config.telegram_bot_token,
                    self.config.telegram_chat_id,
                    event,
                    body_image_path=body_file,
                    logger=self._logger,
                )
            send_email_alert_async(
                self.config.email_sender,
                self.config.email_password,
                self.config.email_receiver,
                self.config.smtp_server,
                self.config.smtp_port,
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
        self._cam_last_alert_ts[event["camera_name"]] = time.time()
        if self.on_alert is not None:
            self.on_alert(event)
        return event
