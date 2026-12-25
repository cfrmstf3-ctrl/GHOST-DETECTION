"""Verification suite for v2.3 Pro upgrades:
1. Interactive Telegram Command Center (inline buttons + /durum /ozet /sustur /ac + auth guard)
2. Zero-cost Pose-based KVKK Face Blur (photo + MP4 clip)
3. 1-Click Official Turkish Police/Legal Evidence ZIP (RESMI_VAKA_TUTANAGI.html + SHA-256)
4. Camera Tamper / Blackout / Signal-Loss Guard + Auto Low-Light Enhancement
5. FastAPI route registration & setup wizard checks
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np

from evidence_pipeline import (
    blur_faces_for_kvkk,
    create_kvkk_blurred_video,
    estimate_head_box_pixels,
)
from incident_manager import IncidentCaseManager
from smart_analytics import CameraHealthGuard, enhance_low_light_if_needed
from telegram_bot import TelegramCommandBot, build_alert_inline_keyboard


def test_telegram_inline_buttons_and_commands():
    kb_json = build_alert_inline_keyboard("abc12345")
    kb = json.loads(kb_json)
    rows = kb["inline_keyboard"]
    assert rows[0][0]["callback_data"] == "claim:abc12345"
    assert rows[1][0]["callback_data"] == "confirm:abc12345"
    assert rows[1][1]["callback_data"] == "false:abc12345"

    claimed: list = []
    feedbacks: list = []

    class DummyDet:
        stats = {"fps": 58.4, "connected_cameras": 4, "camera_count": 4}
        slots = [1, 2, 3, 4]
        alerts_history = [
            {"id": "abc12345", "status": "caught"},
            {"id": "def67890", "status": "false_alarm"},
            {"id": "ghi11111", "status": "pending"},
        ]

        def __init__(self):
            self.muted_until = 0.0

        def set_telegram_muted_until(self, ts: float):
            self.muted_until = ts

    det = DummyDet()
    bot = TelegramCommandBot(
        get_config=lambda: {"store_name": "Merkez Market", "telegram_chat_id": "-100999", "kvkk_blur_faces": True},
        get_detector=lambda: det,
        on_claim=lambda aid, actor: (claimed.append((aid, actor)) or {"id": aid, "claimed_by": actor}),
        on_feedback=lambda aid, verdict, reason: (feedbacks.append((aid, verdict, reason)) or {"status": verdict}),
    )

    # Unauthorized chat must be ignored
    res_unauth = bot.handle_update(
        {"callback_query": {"id": "q0", "from": {"first_name": "Yabanci"}, "message": {"chat": {"id": -100111}}, "data": "claim:abc12345"}},
        token="",
    )
    assert res_unauth["ok"] is False and res_unauth["ignored"] == "unauthorized_chat"
    assert not claimed

    # Authorized claim / confirm / false callbacks
    for data_str in ("claim:abc12345", "confirm:abc12345", "false:abc12345"):
        res = bot.handle_update(
            {"callback_query": {"id": "q1", "from": {"first_name": "Ahmet"}, "message": {"chat": {"id": -100999}, "message_id": 7}, "data": data_str}},
            token="",
        )
        assert res["ok"] is True

    assert claimed == [("abc12345", "Ahmet")]
    assert feedbacks[0] == ("abc12345", "confirmed", "")
    assert feedbacks[1] == ("abc12345", "false_alarm", "telegram_personel")

    # Slash commands
    r_durum = bot.execute_command("/durum", [])
    assert "Merkez Market" in r_durum and "4/4" in r_durum
    r_ozet = bot.execute_command("/ozet", [])
    assert "Doğrulanan Hırsızlık: 1" in r_ozet and "Yanlış Alarm: 1" in r_ozet
    r_mute = bot.execute_command("/sustur", ["25"])
    assert "25 dakika" in r_mute and bot.is_muted() and det.muted_until > time.time()
    r_unmute = bot.execute_command("/ac", [])
    assert "yeniden açıldı" in r_unmute and not bot.is_muted()


def test_kvkk_pose_face_blur_photo_and_video(tmp_path: Path):
    # High-contrast checkerboard image so blur difference is unmistakable
    img = np.zeros((320, 240, 3), dtype=np.uint8)
    img[::4, :, :] = 255
    img[:, ::4, 1] = 200
    bbox = (60, 40, 180, 290)
    kps = np.zeros((17, 2), dtype=np.float32)
    confs = np.zeros((17,), dtype=np.float32)
    # Head keypoints around (120, 75)
    kps[0] = [120, 75]
    kps[1] = [110, 68]
    kps[2] = [130, 68]
    confs[:3] = 0.9

    hb = estimate_head_box_pixels(bbox, img.shape[:2], kps=kps, confs=confs)
    assert hb is not None and hb[0] < 120 < hb[2] and hb[1] < 75 < hb[3]

    blurred = blur_faces_for_kvkk(img, bbox=bbox, kps=kps, confs=confs)
    # Face center was blurred (changed); lower body (y=240..280) remained pixel-identical
    face_diff = float(np.mean(np.abs(blurred[65:85, 110:130].astype(np.float32) - img[65:85, 110:130].astype(np.float32))))
    body_diff = float(np.mean(np.abs(blurred[240:280, 90:150].astype(np.float32) - img[240:280, 90:150].astype(np.float32))))
    assert face_diff > 15.0
    assert body_diff == 0.0

    # Video KVKK blur copy
    src_mp4 = tmp_path / "orig.mp4"
    dst_mp4 = tmp_path / "tg_orig.mp4"
    writer = cv2.VideoWriter(str(src_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (240, 320))
    for _ in range(10):
        writer.write(img)
    writer.release()
    head_norm = (hb[0] / 240.0, hb[1] / 320.0, hb[2] / 240.0, hb[3] / 320.0)
    assert create_kvkk_blurred_video(src_mp4, dst_mp4, head_norm) is True
    assert dst_mp4.is_file() and dst_mp4.stat().st_size > 1024


def test_official_turkish_evidence_zip_with_sha256(tmp_path: Path):
    cfg_dir = tmp_path / "cfg"
    alerts_dir = tmp_path / "alerts"
    cfg_dir.mkdir()
    alerts_dir.mkdir()

    snap = alerts_dir / "body_1.jpg"
    full = alerts_dir / "full_1.jpg"
    clip = alerts_dir / "clip_1.mp4"
    img = np.full((120, 160, 3), 90, dtype=np.uint8)
    cv2.imwrite(str(snap), img)
    cv2.imwrite(str(full), img)
    clip.write_bytes(b"FAKE_MP4_PAYLOAD_FOR_SHA_CHECK_1234567890")

    mgr = IncidentCaseManager(cfg_dir, alerts_dir)
    ev = {
        "id": "a1b2c3d4",
        "timestamp": "19.12.2026 12:45:00",
        "camera_name": "Kozmetik Reyonu",
        "confidence": 91.5,
        "status": "caught",
        "reason": "Ürün cebe gizlendi",
        "suspect_image_path": str(snap),
        "full_frame_path": str(full),
        "video_path": str(clip),
    }
    mgr.assign_case(ev)
    zbytes = mgr.build_alert_zip("a1b2c3d4", [ev], store_name="Test Market")
    assert zbytes is not None and len(zbytes) > 500

    with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
        names = set(zf.namelist())
        assert "RESMI_VAKA_TUTANAGI.html" in names
        assert "SHA256_BUTUNLUK_IMZALARI.txt" in names
        assert "vaka_tutanagi.txt" in names
        assert "01_kanit_video_a1b2c3d4.mp4" in names
        assert "01_odak_foto_a1b2c3d4.jpg" in names
        assert "01_tam_kare_a1b2c3d4.jpg" in names

        expected_clip_sha = hashlib.sha256(clip.read_bytes()).hexdigest()
        sha_txt = zf.read("SHA256_BUTUNLUK_IMZALARI.txt").decode("utf-8")
        html_txt = zf.read("RESMI_VAKA_TUTANAGI.html").decode("utf-8")
        assert expected_clip_sha in sha_txt
        assert expected_clip_sha in html_txt
        assert "Test Market" in html_txt and "Mağaza Yetkilisi" in html_txt


def test_camera_tamper_guard_and_auto_low_light():
    # Low light short-circuits on bright image and lifts dark image
    bright = np.full((180, 320, 3), 150, dtype=np.uint8)
    out_b, enh_b, _ = enhance_low_light_if_needed(bright, enabled=True)
    assert enh_b is False and out_b is bright

    dark = np.full((180, 320, 3), 30, dtype=np.uint8)
    out_d, enh_d, _ = enhance_low_light_if_needed(dark, enabled=True)
    assert enh_d is True and float(np.mean(out_d)) > float(np.mean(dark)) + 15.0

    # Tamper guard: normal textured image -> blackout sustained >= 4s -> alert + cooldown
    guard = CameraHealthGuard(sustain_sec=4.0, signal_loss_sec=20.0, cooldown_sec=300.0)
    rng = np.random.default_rng(42)
    textured = rng.integers(40, 210, size=(180, 320, 3), dtype=np.uint8)
    assert guard.update("Kamera 1", textured, now=100.0) is None

    black = np.zeros((180, 320, 3), dtype=np.uint8)
    assert guard.update("Kamera 1", black, now=101.0) is None
    assert guard.update("Kamera 1", black, now=103.5) is None
    ev = guard.update("Kamera 1", black, now=105.5)
    assert ev is not None and ev["kind"] == "blackout"
    # Cooldown prevents immediate spam
    assert guard.update("Kamera 1", black, now=110.0) is None

    # Signal loss on a second camera that was previously live
    assert guard.update("Kamera 2", textured, now=200.0) is None
    assert guard.check_signal_lost("Kamera 2", now=210.0) is None
    lost = guard.check_signal_lost("Kamera 2", now=225.0)
    assert lost is not None and lost["kind"] == "signal_lost"


def test_lamps_off_is_no_sabotage_and_a_covered_lens_is_told_once():
    rng = np.random.default_rng(3)
    shelves = cv2.resize(rng.integers(30, 220, size=(9, 16, 3), dtype=np.uint8), (320, 180), interpolation=cv2.INTER_NEAREST)
    noise = lambda: rng.normal(0.0, 1.5, shelves.shape)
    lamps_off = lambda: np.clip(shelves * 0.03 + noise(), 0, 255).astype(np.uint8)
    hand_on_it = lambda: np.clip(np.linspace(0, 9, 320)[None, :, None] + noise(), 0, 255).astype(np.uint8)
    clock = np.array(hand_on_it())
    clock[8:14, 8:60:3] = 235  # an IP camera writes the time into the picture, also with a cover on it

    def play(guard, now, seconds, picture, step=0.2):
        told = [ev["kind"] for i in range(int(seconds / step)) if (ev := guard.update("K", picture(), now + i * step))]
        return now + seconds, told

    guard = CameraHealthGuard(sustain_sec=4.0, cooldown_sec=300.0)
    now, told = play(guard, 1000.0, 10, lambda: shelves)
    assert not told
    now, told = play(guard, now, 1300, lamps_off, step=1.0)
    assert not told  # it used to alarm every five minutes until morning
    now, told = play(guard, now, 10, lambda: shelves)
    now, told = play(guard, now, 900, hand_on_it, step=1.0)
    assert told == ["blackout"]
    now, told = play(guard, now, 10, lambda: shelves)
    now, told = play(guard, now, 10, lambda: clock)
    assert told == ["blackout"]  # covered once more


def test_reid_velocity_tracker_shelf_occlusion_and_crossing():
    from detector_models import IoUTracker

    tracker = IoUTracker(max_missed=35)
    # Scene with 2 distinct shoppers: Red coat moving right, Blue coat moving left
    def make_scene(red_x: int, blue_x: int | None):
        frm = np.full((360, 640, 3), 210, dtype=np.uint8)
        boxes = []
        if red_x is not None:
            cv2.rectangle(frm, (red_x, 80), (red_x + 70, 260), (20, 25, 220), -1)  # BGR red coat
            boxes.append([red_x, 80, red_x + 70, 260])
        if blue_x is not None:
            cv2.rectangle(frm, (blue_x, 80), (blue_x + 70, 260), (220, 40, 20), -1)  # BGR blue coat
            boxes.append([blue_x, 80, blue_x + 70, 260])
        return frm, np.asarray(boxes, dtype=np.float32)

    # 1) Establish velocity moving right (+16 px/tick) for Red and left (-16 px/tick) for Blue
    red_id = blue_id = -1
    for step in range(4):
        frm, boxes = make_scene(80 + step * 16, 460 - step * 16)
        ids = tracker.assign(boxes, frame=frm)
        if step == 0:
            red_id, blue_id = int(ids[0]), int(ids[1])
        else:
            assert int(ids[0]) == red_id and int(ids[1]) == blue_id

    # 2) Red disappears behind a shelf pillar for 6 frames while Blue keeps walking
    for step in range(4, 10):
        frm, boxes = make_scene(None, 460 - step * 16)
        ids = tracker.assign(boxes, frame=frm)
        assert int(ids[0]) == blue_id

    # 3) Red re-emerges further along its rightward walking trajectory -> MUST recover exact same red_id!
    frm, boxes = make_scene(205, 300)
    ids = tracker.assign(boxes, frame=frm)
    assert int(ids[0]) == red_id, f"Expected shelf re-emergence ID={red_id}, got {ids[0]}"
    assert int(ids[1]) == blue_id

    # 4) Crossing anti-swap test: Red and Blue cross right through the same overlap zone
    frm, boxes = make_scene(245, 255)
    ids_cross1 = tracker.assign(boxes, frame=frm)
    assert int(ids_cross1[0]) == red_id and int(ids_cross1[1]) == blue_id

    # After crossing (Red now on the right, Blue on the left) -> IDs MUST NOT swap!
    frm, boxes = make_scene(280, 220)
    ids_cross2 = tracker.assign(boxes, frame=frm)
    assert int(ids_cross2[0]) == red_id and int(ids_cross2[1]) == blue_id


def test_evidence_follows_a_person_whose_track_id_flips() -> None:
    import numpy as np
    from detector import ShopliftingDetector

    det = ShopliftingDetector.__new__(ShopliftingDetector)
    det.tracks, det._lost_tracks = {}, {}
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:, :160] = (30, 40, 200)
    frame[:, 160:] = (200, 60, 20)
    box = (60, 40, 110, 180)
    first = det._get_or_restore_track(1, frame, box, 100.0, {1})
    first.last_seen, first.last_bbox = 100.0, box
    first.sustained.update(100.0, 0.8)

    # Still on screen (slow PC, one second between frames): a second person next to them gets a clean state.
    assert det._get_or_restore_track(2, frame, (70, 40, 120, 180), 101.0, {1, 2}) is not first
    det.tracks.pop(2)
    # Other clothes at the same place: not the same person.
    other = frame.copy()
    other[:, :160] = (200, 60, 20)
    assert det._get_or_restore_track(3, other, box, 101.0, {3}) is not first
    det.tracks.pop(3)
    # Same clothes, same place, new id one second later: evidence continues, old id is gone.
    again = det._get_or_restore_track(4, frame, (64, 40, 114, 180), 101.0, {4})
    assert again is first and again.track_id == 4 and 1 not in det.tracks
    assert again.sustained.update(101.0, 0.7)[1] == 2


def test_temporal_models_take_turns_and_their_mean_is_used() -> None:
    import threading
    from types import SimpleNamespace

    import numpy as np
    from detector import ShopliftingDetector
    from detector_models import PersonTrackState

    calls = []

    class Verifier:
        available = has_second = True

        def predict_with_embedding(self, crops):
            calls.append("main")
            return "shoplifting", 0.9, {"normal": 0.05, "placing": 0.05, "shoplifting": 0.9}, None

        def predict_second(self, crops):
            calls.append("second")
            return 0.5

    det = ShopliftingDetector.__new__(ShopliftingDetector)
    det._profile_key, det._aux_loaded_once, det._aux_lock = "balanced", True, threading.Lock()
    det._active_camera_name = "K"
    det.temporal_verifier = Verifier()
    det.multimodal_head = SimpleNamespace(available=False, threshold=0.63)
    det.skeleton_clf = SimpleNamespace(available=False)
    det.skeleton_graph = SimpleNamespace(analyze_sequence=lambda seq: {"prob": 0.0})
    det.config = SimpleNamespace(sensitivity=0.65)
    det.calibrator = SimpleNamespace(get_threshold_offset=lambda cam: 0.0)
    st = PersonTrackState(track_id=1)
    st.crop_tube.extend(np.zeros((112, 112, 3), dtype=np.uint8) for _ in range(8))
    run = det._verify_candidate_multimodal
    seen = [round(run(st, now=float(t), bf={})["t_shop"], 3) for t in (10, 12, 14)]
    assert calls == ["main", "second", "main"]
    assert seen == [0.9, 0.7, 0.7]
    assert list(st.temp_shop_hist) == [0.9, 0.9]  # the ensemble keeps seeing the main model only


def test_shipped_second_temporal_model_runs() -> None:
    import numpy as np
    from temporal_verifier import TemporalActionVerifier

    tv = TemporalActionVerifier()
    assert tv.available and tv.has_second
    p = tv.predict_second([np.full((112, 112, 3), 90, dtype=np.uint8)] * 16)
    assert p is not None and 0.0 <= p <= 1.0
