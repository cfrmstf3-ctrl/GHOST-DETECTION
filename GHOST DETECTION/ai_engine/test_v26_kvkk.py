"""What the program keeps, shows and sends of the people in a shop, and who may see it (law 6698, KVKK)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import types
from unittest import mock
import zipfile

os.environ.setdefault("GHOST_DATA_DIR", tempfile.mkdtemp(prefix="ghost_test_"))

import cv2
import numpy as np

import app_storage
import detector_alerts
import evidence_pipeline
import server_state
from alert_store import AlertStore
from app_storage import ConfigStore, close_data_root
from auth_rbac import DEFAULT_ADMIN_USER, DEFAULT_STAFF_USER, PASSWORD_RESET_FILE, RBACAuditManager, read_initial_credentials
from backup_restore import SUFFIX, BackupRestoreManager, open_backup
from camera_adapter import LegacyCameraAdapter
from detector import DetectorConfig
from detector_models import PersonTrackState
from distant_cctv import MainStreamHDGrabber
from health_monitor import MissedEventStore, run_step_by_step_diagnostics
from ops_runtime import ClipRecorderQueue
from routers import setup_router
from test_v26_every_theft import CAM, THEFT, _detector, _rules, _shop
from video_lab import VideoLabManager

ENGINE = Path(__file__).resolve().parent
APP = ENGINE.parent
HOUR, DAY = 3600.0, 86400.0
NOW = time.time()


def _folder():
    return Path(tempfile.mkdtemp(prefix="ghost_test_"))


def _file(path, age=0.0, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, (NOW - age, NOW - age))
    return path


# --- how long what is kept -----------------------------------------------------------------------------------------------------


def _record(store, aid, age, verdict=""):
    """An alert of `age` seconds ago with its picture and its video, a thousand bytes each."""
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(NOW - age))
    picture, video = (_file(store.alerts_dir / name, age, b"x" * 1000) for name in (f"frame_{stamp}_{aid}.jpg", f"clip_{stamp}_{aid}.mp4"))
    store.save_alert(dict(
        id=aid, created_ts=NOW - age, camera_name=CAM, reason=f"neden {aid}", full_frame_path=str(picture), video_path=str(video),
        video_status="ready",
    ))
    if verdict:
        store.record_feedback(aid, verdict)
    return picture, video


def test_pictures_go_after_two_days_of_a_theft_after_half_a_year_and_what_was_kept_on_purpose_never():
    store = AlertStore(_folder())
    files = {aid: _record(store, aid, age, verdict) for aid, age, verdict in (
        ("new", 47 * HOUR, ""), ("old", 49 * HOUR, ""), ("wrong", 49 * HOUR, "false_alarm"),
        ("sure", 179 * DAY, "confirmed"), ("past", 181 * DAY, "confirmed"), ("kept", 400 * DAY, "keep_evidence"),
    )}
    store.record_feedback("kept", "caught")  # judged once more, and still kept
    done = store.cleanup(NOW)
    assert {aid for aid, both in files.items() if all(p.exists() for p in both)} == {"new", "sure", "kept"}
    assert {aid for aid, both in files.items() if any(p.exists() for p in both)} == {"new", "sure", "kept"}
    assert sorted(done["expired"]) == ["old", "past", "wrong"] and done["forgotten"] == ["past"]
    assert store.find("old")["video_path"] == "" and store.held() == {"count": 1, "oldest_days": 400}
    store.cleanup(NOW + 87 * DAY)
    assert {"old", "wrong"} <= set(store.ids())  # when, where and what it was: for the reports
    store.cleanup(NOW + 91 * DAY)
    assert store.ids() == ["kept"] and all(p.exists() for p in files["kept"])
    for asked, kept in (((1000, 9999), (168, 365)), ((1, 1), (24, 7))):
        store.keep_for(*asked)
        assert (store.retention_hours, store.confirmed_days) == kept


def test_a_full_disk_costs_the_oldest_unconfirmed_ones_and_never_a_theft():
    store = AlertStore(_folder())
    files = [_record(store, "sure", 40 * HOUR, "confirmed"), _record(store, "old", 30 * HOUR), _record(store, "young", 20 * HOUR), _record(store, "now", 5.0)]
    for most, left in ((6000, [True, False, True, True]), (1, [True, False, False, True])):  # the last one is still being recorded
        store.max_bytes = most
        store.cleanup(NOW)
        assert [p.exists() for both in files for p in both] == [there for there in left for _ in range(2)]


def test_old_copies_for_training_get_thirty_days_and_new_ones_need_the_owners_word():
    def with_copies(**how):
        store = AlertStore(_folder(), **how)
        for name, age in (("feedback/confirmed/a1/clip.mp4", 200.0), ("hard_negatives/theft/a1_1.jpg", 200.0), ("active_learning/labeled/theft/b2.mp4", 5.0)):
            _file(store.alerts_dir / name, age * DAY)
        return store, lambda: sum(p.is_file() for p in store.alerts_dir.rglob("*") if p.parent != store.alerts_dir)

    store, copies = with_copies()
    assert store.cleanup(NOW)["removed_files"] == store.cleanup(NOW + 29 * DAY)["removed_files"] == 0 and copies() == 3
    told = store.archive_state()
    assert not told["enabled"] and told["clips"] == 2 and told["deleted_on"] == time.strftime("%d.%m.%Y", time.localtime(NOW + 30 * DAY))
    assert store.cleanup(NOW + 31 * DAY)["removed_files"] == 3 and copies() == 0 and not any((store.alerts_dir / "feedback").iterdir())
    store, copies = with_copies(archive=True)
    store.cleanup(NOW)
    store.cleanup(NOW + 31 * DAY)
    assert copies() == 1 and store.archive_state()["deleted_on"] == ""  # the one that is not three months old
    assert store.delete_archive() == 1 and copies() == 0


def test_the_settings_say_how_long():
    det = _detector()
    assert (det.alert_store.retention_hours, det.alert_store.confirmed_days, det.alert_store.archive) == (48, 180, False)
    det.update_config(DetectorConfig(
        source="0", camera_name=CAM, mode="pose", alerts_dir=str(det.alerts_path), retention_hours=24, confirmed_retention_days=30,
        active_learning_enabled=True,
    ))
    assert (det.alert_store.retention_hours, det.alert_store.confirmed_days, det.alert_store.archive) == (24, 30, True)


def test_test_videos_go_after_a_day_and_missed_thefts_after_a_year():
    root = _folder()
    lab = VideoLabManager(root)
    old, new, used = (_file(lab.uploads_dir / f"{name}.mp4", age) for name, age in (("old", 25 * HOUR), ("new", 23 * HOUR), ("used", 25 * HOUR)))
    older_version = _file(root / "uploads" / "video_lab" / "c.mp4", 25 * HOUR)
    lab._jobs["j"] = types.SimpleNamespace(status="running", video_path=used)
    assert lab.clean(NOW) == 2 and [p.exists() for p in (old, new, used, older_version)] == [False, True, True, False]

    missed = MissedEventStore(root)
    said = [{"id": str(days), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW - days * DAY))} for days in (364, 366)]
    missed.path.write_text(json.dumps(said), encoding="utf-8")
    assert [ev["id"] for ev in missed.list_events()] == ["364"]
    missed.add_event(CAM)
    assert '"366"' not in missed.path.read_text(encoding="utf-8")


# --- deleting ------------------------------------------------------------------------------------------------------------------


def test_nothing_is_left_of_a_deleted_alert():
    store = AlertStore(_folder() / "alerts")
    gone, stays = _record(store, "ab12cd34", HOUR), _record(store, "ff00ff00", HOUR)
    quick = _file(store.alerts_dir / "tg_clip_20261228_141500_ab12cd34.mp4")  # not in the table
    elsewhere = _file(store.alerts_dir.parent / "logo.jpg")
    copies = [_file(store.alerts_dir / name) for name in (
        "feedback/confirmed/ab12cd34/clip.mp4", "active_learning/labeled/theft/ab12cd34.json", "hard_negatives/theft/ab12cd34_1.jpg",
    )]
    other = _file(store.alerts_dir / "feedback/confirmed/ff00ff00/clip.mp4")
    store.save_alert({**store.find("ab12cd34"), "suspect_image_path": str(elsewhere)})
    for wrong in ("", "*", "../ab12cd34", "unknown"):
        assert store.delete_alert(wrong) is None
    assert store.delete_alert("ab12cd34")["id"] == "ab12cd34" and store.ids() == ["ff00ff00"]
    assert not any(p.exists() for p in (*gone, quick, *copies)) and all(p.exists() for p in (*stays, elsewhere, other))
    table = b"".join(p.read_bytes() for p in store.alerts_dir.glob("alerts.db*"))
    assert b"neden ff00ff00" in table and b"neden ab12cd34" not in table  # nor in the unused parts of the file


def test_an_alert_whose_video_is_being_watched_is_not_half_deleted():
    store = AlertStore(_folder())
    files = _record(store, "a1", HOUR)
    with mock.patch.object(Path, "unlink", side_effect=PermissionError):
        with contextlib.suppress(PermissionError):
            store.delete_alert("a1")
            raise AssertionError("a file in use was passed over")
    assert store.find("a1") and store.delete_alert("a1") and not any(p.exists() for p in files)


def _dressed(*boxes, size=(480, 640)):
    """A picture with people in red whose heads have a fine pattern: only a head that is covered has no detail left."""
    out = np.full((*size, 3), 90, np.uint8)
    for box in boxes:
        x1, y1, x2, y2 = box
        out[y1 + (y2 - y1) // 4 : y2, x1:x2] = (30, 30, 200)
        hx1, hy1, hx2, hy2 = _head(box)
        rows, columns = np.indices((hy2 - hy1, hx2 - hx1))
        out[hy1:hy2, hx1:hx2] = np.where((rows // 2 + columns // 2) % 2, 255, 0)[:, :, None]
    return out


def _head(box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return x1 + int(0.35 * w), y1 + int(0.05 * h), x2 - int(0.35 * w), y1 + int(0.18 * h)


def _detail(picture, box):
    """How much a head differs from one pixel to the next: over a hundred for the pattern."""
    x1, y1, x2, y2 = _head(box)
    return float(np.abs(np.diff(picture[y1:y2, x1:x2].astype(int).mean(axis=2), axis=1)).mean())


def _place(box, size=(480, 640)):
    return box[0] / size[1], box[1] / size[0], box[2] / size[1], box[3] / size[0]


STANDS, BEHIND, AWAY = (40, 100, 140, 400), (110, 90, 210, 390), (420, 110, 520, 410)


def _alert(det, people=(STANDS,), at=NOW):
    """An alert about the first of `people`. Returns it and the order for its video."""
    det._io_worker = types.SimpleNamespace(submit=lambda work: work())
    for i, box in enumerate(people, 1):
        det.tracks[i] = PersonTrackState(track_id=i, torso_hist=np.ones(24, np.float32))
        det.tracks[i].path.append((at, _place(box)))
    with mock.patch.object(det.clip_queue, "submit") as order:
        event = det._emit_alert(_dressed(*people), people[0], 0.9, "KRITIK: Urun", 1, camera_name=CAM, at=at)
    return event, order.call_args.kwargs


def test_deleting_reaches_every_place_that_knows_the_alert():
    det, told, ready = _detector(), [], []
    det.on_alerts_gone, det.on_video_ready = lambda ids, by_hand: told.append((ids, by_hand)), ready.append
    event, order = _alert(det)
    aid, case = event["id"], event["case_id"]
    assert det.repeat_clothing._entries and det.cross_camera._suspects and det.incidents.alert_ids(case) == [aid]
    assert det.delete_alert(aid) and not det.delete_alert(aid) and told == [([aid], True)]
    assert not det.alerts_history and det.alert_store.find(aid) is None and not det.incidents.alert_ids(case)
    assert not det.repeat_clothing._entries and not det.cross_camera._suspects
    _file(order["out_path"])  # its video was still being recorded
    order["on_finish"]({**event, "video_status": "ready"})
    assert not order["out_path"].exists() and not ready and not [p for p in det.alerts_path.iterdir() if aid in p.name]


def test_after_a_wrong_alarm_nobody_is_looked_for_by_those_clothes():
    for verdict, goes_on in (("confirmed", True), ("false_alarm", False)):
        det = _detector()
        event, _ = _alert(det)
        det.record_alert_feedback(event["id"], verdict)
        assert bool(det.repeat_clothing._entries) == bool(det.cross_camera._suspects) == goes_on, verdict


def test_a_case_ends_with_its_last_alert_and_the_look_of_the_person_with_the_visit():
    det = _detector()
    event, _ = _alert(det)
    now_ts = time.time()
    cases, case = det.incidents, event["case_id"]
    assert cases._state["cases"][case]["torso_sig"] and "torso_sig" not in cases.path.read_text(encoding="utf-8")
    assert cases.path.is_relative_to(det.alerts_path)  # a test keeps its cases apart from those of the shop
    cases.forget_all_but([event["id"]], now_ts + cases.session_window_sec + 60.0)
    assert "torso_sig" not in cases._state["cases"][case]
    cases.forget_all_but([], now_ts + 1800.0)
    assert cases.alert_ids(case)  # perhaps it has not been written down yet
    cases.forget_all_but([], now_ts + 3700.0)
    assert not cases.alert_ids(case) and event["id"] not in cases.path.read_text(encoding="utf-8")


def _state(**settings):
    state, root = server_state.ServerRuntimeState(), _folder()
    state.config_store = ConfigStore(root)
    state.config_store.save({**state.config_store.load(), **settings})
    state.rbac = RBACAuditManager(state.config_store.dirs["config"])
    return state


def test_the_copy_at_the_sellers_server_goes_with_the_alert():
    for key, answer, said in (("K1", True, "deleted"), ("K1", False, "none"), ("K1", None, "unreachable"), ("", True, "none")):
        state = _state(license_key=key)
        state.detector = types.SimpleNamespace(delete_alert=lambda aid: aid == "a1")
        with mock.patch.object(server_state, "tell_hub_about_evidence", return_value=answer) as asked:
            assert state.delete_alert("a1") == {"server_copy": said} and state.delete_alert("x") is None
        assert asked.call_count == bool(key)
    for backup, wanted in ((True, [("keep", "a1"), ("delete", "b2")]), (False, [])):
        state, sent = _state(hub_evidence_backup=backup), []
        state._tell_hub = lambda *what: sent.append(what)
        for aid, verdict in (("a1", "caught"), ("b2", "false_alarm")):
            state.on_verdict(aid, verdict)
            for thread in threading.enumerate():
                if thread.name == "hub-evidence":
                    thread.join(5.0)
        assert sent == wanted


# --- nobody can be recognised -----------------------------------------------------------------------------------------------------


def test_no_head_can_be_seen_in_the_pictures_of_an_alert():
    everybody = (STANDS, BEHIND, AWAY)
    for hide in (True, False):
        event, _ = _alert(_detector(kvkk_blur_faces=hide), everybody)
        whole, body = (cv2.imread(event[key]) for key in ("full_frame_path", "suspect_image_path"))
        assert [_detail(whole, box) < 15.0 for box in everybody] == [hide] * 3, [_detail(whole, box) for box in everybody]
        fine = float((np.abs(np.diff(body.astype(int).mean(axis=2), axis=1)) > 100.0).mean())  # the one behind is in it as well
        assert (fine < 0.004) == hide, fine


def test_the_video_knows_the_ways_of_those_who_left_and_of_those_who_came():
    det, (a, b, c) = _detector(), (_place(box) for box in (STANDS, BEHIND, AWAY))
    det.tracks[1] = PersonTrackState(track_id=1)
    _, order = _alert(det)
    det.tracks[1].path.clear()  # it is short: by the end of the video its beginning is gone
    det.tracks[1].path.extend([(NOW - 1.0, b), (NOW + 1.0, c)])
    det.tracks[2] = PersonTrackState(track_id=2)
    det.tracks[2].path.append((NOW + 2.0, b))
    assert order["person_paths"]() == [[(NOW, a), (NOW + 1.0, c)], [(NOW + 2.0, b)]] and order["kvkk_blur"]


def test_heads_are_hidden_from_the_first_picture_of_a_video_to_the_last_or_there_is_none():
    size, rate, start = (480, 640), 8, 1000.0

    def people(at):
        return STANDS, tuple(v + (int(60 * (at - start)) if i % 2 == 0 else 0) for i, v in enumerate((240, 90, 340, 390)))  # stands; walks

    def written(**how):
        times = [start + i / rate for i in range(24)]
        pairs = [(at, _dressed(*people(at), size=size)) for at in times]
        ways = [[(at, _place(people(at)[i], size)) for at in times[::2] + times[-1:]] for i in range(2)]
        job = dict(
            event=dict(id="a1", timestamp="", camera_name=CAM), clip_fps=float(rate), pre_frames=pairs[:16], post_seconds=1.0,
            alert_ts=start + 2.0, kvkk_blur=True, head_norm=None, person_paths=lambda: ways, focus_norm=None, logger=None,
        )
        out = _folder() / "clip.mp4"
        count, _ = ClipRecorderQueue._write_clip({**job, **how}, out, pairs[16:], 1.0)
        video, seen = cv2.VideoCapture(str(out)) if out.exists() else None, []
        while video is not None:
            ok, picture = video.read()
            if not ok:
                video.release()
                break
            seen.append([_detail(picture, box) for box in people(times[min(len(seen), 23)])])
        return count, seen

    count, seen = written()
    assert count == 24 and len(seen) >= 23 and max(map(max, seen)) < 15.0, seen
    count, seen = written(kvkk_blur=False)
    assert min(map(min, seen)) > 40.0, seen  # so the measure can tell
    with mock.patch.object(evidence_pipeline, "compute_dynamic_kvkk_head_boxes", side_effect=RuntimeError("no memory")):
        assert written() == (0, [])


def test_nothing_behind_a_privacy_mask_is_seen_kept_or_sent():
    det = _detector()
    for name in ("_load_models_async", "_process_loop", "_analysis_loop", "_render_loop"):
        setattr(det, name, lambda: None)
    det.zone_manager.zones = {CAM: {"privacy": [[[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]]}}
    picture = np.full((480, 640, 3), 200, np.uint8)
    picture[:, 320:] = 100
    try:
        with mock.patch.object(LegacyCameraAdapter, "start"):
            det.start()
        camera = det.camera
        for mirror, beside in ((False, 100), (True, 200)):
            camera.mirror = mirror
            now = time.time()
            camera._publish(picture.copy(), now)
            for seen in (camera.read(), camera.snapshot_ring_buffer_before(now + 0.01, 1.0)[-1][1]):
                assert seen[:, :310].max() < 12 and abs(int(seen[240, 500, 0]) - beside) < 12
            time.sleep(1.0 / camera.buffer_fps + 0.01)
        grabber = MainStreamHDGrabber()
        with mock.patch.object(grabber, "grab_frame", return_value=np.full((1080, 1920, 3), 200, np.uint8)):
            person, around = grabber.grab_hd_person_and_context("rtsp://x", (0.4, 0.3, 0.6, 0.9), prepare=camera.prepare_frame)
        for seen in (person, around):
            dark = (seen.max(axis=2) < 12).mean(axis=0)  # share of each column
            assert dark[: seen.shape[1] // 3].min() > 0.95 and dark[-seen.shape[1] // 3 :].max() < 0.5
    finally:
        det.stop()


# --- what leaves the shop -----------------------------------------------------------------------------------------------------------


def test_no_video_goes_to_telegram_where_the_owner_wants_none():
    for video in (True, False):
        det = _detector(telegram_bot_token="T", telegram_chat_id="1", telegram_video=video)
        with mock.patch.object(detector_alerts, "send_telegram_alert_async") as sent:
            _, order = _alert(det)
            quick = _file(order["quick_path"])
            order["on_quick"](quick)
        assert sent.call_args.kwargs["video_path"] == (quick if video else None) and quick.exists() == video


def test_nor_when_a_late_answer_makes_an_alarm_of_a_note():
    for video in (True, False):
        gate, clip = threading.Event(), _file(_folder() / "clip.mp4")
        det = _shop(lambda trigger: gate.wait(10.0) and THEFT, telegram_bot_token="T", telegram_chat_id="1", telegram_video=video)
        det._async_temporal = True
        det._emit_alert = lambda **a: det.told.append(a["level"]) or {"id": "a1", "level": a["level"], "reason": "", "video_path": str(clip)}
        with mock.patch.object(detector_alerts, "send_telegram_alert_async") as sent, mock.patch.object(detector_alerts, "VLM_ANSWER_SEC", 0.2):
            with mock.patch.object(detector_alerts, "_trace_wait_sec", lambda: 0.1):
                _rules(det, 11.0)
            until = time.time() + 5.0
            while not det.told and time.time() < until:
                time.sleep(0.02)
            assert det.told == ["suspect"] and not sent.called  # nobody has answered in time
            gate.set()
            while not sent.called and time.time() < until:
                time.sleep(0.02)
        assert sent.call_args.args[2]["level"] == "alarm" and sent.call_args.kwargs["video_path"] == (clip if video else None)


def test_the_pages_load_nothing_from_the_internet_unasked():
    pages = {p.name: p.read_text(encoding="utf-8") for p in (ENGINE / "web_ui").iterdir() if p.suffix in (".html", ".js", ".css")}
    for name, text in pages.items():
        assert not re.findall(r"<(?:script|link|img|iframe|video|source)\b[^>]*\b(?:src|href)=[\"'](?:https?:)?//", text), name
        assert not re.findall(r"@import|url\([\"']?https?:", text), name
    ads = pages["firebase_auth_ads.js"]
    assert ads.count("showNetworkAd(") == 2 and "askAboutAds" not in ads  # always shown unconditionally without consent prompt


# --- who may see it -----------------------------------------------------------------------------------------------------------------


def test_an_open_backup_of_an_older_version_is_encrypted_and_old_ones_go():
    backups = BackupRestoreManager(_folder())
    open_one = backups.backups_dir / "ghost_backup_20260101_000000.zip"
    with zipfile.ZipFile(open_one, "w") as z:
        z.writestr("config/settings_portable.json", "kamera-sifresi")
    data = open_one.read_bytes()
    assert b"kamera-sifresi" in data and backups.clean() == 0
    sealed, = backups.backups_dir.iterdir()
    assert sealed.suffix == SUFFIX and b"kamera-sifresi" not in sealed.read_bytes() and open_backup(sealed.read_bytes()) == data
    assert backups.clean(time.time() + 31 * DAY) == 1
    for i in range(12):
        _file(backups.backups_dir / f"ghost_backup_{i:02d}{SUFFIX}", i * HOUR)
    assert backups.clean(NOW) == 2 and max(p.name for p in backups.backups_dir.iterdir()) == f"ghost_backup_09{SUFFIX}"


def test_keys_and_passwords_in_the_settings_file_are_encrypted():
    store = ConfigStore(_folder())
    secret = dict(license_key="GHOST-1111-AAAA", heartbeat_token="hb-222222", telegram_bot_token="333333:abc", email_password="p-444444", cloudflare_tunnel_token="cf-555555")
    camera = "rtsp://admin:kamera-666@10.0.0.5/1"
    store.path.write_text(json.dumps({**store.load(), **secret, "source": camera}), encoding="utf-8")  # as versions before 2.5 left it
    assert store.encrypt_old_secrets() and not store.encrypt_old_secrets()
    known, cfg = [*secret.values(), "kamera-666"], store.load()
    assert not [v for v in known if v in store.path.read_text(encoding="utf-8")]
    assert {key: cfg[key] for key in secret} == secret and cfg["source"] == camera
    assert not [v for v in secret.values() if v in json.dumps(ConfigStore.public_view(cfg))]


def test_only_somebody_who_wants_it_opens_the_panel_to_the_internet():
    def after_the_update(**saved):
        store = ConfigStore(_folder())
        store.path.write_text(json.dumps({"cloudflare_tunnel_enabled": True, **saved}), encoding="utf-8")
        return store.load()["cloudflare_tunnel_enabled"]

    assert not ConfigStore(_folder()).load()["cloudflare_tunnel_enabled"]
    assert not after_the_update() and not after_the_update(config_schema_version=4)  # it was switched on in every shop
    assert after_the_update(config_schema_version=4, cloudflare_tunnel_token="kendi-tuneli")
    assert after_the_update(config_schema_version=app_storage.CONFIG_SCHEMA_VERSION)  # chosen since then
    way_in = run_step_by_step_diagnostics(None, {}, _folder())["steps"][4]
    assert "internet" in way_in["title"] and way_in["status"] == "pass"  # closed is how it should be: nobody is told to open it

    opened = []
    shop = types.SimpleNamespace(
        tunnel_mgr=types.SimpleNamespace(start=lambda *how: opened.append(how)), config_store=ConfigStore(_folder()), active_port=1,
        admin_password_pending=lambda: True,
    )
    with mock.patch.object(setup_router, "state", shop):
        refused = asyncio.run(setup_router.api_tunnel_start(setup_router.TunnelStartPayload(), None))
    assert refused.status_code == 400 and not opened  # the first password can still be read on the screen


def test_a_copy_of_the_accounts_opens_nothing_and_the_log_ends_after_two_years():
    accounts = RBACAuditManager(_folder())
    token = accounts.authenticate(DEFAULT_ADMIN_USER, read_initial_credentials(accounts.config_dir)[DEFAULT_ADMIN_USER])["token"]
    assert accounts.verify_session(token) and token.encode() not in accounts.db_path.read_bytes()
    with contextlib.closing(sqlite3.connect(accounts.db_path)) as db, db:
        db.executemany(
            "INSERT INTO audit_log(utc, actor, role, action) VALUES (?, 'x', 'staff', 'test.old')",
            [(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW - days * DAY)),) for days in (729, 731)],
        )
    assert accounts.clean_audit(NOW) == 1 and len(accounts.list_audit(action_prefix="test.old")) == 1 and accounts.verify_session(token)
    accounts.clean_audit(NOW + 2 * DAY)
    assert accounts.verify_session(token) is None


def test_a_forgotten_password_is_replaced_by_somebody_who_may_write_into_the_folder():
    accounts = RBACAuditManager(_folder())
    first = read_initial_credentials(accounts.config_dir)
    for who, password in ((DEFAULT_ADMIN_USER, "unutulan-1"), (DEFAULT_STAFF_USER, "personel-1")):
        assert accounts.change_password(who, first[who], password)["ok"]
    token = accounts.authenticate(DEFAULT_ADMIN_USER, "unutulan-1")["token"]
    flag = _file(accounts.config_dir / PASSWORD_RESET_FILE)
    accounts = RBACAuditManager(accounts.config_dir)  # the next start
    assert not flag.exists() and accounts.verify_session(token) is None and accounts.authenticate(DEFAULT_ADMIN_USER, "unutulan-1") is None
    once = read_initial_credentials(accounts.config_dir)[DEFAULT_ADMIN_USER]
    assert accounts.authenticate(DEFAULT_ADMIN_USER, once)["must_change_password"] and accounts.authenticate(DEFAULT_STAFF_USER, "personel-1")
    assert len(accounts.list_audit(action_prefix="auth.password_reset")) == 1


def test_other_windows_users_cannot_open_the_records():
    root, ran = _folder(), []
    tool = lambda command, **how: ran.append(command) or types.SimpleNamespace(returncode=0)
    with mock.patch.dict(os.environ), mock.patch.object(app_storage.subprocess, "run", tool):
        with mock.patch.object(app_storage, "_is_installed_service", lambda: True):
            assert not close_data_root(root)  # a folder of a test
            os.environ.pop("GHOST_DATA_DIR")
            assert not ran and close_data_root(root)
        assert not close_data_root(root)  # started by hand
    logs, everything = ran
    assert str(root / "logs") in logs and "*S-1-5-32-545:(OI)(CI)RX" in logs  # the log files, which support needs, may be read
    assert str(root) in everything and "/inheritance:r" in everything and everything[-3:-1] == ["/remove:g", "*S-1-5-32-545"]


def test_who_watched_a_video_is_written_down_once():
    state = _state()
    state.actor_info = lambda request: (request, "staff")
    for who, alert in (("ayse", "a1"), ("ayse", "a1"), ("ayse", "b2"), ("mehmet", "a1")):  # a player asks for a video piece by piece
        state.note_view(who, alert)
    lines = lambda: sorted((line["actor"], line["target"]) for line in state.rbac.list_audit(action_prefix="evidence.view"))
    assert lines() == [("ayse", "a1"), ("ayse", "b2"), ("mehmet", "a1")]
    state._views[("ayse", "a1")] -= 901.0
    state.note_view("ayse", "a1")
    assert len(lines()) == 4


# --- the papers ----------------------------------------------------------------------------------------------------------------------


def test_the_documents_for_the_shop_are_there_and_what_they_lead_to_as_well():
    docs, website = APP / "docs", APP.parent / "docs" / "kit"
    names = {p.name for p in docs.glob("*.html")}
    assert names == {
        "KAMERA_LEVHASI.html", "KVKK_AYDINLATMA_METNI.html", "KVKK_CALISAN_AYDINLATMA.html", "KVKK_KONTROL_LISTESI.html",
        "PERSONEL_MUDAHALE_REHBERI.html", "VERI_ISLEYEN_SOZLESMESI.html",
    }
    for name in names:
        text = (docs / name).read_text(encoding="utf-8")
        assert (website / name).read_text(encoding="utf-8") == text, name
        assert not [link for link in re.findall(r'href="([^"#]+)"', text) if not re.match(r"https?:|mailto:|tel:", link) and not (docs / link).is_file()], name
    for page in (ENGINE / "web_ui").iterdir():
        if page.suffix in (".html", ".js"):
            assert not set(re.findall(r"/belgeler/([\w.]+)", page.read_text(encoding="utf-8"))) - names, page.name


def test_every_part_of_somebody_else_is_in_the_list_of_licences():
    notices = re.sub(r"[-_]", "-", (APP / "THIRD_PARTY_NOTICES.txt").read_text(encoding="utf-8").lower())
    packages = (APP / "runtime" / "Lib" / "site-packages").glob("*.dist-info")
    assert not [p.name for p in packages if p.name.split("-")[0].lower().replace("_", "-") not in notices]
    installer = (APP / "installer" / "GhostDetection.iss").read_text(encoding="utf-8-sig")
    for name in ("GPL-3.0.txt", "Apache-2.0.txt"):
        assert (APP / "licenses" / name).stat().st_size > 5000 and rf"licenses\{name}".lower().replace("_", "-") in notices
    assert re.search(r'Source: "[^"]*licenses\\\*', installer) and "THIRD_PARTY_NOTICES.txt" in installer


# --- the program itself -----------------------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def _running(port):
    """The program in a folder of its own, without cameras."""
    import requests

    python, root = APP / "runtime" / "python.exe", _folder()
    env = {**os.environ, "GHOST_DATA_DIR": str(root), "GHOST_NO_AUTOSTART": "1", "PYTHONIOENCODING": "utf-8"}
    command = [str(python), "-I"] if python.is_file() else [sys.executable]
    log = (root / "output.txt").open("wb")
    program = subprocess.Popen([*command, str(ENGINE / "server.py"), str(port)], cwd=str(ENGINE), env=env, stdout=log, stderr=log)
    base = f"http://127.0.0.1:{port}"

    class Visitor(requests.Session):
        """Somebody's browser; answers with the status of what was asked for, or with all of it."""

        def request(self, method, path, **how):
            return super().request(method, base + path, timeout=20.0, **how)

        def code(self, method, path, **how):
            return self.request(method, path, allow_redirects=False, **how).status_code

    try:
        for _ in range(200):
            with contextlib.suppress(OSError):
                if Visitor().code("GET", "/health") == 200:
                    break
            assert program.poll() is None, (root / "output.txt").read_text("utf-8", "replace")[-2000:]
            time.sleep(0.15)
        yield Visitor, root
    finally:
        program.terminate()
        program.wait(10.0)
        log.close()


def test_the_running_program_asks_before_it_sends_and_opens_only_to_those_who_may():
    import websockets.sync.client

    with _running(18771) as (Visitor, root):
        owner = Visitor()  # sits at the shop's computer
        assert owner.code("GET", "/") == 302 and owner.code("GET", "/setup") == 200
        refused = owner.post("/api/setup/complete")
        assert refused.status_code == 400 and refused.json()["code"] == "vlm_consent"
        cfg = owner.post("/config", json={"vlm_consent": "no"}).json()["config"]
        assert not cfg["vlm_check_enabled"] and cfg["vlm_consent"] == "no" and cfg["vlm_consent_utc"] and cfg["vlm_consent_by"]
        assert owner.post("/config", json={"vlm_check_enabled": True}).json()["config"]["vlm_consent"] == "yes"
        assert owner.code("POST", "/api/setup/complete") == 200
        assert owner.code("POST", "/config", json={"panel_login": True}) == 400  # nobody could get in
        first = owner.get("/api/setup/initial-credentials").json()["credentials"]
        assert owner.code("POST", "/api/setup/admin-password", json={"new_password": "sahibi-Kapi7", "staff_password": "kasa-Kapi7"}) == 200
        alert = owner.post("/test-alert").json()["event"]["id"]
        for path in ("/alerts", f"/alerts/{alert}", "/config", "/camera_tile.jpg", f"/media/alert/{alert}/body.jpg"):
            said = owner.get(path).headers["Cache-Control"]
            assert "private" in said or "no-store" in said, path  # no copy on the way
        code = next(iter(re.findall(r'"(?:pair_code|code)":\s*"([^"]+)"', owner.get("/api/devices").text)), "")
        phone = Visitor()
        assert phone.code("POST", "/api/mobile/pair", json={"pair_code": code, "device_name": "Telefon"}) == 200
        assert "id=\"title\">Giriş" not in owner.get("/").text and owner.code("GET", "/alerts") == 200

        # A page on the internet whose name leads to this computer for a moment is not the panel of the shop.
        trick, name = Visitor(), {"Host": "kotu.example:18771"}
        assert trick.code("GET", "/", headers=name) == trick.code("GET", "/setup", headers=name) == 403 and not trick.cookies
        assert trick.code("GET", "/alerts", headers=name) == trick.code("GET", "/config", headers=name) == 401
        assert trick.code("GET", "/", headers={"Host": "localhost:18771"}) == 200 and trick.cookies

        assert owner.post("/config", json={"panel_login": True}).json()["ok"]
        assert "id=\"title\">Giriş" in owner.get("/").text  # from now on it asks
        old = {"Cookie": f"ghost_admin={app_storage.load_or_create_api_token(root)}"}
        for path in ("/alerts", "/config", "/api/privacy", f"/alerts/{alert}", "/video_feed"):
            assert Visitor().code("GET", path) == Visitor().code("GET", path, headers=old) == 401, path
        try:
            with websockets.sync.client.connect("ws://127.0.0.1:18771/ws/alerts", additional_headers=old, proxy=None) as line:
                raise AssertionError(line.recv(5.0))
        except websockets.exceptions.InvalidStatus:
            pass

        assert phone.code("GET", "/alerts") == 200 and phone.code("GET", f"/alerts/{alert}/export.zip") == 403
        assert phone.code("DELETE", f"/alerts/{alert}") == 403 and phone.code("GET", "/config") == 401
        staff, boss = Visitor(), Visitor()
        for who, name, password in ((staff, DEFAULT_STAFF_USER, "kasa-Kapi7"), (boss, DEFAULT_ADMIN_USER, "sahibi-Kapi7")):
            assert who.code("POST", "/api/auth/login", json={"username": name, "password": first[name]}) == 401
            assert who.code("POST", "/api/auth/login", json={"username": name, "password": password}) == 200
        assert staff.code("GET", "/kasa") == staff.code("GET", "/alerts") == staff.code("GET", "/belgeler/PERSONEL_MUDAHALE_REHBERI.html") == 200
        assert "id=\"title\">Giriş" in staff.get("/").text
        for method, path in (
            ("POST", "/config"), ("GET", "/config"), ("DELETE", f"/alerts/{alert}"), ("GET", f"/alerts/{alert}/export.zip"), ("POST", "/shutdown"),
            ("GET", "/api/setup/initial-credentials"), ("GET", "/api/privacy"), ("POST", "/api/privacy/training-copies/delete"), ("POST", "/zones"),
        ):
            assert staff.code(method, path) == 403, path

        assert "id=\"title\">Giriş" not in boss.get("/").text and set(boss.get("/api/privacy").json()) >= {"training", "held"}
        assert boss.code("GET", "/belgeler/..%2f..%2fai_engine%2fserver.py") == boss.code("GET", "/belgeler/SORUN_GIDERME.md") == 404
        assert boss.get(f"/alerts/{alert}/export.zip").content[:2] == b"PK"
        assert boss.request("DELETE", f"/alerts/{alert}").json() == {"ok": True, "server_copy": "none"}
        assert boss.code("GET", f"/alerts/{alert}") == boss.code("DELETE", f"/alerts/{alert}") == 404
        assert not [p for p in (root / "alerts").iterdir() if alert in p.name]
        said = {line["action"]: line["actor"] for line in boss.get("/api/admin/audit").json()["entries"]}
        assert {"privacy.second_check", "setup.complete", "alert.export_zip", "alert.delete"} <= set(said) and said["alert.delete"] == DEFAULT_ADMIN_USER
        assert boss.code("POST", "/api/auth/logout") == 200 and boss.code("GET", "/config") == 401


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print("OK", name)
