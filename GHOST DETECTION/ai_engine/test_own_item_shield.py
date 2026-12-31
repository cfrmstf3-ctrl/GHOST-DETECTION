"""Tests for Multi-Signal Own-Item Immunity Shield (OwnItemShield) & Always-On Ads.

Covers:
  1. Pocket -> Belly / Waistband / Under-shirt (same hand & cross-hand Right->Left).
  2. Bidirectional T+0..15s pocket exit -> phone checking -> pocket/belly return.
  3. Skeleton posture & gaze tilt (entered frame already looking down at phone or ear call).
  4. Visual object patch HSV continuity between pocket exit and belly/waist tuck.
  5. End-to-end detector pipeline veto (suppresses crop spikes, insertion, waist/crouch, VLM rescue).
  6. Anti-bypass real-theft guarantees (drawn shelf grasp, rapid plunge + head scan, reported_lately).
  7. Ads unconditionally displayed without asking user permission, plus VLM prompt hardening.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import types
from unittest import mock

os.environ.setdefault("GHOST_DATA_DIR", tempfile.mkdtemp(prefix="ghost_own_shield_test_"))

import cv2
import numpy as np

import detector
from body_intake_rule import (
    ALERT_MESSAGE,
    BodyIntakeState,
    OwnItemShield,
)
from detector import DetectorConfig, ShopliftingDetector
from detector_models import PersonTracker
from fast_backend import NativeResult, _BoxesResult, _KeypointsResult

AI_DIR = Path(__file__).resolve().parent
REPO_ROOT = AI_DIR.parents[1]
BBOX = (180, 90, 280, 380)  # torso_w ~ 60, shoulders y=140, hips y=260
SIZE = (480, 960)


def _kps(
    l_wrist=(188.0, 325.0),
    r_wrist=(272.0, 325.0),
    l_elbow=None,
    r_elbow=None,
    nose=(230.0, 110.0),
    l_eye=(222.0, 104.0),
    r_eye=(238.0, 104.0),
    l_ear=(212.0, 106.0),
    r_ear=(248.0, 106.0),
    l_sh=(200.0, 140.0),
    r_sh=(260.0, 140.0),
    l_hip=(205.0, 260.0),
    r_hip=(255.0, 260.0),
):
    kps = np.zeros((17, 2), dtype=np.float32)
    confs = np.zeros((17,), dtype=np.float32)
    if l_elbow is None:
        l_elbow = (194.0, 232.0) if l_wrist[1] > 300 else (min(l_sh[0], l_wrist[0]) - 26.0, max(l_sh[1] + 45.0, l_wrist[1] - 12.0))
    if r_elbow is None:
        r_elbow = (266.0, 232.0) if r_wrist[1] > 300 else (max(r_sh[0], r_wrist[0]) + 26.0, max(r_sh[1] + 45.0, r_wrist[1] - 12.0))
    pts = {
        0: nose, 1: l_eye, 2: r_eye, 3: l_ear, 4: r_ear,
        5: l_sh, 6: r_sh, 7: l_elbow, 8: r_elbow,
        9: l_wrist, 10: r_wrist, 11: l_hip, 12: r_hip,
    }
    for idx, pt in pts.items():
        if pt is not None:
            kps[idx] = [pt[0], pt[1]]
            confs[idx] = 0.92
    return kps, confs


def test_pocket_to_belly_same_hand_vertical_pull_is_silent():
    """Pulling own item straight up from right pants pocket in front of chest and tucking into belly -> ZERO alert."""
    intake = BodyIntakeState()
    shield = OwnItemShield()
    saw_kendinden = False
    saw_returned = False

    for step in range(28):
        now = 100.0 + step * 0.2
        if step < 4:
            # Right hand in right pants pocket
            rw, re = (262.0, 272.0), (288.0, 222.0)
        elif step < 14:
            # Pulled straight UP in front of chest (facing camera, never leaves torso sideways!)
            rw, re = (232.0, 148.0), (272.0, 198.0)
        else:
            # Tucked into center belly / waistband / under shirt
            rw, re = (230.0, 242.0), (276.0, 232.0)
        kps, cf = _kps(r_wrist=rw, r_elbow=re)
        out = intake.update(now, kps, cf, BBOX)
        sh = shield.update(
            now, kps, cf, BBOX,
            intake_state=out["state"],
            intake_own_returned=bool(out.get("own_returned")),
        )
        if out["state"] == "KENDINDEN":
            saw_kendinden = True
        if sh["returned"]:
            saw_returned = True
        assert not out["alert"], f"Pocket->belly must never alert at step {step}"

    assert saw_kendinden, "Vertical pocket pull in front of chest must enter KENDINDEN"
    assert saw_returned, "Tucking own item into belly must trigger bidirectional return"
    assert shield.is_vetoed(100.0 + 27 * 0.2 + 1.0), "Return cool-off must stay active"


def test_direct_pocket_to_belly_and_cross_hand_transfer():
    """1) Direct pocket -> belly without leaving torso, 2) Right pocket -> Left hand -> Belly."""
    # Case A: direct pocket_R -> belly_waist
    sh_a = OwnItemShield()
    returned_a = False
    for step in range(12):
        now = 200.0 + step * 0.2
        if step < 4:
            rw, re = (262.0, 272.0), (288.0, 222.0)  # pocket_R
        else:
            rw, re = (230.0, 238.0), (276.0, 232.0)  # belly_waist
        kps, cf = _kps(r_wrist=rw, r_elbow=re)
        res = sh_a.update(now, kps, cf, BBOX)
        if res["returned"]:
            returned_a = True
    assert returned_a and sh_a.is_vetoed(202.5) and "pocket_R->belly_waist" in sh_a.reason

    # Case B: Right hand pulls from right pocket -> hands to Left hand at chest -> Left hand tucks into belly
    intake = BodyIntakeState()
    sh_b = OwnItemShield()
    returned_b = False
    for step in range(22):
        now = 300.0 + step * 0.2
        if step < 3:
            lw, le = (188.0, 325.0), (194.0, 232.0)
            rw, re = (262.0, 272.0), (288.0, 222.0)  # right pocket
        elif step < 9:
            # Right hand brings item up to chest; left hand meets it (handoff!)
            lw, le = (224.0, 152.0), (186.0, 198.0)
            rw, re = (236.0, 152.0), (274.0, 198.0)
        else:
            # Right hand drops idle; left hand tucks item into belly/waistband
            lw, le = (228.0, 240.0), (182.0, 232.0)
            rw, re = (272.0, 325.0), (266.0, 232.0)
        kps, cf = _kps(l_wrist=lw, r_wrist=rw, l_elbow=le, r_elbow=re)
        out = intake.update(now, kps, cf, BBOX)
        res = sh_b.update(now, kps, cf, BBOX, intake_state=out["state"], intake_own_returned=bool(out.get("own_returned")))
        assert not out["alert"], f"Cross-hand pocket->belly must never alert at step {step}"
        if res["returned"]:
            returned_b = True
    assert returned_b and sh_b.is_vetoed(305.0)


def test_bidirectional_15s_phone_check_cycle():
    """T+0s pocket exit -> T+3..14s holding & looking at phone -> T+15s back into pocket/belly -> ZERO alert."""
    intake = BodyIntakeState()
    shield = OwnItemShield()
    returned = False
    for step in range(90):  # 18s at 5Hz
        now = 400.0 + step * 0.2
        if step < 3:
            rw, re = (262.0, 272.0), (288.0, 222.0)  # T+0s in pocket
            nose, l_ear, r_ear = (230.0, 110.0), (212.0, 106.0), (248.0, 106.0)
        elif step < 75:  # T+0.6s .. T+15.0s viewing phone in chest zone, head pitched down
            rw, re = (235.0, 165.0), (274.0, 208.0)
            nose, l_ear, r_ear = (230.0, 118.0), (212.0, 104.0), (248.0, 104.0)
        else:  # T+15.0s .. T+18.0s return to belly/pocket
            rw, re = (230.0, 240.0), (276.0, 232.0)
            nose, l_ear, r_ear = (230.0, 110.0), (212.0, 106.0), (248.0, 106.0)
        kps, cf = _kps(r_wrist=rw, r_elbow=re, nose=nose, l_ear=l_ear, r_ear=r_ear)
        out = intake.update(now, kps, cf, BBOX)
        res = shield.update(now, kps, cf, BBOX, intake_state=out["state"], intake_own_returned=bool(out.get("own_returned")))
        assert not out["alert"], f"T+15s phone check must not alert at step {step}"
        if res["returned"]:
            returned = True
    assert returned and shield.is_vetoed(419.0)


def test_entered_frame_already_viewing_phone_or_ear_call():
    """No prior pocket exit: downward head pitch + steady chest hand OR ear phone call -> arms own-item shield."""
    # Case A: downward gaze at steady phone in front of chest, then tucked into belly
    sh_gaze = OwnItemShield()
    returned_gaze = False
    for step in range(18):
        now = 500.0 + step * 0.2
        if step < 10:
            # Looking down at steady hand in chest viewing zone (nose y=118 > ear y=104)
            rw, re = (234.0, 168.0), (272.0, 208.0)
            nose, l_ear, r_ear = (232.0, 118.0), (212.0, 104.0), (248.0, 104.0)
        else:
            # Tucked into belly/waistband
            rw, re = (230.0, 242.0), (276.0, 232.0)
            nose, l_ear, r_ear = (230.0, 110.0), (212.0, 106.0), (248.0, 106.0)
        kps, cf = _kps(r_wrist=rw, r_elbow=re, nose=nose, l_ear=l_ear, r_ear=r_ear)
        res = sh_gaze.update(now, kps, cf, BBOX)
        if res["returned"]:
            returned_gaze = True
    assert returned_gaze and sh_gaze.is_vetoed(504.5)

    # Case B: ear phone call hold (>= 0.4s), then placed in pocket
    sh_call = OwnItemShield()
    returned_call = False
    for step in range(14):
        now = 600.0 + step * 0.2
        if step < 7:
            rw, re = (252.0, 112.0), (288.0, 165.0)  # wrist right next to right ear (248, 106)
        else:
            rw, re = (262.0, 272.0), (288.0, 222.0)  # into right pocket
        kps, cf = _kps(r_wrist=rw, r_elbow=re)
        res = sh_call.update(now, kps, cf, BBOX)
        if res["returned"]:
            returned_call = True
    assert returned_call and sh_call.is_vetoed(603.5)


def test_visual_object_patch_continuity():
    """Textured personal phone patch seen leaving pocket matches patch entering belly -> high visual_match score."""
    shield = OwnItemShield()
    max_vis = 0.0

    def _frame_with_phone(cx, cy):
        fr = np.full((480, 640, 3), 75, dtype=np.uint8)
        x1, y1 = int(cx) - 10, int(cy) - 14
        x2, y2 = int(cx) + 10, int(cy) + 14
        # Distinctive blue-cyan glowing phone screen with bright border
        cv2.rectangle(fr, (x1, y1), (x2, y2), (240, 210, 40), -1)
        cv2.rectangle(fr, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (255, 130, 20), -1)
        return fr

    for step in range(14):
        now = 700.0 + step * 0.2
        if step < 3:
            rw, re = (262.0, 272.0), (288.0, 222.0)  # pocket_R
        elif step < 9:
            rw, re = (232.0, 150.0), (272.0, 198.0)  # held up at chest
        else:
            rw, re = (230.0, 242.0), (276.0, 232.0)  # tucked into belly
        hx = rw[0] + 0.30 * (rw[0] - re[0])
        hy = rw[1] + 0.30 * (rw[1] - re[1])
        fr = _frame_with_phone(hx, hy)
        kps, cf = _kps(r_wrist=rw, r_elbow=re)
        res = shield.update(now, kps, cf, BBOX, frame=fr)
        max_vis = max(max_vis, float(res["visual_match"]))
    assert max_vis >= 0.78, f"Expected HSV patch visual match >= 0.78, got {max_vis:.3f}"


def test_anti_bypass_real_shelf_theft_head_scan_and_reported_lately():
    """Real thefts MUST NEVER be suppressed by OwnItemShield!"""
    shelf_poly = np.array([[310, 110], [430, 110], [430, 290], [310, 290]], dtype=np.int32)

    # Anti-bypass 1: Pocket exit -> genuine drawn shelf grasp -> MUST DISARM immediately!
    sh1 = OwnItemShield()
    for step in range(14):
        now = 800.0 + step * 0.2
        if step < 3:
            rw, re = (262.0, 272.0), (288.0, 222.0)  # pocket
        elif step < 6:
            rw, re = (232.0, 150.0), (272.0, 198.0)  # exited pocket -> armed!
        else:
            rw, re = (355.0, 190.0), (310.0, 190.0)  # slow grasp inside drawn shelf polygon!
        kps, cf = _kps(r_wrist=rw, r_elbow=re)
        res = sh1.update(now, kps, cf, BBOX, shelf_polys=[shelf_poly])
        if step == 5:
            assert res["active"], "Should be armed right after pocket exit"
    assert not sh1.is_vetoed(802.6), "Drawn shelf grasp must immediately disarm OwnItemShield!"

    # Anti-bypass 2: Outward reach + rapid downward plunge + head scanning -> posture immunity DISABLED!
    sh2 = OwnItemShield()
    saw_theft_kin = False
    for step in range(10):
        now = 900.0 + step * 0.2
        if step < 5:
            rw, re = (355.0, 170.0), (310.0, 170.0)  # far outside at shelf
        else:
            # Rapid downward plunge into waist/pocket while scanning left/right
            rw, re = (245.0, 170.0 + (step - 4) * 26.0), (280.0, 220.0)
        kps, cf = _kps(r_wrist=rw, r_elbow=re, nose=(232.0, 118.0), l_ear=(212.0, 104.0), r_ear=(248.0, 104.0))
        res = sh2.update(now, kps, cf, BBOX, head_scanning=True)
        if res["theft_kinematics"]:
            saw_theft_kin = True
        assert not res["active"], f"Rapid plunge + head scan must never arm OwnItemShield at step {step}"
    assert saw_theft_kin

    # Anti-bypass 3: reported_lately=True -> immediately disarmed!
    sh3 = OwnItemShield()
    k1, c1 = _kps(r_wrist=(262.0, 272.0), r_elbow=(288.0, 222.0))
    sh3.update(1000.0, k1, c1, BBOX)
    k2, c2 = _kps(r_wrist=(232.0, 150.0), r_elbow=(272.0, 198.0))
    assert sh3.update(1000.2, k2, c2, BBOX)["active"]
    assert not sh3.update(1000.4, k2, c2, BBOX, reported_lately=True)["active"]


def test_end_to_end_detector_pipeline_vetoes_pocket_to_belly_even_with_crop_spike():
    """Full ShopliftingDetector._analyze_frame: pocket -> belly with shoplifting_model=0.78 -> ZERO alert & ZERO VLM call."""
    folder = os.path.join(tempfile.mkdtemp(prefix="ghost_own_e2e_"), "alerts")
    hands_stub = types.SimpleNamespace(works=False, add=lambda *a, **k: None, ask=lambda *a, **k: None, ask_ahead=lambda *a, **k: None)
    with mock.patch.object(detector, "HandStates", lambda: hands_stub):
        det = ShopliftingDetector(
            DetectorConfig(source="0", camera_name="Kamera 1", mode="pose", alerts_dir=folder, vlm_check_enabled=True)
        )
    det._active_camera_name = "Kamera 1"
    det.shelves = {}
    det.zone_manager.zones = {}
    det.zone_manager.save = lambda: None
    det._async_temporal = False
    det.tracker = PersonTracker(max_missed=20)
    # Keep crop normal while hand merely rests in pocket, then spike aggressively (0.85)
    # throughout the entire pocket-exit + chest-hold + belly-tuck phase!
    phase_score = [0.10, 0.75]
    det._run_shop_crop_batch = lambda frame, boxes: [(phase_score[0], phase_score[1], 10.0) for _ in boxes]
    det._run_shop_crop_check = lambda *a, **k: (phase_score[0], phase_score[1], 10.0)
    det._run_candidate_crop_check = lambda *a, **k: dict(item_found=False, item_box=None, item_conf=0.0, bag_box=None, phone=False)
    det._refine_distant_person_pose = lambda *a, **k: (None, None)
    det._refine_distant_person_pose_batch = lambda frame, size, boxes: [(None, None) for _ in boxes]
    det._submit_temporal_async = lambda *a, **k: dict(mm_prob=0.1, mm_thr=0.63, t_shop=0.1, t_place=0.0, veto_placing=False)
    det.skeleton_graph = types.SimpleNamespace(analyze_sequence=lambda steps: dict(prob=0.0, phone_veto=0.0, return_veto=0.0))

    emitted = []
    vlm_asked = []
    det._emit_alert = lambda **kw: emitted.append(kw) or {"id": "1"}
    det.vlm_verifier = types.SimpleNamespace(verify=lambda *a, **k: vlm_asked.append(k) or {"available": True, "verdict": "own_item", "confidence": 0.95}, resting=False)

    frame = np.full((*SIZE, 3), 90, dtype=np.uint8)
    for step in range(24):
        now = 1200.0 + step * 0.2
        if step < 4:
            phase_score[0], phase_score[1] = 0.10, 0.75
            rw, re = (262.0, 272.0), (288.0, 222.0)  # right pocket
        elif step < 12:
            phase_score[0], phase_score[1] = 0.85, 0.02
            rw, re = (232.0, 150.0), (272.0, 198.0)  # straight up in front of chest
        else:
            phase_score[0], phase_score[1] = 0.85, 0.02
            rw, re = (230.0, 240.0), (276.0, 232.0)  # tucked into belly
        kps, cf = _kps(r_wrist=rw, r_elbow=re)
        res = NativeResult(
            _BoxesResult(np.array([BBOX], np.float32), np.array([0.92], np.float32), np.array([0.0], np.float32)),
            {0: "person"},
            SIZE,
            keypoints=_KeypointsResult(kps[None, :, :], cf[None, :]),
        )
        det._analyze_frame(frame, tracker=det.tracker, result=res, frame_ts=now, raw_frame=frame)

    assert not emitted, f"Pocket -> belly must emit ZERO alerts, got {emitted}"
    assert not vlm_asked, f"Pocket -> belly must burn ZERO VLM calls, got {vlm_asked}"
    assert not det._cues, f"Pocket -> belly must queue ZERO pending VLM cues, got {len(det._cues)}"
    st = next(iter(det.tracks.values()))
    assert st.own_shield.is_vetoed(1200.0 + 23 * 0.2 + 0.5)


def test_ads_always_shown_without_prompt_and_vlm_prompts_updated():
    """Ads must load unconditionally without asking permission, and VLM prompts must cover pocket->belly."""
    ads_js = (AI_DIR / "web_ui" / "firebase_auth_ads.js").read_text(encoding="utf-8")
    index_html = (AI_DIR / "web_ui" / "index.html").read_text(encoding="utf-8")

    assert "askAboutAds" not in ads_js
    assert "gösterilsin mi" not in ads_js
    assert "ghost_ads_choice" not in ads_js
    assert "showNetworkAd(bar," in ads_js
    assert '"ads.json"' in ads_js and '"ad-video.html"' in ads_js

    assert 'id="rowAds"' not in index_html
    assert 'id="btnAdsChoice"' not in index_html
    assert 'id="ghostAdBanner"' in index_html

    for prompt_file in (REPO_ROOT / "central_hub" / "hub_server.py", REPO_ROOT / "docs" / "api" / "vlm" / "verify.js"):
        txt = prompt_file.read_text(encoding="utf-8")
        assert "belly/waistband/under-shirt" in txt, f"Missing belly/waistband own_item rule in {prompt_file.name}"
        assert "looking down at/using their own phone" in txt, f"Missing phone-gaze own_item rule in {prompt_file.name}"
        assert "CHECK PERSONAL OWN ITEMS FIRST" in txt, f"Missing own-item-first Gemini guidance in {prompt_file.name}"


def test_gemini_own_item_suppresses_light_alert_and_arms_shield():
    """When Gemini answers own_item (even on alarm or eco profile!), ZERO red light, ZERO alert, and own_shield arms."""
    from alert_decision import DecisionInputs, INSERT_TRIGGER
    from detector_models import PersonTrackState
    from last_look import Held
    from vlm_verifier import apply_vlm_verdict, is_own_item_verdict

    # 1) apply_vlm_verdict drops BOTH suspect and alarm when Gemini says own_item (>=0.50) or normal mentioning phone
    for lvl in ("suspect", "alarm"):
        res_lvl, _ = apply_vlm_verdict(
            {"available": True, "verdict": "own_item", "confidence": 0.62, "reason_tr": "Kendi telefonunu cebine koydu"},
            lvl,
            INSERT_TRIGGER,
            "Kural",
        )
        assert res_lvl is None, f"own_item conf=0.62 must drop {lvl} completely!"
        res_norm, _ = apply_vlm_verdict(
            {"available": True, "verdict": "normal", "confidence": 0.80, "reason_tr": "Kisi kendi telefonunu cebine koymaktadir."},
            lvl,
            INSERT_TRIGGER,
            "Kural",
        )
        assert res_norm is None, f"normal with own-phone reason must drop {lvl} completely!"
    assert is_own_item_verdict({"available": True, "verdict": "own_item", "confidence": 0.55})
    assert not is_own_item_verdict({"available": True, "verdict": "normal", "confidence": 0.95, "reason_tr": ""})

    # 2) Full detector report path on BOTH balanced AND eco profiles: Gemini own_item -> ZERO light, ZERO alert, shield armed
    for prof in ("balanced", "eco"):
        folder = os.path.join(tempfile.mkdtemp(prefix=f"ghost_vlm_own_{prof}_"), "alerts")
        hands_stub = types.SimpleNamespace(works=False, add=lambda *a, **k: None, ask=lambda *a, **k: None, ask_ahead=lambda *a, **k: None)
        with mock.patch.object(detector, "HandStates", lambda: hands_stub):
            det = ShopliftingDetector(
                DetectorConfig(
                    source="0",
                    camera_name="Kamera 1",
                    mode="pose",
                    alerts_dir=folder,
                    vlm_check_enabled=True,
                    performance_profile=prof,
                )
            )
        det._async_temporal = False
        det._pace_video_models = lambda: None
        det._movement_trace = lambda tube, spare: None
        emitted = []
        asked = []
        det._emit_alert = lambda **kw: emitted.append(kw) or {"id": "1", "level": kw.get("level", "alarm")}
        det.vlm_verifier = types.SimpleNamespace(
            verify=lambda *a, **k: asked.append(k) or {
                "available": True,
                "verdict": "own_item",
                "confidence": 0.68,
                "reason_tr": "Kendi telefonunu beline koydu",
            },
            resting=False,
            no_answer="",
            calls_today=1,
            last_quota={},
        )
        st = PersonTrackState(track_id=7, first_seen=0.0)
        st.last_bbox = BBOX
        pic = np.full((240, 320, 3), 90, dtype=np.uint8)
        inp = DecisionInputs(
            now=50.0, s_score=0.8, n_score=0.05, s_peak=0.8, shop_ema=0.8, hist_len=4,
            t_shop=0.85, t_place=0.05, mm_p=0.8, mm_thr=0.63, veto_placing=False,
            rule_alert=True, bag_alert=False, skel_prob=0.7, skel_hard_neg=False,
            run_shop_now=True, cooldown_ok=True, phone_ok=True, own_ok=True,
            in_cashier=False, near_shelf=False, sensitivity=0.65, conf_t=0.52,
            t_mean=0.85, t_checks=6, t_dual=True, item_gone=True,
        )
        held = Held(
            50.0, INSERT_TRIGGER, "", inp, True,
            dict(
                frame=pic, bbox=BBOX, confidence=0.90, reason="Kural", track_id=7,
                camera_name="Kamera 1", camera=None, at=50.0,
                tube=[pic], vlm_tube=[(50.0, pic, None)], spare=None, calib_features={},
            ),
        )
        det._report(st, held, 50.0)
        assert len(asked) == 1, f"Gemini VLM must be asked on {prof} profile!"
        assert not emitted, f"Gemini own_item must emit ZERO alerts on {prof} profile, got {emitted}"
        assert st.alert_shown_until <= 50.0, f"Red alert light must stay OFF on {prof} profile!"
        assert st.own_shown_until > 50.0, "Green 'Kendi esyasi' label must activate after Gemini own_item!"
        assert st.own_shield.is_vlm_own_vetoed(52.0), "VLM own-item shield must stay active for the episode!"
        assert ("Kamera 1", 7) not in det._focus_until, "Focus ring must NOT flash on Gemini own_item!"

        # Immediate follow-up INSERT_TRIGGER within the same own-item episode is suppressed locally without burning quota!
        det._report(st, held, 52.0)
        assert len(asked) == 1 and not emitted, "Follow-up same-episode trigger must stay silent without extra VLM call!"

        # Genuine drawn shelf grasp later MUST immediately disarm the VLM own-item shield!
        shelf_poly = np.array([[310, 110], [430, 110], [430, 290], [310, 290]], dtype=np.int32)
        for step in range(4):
            kps, cf = _kps(r_wrist=(355.0, 190.0), r_elbow=(310.0, 190.0))
            st.own_shield.update(53.0 + step * 0.2, kps, cf, BBOX, shelf_polys=[shelf_poly])
        assert not st.own_shield.is_vlm_own_vetoed(54.0), "Shelf grasp must disarm VLM own-item shield!"

    # 3) Entered frame ALREADY holding phone with intake_state='DISARDAN' (no prior pocket touch) -> STILL arms shield!
    sh_dis = OwnItemShield()
    returned_dis = False
    for step in range(18):
        now = 900.0 + step * 0.2
        if step < 10:
            rw, re = (234.0, 168.0), (272.0, 208.0)
            nose, l_ear, r_ear = (232.0, 118.0), (212.0, 104.0), (248.0, 104.0)
            ist = "DISARDAN"
        else:
            rw, re = (230.0, 242.0), (276.0, 232.0)
            nose, l_ear, r_ear = (230.0, 110.0), (212.0, 106.0), (248.0, 106.0)
            ist = "GIZLI"
        kps, cf = _kps(r_wrist=rw, r_elbow=re, nose=nose, l_ear=l_ear, r_ear=r_ear)
        res = sh_dis.update(now, kps, cf, BBOX, intake_state=ist)
        if res["returned"]:
            returned_dis = True
    assert returned_dis and sh_dis.is_vetoed(904.5), "Phone gaze + tuck must NOT be wiped out by DISARDAN/GIZLI!"


def test_repeated_own_item_then_immediate_theft_without_shelf_polygons_is_detected():
    """Exact field scenario: shopper puts own item in/out TWICE, then 1s later reaches outward & steals (no shelf polygons!) -> MUST DETECT!"""
    intake = BodyIntakeState()
    shield = OwnItemShield()

    # 1) Repeated own-item pocket -> chest -> belly cycle TWICE -> ZERO alert!
    t = 1500.0
    for _cycle in range(2):
        for step in range(12):
            t += 0.2
            if step < 3:
                rw, re = (262.0, 272.0), (288.0, 222.0)  # pocket_R
            elif step < 7:
                rw, re = (232.0, 152.0), (272.0, 198.0)  # chest viewing
            else:
                rw, re = (230.0, 240.0), (276.0, 232.0)  # belly return
            kps, cf = _kps(r_wrist=rw, r_elbow=re)
            out = intake.update(t, kps, cf, BBOX)
            sh = shield.update(t, kps, cf, BBOX, intake_state=out["state"], intake_own_returned=bool(out.get("own_returned")))
            assert not out["alert"], f"Own-item cycle must not alert at t={t:.1f}"
    assert shield.is_vetoed(t), "Shield should be active right after own-item return"

    # 2) IMMEDIATELY (next frame!) reaches outward to grab an item from desk/shelf (NO shelf_polys!) -> shield MUST disarm at once!
    saw_disarm = False
    saw_theft_alert = False
    for step in range(16):
        t += 0.2
        if step < 6:
            # Reaching far outward to desk/shelf on the right (x=355, outside 0.68*torso_w chest zone)
            rw, re = (355.0, 190.0), (310.0, 190.0)
        else:
            # Rapidly tucking stolen item into right pants pocket / belly
            rw, re = (262.0, 272.0), (288.0, 222.0)
        kps, cf = _kps(r_wrist=rw, r_elbow=re)
        out = intake.update(t, kps, cf, BBOX)
        if out.get("needs_item_check"):
            intake.mark_external_source(str(out.get("active_item_side") or "R"), t)
            out["state"] = "DISARDAN"
        sh = shield.update(t, kps, cf, BBOX, intake_state=out["state"], intake_own_returned=bool(out.get("own_returned")))
        if sh["disarmed"]:
            saw_disarm = True
        if out["alert"] and not sh["active"]:
            saw_theft_alert = True

    assert saw_disarm, "Outward reach right after own-item return MUST immediately disarm OwnItemShield!"
    assert not shield.is_vetoed(t), "Shield must NOT re-arm during immediate post-own-item theft!"
    assert saw_theft_alert, "Immediate theft right after repeated own-item cycles MUST trigger alert!"
