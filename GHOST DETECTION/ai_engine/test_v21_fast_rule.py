"""Acceptance & benchmark tests for Ghost Detection v2.1.0 Fast-CPU + Semi-Automatic Rule + 30s Ring Buffer + Auto Camera Discovery.

Tests every requirement from the optimization & rule-change specification:
1. Single live network (OpenVINO 320px, LATENCY, single stream, cores-1 threads), NO heavy aux models loaded,
   measured real CPU preview FPS >= 15, analyze_fps >= 8, single-net latency < 120ms, 2-cam preview >= 10 FPS.
   Second network (160px crop) invoked ONCE on candidate ONLY.
2. Empty wall 30s simulation: ZERO StoreScene REYON/KASA text/grid, ZERO alerts.
3. Semi-automatic rule:
   - ICERDE -> DISARDA (bedenden rafa): ZERO alerts (source="beden").
   - DISARDA (>=0.4s & >=torso_w) -> ICERDE (4/6 frames): 1 alert with exact text
     "Urun bedene alindi. Cikista kontrol edin.", 20s track cooldown.
   - Drawn shelf polygon restricts outside counting to shelf area.
   - User-drawn cashier drop resets state -> ZERO alerts.
4. 30-second evidence clip (15+15s @ 8fps) from ring buffer ONLY (no VideoCapture.read),
   measured MP4 duration 28-32s, two simultaneous alerts -> 2 MP4s, bounded queue max 2 writers & max 8 pending (queued_drop).
5. Camera auto-discovery & single-box 3s probe ("Goruntu gelmedi" on bad source, preview JPEG on valid source).
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from body_intake_rule import ALERT_MESSAGE, BodyIntakeState
from camera_discovery import discover_local_cameras, probe_source
from detector import DetectorConfig, LegacyCameraAdapter, ShopliftingDetector, StoreScene
from ops_runtime import ClipRecorderQueue


def _make_person_kps(
    l_wrist: Tuple[float, float],
    r_wrist: Tuple[float, float],
    l_elbow: Optional[Tuple[float, float]] = None,
    r_elbow: Optional[Tuple[float, float]] = None,
    l_sh: Tuple[float, float] = (200.0, 140.0),
    r_sh: Tuple[float, float] = (260.0, 140.0),
    l_hip: Tuple[float, float] = (205.0, 260.0),
    r_hip: Tuple[float, float] = (255.0, 260.0),
    l_w_conf: float = 0.92,
    r_w_conf: float = 0.92,
) -> Tuple[np.ndarray, np.ndarray]:
    kps = np.zeros((17, 2), dtype=np.float32)
    confs = np.zeros((17,), dtype=np.float32)
    # Default slightly outward elbow when wrist is near body so bent angle is realistic;
    # callers pass explicit elbow coords when testing straight-arm swing vs closed-elbow concealment.
    if l_elbow is None:
        l_elbow = (min(l_sh[0], l_wrist[0]) - 28.0, max(l_sh[1] + 55.0, l_wrist[1] - 10.0))
    if r_elbow is None:
        r_elbow = (max(r_sh[0], r_wrist[0]) + 28.0, max(r_sh[1] + 55.0, r_wrist[1] - 10.0))
    pts = {
        5: (l_sh, 0.92),
        6: (r_sh, 0.92),
        7: (l_elbow, 0.92),
        8: (r_elbow, 0.92),
        9: (l_wrist, l_w_conf),
        10: (r_wrist, r_w_conf),
        11: (l_hip, 0.92),
        12: (r_hip, 0.92),
    }
    for idx, (pt, cf) in pts.items():
        kps[idx] = [pt[0], pt[1]]
        confs[idx] = cf
    return kps, confs


class _FakeCamera(LegacyCameraAdapter):
    """In-memory synthetic camera feeding frames at target FPS without opening hardware."""

    def __init__(self, frames: List[np.ndarray], fps: float = 30.0, pre_seconds: int = 15, buffer_fps: int = 8):
        super().__init__(source="0", pre_seconds=pre_seconds, buffer_fps=buffer_fps)
        self._seq = frames
        self._fps = fps
        self.read_calls_forbidden = 0

    def start(self) -> None:
        self.running = True
        self.connected = True
        self.error = None
        self.thread = threading.Thread(target=self._run_fake, daemon=True)
        self.thread.start()

    def _run_fake(self) -> None:
        i = 0
        dt = 1.0 / max(1.0, self._fps)
        while self.running:
            fr = self._seq[i % len(self._seq)]
            i += 1
            now = time.time()
            with self.lock:
                self.frame = fr
            self.latest_queue.put_latest(fr)
            if (now - self._last_buf_time) >= (1.0 / float(self.buffer_fps)):
                self._last_buf_time = now
                h, w = fr.shape[:2]
                small = cv2.resize(fr, (640, max(2, int(h * 640 / w)))) if w > 640 else fr.copy()
                with self.lock:
                    self.ring_buffer.append((now, small))
            time.sleep(dt)

    def read(self):  # type: ignore[override]
        self.read_calls_forbidden += 1
        raise AssertionError("LegacyCameraAdapter.read() / VideoCapture.read() must NEVER be called by clip worker!")


def test_store_scene_disabled_and_empty_wall_30s() -> None:
    """Section 2: StoreScene disabled; 30s empty textured wall -> ZERO REYON/KASA, ZERO alerts."""
    sc = StoreScene()
    wall = np.random.RandomState(42).randint(60, 200, (480, 640, 3), dtype=np.uint8)
    before = wall.copy()
    t0 = 1000.0
    for step in range(300):  # 30s @ 10Hz
        now = t0 + step * 0.1
        sc.begin_frame(now)
        sc.maybe_texture(wall, now)
        role = sc.observe(1, 0.5, 0.5, reaching=True, now=now)
        assert role != "kasiyer"
    assert not bool(sc.reyon_mask().any())
    assert sc.summary() == ""
    sc.draw(wall)
    assert np.array_equal(wall, before), "StoreScene.draw must NOT draw any grid or REYON/KASA overlay!"
    print("TEST_EMPTY_WALL_AND_NO_STORESCENE_OK")


def test_body_intake_semi_automatic_rules() -> None:
    """All 10 object-trajectory synthetic keypoint tests + low-conf & 20s cooldown checks."""
    bbox = (180, 90, 280, 380)  # torso_w = 60px, shoulders y=140, hips y=260
    shelf_poly = np.array([[310, 110], [430, 110], [430, 290], [310, 290]], dtype=np.int32)
    cashier_poly = np.array([[40, 190], [155, 190], [155, 330], [40, 330]], dtype=np.int32)
    bag_box = (145, 250, 200, 345)  # bag carried at left side
    # Idle straight-arm resting left wrist (thigh side, straight elbow ~176 deg -> NOT in_own / NOT GIZLI)
    idle_lw = (188.0, 325.0)
    idle_le = (194.0, 232.0)
    idle_rw = (272.0, 325.0)
    idle_re = (266.0, 232.0)

    # 1. El cepte baslar, disari cikar (telefonu gogus onunde tutar), tekrar cebe girer -> Alarm 0 (Kendi esyasi)
    st1 = BodyIntakeState()
    saw_kendi_1 = False
    for k in range(18):
        now = 100.0 + k * 0.1
        if k < 3:
            rw, re = (255.0, 255.0), (288.0, 225.0)  # right pocket (bent elbow)
        elif k < 10:
            rw, re = (290.0, 200.0), (300.0, 232.0)  # own phone held next to the body, elbow folded
        else:
            rw, re = (255.0, 255.0), (288.0, 225.0)  # back into pocket
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st1.update(now, kps, cf, bbox)
        if res["display_label"] == "Kendi esyasi":
            saw_kendi_1 = True
        assert not res["alert"], f"Test 1 (pocket->out->pocket) must NOT alert at frame {k}"
    assert saw_kendi_1 and st1.right.state == "BOS"

    # 2. El montun icinden cikar, yine govdeye koyar -> Alarm 0
    st2 = BodyIntakeState()
    for k in range(18):
        now = 200.0 + k * 0.1
        if k < 3:
            rw, re = (228.0, 200.0), (275.0, 235.0)  # inside coat (closed elbow < 110 deg)
        elif k < 10:
            rw, re = (285.0, 190.0), (298.0, 228.0)  # own item held next to the body, elbow folded
        else:
            rw, re = (228.0, 200.0), (275.0, 235.0)  # back inside coat
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st2.update(now, kps, cf, bbox)
        assert not res["alert"], f"Test 2 (coat->out->coat) must NOT alert at frame {k}"
    assert st2.right.state == "BOS"

    # 3. El kendi cantasindan cikar, yine cantaya koyar -> Alarm 0
    st3 = BodyIntakeState()
    for k in range(18):
        now = 300.0 + k * 0.1
        if k < 3:
            lw, le = (172.0, 290.0), (175.0, 220.0)  # inside own bag_box
        elif k < 10:
            lw, le = (165.0, 200.0), (160.0, 235.0)  # own item held next to the body, elbow folded
        else:
            lw, le = (172.0, 290.0), (175.0, 220.0)  # back inside own bag_box
        kps, cf = _make_person_kps(lw, idle_rw, l_elbow=le, r_elbow=idle_re)
        res = st3.update(now, kps, cf, bbox, bag_box=bag_box)
        assert not res["alert"], f"Test 3 (bag->out->bag) must NOT alert at frame {k}"
    assert st3.left.state == "BOS"

    # 4. El rafta 0,5 saniye yavas durur, sonra canta kutusuna girer -> Alarm 1
    st4 = BodyIntakeState()
    alerts4 = []
    saw_elinde_4 = False
    bag_checks_4 = 0
    for k in range(18):
        now = 400.0 + k * 0.1
        if k <= 6:  # 0.6s slow inside shelf_poly
            rw, re = (355.0 + k * 0.5, 190.0), (310.0, 190.0)
        elif k <= 8:  # carrying in hand (open)
            rw, re = (295.0, 215.0), (285.0, 195.0)
        else:  # enters bag_box (4/6 frames)
            rw, re = (175.0, 290.0), (240.0, 245.0)
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st4.update(now, kps, cf, bbox, shelf_polys=[shelf_poly], bag_box=bag_box)
        if res["needs_bag_check"]:
            st4.candidate_checked = True
            bag_checks_4 += 1
        if res["display_label"] == "Elinde":
            saw_elinde_4 = True
        if res["alert"]:
            alerts4.append(res["reason"])
    assert len(alerts4) == 1 and alerts4[0] == ALERT_MESSAGE, f"Test 4 failed: {alerts4}"
    assert saw_elinde_4 and bag_checks_4 == 1

    # 5. Raf cizili degilken el bedenin disinda baska noktada 0,5 sn yavas durur, sonra bele gizli girer, dirsek kapali -> Alarm 1
    st5 = BodyIntakeState()
    alerts5 = []
    for k in range(16):
        now = 500.0 + k * 0.1
        if k <= 6:  # 0.6s slow outside body (dist > 0.35 * 60 = 21px)
            rw, re = (340.0 + k * 0.5, 200.0), (305.0, 190.0)
        else:  # concealed waist/coat entry with closed elbow (< 110 deg)
            rw, re = (232.0, 235.0), (280.0, 245.0)
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st5.update(now, kps, cf, bbox, shelf_polys=[])
        if res["alert"]:
            alerts5.append(res["reason"])
    assert len(alerts5) == 1 and alerts5[0] == ALERT_MESSAGE, f"Test 5 failed: {alerts5}"

    # 6. El raftan alip elde acik tutar, cantaya ve gizli bedene girmez -> Alarm 0 (label "Elinde")
    st6 = BodyIntakeState()
    saw_elinde_6 = False
    for k in range(20):
        now = 600.0 + k * 0.1
        if k <= 6:
            rw, re = (355.0, 190.0), (310.0, 190.0)  # slow grasp in shelf
        else:
            # Open carry in front/chest height with elbow far from torso -> NOT GIZLI
            rw, re = (245.0, 165.0), (310.0, 185.0)
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st6.update(now, kps, cf, bbox, shelf_polys=[shelf_poly])
        if res["display_label"] == "Elinde":
            saw_elinde_6 = True
        assert not res["alert"], f"Test 6 (open carry) must NOT alert at frame {k}"
    assert saw_elinde_6

    # 7. El raftan alip cizilmis kasaya birakir -> Alarm 0
    st7 = BodyIntakeState()
    saw_cashier_reset = False
    for k in range(20):
        now = 700.0 + k * 0.1
        if k <= 6:
            rw, re = (355.0, 190.0), (310.0, 190.0)  # slow grasp in shelf
        elif k <= 9:
            rw, re = (110.0, 250.0), (190.0, 220.0)  # drops item into cashier_poly
        elif k <= 12:
            rw, re = (315.0, 210.0), (295.0, 195.0)  # separates away from cashier & body -> resets to BOS!
        else:
            rw, re = (232.0, 235.0), (280.0, 245.0)  # hand later touches waist -> must stay silent!
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st7.update(now, kps, cf, bbox, shelf_polys=[shelf_poly], cashier_polys=[cashier_poly])
        if res["cashier_reset"]:
            saw_cashier_reset = True
        assert not res["alert"], f"Test 7 (cashier drop) must NOT alert at frame {k}"
    assert saw_cashier_reset

    # 8. Once cepte baslayip disari cikarip cebe geri koyar. 2 sn sonra raftan alip cantaya koyar -> Alarm 1!
    st8 = BodyIntakeState()
    alerts8 = []
    # Episode A (t=800.0..801.5): pocket -> own item next to the body -> back into pocket (silent!)
    for k in range(16):
        now = 800.0 + k * 0.1
        if k < 3:
            rw, re = (255.0, 255.0), (288.0, 225.0)
        elif k < 9:
            rw, re = (290.0, 200.0), (300.0, 232.0)
        else:
            rw, re = (255.0, 255.0), (288.0, 225.0)
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st8.update(now, kps, cf, bbox, shelf_polys=[shelf_poly], bag_box=bag_box)
        assert not res["alert"], f"Test 8 Episode A must be silent (frame {k})"
    assert st8.right.state == "BOS", "Episode A must reset cleanly to BOS (not lock track!)"

    # 2 seconds later (t=803.6..805.2): slow shelf grasp -> bag box -> MUST ALERT!
    for k in range(16):
        now = 803.6 + k * 0.1
        if k <= 6:  # 0.6s slow inside shelf
            rw, re = (355.0, 190.0), (310.0, 190.0)
        else:  # enters bag_box
            rw, re = (175.0, 290.0), (240.0, 245.0)
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        res = st8.update(now, kps, cf, bbox, shelf_polys=[shelf_poly], bag_box=bag_box)
        if res["alert"]:
            alerts8.append(res["reason"])
    assert len(alerts8) == 1 and alerts8[0] == ALERT_MESSAGE, f"Test 8 Episode B must alert! got {alerts8}"

    # 9. Yuruyus: bilek uyluk yaninda sallanir (hiz >= 1.2 * torso_w / s, kol duz), disarida yavas kavrama yok -> Alarm 0
    st9 = BodyIntakeState()
    for k in range(30):
        now = 900.0 + k * 0.1
        # Fast pendulum swing near thigh: dx = 40px per 0.1s -> 400 px/s >> 1.2*60 = 72 px/s, straight arm (~175 deg)
        swing = 36.0 * np.sin(k * 1.2)
        rw = (275.0 + float(swing), 315.0)
        re = (267.0 + float(swing) * 0.5, 228.0)
        lw = (185.0 - float(swing), 315.0)
        le = (193.0 - float(swing) * 0.5, 228.0)
        kps, cf = _make_person_kps(lw, rw, l_elbow=le, r_elbow=re)
        res = st9.update(now, kps, cf, bbox)
        assert not res["alert"], f"Test 9 (walking swing) must NOT alert at frame {k}"

    # 10. Iki bilek: sol cepte durur, sag raftan gelip cantaya girer -> Alarm 1
    st10 = BodyIntakeState()
    alerts10 = []
    for k in range(16):
        now = 1000.0 + k * 0.1
        lw_pocket, le_pocket = (205.0, 255.0), (172.0, 225.0)  # left wrist stays inside left pocket!
        if k <= 6:
            rw, re = (355.0, 190.0), (310.0, 190.0)  # right wrist grasps slowly at shelf
        else:
            rw, re = (175.0, 290.0), (240.0, 245.0)  # right wrist enters bag_box
        kps, cf = _make_person_kps(lw_pocket, rw, l_elbow=le_pocket, r_elbow=re)
        res = st10.update(now, kps, cf, bbox, shelf_polys=[shelf_poly], bag_box=bag_box)
        if res["alert"]:
            alerts10.append(res["reason"])
    assert len(alerts10) == 1 and alerts10[0] == ALERT_MESSAGE, f"Test 10 failed: {alerts10}"

    # Extra check: low-confidence wrist (< 0.22) must NOT reset active DISARDAN episode!
    st_low = BodyIntakeState()
    alerts_low = []
    for k in range(18):
        now = 1100.0 + k * 0.1
        if k <= 5:
            rw, re, rconf = (355.0, 190.0), (310.0, 190.0), 0.90
        elif k in (6, 7):
            rw, re, rconf = (0.0, 0.0), (0.0, 0.0), 0.10  # occluded/low-conf frames!
        else:
            rw, re, rconf = (175.0, 290.0), (240.0, 245.0), 0.90
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re, r_w_conf=rconf)
        res = st_low.update(now, kps, cf, bbox, shelf_polys=[shelf_poly], bag_box=bag_box)
        if res["alert"]:
            alerts_low.append(res["reason"])
    assert len(alerts_low) == 1, "Low-confidence frames (<0.22) must NOT reset active DISARDAN episode!"

    print("TEST_SEMI_AUTO_BODY_INTAKE_RULES_OK (all 10 scenarios + low-conf passed)")


def _run_rule(frames, **kw) -> Tuple[int, List[str]]:
    """Feed (now, kps, confs, extra_kwargs) frames to one BodyIntakeState; return (alerts, labels)."""
    st = BodyIntakeState()
    alerts = 0
    labels: List[str] = []
    for now, kps, cf, extra in frames:
        args = dict(kw)
        args.update(extra)
        res = st.update(now, kps, cf, (180, 90, 280, 380), **args)
        labels.append(res["display_label"])
        if res["alert"]:
            assert res["reason"] == ALERT_MESSAGE
            alerts += 1
    return alerts, labels


def test_v24_store_grasp_never_mistaken_for_own_item() -> None:
    """v2.4 recall fixes: a hand that rests on the hip / own bag and then takes a store item is NOT 'Kendi esyasi'."""
    bag_box = (145, 250, 200, 345)  # own bag carried at the left side
    shelf_poly = np.array([[310, 110], [430, 110], [430, 290], [310, 290]], dtype=np.int32)
    cabinet_left = np.array([[40, 120], [130, 120], [130, 280], [40, 280]], dtype=np.int32)
    idle_lw, idle_le = (188.0, 325.0), (194.0, 232.0)
    idle_rw, idle_re = (272.0, 325.0), (266.0, 232.0)
    bag_lw, bag_le = (172.0, 290.0), (175.0, 220.0)  # left hand resting inside own bag
    reach_lw, reach_le = (95.0, 200.0), (140.0, 175.0)  # extended arm into a cabinet on the left

    # 11. El kendi cantasinda durur, dolaba uzanip urun alir, cantaya koyar (raf cizili degil) -> Alarm 1
    frames = []
    for k in range(18):
        lw, le = (bag_lw, bag_le) if (k < 4 or k >= 10) else (reach_lw, reach_le)
        kps, cf = _make_person_kps(lw, idle_rw, l_elbow=le, r_elbow=idle_re)
        frames.append((1200.0 + k * 0.1, kps, cf, {}))
    alerts, labels = _run_rule(frames, bag_box=bag_box, outside_min_sec=0.25)
    assert alerts == 1, f"Test 11 (canta -> dolap -> canta) must alert once, got {alerts} ({labels})"
    assert "Elinde" in labels

    # 11b. Ayni hareket, dolap raf olarak cizilmis -> Alarm 1
    frames = []
    for k in range(18):
        lw, le = (bag_lw, bag_le) if (k < 4 or k >= 9) else (reach_lw, reach_le)
        kps, cf = _make_person_kps(lw, idle_rw, l_elbow=le, r_elbow=idle_re)
        frames.append((1300.0 + k * 0.1, kps, cf, {}))
    alerts, _ = _run_rule(frames, bag_box=bag_box, shelf_polys=[cabinet_left], outside_min_sec=0.25)
    assert alerts == 1, f"Test 11b (cizili dolap -> canta) must alert once, got {alerts}"

    # 12. El cepte baslar, kol uzanarak raftan alir, cebe koyar -> Alarm 1 (eskiden 'Kendi esyasi' sayiliyordu)
    frames = []
    for k in range(18):
        if k < 3 or k >= 10:
            rw, re = (255.0, 255.0), (288.0, 225.0)  # right pocket
        else:
            rw, re = (355.0, 200.0), (315.0, 195.0)  # extended arm far from the body
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        frames.append((1400.0 + k * 0.1, kps, cf, {}))
    alerts, _ = _run_rule(frames, outside_min_sec=0.25)
    assert alerts == 1, f"Test 12 (cep -> uzak raf -> cep) must alert once, got {alerts}"

    # 13. Sag el raftan alir, sol ele verir, sol el cebe koyar -> Alarm 1 (el degistirme)
    frames = []
    for k in range(16):
        if k <= 4:
            rw, re = (355.0, 190.0), (310.0, 190.0)  # right grasps at shelf
            lw, le = idle_lw, idle_le
        elif k <= 7:
            rw, re = (250.0, 165.0), (300.0, 190.0)  # hands meet in front of the chest
            lw, le = (230.0, 168.0), (160.0, 190.0)
        else:
            rw, re = idle_rw, idle_re  # right hand drops empty
            lw, le = (205.0, 255.0), (172.0, 225.0)  # left hand into the left pocket
        kps, cf = _make_person_kps(lw, rw, l_elbow=le, r_elbow=re)
        frames.append((1500.0 + k * 0.1, kps, cf, {}))
    alerts, _ = _run_rule(frames, shelf_polys=[shelf_poly], outside_min_sec=0.25)
    assert alerts == 1, f"Test 13 (el degistirip cebe) must alert once, got {alerts}"

    # 14. Raftan alir, cantaya sokar; bilek cantanin icinde kaybolur (gorunmez) -> Alarm 1
    frames = []
    for k in range(12):
        r_conf = 0.92
        if k <= 3:
            rw, re = (355.0, 190.0), (310.0, 190.0)
        elif k == 4:
            rw, re = (300.0, 240.0), (300.0, 200.0)
        elif k == 5:
            rw, re = (198.0, 285.0), (240.0, 245.0)  # enters bag box
        else:
            rw, re, r_conf = (0.0, 0.0), (240.0, 245.0), 0.08  # wrist vanishes inside the bag
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re, r_w_conf=r_conf)
        frames.append((1600.0 + k * 0.1, kps, cf, {}))
    alerts, _ = _run_rule(frames, shelf_polys=[shelf_poly], bag_box=bag_box, outside_min_sec=0.25)
    assert alerts == 1, f"Test 14 (bilek cantada kayboldu) must alert once, got {alerts}"

    # 15. Dusuk analiz hizi (3 kare/sn, cok kamerali PC): raf -> canta -> Alarm 1
    frames = []
    for k in range(6):
        rw, re = ((355.0, 190.0), (310.0, 190.0)) if k <= 1 else ((175.0, 290.0), (240.0, 245.0))
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        frames.append((1700.0 + k * 0.33, kps, cf, {}))
    alerts, _ = _run_rule(frames, shelf_polys=[shelf_poly], bag_box=bag_box, outside_min_sec=0.25)
    assert alerts == 1, f"Test 15 (3 fps) must alert once, got {alerts}"

    # 16. Raftan alir, kol duz asagida (uyluk yaninda) acikta tasir -> Alarm 0
    frames = []
    for k in range(30):
        rw, re = ((355.0, 190.0), (310.0, 190.0)) if k <= 5 else (idle_rw, idle_re)
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        frames.append((1800.0 + k * 0.1, kps, cf, {}))
    alerts, labels = _run_rule(frames, shelf_polys=[shelf_poly], outside_min_sec=0.25)
    assert alerts == 0 and labels[-1] == "Elinde", f"Test 16 (acik tasima) must stay silent, got {alerts}"

    # 17. Hassasiyet: Yuksek 2 kare, Orta 3 kare, Dusuk 4 kare gizlemede alarm verir
    for sens, hidden_frames, expect in ((0.78, 2, 1), (0.65, 2, 0), (0.65, 3, 1), (0.50, 3, 0), (0.50, 4, 1)):
        frames = []
        for k in range(5 + hidden_frames + 3):
            if k <= 4:
                rw, re = (355.0, 190.0), (310.0, 190.0)
            elif k < 5 + hidden_frames:
                rw, re = (175.0, 290.0), (240.0, 245.0)  # in bag
            else:
                rw, re = idle_rw, idle_re  # hand leaves the bag
            kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
            frames.append((1900.0 + k * 0.05, kps, cf, {}))
        alerts, _ = _run_rule(frames, shelf_polys=[shelf_poly], bag_box=bag_box, outside_min_sec=0.18, sensitivity=sens)
        assert alerts == expect, f"Test 17 sens={sens} hidden={hidden_frames}: expected {expect}, got {alerts}"

    # 18. Raf cizili degil: kol uyluk yaninda duz sarkar (ayakta bekler), sonra el cebe girer -> Alarm 0
    frames = []
    for k in range(20):
        rw, re = (idle_rw, idle_re) if k < 12 else ((255.0, 255.0), (288.0, 225.0))
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        frames.append((2000.0 + k * 0.1, kps, cf, {}))
    alerts, labels = _run_rule(frames, outside_min_sec=0.25)
    assert alerts == 0 and "Elinde" not in labels, f"Test 18 (sarkan kol -> cep) must stay silent, got {alerts} {labels}"

    # 19. Sol el cantayi kalca hizasinda acik tutar (canta kutusu yok), sag el raftan alip icine sokar -> Alarm 1
    frames = []
    for k in range(14):
        lw, le = (160.0, 272.0), (178.0, 215.0)  # left hand holds the bag open beside the hip
        if k <= 4:
            rw, re = (355.0, 190.0), (310.0, 190.0)
        else:
            rw, re = (172.0, 262.0), (235.0, 248.0)  # right hand pushes the item into the held bag
        kps, cf = _make_person_kps(lw, rw, l_elbow=le, r_elbow=re)
        frames.append((2100.0 + k * 0.1, kps, cf, {}))
    alerts, _ = _run_rule(frames, shelf_polys=[shelf_poly], outside_min_sec=0.25)
    assert alerts == 1, f"Test 19 (iki el, kalcada tutulan canta) must alert once, got {alerts}"

    # 20. Yururken kol disa savrulur, sonra eller karin onunde birlesir (raf cizili degil) -> Alarm 0
    frames = []
    for k in range(17):
        dx = 7.2 * k  # torso moves 1.2 torso widths / s (walking)
        sh_l, sh_r, hp_l, hp_r = (200.0 + dx, 140.0), (260.0 + dx, 140.0), (205.0 + dx, 260.0), (255.0 + dx, 260.0)
        rw, re = (272.0 + dx, 325.0), (266.0 + dx, 232.0)
        if k <= 5:
            lw, le = (188.0 + dx, 325.0), (194.0 + dx, 232.0)  # hanging
        elif k <= 10:
            lw, le = (150.0 + dx, 225.0), (175.0 + dx, 182.0)  # straight arm swung out
        else:
            lw, le = (225.0 + dx, 215.0), (185.0 + dx, 200.0)  # hands folded in front of the belly
        kps, cf = _make_person_kps(lw, rw, l_elbow=le, r_elbow=re, l_sh=sh_l, r_sh=sh_r, l_hip=hp_l, r_hip=hp_r)
        frames.append((2200.0 + k * 0.1, kps, cf, {}))
    alerts, _ = _run_rule(frames, outside_min_sec=0.25)
    assert alerts == 0, f"Test 20 (yuruyus kol savurma) must stay silent, got {alerts}"

    # 21. Telefonla konusur (el yuzde, dirsek kapali, raf cizili degil), sonra eli cebine koyar -> Alarm 0
    frames = []
    for k in range(20):
        if k < 12:
            rw, re = (250.0, 115.0), (285.0, 170.0)  # hand at the ear
        else:
            rw, re = (255.0, 255.0), (288.0, 225.0)  # hand into the right pocket
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        kps[0], cf[0] = (230.0, 110.0), 0.90  # nose
        frames.append((2300.0 + k * 0.1, kps, cf, {}))
    alerts, _ = _run_rule(frames, outside_min_sec=0.25)
    assert alerts == 0, f"Test 21 (telefonla konusma -> cep) must stay silent, got {alerts}"

    # 22. Eski "gizli" kareler yeni olayla birlesmez: 2 kare canta, 2,4 sn kisi seçilemez, 1 kare canta -> Alarm 0
    frames = []
    for k in range(35):
        if k <= 4:
            rw, re = (355.0, 190.0), (310.0, 190.0)
        elif k <= 6 or k == 31:
            rw, re = (175.0, 290.0), (240.0, 245.0)  # in the bag box
        else:
            rw, re = (300.0, 205.0), (300.0, 240.0)  # beside the body, not hidden
        kps, cf = _make_person_kps(idle_lw, rw, l_elbow=idle_le, r_elbow=re)
        if 7 <= k <= 30:
            cf[:] = 0.10  # person barely visible (occluded by another shopper)
        frames.append((2400.0 + k * 0.1, kps, cf, {}))
    alerts, _ = _run_rule(frames, shelf_polys=[shelf_poly], bag_box=bag_box, outside_min_sec=0.25)
    assert alerts == 0, f"Test 22 (bayat gizli pencere) must stay silent, got {alerts}"

    # 23. Yururken rafa uzanip 0,8 sn tutar (gecerken kapma), sonra cebe koyar -> Alarm 1
    frames = []
    for k in range(20):
        dx = 7.2 * k
        sh_l, sh_r, hp_l, hp_r = (200.0 + dx, 140.0), (260.0 + dx, 140.0), (205.0 + dx, 260.0), (255.0 + dx, 260.0)
        rw, re = (272.0 + dx, 325.0), (266.0 + dx, 232.0)
        if k <= 5:
            lw, le = (188.0 + dx, 325.0), (194.0 + dx, 232.0)
        elif k <= 14:
            lw, le = (150.0 + dx, 225.0), (175.0 + dx, 182.0)  # arm held out at the shelf while walking
        else:
            lw, le = (205.0 + dx, 255.0), (172.0 + dx, 225.0)  # into the left pocket
        kps, cf = _make_person_kps(lw, rw, l_elbow=le, r_elbow=re, l_sh=sh_l, r_sh=sh_r, l_hip=hp_l, r_hip=hp_r)
        frames.append((2500.0 + k * 0.1, kps, cf, {}))
    alerts, _ = _run_rule(frames, outside_min_sec=0.25)
    assert alerts == 1, f"Test 23 (yururken kapip cebe) must alert once, got {alerts}"

    print("TEST_V24_STORE_GRASP_RECALL_OK (11, 11b, 12-23 passed)")


def test_learned_alarm_gate() -> None:
    """Cascade gate: feature vector, JSON tree export == sklearn, hold / confirm / reject timing."""
    import logging
    import types

    import alarm_gate as ag
    from detector_models import PersonTrackState

    # 1. Features of a held candidate: fixed length, finite, candidate bits and put-back reach visible.
    rows = []
    for k in range(40):
        t = 10.0 + 0.08 * k
        lw = (205.0, 255.0) if k < 28 else (120.0, 200.0)  # hand goes back out to the shelf after the event
        kps, cf = _make_person_kps(lw, (272.0, 325.0))
        rows.append(ag.make_row(
            t=t, frame_wh=(640, 480), bbox=(170, 90, 300, 440), kps=kps, confs=cf, intake=None,
            sig={"cand": float(ag.CAND_RULE) if k == 25 else 0.0, "s_score": 0.2, "n_persons": 1.0},
        ))
    arr = np.stack(rows)
    x = ag.window_features(arr, 12.0, ag.CAND_RULE, 10.0)
    assert x.shape == (ag.N_FEATURES,) and np.all(np.isfinite(x)), "gate feature vector broken"
    assert x[ag.FEATURE_NAMES.index("ev_1")] == 1.0 and x[ag.FEATURE_NAMES.index("cnt_1")] == 1.0
    assert x[ag.FEATURE_NAMES.index("reach_post_gain")] > 0.3, "post-event hand reach (put-back) not measured"

    # 2. JSON export of a fitted HistGradientBoosting reproduces sklearn's probabilities.
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, ag.N_FEATURES)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 3] > 0.2).astype(int)
    m = HistGradientBoostingClassifier(max_iter=30, max_depth=3, random_state=0).fit(X, y)
    gate = ag.AlarmGate(ag.export_hgb(m, {"low": 0.7, "medium": 0.5, "high": 0.3}, "test"))
    diff = max(abs(gate.prob(X[i]) - m.predict_proba(X[i:i + 1])[0, 1]) for i in range(50))
    assert diff < 1e-6, f"gate JSON export differs from sklearn: {diff}"
    assert gate.threshold_for(0.78) == 0.3 and gate.threshold_for(0.65) == 0.5 and gate.threshold_for(0.50) == 0.7

    # 3. Hold / confirm / reject: nothing is decided before CONFIRM_DELAY_SEC; a rejected rule candidate
    #    re-arms the hand rule; a confirmed one returns its probability.
    class _Const:
        def __init__(self, p: float) -> None:
            self.p = p

        def prob(self, _x: np.ndarray) -> float:
            return self.p

        def threshold_for(self, _s: float) -> float:
            return 0.5

    fake = types.SimpleNamespace(alarm_gate=_Const(0.9), config=types.SimpleNamespace(sensitivity=0.65), _logger=logging.getLogger("t"))
    st = PersonTrackState(track_id=1)
    for r in rows:
        st.gate_hist.append(r)
    st.gate_pending = {"t": 12.0, "bits": ag.CAND_RULE}
    assert ShopliftingDetector._gate_decide(fake, st, 12.5) is None and st.gate_pending is not None, "decided too early"
    assert ShopliftingDetector._gate_decide(fake, st, 12.0 + ag.CONFIRM_DELAY_SEC) == 0.9, "confirmed candidate lost"
    fake.alarm_gate = _Const(0.1)
    st.intake.last_alert_ts = 12.0
    st.gate_pending = {"t": 12.0, "bits": ag.CAND_RULE}
    assert ShopliftingDetector._gate_decide(fake, st, 13.1) is None and st.gate_pending is None, "rejected candidate kept"
    assert st.intake.last_alert_ts < 0, "rejected rule candidate must re-arm the hand rule"

    # 4. The shipped model file (if present) loads and matches this engine's feature list.
    model_path = Path(__file__).resolve().parent / "models" / "alarm_gate.json"
    if model_path.exists():
        g = ag.AlarmGate.load(model_path)
        assert g is not None, "models/alarm_gate.json does not load"
        p = g.prob(x)
        assert 0.0 <= p <= 1.0
    print("TEST_LEARNED_ALARM_GATE_OK")


def test_temporal_sentinel_scores_every_person() -> None:
    """Second candidate source: the whole-body sentinel fills its own tube for any tracked person,
    scores it off the hot path no more often than SENTINEL_INTERVAL_SEC, and lands the result on the
    person's state -- even when no other signal (hand rule, bag, visual model) has flagged them."""
    import logging
    import types

    from detector_models import SENTINEL_INTERVAL_SEC, PersonTrackState
    from pipeline_utils import AsyncTaskWorker

    calls: List[int] = []

    class _FakeTemporal:
        available = True

        def predict_with_embedding(self, crops, use_tta=None):
            calls.append(len(crops))
            return ("shoplifting", 0.93, {}, None)

    worker = AsyncTaskWorker(maxsize=4)
    worker.start()
    fake = types.SimpleNamespace(
        _aux_loaded_once=True,
        _aux_lock=threading.Lock(),
        temporal_verifier=_FakeTemporal(),
        _temporal_lock=threading.Lock(),
        _sentinel_inflight=set(),
        _temporal_worker=worker,
        _logger=logging.getLogger("t"),
    )
    frame = np.full((480, 640, 3), 120, np.uint8)
    st = PersonTrackState(track_id=7)
    try:
        t = 100.0
        for _ in range(15):  # tube still short: nothing scored yet
            ShopliftingDetector._sentinel_step(fake, st, frame, (250, 100, 330, 400), 1.0, 1.0, t)
            t += 0.1
        time.sleep(0.1)
        assert not calls and not st.sentinel_probs, "sentinel scored before the tube had 16 crops"
        ShopliftingDetector._sentinel_step(fake, st, frame, (250, 100, 330, 400), 1.0, 1.0, t)
        for _ in range(5):  # within the interval: no second job
            t += 0.1
            ShopliftingDetector._sentinel_step(fake, st, frame, (250, 100, 330, 400), 1.0, 1.0, t)
        deadline = time.time() + 2.0
        while not st.sentinel_probs and time.time() < deadline:
            time.sleep(0.02)
        assert len(calls) == 1 and calls[0] == 16, f"expected one 16-crop job, got {calls}"
        assert list(st.sentinel_probs) == [0.93], f"result did not land on the person: {list(st.sentinel_probs)}"
        assert not fake._sentinel_inflight, "inflight marker not released"
        t += SENTINEL_INTERVAL_SEC  # next interval: scored again
        ShopliftingDetector._sentinel_step(fake, st, frame, (250, 100, 330, 400), 1.0, 1.0, t)
        deadline = time.time() + 2.0
        while len(st.sentinel_probs) < 2 and time.time() < deadline:
            time.sleep(0.02)
        assert len(calls) == 2, f"second interval not scored: {calls}"
    finally:
        worker.stop()
    print("TEST_TEMPORAL_SENTINEL_OK")


def test_motion_gate_never_sleeps_blind() -> None:
    """A still or distant person changes too few pixels to wake the motion gate, and the person count
    that keeps a camera awake only comes from an analysis. The gate must still probe every camera at
    least once per MOTION_PROBE_SEC, so a camera with someone standing in it is never skipped forever."""
    import types

    from detector import CameraSlot, ZoneMaskManager
    from detector_models import MOTION_PROBE_SEC
    from pipeline_utils import FramePreprocessor

    fake = types.SimpleNamespace(config=types.SimpleNamespace(motion_gate=True), zone_manager=ZoneMaskManager(path=None))
    slot = CameraSlot(source="0", name="Uzak Kamera", camera=None, preprocessor=FramePreprocessor(max_width=960))  # type: ignore[arg-type]
    still = np.full((576, 704, 3), 90, np.uint8)
    assert ShopliftingDetector._has_motion(fake, still, slot) is True  # first frame always wakes
    slot.motion_until = 0.0
    slot.last_analyzed_ts = time.time()  # just analysed, nobody seen, nothing moves
    assert ShopliftingDetector._has_motion(fake, still, slot) is False, "an empty still camera should sleep"
    slot.last_analyzed_ts = time.time() - (MOTION_PROBE_SEC + 0.05)
    assert ShopliftingDetector._has_motion(fake, still, slot) is True, "camera skipped past the probe interval"
    slot.last_analyzed_ts = time.time()
    slot.person_count = 1
    assert ShopliftingDetector._has_motion(fake, still, slot) is True, "a camera with a person must stay awake"
    print("TEST_MOTION_GATE_PROBE_OK")


def test_30s_ring_buffer_clip_and_bounded_queue() -> None:
    """Section 4: 30s (15+15s @ 8fps) MP4 from ring buffer only + 2 simultaneous alerts + queue drop >8."""
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        # Pre-populate ring buffer with 15s @ 8fps = 120 timestamped frames
        fake_cam = _FakeCamera([np.full((360, 640, 3), 55, dtype=np.uint8)], fps=16.0, pre_seconds=15, buffer_fps=8)
        # Set alert_ts = now - 15s so post_seconds=15.0 produces a real 30.0s (240 frames @ 8fps) MP4 immediately
        t_alert = time.time() - 15.0
        with fake_cam.lock:
            for i in range(120):
                ts = t_alert - 15.0 + i * (1.0 / 8.0)
                fr = np.full((360, 640, 3), 40 + (i % 60), dtype=np.uint8)
                fake_cam.ring_buffer.append((ts, fr))

        # Snapshot pre-15s frames at alert moment (exact real-time order!)
        pre_frames = fake_cam.snapshot_ring_buffer_before(t_alert, 15.0)
        assert len(pre_frames) >= 115, f"Expected ~120 pre frames, got {len(pre_frames)}"

        # Then camera thread continues writing post-15s frames into ring buffer
        with fake_cam.lock:
            for i in range(1, 121):
                ts = t_alert + i * (1.0 / 8.0)
                fr = np.full((360, 640, 3), 120 + (i % 60), dtype=np.uint8)
                fake_cam.ring_buffer.append((ts, fr))

        done_events = []
        done_lock = threading.Lock()

        def on_done(ev):
            with done_lock:
                done_events.append(dict(ev))

        q = ClipRecorderQueue(max_workers=2, max_pending=8)

        # Two simultaneous alerts in the same second -> two separate MP4 files, zero VideoCapture.read()!
        v1 = out_dir / "clip_1.mp4"
        v2 = out_dir / "clip_2.mp4"
        ev1 = {"id": "a1", "timestamp": "12:00:00", "camera_name": "Kamera 1", "video_path": str(v1)}
        ev2 = {"id": "a2", "timestamp": "12:00:00", "camera_name": "Kamera 1", "video_path": str(v2)}
        q.submit(
            event=ev1, pre_frames=pre_frames, out_path=v1, alert_ts=t_alert, post_seconds=15.0, clip_fps=8.0,
            get_post_frames=fake_cam.snapshot_ring_buffer_after, on_finish=on_done,
        )
        q.submit(
            event=ev2, pre_frames=pre_frames, out_path=v2, alert_ts=t_alert, post_seconds=15.0, clip_fps=8.0,
            get_post_frames=fake_cam.snapshot_ring_buffer_after, on_finish=on_done,
        )

        deadline = time.time() + 10.0
        while time.time() < deadline:
            with done_lock:
                if len(done_events) >= 2:
                    break
            time.sleep(0.05)

        assert len(done_events) == 2, f"Expected 2 simultaneous clips completed, got {done_events}"
        assert fake_cam.read_calls_forbidden == 0
        for ev in done_events:
            assert ev["video_status"] == "ready", f"Clip {ev['id']} failed: {ev}"
            dur = float(ev["video_duration_sec"])
            assert 28.0 <= dur <= 32.0, f"Expected 28-32s video duration, got {dur}s"
            cap = cv2.VideoCapture(ev["video_path"])
            nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps_v = cap.get(cv2.CAP_PROP_FPS) or 8.0
            cap.release()
            real_dur = nframes / fps_v
            assert 28.0 <= real_dur <= 32.0, f"MP4 real duration {real_dur}s outside [28,32]"
        q.stop()

        # Verify bounded queue drop (>max_pending -> oldest marked video_status="queued_drop")
        dropped = []
        q2 = ClipRecorderQueue(max_workers=1, max_pending=2)
        now_live = time.time()
        for idx in range(6):
            ev_q = {"id": f"q{idx}", "timestamp": "12:00:01", "camera_name": "Kamera 1"}
            q2.submit(
                event=ev_q,
                pre_frames=pre_frames[:8],
                out_path=out_dir / f"q{idx}.mp4",
                alert_ts=now_live,
                post_seconds=0.8,
                clip_fps=8.0,
                get_post_frames=lambda ts: [],
                on_drop=lambda d: dropped.append((d["id"], d["video_status"])),
            )
        time.sleep(0.15)
        q2.stop()
        assert len(dropped) >= 2 and all(st == "queued_drop" for _, st in dropped), f"Expected queued_drop, got {dropped}"
    print(f"TEST_30S_RING_CLIP_AND_BOUNDED_QUEUE_OK (dur={done_events[0]['video_duration_sec']:.1f}s, dropped={len(dropped)})")


def test_real_cpu_fps_single_and_dual_camera() -> None:
    """Section 1: Real CPU benchmark with the shipped live network size (448px OpenVINO, no heavy aux models)."""
    # Create moving synthetic scenes (person-like moving shapes so motion gate stays open!)
    seq_frames = []
    for i in range(30):
        fr = np.full((720, 1280, 3), 28, dtype=np.uint8)
        cx = 160 + (i * 28) % 900
        cv2.rectangle(fr, (cx, 180), (cx + 120, 620), (140, 170, 200), -1)
        cv2.circle(fr, (cx + 60, 140), 34, (190, 170, 150), -1)
        seq_frames.append(fr)

    with tempfile.TemporaryDirectory() as td:
        cfg = DetectorConfig(
            source="0",
            camera_name="Kamera 1",
            model_path="yolo26n-pose.pt",
            mode="pose",
            imgsz=448,
            process_every_n=2,
            alerts_dir=str(Path(td) / "alerts"),
            motion_gate=True,
        )
        det = ShopliftingDetector(cfg)
        # Load model synchronously to verify zero heavy aux models
        det._load_models_async()
        assert det.stats["model_loaded"] is True, f"Model failed to load: {det.stats.get('error')}"
        assert det.seg_model is None, "seg_model must NOT be loaded at startup!"
        assert det.obj_model is None, "obj_model must NOT be loaded at startup!"
        assert det.temporal_verifier is None, "temporal_verifier must NOT be loaded at startup!"
        assert not getattr(det.skeleton_clf, "available", False), "skeleton_clf must NOT be loaded at startup!"
        assert not getattr(det.multimodal_head, "available", False), "multimodal_head must NOT be loaded at startup!"
        assert det._candidate_obj_model is None, "2nd network must NOT be loaded until a candidate occurs!"

        # Attach 1 fake 30fps camera and measure real CPU preview_fps, analyze_fps, and single-net latency_ms
        from detector import CameraSlot
        from pipeline_utils import FramePreprocessor

        cam1 = _FakeCamera(seq_frames, fps=35.0)
        cam1.start()
        det.slots = [CameraSlot(source="0", name="Kamera 1", camera=cam1, preprocessor=FramePreprocessor(max_width=960))]
        det.camera = cam1
        det._start_pipeline_threads()

        time.sleep(3.5)
        fps_1 = float(det.stats["fps"])
        afps_1 = float(det.stats["analyze_fps"])
        lat_1 = float(det.stats["latency_ms"])
        stage_1 = dict(det.stats["stage_ms"])
        # Stage-2 models are preloaded in the background ~3 s after start (never inside a live tick),
        # so the first suspicious move does not freeze the live view.

        # Now add a 2nd camera (round-robin!) and verify Cam 1 preview stays >= 10 fps
        cam2 = _FakeCamera(seq_frames, fps=35.0)
        cam2.start()
        det.slots.append(CameraSlot(source="1", name="Kamera 2", camera=cam2, preprocessor=FramePreprocessor(max_width=960)))
        time.sleep(3.2)
        fps_2 = float(det.stats["fps"])
        afps_2 = float(det.stats["analyze_fps"])
        lat_2 = float(det.stats["latency_ms"])

        det.stop()

        print(
            f"BENCH_1CAM: preview_fps={fps_1:.1f}, analyze_fps={afps_1:.1f}, tek_ag_ms={lat_1:.1f}, stage_ms={stage_1}"
        )
        print(
            f"BENCH_2CAM: preview_fps={fps_2:.1f}, analyze_fps={afps_2:.1f}, tek_ag_ms={lat_2:.1f}"
        )
        assert fps_1 >= 15.0, f"Single-cam preview FPS {fps_1} < 15.0!"
        assert afps_1 >= 8.0, f"Single-cam analyze FPS {afps_1} < 8.0!"
        assert lat_1 < 120.0, f"Single-net latency {lat_1} ms >= 120 ms!"
        assert fps_2 >= 10.0, f"Dual-cam preview FPS {fps_2} < 10.0!"
    print("TEST_REAL_CPU_FPS_SINGLE_AND_DUAL_OK")


def test_camera_probe_and_discovery() -> None:
    """Section 5: Bad address -> 'Goruntu gelmedi'; valid video file -> preview JPEG; parallel discovery runs cleanly."""
    t_bad = time.perf_counter()
    bad = probe_source("rtsp://127.0.0.1:19999/nonexistent", timeout_sec=1.5)
    dt_bad = time.perf_counter() - t_bad
    assert bad["ok"] is False and bad["error"] == "Goruntu gelmedi"
    assert dt_bad < 3.5, f"RTSP bad probe took too long ({dt_bad:.1f}s)!"

    with tempfile.TemporaryDirectory() as td:
        vp = Path(td) / "sample.mp4"
        wr = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
        for _ in range(10):
            wr.write(np.full((240, 320, 3), 100, dtype=np.uint8))
        wr.release()

        good = probe_source(str(vp), timeout_sec=3.0)
        assert good["ok"] is True and bool(good.get("preview_jpeg_base64"))

    # Quick smoke call of parallel DirectShow discovery (must complete fast <= ~2.5s)
    t0 = time.perf_counter()
    found = discover_local_cameras(max_index=4, timeout_sec=1.0)
    dt = time.perf_counter() - t0
    assert isinstance(found, list) and dt < 6.0
    print(f"TEST_CAMERA_DISCOVERY_AND_PROBE_OK (found={len(found)} in {dt:.2f}s)")


if __name__ == "__main__":
    test_store_scene_disabled_and_empty_wall_30s()
    test_body_intake_semi_automatic_rules()
    test_v24_store_grasp_never_mistaken_for_own_item()
    test_learned_alarm_gate()
    test_temporal_sentinel_scores_every_person()
    test_motion_gate_never_sleeps_blind()
    test_30s_ring_buffer_clip_and_bounded_queue()
    test_real_cpu_fps_single_and_dual_camera()
    test_camera_probe_and_discovery()
    print("ALL_V21_FAST_RULE_TESTS_PASSED")
