"""What leaves the shop: nobody can be recognised in the pictures for the cloud AI, and the line to the hub is encrypted."""

from __future__ import annotations

import json
import os
import ssl
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path
from unittest import mock

os.environ.setdefault("GHOST_DATA_DIR", tempfile.mkdtemp(prefix="ghost_test_"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "central_hub"))

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

import distant_cctv
import hub_link
import ops_scheduler
from evidence_pipeline import head_box
from hub_db import HubDatabase
from hub_server import HubContext, _ProductionHubServer, make_handler
from hub_tls import open_tls
from hub_vault import Vault
from hub_link import HubLink
from test_v26_every_theft import SIZE, _engine, _look, _standing
from vlm_verifier import _VLM_HTTP_POOL, _compose_vlm_frame

NOISE = np.random.default_rng(1).integers(0, 256, (*SIZE, 3), np.uint8)


def _detail(img, x1, y1, x2, y2) -> float:
    """How much neighbouring pixels differ: about 85 in the noise, almost nothing in what has been hidden."""
    part = img[int(y1):int(y2), int(x1):int(x2)].astype(int)
    return float(np.abs(np.diff(part, axis=1)).mean())


# --- heads ------------------------------------------------------------------------------------------------------------------


def test_a_head_is_hidden_down_to_the_chin_and_the_hands_never():
    box, kps = _standing(400)  # 120 x 320 pixels, nose at (460, 126), chin about 150, belt 266
    x1, y1, x2, y2 = head_box(box, kps[:, :2], kps[:, 2])
    assert x1 <= 440 and x2 >= 480 and y1 <= 100 and 152 <= y2 <= 200
    side = kps.copy()
    side[[1, 2, 4], 2] = 0.0  # from the side: only the nose and one ear can be seen
    x1, y1, x2, y2 = head_box(box, side[:, :2], side[:, 2])
    assert x1 <= 445 and x2 >= 480 and y1 <= 102 and 150 <= y2 <= 200
    unseen = kps.copy()
    unseen[:5, 2] = 0.0  # turned away: the top of the box, down to the shoulders
    assert head_box(box, unseen[:, :2], unseen[:, 2])[1::2] == (90, 164) and head_box(box)[1::2] == (90, 190)
    # The picture ends below the shoulders: there is no head in it, but maybe a hand in front of the chest
    unseen[5:7, 2] = 0.0
    assert head_box((400, 0, 520, 320), unseen[:, :2], unseen[:, 2])[3] == 38


def _pictures(*people):
    """What the engine keeps for the cloud AI of a picture full of noise, for each of these people."""
    det = _engine()
    det.config.vlm_check_enabled = True
    for i in range(3):
        _look(det, 100.0 + 0.3 * i, *people, frame=NOISE)
    return [det.tracks[t].vlm_tube[-1] for t in sorted(det.tracks)]


def test_every_head_in_the_picture_is_hidden_also_that_of_the_person_beside():
    people = _standing(300), _standing(360)
    kept = _pictures(*people)
    assert len(kept) == 2
    for (_, crop, _, _, _, heads), (box, _) in zip(kept, people):
        assert len(heads) == 2
        sent = _compose_vlm_frame(crop, idx=0, heads=heads, hand_zoom=False)
        left, top = max(0, box[0] - 60), 0  # the crop is twice as big as the box
        scale = sent.shape[0] / (SIZE[0] - top)
        for (x, y, _, _), _ in people:
            face = [(v - o) * scale for v, o in ((x + 45, left), (y + 10, top), (x + 75, left), (y + 45, top))]
            hand = [(v - o) * scale for v, o in ((x + 20, left), (y + 140, top), (x + 100, left), (y + 200, top))]
            assert _detail(sent, *face) < 12 and _detail(sent, *hand) > 40, (_detail(sent, *face), _detail(sent, *hand))
        plain = _compose_vlm_frame(crop, idx=0, heads=heads, hand_zoom=False, blur_faces=False)
        assert _detail(plain, *face) > 40  # switched off by the owner


def test_a_picture_without_known_heads_shows_nobody_either():
    sent = _compose_vlm_frame(NOISE[:320, :240], idx=0, hand_zoom=False)
    assert _detail(sent, 0, 40, 240, 130) < 12 and _detail(sent, 0, 140, 240, 320) > 40


def test_a_distant_person_and_the_people_around_them():
    people = _standing(300, 200, 120), _standing(470, 200, 120)
    (_, crop, _, around, _, heads), _ = _pictures(*people)
    assert around is not None and len(heads) == 1
    left, top, right, _ = distant_cctv._context_area(people[0][0], SIZE[1], SIZE[0])
    scale = around.shape[1] / (right - left)
    for (x, y, _, _), _ in people:
        face = [(v - o) * scale for v, o in ((x + 50, left), (y + 3, top), (x + 70, left), (y + 16, top))]
        hand = [(v - o) * scale for v, o in ((x + 20, left), (y + 50, top), (x + 100, left), (y + 90, top))]
        assert _detail(around, *face) < 20 and _detail(around, *hand) > 30, (_detail(around, *face), _detail(around, *hand))


def test_the_sharp_picture_of_the_main_stream():
    grabber = distant_cctv.MainStreamHDGrabber()
    hd = np.random.default_rng(2).integers(0, 256, (1080, 1920, 3), np.uint8)
    grabber.grab_frame = lambda source: hd.copy()
    bystander = (100, 80, 160, 150)  # in the surroundings of the person, where the face detector looks
    with mock.patch.object(distant_cctv, "_detect_faces_fast", lambda img, yunet=None: [bystander]):
        crop, around = grabber.grab_hd_person_and_context("rtsp://x", (0.45, 0.40, 0.50, 0.60))
    assert _detail(crop, 20, 5, crop.shape[1] - 20, 0.25 * crop.shape[0]) < 12 < 30 < _detail(crop, 20, 0.6 * crop.shape[0], crop.shape[1] - 20, crop.shape[0])
    left, _, right, _ = distant_cctv._context_area((864, 432, 960, 648), 1920, 1080)
    scale = around.shape[1] / (right - left)
    assert _detail(around, *(v * scale for v in bystander)) < 20 < _detail(around, *(v * scale for v in (100, 200, 160, 270)))


# --- the line to the hub ----------------------------------------------------------------------------------------------------


class _Hub:
    """A hub on this computer, one of before 30 December 2026 until `update`. `calls`: (path, encrypted?) of every request."""

    def __init__(self, port=0):
        self.folder = Path(tempfile.mkdtemp(prefix="ghost_hub_"))
        self.db = HubDatabase(self.folder / "hub.db", Vault("22" * 32))
        self.ctx = HubContext(self.db, admin_password="TestAdminPassword99!", session_secret="a" * 64)
        self.calls = calls = []
        self.tls = None

        class Handler(make_handler(self.ctx)):
            def do_GET(self):
                calls.append((self.path, isinstance(self.connection, ssl.SSLSocket)))
                super().do_GET()

            def do_POST(self):
                calls.append((self.path, isinstance(self.connection, ssl.SSLSocket)))
                super().do_POST()

        self.server = _ProductionHubServer(("127.0.0.1", port), Handler, self._tls)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/api/heartbeat"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _tls(self):
        if self.tls is None:
            raise OSError("nothing is encrypted here")
        return self.tls

    def update(self, licence_key="", folder=None):
        """The new hub program is installed and started."""
        _VLM_HTTP_POOL._idle.clear()
        self.tls, self.ctx.tls_proof = open_tls(folder or self.folder, licence_key)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.db.close()


def _key():
    key = Ed25519PrivateKey.generate()
    return (
        key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()).hex(),
        key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
    )


def _store(public, memory=None):
    link = HubLink("127.0.0.1", memory or Path(tempfile.mkdtemp(prefix="ghost_test_")) / "hub_tls.json", public)
    link.clock = lambda: link.now
    link.now = 0.0
    return link


BEAT = b'{"hwid": "STOREHWID0001", "store_name": "Test Market", "license_id": "ABC123"}'


def _beat(link, hub, by_pool=True, private=False):
    """A request of the store: by the way of the pictures, or of the heartbeats and clips. Returns its HTTP status."""
    if by_pool:
        send = lambda url, context: _VLM_HTTP_POOL.post(url, BEAT, {"Content-Type": "application/json"}, 5.0, context)
        return link.call(hub.url, send, private)[0]
    with mock.patch.object(hub_link, "HUB", link):
        request = urllib.request.Request(hub.url, data=BEAT, headers={"Content-Type": "application/json"}, method="POST")
        with hub_link.urlopen(request, timeout=5.0, private=private) as resp:
            return resp.status


def _refused(link, hub, by_pool=True, private=False):
    try:
        _beat(link, hub, by_pool, private)
    except OSError:
        return True
    return False


def test_an_old_hub_gets_nothing_private_and_everything_is_encrypted_once_it_is_updated():
    private, public = _key()
    hub, link = _Hub(), _store(public)
    try:
        assert _beat(link, hub) == 200 and _beat(link, hub, by_pool=False) == 200
        assert hub.calls == [("/health", False), ("/api/heartbeat", False), ("/api/heartbeat", False)]
        hub.calls.clear()
        assert _refused(link, hub, private=True) and _refused(link, hub, by_pool=False, private=True)
        assert not link.is_safe(hub.url) and hub.calls == []
        hub.update(private)
        link.now = 599.0
        assert _beat(link, hub) == 200 and hub.calls == [("/api/heartbeat", False)]  # not asked at every request
        hub.calls.clear()
        link.now = 601.0
        assert _beat(link, hub, private=True) == 200 and _beat(link, hub, by_pool=False, private=True) == 200 and _beat(link, hub) == 200
        assert hub.calls == [("/health", False)] + [("/api/heartbeat", True)] * 3 and link.is_safe(hub.url)
        # The program is started again: nothing is asked in plain text any more
        hub.calls.clear()
        again = _store(public, link._memory)
        assert again.is_safe(hub.url) and _beat(again, hub, private=True) == 200 and hub.calls == [("/api/heartbeat", True)]
        # Older programs in other shops are still served, on the same port
        with urllib.request.urlopen(urllib.request.Request(hub.url, data=BEAT), timeout=5.0) as resp:
            assert resp.status == 200 and hub.calls[-1] == ("/api/heartbeat", False)
    finally:
        hub.close()


def test_nobody_else_can_pass_for_the_hub():
    private, public = _key()
    hub, link = _Hub(), _store(public)
    try:
        hub.update(private)
        assert _beat(link, hub) == 200
        for by_pool in (True, False):
            # Somebody else answers at the address, with a certificate and a proof of their own
            hub.update(_key()[0], Path(tempfile.mkdtemp(prefix="ghost_hub_")))
            fresh = _store(public, link._memory)
            hub.calls.clear()
            assert all(_refused(fresh, hub, by_pool) for _ in range(3))
            fresh.now = 1000.0
            assert _refused(fresh, hub, by_pool) and not any(path != "/health" for path, _ in hub.calls)
            # Or says that there is no encryption here
            hub.tls, hub.ctx.tls_proof = None, None
            for store in (fresh, _store(public, link._memory)):
                store.now = 5000.0
                assert all(_refused(store, hub, by_pool) for _ in range(3)) and not any(path != "/health" for path, _ in hub.calls)
        # The hub itself is back, and has had to make a new certificate
        hub.update(private, Path(tempfile.mkdtemp(prefix="ghost_hub_")))
        fresh = _store(public, link._memory)
        assert _refused(fresh, hub) and _beat(fresh, hub) == 200 and hub.calls[-1] == ("/api/heartbeat", True)
        assert _beat(_store(public, link._memory), hub, by_pool=False) == 200
    finally:
        hub.close()


def test_a_hub_that_cannot_vouch_for_itself_is_encrypted_but_gets_nothing_private():
    private, public = _key()
    hub, link = _Hub(), _store(public)
    try:
        hub.update()
        assert hub.ctx.tls_proof == "" and _beat(link, hub) == 200 and hub.calls[-1] == ("/api/heartbeat", True)
        hub.calls.clear()
        assert _refused(link, hub, private=True) and _refused(link, hub, by_pool=False, private=True) and hub.calls == []
        assert not link.is_safe(hub.url) and not link._memory.exists()
        # The seller enters the missing key: the program notices while it runs
        hub.update(private)
        assert _refused(link, hub, private=True) and hub.calls == []
        link.now = 601.0
        assert _beat(link, hub, private=True) == 200 and hub.calls == [("/health", False), ("/api/heartbeat", True)] and link.is_safe(hub.url)
    finally:
        hub.close()


def test_other_addresses_and_a_hub_out_of_reach():
    link = _store(_key()[1])
    sent = []

    def _goes(url, private):
        try:
            link.call(url, lambda *a: sent.append(a), private)
        except OSError:
            return False
        assert sent.pop() == (url, None)  # as it was asked for
        return True

    # Encrypted by an authority, or never on the internet: the shop's own network, where the cameras send their pictures, too
    for url in ("https://ghost-detection-pro.vercel.app/api/vlm/verify", "http://192.168.1.20/api/verify", "http://localhost:8080/x"):
        assert _goes(url, False) and _goes(url, True) and link.is_safe(url)
    for url in ("http://example.com/api/verify", "http://8.8.8.8/api/verify", "http://127.0.0.1:9/api/heartbeat"):  # the last: no answer
        assert _goes(url, False) and not _goes(url, True) and not link.is_safe(url) and sent == []


def _scheduler(config, obeyed):
    folder = Path(tempfile.mkdtemp(prefix="ghost_test_"))
    return ops_scheduler.EdgeOpsScheduler(
        get_config=lambda: config, get_stats=dict, get_alerts=list, get_hwid=lambda: "STOREHWID0001", clean_records=lambda: 0,
        alerts_dir=folder, config_dir=folder, models_dir=folder, on_remote_command=obeyed.append,
    )


def test_orders_are_obeyed_only_if_nobody_on_the_way_can_have_written_them():
    private, public = _key()
    hub, link, obeyed = _Hub(), _store(public), []
    scheduler = _scheduler({"heartbeat_url": hub.url, "heartbeat_token": "gizli-jeton", "store_name": "Test Market"}, obeyed)
    seen = []
    record, hub.db.record_heartbeat = hub.db.record_heartbeat, lambda payload, *a, **k: (seen.append(json.dumps(payload)), record(payload, *a, **k))[1]
    try:
        with mock.patch.object(hub_link, "HUB", link):
            assert scheduler.send_heartbeat()["ok"] is True
            hub.db.enqueue_command("STOREHWID0001", "mute_alerts", {"minutes": 60})
            assert scheduler.send_heartbeat()["ok"] is True and obeyed == []  # an old hub hears that the shop is alive, no more
            hub.db.enqueue_command("STOREHWID0001", "mute_alerts", {"minutes": 60})
            hub.update(private)
            link.now = 601.0
            assert scheduler.send_heartbeat()["ok"] is True and obeyed and obeyed[-1]["command"] == "mute_alerts"
        assert len(seen) == 3 and not any(word in text for text in seen for word in ("base64", "image", "video", "reason"))
    finally:
        hub.close()

if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print("PASS:", name)
