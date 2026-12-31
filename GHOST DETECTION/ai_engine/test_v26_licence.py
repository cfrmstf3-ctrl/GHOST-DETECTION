"""A licence whose money was given back ends, and nothing but the seller's own word can end one."""

from __future__ import annotations

import asyncio
import base64
import contextlib
from datetime import datetime, timedelta, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import types
from unittest import mock

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

import hub_link
import license_manager
import vendor_signing
from license_manager import licence_answer
from routers import billing_router, setup_router
from test_v26_kvkk import _state
from test_v26_private_pictures import _Hub, _key, _store

PC, NUMBER, QUESTION = "GHOST-AAAA-BBBB-CCCC", "A530E3", "00112233445566778899aabbccddeeff"
SEED = hashlib.sha256(b"ghost-odeme-deneme").digest()  # the well-known key of trial purchases (docs/api/_lib/license.js)
KEY = Ed25519PrivateKey.from_private_bytes(SEED)
PUBLIC = KEY.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
NOBODY = "http://nobody.test"  # refused at once: not encrypted
VISITOR = types.SimpleNamespace(headers={}, cookies={})


def _in(days):
    return (datetime.now(timezone.utc) + timedelta(days=days)).strftime("%Y%m%d")


def _licence(number=NUMBER, days=300, key=KEY):
    """A key as the website sells it."""
    sig = key.sign(license_manager._gp2_payload("PRO", _in(days), 8, number, PC))
    return f"GP2-PRO-{_in(days)}-08C-{number}-{vendor_signing.b32encode(sig)}"


def _answer(status, asked, key=KEY, **more):
    words = "|".join(("GHOST-LICENCE-1", status, asked["license_id"], asked["hwid"], asked["question"]))
    return {"ok": True, "status": status, "signature": base64.b64encode(key.sign(words.encode())).decode(), **more}


class _Site:
    """The seller's website on this computer. `says(asked)` is what it answers; `asked`: every question."""

    def __init__(self):
        site, self.asked = self, []
        self.now("active")

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                site.asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                answer = site.says(site.asked[-1])
                code, body, length = answer if isinstance(answer, tuple) else (200, json.dumps(answer).encode(), None)
                if code:
                    self.send_response(code)
                    self.send_header("Content-Length", str(length or len(body)))
                    self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.2", 0), Handler)  # 127.0.0.1 is the hub
        self.url = "http://{}:{}".format(*self.server.server_address)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def now(self, status, **more):
        self.says = lambda asked: _answer(status, asked, **more)


@contextlib.contextmanager
def _shop(**settings):
    """A shop with a licence of the website, whose cameras are being watched."""
    shop, site = _state(), _Site()
    shop.site, shop.told = site, []
    shop.tell_owner = shop.told.append
    shop.build_detector_config = lambda *args, **kw: None
    shop.detector = types.SimpleNamespace(running=True, config=types.SimpleNamespace(alerts_dir=""), update_config=lambda config: None)
    shop.detector.start = lambda: setattr(shop.detector, "running", True)
    shop.detector.stop = lambda: setattr(shop.detector, "running", False)
    here = {"state": shop, "get_hardware_id": lambda: PC}
    with (
        mock.patch.multiple(billing_router, BILLING_PORTAL_URL=site.url, HUB_LICENCE_URL=NOBODY, **here),
        mock.patch.multiple(setup_router, **here),
        mock.patch.object(license_manager, "GP2_BILLING_PUBLIC_KEY_HEX", PUBLIC),
    ):
        assert _enter(_licence())["ok"]
        shop.config_store.merge_partial({"setup_completed": True, **settings})
        shop.apply_license_state()
        try:
            yield shop
        finally:
            site.server.shutdown()
            site.server.server_close()


def _enter(key, wizard=False):
    if wizard:
        said = asyncio.run(setup_router.setup_activate(setup_router.SetupActivatePayload(license_key=key), VISITOR))
    else:
        said = asyncio.run(billing_router.api_billing_activate(billing_router.ActivateLicensePayload(license_key=key), VISITOR))
    return said if isinstance(said, dict) else {**json.loads(said.body), "code": said.status_code}


def _ask(shop, hours_later=0.0):
    """The question to the seller, some hours after the last one. Returns (does the analysis run, what the panel shows)."""
    cfg = shop.config_store.load()
    for name in ("license_last_sync_utc", "license_revoked_utc"):
        if cfg[name]:
            then = datetime.strptime(cfg[name], "%Y-%m-%dT%H:%M:%SZ") - timedelta(hours=hours_later)
            shop.config_store.merge_partial({name: then.strftime("%Y-%m-%dT%H:%M:%SZ")})
    shop.answer = asyncio.run(billing_router.api_billing_sync())
    return shop.detector.running, asyncio.run(setup_router.api_license_status())["revoked"]


def _close(shop):
    shop.site.now("revoked")
    assert _ask(shop) == (True, "soon") and _ask(shop, 21) == (False, "closed")


def test_the_website_signs_the_words_that_the_program_checks():
    # The same line stands in odeme_testi/odeme.test.js
    answer = {"status": "revoked", "signature": "Qv4oht+iGNu0z/JSXOd1BGzdMmCPxzE8mNT1B9heJS6THOVoOa1IzMQqUo6St/uveNxcJhK4LJMwEHP82QI/Bg=="}
    with mock.patch.object(license_manager, "GP2_BILLING_PUBLIC_KEY_HEX", PUBLIC):
        assert licence_answer(answer, NUMBER, PC, QUESTION) == "revoked"
        assert licence_answer({**answer, "status": "active"}, NUMBER, PC, QUESTION) == ""
        assert licence_answer(answer, "B530E3", PC, QUESTION) == licence_answer(answer, NUMBER, PC[:-1] + "D", QUESTION) == ""
        assert licence_answer(answer, NUMBER, PC, QUESTION[::-1]) == licence_answer({"status": "revoked"}, NUMBER, PC, QUESTION) == ""
    assert licence_answer(answer, NUMBER, PC, QUESTION) == ""  # nor does the trial's key count in the program that is sold


def test_a_refunded_licence_warns_at_once_and_ends_a_day_later():
    with _shop() as shop:
        assert _ask(shop) == (True, "") and shop.told == []
        shop.site.now("revoked")
        assert _ask(shop, 21) == (True, "soon") and "bir gün sonra duracak" in shop.told.pop()
        assert _ask(shop, 5) == (True, "soon") and shop.told == []  # the button in the panel on the same day
        assert _ask(shop, 16) == (False, "closed") and "iptal etti" in shop.told.pop()
        assert _ask(shop, 1) == (False, "closed") and shop.told == []
        # The seller's mistake is put right
        shop.site.now("active")
        assert _ask(shop, 1) == (True, "") and "yeniden izliyor" in shop.told.pop()
        shop.site.now("revoked")
        assert _ask(shop, 21) == (True, "soon") and shop.told.pop()
        shop.site.now("active")
        assert _ask(shop, 21) == (True, "") and "geri aldı" in shop.told.pop() and shop.told == []
        assert [entry["summary"].split(";")[0] for entry in shop.rbac.list_audit() if entry["action"] == "billing.sync"] == [
            "Satıcı iptali geri aldı", "Satıcı lisansı iptal etti", "Satıcı iptali geri aldı", "Satıcı lisansı iptal etti", "Satıcı lisansı iptal etti",
        ]


def test_only_the_seller_can_change_anything():
    stranger, replayed = Ed25519PrivateKey.generate(), {"license_id": NUMBER, "hwid": PC, "question": QUESTION}
    for said in ("revoked", "active"):
        answers = {
            "a page of the internet provider": lambda asked: (200, b"<html>Fatura</html>", None),
            "a list": lambda asked: [said],
            "half an answer": lambda asked: (200, json.dumps(_answer(said, asked)).encode()[:-9], 5000),
            "an error of the website": lambda asked: (500, b"FUNCTION_INVOCATION_FAILED", None),
            "no website at all": lambda asked: (0, b"SSH-2.0-dropbear\r\n", None),
            "the website of before 31 December 2026": lambda asked: {"ok": True, "status": said, "revoked": said == "revoked"},
            "no real signature": lambda asked: {**_answer(said, asked), "signature": "AAAA*"},
            "somebody else's signature": lambda asked: _answer(said, asked, key=stranger),
            "another licence": lambda asked: _answer(said, {**asked, "license_id": "B530E3"}),
            "another computer": lambda asked: _answer(said, {**asked, "hwid": "GHOST-0000-0000-0000"}),
            "an answer that was heard before": lambda asked: _answer(said, replayed),
        }
        with _shop() as shop:
            if said == "active":
                _close(shop)
            before = shop.config_store.load()
            for what, answer in answers.items():
                shop.site.says = answer
                _ask(shop)
                assert shop.answer["ok"] is False and shop.config_store.load() == before, what
            shop.site.server.shutdown()
            shop.site.server.server_close()
            _ask(shop)
            assert shop.answer["ok"] is False and shop.config_store.load() == before, "no internet"
            assert shop.detector.running is (said == "revoked")


def test_another_licence_works_at_once_and_the_revoked_one_no_more():
    for wizard in (False, True):
        with _shop() as shop:
            _close(shop)
            refused = _enter(_licence(), wizard)
            assert (refused["code"], refused["error"]) == (403, license_manager.REVOKED_REFUSAL) and not shop.detector.running
            assert _enter(_licence("B530E3"), wizard)["ok"] and shop.detector.running
            assert _enter(_licence(), wizard)["code"] == 403 and shop.detector.running  # the old one, once more
            shop.site.now("active")
            assert _ask(shop) == (True, "") and shop.site.asked[-1]["license_id"] == "B530E3"


def test_the_sellers_button_on_the_hub_does_the_same():
    private, public = _key()
    hub, link = _Hub(), _store(public)
    try:
        with _shop() as shop, mock.patch.object(hub_link, "HUB", link):
            billing_router.HUB_LICENCE_URL = f"http://127.0.0.1:{hub.port}/api/license/sync"
            hub.db.upsert_license(license_id=NUMBER, hwid=PC)
            hub.db.set_license_status(NUMBER, "revoked")
            hub.update()  # a hub that cannot prove whose it is
            assert _ask(shop) == (True, "") and [path for path, _ in hub.calls] == ["/health"]
            hub.update(private)
            link.now = 601.0
            assert _ask(shop) == (True, "soon") and _ask(shop, 21) == (False, "closed") and hub.calls[-1] == ("/api/license/sync", True)
            # Only who has revoked it can take it back, whatever the website says
            with mock.patch.object(billing_router, "HUB_LICENCE_URL", NOBODY):
                assert _ask(shop) == (False, "closed") and shop.answer == {"ok": True, "revoked": "closed"}
            hub.db.set_license_status(NUMBER, "suspended")  # the hub itself serves such a shop no more; the program goes on
            assert _ask(shop) == (True, "")
            # The computer's next licence is another one, also for the hub, which does not know it
            hub.db.set_license_status(NUMBER, "revoked")
            assert _enter(_licence("B530E3"))["ok"] and _ask(shop) == (True, "") and _ask(shop, 21) == (True, "")
            with mock.patch("license_crypto.GP2_BILLING_PUBLIC_KEY_HEX", PUBLIC):
                served = [hub.ctx.authorize_vlm({}, {"license_key": _licence(number), "hwid": PC})["ok"] for number in (NUMBER, "B530E3")]
            assert served == [False, True]
    finally:
        hub.close()


def test_an_extended_licence_is_taken_in_its_last_two_weeks():
    for left, taken in ((20, False), (10, True)):
        with _shop(license_expires_ymd=_in(left)) as shop:
            shop.site.now("renewed", renewed_key=_licence(days=31))
            assert _ask(shop) == (True, "")
            cfg = shop.config_store.load()
            assert (cfg["license_expires_ymd"], cfg["license_id"]) == (_in(31 if taken else left), NUMBER)
            assert (cfg["license_key"] == _licence(days=31)) is taken
            before = cfg["license_expires_ymd"]
            assert _ask(shop, 21) == (True, "") and shop.config_store.load()["license_expires_ymd"] == before  # not every day anew
    for key in ("", "TRIAL", "GP2-PRO", None, _licence(key=Ed25519PrivateKey.generate())):
        with _shop(license_expires_ymd=_in(10)) as shop:
            shop.site.now("renewed", renewed_key=key)
            assert _ask(shop) == (True, "") and shop.config_store.load()["license_expires_ymd"] == _in(10)
    with _shop(license_expires_ymd=_in(10)) as shop:  # another licence is entered while the question is on its way
        shop.site.says = lambda asked: _enter(_licence("B530E3")) and _answer("renewed", asked, renewed_key=_licence(days=31))
        _ask(shop)
        cfg = shop.config_store.load()
        assert shop.answer["ok"] is False and (cfg["license_id"], cfg["license_expires_ymd"]) == ("B530E3", _in(300))
    with _shop(license_expires_ymd="") as shop:  # from the time before licences had an end
        shop.site.now("renewed", renewed_key=_licence(days=31))
        assert _ask(shop) == (True, "") and shop.config_store.load()["license_expires_ymd"] == ""


def test_the_seller_is_asked_once_a_day_and_hears_only_the_two_numbers():
    due = billing_router.licence_question_due
    with _shop() as shop:
        assert due(shop.config_store.load())
        _ask(shop)
        asked = shop.site.asked[0]
        assert {**asked, "question": ""} == {"license_id": NUMBER, "hwid": PC, "question": ""} and len(asked["question"]) == 32
        assert not due(shop.config_store.load())
        _ask(shop, 21)
        assert shop.site.asked[1]["question"] != asked["question"]
        for hours, wanted in ((1, False), (21, True), (-3, True)):  # the last: the clock was wrong when it was asked
            then = datetime.now(timezone.utc) - timedelta(hours=hours)
            shop.config_store.merge_partial({"license_last_sync_utc": then.strftime("%Y-%m-%dT%H:%M:%SZ")})
            assert due(shop.config_store.load()) is wanted, hours
        _close(shop)
        assert due(shop.config_store.load())  # every hour, so that a mistake ends soon
        shop.config_store.merge_partial({"license_id": ""})  # a trial
        shop.site.asked.clear()
        _ask(shop)
        assert not due(shop.config_store.load()) and shop.site.asked == [] and shop.answer["ok"] is True


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print("PASS:", name)
