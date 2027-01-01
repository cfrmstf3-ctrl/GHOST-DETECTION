"""In-app Billing, Subscription Sync & License Upgrade Router.

Exposes:
  - GET  /api/billing/status         Current license status, HWID, plans & pre-filled checkout URL
  - POST /api/billing/activate       Offline Ed25519 verification & activation of GP-/GP2- license keys
  - POST /api/billing/sync           Asks the seller's website whether the licence was revoked or extended (the program does so once a day)
  - GET  /api/updates/check-remote   Cached GitHub Releases version check
"""

from __future__ import annotations

import asyncio
import hashlib
import http.client
import json
import re
import secrets
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import hub_link
from app_storage import ConfigStore
from license_manager import LICENSE_TIERS, REVOKED_REFUSAL, licence_answer, revocation, verify_signed_license_key
from server_state import state
from system_setup import get_hardware_id
from version import APP_VERSION

router = APIRouter()

BILLING_PORTAL_URL = "https://ghost-detection-pro.vercel.app"
HUB_LICENCE_URL = f"http://{hub_link.HUB_HOST}/api/license/sync"
GHOST_DEFENDER_URL = "https://docs-chi-ashen-50.vercel.app"
GHOST_DEFENDER_REPO_URL = "https://github.com/cfrmstf3-ctrl/GHOST-DEFENDER"
GITHUB_LATEST_RELEASE_API = "https://api.github.com/repos/cfrmstf3-ctrl/GHOST-DETECTION/releases/latest"
_UPDATE_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
A_DAY_SEC = 20 * 3600.0  # for a shop that switches its computer on a little earlier than the day before
RENEW_DAYS = 14  # from then on the panel warns that the licence ends

BILLING_PLANS: List[Dict[str, Any]] = [
    {"tier": "STD", "name": "Standart Mağaza", "max_cameras": 4, "price_try_month": 1490, "price_try_year": 14300, "price_usd_month": 39},
    {"tier": "PRO", "name": "Ghost Detection Pro", "max_cameras": 8, "price_try_month": 2490, "price_try_year": 23900, "price_usd_month": 69, "popular": True},
    {"tier": "ENT", "name": "Kurumsal (Çoklu Şube)", "max_cameras": 64, "price_try_month": 5990, "price_try_year": 57500, "price_usd_month": 159},
    {"tier": "LFT", "name": "Pro Ömür Boyu", "max_cameras": 16, "price_try_lifetime": 49900, "price_usd_lifetime": 1390},
]


class ActivateLicensePayload(BaseModel):
    license_key: str


def _days_remaining(expires_ymd: str) -> Optional[int]:
    if not expires_ymd or len(str(expires_ymd)) != 8:
        return None
    try:
        exp = datetime.strptime(str(expires_ymd), "%Y%m%d").replace(tzinfo=timezone.utc)
        delta = (exp - datetime.now(timezone.utc)).days
        return max(0, delta)
    except ValueError:
        return None


def _audit_billing(request: Request, action: str, target: str = "", summary: str = "") -> None:
    if state.rbac is None:
        return
    sess = state.get_rbac_session(request) or {}
    actor = str(sess.get("username") or "yerel")
    role = str(sess.get("role") or "admin")
    try:
        state.rbac.record_audit(actor, role, action, target=target, summary=summary)
    except Exception as exc:  # noqa: BLE001 - denetim kaydı yazılamasa da ödeme isteği sürmeli
        if state.logger:
            state.logger.warning("Denetim kaydi yazilamadi (%s): %s", action, exc)


def _build_defender_offer(cfg: Dict[str, Any], hwid: str) -> Dict[str, Any]:
    tier = str(cfg.get("license_tier") or "TRL").upper()
    eligible = tier in ("STD", "PRO", "ENT", "LFT") and not revocation(cfg)
    seed = (str(cfg.get("license_id") or "") or hwid or "GHOST").upper()
    tag = re.sub(r"[^A-Z0-9]", "", seed)[:4].ljust(4, "X")
    sig = hashlib.sha256(f"GDEF50|{tag}|{hwid}".encode("utf-8")).hexdigest()[:8].upper()
    coupon = f"GDEF50-{tag}-{sig}" if eligible else ""
    checkout_url = (
        f"{GHOST_DEFENDER_URL}/?{urlencode({'coupon': coupon, 'hwid': hwid})}#fiyatlandirma"
        if eligible
        else f"{GHOST_DEFENDER_URL}/#fiyatlandirma"
    )
    return {
        "product": "Ghost Defender",
        "website_url": GHOST_DEFENDER_URL,
        "repo_url": GHOST_DEFENDER_REPO_URL,
        "discount_pct": 50,
        "eligible": eligible,
        "coupon_code": coupon,
        "checkout_url": checkout_url,
        "headline": (
            f"Ghost Detection lisansınız aktif — Ghost Defender %50 indirimli! Kupon: {coupon}"
            if eligible
            else "Ghost Detection satın aldığınızda yan ürün Ghost Defender otomatik %50 indirime düşer!"
        ),
    }


@router.get("/api/billing/defender-offer")
async def api_billing_defender_offer():
    cfg = state.config_store.load() if state.config_store else {}
    return {"ok": True, **_build_defender_offer(cfg, get_hardware_id())}


@router.get("/api/billing/status")
async def api_billing_status():
    cfg = state.config_store.load() if state.config_store else {}
    hwid = get_hardware_id()
    tier = str(cfg.get("license_tier") or "TRL").upper()
    tier_meta = LICENSE_TIERS.get(tier, LICENSE_TIERS["TRL"])
    expires_ymd = str(cfg.get("license_expires_ymd") or "")
    checkout_url = f"{BILLING_PORTAL_URL}/?{urlencode({'plan': 'PRO', 'hwid': hwid})}#fiyatlandirma"
    return {
        "ok": True,
        "hwid": hwid,
        "license": {
            "tier": tier,
            "edition": cfg.get("license_edition") or tier_meta["label"],
            "key_masked": cfg.get("license_key_masked") or "TRIAL-14D",
            "max_cameras": int(cfg.get("license_max_cameras") or tier_meta["default_cameras"]),
            "expires_ymd": expires_ymd,
            "days_remaining": _days_remaining(expires_ymd),
        },
        "portal_url": BILLING_PORTAL_URL,
        "checkout_url": checkout_url,
        "plans": BILLING_PLANS,
        "defender_offer": _build_defender_offer(cfg, hwid),
    }


@router.post("/api/billing/activate")
async def api_billing_activate(payload: ActivateLicensePayload, request: Request):
    if state.config_store is None:
        return JSONResponse({"ok": False, "error": "Config store hazir degil"}, status_code=503)
    hwid = get_hardware_id()
    lic = verify_signed_license_key(payload.license_key, hwid=hwid)
    if not lic.get("ok"):
        return JSONResponse(lic, status_code=400)
    if revocation(state.config_store.load(), str(lic.get("license_id") or "")) == "closed":
        return JSONResponse({"ok": False, "error": REVOKED_REFUSAL}, status_code=403)
    patch = _licence_patch(lic, payload.license_key)
    merged = state.config_store.merge_partial(patch)
    state.apply_license_state()
    _audit_billing(
        request,
        "billing.activate",
        target=patch["license_tier"],
        summary=f"Lisans aktive edildi: {patch['license_edition']} ({patch['license_key_masked']})",
    )
    return {"ok": True, "license": lic, "config": ConfigStore.public_view(merged)}


def _licence_patch(lic: Dict[str, Any], key: str) -> Dict[str, Any]:
    """The settings of a new licence. The key itself, stored encrypted, is what the provider's server recognises the shop by."""
    return {
        "license_key": "".join(str(key or "").split()).upper(),
        "license_tier": lic.get("tier", "PRO"),
        "license_edition": lic.get("edition", ""),
        "license_key_masked": lic.get("key_masked", ""),
        "license_id": lic.get("license_id", ""),
        "license_max_cameras": int(lic.get("max_cameras") or 2),
        "license_expires_ymd": str(lic.get("expires_ymd") or ""),
    }


def _parse_semver(tag: str) -> Tuple[int, int, int]:
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", str(tag or ""))
    if not m:
        return (0, 0, 0)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _seconds_since(utc: Any) -> float:
    """Below zero if the clock was ahead when it was written down."""
    try:
        then = datetime.strptime(str(utc or ""), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return float("inf")
    return (datetime.now(timezone.utc) - then).total_seconds()


def licence_question_due(cfg: Dict[str, Any]) -> bool:
    """Once a day. A closed licence is asked about every time (hourly, server.py): a mistake of the seller shall end soon."""
    if not cfg.get("license_id"):  # a trial: nobody can have given money back
        return False
    return revocation(cfg) == "closed" or not 0.0 <= _seconds_since(cfg.get("license_last_sync_utc")) < A_DAY_SEC


def _ask(url: str, body: Dict[str, str]) -> Dict[str, Any]:
    """What is answered, also with a refusal; nothing if there is no answer."""
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": f"GhostDetectionPro/{APP_VERSION}"},
    )
    try:
        try:
            with hub_link.urlopen(request, timeout=10, private=True) as resp:
                answer = json.loads(resp.read(100_000))
        except urllib.error.HTTPError as refusal:
            answer = json.loads(refusal.read(100_000))
        return answer if isinstance(answer, dict) else {}
    except (OSError, ValueError, http.client.HTTPException) as exc:
        if state.logger:
            state.logger.info("Lisans sorulamadi (%s): %s", url, exc)
        return {}


def ask_about_licence() -> Dict[str, Any]:
    """Asks the seller whether the licence was revoked or extended: the website, where a list says so, and the hub, where there is
    a button for it. Without an answer that is certainly the seller's (the website signs it, the hub has a line of its own)
    nothing changes: no shop may lose its protection because of the network."""
    cfg = state.config_store.load()
    number, hwid, question = str(cfg.get("license_id") or ""), get_hardware_id(), secrets.token_hex(16)
    if not number:
        return {"ok": True, "revoked": ""}
    site = _ask(f"{BILLING_PORTAL_URL}/api/license/sync", {"license_id": number, "hwid": hwid, "question": question})
    hub = _ask(HUB_LICENCE_URL, {"license_id": number, "hwid": hwid})
    said = {
        "site": licence_answer(site, number, hwid, question),
        "hub": str(hub.get("status") or "") if hub.get("license_id") == number else "",  # or an earlier licence of this computer
    }
    if not any(said.values()) or state.config_store.load().get("license_id") != number:  # or another one was entered meanwhile
        return {"ok": False, "error": "Satıcıdan yanıt alınamadı. Biraz sonra yeniden deneyin."}

    now, known, news = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), revocation(cfg), ""
    patch: Dict[str, Any] = {"license_last_sync_utc": now}
    revoked_by = next((who for who, status in said.items() if status == "revoked"), "")
    if revoked_by:
        # The first answer only warns, the second one, a day later, closes. The seller types the numbers in by hand; whoever is
        # hit by a slip has a day to say so before the shop is without protection.
        patch["license_revoked_by"] = revoked_by
        if not known:
            patch.update(license_revoked=False, license_revoked_id=number, license_revoked_utc=now)
            news = "Satıcı lisansı iptal etti; analiz bir gün sonra duracak"
            state.tell_owner(
                "Satıcınız Ghost Detection lisansınızı iptal etti. Kameraların izlenmesi bir gün sonra duracak. "
                "Bir yanlışlık varsa satıcınızla görüşün."
            )
        elif known == "soon" and _seconds_since(cfg["license_revoked_utc"]) >= A_DAY_SEC:
            patch["license_revoked"] = True
            news = "Satıcı lisansı iptal etti; analiz durdu"
    elif known and said.get(cfg["license_revoked_by"]):  # the other one never knew of it
        patch.update(license_revoked=False, license_revoked_id="", license_revoked_utc="", license_revoked_by="")
        news = "Satıcı iptali geri aldı"
        if known == "soon":
            state.tell_owner("Satıcınız lisans iptalini geri aldı. Ghost Detection kameraları izlemeye devam ediyor.")
    days = _days_remaining(cfg["license_expires_ymd"])
    if said["site"] == "renewed" and days is not None and days <= RENEW_DAYS:
        lic = verify_signed_license_key(str(site.get("renewed_key") or ""), hwid=hwid)
        if lic.get("signed"):  # an empty key would be a trial
            patch.update(_licence_patch(lic, site["renewed_key"]))
            news = f"Satıcı lisansı uzattı: {patch['license_expires_ymd']}"
    merged = state.config_store.merge_partial(patch)
    state.apply_license_state()
    if news and state.rbac is not None:
        state.rbac.record_audit("otomatik", "system", "billing.sync", target=number, summary=news)
    return {"ok": True, "revoked": revocation(merged)}


@router.post("/api/billing/sync")
async def api_billing_sync():
    """The panel's button "check again"."""
    if state.config_store is None:
        return JSONResponse({"ok": False, "error": "Config store hazir degil"}, status_code=503)
    return await asyncio.to_thread(ask_about_licence)


@router.get("/api/updates/check-remote")
async def api_updates_check_remote(force: bool = False):
    """Check GitHub Releases for a newer version of Ghost Detection Pro (1h cached, offline-safe)."""
    now = time.time()
    if not force and _UPDATE_CACHE["data"] is not None and (now - _UPDATE_CACHE["ts"]) < 3600:
        return _UPDATE_CACHE["data"]

    try:
        req = urllib.request.Request(
            GITHUB_LATEST_RELEASE_API,
            headers={"Accept": "application/vnd.github+json", "User-Agent": f"GhostDetectionPro/{APP_VERSION}"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
        latest_tag = str(rel.get("tag_name") or "").lstrip("vV")
        assets = rel.get("assets") or []
        win_asset = next((a for a in assets if str(a.get("name", "")).lower().endswith(".exe")), None)
        update_available = _parse_semver(latest_tag) > _parse_semver(APP_VERSION)
        result = {
            "ok": True,
            "offline": False,
            "current_version": APP_VERSION,
            "latest_version": latest_tag or APP_VERSION,
            "update_available": update_available,
            "download_url": (win_asset or {}).get("browser_download_url") or rel.get("html_url") or f"{BILLING_PORTAL_URL}/#indir",
            "release_url": rel.get("html_url") or f"{BILLING_PORTAL_URL}/#indir",
            "release_notes": str(rel.get("body") or "")[:400],
        }
        _UPDATE_CACHE["ts"] = now
        _UPDATE_CACHE["data"] = result
        return result
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return {
            "ok": True,
            "offline": True,
            "current_version": APP_VERSION,
            "latest_version": APP_VERSION,
            "update_available": False,
            "download_url": f"{BILLING_PORTAL_URL}/#indir",
        }
