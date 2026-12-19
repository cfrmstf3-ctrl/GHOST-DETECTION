"""Zero-Cost Mobile Companion Bridge for Ghost Detection Pro:
  1) CloudflareTunnelManager: Free zero-port-forwarding HTTPS tunnel (`cloudflared`)
     so staff outside the store (4G/5G) stream 10s MP4 clips directly from the store PC (0 TL bandwidth).
  2) FirebasePushBridge: Free-tier FCM HTTP v1 push notifications (wakes locked phones even
     when app is closed) + Cloud Firestore Spark text-only sync ('Ben Ilgileniyorum' & alerts).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request

from version import APP_VERSION


# ---------------------------------------------------------------------------
# 1. Free Cloudflare Tunnel Manager (trycloudflare.com or Named Tunnel Token)
# ---------------------------------------------------------------------------
class CloudflareTunnelManager:
    """Manages an optional local `cloudflared` subprocess for remote mobile-data clip access."""

    _TRY_RE = re.compile(r"(https://[a-zA-Z0-9-]+\.trycloudflare\.com)")

    def __init__(self, app_dir: Optional[Path] = None, logger: Any = None, on_url_ready: Any = None) -> None:
        self._app_dir = Path(app_dir) if app_dir else Path(__file__).resolve().parent.parent
        self._logger = logger
        self._on_url_ready = on_url_ready
        self._proc: Optional[subprocess.Popen] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.public_url: str = ""
        self.running: bool = False
        self.error: str = ""
        self._mode: str = "off"

    def find_binary(self) -> Optional[str]:
        names = ("cloudflared.exe", "cloudflared") if os.name == "nt" else ("cloudflared",)
        for base in (self._app_dir, self._app_dir / "ai_engine", Path(__file__).resolve().parent):
            for nm in names:
                p = base / nm
                if p.is_file():
                    return str(p)
        for nm in names:
            found = shutil.which(nm)
            if found:
                return found
        return None

    def start(self, local_port: int = 8080, tunnel_token: str = "", custom_url: str = "") -> Dict[str, Any]:
        self.stop()
        bin_path = self.find_binary()
        if not bin_path:
            self.error = "cloudflared bulunamadi (istege bagli; kurulum klasorune cloudflared.exe koyabilirsiniz)."
            return self.status()

        self._stop.clear()
        self.error = ""
        tok = (tunnel_token or "").strip()
        if tok:
            cmd = [bin_path, "tunnel", "--no-autoupdate", "run", "--token", tok]
            self._mode = "named"
            self.public_url = (custom_url or "").strip().rstrip("/")
        else:
            cmd = [bin_path, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{int(local_port)}"]
            self._mode = "quick"
            self.public_url = ""

        try:
            kwargs: Dict[str, Any] = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
                "bufsize": 1,
            }
            if os.name == "nt":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self._proc = subprocess.Popen(cmd, **kwargs)
            self.running = True
            threading.Thread(target=self._watch_output, daemon=True, name="ghost-cloudflared").start()
            if self._logger:
                self._logger.info("Cloudflare Tunnel baslatildi (mod=%s).", self._mode)
        except (OSError, subprocess.SubprocessError) as exc:
            self.error = f"Cloudflare Tunnel baslatilamadi: {exc}"
            if self._logger:
                self._logger.error("Cloudflare Tunnel baslatma hatasi: %s", exc)
            self.running = False
        return self.status()

    def _watch_output(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                if self._stop.is_set():
                    break
                m = self._TRY_RE.search(line)
                if m:
                    url_found = m.group(1).rstrip("/")
                    with self._lock:
                        self.public_url = url_found
                    if self._logger:
                        self._logger.info("Cloudflare Tunnel hazir: %s", url_found)
                    if self._on_url_ready is not None:
                        try:
                            self._on_url_ready(url_found)
                        except (OSError, ValueError, RuntimeError) as cb_exc:
                            if self._logger:
                                self._logger.warning("Tunnel URL bildirim callback hatasi: %s", cb_exc)
        except (OSError, ValueError) as exc:
            if self._logger:
                self._logger.warning("Cloudflare Tunnel cikti okuyucu durdu: %s", exc)
        finally:
            with self._lock:
                self.running = False

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                except OSError:
                    pass
        with self._lock:
            self.running = False
            self.public_url = ""
            self._mode = "off"

    def sync_tunnel_url_async(self, store_id: str, tunnel_url: str, store_name: str = "") -> None:
        """Publish refreshed Cloudflare Tunnel HTTPS URL to Firestore so 4G/5G phones auto-reconnect."""
        if not self.configured or not store_id or not tunnel_url:
            return

        def _worker() -> None:
            oauth = self._get_oauth_token()
            if not oauth:
                return
            fields = {
                "tunnel_url": str(tunnel_url).rstrip("/"),
                "tunnel_updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            if store_name:
                fields["store_name"] = store_name
            self._write_firestore_doc(
                oauth,
                f"stores/{store_id}",
                fields,
                update_mask=tuple(fields.keys()),
            )

        threading.Thread(target=_worker, daemon=True).start()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "installed": self.find_binary() is not None,
                "running": self.running,
                "mode": self._mode,
                "public_url": self.public_url,
                "error": self.error,
            }


def _sign_rs256_pure_python(pem_private_key: str, data: bytes) -> bytes:
    """Zero-dependency stdlib RS256 (PKCS#1 v1.5 SHA-256) signer for PKCS#8/PKCS#1 PEM keys."""
    import base64
    import hashlib

    b64 = "".join(ln.strip() for ln in pem_private_key.splitlines() if ln.strip() and not ln.startswith("-----"))
    der = base64.b64decode(b64)

    def _read_tlv(buf: bytes, pos: int):
        tag = buf[pos]
        pos += 1
        ln = buf[pos]
        pos += 1
        if ln & 0x80:
            nbytes = ln & 0x7F
            ln = int.from_bytes(buf[pos : pos + nbytes], "big")
            pos += nbytes
        return tag, buf[pos : pos + ln], pos + ln

    def _parse_seq(buf: bytes):
        items = []
        p = 0
        while p < len(buf):
            t, v, p = _read_tlv(buf, p)
            items.append((t, v))
        return items

    _, outer, _ = _read_tlv(der, 0)
    parts = _parse_seq(outer)
    # PKCS#8 wraps PKCS#1 RSAPrivateKey inside an OCTET STRING (tag 0x04) at index 2
    if len(parts) >= 3 and parts[2][0] == 0x04:
        _, inner, _ = _read_tlv(parts[2][1], 0)
        rsa_parts = _parse_seq(inner)
    else:
        rsa_parts = parts

    n = int.from_bytes(rsa_parts[1][1], "big")
    d = int.from_bytes(rsa_parts[3][1], "big")
    k = (n.bit_length() + 7) // 8
    digest_info = bytes.fromhex("3031300d060960864801650304020105000420") + hashlib.sha256(data).digest()
    ps = b"\xff" * (k - 3 - len(digest_info))
    em = b"\x00\x01" + ps + b"\x00" + digest_info
    sig_int = pow(int.from_bytes(em, "big"), d, n)
    return sig_int.to_bytes(k, "big")


# ---------------------------------------------------------------------------
# 2. Firebase Cloud Messaging (FCM HTTP v1) + Cloud Firestore (Spark Free Tier)
# ---------------------------------------------------------------------------
class FirebasePushBridge:
    """Zero-cost FCM HTTP v1 Push + Firestore text-only state sync.

    Reads optional service account JSON from `%ProgramData%\\Ghost Detection\\config\\firebase_service_account.json`.
    NEVER uploads images or videos to Firebase — only text metadata & clip path!
    """

    def __init__(self, config_dir: Path, logger: Any = None) -> None:
        self.sa_path = Path(config_dir) / "firebase_service_account.json"
        self._logger = logger
        self._lock = threading.Lock()
        self._sa: Optional[Dict[str, Any]] = None
        self._project_id: str = ""
        self._access_token: str = ""
        self._token_exp: float = 0.0
        self.last_push_utc: str = ""
        self.last_error: str = ""
        self.reload()

    def reload(self) -> bool:
        with self._lock:
            self._sa = None
            self._project_id = ""
            self._access_token = ""
            self._token_exp = 0.0
            if not self.sa_path.is_file():
                return False
            try:
                data = json.loads(self.sa_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("project_id") and data.get("private_key") and data.get("client_email"):
                    self._sa = data
                    self._project_id = str(data["project_id"])
                    return True
            except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
                self.last_error = str(exc)
                if self._logger:
                    self._logger.warning("Firebase service account okunamadi: %s", exc)
            return False

    def save_service_account_json(self, raw_json: str) -> Dict[str, Any]:
        try:
            parsed = json.loads(raw_json)
            if not (parsed.get("project_id") and parsed.get("private_key") and parsed.get("client_email")):
                return {"ok": False, "error": "Gecersiz Firebase Service Account JSON (project_id / private_key / client_email eksik)."}
            self.sa_path.parent.mkdir(parents=True, exist_ok=True)
            self.sa_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
            self.reload()
            return {"ok": True, "project_id": self._project_id}
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            return {"ok": False, "error": f"JSON ayristirma hatasi: {exc}"}

    @property
    def configured(self) -> bool:
        return self._sa is not None and bool(self._project_id)

    def _get_oauth_token(self) -> Optional[str]:
        with self._lock:
            if not self._sa:
                return None
            if self._access_token and time.time() < self._token_exp - 60:
                return self._access_token
            sa = dict(self._sa)

        # Prefer google-auth when present; otherwise lightweight JWT RS256 exchange via cryptography
        try:
            from google.oauth2 import service_account  # type: ignore
            from google.auth.transport.requests import Request  # type: ignore

            creds = service_account.Credentials.from_service_account_info(
                sa,
                scopes=[
                    "https://www.googleapis.com/auth/firebase.messaging",
                    "https://www.googleapis.com/auth/datastore",
                ],
            )
            creds.refresh(Request())
            with self._lock:
                self._access_token = str(creds.token)
                self._token_exp = time.time() + 3300.0
                return self._access_token
        except (OSError, ValueError) as exc:
            if self._logger:
                self._logger.warning("Cloudflare Tunnel cikti okuyucu durdu: %s", exc)

        try:
            import base64

            def _b64u(b: bytes) -> str:
                return base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")

            now = int(time.time())
            hdr = _b64u(json.dumps({"alg": "RS256", "typ": "JWT"}).encode())
            clm = _b64u(
                json.dumps(
                    {
                        "iss": sa["client_email"],
                        "scope": "https://www.googleapis.com/auth/firebase.messaging https://www.googleapis.com/auth/datastore",
                        "aud": "https://oauth2.googleapis.com/token",
                        "iat": now,
                        "exp": now + 3600,
                    }
                ).encode()
            )
            signing_input = f"{hdr}.{clm}".encode("ascii")
            try:
                from cryptography.hazmat.primitives import hashes, serialization  # type: ignore
                from cryptography.hazmat.primitives.asymmetric import padding  # type: ignore

                key = serialization.load_pem_private_key(sa["private_key"].encode("utf-8"), password=None)
                sig = key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
            except Exception:
                sig = _sign_rs256_pure_python(sa["private_key"], signing_input)
            assertion = f"{hdr}.{clm}.{_b64u(sig)}"

            body = f"grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer&assertion={assertion}".encode("ascii")
            req = urllib.request.Request(
                "https://oauth2.googleapis.com/token",
                data=body,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                tok_data = json.loads(resp.read().decode("utf-8"))
            with self._lock:
                self._access_token = str(tok_data["access_token"])
                self._token_exp = time.time() + float(tok_data.get("expires_in", 3600))
                return self._access_token
        except Exception as exc:
            self.last_error = f"Firebase OAuth hatasi: {exc}"
            return None

    def send_alert_async(
        self,
        fcm_tokens: List[str],
        store_id: str,
        store_name: str,
        alert: Dict[str, Any],
        lan_url: str,
        tunnel_url: str = "",
    ) -> None:
        if not self.configured:
            return
        tokens = [t.strip() for t in fcm_tokens if t and t.strip()]
        if not tokens and not store_id:
            return

        def _worker() -> None:
            oauth = self._get_oauth_token()
            if not oauth:
                return
            aid = str(alert.get("id", ""))
            cam = str(alert.get("camera_name", "Kamera"))
            ts = str(alert.get("timestamp", ""))
            reason = str(alert.get("reason", "Ürün bedene alındı. Çıkışta kontrol edin."))
            conf = str(round(float(alert.get("confidence", 0.0))))
            case_id = str(alert.get("case_id", ""))
            clip_rel = f"/clips/{aid}.mp4"

            # 1) High-priority FCM HTTP v1 push to every paired phone (wakes locked screen)
            fcm_url = f"https://fcm.googleapis.com/v1/projects/{self._project_id}/messages:send"
            for tok in tokens:
                msg = {
                    "message": {
                        "token": tok,
                        "notification": {
                            "title": f"{cam} • Şüpheli Hareket (%{conf})",
                            "body": f"{reason} ({ts})",
                        },
                        "android": {
                            "priority": "HIGH",
                            "notification": {
                                "channel_id": "ghost_alerts_high",
                                "sound": "default",
                            },
                        },
                        "apns": {
                            "headers": {"apns-priority": "10"},
                            "payload": {"aps": {"sound": "default", "content-available": 1}},
                        },
                        "data": {
                            "alert_id": aid,
                            "case_id": case_id,
                            "store_id": store_id,
                            "store_name": store_name,
                            "camera_name": cam,
                            "timestamp": ts,
                            "confidence": conf,
                            "reason": reason,
                            "clip_path": clip_rel,
                            "lan_url": lan_url,
                            "tunnel_url": tunnel_url,
                        },
                    }
                }
                try:
                    req = urllib.request.Request(
                        fcm_url,
                        data=json.dumps(msg).encode("utf-8"),
                        headers={"Authorization": f"Bearer {oauth}", "Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5.0):
                        pass
                    self.last_push_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                except (urllib.error.URLError, OSError, TimeoutError) as exc:
                    self.last_error = str(exc)
                    if self._logger:
                        self._logger.warning("FCM bildirim gonderimi basarisiz: %s", exc)

            # 2) Sync text-only document to Cloud Firestore Spark (0 bytes of video uploaded!)
            if store_id and aid:
                self._write_firestore_doc(
                    oauth,
                    f"stores/{store_id}/alerts/{aid}",
                    {
                        "id": aid,
                        "case_id": case_id,
                        "camera_name": cam,
                        "timestamp": ts,
                        "confidence": conf,
                        "reason": reason,
                        "status": str(alert.get("status", "pending")),
                        "claimed_by": str(alert.get("claimed_by", "")),
                        "clip_path": clip_rel,
                        "lan_url": lan_url,
                        "tunnel_url": tunnel_url,
                    },
                )

        threading.Thread(target=_worker, daemon=True).start()

    def send_clip_ready_async(
        self,
        fcm_tokens: List[str],
        store_id: str,
        event: Dict[str, Any],
    ) -> None:
        """Silent data-only FCM push once the 10s MP4 clip finishes writing so phones refresh playback."""
        if not self.configured:
            return
        aid = str(event.get("id", ""))
        if not aid:
            return
        status = str(event.get("video_status", "ready"))
        tokens = [t.strip() for t in fcm_tokens if t and t.strip()]
        clip_rel = f"/clips/{aid}.mp4"
        dur = str(round(float(event.get("video_duration_sec", 0.0)), 1))

        def _worker() -> None:
            oauth = self._get_oauth_token()
            if not oauth:
                return
            fcm_url = f"https://fcm.googleapis.com/v1/projects/{self._project_id}/messages:send"
            for tok in tokens:
                msg = {
                    "message": {
                        "token": tok,
                        "android": {"priority": "HIGH"},
                        "apns": {"headers": {"apns-priority": "5"}, "payload": {"aps": {"content-available": 1}}},
                        "data": {
                            "type": "video_ready",
                            "alert_id": aid,
                            "clip_path": clip_rel,
                            "video_status": status,
                            "video_duration_sec": dur,
                        },
                    }
                }
                try:
                    req = urllib.request.Request(
                        fcm_url,
                        data=json.dumps(msg).encode("utf-8"),
                        headers={"Authorization": f"Bearer {oauth}", "Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5.0):
                        pass
                except (urllib.error.URLError, OSError, TimeoutError) as exc:
                    self.last_error = str(exc)
            if store_id and aid:
                self._write_firestore_doc(
                    oauth,
                    f"stores/{store_id}/alerts/{aid}",
                    {"video_status": status, "video_duration_sec": dur, "clip_path": clip_rel},
                )

        threading.Thread(target=_worker, daemon=True).start()

    def sync_claim_async(self, store_id: str, alert_id: str, claimed_by: str, claimed_at: str) -> None:
        if not self.configured or not store_id or not alert_id:
            return

        def _worker() -> None:
            oauth = self._get_oauth_token()
            if not oauth:
                return
            self._write_firestore_doc(
                oauth,
                f"stores/{store_id}/alerts/{alert_id}",
                {"claimed_by": claimed_by, "claimed_at": claimed_at},
                update_mask=("claimed_by", "claimed_at"),
            )

        threading.Thread(target=_worker, daemon=True).start()

    def sync_heartbeat(self, store_id: str, payload: Dict[str, Any]) -> bool:
        """Write 5-min text-only store health telemetry to Firestore (`stores/{storeId}/health/latest`)."""
        if not self.configured or not store_id:
            return False
        oauth = self._get_oauth_token()
        if not oauth:
            return False
        fields = {
            "hwid": str(payload.get("hwid", store_id)),
            "store_name": str(payload.get("store_name", "Mağaza 1")),
            "version": str(payload.get("version", APP_VERSION)),
            "profile": str(payload.get("profile", "balanced")),
            "cpu_pct": str(payload.get("cpu_pct", 0.0)),
            "ram_pct": str(payload.get("ram_pct", 0.0)),
            "engine_ram_gb": str(payload.get("engine_ram_gb", 0.0)),
            "cameras_online": str(payload.get("cameras_online", 0)),
            "cameras_total": str(payload.get("cameras_total", 0)),
            "analyze_fps": str(payload.get("analyze_fps", 0.0)),
            "license_status": str(payload.get("license_status", "trial")),
            "uptime_sec": str(payload.get("uptime_sec", 0)),
            "last_seen_utc": str(payload.get("utc", "")),
        }
        before_err = self.last_error
        self.last_error = ""
        self._write_firestore_doc(oauth, f"stores/{store_id}/health/latest", fields)
        ok_health = self.last_error == ""
        # Also stamp parent store doc so Firebase Console -> Firestore -> stores shows fleet at a glance
        self._write_firestore_doc(
            oauth,
            f"stores/{store_id}",
            {
                "store_name": fields["store_name"],
                "last_seen_utc": fields["last_seen_utc"],
                "cameras_online": fields["cameras_online"],
                "cameras_total": fields["cameras_total"],
                "cpu_pct": fields["cpu_pct"],
                "ram_pct": fields["ram_pct"],
                "license_status": fields["license_status"],
                "version": fields["version"],
                "tunnel_url": str(payload.get("tunnel_url", "")),
            },
        )
        ok_store = self.last_error == ""
        if ok_health and ok_store:
            self.last_error = before_err
            return True
        return False

    def _write_firestore_doc(
        self,
        oauth: str,
        doc_path: str,
        fields: Dict[str, str],
        update_mask: Optional[tuple] = None,
    ) -> None:
        url = f"https://firestore.googleapis.com/v1/projects/{self._project_id}/databases/(default)/documents/{doc_path}"
        if update_mask:
            url += "?" + "&".join(f"updateMask.fieldPaths={k}" for k in update_mask)
        body = {"fields": {k: {"stringValue": str(v)} for k, v in fields.items()}}
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Authorization": f"Bearer {oauth}", "Content-Type": "application/json"},
                method="PATCH",
            )
            with urllib.request.urlopen(req, timeout=5.0):
                pass
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            self.last_error = str(exc)
            if self._logger:
                self._logger.warning("Firestore yazma hatasi (%s): %s", doc_path, exc)

    def sync_tunnel_url_async(self, store_id: str, tunnel_url: str, store_name: str = "") -> None:
        """Publish refreshed Cloudflare Tunnel HTTPS URL to Firestore so 4G/5G phones auto-reconnect."""
        if not self.configured or not store_id or not tunnel_url:
            return

        def _worker() -> None:
            oauth = self._get_oauth_token()
            if not oauth:
                return
            fields = {
                "tunnel_url": str(tunnel_url).rstrip("/"),
                "tunnel_updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            if store_name:
                fields["store_name"] = store_name
            self._write_firestore_doc(
                oauth,
                f"stores/{store_id}",
                fields,
                update_mask=tuple(fields.keys()),
            )

        threading.Thread(target=_worker, daemon=True).start()

    def set_member_async(self, store_id: str, firebase_uid: str, device_id: str = "", present: bool = True) -> None:
        """Grant/revoke Firestore read access for a paired phone (`stores/{storeId}/members/{uid}`).

        Firestore rules only let signed-in members read a store's documents, so the HWID alone
        (visible in QR codes / WhatsApp links) is no longer enough to read alerts.
        """
        uid = str(firebase_uid or "").strip()
        if not self.configured or not store_id or not uid or "/" in uid:
            return

        def _worker() -> None:
            oauth = self._get_oauth_token()
            if not oauth:
                return
            doc_path = f"stores/{store_id}/members/{uid}"
            if present:
                self._write_firestore_doc(
                    oauth,
                    doc_path,
                    {"device_id": str(device_id), "added_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                )
                return
            url = f"https://firestore.googleapis.com/v1/projects/{self._project_id}/databases/(default)/documents/{doc_path}"
            try:
                req = urllib.request.Request(url, headers={"Authorization": f"Bearer {oauth}"}, method="DELETE")
                with urllib.request.urlopen(req, timeout=5.0):
                    pass
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                self.last_error = str(exc)
                if self._logger:
                    self._logger.warning("Firestore uye silme hatasi (%s): %s", doc_path, exc)

        threading.Thread(target=_worker, daemon=True).start()

    def status(self) -> Dict[str, Any]:
        return {
            "configured": self.configured,
            "project_id": self._project_id,
            "last_push_utc": self.last_push_utc,
            "last_error": self.last_error,
        }
