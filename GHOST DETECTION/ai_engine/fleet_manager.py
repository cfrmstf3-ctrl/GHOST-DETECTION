"""Multi-Store Central Fleet Management (Metadata & Config Only — ZERO Video Transport).

Supports managing multiple Ghost Detection Pro store installations from one screen:
  - Registers stores and ingests lightweight heartbeat status (version, model version,
    online cameras, FPS, CPU/RAM/disk, daily alert counts).
  - Never transports live video streams or raw CCTV footage to the central hub, and what leaves a store
    (second check, copies of videos) is not in ALLOWED_STORE_CONFIG_KEYS: only the store itself decides that.
  - Lets an administrator set store-specific configuration overrides (sensitivity tier,
    performance profile, retention hours, cooldown) with traceable revision numbers
    that remote stores fetch on heartbeat.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Dict, List, Optional

from version import APP_VERSION, MODEL_MANIFEST_VERSION

ALLOWED_STORE_CONFIG_KEYS = (
    "store_name",
    "sector",
    "sensitivity_tier",
    "performance_profile",
    "retention_hours",
    "cooldown_seconds",
    "fall_detection_enabled",
    "focus_zoom_enabled",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class MultiStoreFleetManager:
    """Lightweight central registry for multi-store visibility & per-store config management."""

    def __init__(self, config_dir: Path, logger: Any = None) -> None:
        self.path = Path(config_dir) / "fleet_stores.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._logger = logger
        self._lock = threading.RLock()
        self._stores: Dict[str, Dict[str, Any]] = self._load()

    def _load(self) -> Dict[str, Dict[str, Any]]:
        if not self.path.is_file():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return dict(raw.get("stores", {})) if isinstance(raw, dict) else {}
        except (OSError, json.JSONDecodeError) as exc:
            if self._logger is not None:
                self._logger.warning("fleet_stores.json okunamadi: %s", exc)
            return {}

    def _save(self) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"stores": self._stores}, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def ingest_heartbeat(
        self, store_id: str, payload: Dict[str, Any], is_local: bool = False, fleet_token: str = ""
    ) -> Dict[str, Any]:
        """Record text-only store telemetry and return any pending store-specific desired config.

        Remote stores must be registered by an admin first and present that store's
        `fleet_token`; unknown IDs or wrong tokens are rejected (no auto-registration).
        """
        sid = str(store_id or payload.get("hwid") or "").strip()
        if not sid:
            return {"ok": False, "error": "store_id gerekli"}
        now_ts = time.time()
        with self._lock:
            if not is_local:
                entry = self._stores.get(sid)
                expected = str((entry or {}).get("fleet_token") or "")
                if entry is None or entry.get("is_local") or not expected or not secrets.compare_digest(
                    str(fleet_token or ""), expected
                ):
                    return {"ok": False, "error": "Yetkisiz mağaza heartbeat'i", "unauthorized": True}
            cur = self._stores.get(sid, {
                "store_id": sid,
                "store_name": str(payload.get("store_name") or "Mağaza"),
                "location": "",
                "is_local": is_local,
                "desired_config": {},
                "desired_config_rev": 0,
                "applied_config_rev": 0,
            })
            cur["store_name"] = str(payload.get("store_name") or cur.get("store_name") or "Mağaza")
            if payload.get("location"):
                cur["location"] = str(payload["location"])[:80]
            if is_local:
                cur["is_local"] = True
            cur["version"] = str(payload.get("version") or APP_VERSION)
            cur["model_manifest_version"] = str(payload.get("model_manifest_version") or MODEL_MANIFEST_VERSION)
            cur["profile"] = str(payload.get("profile") or "balanced")
            cur["cameras_online"] = int(payload.get("cameras_online") or 0)
            cur["cameras_total"] = int(payload.get("cameras_total") or 0)
            cur["analyze_fps"] = float(payload.get("analyze_fps") or 0.0)
            cur["cpu_pct"] = float(payload.get("cpu_pct") or 0.0)
            cur["ram_pct"] = float(payload.get("ram_pct") or 0.0)
            cur["disk_free_gb"] = float(payload.get("disk_free_gb") or 0.0)
            cur["license_status"] = str(payload.get("license_status") or "trial")
            cur["tunnel_url"] = str(payload.get("tunnel_url") or cur.get("tunnel_url") or "")
            cur["alerts_today"] = int(payload.get("alerts_today") or 0)
            cur["false_alarms_today"] = int(payload.get("false_alarms_today") or 0)
            cur["last_seen_ts"] = now_ts
            cur["last_seen_utc"] = str(payload.get("utc") or _utc_now())
            if "applied_config_rev" in payload:
                cur["applied_config_rev"] = int(payload["applied_config_rev"])
            self._stores[sid] = cur
            self._save()
            pending = cur["desired_config_rev"] > cur.get("applied_config_rev", 0)
            return {
                "ok": True,
                "store_id": sid,
                "has_config_update": pending,
                "desired_config_rev": cur["desired_config_rev"],
                "desired_config": dict(cur["desired_config"]) if pending else {},
            }

    def register_store(
        self,
        store_id: str,
        store_name: str,
        location: str = "",
        initial_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        sid = str(store_id or "").strip().upper()
        if not sid:
            return {"ok": False, "error": "Mağaza Kimliği (HWID / Store ID) gereklidir."}
        with self._lock:
            entry = self._stores.get(sid, {
                "store_id": sid,
                "is_local": False,
                "version": "bekleniyor",
                "model_manifest_version": "-",
                "cameras_online": 0,
                "cameras_total": 0,
                "analyze_fps": 0.0,
                "cpu_pct": 0.0,
                "ram_pct": 0.0,
                "disk_free_gb": 0.0,
                "license_status": "unknown",
                "last_seen_ts": 0.0,
                "last_seen_utc": "",
                "desired_config": {},
                "desired_config_rev": 0,
                "applied_config_rev": 0,
            })
            entry["store_name"] = (store_name or sid).strip()[:80]
            entry["location"] = (location or "").strip()[:80]
            if not entry.get("fleet_token"):
                entry["fleet_token"] = secrets.token_urlsafe(24)
            if initial_config:
                clean = {k: v for k, v in initial_config.items() if k in ALLOWED_STORE_CONFIG_KEYS}
                if clean:
                    entry["desired_config"] = {**entry.get("desired_config", {}), **clean}
                    entry["desired_config_rev"] = int(entry.get("desired_config_rev", 0)) + 1
            self._stores[sid] = entry
            self._save()
            return {"ok": True, "store": dict(entry)}

    def push_store_config(self, store_id: str, patch: Dict[str, Any]) -> Dict[str, Any]:
        sid = str(store_id or "").strip()
        clean = {k: v for k, v in (patch or {}).items() if k in ALLOWED_STORE_CONFIG_KEYS and v is not None}
        if not clean:
            return {"ok": False, "error": "Geçerli bir ayar alanı seçilmedi."}
        with self._lock:
            st = self._stores.get(sid)
            if st is None:
                return {"ok": False, "error": f"Mağaza bulunamadı: {sid}"}
            st["desired_config"] = {**st.get("desired_config", {}), **clean}
            st["desired_config_rev"] = int(st.get("desired_config_rev", 0)) + 1
            st["desired_updated_utc"] = _utc_now()
            self._save()
            return {
                "ok": True,
                "store_id": sid,
                "desired_config_rev": st["desired_config_rev"],
                "desired_config": dict(st["desired_config"]),
            }

    def remove_store(self, store_id: str) -> bool:
        with self._lock:
            st = self._stores.get(store_id)
            if st is None or st.get("is_local"):
                return False
            self._stores.pop(store_id, None)
            self._save()
            return True

    def list_stores(self) -> List[Dict[str, Any]]:
        now = time.time()
        with self._lock:
            out: List[Dict[str, Any]] = []
            for st in self._stores.values():
                item = dict(st)
                age = now - float(item.get("last_seen_ts", 0.0)) if item.get("last_seen_ts") else 1e9
                if age <= 420.0:
                    cams_tot = int(item.get("cameras_total", 0))
                    cams_on = int(item.get("cameras_online", 0))
                    item["status"] = "degraded" if (cams_tot > 0 and cams_on < cams_tot) else "online"
                elif item.get("last_seen_ts"):
                    item["status"] = "offline"
                else:
                    item["status"] = "pending"
                item["video_transport"] = "local_only"
                item["has_fleet_token"] = bool(item.pop("fleet_token", ""))
                item["version_up_to_date"] = item.get("version") == APP_VERSION
                out.append(item)
            out.sort(key=lambda x: (not bool(x.get("is_local")), x.get("store_name", "")))
            return out
