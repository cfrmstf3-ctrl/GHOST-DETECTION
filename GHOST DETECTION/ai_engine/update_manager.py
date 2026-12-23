"""Versioned Release, Model & Config Schema Update Manager with Atomic Rollback.

Coordinates:
  - Application version, model weight checksums, and config schema compatibility together.
  - Pre-update versioned snapshot creation (`%ProgramData%\\Ghost Detection\\updates\\snapshots\\`).
  - Staged update download + SHA-256 verification + post-update smoke verification.
  - Automatic rollback to the last known working snapshot if ANY step fails, plus manual 1-click rollback!
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import threading
import uuid
from typing import Any, Callable, Dict, List, Optional
import urllib.error
import urllib.request

from app_storage import ConfigStore, ensure_data_dirs
import vendor_signing
from version import APP_VERSION, CONFIG_SCHEMA_VERSION, MODEL_MANIFEST_VERSION

MANAGED_MODEL_FILES = (
    "fusion_weights.json",
    "multimodal_head_meta.json",
    "skeleton_stgcn_action.onnx",
    "temporal_action_model_int8.onnx",
    "temporal_action_model_v3_int8.onnx",
    "multimodal_ensemble.joblib",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class UpdateRollbackManager:
    """Manages versioned snapshots, coordinated model+config updates, and automatic/manual rollback."""

    def __init__(
        self,
        models_dir: Path,
        data_root: Optional[Path] = None,
        on_reload: Optional[Callable[[], None]] = None,
        logger: Any = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.dirs = ensure_data_dirs(data_root)
        self.updates_dir = self.dirs["root"] / "updates"
        self.snapshots_dir = self.updates_dir / "snapshots"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.updates_dir / "update_state.json"
        self._on_reload = on_reload
        self._logger = logger
        self._lock = threading.RLock()
        self._state = self._load_state()

    def _load_state(self) -> Dict[str, Any]:
        default = {
            "current_version": APP_VERSION,
            "config_schema_version": CONFIG_SCHEMA_VERSION,
            "model_manifest_version": MODEL_MANIFEST_VERSION,
            "last_snapshot_id": "",
            "last_update_utc": "",
            "last_status": "Güncel",
            "history": [],
        }
        if not self.state_path.is_file():
            return default
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                default.update(raw)
        except (OSError, json.JSONDecodeError):
            pass
        default["current_version"] = APP_VERSION
        default["config_schema_version"] = CONFIG_SCHEMA_VERSION
        return default

    def _save_state(self) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def create_snapshot(self, label: str = "manual") -> Dict[str, Any]:
        """Snapshot current model weights + config + version metadata for guaranteed rollback."""
        with self._lock:
            now_utc = datetime.now(timezone.utc)
            snap_id = f"snap_{now_utc.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}_{label[:12]}"
            sdir = self.snapshots_dir / snap_id
            (sdir / "models").mkdir(parents=True, exist_ok=True)
            (sdir / "config").mkdir(parents=True, exist_ok=True)

            files_meta: Dict[str, str] = {}
            for fn in MANAGED_MODEL_FILES:
                src = self.models_dir / fn
                if src.is_file():
                    dst = sdir / "models" / fn
                    shutil.copy2(src, dst)
                    files_meta[f"models/{fn}"] = _sha256_file(dst)

            cfg_store = ConfigStore(data_root=self.dirs["root"])
            cfg_obj = cfg_store.load()
            cfg_dst = sdir / "config" / "settings_portable.json"
            cfg_dst.write_text(json.dumps(cfg_obj, ensure_ascii=False, indent=2), encoding="utf-8")
            files_meta["config/settings_portable.json"] = _sha256_file(cfg_dst)

            meta = {
                "snapshot_id": snap_id,
                "label": label,
                "created_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "created_ts": now_utc.timestamp(),
                "app_version": APP_VERSION,
                "config_schema_version": CONFIG_SCHEMA_VERSION,
                "model_manifest_version": self._state.get("model_manifest_version", MODEL_MANIFEST_VERSION),
                "files": files_meta,
            }
            (sdir / "snapshot.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            self._state["last_snapshot_id"] = snap_id
            self._save_state()
            self._prune_old_snapshots(keep=8)
            return meta

    def _prune_old_snapshots(self, keep: int = 8) -> None:
        snaps = sorted(
            [p for p in self.snapshots_dir.iterdir() if p.is_dir() and (p / "snapshot.json").is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in snaps[keep:]:
            shutil.rmtree(old, ignore_errors=True)

    def list_snapshots(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for sdir in self.snapshots_dir.iterdir():
            meta_f = sdir / "snapshot.json"
            if meta_f.is_file():
                try:
                    out.append(json.loads(meta_f.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    continue
        out.sort(key=lambda m: float(m.get("created_ts", 0.0)), reverse=True)
        return out

    def apply_manifest(
        self,
        manifest: Dict[str, Any],
        fetch_bytes: Optional[Callable[[str], bytes]] = None,
        verify_after: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Apply a coordinated version/model/config manifest with automatic rollback on any error.

        The manifest must carry a vendor Ed25519 `signature`; the per-file SHA-256 values are only
        trustworthy because the manifest that lists them is signed.
        """
        if not vendor_signing.verify_manifest(manifest):
            return {"ok": False, "rolled_back": False, "error": "Güncelleme paketi satıcı imzası doğrulanamadı; uygulanmadı."}
        with self._lock:
            target_schema = int(manifest.get("config_schema_version", CONFIG_SCHEMA_VERSION))
            if target_schema > CONFIG_SCHEMA_VERSION + 1:
                return {
                    "ok": False,
                    "rolled_back": False,
                    "error": f"Uyumsuz ayar şema sürümü ({target_schema} > {CONFIG_SCHEMA_VERSION + 1}). Önce uygulama sürümünü güncelleyin.",
                }

            pre_snap = self.create_snapshot(label="pre_update")
            snap_id = pre_snap["snapshot_id"]
            staging = self.updates_dir / f"stage_{snap_id}"
            staging.mkdir(parents=True, exist_ok=True)
            updated_files: List[str] = []

            def _default_fetch(url: str) -> bytes:
                if url.startswith("file://"):
                    return Path(url[7:]).read_bytes()
                p_local = Path(url)
                if p_local.is_file():
                    return p_local.read_bytes()
                if not url.startswith("https://"):
                    raise ValueError(f"Güncelleme dosyası yalnızca HTTPS ile indirilebilir: {url[:60]}")
                with urllib.request.urlopen(url, timeout=30.0) as resp:
                    return resp.read()

            fetcher = fetch_bytes or _default_fetch

            try:
                # 1) Stage & verify SHA-256 of EVERY target file BEFORE touching live files
                staged_targets: List[tuple[Path, Path]] = []
                for item in manifest.get("models", []):
                    fname = Path(str(item.get("filename", ""))).name
                    url = str(item.get("url", "")).strip()
                    want_sha = str(item.get("sha256", "")).strip().lower()
                    if fname not in MANAGED_MODEL_FILES:
                        raise ValueError(f"İzin verilmeyen güncelleme hedefi: {fname}")
                    if len(want_sha) != 64:
                        raise ValueError(f"Eksik/geçersiz SHA-256 özeti: {fname}")
                    raw = fetcher(url)
                    got_sha = hashlib.sha256(raw).hexdigest().lower()
                    if got_sha != want_sha:
                        raise ValueError(f"SHA-256 uyuşmazlığı ({fname}): beklenen={want_sha[:12]} gelen={got_sha[:12]}")
                    st_path = staging / fname
                    st_path.write_bytes(raw)
                    staged_targets.append((st_path, self.models_dir / fname))

                # 2) Atomically replace staged model files
                for st_path, dst_path in staged_targets:
                    shutil.copy2(st_path, dst_path)
                    updated_files.append(dst_path.name)

                # 3) Apply optional config schema migrations / defaults
                cfg_patch = manifest.get("config_patch")
                if isinstance(cfg_patch, dict) and cfg_patch:
                    ConfigStore(data_root=self.dirs["root"]).merge_partial(cfg_patch)

                # 4) Hot-reload & post-update smoke verification
                if self._on_reload is not None:
                    self._on_reload()
                if verify_after is not None and not verify_after():
                    raise RuntimeError("Güncelleme sonrası doğrulama testi başarısız oldu.")

                now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                self._state["model_manifest_version"] = str(manifest.get("model_manifest_version", MODEL_MANIFEST_VERSION))
                self._state["last_update_utc"] = now_utc
                self._state["last_status"] = f"Güncellendi ({len(updated_files)} dosya)"
                self._state["history"] = (
                    [{"utc": now_utc, "action": "update", "ok": True, "snapshot_id": snap_id, "files": updated_files}]
                    + list(self._state.get("history", []))
                )[:20]
                self._save_state()
                return {
                    "ok": True,
                    "rolled_back": False,
                    "snapshot_id": snap_id,
                    "updated_files": updated_files,
                    "model_manifest_version": self._state["model_manifest_version"],
                }
            except (OSError, ValueError, RuntimeError, urllib.error.URLError, json.JSONDecodeError) as exc:
                if self._logger is not None:
                    self._logger.error("Guncelleme basarisiz, geri aliniyor (%s): %s", snap_id, exc)
                rb = self.rollback(snap_id)
                now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                self._state["last_update_utc"] = now_utc
                self._state["last_status"] = f"Başarısız — önceki sürüme geri alındı ({exc})"
                self._state["history"] = (
                    [{"utc": now_utc, "action": "update_failed_rollback", "ok": False, "snapshot_id": snap_id, "error": str(exc)}]
                    + list(self._state.get("history", []))
                )[:20]
                self._save_state()
                return {
                    "ok": False,
                    "rolled_back": bool(rb.get("ok")),
                    "snapshot_id": snap_id,
                    "error": str(exc),
                }
            finally:
                shutil.rmtree(staging, ignore_errors=True)

    def rollback(self, snapshot_id: Optional[str] = None) -> Dict[str, Any]:
        """Restore models and settings from a recorded working snapshot."""
        with self._lock:
            sid = (snapshot_id or "").strip() or str(self._state.get("last_snapshot_id", ""))
            if not sid:
                snaps = self.list_snapshots()
                if not snaps:
                    return {"ok": False, "error": "Geri alınacak kayıtlı sürüm anlık görüntüsü yok."}
                sid = snaps[0]["snapshot_id"]
            sdir = self.snapshots_dir / sid
            meta_f = sdir / "snapshot.json"
            if not meta_f.is_file():
                return {"ok": False, "error": f"Anlık görüntü bulunamadı: {sid}"}
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
            restored: List[str] = []

            for fn in MANAGED_MODEL_FILES:
                src = sdir / "models" / fn
                if src.is_file():
                    shutil.copy2(src, self.models_dir / fn)
                    restored.append(fn)

            cfg_src = sdir / "config" / "settings_portable.json"
            if cfg_src.is_file():
                cfg_data = json.loads(cfg_src.read_text(encoding="utf-8"))
                if isinstance(cfg_data, dict):
                    ConfigStore(data_root=self.dirs["root"]).save(cfg_data)
                    restored.append("settings.json")

            if self._on_reload is not None:
                try:
                    self._on_reload()
                except (OSError, RuntimeError, ValueError) as exc:
                    if self._logger is not None:
                        self._logger.warning("Rollback sonrasi model yeniden yukleme uyarisi: %s", exc)

            now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            self._state["model_manifest_version"] = str(meta.get("model_manifest_version", MODEL_MANIFEST_VERSION))
            self._state["last_update_utc"] = now_utc
            self._state["last_status"] = f"Geri alındı ({sid})"
            self._state["history"] = (
                [{"utc": now_utc, "action": "rollback", "ok": True, "snapshot_id": sid, "files": restored}]
                + list(self._state.get("history", []))
            )[:20]
            self._save_state()
            return {"ok": True, "snapshot_id": sid, "restored_files": restored, "meta": meta}

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                **self._state,
                "snapshots": self.list_snapshots(),
            }
