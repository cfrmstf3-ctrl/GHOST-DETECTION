"""Enterprise Multi-Process Sharded Fleet Orchestrator (50-100+ Cameras).

Eliminates Python GIL contention and isolates camera crashes on large supermarkets/chains:
  - Splits 16-100+ RTSP/ONVIF cameras into independent OS worker processes (default 20 cameras/worker).
  - Each shard runs its own server/detector instance with its own port (8081, 8082, ...),
    compressed JPEG ring buffers (~95% RAM savings), PriorityCameraScheduler, and batched inference.
  - Supervises all worker subprocesses with automatic health polling and crash auto-restart.
  - Exposes a unified Coordinator HTTP API (`/api/fleet/shards`, `/health`) and pushes combined
    store-wide telemetry (all 50-100 cameras aggregated) to Ghost Central Hub (`http://93.177.102.28`).

Usage:
  python fleet_worker.py --cameras-file cameras.txt --shard-size 20 --coord-port 8080
  python fleet_worker.py --cameras-file cameras.txt --shard-size 20 --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hub_link
from enterprise_scale import plan_camera_shards
from version import APP_VERSION


def parse_camera_lines(text: str) -> List[Tuple[str, str]]:
    """Parse `Name | rtsp://...` or bare `rtsp://...` lines into (source, name) pairs."""
    out: List[Tuple[str, str]] = []
    seen: set[str] = set()
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "|" in line:
            name, src = line.split("|", 1)
            name = name.strip() or f"Kamera {len(out) + 1}"
            src = src.strip().strip('"').strip("'")
        else:
            src = line.strip('"').strip("'")
            name = f"Kamera {len(out) + 1}"
        if not src:
            continue
        key = src.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append((src, name))
    return out


@dataclass
class _ManagedShard:
    shard_index: int
    port: int
    cameras: List[Tuple[str, str]]
    est_ram_mb: float
    proc: Optional[subprocess.Popen] = None
    restarts: int = 0
    started_ts: float = 0.0
    last_health: Dict[str, Any] = field(default_factory=dict)
    healthy: bool = False


class FleetWorkerOrchestrator:
    """Supervises N independent Ghost Detection worker shards and aggregates fleet telemetry."""

    def __init__(
        self,
        cameras: Sequence[Tuple[str, str]],
        *,
        shard_size: int = 20,
        base_port: int = 8081,
        coord_port: int = 8080,
        store_name: str = "Kurumsal Magaza",
        hub_url: str = "",
        python_exe: str = "",
        server_script: Optional[Path] = None,
        data_root: Optional[Path] = None,
    ) -> None:
        self.plan = plan_camera_shards(cameras, shard_size=shard_size, base_port=base_port, compressed_ring_buffer=True)
        self.coord_port = int(coord_port)
        self.store_name = str(store_name or "Kurumsal Magaza")
        self.hub_url = (hub_url or os.environ.get("GHOST_HUB_HEARTBEAT_URL") or "http://93.177.102.28/api/heartbeat").strip()
        self.python_exe = python_exe or sys.executable
        self.server_script = Path(server_script) if server_script else (Path(__file__).resolve().parent / "server.py")
        self.data_root = Path(data_root) if data_root else (Path(__file__).resolve().parent / "_fleet_shards")
        self.shards: List[_ManagedShard] = [
            _ManagedShard(
                shard_index=int(s["shard_index"]),
                port=int(s["port"]),
                cameras=list(s["cameras"]),
                est_ram_mb=float(s["est_ram_mb"]),
            )
            for s in self.plan["shards"]
        ]
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._http: Optional[ThreadingHTTPServer] = None

    def build_shard_env(self, shard: _ManagedShard) -> Dict[str, str]:
        env = dict(os.environ)
        shard_dir = self.data_root / f"shard_{shard.shard_index:02d}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        primary_src, primary_name = shard.cameras[0]
        extra_lines = "\n".join(f"{nm} | {src}" for src, nm in shard.cameras[1:])
        env["GHOST_DATA_DIR"] = str(shard_dir)
        env["GHOST_PORT"] = str(shard.port)
        env["GHOST_SHARD_INDEX"] = str(shard.shard_index)
        env["GHOST_SHARD_SOURCE"] = primary_src
        env["GHOST_SHARD_CAMERA_NAME"] = primary_name
        env["GHOST_SHARD_EXTRA_CAMERAS"] = extra_lines
        env["GHOST_SHARD_MAX_CAMERAS"] = str(len(shard.cameras))
        # Individual shards skip duplicate hub heartbeats; coordinator sends aggregated fleet heartbeat
        env["GHOST_HUB_HEARTBEAT_URL"] = ""
        return env

    def _spawn_shard(self, shard: _ManagedShard) -> None:
        env = self.build_shard_env(shard)
        cmd = [self.python_exe, str(self.server_script), "--port", str(shard.port), "--no-browser"]
        shard.proc = subprocess.Popen(cmd, env=env, cwd=str(self.server_script.parent))
        shard.started_ts = time.time()

    def _poll_shard_health(self, shard: _ManagedShard) -> None:
        if shard.proc is None or shard.proc.poll() is not None:
            shard.healthy = False
            return
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{shard.port}/api/stats", method="GET")
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", "ignore"))
                    shard.last_health = data if isinstance(data, dict) else {}
                    shard.healthy = True
                    return
        except Exception:
            pass
        shard.healthy = False

    def aggregate_status(self) -> Dict[str, Any]:
        with self._lock:
            cams_total = sum(len(s.cameras) for s in self.shards)
            cams_online = 0
            fps_sum = 0.0
            alerts_sum = 0
            visitors_sum = 0
            shards_out: List[Dict[str, Any]] = []
            for s in self.shards:
                h = s.last_health or {}
                c_stat = h.get("camera_statuses") or []
                on_c = sum(1 for c in c_stat if c.get("connected"))
                cams_online += on_c
                fps_sum += float(h.get("analyze_fps") or 0.0)
                alerts_sum += int(h.get("total_alerts") or 0)
                visitors_sum += int(h.get("visitors_today") or 0)
                shards_out.append({
                    "shard_index": s.shard_index,
                    "port": s.port,
                    "pid": s.proc.pid if (s.proc and s.proc.poll() is None) else None,
                    "healthy": s.healthy,
                    "restarts": s.restarts,
                    "cameras_total": len(s.cameras),
                    "cameras_online": on_c,
                    "analyze_fps": round(float(h.get("analyze_fps") or 0.0), 1),
                    "est_ram_mb": s.est_ram_mb,
                })
        return {
            "ok": True,
            "version": APP_VERSION,
            "store_name": self.store_name,
            "worker_count": len(self.shards),
            "workers_healthy": sum(1 for s in shards_out if s["healthy"]),
            "cameras_total": cams_total,
            "cameras_online": cams_online,
            "total_analyze_fps": round(fps_sum, 1),
            "alerts_today": alerts_sum,
            "visitors_today": visitors_sum,
            "hardware_tier": self.plan["hardware_tier"],
            "est_total_ram_gb": self.plan["est_total_ram_gb"],
            "shards": shards_out,
        }

    def _send_fleet_heartbeat(self) -> None:
        if not self.hub_url.startswith(("http://", "https://")):
            return
        agg = self.aggregate_status()
        hwid = os.environ.get("GHOST_FLEET_ID", "").strip()
        if not hwid:
            try:
                from system_setup import get_hardware_id
                hwid = f"{get_hardware_id()}-FLEET"
            except Exception:
                hwid = "ENTERPRISE-FLEET-01"
        disk_gb = round(shutil.disk_usage(str(self.data_root)).free / (1024 ** 3), 1)
        payload = {
            "hwid": hwid,
            "store_name": f"{self.store_name} ({agg['cameras_total']} Kam / {agg['worker_count']} Worker)",
            "tier": "ENT",
            "version": APP_VERSION,
            "cameras_total": agg["cameras_total"],
            "cameras_online": agg["cameras_online"],
            "analyze_fps": agg["total_analyze_fps"],
            "disk_free_gb": disk_gb,
            "alerts_today": agg["alerts_today"],
            "visitors_today": agg["visitors_today"],
        }
        try:
            req = urllib.request.Request(
                self.hub_url,
                data=json.dumps({"store_id": hwid, "payload": payload}).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": f"GhostDetection-Fleet/{APP_VERSION}"},
                method="POST",
            )
            with hub_link.urlopen(req, timeout=5.0):
                pass
        except Exception:
            pass

    def _supervisor_loop(self) -> None:
        last_hb = 0.0
        while not self._stop.is_set():
            now = time.time()
            for s in self.shards:
                if self._stop.is_set():
                    break
                if s.proc is None or s.proc.poll() is not None:
                    if s.proc is not None:
                        s.restarts += 1
                    self._spawn_shard(s)
                else:
                    self._poll_shard_health(s)
            if now - last_hb >= 60.0:
                last_hb = now
                self._send_fleet_heartbeat()
            self._stop.wait(5.0)

    def _start_coord_http(self) -> None:
        orch = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path.rstrip("/") in ("", "/health", "/api/fleet/shards"):
                    body = json.dumps(orch.aggregate_status(), ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        self._http = ThreadingHTTPServer(("0.0.0.0", self.coord_port), _Handler)
        threading.Thread(target=self._http.serve_forever, name="fleet-coord-http", daemon=True).start()

    def start(self) -> None:
        if not self.shards:
            raise ValueError("Hic kamera tanimli degil.")
        self.data_root.mkdir(parents=True, exist_ok=True)
        self._start_coord_http()
        for s in self.shards:
            self._spawn_shard(s)
        threading.Thread(target=self._supervisor_loop, name="fleet-supervisor", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        if self._http is not None:
            try:
                self._http.shutdown()
                self._http.server_close()
            except Exception:
                pass
        for s in self.shards:
            if s.proc is not None and s.proc.poll() is None:
                try:
                    s.proc.terminate()
                except Exception:
                    pass
        deadline = time.time() + 5.0
        for s in self.shards:
            if s.proc is not None and s.proc.poll() is None:
                rem = max(0.1, deadline - time.time())
                try:
                    s.proc.wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    s.proc.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description="Ghost Detection Pro Enterprise Multi-Process Sharded Fleet Launcher (50-100+ Cameras)")
    ap.add_argument("--cameras-file", required=True, help="Her satirda 'Kamera Adi | rtsp://...' iceren metin dosyasi")
    ap.add_argument("--shard-size", type=int, default=20, help="Worker basina maks. kamera sayisi (varsayilan: 20)")
    ap.add_argument("--base-port", type=int, default=8081, help="Ilk worker yerel portu (varsayilan: 8081)")
    ap.add_argument("--coord-port", type=int, default=8080, help="Birlesik filo koordinasyon portu (varsayilan: 8080)")
    ap.add_argument("--store-name", default="Kurumsal Magaza", help="Magaza / sube adi")
    ap.add_argument("--dry-run", action="store_true", help="Worker baslatmadan sadece sharding ve RAM planini yazdir")
    args = ap.parse_args()

    cam_text = Path(args.cameras_file).read_text(encoding="utf-8", errors="ignore")
    cams = parse_camera_lines(cam_text)
    if args.dry_run:
        plan = plan_camera_shards(cams, shard_size=args.shard_size, base_port=args.base_port)
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return

    orch = FleetWorkerOrchestrator(
        cams,
        shard_size=args.shard_size,
        base_port=args.base_port,
        coord_port=args.coord_port,
        store_name=args.store_name,
    )
    print(
        f"Ghost Fleet Orchestrator: {len(cams)} kamera -> {len(orch.shards)} bagimsiz Worker "
        f"(tahmini RAM: {orch.plan['est_total_ram_gb']} GB, koordinasyon: http://127.0.0.1:{args.coord_port})",
        flush=True,
    )
    orch.start()

    def _sig(_signum: int, _frame: Any) -> None:
        orch.stop()

    signal.signal(signal.SIGINT, _sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _sig)
    try:
        while not orch._stop.is_set():
            time.sleep(0.5)
    finally:
        orch.stop()


if __name__ == "__main__":
    main()
