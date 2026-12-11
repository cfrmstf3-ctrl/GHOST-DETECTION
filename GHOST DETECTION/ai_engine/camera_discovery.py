"""Cross-platform local-camera discovery and safe non-disruptive source probing.

- `discover_local_cameras()`: probes local indices with the OS capture backends in parallel,
  returning every camera that delivers a valid frame as "Kamera 1", "Kamera 2", ...
- `probe_source()`: tests a user-pasted camera address (0, rtsp://..., or video file)
  within 3.0s WITHOUT interrupting existing running streams!
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
import threading
import time
from typing import Any, Dict, List

import cv2


def _open_ffmpeg_with_timeout(src: str, timeout_sec: float) -> Any:
    ms = max(500, int(timeout_sec * 1000))
    params: List[int] = []
    if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
        params += [int(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC), ms]
    if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
        params += [int(cv2.CAP_PROP_READ_TIMEOUT_MSEC), ms]
    api = getattr(cv2, "CAP_FFMPEG", 1900)
    try:
        if params:
            return cv2.VideoCapture(src, api, params)
    except Exception:
        pass
    return cv2.VideoCapture(src, api)


def local_camera_backends() -> List[int]:
    if sys.platform == "win32":
        names = ("CAP_DSHOW", "CAP_MSMF", "CAP_ANY")
    elif sys.platform == "darwin":
        names = ("CAP_AVFOUNDATION", "CAP_ANY")
    else:
        names = ("CAP_V4L2", "CAP_ANY")
    return list(dict.fromkeys(int(getattr(cv2, name, 0)) for name in names))


_local_camera_backends = local_camera_backends


def _probe_local_index(idx: int, timeout_sec: float = 1.5) -> bool:
    for api in _local_camera_backends():
        deadline = time.perf_counter() + max(0.1, float(timeout_sec))
        cap = None
        try:
            cap = cv2.VideoCapture(idx, api)
            if not cap or not cap.isOpened():
                continue
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while time.perf_counter() < deadline:
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    return True
                time.sleep(0.05)
        except (cv2.error, OSError, ValueError):
            continue
        finally:
            if cap is not None:
                cap.release()
    return False


def discover_local_cameras(max_index: int = 16, timeout_sec: float = 1.5) -> List[Dict[str, str]]:
    """Probe local camera indices across the current OS's capture backends."""
    found_indices: List[int] = []
    index_count = max(0, min(64, int(max_index)))
    if index_count == 0:
        return []
    with ThreadPoolExecutor(max_workers=min(4, index_count)) as ex:
        futs = {ex.submit(_probe_local_index, i, timeout_sec): i for i in range(index_count)}
        for fut in as_completed(futs):
            idx = futs[fut]
            try:
                if fut.result():
                    found_indices.append(idx)
            except Exception:
                pass
    found_indices.sort()
    return [
        {"source": str(idx), "name": f"Kamera {k + 1}"}
        for k, idx in enumerate(found_indices)
    ]


def probe_source(source: str, timeout_sec: float = 3.0) -> Dict[str, Any]:
    """Test a single source (webcam index, rtsp://..., or video file) strictly within `timeout_sec`.

    Never modifies or disturbs active camera streams.
    """
    src = str(source or "").strip()
    if not src:
        return {"ok": False, "error": "Goruntu gelmedi"}

    result: Dict[str, Any] = {"ok": False, "error": "Goruntu gelmedi"}

    def _worker() -> None:
        t0 = time.perf_counter()
        cap = None
        try:
            if src.isdigit():
                idx = int(src)
                for api in local_camera_backends():
                    if (time.perf_counter() - t0) >= timeout_sec:
                        break
                    cap = cv2.VideoCapture(idx, api)
                    if cap and cap.isOpened():
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        ok, frame = cap.read()
                        if ok and frame is not None and frame.size > 0:
                            result.clear()
                            result.update(_encode_probe_ok(frame, src))
                            return
                    if cap is not None:
                        cap.release()
                        cap = None
                return

            cap = _open_ffmpeg_with_timeout(src, timeout_sec)
            if not cap or not cap.isOpened():
                if not src.lower().startswith(("rtsp://", "http://", "https://")):
                    cap = cv2.VideoCapture(src)
            if not cap or not cap.isOpened():
                return
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while (time.perf_counter() - t0) < timeout_sec:
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    result.clear()
                    result.update(_encode_probe_ok(frame, src))
                    return
                time.sleep(0.05)
        except Exception:
            return
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    th.join(timeout=max(0.5, float(timeout_sec)) + 0.25)
    return result


def _encode_probe_ok(frame: Any, source: str) -> Dict[str, Any]:
    h, w = frame.shape[:2]
    if w > 640:
        frame = cv2.resize(frame, (640, max(2, int(h * (640.0 / w)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
    b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""
    return {"ok": True, "source": source, "width": w, "height": h, "preview_jpeg_base64": b64}
