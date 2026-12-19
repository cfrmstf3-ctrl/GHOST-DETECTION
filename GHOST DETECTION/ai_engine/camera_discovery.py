"""Camera auto-discovery and safe source probing.

- `discover_local_cameras()`: finds connected USB/webcam devices (Windows DirectShow/MSMF, Linux V4L2)
  in parallel with strict timeouts.
- `probe_source()`: tests a user-pasted camera address (index, /dev/videoX, rtsp://..., or video file)
  without interrupting existing running streams.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import sys
import threading
import time
from typing import Any, Dict, List

import cv2


def local_camera_backends() -> List[int]:
    """Return platform-appropriate OpenCV VideoCapture backends for local USB cameras."""
    any_api = int(getattr(cv2, "CAP_ANY", 0))
    if os.name == "nt":
        return [int(getattr(cv2, "CAP_DSHOW", 700)), int(getattr(cv2, "CAP_MSMF", 1400)), any_api]
    if sys.platform == "darwin":
        return [int(getattr(cv2, "CAP_AVFOUNDATION", 1200)), any_api]
    return [int(getattr(cv2, "CAP_V4L2", 200)), any_api]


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


def _probe_dshow_index(idx: int, timeout_sec: float = 1.5) -> bool:
    t0 = time.perf_counter()
    apis = [getattr(cv2, "CAP_DSHOW", 700), getattr(cv2, "CAP_MSMF", 1400), getattr(cv2, "CAP_ANY", 0)]
    for api in apis:
        cap = None
        try:
            cap = cv2.VideoCapture(idx, api)
            if not cap or not cap.isOpened():
                continue
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while (time.perf_counter() - t0) < timeout_sec:
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    return True
                time.sleep(0.05)
        except Exception:
            pass
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    return False


def _probe_linux_video_device(path: str, timeout_sec: float = 1.2) -> bool:
    t0 = time.perf_counter()
    cap = None
    try:
        cap = cv2.VideoCapture(path)
        if not cap or not cap.isOpened():
            return False
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        while (time.perf_counter() - t0) < timeout_sec:
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return True
            time.sleep(0.05)
        return False
    except Exception:
        return False
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def discover_local_cameras(max_index: int = 10, timeout_sec: float = 1.2) -> List[Dict[str, str]]:
    """Probe local camera devices in parallel (USB/webcam)."""
    import glob
    import os as _os

    found: List[Dict[str, str]] = []
    seen: set[str] = set()

    # Linux V4L2 devices
    devs = sorted(glob.glob("/dev/video*"))
    if devs:
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(devs)))) as ex:
            futs = {ex.submit(_probe_linux_video_device, d, timeout_sec): d for d in devs}
            for fut in as_completed(futs):
                d = futs[fut]
                try:
                    if fut.result():
                        found.append({"source": d, "name": f"USB Kamera ({_os.path.basename(d)})"})
                        seen.add(d)
                except Exception:
                    pass

    # Windows/macOS numeric indices
    found_indices: List[int] = []
    with ThreadPoolExecutor(max_workers=min(8, max(1, max_index))) as ex:
        futs = {ex.submit(_probe_dshow_index, i, timeout_sec): i for i in range(max_index)}
        for fut in as_completed(futs):
            idx = futs[fut]
            try:
                if fut.result():
                    found_indices.append(idx)
            except Exception:
                pass
    found_indices.sort()
    for k, idx in enumerate(found_indices):
        src = str(idx)
        if src in seen:
            continue
        found.append({"source": src, "name": f"Kamera {len(found) + 1}"})
        seen.add(src)

    # Stable names
    for i, cam in enumerate(found, start=1):
        if not cam.get("name"):
            cam["name"] = f"Kamera {i}"
    return found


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
                for api in (getattr(cv2, "CAP_DSHOW", 700), getattr(cv2, "CAP_MSMF", 1400), getattr(cv2, "CAP_ANY", 0)):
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
