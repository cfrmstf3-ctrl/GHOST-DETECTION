"""Parallel DirectShow 0..7 Camera Auto-Discovery & Safe Non-Disruptive Source Prober.

- `discover_local_cameras()`: probes DirectShow indices 0..7 in parallel (<= 1.5s each),
  returning every webcam that delivers a valid frame as "Kamera 1", "Kamera 2", ...
- `probe_source()`: tests a user-pasted camera address (0, rtsp://..., or video file)
  within 3.0s WITHOUT interrupting existing running streams!
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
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


def _probe_dshow_index(idx: int, timeout_sec: float = 1.5) -> bool:
    t0 = time.perf_counter()
    api = getattr(cv2, "CAP_DSHOW", 700)
    cap = None
    try:
        cap = cv2.VideoCapture(idx, api)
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


def discover_local_cameras(max_index: int = 8, timeout_sec: float = 1.5) -> List[Dict[str, str]]:
    """Probe DirectShow indices 0..(max_index-1) in parallel (<= timeout_sec each)."""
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
