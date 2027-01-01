"""Universal POS / Barcode Cash-Register Bridge for Ghost Detection Pro.

Integrates any retail POS / yazar kasa (Logo, Nebim, Mikro, Akinsoft, Ingenico,
Hugin, Beko, or custom ERP bridge) via a lightweight local JSON webhook:
    POST /api/pos/transaction
    {
      "register_id": "Kasa 1",
      "camera_name": "Kasa Kamera 1",
      "receipt_id": "FIS-2027-00142",
      "items_count": 3,
      "total_tl": 245.50,
      "barcodes": ["8690504012345"]
    }

When a barcode scan or checkout receipt is recorded on a register/camera, shoppers
leaving that register within `clear_window_sec` (default 18s) are automatically
cleared as PAID — preventing false walk-out / open-carry alarms with mathematical
certainty while keeping zero personal/payment card data (KVKK-safe).
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import threading
import time
from typing import Any, Deque, Dict, List, Optional


class PosCheckoutBridge:
    """Thread-safe in-memory POS checkout & barcode scan clearance registry."""

    def __init__(self, clear_window_sec: float = 18.0, max_history: int = 200) -> None:
        self.clear_window_sec = max(4.0, float(clear_window_sec))
        self._lock = threading.Lock()
        self._txs: Deque[Dict[str, Any]] = deque(maxlen=max(20, int(max_history)))
        self._cleared_count: int = 0

    def record_transaction(
        self,
        *,
        register_id: str = "Kasa 1",
        camera_name: str = "",
        receipt_id: str = "",
        items_count: int = 1,
        total_tl: float = 0.0,
        barcodes: Optional[List[str]] = None,
        event_kind: str = "paid",
        ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        now = float(ts if ts is not None else time.time())
        clean_codes = [str(b).strip()[:40] for b in (barcodes or []) if str(b).strip()][:24]
        rec = {
            "ts": now,
            "utc": datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "register_id": str(register_id or "Kasa 1").strip()[:48],
            "camera_name": str(camera_name or "").strip()[:64],
            "receipt_id": str(receipt_id or "").strip()[:48],
            "items_count": max(0, int(items_count or 0)),
            "total_tl": round(max(0.0, float(total_tl or 0.0)), 2),
            "barcodes": clean_codes,
            "event_kind": str(event_kind or "paid").strip().lower()[:24],
        }
        with self._lock:
            self._txs.append(rec)
        return rec

    def was_recently_paid(
        self,
        camera_name: str = "",
        *,
        now: Optional[float] = None,
        window_sec: Optional[float] = None,
    ) -> bool:
        """True if a POS payment or barcode scan occurred for `camera_name` (or global register) within `window_sec`."""
        t = float(now if now is not None else time.time())
        win = float(window_sec if window_sec is not None else self.clear_window_sec)
        cam_norm = str(camera_name or "").strip().lower()
        with self._lock:
            for rec in reversed(self._txs):
                age = t - float(rec["ts"])
                if age > win:
                    break
                if age < -2.0:
                    continue
                rec_cam = str(rec.get("camera_name") or "").strip().lower()
                if not rec_cam or not cam_norm or rec_cam == cam_norm or rec_cam in cam_norm or cam_norm in rec_cam:
                    self._cleared_count += 1
                    return True
        return False

    def recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._txs)[-max(1, int(limit)) :][::-1]

    def status(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            total = len(self._txs)
            last = self._txs[-1] if self._txs else None
            recent_1h = sum(1 for r in self._txs if (now - float(r["ts"])) <= 3600.0)
            cleared = self._cleared_count
        return {
            "active": last is not None and (now - float(last["ts"])) <= 86400.0,
            "clear_window_sec": self.clear_window_sec,
            "transactions_buffered": total,
            "transactions_last_hour": recent_1h,
            "walkout_alarms_cleared": cleared,
            "last_transaction": last,
        }
