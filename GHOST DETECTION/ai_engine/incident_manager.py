"""Incident cases (alerts about the same visit of a person), who looks after them, why an alert was wrong, and the report
with its files as one ZIP.

No face recognition: alerts are grouped by the colours of the clothes, within one visit (25 minutes). Those colours are
never written to the disk and are forgotten when the visit is over.
"""

from __future__ import annotations

from datetime import datetime, timezone
import base64
import hashlib
import html as _html
import io
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import zipfile

import cv2
import numpy as np

FALSE_ALARM_REASONS: Tuple[str, ...] = (
    "Müşteri kendi telefonunu/eşyasını koydu",
    "Ürünü rafa geri bıraktı",
    "Alışveriş sepetine/poşetine koydu",
    "Personel / kasiyer hareketi",
    "Diğer",
)

VERDICT_TR: Dict[str, str] = {
    "caught": "Personel doğruladı",
    "confirmed": "Personel doğruladı",
    "keep_evidence": "Personel doğruladı, kanıt saklanıyor",
    "false_alarm": "Yanlış uyarı",
    "pending": "Henüz incelenmedi",
    "open": "Henüz incelenmedi",
}

# Under every report. It is written by the shop about somebody who has not been judged by anyone.
REPORT_NOTE = (
    "Bu belge mağazanın kendi iç kaydıdır, resmî belge değildir. Program yalnızca hareketi değerlendirir: kimseyi yüzünden "
    "tanımaz, kişinin kim olduğunu veya suç işleyip işlemediğini söylemez. Kararı mağaza yetkilisi görüntüyü izleyerek "
    "verir; suç olup olmadığına yalnızca yetkili makamlar karar verir. Görüntülerde başlar kapatılmış olabilir, özgün "
    "görüntü kamera kayıt cihazındadır (NVR). Bu dosya kişisel veri içerir: yalnızca olayla ilgilenen yetkili kişilere ve "
    "makamlara verin; asmayın, internette veya mesaj gruplarında paylaşmayın."
)
HASH_NOTE = (
    "Bu özetler, dosyaların bu belge hazırlandıktan sonra değişip değişmediğini gösterir. Kaydın belgeden önceki hâlini "
    "tek başına kanıtlamaz."
)


def compute_torso_signature(body_bgr: Optional[np.ndarray]) -> Optional[List[float]]:
    """Compute a 48-bin L2-normalized clothing color histogram (zero biometrics, <0.1 ms)."""
    if body_bgr is None or getattr(body_bgr, "size", 0) == 0:
        return None
    try:
        h, w = body_bgr.shape[:2]
        if h < 16 or w < 12:
            return None
        # Focus strictly on central torso clothing (skip head/face top 25% and floor bottom 25%)
        roi = body_bgr[int(h * 0.25):int(h * 0.75), int(w * 0.18):int(w * 0.82)]
        if roi.size == 0:
            return None
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [24], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [12], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [12], [0, 256]).flatten()
        vec = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec /= norm
        return [round(float(x), 4) for x in vec]
    except (cv2.error, ValueError, TypeError):
        return None


def _cosine_sim(a: Optional[List[float]], b: Optional[List[float]]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 1e-6 else 0.0


class IncidentCaseManager:
    """Manages team claims, structured verdicts, repeat-person Incident Cases, and ZIP export."""

    def __init__(self, config_dir: Path, alerts_dir: Path, session_window_sec: float = 1500.0) -> None:
        self.path = Path(config_dir) / "incidents_state.json"
        self.alerts_dir = Path(alerts_dir)
        self.session_window_sec = float(session_window_sec)  # 25 minutes
        self._lock = threading.Lock()
        self._state = self._load()
        if [1 for c in self._state["cases"].values() if c.pop("torso_sig", None)]:  # older versions wrote them down
            self._save()

    def _load(self) -> Dict[str, Any]:
        default = {"cases": {}, "alert_meta": {}, "seq": 0}
        if not self.path.is_file():
            return default
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                default["cases"] = dict(raw.get("cases") or {})
                default["alert_meta"] = dict(raw.get("alert_meta") or {})
                default["seq"] = int(raw.get("seq") or 0)
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            pass
        return default

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        cases = {cid: {k: v for k, v in c.items() if k != "torso_sig"} for cid, c in self._state["cases"].items()}
        tmp.write_text(json.dumps({**self._state, "cases": cases}, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def assign_case(
        self,
        event: Dict[str, Any],
        torso_sig: Optional[List[float]] = None,
        now_ts: Optional[float] = None,
        co_present_tids: Optional[Sequence[int]] = None,
    ) -> str:
        """Attach a new alert to an existing repeat-person Incident Case or create a new one.

        `co_present_tids`: other `track_id`s simultaneously visible in the SAME camera frame.
        Two shoppers standing in the same frame are strictly forbidden from merging via clothing
        HSV similarity (so two thieves both wearing black jackets always get separate cases),
        while consecutive back-to-back thefts by the SAME `track_id` still group cleanly under
        one case with individual clips and `case_episode_index` = 1, 2, 3...
        """
        now = float(now_ts if now_ts is not None else time.time())
        aid = str(event.get("id", ""))
        cam = str(event.get("camera_name", "Kamera 1"))
        tid = int(event.get("track_id", 0) or 0)
        raw_co = co_present_tids if co_present_tids is not None else event.get("co_present_tids", ())
        co_set = {int(t) for t in (raw_co or ()) if int(t) > 0 and int(t) != tid}
        cur_track_key = f"{cam}:{tid}" if tid > 0 else ""

        with self._lock:
            matched_case_id: Optional[str] = None
            best_sim = 0.0
            for cid, c in self._state["cases"].items():
                if (now - float(c.get("last_ts", 0.0))) > self.session_window_sec:
                    c.pop("torso_sig", None)
                    continue
                c_cam = str(c.get("last_camera", ""))
                c_tid = int(c.get("last_track_id", -1))
                # 1) Same camera & same tracker ID within session -> same shopper (Episode #2, #3...)
                if tid > 0 and c_cam == cam and c_tid == tid:
                    matched_case_id = cid
                    break
                # 2) Co-presence guard: two different tracks simultaneously in the SAME camera frame
                #    are guaranteed to be distinct people — NEVER merge them via clothing HSV!
                excluded = set(c.get("excluded_tracks", ()))
                if cur_track_key and cur_track_key in excluded:
                    continue
                if c_cam == cam and c_tid > 0 and c_tid in co_set:
                    continue
                # 3) Cross-camera repeat shopper clothing signature match (KVKK-safe, no face ID)
                sim = _cosine_sim(torso_sig, c.get("torso_sig"))
                if sim >= 0.80 and sim > best_sim:
                    best_sim = sim
                    matched_case_id = cid

            new_exclusions = [f"{cam}:{ot}" for ot in sorted(co_set)]
            if matched_case_id is None:
                self._state["seq"] = int(self._state.get("seq", 0)) + 1
                day = datetime.now().strftime("%Y%m%d")
                matched_case_id = f"VAKA-{day}-{self._state['seq']:03d}"
                self._state["cases"][matched_case_id] = {
                    "case_id": matched_case_id,
                    "created_ts": now,
                    "created_str": str(event.get("timestamp") or datetime.now().strftime("%d.%m.%Y %H:%M:%S")),
                    "last_ts": now,
                    "last_str": str(event.get("timestamp") or datetime.now().strftime("%d.%m.%Y %H:%M:%S")),
                    "last_camera": cam,
                    "last_track_id": tid,
                    "cameras": [cam],
                    "alert_ids": [aid],
                    "excluded_tracks": new_exclusions[-40:],
                    "torso_sig": torso_sig,
                    "claimed_by": "",
                    "claimed_at": "",
                    "status": "open",
                }
            else:
                c = self._state["cases"][matched_case_id]
                c["last_ts"] = now
                c["last_str"] = str(event.get("timestamp") or datetime.now().strftime("%d.%m.%Y %H:%M:%S"))
                c["last_camera"] = cam
                c["last_track_id"] = tid
                if cam not in c["cameras"]:
                    c["cameras"].append(cam)
                if aid and aid not in c["alert_ids"]:
                    c["alert_ids"].append(aid)
                if new_exclusions:
                    ex_list = list(c.get("excluded_tracks", ()))
                    for exk in new_exclusions:
                        if exk not in ex_list:
                            ex_list.append(exk)
                    c["excluded_tracks"] = ex_list[-40:]
                if torso_sig and not c.get("torso_sig"):
                    c["torso_sig"] = torso_sig

            # Keep case list bounded to 300 recent cases
            if len(self._state["cases"]) > 300:
                oldest_keys = sorted(self._state["cases"].keys(), key=lambda k: self._state["cases"][k].get("last_ts", 0.0))[:-300]
                for k in oldest_keys:
                    self._state["cases"].pop(k, None)

            ep_idx = len(self._state["cases"][matched_case_id]["alert_ids"])
            self._state["alert_meta"][aid] = {
                "case_id": matched_case_id,
                "episode_num": int(event.get("episode_num") or ep_idx),
                "claimed_by": self._state["cases"][matched_case_id].get("claimed_by", ""),
                "claimed_at": self._state["cases"][matched_case_id].get("claimed_at", ""),
                "false_alarm_reason": "",
                "created_ts": now,
            }
            self._save()

        event["case_id"] = matched_case_id
        event["case_alert_count"] = len(self._state["cases"][matched_case_id]["alert_ids"])
        event["case_episode_index"] = int(event["case_alert_count"])
        event["claimed_by"] = self._state["alert_meta"][aid]["claimed_by"]
        event["claimed_at"] = self._state["alert_meta"][aid]["claimed_at"]
        event["keep_evidence"] = False
        event["false_alarm_reason"] = ""
        return matched_case_id

    def enrich_alert(self, event: Dict[str, Any]) -> Dict[str, Any]:
        aid = str(event.get("id", ""))
        with self._lock:
            meta = self._state["alert_meta"].get(aid)
            if meta:
                cid = meta.get("case_id", "")
                c = self._state["cases"].get(cid)
                event["case_id"] = cid
                event["case_alert_count"] = len(c["alert_ids"]) if c else 1
                event["claimed_by"] = meta.get("claimed_by", "")
                event["claimed_at"] = meta.get("claimed_at", "")
                event["false_alarm_reason"] = meta.get("false_alarm_reason", "")
        return event

    def forget(self, alert_ids: Iterable[str]) -> None:
        """Nothing about these alerts is left here; a case all of whose alerts are gone goes as well."""
        gone = {str(aid) for aid in alert_ids}
        with self._lock:
            touched = False
            for aid in gone:
                touched = self._state["alert_meta"].pop(aid, None) is not None or touched
            for cid, c in list(self._state["cases"].items()):
                left = [aid for aid in c.get("alert_ids", []) if aid not in gone]
                if len(left) != len(c.get("alert_ids", [])):
                    touched, c["alert_ids"] = True, left
                    if not left:
                        self._state["cases"].pop(cid)
            if touched:
                self._save()

    def forget_all_but(self, known_ids: Iterable[str], now: Optional[float] = None) -> None:
        """`known_ids`: the alerts there still are. One of the last hour may not have been written down yet."""
        known, now = {str(aid) for aid in known_ids}, time.time() if now is None else float(now)
        with self._lock:
            for c in self._state["cases"].values():
                if now - float(c.get("last_ts", 0.0)) > self.session_window_sec:
                    c.pop("torso_sig", None)
            old = [aid for aid, m in self._state["alert_meta"].items() if now - float(m.get("created_ts") or 0.0) > 3600.0]
            old += [aid for c in self._state["cases"].values() if now - float(c.get("last_ts", 0.0)) > 3600.0 for aid in c.get("alert_ids", [])]
        self.forget(aid for aid in old if aid not in known)

    def claim_alert(self, alert_id: str, staff_name: str) -> Dict[str, Any]:
        """Team coordination: first guard taps 'Ben Ilgileniyorum' -> syncs to all staff devices."""
        aid = str(alert_id)
        who = (staff_name or "").strip()[:48] or "Mağaza Personeli"
        ts_str = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            meta = self._state["alert_meta"].setdefault(
                aid,
                {"case_id": "", "claimed_by": "", "claimed_at": "", "false_alarm_reason": "", "created_ts": time.time()},
            )
            meta["claimed_by"] = who
            meta["claimed_at"] = ts_str
            cid = meta.get("case_id", "")
            if cid and cid in self._state["cases"]:
                self._state["cases"][cid]["claimed_by"] = who
                self._state["cases"][cid]["claimed_at"] = ts_str
                # Propagate claim to all alerts in the same Incident Case
                for other_id in self._state["cases"][cid]["alert_ids"]:
                    if other_id in self._state["alert_meta"]:
                        self._state["alert_meta"][other_id]["claimed_by"] = who
                        self._state["alert_meta"][other_id]["claimed_at"] = ts_str
            self._save()
            return {"id": aid, "case_id": cid, "claimed_by": who, "claimed_at": ts_str}

    def record_feedback_meta(self, alert_id: str, verdict: str, reason: str = "") -> Dict[str, Any]:
        aid = str(alert_id)
        v = str(verdict or "").strip().lower()
        with self._lock:
            meta = self._state["alert_meta"].setdefault(
                aid,
                {"case_id": "", "claimed_by": "", "claimed_at": "", "false_alarm_reason": "", "created_ts": time.time()},
            )
            if v in ("confirmed", "caught", "hirsizlik", "keep_evidence"):
                meta["false_alarm_reason"] = ""
            elif v == "false_alarm":
                meta["false_alarm_reason"] = str(reason or "").strip()[:120]
            cid = meta.get("case_id", "")
            if cid and cid in self._state["cases"]:
                c = self._state["cases"][cid]
                if v in ("confirmed", "caught", "hirsizlik", "keep_evidence"):
                    c["status"] = "confirmed"
                elif v == "false_alarm" and c.get("status") == "open":
                    c["status"] = "false_alarm"
            self._save()
            return dict(meta)

    def alert_ids(self, case_id: str) -> List[str]:
        with self._lock:
            return list((self._state["cases"].get(str(case_id)) or {}).get("alert_ids", []))

    def list_cases(self, alerts_history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        by_id = {str(a.get("id", "")): a for a in alerts_history}
        with self._lock:
            cases = list(self._state["cases"].values())
        out: List[Dict[str, Any]] = []
        for c in sorted(cases, key=lambda x: float(x.get("last_ts", 0.0)), reverse=True)[:100]:
            ev_list = [by_id[aid] for aid in c.get("alert_ids", []) if aid in by_id]
            out.append(
                {
                    "case_id": c["case_id"],
                    "created_str": c.get("created_str", ""),
                    "last_str": c.get("last_str", ""),
                    "cameras": list(c.get("cameras", [])),
                    "alert_count": len(c.get("alert_ids", [])),
                    "alert_ids": list(c.get("alert_ids", [])),
                    "claimed_by": c.get("claimed_by", ""),
                    "claimed_at": c.get("claimed_at", ""),
                    "status": c.get("status", "open"),
                    "keep_evidence": any(bool(a.get("keep_evidence")) for a in ev_list),
                    "alerts": ev_list,
                }
            )
        return out

    @staticmethod
    def _sha256_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @classmethod
    def _build_printable_tutanak_html(
        cls,
        title_id: str,
        store_name: str,
        created_str: str,
        last_str: str,
        cameras: List[str],
        claimed_by: str,
        status_str: str,
        events: List[Dict[str, Any]],
        sha_rows: List[Tuple[str, str, int]],
    ) -> str:
        esc = _html.escape
        generated_utc = datetime.now(timezone.utc).strftime("%d.%m.%Y %H:%M:%S UTC")
        ev_rows_html = []
        thumbs_html = []
        for idx, al in enumerate(events, start=1):
            aid = str(al.get("id", ""))
            ev_rows_html.append(
                f"<tr><td>{idx}</td><td><code>{esc(aid)}</code></td><td>{esc(str(al.get('timestamp', '')))}</td>"
                f"<td>{esc(str(al.get('camera_name', '')))}</td><td>%{esc(str(al.get('confidence', 0)))}</td>"
                f"<td>{esc(VERDICT_TR.get(str(al.get('status', 'pending')), str(al.get('status', ''))))}</td><td>{esc(str(al.get('reason', '')))}</td></tr>"
            )
            p_img = Path(str(al.get("suspect_image_path", "") or ""))
            if p_img.is_file():
                try:
                    b64 = base64.b64encode(p_img.read_bytes()).decode("ascii")
                    thumbs_html.append(
                        f"<figure style='display:inline-block;margin:6px;border:1px solid #cbd5e1;padding:6px;border-radius:6px;max-width:260px'>"
                        f"<img src='data:image/jpeg;base64,{b64}' style='max-width:240px;max-height:220px;display:block;border-radius:4px'>"
                        f"<figcaption style='font-size:11px;color:#334155;margin-top:4px'>#{idx} · {esc(str(al.get('camera_name', '')))} · {esc(str(al.get('timestamp', '')))}</figcaption></figure>"
                    )
                except OSError:
                    pass

        sha_html = "".join(
            f"<tr><td><code>{esc(fname)}</code></td><td>{fsize:,} bayt</td><td style='font-family:monospace;font-size:11px;word-break:break-all'>{esc(fhash)}</td></tr>"
            for fname, fhash, fsize in sha_rows
        )
        return f"""<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8">
  <title>Ghost Detection Pro — Olay Tutanağı ({esc(title_id)})</title>
  <style>
    body {{ font-family: Arial, Helvetica, sans-serif; color: #0f172a; max-width: 960px; margin: 24px auto; padding: 0 18px; line-height: 1.45; }}
    .hdr {{ display:flex; justify-content:space-between; align-items:flex-start; border-bottom:2px solid #0f172a; padding-bottom:12px; margin-bottom:16px; }}
    h1 {{ font-size: 20px; margin: 0 0 4px; }}
    h2 {{ font-size: 15px; margin: 18px 0 8px; border-bottom: 1px solid #cbd5e1; padding-bottom: 4px; }}
    .meta {{ display:grid; grid-template-columns: repeat(2, 1fr); gap: 8px 18px; background:#f8fafc; border:1px solid #e2e8f0; padding:12px; border-radius:6px; font-size:13px; }}
    table {{ width:100%; border-collapse:collapse; font-size:12.5px; margin-top:6px; }}
    th, td {{ border:1px solid #cbd5e1; padding:6px 8px; text-align:left; vertical-align:top; }}
    th {{ background:#f1f5f9; }}
    .note {{ background:#fefce8; border:1px solid #fde047; padding:10px 12px; border-radius:6px; font-size:12px; margin:14px 0; }}
    .sigs {{ display:grid; grid-template-columns: repeat(3, 1fr); gap: 18px; margin-top: 32px; font-size: 12.5px; }}
    .sig-box {{ border-top: 1px solid #334155; padding-top: 6px; text-align: center; min-height: 54px; }}
    @media print {{ .no-print {{ display:none; }} body {{ margin:0; }} }}
  </style>
</head>
<body>
  <div class="hdr">
    <div>
      <h1>GHOST DETECTION PRO — OLAY TUTANAĞI</h1>
      <div style="font-size:12.5px;color:#475569">Vaka / Olay No: <b>{esc(title_id)}</b> &nbsp;|&nbsp; Oluşturma: {esc(generated_utc)}</div>
    </div>
    <button class="no-print" onclick="window.print()" style="padding:8px 14px;background:#0f172a;color:#fff;border:0;border-radius:6px;cursor:pointer;font-weight:bold">Yazdır / PDF Kaydet</button>
  </div>

  <div class="meta">
    <div><b>Mağaza Adı:</b> {esc(store_name)}</div>
    <div><b>Vaka Durumu:</b> {esc(VERDICT_TR.get(status_str, status_str))}</div>
    <div><b>İlk Hareket:</b> {esc(created_str)}</div>
    <div><b>Son Hareket:</b> {esc(last_str)}</div>
    <div><b>İlgili Kameralar:</b> {esc(', '.join(cameras) or '—')}</div>
    <div><b>İlgilenen Personel:</b> {esc(claimed_by or 'Belirtilmedi')}</div>
  </div>

  <h2>1. Olay Kronolojisi</h2>
  <table>
    <thead><tr><th>#</th><th>Olay ID</th><th>Tarih / Saat</th><th>Kamera</th><th>Programın puanı</th><th>Personelin kararı</th><th>Uyarının nedeni</th></tr></thead>
    <tbody>{''.join(ev_rows_html)}</tbody>
  </table>

  <h2>2. Olay Anının Görüntüleri</h2>
  <div>{''.join(thumbs_html) or '<p style="font-size:12.5px;color:#64748b">Görüntü dosyası ZIP içerisinde yer almaktadır.</p>'}</div>

  <h2>3. Dosya Özetleri (SHA-256)</h2>
  <table>
    <thead><tr><th>ZIP İçi Dosya Adı</th><th>Boyut</th><th>SHA-256 özeti</th></tr></thead>
    <tbody>{sha_html or '<tr><td colspan="3">Medya dosyası bulunamadı.</td></tr>'}</tbody>
  </table>
  <p style="font-size:12px;color:#475569">{esc(HASH_NOTE)}</p>

  <div class="note"><b>Önemli:</b> {esc(REPORT_NOTE)}</div>

  <div class="sigs">
    <div class="sig-box"><b>Mağaza Yetkilisi</b><br>Ad Soyad / İmza / Kaşe</div>
    <div class="sig-box"><b>Güvenlik / İlgilenen Personel</b><br>Ad Soyad / İmza</div>
    <div class="sig-box"><b>Teslim Alan Yetkili / Kolluk</b><br>Ad Soyad / Sicil / İmza</div>
  </div>
</body>
</html>"""

    def _package_events_zip(
        self,
        title_id: str,
        store_name: str,
        created_str: str,
        last_str: str,
        cameras: List[str],
        claimed_by: str,
        status_str: str,
        events: List[Dict[str, Any]],
    ) -> bytes:
        buf = io.BytesIO()
        lines = [
            f"GHOST DETECTION PRO — OLAY DOSYASI ({title_id})",
            f"Magaza: {store_name}",
            f"Olusturma: {created_str}  |  Son Hareket: {last_str}",
            f"Kameralar: {', '.join(cameras)}",
            f"Ilgilenen Personel: {claimed_by or 'Belirtilmedi'}",
            f"Vaka Durumu: {VERDICT_TR.get(status_str, status_str)}",
            f"Toplam Olay Sayisi: {len(events)}",
            "-" * 64,
            f"ÖNEMLİ: {REPORT_NOTE}",
            "-" * 64,
        ]
        sha_rows: List[Tuple[str, str, int]] = []
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for idx, al in enumerate(events, start=1):
                aid = str(al.get("id", ""))
                lines.append(
                    f"[{idx}] ID={aid} | {al.get('timestamp', '')} | {al.get('camera_name', '')} | "
                    f"Puan=%{al.get('confidence', 0)} | {VERDICT_TR.get(str(al.get('status', '')), str(al.get('status', '')))} | {al.get('reason', '')}"
                )
                for key, arcname in (
                    ("suspect_image_path", f"{idx:02d}_odak_foto_{aid}.jpg"),
                    ("full_frame_path", f"{idx:02d}_tam_kare_{aid}.jpg"),
                    ("video_path", f"{idx:02d}_kanit_video_{aid}.mp4"),
                ):
                    p = Path(str(al.get(key, "") or ""))
                    if p.is_file():
                        raw_bytes = p.read_bytes()
                        zf.writestr(arcname, raw_bytes)
                        sha_rows.append((arcname, self._sha256_bytes(raw_bytes), len(raw_bytes)))
            sha_txt = "\n".join(f"{h}  {fn} ({sz} bytes)" for fn, h, sz in sha_rows) or "# Medya bulunamadi"
            zf.writestr("SHA256_OZETLERI.txt", (sha_txt + "\n").encode("utf-8"))
            zf.writestr("olay_tutanagi.txt", "\n".join(lines).encode("utf-8"))
            html_doc = self._build_printable_tutanak_html(
                title_id=title_id,
                store_name=store_name,
                created_str=created_str,
                last_str=last_str,
                cameras=cameras,
                claimed_by=claimed_by,
                status_str=status_str,
                events=events,
                sha_rows=sha_rows,
            )
            zf.writestr("OLAY_TUTANAGI.html", html_doc.encode("utf-8"))
        return buf.getvalue()

    def build_case_zip(self, case_id: str, alerts_history: List[Dict[str, Any]], store_name: str = "Mağaza") -> Optional[bytes]:
        """Bundle all grouped clips, snapshots, SHA-256 hashes, and printable Turkish Tutanak HTML into 1 ZIP."""
        with self._lock:
            c = self._state["cases"].get(case_id)
            if c is None:
                return None
            c_copy = dict(c)
            alert_ids = list(c.get("alert_ids", []))

        by_id = {str(a.get("id", "")): a for a in alerts_history}
        events = [by_id[aid] for aid in alert_ids if aid in by_id]
        return self._package_events_zip(
            title_id=case_id,
            store_name=store_name,
            created_str=str(c_copy.get("created_str", "")),
            last_str=str(c_copy.get("last_str", "")),
            cameras=list(c_copy.get("cameras", [])),
            claimed_by=str(c_copy.get("claimed_by", "")),
            status_str=str(c_copy.get("status", "open")),
            events=events,
        )

    def build_alert_zip(self, alert_id: str, alerts_history: List[Dict[str, Any]], store_name: str = "Mağaza") -> Optional[bytes]:
        """The report and the files of a single alert (or of the case it belongs to) as one ZIP."""
        al = next((a for a in alerts_history if str(a.get("id", "")) == str(alert_id)), None)
        if al is None:
            return None
        cid = str(al.get("case_id") or "")
        if cid:
            z = self.build_case_zip(cid, alerts_history, store_name=store_name)
            if z:
                return z
        return self._package_events_zip(
            title_id=f"OLAY-{alert_id}",
            store_name=store_name,
            created_str=str(al.get("timestamp", "")),
            last_str=str(al.get("timestamp", "")),
            cameras=[str(al.get("camera_name", "Kamera 1"))],
            claimed_by=str(al.get("claimed_by", "")),
            status_str=str(al.get("status", "pending")),
            events=[al],
        )
