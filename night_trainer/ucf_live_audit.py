#!/usr/bin/env python3
"""Canlı motoru (ShopliftingDetector, `eval_false_alarms.Auditor`) gerçek mağaza CCTV'si olan UCF-Crime
videolarının TAMAMINDA çalıştırır ve olay düzeyinde ölçer.

Kümeler (UCA zaman damgalı hırsızlık segmentleri, `ucf_segments.json`):
  * tune : UCF resmi TRAIN bölümü; R(2+1)D/füzyon eğitimine girmiş ve DCSASS holdout2'de kullanılan
           videolar hariç hırsızlık videoları + ilk N normal video. Kural ayarı yalnızca burada yapılır.
  * test : UCF resmi TEST bölümü (hırsızlık 034/036/038/040/041 + 25 normal video). Yalnızca en son ölçülür.

Metrikler:
  * olay yakalama  : bir hırsızlık segmenti [start-2 sn, end+6 sn] içinde alarm aldıysa yakalanmış sayılır;
                     birbirine 6 sn'den yakın segmentler tek olay sayılır.
  * yanlış alarm/sa: hırsızlık pencereleri dışındaki alarmlar / hırsızlık dışı süre (saat).

Kullanım (GPU venv):
  python ucf_live_audit.py run  --set tune --out cache/ucf_live_tune.jsonl [--trace] [--normal-limit 20]
  python ucf_live_audit.py score cache/ucf_live_tune.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

NIGHT = Path(__file__).resolve().parent
AI_ENGINE = NIGHT.parent / "GHOST DETECTION" / "ai_engine"
UCF = Path("/home/kpojk/Masaüstü/ghost_5060/ek_veri/hf_ucf")
# R(2+1)D/füzyon eğitiminde (fusion_features_train) ve DCSASS holdout2'de geçen hırsızlık videoları.
SEEN_OR_HOLDOUT = {f"Shoplifting{n:03d}_x264" for n in (1, 5, 6, 7, 9, 10, 13, 15, 18, 21, 22, 36, 38, 39, 42, 47, 48, 49, 50, 53)}
PRE_SEC, POST_SEC, MERGE_SEC = 2.0, 6.0, 6.0


def _segments() -> list:
    return json.loads((UCF / "ucf_segments.json").read_text(encoding="utf-8"))


def theft_events(video: str, segs: list) -> list:
    """Birbirine yakın hırsızlık segmentlerini tek olay penceresinde birleştirir."""
    win = sorted((s["start"], s["end"]) for s in segs if s["video"] == video and s["label"] == 2)
    out: list = []
    for a, b in win:
        if out and a - out[-1][1] <= MERGE_SEC:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def video_set(name: str, normal_limit: int) -> list:
    segs = _segments()
    split = "train" if name == "tune" else "test"
    theft = sorted({s["video"] for s in segs if s["split"] == split and s["label"] == 2} - (SEEN_OR_HOLDOUT if name == "tune" else set()))
    normal = sorted({s["video"] for s in segs if s["split"] == split and s["video"].startswith("Normal")})
    if normal_limit:
        normal = normal[:normal_limit]
    files = {p.stem: p for p in (UCF / "UCF").rglob("*.mp4")}
    return [(files[v], theft_events(v, segs)) for v in theft + normal if v in files]


def run(a) -> None:
    sys.path.insert(0, str(a.engine))
    os.environ.setdefault("GHOST_DATA_DIR", tempfile.mkdtemp(prefix="ghost_ucf_live_"))
    from eval_false_alarms import Auditor

    done = set()
    if a.out.is_file():
        done = {json.loads(line)["video"] for line in a.out.read_text(encoding="utf-8").splitlines() if line.strip()}
    auditor = Auditor(a.profile, a.sensitivity)
    vids = video_set(a.set, a.normal_limit)
    for i, (path, events) in enumerate(vids, 1):
        if path.name in done:
            continue
        row = auditor.audit(path, trace=a.trace)
        row["events"] = events
        row.pop("alert_features", None)
        with a.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{i}/{len(vids)} {path.name} sure={row['duration_sec']}s olay={len(events)} alarm={row['alarm_alerts']} {row['alert_secs']}", flush=True)
    auditor.det._temporal_worker.stop(timeout=2.0)


def score_rows(rows: list, alarm_only: bool = True) -> dict:
    caught = total_ev = fa = 0
    neg_sec = 0.0
    trig_tp: dict = {}
    trig_fp: dict = {}
    for r in rows:
        secs = [s for s, lv in zip(r["alert_secs"], r["levels"]) if lv == "alarm" or not alarm_only]
        trigs = [t for t, lv in zip(r["triggers"], r["levels"]) if lv == "alarm" or not alarm_only]
        wins = [(a - PRE_SEC, b + POST_SEC) for a, b in r["events"]]
        total_ev += len(wins)
        caught += sum(any(lo <= s <= hi for s in secs) for lo, hi in wins)
        neg_sec += max(0.0, r["duration_sec"] - sum(min(hi, r["duration_sec"]) - max(lo, 0.0) for lo, hi in wins))
        for s, t in zip(secs, trigs):
            d = trig_tp if any(lo <= s <= hi for lo, hi in wins) else trig_fp
            d[t] = d.get(t, 0) + 1
            fa += d is trig_fp
    hours = neg_sec / 3600.0
    return {
        "olay_yakalama": f"{caught}/{total_ev}",
        "olay_yakalama_orani": round(caught / max(1, total_ev), 3),
        "yanlis_alarm": fa,
        "hirsizlik_disi_saat": round(hours, 2),
        "yanlis_alarm_saat_basi": round(fa / max(1e-6, hours), 2),
        "tetik_dogru": trig_tp,
        "tetik_yanlis": trig_fp,
    }


def score(a) -> None:
    rows = [json.loads(line) for line in a.jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    res = {
        "alarm": score_rows(rows, alarm_only=True),
        "tum_uyarilar": score_rows(rows, alarm_only=False),
        "video": len(rows),
    }
    print(json.dumps(res, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--set", choices=("tune", "test"), required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--normal-limit", type=int, default=0)
    r.add_argument("--profile", default="balanced")
    r.add_argument("--sensitivity", type=float, default=0.65)
    r.add_argument("--trace", action="store_true")
    r.add_argument("--engine", type=Path, default=AI_ENGINE, help="ai_engine klasörü (taban ölçüm için dondurulmuş kopya verilebilir)")
    s = sub.add_parser("score")
    s.add_argument("jsonl", type=Path)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else score(a)


if __name__ == "__main__":
    main()
