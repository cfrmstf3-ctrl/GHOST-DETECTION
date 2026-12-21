#!/usr/bin/env python3
"""Düşme/bayılma algılayıcısını `eval_false_alarms.py --trace` / `ucf_live_audit.py --trace` çıktısındaki
`fall_trace` (canlı motorun FallDetector'a verdiği kutu + iskelet girdileri) üzerinde yeniden oynatır.

Kümeler (JSONL dosyaları):
  * --fall : gerçek düşme klipleri (UR Fall, önden kamera; yalnızca iç ölçüm, CC BY-NC-SA)
  * --neg  : düşme içermeyen klipler (UR Fall günlük hareketler, UCF mağaza CCTV)
Metrik: düşme kliplerinde en az bir düşme uyarısı / düşme dışı kliplerde saat başı yanlış düşme uyarısı.

Kullanım:
  python replay_fall_rules.py --fall cache/urfd_fall.jsonl --neg cache/urfd_adl.jsonl cache/ucf_live_tune_v2.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

NIGHT = Path(__file__).resolve().parent
sys.path.insert(0, str(NIGHT.parent / "GHOST DETECTION" / "ai_engine"))

import smart_analytics  # noqa: E402


def load(paths: list) -> list:
    rows = [json.loads(line) for p in paths for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r.get("fall_trace") is not None]


def replay(rows: list, factory) -> list:
    """Her video için düşme uyarısı zamanları."""
    out = []
    for r in rows:
        det = factory()
        alerts = []
        for e in r["fall_trace"]:
            kps = None if e["kps"] is None else np.asarray(e["kps"], dtype=np.float32)
            kcf = None if e["kcf"] is None else np.asarray(e["kcf"], dtype=np.float32)
            res = det.update(e["tid"], tuple(e["bbox"]), tuple(e["fs"]), e["now"], kps=kps, confs=kcf)
            if res["alert"]:
                alerts.append(e["now"])
        out.append(alerts)
    return out


def score(fall_rows: list, neg_rows: list, factory) -> dict:
    fa = replay(fall_rows, factory)
    na = replay(neg_rows, factory)
    hours = sum(r["duration_sec"] for r in neg_rows) / 3600.0
    n_fp = sum(len(a) for a in na)
    return {
        "dusme_yakalama": f"{sum(bool(a) for a in fa)}/{len(fa)}",
        "yanlis_dusme": n_fp,
        "yanlis_dusme_saat_basi": round(n_fp / max(1e-6, hours), 2),
        "yanlis_veren_klip": [r["video"] for r, a in zip(neg_rows, na) if a][:12],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fall", nargs="+", required=True)
    ap.add_argument("--neg", nargs="+", required=True)
    a = ap.parse_args()
    fall_rows, neg_rows = load(a.fall), load(a.neg)
    print(f"düşme klibi {len(fall_rows)}, düşme dışı klip {len(neg_rows)} "
          f"({sum(r['duration_sec'] for r in neg_rows) / 3600:.2f} sa)")
    FD = smart_analytics.FallDetector
    variants = {
        "canli": lambda: FD(),
        "bas_dususu_sart": lambda: FD(require_head_drop=True),
        "alt_kapanma_0.25": lambda: FD(max_bottom_rise=0.25),
        "govde_egimi_50": lambda: FD(min_torso_tilt=50.0),
        "bas+alt": lambda: FD(require_head_drop=True, max_bottom_rise=0.25),
        "bas+alt+govde": lambda: FD(require_head_drop=True, max_bottom_rise=0.25, min_torso_tilt=50.0),
        "alt+govde": lambda: FD(max_bottom_rise=0.25, min_torso_tilt=50.0),
        "bas+alt+govde_4sn": lambda: FD(still_confirm_sec=4.0, require_head_drop=True, max_bottom_rise=0.25, min_torso_tilt=50.0),
        "bas+alt+govde+kenar": lambda: FD(require_head_drop=True, max_bottom_rise=0.25, min_torso_tilt=50.0, ignore_bottom_edge=True),
        "bas+alt+govde+ayakta": lambda: FD(require_head_drop=True, max_bottom_rise=0.25, min_torso_tilt=50.0, require_standing_baseline=True),
        "hepsi": lambda: FD(require_head_drop=True, max_bottom_rise=0.25, min_torso_tilt=50.0, ignore_bottom_edge=True, require_standing_baseline=True),
    }
    for name, factory in variants.items():
        print(f"{name:20s}", json.dumps(score(fall_rows, neg_rows, factory), ensure_ascii=False))


if __name__ == "__main__":
    main()
