"""Offline alert-rule tuning on signal traces from `eval_false_alarms.py --trace`.

Replays each clip's per-person decision inputs under candidate rule settings and reports the
share of clips that would alert per group. Settings are chosen on a tuning slice and must then be
confirmed on a held-out slice (different videos) to avoid fitting the thresholds to the test set.

Knobs:
  K      consecutive shoplifting-crop samples needed for a visual hit (live default 2)
  thr    crop-model score threshold for those samples (medium sensitivity default 0.50)
  T      temporal-video corroboration: the alert is confirmed only if the temporal model's
         P(shoplifting) reaches T within `window` seconds of the trigger (0 = off, live default)

Usage:
  python tune_alert_rules.py --tune normal=a.json theft=b.json see=c.json --validate normal=d.json ...
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
from typing import Dict, List


def clip_alerts(trace: List[dict], K: int, thr: float, T: float, window: float, use_rules: bool = True, ema_thr: float = 0.42) -> bool:
    by_tid: Dict[int, List[dict]] = defaultdict(list)
    for r in trace:
        by_tid[r["tid"]].append(r)
    for rows in by_tid.values():
        rows.sort(key=lambda r: r["t"])
        streak = 0
        for i, r in enumerate(rows):
            trig = False
            if r["gate"] and r["own_ok"] and r["run_shop"]:
                if r["s"] >= thr and r["n"] <= r["s"]:
                    streak += 1
                else:
                    streak = 0
                if streak >= K:
                    streak = 0
                    trig = True
            if use_rules and r["gate"] and (r["rule"] or r["bag"]):
                trig = True
            # "sustained" visual evidence (live: peak >= thr + 0.08, EMA >= 0.42, normal class low)
            if r["gate"] and r["own_ok"] and r["hist"] >= 2 and r["s_peak"] >= thr + 0.08 and r["ema"] >= ema_thr and r["n"] < 0.25:
                trig = True
            if r["gate"] and r["own_ok"] and r["mm"] >= r["mm_thr"] and r["t_shop"] >= 0.45 and r["t_place"] < 0.30 and (
                r["s_peak"] >= 0.30 or r["skel"] >= 0.48 or r["ema"] >= 0.24
            ):
                trig = True
            if not trig:
                continue
            if T <= 0.0:
                return True
            t0 = r["t"]
            for rr in rows[i:]:
                if rr["t"] - t0 > window:
                    break
                if rr["t_shop"] >= T and rr["t_place"] < 0.60:
                    return True
    return False


def rates(groups: Dict[str, list], **kw) -> Dict[str, float]:
    return {g: round(100.0 * sum(clip_alerts(c["trace"], **kw) for c in clips) / max(1, len(clips)), 1) for g, clips in groups.items()}


def load(specs: List[str]) -> Dict[str, list]:
    """`name=file.jsonl` (eval_false_alarms.py output, one clip per line)."""
    out: Dict[str, list] = {}
    for spec in specs:
        name, path = spec.split("=", 1)
        out.setdefault(name, [])
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out[name].append(json.loads(line))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", nargs="+", required=True)
    ap.add_argument("--validate", nargs="*", default=[])
    ap.add_argument("--min-theft", type=float, default=90.0)
    ap.add_argument("--window", type=float, default=3.0)
    a = ap.parse_args()
    tune, val = load(a.tune), load(a.validate) if a.validate else {}

    base = dict(K=2, thr=0.50, T=0.0, window=a.window)
    print("CURRENT", base, "tune", rates(tune, **base), "validate", rates(val, **base) if val else "-")
    results = []
    for K, thr, T in itertools.product((2, 3, 4), (0.50, 0.55, 0.60, 0.65, 0.70), (0.0, 0.30, 0.40, 0.50)):
        kw = dict(K=K, thr=thr, T=T, window=a.window)
        r = rates(tune, **kw)
        results.append((kw, r))
    ok = [(kw, r) for kw, r in results if r.get("theft", 0.0) >= a.min_theft]
    ok.sort(key=lambda x: (x[1].get("normal", 0.0) + x[1].get("see", 0.0), -x[1].get("theft", 0.0)))
    for kw, r in ok[:8]:
        print("CAND", kw, "tune", r, "validate", rates(val, **kw) if val else "-")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
