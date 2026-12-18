"""Tune the alarm/suspect split on alert features from eval_false_alarms.py JSONL.

A clip "rings" if at least one of its alerts is alarm-level. Reports, per rule, the share of
theft / normal / see clips that ring (phone push) and that alert at all (panel).
Mirrors ShopliftingDetector._alert_level. Tune on one half of the clips, confirm on the other:
  python tune_alert_levels.py AUDIT_DIR first    (AUDIT_DIR holds normal/theft/see .jsonl)
  python tune_alert_levels.py AUDIT_DIR second
"""
import itertools
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
part = sys.argv[2] if len(sys.argv) > 2 else "all"
groups = {}
for g in ("normal", "theft", "see"):
    f = d / f"{g}.jsonl"
    if not f.is_file():
        continue
    rows = [json.loads(l) for l in f.open() if l.strip()]
    if part == "first":
        rows = rows[:30]
    elif part == "second":
        rows = rows[30:]
    groups[g] = rows


def is_alarm(f, conf_t, dt, sp, sk, need):
    trig = str(f.get("trigger", ""))
    if trig in ("exit_without_checkout", "multimodal") or trig.startswith("bag_rule"):
        return True
    cues = sum((
        float(f.get("t_shop", 0)) >= conf_t + dt,
        float(f.get("s_peak", 0)) >= sp,
        trig.startswith("pose_rule"),
        float(f.get("skel_prob", 0)) >= sk,
    ))
    return cues >= need


def rates(**kw):
    out = {}
    for g, rows in groups.items():
        ring = sum(any(is_alarm(f, **kw) for f in r.get("alert_features", [])) for r in rows)
        out[g] = round(100.0 * ring / max(1, len(rows)), 1)
    return out


panel = {g: round(100.0 * sum(bool(r["alerts"]) for r in rows) / max(1, len(rows)), 1) for g, rows in groups.items()}
print("panel (any alert)", panel, {g: len(r) for g, r in groups.items()})
print("CURRENT", rates(conf_t=0.6, dt=0.05, sp=0.50, sk=0.70, need=2))
res = []
for dt, sp, sk, need in itertools.product((0.05, 0.10, 0.15, 0.20, 0.25), (0.5, 0.6, 0.7, 0.8, 0.9), (0.5, 0.6, 0.7), (1, 2)):
    kw = dict(conf_t=0.6, dt=dt, sp=sp, sk=sk, need=need)
    res.append((kw, rates(**kw)))
res = [x for x in res if x[1].get("theft", 0) >= 70]
res.sort(key=lambda x: (x[1].get("normal", 0) + x[1].get("see", 0), -x[1].get("theft", 0)))
for kw, r in res[:12]:
    print(kw, r)
