#!/usr/bin/env python3
"""`ucf_live_audit.py --trace` çıktısındaki kişi başı karar girdilerini canlı motorun karar koduyla
(`ai_engine/alert_decision.py`) yeniden oynatır; kural değişikliklerini dakikalar içinde ölçer.

Önce sadakat kontrolü yapılır: değişiklik yapılmamış oynatma, canlı motorun gerçekten verdiği uyarıları
ne kadar yeniden üretiyor? Ardından `VARIANTS` içindeki kural adayları ayar kümesinde karşılaştırılır.

Kullanım:
  python replay_alert_rules.py cache/ucf_live_tune_base.jsonl              # sadakat + aday tablosu
  python replay_alert_rules.py cache/ucf_live_tune_base.jsonl --variant X  # tek aday, video ayrıntısı
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Optional

NIGHT = Path(__file__).resolve().parent
sys.path.insert(0, str(NIGHT.parent / "GHOST DETECTION" / "ai_engine"))
sys.path.insert(0, str(NIGHT))

import alert_decision as AD  # noqa: E402
from body_intake_rule import ShopCropRuleState  # noqa: E402
from ucf_live_audit import score_rows  # noqa: E402

COOLDOWN_SEC = 20.0  # eval_false_alarms.Auditor: cooldown_seconds=20
CONF_T = 0.60  # sensitivity 0.65, fresh calibrator (offset 0)


def to_inputs(e: dict) -> AD.DecisionInputs:
    """Trace satırı -> DecisionInputs. Yeni biçim alanları birebir taşır; eski biçim (gate/own_ok) yaklaşık çevrilir."""
    if "cooldown_ok" in e:
        keys = AD.DecisionInputs.__dataclass_fields__
        return AD.DecisionInputs(**{k: e[k] for k in keys if k in e})  # eski izlerde t_mean/t_checks yok
    t_place, s, t_shop = float(e["t_place"]), float(e["s"]), float(e["t_shop"])
    placing = t_place >= 0.60 and s < 0.48 and t_shop < 0.32
    return AD.DecisionInputs(
        now=float(e["t"]), s_score=s, n_score=float(e["n"]), s_peak=float(e["s_peak"]), shop_ema=float(e["ema"]),
        hist_len=int(e["hist"]), t_shop=t_shop, t_place=t_place, mm_p=float(e["mm"]) or None,
        mm_thr=float(e["mm_thr"]) - 0.02, veto_placing=False, rule_alert=bool(e["rule"]), bag_alert=bool(e["bag"]),
        skel_prob=float(e["skel"]), skel_hard_neg=bool(not e["gate"] and not placing), run_shop_now=bool(e["run_shop"]),
        cooldown_ok=True, phone_ok=True, own_ok=bool(e["own_ok"]), in_cashier=False, near_shelf=True,
        sensitivity=0.65, conf_t=CONF_T,
    )


class Rules:
    """Canlı kural zinciri; adaylar bu sınıfın yöntemlerini ezer."""

    def trigger(self, inp: AD.DecisionInputs, crop: ShopCropRuleState) -> str:
        return AD.select_trigger(inp, crop)

    def confirm(self, inp: AD.DecisionInputs, trig: str, pending: Optional[dict]) -> AD.ConfirmResult:
        return AD.temporal_confirm(inp, trig, 0.0, pending)

    def level(self, trig: str, inp: AD.DecisionInputs) -> str:
        feats = {"t_shop": inp.t_shop, "s_peak": inp.s_peak, "skel_prob": inp.skel_prob, "mm_prob": inp.mm_p or 0.0,
                 "t_mean": inp.t_mean, "t_checks": inp.t_checks, "t_dual": inp.t_dual}
        return AD.alert_level(trig, feats, inp.conf_t)

    def escalate(self, inp: AD.DecisionInputs, last_alarm: float) -> bool:
        return AD.phone_escalation(inp, last_alarm)

    def pacer(self) -> AD.CameraPacer:
        return AD.CameraPacer()


def replay_video(row: dict, rules: Rules) -> dict:
    crops: Dict[int, ShopCropRuleState] = {}
    pending: Dict[int, Optional[dict]] = {}
    last_alert: Dict[int, float] = {}
    last_alarm: Dict[int, float] = {}
    sustained: Dict[int, AD.SustainedScore] = {}
    pacer = rules.pacer()
    secs: List[float] = []
    levels: List[str] = []
    trigs: List[str] = []
    for e in row["trace"]:
        tid = int(e["tid"])
        inp = to_inputs(e)
        # Bekleme süresi oynatılan kuralın kendi uyarılarından hesaplanır, izdeki eski kuraldan değil.
        t_mean, t_checks = sustained.setdefault(tid, AD.SustainedScore()).update(inp.now, inp.t_shop)
        inp = replace(inp, cooldown_ok=(inp.now - last_alert.get(tid, -1e9)) >= COOLDOWN_SEC, t_mean=t_mean, t_checks=t_checks)
        crop = crops.setdefault(tid, ShopCropRuleState())
        res = rules.confirm(inp, rules.trigger(inp, crop), pending.get(tid))
        pending[tid] = res.pending
        trig = res.trigger or (AD.SUSTAINED_TRIGGER if rules.escalate(inp, last_alarm.get(tid, -1e9)) else "")
        if not trig:
            continue
        last_alert[tid] = inp.now
        crop.reset()
        lv = pacer.pace("cam", rules.level(trig, inp), inp.now)
        if lv == "alarm":
            last_alarm[tid] = inp.now
        if lv is not None:
            secs.append(inp.now)
            levels.append(lv)
            trigs.append(trig)
    return {**row, "alert_secs": secs, "levels": levels, "triggers": trigs, "alerts": len(secs)}


# ---------------------------------------------------------------- kural adayları
class NoVisualAlone(Rules):
    """Kırpıntı YOLO (gerçek CCTV'de AUC ~0,5) tek başına uyarı açamaz; zamansal model de en az conf_t demeli."""

    def trigger(self, inp, crop):
        t = super().trigger(inp, crop)
        return "" if t in ("visual_hit", "visual_sustained") and inp.t_shop < (inp.conf_t or 0.6) else t


class StrictMultimodalAlarm(Rules):
    """Multimodal tetik telefon alarmına ancak zamansal model de güçlüyse yükselir."""

    def __init__(self, t_min: float = 0.72, mm_min: float = 0.80) -> None:
        self.t_min, self.mm_min = t_min, mm_min

    def level(self, trig, inp):
        lv = super().level(trig, inp)
        if trig == "multimodal" and lv == "alarm" and not (inp.t_shop >= self.t_min and (inp.mm_p or 0.0) >= self.mm_min):
            return "suspect"
        return lv


class NoCropCue(Rules):
    """Kırpıntı YOLO tepe skoru (gerçek CCTV'de yanlış tetiklerde daha yüksek) alarm seviyesinde kanıt sayılmaz."""

    def level(self, trig, inp):
        return super().level(trig, replace(inp, s_peak=0.0))


class NoCropCueStrictMM(StrictMultimodalAlarm):
    def level(self, trig, inp):
        return super().level(trig, replace(inp, s_peak=0.0))


class MergeWindow(StrictMultimodalAlarm):
    """Sıkı multimodal alarm + aynı kameradaki panel uyarılarını daha geniş pencerede tek olayda birleştir."""

    def __init__(self, merge_sec: float) -> None:
        super().__init__(0.72, 0.80)
        self.merge_sec = merge_sec

    def pacer(self):
        return AD.CameraPacer(alert_merge_sec=self.merge_sec)


VARIANTS: Dict[str, Callable[[], Rules]] = {
    "canli": Rules,
    "gorsel_tek_basina_yok": NoVisualAlone,
    "mm_alarm_siki_0.72_0.80": lambda: StrictMultimodalAlarm(0.72, 0.80),
    "mm_alarm_siki_0.80_0.85": lambda: StrictMultimodalAlarm(0.80, 0.85),
    "kirpinti_kanit_degil": NoCropCue,
    "kirpinti_yok+mm_0.72_0.80": lambda: NoCropCueStrictMM(0.72, 0.80),
    "kirpinti_yok+mm_0.75_0.80": lambda: NoCropCueStrictMM(0.75, 0.80),
    "kirpinti_yok+mm_0.78_0.82": lambda: NoCropCueStrictMM(0.78, 0.82),
    "mm_0.72_0.80+birlestir_20sn": lambda: MergeWindow(20.0),
    "mm_0.72_0.80+birlestir_30sn": lambda: MergeWindow(30.0),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", type=Path, nargs="+")
    ap.add_argument("--variant")
    a = ap.parse_args()
    rows = [json.loads(line) for p in a.jsonl for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r.get("trace") is not None]
    live = score_rows(rows)
    rep = replay_video_set(rows, Rules())
    same = sum(sorted(r["alert_secs"]) == sorted(x["alert_secs"]) for r, x in zip(rows, rep))
    print(f"sadakat: {same}/{len(rows)} videoda uyarı zamanları birebir | canlı {live['olay_yakalama']} "
          f"FA/sa {live['yanlis_alarm_saat_basi']} | oynatma {score_rows(rep)['olay_yakalama']} FA/sa {score_rows(rep)['yanlis_alarm_saat_basi']}")
    names = [a.variant] if a.variant else list(VARIANTS)
    for name in names:
        out = replay_video_set(rows, VARIANTS[name]())
        al, anyl = score_rows(out), score_rows(out, alarm_only=False)
        print(f"{name:28s} alarm: yakalama {al['olay_yakalama']:>6s} FA/sa {al['yanlis_alarm_saat_basi']:6.2f} | "
              f"tüm uyarı: yakalama {anyl['olay_yakalama']:>6s} FA/sa {anyl['yanlis_alarm_saat_basi']:6.2f}")
        if a.variant:
            for r in out:
                print(f"  {r['video']:28s} olay={r['events']} alarmlar={[s for s, lv in zip(r['alert_secs'], r['levels']) if lv == 'alarm']}")


def replay_video_set(rows: list, rules: Rules) -> list:
    return [replay_video(r, rules) for r in rows]


if __name__ == "__main__":
    main()
