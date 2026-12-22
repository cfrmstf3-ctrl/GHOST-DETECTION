"""Per-person alert decision of the live pose pipeline (split out of `ShopliftingDetector._analyze_pose_model`).

Pure functions over explicit inputs, so the same code runs live and in offline trace replay
(`night_trainer/replay_alert_rules.py`); rule tuning cannot drift from what the engine does.

Order inside one person update:
  1. `select_trigger`      - first-stage cue (pose / bag / crop-YOLO / multimodal) behind the zone gates.
  2. (detector)            - confidence per trigger, exit-without-checkout fallback.
  3. `temporal_confirm`    - crop/pose/bag cues wait up to 3 s for the temporal video model to agree.
  4. `alert_level`         - 'alarm' (phone push) needs independent cues; otherwise a panel-only 'suspect'.
  5. `CameraPacer.pace`    - at most one phone alarm per camera per minute, nearby alerts merge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Protocol, Tuple

CAMERA_ALERT_MERGE_SEC = 10.0  # a non-alarm alert this close to the previous one on the camera is the same incident
CAMERA_ALARM_GAP_SEC = 60.0  # at most one phone push per camera per minute; later ones go to the panel
PENDING_CONFIRM_SEC = 3.0  # how long a first-stage cue waits for the temporal model
# `t_place` is the max over the last 8 temporal checks, so a person who first put an item back and then pockets
# one still carries the old put-back score. At or above this limit the put-back evidence blocks a crop/pose/bag cue.
# The visual-consensus path used 0.35 and dropped a real theft at 0.36 (UCF Shoplifting034, 175 s). UCF tune split
# replay (37 videos): 0.35 -> 0.60 adds no alert, phone or panel.
PLACING_CONFIRM_MAX = 0.60

# A multimodal trigger reaches the phone only when the ensemble AND the temporal video model are both sure;
# otherwise it stays a panel 'suspect'. On real UCF store CCTV the crop-YOLO peak is higher on false than on
# true multimodal triggers, so it no longer promotes them. Tuned on the UCF train-split audit
# (night_trainer/replay_alert_rules.py): phone false alarms/hour 23.8 -> 13.2, theft events with a phone alarm 8 -> 9 of 21.
MM_ALARM_MIN_PROB = 0.80
MM_ALARM_MIN_TEMPORAL = 0.72

# Triggers that already include the temporal video model and therefore skip the confirmation step.
CONFIRMABLE_TRIGGERS = ("pose_rule", "bag_rule", "visual_hit", "visual_sustained")


class _StreakState(Protocol):
    def update(self, shop_score: float, normal_score: float, threshold: float = ..., required_consecutive: int = ...) -> bool: ...


@dataclass
class DecisionInputs:
    """Everything the alert decision reads for one person at one analysed frame."""

    now: float
    s_score: float  # shoplifting/suspicious score of the 2x person crop at this frame (0 when not run)
    n_score: float  # 'normal' class score of the same crop
    s_peak: float  # max crop score over the recent history
    shop_ema: float  # EMA of the crop score
    hist_len: int  # number of crop scores in the history
    t_shop: float  # temporal video model P(shoplifting)
    t_place: float  # temporal video model P(placing back), recent max
    mm_p: Optional[float]  # multimodal ensemble probability (None = not available)
    mm_thr: float  # per-camera multimodal threshold
    veto_placing: bool
    rule_alert: bool  # body-intake pose rule fired
    bag_alert: bool  # wrist-in-bag concealment rule fired
    skel_prob: float  # skeleton model P(theft)
    skel_hard_neg: bool  # skeleton says phone use / own-item return
    run_shop_now: bool  # crop model ran on this frame
    cooldown_ok: bool  # per-person cooldown since the last alert elapsed
    phone_ok: bool  # not inside a phone-use suppression window
    own_ok: bool  # not inside an own-item-return suppression window
    in_cashier: bool
    near_shelf: bool
    sensitivity: float
    conf_t: Optional[float]  # temporal confirmation threshold (None = eco profile / no temporal model)

    def as_trace(self) -> Dict[str, Any]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def visual_thresholds(sensitivity: float) -> Tuple[float, float]:
    """(crop score, crop EMA) thresholds of the visual triggers for the configured sensitivity."""
    if sensitivity >= 0.75:
        return 0.44, 0.36
    if sensitivity <= 0.55:
        return 0.60, 0.50
    return 0.50, 0.42


def effective_mm_threshold(mm_thr: float) -> float:
    return min(0.86, mm_thr + 0.02)


def placing_block(inp: DecisionInputs) -> bool:
    return bool((inp.veto_placing or inp.t_place >= 0.60) and inp.s_score < 0.48 and inp.t_shop < 0.32)


def mm_confirmed(inp: DecisionInputs) -> bool:
    """Multimodal ensemble agrees strongly enough to raise an alert on its own."""
    if inp.mm_p is None:
        return False
    eff = effective_mm_threshold(inp.mm_thr)
    strong_thr = min(0.88, max(0.72, eff + 0.07))
    corrob_thr = min(0.86, max(0.68, eff + 0.03))
    strong_video = inp.mm_p >= strong_thr and inp.t_shop >= 0.64 and inp.t_place < 0.30
    corroborated = (
        inp.mm_p >= corrob_thr
        and inp.t_shop >= 0.56
        and inp.t_place < 0.30
        and (inp.s_peak >= 0.30 or inp.skel_prob >= 0.48 or inp.shop_ema >= 0.24)
    )
    return bool(strong_video or corroborated)


def select_trigger(inp: DecisionInputs, shop_crop: _StreakState) -> str:
    """First-stage trigger name, or '' for no alert. Updates the crop streak state like the live engine."""
    shop_thr, ema_thr = visual_thresholds(inp.sensitivity)
    visual_hit = False
    visual_sustained = False
    if inp.own_ok and inp.phone_ok and not inp.in_cashier and inp.near_shelf:
        if inp.run_shop_now:
            visual_hit = shop_crop.update(inp.s_score, inp.n_score, threshold=shop_thr, required_consecutive=3)
        visual_sustained = bool(
            inp.hist_len >= 2
            and inp.s_peak >= (shop_thr + 0.08)
            and inp.shop_ema >= ema_thr
            and inp.n_score < 0.25
        )
    gate = inp.cooldown_ok and inp.phone_ok and not inp.in_cashier and inp.near_shelf and not inp.skel_hard_neg and not placing_block(inp)
    if not gate:
        return ""
    if inp.rule_alert:
        return "pose_rule"
    if inp.bag_alert:
        return "bag_rule"
    if visual_hit or visual_sustained:
        return "visual_hit" if visual_hit else "visual_sustained"
    if mm_confirmed(inp) and inp.own_ok:
        return "multimodal"
    return ""


@dataclass
class ConfirmResult:
    trigger: str  # final trigger ('' = no alert this frame)
    conf: float  # confidence to report (pending confirmations keep the stronger of the two)
    pending: Optional[Dict[str, Any]]  # new pending state to store on the person


def temporal_confirm(
    inp: DecisionInputs,
    trigger: str,
    conf: float,
    pending: Optional[Dict[str, Any]],
    adjust_score=lambda x: x,
) -> ConfirmResult:
    """Hold crop/pose/bag cues until the temporal video model agrees (or a strong visual consensus)."""
    conf_t = inp.conf_t
    if trigger and conf_t is not None and trigger in CONFIRMABLE_TRIGGERS:
        strong_visual_consensus = (
            trigger in ("visual_hit", "visual_sustained")
            and inp.s_peak >= 0.75
            and inp.shop_ema >= 0.65
            and inp.n_score < 0.20
            and inp.t_shop >= max(0.38, conf_t - 0.20)
            and inp.t_place < PLACING_CONFIRM_MAX
        )
        if not ((inp.t_shop >= conf_t and inp.t_place < PLACING_CONFIRM_MAX) or strong_visual_consensus):
            if pending is None:
                pending = {"t": float(inp.now), "conf": float(conf), "trigger": trigger}
            return ConfirmResult("", conf, pending)
        return ConfirmResult(trigger, conf, None)
    if trigger:
        return ConfirmResult(trigger, conf, None)
    if pending is not None:
        if float(inp.now) - float(pending["t"]) > PENDING_CONFIRM_SEC:
            return ConfirmResult("", conf, None)
        if conf_t is not None and inp.t_shop >= conf_t and inp.t_place < PLACING_CONFIRM_MAX and inp.cooldown_ok:
            conf = max(float(pending["conf"]), float(adjust_score(float(inp.t_shop))))
            return ConfirmResult(f"{pending['trigger']}+temporal", conf, None)
    return ConfirmResult("", conf, pending)


def alert_level(trigger: str, feats: Dict[str, Any], conf_t: Optional[float]) -> str:
    """'alarm' (phone push) needs independent cues to agree; a single cue is a panel-only 'suspect'.

    Tuned with tune_alert_levels.py on eval_false_alarms.py alert features (60 normal / 60 theft
    clips, chosen on the first half, checked on the second): phone alarms normal 10%, theft 83%;
    panel (any level) normal 13%, theft 90%.
    """
    if trigger in ("exit_without_checkout",) or trigger.startswith("bag_rule"):
        return "alarm"
    if trigger == "multimodal":
        if "mm_prob" not in feats:
            return "alarm"
        sure = float(feats.get("mm_prob", 0.0)) >= MM_ALARM_MIN_PROB and float(feats.get("t_shop", 0.0)) >= MM_ALARM_MIN_TEMPORAL
        return "alarm" if sure else "suspect"
    if conf_t is None:
        return "suspect"
    cues = sum((
        float(feats.get("t_shop", 0.0)) >= conf_t + 0.05,
        float(feats.get("s_peak", 0.0)) >= 0.50,
        trigger.startswith("pose_rule"),
        float(feats.get("skel_prob", 0.0)) >= 0.70,
    ))
    return "alarm" if cues >= 2 else "suspect"


@dataclass
class CameraPacer:
    """Per-camera pacing; `pace` returns None when the alert merges into the previous one on the camera.

    A negative gap (clock went back: new video in the lab, camera reconnect) starts fresh.
    Replayed on real UCF store CCTV (21 normal / 12 theft clips): phone alarms per hour on normal footage
    68 -> 18, theft clips with an alert unchanged (7/12).
    """

    alert_merge_sec: float = CAMERA_ALERT_MERGE_SEC
    alarm_gap_sec: float = CAMERA_ALARM_GAP_SEC
    times: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    def pace(self, camera: str, level: str, now: float) -> Optional[str]:
        last_any, last_alarm = self.times.get(camera, (float("-inf"), float("-inf")))
        if level == "alarm" and 0.0 <= now - last_alarm < self.alarm_gap_sec:
            level = "suspect"
        if level != "alarm" and 0.0 <= now - last_any < self.alert_merge_sec:
            return None
        self.times[camera] = (now, now if level == "alarm" else last_alarm)
        return level

    def clear(self) -> None:
        self.times.clear()
