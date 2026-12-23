"""Unit tests for alert_decision: trigger priority, zone gates, temporal confirmation, alarm level, pacing."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from alert_decision import (
    CameraPacer,
    DecisionInputs,
    SustainedScore,
    alert_level,
    phone_escalation,
    select_trigger,
    temporal_confirm,
)
from body_intake_rule import ShopCropRuleState

QUIET = DecisionInputs(
    now=10.0, s_score=0.0, n_score=0.0, s_peak=0.0, shop_ema=0.0, hist_len=0, t_shop=0.0, t_place=0.0,
    mm_p=None, mm_thr=0.63, veto_placing=False, rule_alert=False, bag_alert=False, skel_prob=0.0,
    skel_hard_neg=False, run_shop_now=False, cooldown_ok=True, phone_ok=True, own_ok=True, in_cashier=False,
    near_shelf=True, sensitivity=0.65, conf_t=0.60,
)


def test_quiet_person_raises_nothing() -> None:
    assert select_trigger(QUIET, ShopCropRuleState()) == ""


def test_trigger_priority_pose_before_bag_before_visual() -> None:
    crop = ShopCropRuleState()
    both = replace(QUIET, rule_alert=True, bag_alert=True)
    assert select_trigger(both, crop) == "pose_rule"
    assert select_trigger(replace(QUIET, bag_alert=True), crop) == "bag_rule"


def test_visual_hit_needs_three_consecutive_crop_hits() -> None:
    crop = ShopCropRuleState()
    hit = replace(QUIET, run_shop_now=True, s_score=0.55, n_score=0.10)
    assert [select_trigger(hit, crop) for _ in range(3)] == ["", "", "visual_hit"]


def test_zone_and_suppression_gates_block_alerts() -> None:
    crop = ShopCropRuleState()
    pose = replace(QUIET, rule_alert=True)
    for blocked in (
        replace(pose, in_cashier=True),
        replace(pose, near_shelf=False),
        replace(pose, phone_ok=False),
        replace(pose, cooldown_ok=False),
        replace(pose, skel_hard_neg=True),
        replace(pose, t_place=0.7),  # placing back, weak crop + temporal theft score
    ):
        assert select_trigger(blocked, crop) == ""


def test_multimodal_needs_own_item_window_clear() -> None:
    mm = replace(QUIET, mm_p=0.90, t_shop=0.80)
    assert select_trigger(mm, ShopCropRuleState()) == "multimodal"
    assert select_trigger(replace(mm, own_ok=False), ShopCropRuleState()) == ""


def test_temporal_confirmation_holds_then_confirms_within_three_seconds() -> None:
    weak = replace(QUIET, t_shop=0.30)
    held = temporal_confirm(weak, "pose_rule", 0.80, None)
    assert held.trigger == "" and held.pending == {"t": 10.0, "conf": 0.80, "trigger": "pose_rule"}

    later = replace(QUIET, now=12.0, t_shop=0.70)
    done = temporal_confirm(later, "", 0.0, held.pending, adjust_score=lambda x: x)
    assert done.trigger == "pose_rule+temporal" and done.pending is None and done.conf == 0.80

    expired = temporal_confirm(replace(later, now=13.5), "", 0.0, held.pending)
    assert expired.trigger == "" and expired.pending is None


def test_strong_visual_consensus_survives_an_earlier_put_back() -> None:
    # UCF Shoplifting034 at 175 s: item put back first, then another one pocketed.
    seen = replace(QUIET, s_peak=0.79, shop_ema=0.76, t_shop=0.41, t_place=0.36)
    assert temporal_confirm(seen, "visual_sustained", 0.8, None).trigger == "visual_sustained"
    for weaker in (replace(seen, t_place=0.60), replace(seen, t_shop=0.39), replace(seen, s_peak=0.70), replace(seen, n_score=0.25)):
        assert temporal_confirm(weaker, "visual_sustained", 0.8, None).trigger == ""


def test_multimodal_and_eco_skip_confirmation() -> None:
    assert temporal_confirm(QUIET, "multimodal", 0.9, None).trigger == "multimodal"
    assert temporal_confirm(replace(QUIET, conf_t=None), "visual_hit", 0.9, None).trigger == "visual_hit"


def test_phone_alarm_needs_sustained_temporal_evidence() -> None:
    sustained = {"t_mean": 0.75, "t_checks": 2}
    for trigger in ("bag_rule", "multimodal", "visual_hit", "pose_rule+temporal"):
        assert alert_level(trigger, {"t_shop": 0.95, "s_peak": 0.9, "mm_prob": 0.95}, 0.60) == "suspect"
        assert alert_level(trigger, sustained, 0.60) == "alarm"
    assert alert_level("multimodal", {"t_mean": 0.75, "t_checks": 1}, 0.60) == "suspect"  # one check is not sustained
    assert alert_level("multimodal", sustained, 0.65) == "suspect"  # stricter store calibration raises the bar
    assert alert_level("exit_without_checkout", {}, 0.60) == "alarm"


def test_two_model_mean_uses_its_own_phone_threshold() -> None:
    feats = {"t_mean": 0.65, "t_checks": 2}
    assert alert_level("multimodal", feats, 0.60) == "suspect"
    assert alert_level("multimodal", {**feats, "t_dual": 1.0}, 0.60) == "alarm"
    assert phone_escalation(replace(QUIET, t_mean=0.65, t_checks=2, t_dual=True), -1e9)


def test_eco_profile_without_temporal_model_keeps_bag_and_multimodal_alarms() -> None:
    assert alert_level("bag_rule", {}, None) == "alarm"
    assert alert_level("multimodal", {}, None) == "alarm"
    assert alert_level("visual_hit", {"s_peak": 0.9, "t_shop": 0.9}, None) == "suspect"


def test_sustained_score_averages_distinct_checks_in_the_window() -> None:
    s = SustainedScore()
    assert s.update(0.0, 0.0) == (0.0, 0)  # temporal model has not run yet
    s.update(1.0, 0.8)
    assert s.update(1.2, 0.8) == (0.8, 1)  # cached verdict is the same check
    mean, n = s.update(3.0, 0.6)
    assert abs(mean - 0.7) < 1e-9 and n == 2
    assert s.update(20.0, 0.6) == (0.6, 1)
    assert s.update(30.0, 0.8) == (0.8, 1)  # old score of a restored track does not dilute new evidence
    assert s.update(2.0, 0.9) == (0.9, 1)  # clock went back: fresh start


def test_phone_escalation_ignores_panel_cooldown_but_keeps_gates() -> None:
    hot = replace(QUIET, now=100.0, t_mean=0.78, t_checks=3, cooldown_ok=False)
    assert phone_escalation(hot, -1e9)
    assert not phone_escalation(hot, 85.0)  # same person already rang the phone
    for blocked in (replace(hot, in_cashier=True), replace(hot, phone_ok=False), replace(hot, near_shelf=False),
                    replace(hot, t_checks=1), replace(hot, conf_t=None)):
        assert not phone_escalation(blocked, -1e9)


def test_camera_pacer_limits_phone_alarms_and_merges_alerts() -> None:
    p = CameraPacer()
    assert p.pace("kasa", "alarm", 100.0) == "alarm"
    assert p.pace("kasa", "alarm", 130.0) == "suspect"  # second alarm within a minute goes to the panel
    assert p.pace("kasa", "suspect", 135.0) is None  # same incident
    assert p.pace("reyon", "alarm", 131.0) == "alarm"  # other camera is independent
    assert p.pace("kasa", "alarm", 50.0) == "alarm"  # clock went back: fresh start
