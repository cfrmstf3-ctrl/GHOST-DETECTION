"""Unit tests for alert_decision: trigger priority, zone gates, temporal confirmation, alarm level, pacing."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from alert_decision import (
    CameraPacer,
    DecisionInputs,
    alert_level,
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


def test_alert_level_needs_two_cues_for_phone_alarm() -> None:
    assert alert_level("bag_rule", {}, 0.60) == "alarm"
    assert alert_level("visual_hit", {"s_peak": 0.6}, 0.60) == "suspect"
    assert alert_level("visual_hit", {"s_peak": 0.6, "t_shop": 0.7}, 0.60) == "alarm"
    assert alert_level("pose_rule+temporal", {"t_shop": 0.7}, 0.60) == "alarm"
    assert alert_level("visual_hit", {"s_peak": 0.9, "t_shop": 0.9}, None) == "suspect"


def test_multimodal_phone_alarm_needs_ensemble_and_temporal_agreement() -> None:
    assert alert_level("multimodal", {"mm_prob": 0.85, "t_shop": 0.78}, 0.60) == "alarm"
    assert alert_level("multimodal", {"mm_prob": 0.85, "t_shop": 0.65}, 0.60) == "suspect"
    assert alert_level("multimodal", {"mm_prob": 0.76, "t_shop": 0.90, "s_peak": 0.9}, 0.60) == "suspect"


def test_camera_pacer_limits_phone_alarms_and_merges_alerts() -> None:
    p = CameraPacer()
    assert p.pace("kasa", "alarm", 100.0) == "alarm"
    assert p.pace("kasa", "alarm", 130.0) == "suspect"  # second alarm within a minute goes to the panel
    assert p.pace("kasa", "suspect", 135.0) is None  # same incident
    assert p.pace("reyon", "alarm", 131.0) == "alarm"  # other camera is independent
    assert p.pace("kasa", "alarm", 50.0) == "alarm"  # clock went back: fresh start
