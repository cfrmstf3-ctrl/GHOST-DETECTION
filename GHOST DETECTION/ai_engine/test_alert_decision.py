"""Unit tests for alert_decision: trigger priority, zone gates, temporal confirmation, alarm level, pacing."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from alert_decision import (
    REARM_GAP_SEC,
    ActWatch,
    CameraPacer,
    DecisionInputs,
    NoteBudget,
    PersistentCue,
    SustainedScore,
    alert_level,
    covered_share,
    harmless,
    phone_escalation,
    select_trigger,
    temporal_confirm,
)
from body_intake_rule import INSERT_MERGE_SEC, ShopCropRuleState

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
        replace(pose, near_shelf=False, conf_t=None),  # eco: no temporal model to confirm it away from the shelf
        replace(pose, phone_ok=False),
        replace(pose, cooldown_ok=False),
        replace(pose, skel_hard_neg=True),
        replace(pose, t_place=0.7),  # placing back, weak crop + temporal theft score
    ):
        assert select_trigger(blocked, crop) == ""


def test_person_away_from_drawn_shelf_still_alerts_once_the_video_model_agrees() -> None:
    away = replace(QUIET, rule_alert=True, near_shelf=False)
    assert select_trigger(away, ShopCropRuleState()) == "pose_rule"
    assert temporal_confirm(away, "pose_rule", 0.8, None).trigger == ""
    assert temporal_confirm(replace(away, t_shop=0.70), "pose_rule", 0.8, None).trigger == "pose_rule"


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
    for blocked in (replace(hot, in_cashier=True), replace(hot, phone_ok=False), replace(hot, near_shelf=False, conf_t=None),
                    replace(hot, t_checks=1), replace(hot, conf_t=None)):
        assert not phone_escalation(blocked, -1e9)


def test_camera_pacer_limits_phone_alarms_and_merges_alerts() -> None:
    p = CameraPacer()
    assert p.pace("kasa", "alarm", 100.0) == "alarm"
    assert p.pace("kasa", "alarm", 130.0) == "suspect"  # second alarm within a minute goes to the panel
    assert p.pace("kasa", "suspect", 135.0) is None  # same incident
    assert p.pace("reyon", "alarm", 131.0) == "alarm"  # other camera is independent
    assert p.pace("kasa", "alarm", 50.0) == "alarm"  # clock went back: fresh start


def test_lasting_bag_cue_without_temporal_confirmation_reaches_the_panel_only() -> None:
    cue = PersistentCue()
    bag = replace(QUIET, bag_alert=True, t_shop=0.10)
    got = [cue.update(replace(bag, now=10.0 + 0.2 * i), "bag_rule") for i in range(7)]
    assert got[:5] == [""] * 5 and "bag_persistent" in got[5:]
    assert alert_level("bag_persistent", {"t_mean": 0.10, "t_checks": 3}, 0.60) == "suspect"
    short = PersistentCue()
    assert all(short.update(replace(bag, now=20.0 + 0.05 * i), "bag_rule") == "" for i in range(10))  # half a second


def test_lasting_cue_repeats_at_most_once_a_minute() -> None:
    cue = PersistentCue()
    lean = replace(QUIET, mm_p=0.70, t_shop=0.55)
    fired = [t for t in range(0, 150, 5) if cue.update(replace(lean, now=float(t)), "")]
    assert fired == [0, 60, 120]
    assert cue.update(replace(lean, now=1.0), "") == "multimodal_lean"  # new video: clock restarted


def _notes(ema_at, seconds: float, looks: int = 5):
    """One person whose crop score average follows `ema_at(t)`; returns the times of the notes, like the live chain."""
    cue, acts, fired = PersistentCue(), ActWatch(), []
    for i in range(int(seconds * looks)):
        t = 100.0 + i / looks
        ema = ema_at(i / looks)
        inp = replace(QUIET, now=t, s_peak=0.80, shop_ema=ema, height_frac=0.97, hand_there=True)
        acts.update(inp)
        if cue.update(inp, "visual_sustained" if ema >= 0.42 else "", acts.again(t)):
            fired.append(round(t - 100.0, 1))
            acts.reported(t)
    return fired


def test_next_act_of_the_same_person_is_reported_again() -> None:
    # The owner put the item in the pocket again right after the first catch: nothing came for a whole minute.
    assert _notes(lambda t: 0.65 if t % 8.0 < 5.0 else 0.20, 31.0) == [0.2, 8.2, 16.2, 24.2]
    # Still the same act: the score stays up, trembles around its limit, or comes back while the first clip records.
    assert _notes(lambda t: 0.65, 50.0) == [0.2]
    assert _notes(lambda t: 0.58 if round(t * 5) % 2 else 0.41, 50.0) == [0.6]
    assert _notes(lambda t: 0.20 if 1.0 < t < 2.5 else 0.65, 4.8) == [0.2]


def test_waiting_times_cover_only_the_reported_act() -> None:
    acts = ActWatch()
    assert acts.ready(10.0, -1e9, 20.0)
    acts.reported(10.0)
    busy = replace(QUIET, mm_p=0.55, t_shop=0.45)  # both video models still close to their limits
    for t in (11.0, 14.0, 17.0):
        acts.update(replace(busy, now=t))
    assert not acts.ready(17.0, 10.0, 20.0) and acts.ready(30.0, 10.0, 20.0)
    for t in (17.2, 17.9):
        acts.update(replace(QUIET, now=t))
    assert acts.ready(18.0, 10.0, 20.0)
    acts.reported(18.0)
    acts.update(replace(QUIET, now=18.2, bag_now=True))
    acts.update(replace(QUIET, now=19.5, bag_now=True))
    assert not acts.over  # the hand is still at the bag
    acts.update(replace(QUIET, now=3.0))
    assert acts.ready(3.0, -1e9, 20.0) and acts.over  # new video: clock restarted


def test_new_act_merges_only_while_the_first_clip_records() -> None:
    p = CameraPacer()
    assert p.pace("kasa", "suspect", 100.0) == "suspect"
    assert p.pace("kasa", "suspect", 104.0, REARM_GAP_SEC) is None
    assert p.pace("kasa", "suspect", 106.0) is None
    assert p.pace("kasa", "suspect", 106.0, REARM_GAP_SEC) == "suspect"
    assert p.pace("kasa", "suspect", 107.5, INSERT_MERGE_SEC) is None
    assert p.pace("kasa", "suspect", 108.5, INSERT_MERGE_SEC) == "suspect"  # the hand goes in after an early note


def test_uncertain_notes_reach_the_phone_at_once_but_not_all_day_long() -> None:
    budget = NoteBudget()
    assert [budget.take("kasa", 100.0 + 4.0 * i) for i in range(20)] == list(range(29, 9, -1))  # twenty acts in a row
    hour = [budget.take("reyon", 100.0 + 12.0 * i) for i in range(300)]  # a crowded camera: five a minute
    assert all(x >= 0 for x in hour[:30]) and hour.count(0) >= 1
    assert 55 <= sum(x >= 0 for x in hour) <= 60
    assert budget.take("reyon", 100.0 + 3600.0 * 3) == 29  # quiet again


def test_lasting_visual_cue_must_be_strong() -> None:
    weak = replace(QUIET, s_peak=0.62, shop_ema=0.50, height_frac=0.95)
    strong = replace(weak, s_peak=0.75, shop_ema=0.60)
    strong = replace(strong, hand_there=True)
    distant, no_hand = replace(strong, height_frac=0.70), replace(strong, hand_there=False)
    for inp, want in ((weak, ""), (strong, "visual_persistent"), (distant, ""), (no_hand, "")):
        cue = PersistentCue()
        cue.update(inp, "visual_sustained")
        assert cue.update(replace(inp, now=10.4), "visual_hit") == want


def test_the_hand_may_be_seen_inside_a_moment_after_the_crop_model_was_sure() -> None:
    # Owner's desk camera, 2026-12-24 10:44: a black packet goes into black trousers. Once it is gone the average drops at once.
    sure = replace(QUIET, s_peak=0.75, shop_ema=0.65, height_frac=0.98)
    inside = replace(sure, shop_ema=0.43, hand_there=True)
    for change, wait, want in (
        ({}, 0.25, "visual_persistent"), ({}, 0.9, "visual_persistent"), ({}, 1.3, ""), ({"hand_there": False}, 0.25, ""),
        ({"covered": 0.5}, 0.25, ""), ({"empty_hands": True}, 0.25, ""), ({"t_place": 0.65}, 0.25, ""), ({"height_frac": 0.7}, 0.25, "visual_persistent"),
    ):
        cue = PersistentCue()
        assert not any(cue.update(replace(sure, now=10.0 + 0.2 * k), "visual_sustained") for k in range(5))
        assert cue.update(replace(inside, now=10.8 + wait, **change), "visual_hit") == want, (change, wait)
    cue = PersistentCue()
    weak = replace(sure, shop_ema=0.50)  # never sure: the hand alone is not enough
    assert not any(cue.update(replace(weak, now=10.0 + 0.2 * k, hand_there=k > 2), "visual_hit") for k in range(6))
    cue.update(replace(sure, now=12.0), "visual_hit")
    assert not cue.update(replace(inside, now=3.0), "visual_hit") and cue.last_sure == float("-inf")  # another video


def test_a_sure_crop_model_without_a_hand_inside_is_only_a_doubt() -> None:
    """Nothing is reported for it, but the AI may watch the clip (`clip_ai`)."""
    sure = replace(QUIET, s_peak=0.75, shop_ema=0.60, height_frac=0.95)
    for change, doubt in (
        ({}, True), ({"hand_there": True}, False), ({"only_approach": True}, False), ({"shop_ema": 0.50}, False),
        ({"s_peak": 0.65}, False), ({"height_frac": 0.70}, False), ({"covered": 0.5}, False),
    ):
        cue = PersistentCue()
        assert not cue.update(replace(sure, **change), "visual_sustained") and not cue.doubt  # one look is not enough
        assert bool(cue.update(replace(sure, now=10.4, **change), "visual_hit")) is ("hand_there" in change)
        assert cue.doubt is doubt, change
        assert not cue.update(replace(sure, now=10.6, **change), "") and not cue.doubt  # nothing to be seen at this look
    for since, doubt in ((30.0, False), (70.0, True)):  # a note about this person has just gone out, or that is long ago
        cue = PersistentCue(last_fired=10.0)
        cue.update(replace(sure, now=10.0 + since), "visual_sustained")
        assert not cue.update(replace(sure, now=10.4 + since), "visual_hit") and cue.doubt is doubt, since


def test_a_hand_that_stays_inside_is_a_cue_of_its_own() -> None:
    """No single look has to be the right one: two models see a theft, and for three seconds the hand is where things disappear."""
    stays = replace(QUIET, s_peak=0.68, shop_ema=0.57, skel_prob=0.45, height_frac=0.95, hand_there=True)

    def says(every=0.2, seconds=4.0, at_look=lambda k: {}, **change):
        cue = PersistentCue()
        return [cue.update(replace(stays, **{"now": 10.0 + every * k, **change, **at_look(k)}), "") for k in range(round(seconds / every))]

    said = says()
    assert said.index("hand_stays") * 0.2 >= 2.4 and sum(map(bool, said)) == 1  # not before it has lasted, and one note for it
    assert any(says(every=0.32)) and not any(says(every=0.5))  # a slow computer, and one that sees next to nothing
    assert any(says(at_look=lambda k: {"hand_there": k % 5 != 0})) and not any(says(at_look=lambda k: {"hand_there": k % 2 == 0}))
    for change in (
        {"s_peak": 0.60}, {"shop_ema": 0.50}, {"skel_prob": 0.30}, {"height_frac": 0.70}, {"covered": 0.5}, {"phone_ok": False},
        {"in_cashier": True}, {"skel_hard_neg": True}, {"cooldown_ok": False}, {"t_place": 0.65}, {"conf_t": None},
    ):
        assert not any(says(**change)), change
    assert not any(says(at_look=lambda k: {"empty_hands": k == 9}))  # nothing in the hand, seen in the middle of it
    # A hand that only moves about in the pocket looks to the skeleton like one that brings back something of their own. Whether
    # it is their own, the hands tell before the note goes out (`harmless`).
    assert any(says(own_ok=False)) and any(says(at_look=lambda k: {"own_ok": k < 9})) and harmless(stays, "own")


def test_crop_only_note_needs_a_picture_of_one_person() -> None:
    # Owner's desk camera, 2026-12-23 14:35: somebody walked past behind the person sitting in front
    behind, in_front = (11, 9, 335, 459), (39, 179, 486, 478)
    assert 0.55 < covered_share(behind, [in_front]) < 0.60
    assert covered_share(behind, []) == covered_share(behind, [(400, 0, 600, 480)]) == 0.0
    alone = replace(QUIET, s_peak=0.77, shop_ema=0.62, height_frac=0.94, hand_there=True)
    shared = replace(alone, covered=covered_share(behind, [in_front]))
    cue = PersistentCue()
    assert not any(cue.update(replace(shared, now=10.0 + 0.2 * k), "visual_sustained") for k in range(15))
    # The scores still come from the shared picture right after the two moved apart ...
    assert not any(cue.update(replace(alone, now=13.0 + 0.2 * k), "visual_sustained") for k in range(14))
    # ... a cue that goes on afterwards counts, and so does everything else in between
    assert cue.update(replace(alone, now=16.0), "visual_hit") == "visual_persistent"
    lean = replace(shared, mm_p=0.70, t_shop=0.55)
    assert PersistentCue().update(lean, "") == "multimodal_lean"


def test_lasting_cue_keeps_zone_eco_and_put_back_gates() -> None:
    strong = replace(QUIET, s_peak=0.75, shop_ema=0.60, height_frac=0.95, hand_there=True)
    lean = replace(QUIET, mm_p=0.70, t_shop=0.55)
    assert PersistentCue().update(lean, "") == "multimodal_lean"
    for change in ({"near_shelf": False}, {"conf_t": None}, {"t_place": 0.65}):
        cue = PersistentCue()
        cue.update(replace(strong, **change), "visual_sustained")
        assert cue.update(replace(strong, now=10.4, **change), "visual_sustained") == ""
        assert PersistentCue().update(replace(lean, **change), "") == ""
    for change in ({"cooldown_ok": False}, {"phone_ok": False}, {"own_ok": False}, {"in_cashier": True}):
        assert PersistentCue().update(replace(lean, **change), "") == ""
