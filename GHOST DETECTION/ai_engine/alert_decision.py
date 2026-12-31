"""Per-person alert decision of the live pose pipeline (split out of `ShopliftingDetector._analyze_pose_model`).

Pure functions over explicit inputs, so the same code runs live and in offline trace replay
(`night_trainer/replay_alert_rules.py`); rule tuning cannot drift from what the engine does.

Order inside one person update:
  1. `select_trigger`      - first-stage cue (pose / bag / crop-YOLO / multimodal) behind the zone gates.
  2. (detector)            - confidence per trigger, exit-without-checkout fallback.
  3. `temporal_confirm`    - crop/pose/bag cues wait up to 3 s for the temporal video model to agree.
     `PersistentCue`       - a cue that lasts without that confirmation becomes a 'suspect' note; its `doubt` is worth
                             nothing alone, but the AI may watch the clip, and only if that is sure somebody is told.
     `ActWatch`            - the waiting times cover the act that was reported, not the next one of the same person.
     `harmless`            - a last look at the hands (`last_look`) found nothing taken: the alert is dropped.
     `level_after_verdicts` - what staff verdicts on the same kind of movement leave of the alert.
  4. `alert_level`         - 'alarm' (phone push) needs sustained temporal evidence; otherwise a panel-only 'suspect'.
                             `phone_escalation` can raise that alarm later, also inside the panel cooldown.
  5. `CameraPacer.pace`    - at most one phone alarm per camera per minute, nearby alerts merge.
  6. `NoteBudget`          - how many uncertain notes of one camera go to Telegram; the panel gets all of them.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Deque, Dict, List, Optional, Protocol, Sequence, Tuple

CAMERA_ALERT_MERGE_SEC = 10.0  # a non-alarm alert this close to the previous one on the camera is the same incident
CAMERA_ALARM_GAP_SEC = 60.0  # at most one phone push per camera per minute; later ones go to the panel
PENDING_CONFIRM_SEC = 3.0  # how long a first-stage cue waits for the temporal model
# `t_place` is the max over the last 8 temporal checks, so a person who first put an item back and then pockets
# one still carries the old put-back score. At or above this limit the put-back evidence blocks a crop/pose/bag cue.
# The visual-consensus path used 0.35 and dropped a real theft at 0.36 (UCF Shoplifting034, 175 s). UCF tune split
# replay (37 videos): 0.35 -> 0.60 adds no alert, phone or panel.
PLACING_CONFIRM_MAX = 0.60

# Phone alarms follow the temporal video model averaged over several seconds: one high score is often noise.
# UCF tune-split replay (37 videos): phone false alarms/hour 10.4 -> 5.2, theft events with a phone alarm 9 -> 10 of 21,
# events with any alert 15 -> 16.
SUSTAINED_WINDOW_SEC = 6.0
SUSTAINED_ALARM_MIN = 0.72
# The mean of two temporal models runs lower than the main model alone. On UCF test tubes 0.72 (main model) passes
# 1.5% of normal and 12% of theft tubes; 0.60 (mean) passes 0.5% and 16%.
SUSTAINED_ALARM_MIN_DUAL = 0.62
SUSTAINED_MIN_CHECKS = 2
ESCALATION_COOLDOWN_SEC = 20.0  # per person, between phone alarms
SUSTAINED_TRIGGER = "temporal_sustained"

# A cue the temporal model never confirms used to vanish without a trace. When it lasts, the staff should at least
# see it on the panel; the phone stays quiet because `alert_level` still demands sustained temporal evidence.
PERSIST_WINDOW_SEC = 3.0
PERSIST_MIN_SPAN_SEC = 1.0
PERSIST_BAG_CUES = 5
PERSIST_VISUAL_CUES = 2
# The crop model alone is only worth a note for a person filling the picture. On 8 min of six unseen store cameras
# (DCSASS holdout) all 3 notes it raised were false, at 0.42-0.78 of the frame height; close-ups are at 0.97+.
PERSIST_VISUAL_MIN_HEIGHT = 0.78
# ... and whose picture is not shared with somebody else. Owner's desk camera: a person walking past behind the desk got
# a note at crop score 0.76 while 55-60% of their box showed the person sitting in front; the two correct crop-only
# notes in our recordings come from people alone in the picture. (The temporal model cannot decide this: it gives
# those two thefts 0.02-0.07 as well.)
PERSIST_VISUAL_MAX_COVERED = 0.40
# ... and only with a hand where something can disappear (`hand_there`). On the owner's desk camera the crop model gave
# 0.73 to 0.76 to waving empty hands, to drinking from a bottle and to sorting cables; in all recorded thefts that got
# such a note a hand was inside in 39% or more of the looks before it. The two signs need not come at the same look: once the
# hand is inside there is no item left to be seen, and the crop score drops. (A small black packet that went into black
# trousers: the model was sure for two seconds, the skeleton saw the hand inside a quarter of a second later.)
PERSIST_VISUAL_JOIN_SEC = 1.0
DOUBT_TRIGGER = "visual_doubt"  # without such a hand it is only a doubt (`clip_ai`: `Check.sure_only`)
# Which of the camera's pictures are looked at is chance, and the rules above need the right ones: 4 of 39 times a theft at the
# owner's desk was not reported when the looks came a tenth of a second earlier or later. What did not change: a hand stayed
# where things disappear for seconds while the crop model and the skeleton both saw a theft. That was so in 29 of 82 plays of
# a theft, those 4 among them, in 1 of 44 ordinary clips (somebody carries the camera away) and never when people put back
# something of their own. If their hands may be empty as well, 4 ordinary clips: a jacket is taken off (30.12.2026).
# The skeleton says 0.36 or 0.86 of the same theft, as the looks fall, and at most 0.28 of all that is none, but for that camera.
# `own_ok` is not asked for: to the skeleton, a hand that moves about in the pocket is one that brings back something of their
# own. Two of 54 plays of a theft were silent for that. Whose it was, the hands tell before the note goes out (`harmless`).
HAND_STAYS_TRIGGER = "hand_stays"
HAND_STAYS_SHARE = 0.75  # of the looks of the last PERSIST_WINDOW_SEC seconds
HAND_STAYS_SKELETON = 0.32
# Own cooldown per person. It never starts the normal alert cooldown, so a weak panel note cannot hold back a
# confirmed alert that follows it (seen on DCSASS Shoplifting021).
PERSIST_COOLDOWN_SEC = 60.0

# One act, one alert, and the next act of the same person is a new one. The waits per person (60 s after a note, 20 s
# after an alert) used to cover everything that followed: of six recorded thefts played twice in a row, five were
# reported in the first round only.
REARM_GAP_SEC = 5.0  # alerts of one person are at least this far apart: until then the first clip is still recording
REARM_CALM_SEC = 0.6  # the reported act is over once its cues have been gone for this long
OWN_ITEM_DISTRUST_SEC = 120.0  # what a reported person takes out of a pocket this soon is not "their own item"

# Triggers that already include the temporal video model and therefore skip the confirmation step.
CONFIRMABLE_TRIGGERS = ("pose_rule", "bag_rule", "visual_hit", "visual_sustained")

# Most thefts from the owner's desk are seen by the crop model alone, in one to three pictures. When it looked at a calm
# person in every 4th to 8th picture only, and not at all at somebody with an own item, 6 of 12 recorded thefts were
# reported; with this rhythm all 12 (30.12.2026).
CALM_LOOK_EVERY = 2


def crop_look_due(waited: int, active: bool, looks_so_far: int) -> bool:
    """Is a look of the crop model at this person due? `waited`: analysed pictures with them since the latest look."""
    return active or waited >= CALM_LOOK_EVERY or looks_so_far < 2


class _StreakState(Protocol):
    def update(self, shop_score: float, normal_score: float, threshold: float = ..., required_consecutive: int = ...) -> bool: ...


@dataclass
class SustainedScore:
    """Mean of the distinct temporal-model scores of one person over the last SUSTAINED_WINDOW_SEC seconds."""

    values: Deque[Tuple[float, float]] = field(default_factory=deque)

    def update(self, now: float, t_shop: float) -> Tuple[float, int]:
        """Returns (mean, number of checks). A score of 0 means the temporal model has not run yet."""
        v = self.values
        if v and now < v[-1][0]:
            v.clear()  # clock went back: new video or camera reconnect
        if t_shop > 0.0 and (not v or v[-1][1] != t_shop):
            if v and now - v[-1][0] > SUSTAINED_WINDOW_SEC:
                v.clear()  # state of someone lost a while ago: their old score says nothing about now
            v.append((now, t_shop))
        while len(v) > 1 and v[1][0] <= now - SUSTAINED_WINDOW_SEC:
            v.popleft()  # keep the score that was current when the window began
        return (sum(s for _, s in v) / len(v), len(v)) if v else (0.0, 0)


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
    near_shelf: bool  # at a drawn shelf, or no shelf drawn on this camera
    sensitivity: float
    conf_t: Optional[float]  # temporal confirmation threshold (None = eco profile / no temporal model)
    t_mean: float = 0.0  # SustainedScore mean
    t_checks: int = 0  # temporal checks in that mean
    t_dual: bool = False  # t_shop / t_mean are the mean of two temporal models
    height_frac: float = 0.0  # person box height / frame height
    inserted: bool = False  # a hand came to rest inside pocket / jacket / bag moments ago (InsertionTracker)
    item_gone: bool = False  # ... and the item seen in that hand before is no longer visible
    alarm_ok: bool = True  # no alarm about this insertion yet (InsertionTracker.known)
    arrived: bool = False  # the hand came to rest inside on this very look, and it is a pocket or bag for sure
    note_ok: bool = True  # ... and no note either
    bag_now: bool = False  # a hand is at the bag, whatever the waiting times say
    only_approach: bool = False  # the hands could be watched and none was inside a pocket / jacket / bag lately
    hand_there: bool = False  # a hand was inside a pocket / jacket / bag for part of the last seconds
    learned: float = 0.0  # VerdictMemory shift already taken off the scores above (- = less evidence needed)
    closeup: bool = False  # chest-up webcam view: only the insertion event may alert
    hips_seen: bool = True  # a face or a seated desk shot has no hips: that close-up is not a pocket
    covered: float = 0.0  # largest share of the person's box that lies inside another person's box
    empty_hands: bool = False  # the hands were watched during the last seconds and held nothing (HandWatch)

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


# A note that rests on the crop model alone, although the hands were empty: this much more than its usual average.
# 34 clips of the owner's desk camera: 14 false notes without the hand check, nearly all of them empty hands passing a
# pocket, and 4 with it; the same 7 of the 9 thefts are reported. The average was 0.11 to 0.67 at the false notes it holds
# back and 0.74 at the one theft whose item could not be seen in the hand.
EMPTY_HANDS_EXTRA = 0.27


def crop_model_sure(inp: DecisionInputs, empty_hands: bool) -> bool:
    """May the crop model speak alone? It takes the movement of the arm for a theft, with or without an item in the hand."""
    return not empty_hands or inp.shop_ema >= visual_thresholds(inp.sensitivity)[1] + EMPTY_HANDS_EXTRA


def hands_matter(inp: DecisionInputs) -> bool:
    """Could such a note go out now? Only then the hands are worth a closer look."""
    return inp.bag_alert or ((inp.arrived or inp.hand_there) and inp.shop_ema >= visual_thresholds(inp.sensitivity)[1])


def harmless(inp: DecisionInputs, hands: str) -> bool:
    """The hands were read look by look and nobody took anything, so the movement alone is no reason to speak. `hands`
    (`hand_state.Hands.say`): "own" item out of the own pocket or bag, "empty", anything else: no telling.

    Who takes something out of the own pocket or bag and puts it back moves exactly like a thief: then no cue counts,
    except video evidence that lasts long enough for a phone alarm. Empty hands only silence what never sees an item (crop
    model, pose). A small item in a closed hand is easily overlooked, so a video model that leans to theft or an item that
    was seen and vanished still counts."""
    if sustained_evidence(inp.t_mean, inp.t_checks, inp.conf_t, inp.t_dual):
        return False
    if hands == "own":
        return True
    return hands == "empty" and not inp.item_gone and (inp.conf_t is None or inp.t_shop < inp.conf_t - 0.10)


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


def zone_ok(inp: DecisionInputs) -> bool:
    """A drawn shelf ranks people, it does not silence the rest of the picture.

    Away from the shelf a cue still has to be confirmed by the temporal video model. (Before, one shelf drawn too
    small switched theft detection off for everybody else.) Without that model (eco) only people at the shelf count.
    """
    return not inp.in_cashier and (inp.near_shelf or inp.conf_t is not None)


def select_trigger(inp: DecisionInputs, shop_crop: _StreakState) -> str:
    """First-stage trigger name, or '' for no alert. Updates the crop streak state like the live engine."""
    shop_thr, ema_thr = visual_thresholds(inp.sensitivity)
    visual_hit = False
    visual_sustained = False
    if inp.own_ok and inp.phone_ok and zone_ok(inp):
        if inp.run_shop_now:
            visual_hit = shop_crop.update(inp.s_score, inp.n_score, threshold=shop_thr, required_consecutive=3)
        visual_sustained = bool(
            inp.hist_len >= 2
            and inp.s_peak >= (shop_thr + 0.08)
            and inp.shop_ema >= ema_thr
            and inp.n_score < 0.25
        )
    gate = inp.cooldown_ok and inp.phone_ok and zone_ok(inp) and not inp.skel_hard_neg and not placing_block(inp)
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


def mm_leaning(inp: DecisionInputs) -> bool:
    """Multimodal ensemble and temporal model both lean to theft, just below their own thresholds: panel only."""
    if inp.mm_p is None or inp.conf_t is None:
        return False
    return inp.mm_p >= effective_mm_threshold(inp.mm_thr) and inp.t_shop >= inp.conf_t - 0.10 and inp.t_place < 0.30


def covered_share(box: Any, others: Any) -> float:
    """Largest share of `box` that lies inside one of the `others` (0 = nobody else in that part of the picture)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    area = max(1.0, (x2 - x1) * (y2 - y1))
    best = 0.0
    for o in others:
        w = min(x2, float(o[2])) - max(x1, float(o[0]))
        h = min(y2, float(o[3])) - max(y1, float(o[1]))
        if w > 0.0 and h > 0.0:
            best = max(best, w * h / area)
    return best


def act_going_on(inp: DecisionInputs, top_ema: float) -> bool:
    """Is what was reported still happening? `top_ema`: highest crop score average since that alert.

    These levels lie below the ones that raise an alert, so a score trembling around its limit is not a new act."""
    _, ema_thr = visual_thresholds(inp.sensitivity)
    if inp.bag_now or inp.shop_ema >= max(ema_thr, 0.6 * top_ema):
        return True
    return bool(
        inp.mm_p is not None
        and inp.conf_t is not None
        and inp.mm_p >= effective_mm_threshold(inp.mm_thr) - 0.15
        and inp.t_shop >= inp.conf_t - 0.20
    )


@dataclass
class ActWatch:
    """Tells the next act of a person from the one that was already reported."""

    last: float = float("-inf")  # last alert of this person, note or alarm
    over: bool = True  # the act behind it has ended
    _top_ema: float = 0.0
    _calm_since: Optional[float] = None

    def reported(self, now: float) -> None:
        self.last, self.over, self._top_ema, self._calm_since = float(now), False, 0.0, None

    def update(self, inp: DecisionInputs) -> None:
        if inp.now < self.last:  # clock went back: new video or camera reconnect
            self.last, self.over = float("-inf"), True
        self._top_ema = max(self._top_ema, inp.shop_ema)
        if act_going_on(inp, self._top_ema):
            self._calm_since = None
        elif self._calm_since is None or inp.now < self._calm_since:
            self._calm_since = inp.now
        elif inp.now - self._calm_since >= REARM_CALM_SEC:
            self.over = True

    def again(self, now: float) -> bool:
        """Whatever shows up now is a new act."""
        return self.over and now - self.last >= REARM_GAP_SEC

    def ready(self, now: float, since: float, wait: float) -> bool:
        """May an alert whose last one was at `since` go out again?"""
        return now - since >= wait or self.again(now)


EPISODE_HAND_RESET_SEC = 0.8  # hands outside pocket/bag this long closes the reported act
EPISODE_MIN_GAP_SEC = REARM_GAP_SEC  # minimum separation between consecutive acts of the same person
EPISODE_SHELF_REARM_SEC = 4.0  # slightly faster re-arm when a fresh shelf reach was observed after reset


def _bbox_iou(
    a: Optional[Tuple[int, int, int, int]],
    b: Optional[Tuple[int, int, int, int]],
) -> float:
    if a is None or b is None:
        return 0.0
    ax1, ay1, ax2, ay2 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / max(1.0, area_a + area_b - inter)


def format_episode_reason(reason: str, episode_num: int) -> str:
    """Prefix consecutive back-to-back thefts by the same person with a clear episode counter."""
    ep = int(episode_num or 1)
    if ep < 2:
        return reason
    if ". Eylem" in reason:
        return reason
    return f"[{ep}. Eylem - Ardisik Tekrar] {reason}".strip()


@dataclass
class EpisodeStateMachine:
    """Separates back-to-back thefts by the same shopper into distinct, independently verified episodes.

    Lifecycle per track:
      IDLE (episode_num=0, rearmed=True)
        -> record_alert(t1) -> COOLDOWN_WAIT_RESET (episode_num=1, episode_start_ts=t1+0.15, rearmed=False)
        -> hands leave pocket/bag & stay clear >= 0.8s -> REARMED (episode_start_ts updated to hand_clear_since - 0.5)
        -> new shelf reach + concealment (>= 4.0-5.0s after t1) -> record_alert(t2) -> Episode #2!
    """

    episode_num: int = 0
    episode_start_ts: float = float("-inf")
    last_alert_ts: float = float("-inf")
    hand_clear_since: Optional[float] = None
    rearmed: bool = True
    saw_new_shelf_reach: bool = False
    hand_reset_sec: float = EPISODE_HAND_RESET_SEC
    min_episode_gap_sec: float = EPISODE_MIN_GAP_SEC

    def reset(self) -> None:
        self.episode_num = 0
        self.episode_start_ts = float("-inf")
        self.last_alert_ts = float("-inf")
        self.hand_clear_since = None
        self.rearmed = True
        self.saw_new_shelf_reach = False

    def update(
        self,
        now: float,
        *,
        hand_inside: bool,
        active_cue: bool = False,
        shelf_reach: bool = False,
    ) -> bool:
        """Advance episode state on each analyzed frame. Returns True on the exact tick it rearms."""
        if now < self.last_alert_ts:
            # Clock rewound (new video in Test Lab or camera reconnect)
            self.reset()
            return False
        if self.episode_num == 0:
            self.rearmed = True
            return False
        just_rearmed = False
        if not self.rearmed:
            if hand_inside or active_cue:
                self.hand_clear_since = None
            else:
                if self.hand_clear_since is None or now < self.hand_clear_since:
                    self.hand_clear_since = float(now)
                elif (now - self.hand_clear_since) >= self.hand_reset_sec:
                    self.rearmed = True
                    just_rearmed = True
                    # Start the next episode's frame window just before the calm reset ended
                    self.episode_start_ts = max(self.episode_start_ts, self.hand_clear_since - 0.5)
        if self.rearmed and shelf_reach:
            self.saw_new_shelf_reach = True
        return just_rearmed

    def can_fire_next(self, now: float, min_gap_sec: Optional[float] = None) -> bool:
        """True when either no alert has fired yet, or hands reset and minimum clip gap elapsed."""
        if self.episode_num == 0:
            return True
        if not self.rearmed:
            return False
        base_gap = self.min_episode_gap_sec if min_gap_sec is None else float(min_gap_sec)
        eff_gap = min(base_gap, EPISODE_SHELF_REARM_SEC) if self.saw_new_shelf_reach else base_gap
        return (now - self.last_alert_ts) >= eff_gap

    def is_consecutive_episode(self, now: float, min_gap_sec: Optional[float] = None) -> bool:
        """True ONLY when this person already alerted earlier AND cleanly re-armed for Episode #2+."""
        return self.episode_num >= 1 and self.can_fire_next(now, min_gap_sec=min_gap_sec)

    def record_alert(self, now: float) -> int:
        """Close the current episode so subsequent VLM/clip frames belong solely to the next act."""
        self.episode_num += 1
        self.last_alert_ts = float(now)
        self.episode_start_ts = float(now) + 0.15
        self.rearmed = False
        self.hand_clear_since = None
        self.saw_new_shelf_reach = False
        return self.episode_num

    def slice_vlm_frames(
        self,
        vlm_frames: Sequence[Any],
        pinned_frame: Optional[Any] = None,
    ) -> List[Any]:
        """Return ONLY frames belonging to the current episode (>= episode_start_ts).

        Prevents Episode #1's frames or stale pinned shelf frame from leaking into Episode #2's
        Cloud VLM verification so each back-to-back act is evaluated cleanly on its own evidence.
        """
        if self.episode_num == 0 or self.episode_start_ts == float("-inf"):
            out = list(vlm_frames)
            if (
                pinned_frame is not None
                and isinstance(pinned_frame, tuple)
                and out
                and isinstance(out[0], tuple)
                and float(pinned_frame[0]) < float(out[0][0]) - 0.5
                and (float(out[-1][0]) - float(pinned_frame[0])) <= 16.0
            ):
                out = [pinned_frame] + out
            return out

        cutoff = float(self.episode_start_ts)
        sliced = [f for f in vlm_frames if isinstance(f, tuple) and len(f) >= 2 and float(f[0]) >= cutoff]
        if (
            pinned_frame is not None
            and isinstance(pinned_frame, tuple)
            and len(pinned_frame) >= 2
            and float(pinned_frame[0]) >= cutoff
            and sliced
            and float(pinned_frame[0]) < float(sliced[0][0]) - 0.5
            and (float(sliced[-1][0]) - float(pinned_frame[0])) <= 16.0
        ):
            sliced = [pinned_frame] + sliced
        return sliced


def _nothing_against(inp: DecisionInputs) -> bool:
    return inp.cooldown_ok and inp.phone_ok and inp.own_ok and zone_ok(inp) and not inp.skel_hard_neg


@dataclass
class PersistentCue:
    """First-stage cues of one person over the last PERSIST_WINDOW_SEC seconds."""

    cues: Deque[Tuple[float, str]] = field(default_factory=deque)
    looks: Deque[DecisionInputs] = field(default_factory=deque)
    last_fired: float = float("-inf")
    last_covered: float = float("-inf")  # the peak and mean crop scores still contain pictures from back then ...
    last_empty: float = float("-inf")  # ... and those of the hands when they held nothing
    last_sure: float = float("-inf")  # the crop model was sure enough to be heard alone
    doubt: bool = False  # at this look (DOUBT_TRIGGER)

    def update(self, inp: DecisionInputs, trigger: str, again: bool = False) -> str:
        """`trigger` is this frame's unconfirmed first-stage cue; returns the note's trigger once it has lasted.

        `again`: the act of the last alert is over (`ActWatch`), so this is a new one."""
        if inp.now < max(self.last_fired, self.last_covered, self.last_empty, self.last_sure) or (self.cues and inp.now < self.cues[-1][0]):
            self.cues.clear()  # clock went back: new video or camera reconnect
            self.looks.clear()
            self.last_fired = self.last_covered = self.last_empty = self.last_sure = float("-inf")
        if inp.covered >= PERSIST_VISUAL_MAX_COVERED:
            self.last_covered = inp.now
        if inp.empty_hands:
            self.last_empty = inp.now
        self.looks.append(inp)
        while self.looks[0].now <= inp.now - PERSIST_WINDOW_SEC:
            self.looks.popleft()
        self.doubt = False
        found = self._lasting(inp, trigger)
        if inp.now - self.last_fired < PERSIST_COOLDOWN_SEC and not again:
            self.doubt = False
            return ""
        if found:
            self.last_fired = inp.now
        return found

    def _lasting(self, inp: DecisionInputs, trigger: str) -> str:
        q = self.cues
        while q and q[0][0] <= inp.now - PERSIST_WINDOW_SEC:
            q.popleft()
        if inp.conf_t is None or not inp.near_shelf or inp.t_place >= PLACING_CONFIRM_MAX:
            return ""
        alone = crop_model_sure(inp, inp.now - self.last_empty < PERSIST_WINDOW_SEC)
        if self._hand_stays():
            return HAND_STAYS_TRIGGER
        if not trigger:
            gate = _nothing_against(inp)
            if gate and mm_leaning(inp):
                return "multimodal_lean"
            if (
                gate
                and inp.t_shop >= inp.conf_t + 0.14
                and (inp.mm_p or 0.0) >= 0.55
                and inp.t_place < 0.30
                and (inp.hand_there or inp.inserted)
            ):
                return "temporal_lean"
            return ""
        kind = "visual" if trigger.startswith("visual") else trigger
        q.append((inp.now, kind))
        same = [t for t, k in q if k == kind]
        if kind == "visual":
            shop_thr, ema_thr = visual_thresholds(inp.sensitivity)
            not_covered = inp.now - self.last_covered >= PERSIST_WINDOW_SEC
            if (
                inp.s_peak >= shop_thr + 0.20
                and inp.shop_ema >= ema_thr + 0.13
                and inp.height_frac >= PERSIST_VISUAL_MIN_HEIGHT
                and not_covered
            ):
                self.last_sure = inp.now
            strong = inp.hand_there and not_covered and inp.now - self.last_sure <= PERSIST_VISUAL_JOIN_SEC
            corroborated_visual = (
                inp.s_peak >= 0.78
                and inp.shop_ema >= 0.48
                and inp.n_score < 0.25
                and (inp.t_shop >= 0.25 or (inp.mm_p or 0.0) >= 0.45)
                and not_covered
            )
            if not alone or len(same) < PERSIST_VISUAL_CUES:
                return ""
            if strong or corroborated_visual:
                return "visual_persistent"
            self.doubt = self.last_sure == inp.now and not inp.only_approach
            return ""
        if kind == "pose_rule":
            corroborated_pose = inp.inserted and (inp.s_peak >= 0.35 or inp.t_shop >= 0.35 or (inp.mm_p or 0.0) >= 0.40)
            if (inp.hand_there or inp.inserted) and alone and (len(same) >= 2 or corroborated_pose):
                return "pose_persistent"
            return ""
        if kind == "bag_rule" and alone:
            if len(same) >= PERSIST_BAG_CUES and same[-1] - same[0] >= PERSIST_MIN_SPAN_SEC:
                return "bag_persistent"
            if len(same) >= 2 and (inp.s_peak >= 0.40 or inp.t_shop >= 0.35 or inp.inserted):
                return "bag_persistent"
        return ""

    def _hand_stays(self) -> bool:
        looks = self.looks
        shop_thr, ema_thr = visual_thresholds(looks[-1].sensitivity)
        return bool(
            len(looks) >= 8
            and looks[-1].now - looks[0].now >= PERSIST_WINDOW_SEC - 0.5
            and sum(q.hand_there for q in looks) >= HAND_STAYS_SHARE * len(looks)
            and max(q.s_peak for q in looks) >= shop_thr + 0.15
            and max(q.shop_ema for q in looks) >= ema_thr + 0.13
            and max(q.skel_prob for q in looks) >= HAND_STAYS_SKELETON
            and all(
                q.cooldown_ok and q.phone_ok and zone_ok(q) and not q.skel_hard_neg and not q.empty_hands
                and q.covered < PERSIST_VISUAL_MAX_COVERED and q.height_frac >= PERSIST_VISUAL_MIN_HEIGHT
                for q in looks
            )
        )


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
        pose_bag_supported = (
            trigger in ("pose_rule", "bag_rule")
            and inp.t_place < PLACING_CONFIRM_MAX
            and (
                inp.t_shop >= max(0.42, conf_t - 0.12)
                or (inp.mm_p is not None and inp.mm_p >= effective_mm_threshold(inp.mm_thr) - 0.08)
                or (inp.s_peak >= 0.50 and inp.n_score < 0.25)
            )
        )
        if not ((inp.t_shop >= conf_t and inp.t_place < PLACING_CONFIRM_MAX) or strong_visual_consensus or pose_bag_supported):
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


def sustained_evidence(t_mean: float, t_checks: int, conf_t: Optional[float], dual: bool = False) -> bool:
    """Temporal model stayed high long enough for a phone alarm; follows sensitivity/store calibration via conf_t."""
    if conf_t is None or t_checks < SUSTAINED_MIN_CHECKS:
        return False
    base = SUSTAINED_ALARM_MIN_DUAL if dual else SUSTAINED_ALARM_MIN
    return t_mean >= min(0.90, base + (conf_t - 0.60))


def phone_escalation(inp: DecisionInputs, last_alarm: float, *, episode_ready: bool = False) -> bool:
    """Phone alarm from sustained evidence, independent of the panel-alert cooldown of that person.

    When `episode_ready` is True (hands reset + fresh act), uses REARM_GAP_SEC instead of waiting 20 s.
    """
    gap = REARM_GAP_SEC if episode_ready else ESCALATION_COOLDOWN_SEC
    return bool(
        sustained_evidence(inp.t_mean, inp.t_checks, inp.conf_t, inp.t_dual)
        and inp.now - last_alarm >= gap
        and inp.phone_ok
        and zone_ok(inp)
    )


INSERT_TRIGGER = "pocket_insert"
INSERT_MIN_MM = 0.82
INSERT_LEAN_TRIGGER = "pocket_insert_lean"


def insertion_confirmed(inp: DecisionInputs) -> bool:
    """The hand is in the pocket now: alert at once when the item vanished with it or a video model leans to theft."""
    # `alarm_ok`, not `cooldown_ok`: a note from a few seconds earlier must not silence the moment itself.
    if not (inp.inserted and inp.alarm_ok and inp.phone_ok and zone_ok(inp)) or inp.t_place >= PLACING_CONFIRM_MAX:
        return False
    # A face or a seated desk shot fills this camera and has no hips. A standing close-up still can be a pocket.
    if inp.closeup and not inp.hips_seen:
        return False
    if inp.item_gone and inp.learned < 0.15:
        return True
    if inp.conf_t is None:
        return False
    # Nobody saw an item vanish: both models must lean to theft. DCSASS: true insertion 0.56 / 0.83 to 0.66 / 0.92
    # (013), false ones 0.58 / 0.75 to 0.59 / 0.81 (036). A false phone alarm costs twice: with one alarm a minute per
    # camera it also held back the real one 35 s later.
    return inp.t_shop >= inp.conf_t - 0.10 and (inp.mm_p is None or inp.mm_p >= INSERT_MIN_MM)


def insertion_suspected(inp: DecisionInputs) -> bool:
    """The hand is in the pocket and one model sees a theft: a note, not an alarm.

    Crop model at the very moment: in our recordings its average is 0.47 to 0.60 when a theft is acted out in front of the
    camera (where the video models say 0.02 to 0.14) and at most 0.36 in 26 insertions of ordinary shoppers.
    Temporal model: without the second condition of `insertion_confirmed` about every other one is wrong, nearly all of
    them on one crowded camera where the models score ordinary shoppers at 0.5 to 0.7 (VERIFICATION_REPORT.md).

    A phone that was in use just before holds back the temporal model only: the owner tries the program with a phone.
    """
    if not (inp.inserted and inp.note_ok and zone_ok(inp)) or inp.t_place >= PLACING_CONFIRM_MAX:
        return False
    if inp.closeup and not inp.hips_seen:
        return False
    shop_thr, ema_thr = visual_thresholds(inp.sensitivity)
    if (
        not inp.closeup
        and (inp.arrived or (inp.inserted and inp.s_peak >= shop_thr + 0.08 and inp.n_score < 0.25))
        and (inp.shop_ema >= ema_thr or (inp.s_peak >= shop_thr + 0.08 and inp.n_score < 0.25))
        and crop_model_sure(inp, inp.empty_hands)
    ):
        return True
    if inp.phone_ok and inp.conf_t is not None and inp.cooldown_ok:
        if inp.t_shop >= inp.conf_t - 0.10:
            return True
        if inp.t_shop >= inp.conf_t - 0.14 and (inp.mm_p or 0.0) >= 0.48:
            return True
    return False


def held_back(inp: DecisionInputs, trigger: str) -> bool:
    """Bringing an item near the pocket is not a theft: while both hands are in clear view and none of them has been
    inside a pocket, jacket or bag lately (`InsertionTracker.hands_free`), motion cues stay silent."""
    return inp.only_approach and trigger not in ("", "exit_without_checkout", INSERT_TRIGGER, INSERT_LEAN_TRIGGER)


SAME_MOVEMENT = 0.195  # `VerdictMemory.shift` this high: the movement staff called wrong, once more


def level_after_verdicts(inp: DecisionInputs, trigger: str, level: str, learned: float) -> Optional[str]:
    """The level an alert keeps once staff verdicts count (`learned`: `VerdictMemory.shift`); None = nobody is told.

    Judged by the movement at the moment of the alert. The last answer of the video model before it may show what the
    person did seconds earlier: with that one, a theft right after a movement called wrong went unseen. Only the very same
    movement is silent; an alarm about a similar one becomes a note unless its evidence is strong enough."""
    if trigger == "exit_without_checkout":
        return level  # the way through the store raised it, not a movement
    if learned >= SAME_MOVEMENT:
        return None
    if level != "alarm" or learned <= 0.0:
        return level
    low = replace(
        inp, learned=learned, t_shop=inp.t_shop - learned, t_mean=inp.t_mean - learned,
        mm_p=None if inp.mm_p is None else inp.mm_p - learned,
    )
    sure = insertion_confirmed(low) if trigger == INSERT_TRIGGER else sustained_evidence(low.t_mean, low.t_checks, low.conf_t, low.t_dual)
    return level if sure else "suspect"


def alert_level(trigger: str, feats: Dict[str, Any], conf_t: Optional[float]) -> str:
    """'alarm' (phone push) needs sustained temporal evidence; anything else is a panel-only 'suspect'.

    A single high temporal, crop, bag or multimodal score no longer reaches the phone (see SUSTAINED_ALARM_MIN).
    Leaving a drawn exit zone without checkout stays an alarm: it is a separate rule on zones the store drew.
    What the AI confirms that watches the whole clip (clip_ai.py) becomes an alarm as well (`ShopliftingDetector._report`).
    Without a temporal model (eco profile) only bag / multimodal cues ring, as before.
    """
    if trigger in ("exit_without_checkout", INSERT_TRIGGER):
        return "alarm"
    if conf_t is None:
        return "alarm" if trigger.startswith("bag_rule") or trigger == "multimodal" else "suspect"
    sustained = sustained_evidence(
        float(feats.get("t_mean", 0.0)), int(feats.get("t_checks", 0)), conf_t, bool(feats.get("t_dual", False))
    )
    return "alarm" if sustained else "suspect"


@dataclass
class CameraPacer:
    """Per-camera pacing with multi-thief spatial separation and consecutive-episode bypass.

    - Legacy single-person noise bursts (same spot / same track without hand reset) still honor
      `alarm_gap_sec` (60 s) and `alert_merge_sec` (10 s).
    - Two spatially distinct shoppers (`track_id` differs AND box IoU < 0.25) on the SAME camera
      can BOTH emit full red `"alarm"` alerts simultaneously without downgrading or merging.
    - A shopper who cleanly finished Episode #1 and re-armed (`next_episode=True`) can emit a
      second independent red `"alarm"` for Episode #2 without waiting 60 s.
    """

    alert_merge_sec: float = CAMERA_ALERT_MERGE_SEC
    alarm_gap_sec: float = CAMERA_ALARM_GAP_SEC
    times: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    recent_alarms: Dict[str, List[Tuple[float, Optional[int], Optional[Tuple[int, int, int, int]]]]] = field(default_factory=dict)

    def _is_distinct_person(
        self,
        camera: str,
        now: float,
        track_id: Optional[int],
        bbox: Optional[Tuple[int, int, int, int]],
    ) -> bool:
        if track_id is None or int(track_id) <= 0:
            return False
        tid = int(track_id)
        raw_slots = self.recent_alarms.get(camera)
        if not raw_slots:
            return False
        active_slots = [s for s in raw_slots if 0.0 <= now - s[0] < self.alarm_gap_sec]
        self.recent_alarms[camera] = active_slots
        if not active_slots:
            return False
        for _, slot_tid, slot_box in active_slots:
            if slot_tid is not None and int(slot_tid) == tid:
                return False
            if bbox is not None and slot_box is not None and _bbox_iou(slot_box, bbox) >= 0.25:
                # Same physical spot — likely tracker ID jitter on the same person
                return False
        return True

    def record_external_alarm(
        self,
        camera: str,
        now: float,
        track_id: Optional[int] = None,
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        """Keep pacer state in sync when an async Cloud VLM alarm fires outside `pace()`."""
        last_any, last_alarm = self.times.get(camera, (float("-inf"), float("-inf")))
        self.times[camera] = (max(last_any, now), max(last_alarm, now))
        slots = [s for s in self.recent_alarms.get(camera, []) if 0.0 <= now - s[0] < self.alarm_gap_sec]
        slots.append((float(now), int(track_id) if track_id is not None else None, bbox))
        self.recent_alarms[camera] = slots[-12:]

    def pace(
        self,
        camera: str,
        level: str,
        now: float,
        merge_sec: Optional[float] = None,
        *,
        track_id: Optional[int] = None,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        next_episode: bool = False,
    ) -> Optional[str]:
        """`merge_sec`: shorter than usual when this is known to be another act than the last alert."""
        last_any, last_alarm = self.times.get(camera, (float("-inf"), float("-inf")))
        if now < last_any:
            self.recent_alarms.pop(camera, None)
        distinct_person = self._is_distinct_person(camera, now, track_id, bbox)
        if level == "alarm" and 0.0 <= now - last_alarm < self.alarm_gap_sec:
            if not (distinct_person or next_episode):
                level = "suspect"
        if level != "alarm" and 0.0 <= now - last_any < (self.alert_merge_sec if merge_sec is None else merge_sec):
            if not (distinct_person or next_episode):
                return None
        self.times[camera] = (now, now if level == "alarm" else last_alarm)
        if level == "alarm":
            slots = [s for s in self.recent_alarms.get(camera, []) if 0.0 <= now - s[0] < self.alarm_gap_sec]
            slots.append((float(now), int(track_id) if track_id is not None else None, bbox))
            self.recent_alarms[camera] = slots[-12:]
        return level

    def clear(self) -> None:
        self.times.clear()
        self.recent_alarms.clear()


@dataclass
class NoteBudget:
    """Uncertain notes of one camera that may go to Telegram: many at once, but not all day long.

    Every catch is to reach the phone. The most crowded store recording, however, raises about five notes a minute, and
    a phone that never stops ringing gets switched off. Alarms are not counted here."""

    burst: int = 30
    refill_sec: float = 120.0
    left: Dict[str, Tuple[float, float]] = field(default_factory=dict)  # camera -> (notes left, at this time)

    def take(self, camera: str, now: float) -> int:
        """Notes left after this one; -1 = used up, this one stays on the panel."""
        left, since = self.left.get(camera, (float(self.burst), now))
        left = min(float(self.burst), left + max(0.0, now - since) / self.refill_sec)
        sent = left >= 1.0
        self.left[camera] = (left - 1.0 if sent else left, now)
        return int(left - 1.0) if sent else -1
