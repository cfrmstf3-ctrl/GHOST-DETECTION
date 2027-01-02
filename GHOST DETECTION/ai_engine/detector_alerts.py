"""Alert Lifecycle, Pacing, Cloud VLM Verification, Clip Recording & Emission Mixin.

Extracted from `detector.py` so pacing, hand-look holding, Clip AI settling,
lossless Cloud VLM rescue, team event verification, KVKK evidence recording,
operator feedback, and Telegram/email dispatch live in one focused module.
"""

from __future__ import annotations

import base64
import sqlite3
import sys
import threading
import time
import uuid
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from alert_decision import (
    CAMERA_ALERT_MERGE_SEC,
    INSERT_TRIGGER,
    OWN_ITEM_DISTRUST_SEC,
    PERSIST_COOLDOWN_SEC,
    REARM_GAP_SEC,
    CameraPacer,
    DecisionInputs,
    alert_level,
    format_episode_reason,
    harmless,
    level_after_verdicts,
    sustained_evidence,
)
from alert_store import MEDIA_KEYS
from app_storage import (
    send_email_alert_async,
    send_telegram_alert_async,
    send_telegram_instant_alert_async,
)
from body_intake_rule import (
    ALERT_MESSAGE,
    INSERT_GAP_SEC,
    INSERT_MERGE_SEC,
)
from clip_ai import BEFORE_SEC, CONFIRMED, HARMLESS, Check
from detection_boosters import POST_TRIGGER_WAIT_SEC, collect_post_trigger_frames
from detector_models import PersonTrackState
from evidence_pipeline import (
    blur_faces_for_kvkk,
    build_signal_timeline,
    estimate_head_box_pixels,
    heads_in,
    heads_of_everybody,
)
from incident_manager import compute_torso_signature
from last_look import Held
from overlay_renderer import readable
from smart_analytics import FALL_ALERT_MESSAGE, compute_focus_point, highlight_body_evidence
from telegram_bot import build_alert_inline_keyboard
from vlm_verifier import (
    IncidentQuestions,
    People,
    Question,
    QuestionBudget,
    apply_vlm_verdict,
    eats_or_drinks,
    is_own_item_verdict,
)

TRACE_WAIT_SEC = 5.0
CAMERA_QUIET_SEC = 6.0
# The cloud AI has just looked at this person and found nothing: the same cue does not ask again straight away. Without this
# wait a lasting cue asked at every picture (91 questions in a 33 s recording), which used up a store's daily quota.
# A hand that goes into a pocket right now is a new moment and does not wait.
VLM_CLEARED_WAIT_SEC = 4.5
VLM_CLEARED_WAIT_STRONG_SEC = 2.0  # ... and evidence that lasts long enough for a phone alarm waits only this long
VLM_ANSWER_SEC = 11.0  # wait cleanly for fast Gemini 3 Flash (~1.5-3.0s) so alerts NEVER fall back to unverified local alarms!
CUE_WAIT_SEC = 0.25   # exact binary fraction (250ms): instant dispatch (12x faster than old 3.0s!)
CUE_HELD_SEC = 1.0    # compact wait when a parallel check is active (was 8.0s)
TEAM_CUE = 4  # `Cue.prio` of two people who seem to work together, the weakest
ALERT_SHOWN_SEC = 4.0
FROM_SHELF_SEC = 120.0  # what they eat or drink so soon after a hand of theirs was in a drawn shelf is the shop's
EATING_NOTE_SEC = 600.0  # one note is enough for a meal
EATING_MESSAGE = "Magazada bir sey yiyor ya da iciyor. Parasi odendi mi bakin."
CONFIRMED_NOTE = " Yapay zeka 10 saniyelik klibi izledi ve dogruladi."
HAND_SKIPS = {"own": "kendi esyasi yerine konmus", "empty": "eller bos", "held": "esya elde kalmis"}


@dataclass(eq=False)
class Cue:
    """Something the rules cannot judge alone. The cloud AI is asked about it when its turn has come (`_settle_cues`)."""

    camera: str
    persons: Tuple[PersonTrackState, ...]
    people: People  # their numbers and boxes
    at: float  # by the time of the pictures
    prio: int  # 0: the strongest
    ask: Callable[[Question], None]
    since: float  # it has been waiting since then
    held: Optional[Held] = None  # the note it becomes when nobody answers
    new_act: bool = False  # by somebody who was reported before: a question about the first act says nothing about it
    urgent: bool = False
    failed: bool = False  # there was no answer

    def about(self, person: PersonTrackState) -> bool:
        return any(p is person for p in self.persons)


def _from_shelf(person: PersonTrackState, now: float) -> bool:
    return 0.0 <= now - person.in_shelf_ts <= FROM_SHELF_SEC


def _trace_wait_sec() -> float:
    """Respect runtime overrides of `detector.TRACE_WAIT_SEC` (e.g. unit tests)."""
    mod = sys.modules.get("detector")
    return float(getattr(mod, "TRACE_WAIT_SEC", TRACE_WAIT_SEC)) if mod is not None else TRACE_WAIT_SEC


class DetectorAlertDispatchMixin:
    """Alert pacing, verification, KVKK clip evidence, feedback learning, and dispatch."""

    def _temporal_confirm_threshold(self) -> Optional[float]:
        """Temporal P(shoplifting) an alert needs before it is sent; None = no confirmation step."""
        if self._profile_key == "eco" or not getattr(self.temporal_verifier, "available", False):
            return None
        sens = float(self.config.sensitivity)
        base = 0.44 if sens >= 0.75 else (0.72 if sens <= 0.55 else 0.52)
        return max(0.38, min(0.90, base + self.calibrator.get_threshold_offset(self._active_camera_name)))

    def _camera_paced_level(
        self,
        level: str,
        now: float,
        trigger: str = "",
        merge_sec: Optional[float] = None,
        cam: str = "",
        *,
        track_id: Optional[int] = None,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        next_episode: bool = False,
    ) -> Optional[str]:
        """Per-camera pacing with spatial multi-thief separation and consecutive-episode bypass."""
        cam = cam or self._active_camera_name or self.config.camera_name
        recent_alarms = getattr(self, "_camera_recent_alarms", None)
        if recent_alarms is None:
            recent_alarms = {}
            self._camera_recent_alarms = recent_alarms
        pacer = CameraPacer(times=self._camera_alert_times, recent_alarms=recent_alarms)
        if trigger == INSERT_TRIGGER:
            pacer.alarm_gap_sec = INSERT_GAP_SEC
        return pacer.pace(
            cam,
            level,
            now,
            merge_sec,
            track_id=track_id,
            bbox=bbox,
            next_episode=next_episode,
        )

    def _merge_window(self, state: PersonTrackState, moment: bool, cam: str = "") -> Optional[float]:
        """How soon after the last alert on this camera this person may be reported; None = the usual time."""
        if moment:
            return INSERT_MERGE_SEC  # a hand that has just gone in is an act of its own, whoever was reported before it
        cam_key = cam or self._active_camera_name or self.config.camera_name
        last_tid = getattr(self, "_camera_last_alert_tid", {}).get(cam_key)
        cur_tid = getattr(state, "track_id", None)
        if last_tid is not None and cur_tid is not None and int(cur_tid) != int(last_tid):
            # Different person on the same camera: allow parallel multi-thief alerts without merging into Thief #1
            return INSERT_MERGE_SEC
        last_on_camera = self._camera_alert_times.get(cam_key, (float("inf"), 0.0))[0]
        next_act = state.acts.over and state.acts.last > 0.0
        # Somebody who came into the picture after that alert was no part of it (also: the same person under a new id)
        return REARM_GAP_SEC if next_act or state.first_seen > last_on_camera else None

    def _log_suppressed(self, tag: str, exc: BaseException, interval_sec: float = 60.0) -> None:
        """Log a recoverable error without flooding the log from per-frame code paths."""
        now = time.time()
        if now - self._suppressed_log_ts.get(tag, 0.0) >= interval_sec:
            self._suppressed_log_ts[tag] = now
            self._logger.warning("%s: %s: %s", tag, type(exc).__name__, exc)

    def trigger_test_alert(self) -> Dict[str, Any]:
        with self._frame_lock:
            frame = None if self._latest_raw_frame is None else self._latest_raw_frame.copy()

        if frame is None:
            frame = np.full((540, 960, 3), (24, 30, 44), dtype=np.uint8)
            cv2.rectangle(frame, (310, 60), (650, 500), (0, 0, 255), 3)
            cv2.putText(frame, "DENEME UYARISI", (385, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
            bbox = (310, 60, 650, 500)
        else:
            h, w = frame.shape[:2]
            bbox = (int(w * 0.25), int(h * 0.08), int(w * 0.75), int(h * 0.94))

        return self._emit_alert(
            frame=frame,
            bbox=bbox,
            confidence=0.95,
            reason=ALERT_MESSAGE,
            track_id=999,
        )

    def _hold_alert(self, state: PersonTrackState, held: Held) -> None:
        """Nobody is told before the hands have been looked at (`LastLook`)."""
        if not state.last_look.hold(held):
            return
        held.alert = self._keep_picture(held.alert)
        if self.camera is not None:  # it forgets its pictures after seven seconds
            held.alert["before"] = self.camera.snapshot_ring_buffer_before(held.alert["at"], float(self.config.clip_pre_seconds))
        self.hand_states.ask(state.hands, held.ts, wait=not self._async_temporal)
        if state not in self._waiting:
            self._waiting.append(state)

    @staticmethod
    def _keep_picture(alert: Dict[str, Any]) -> Dict[str, Any]:
        """The arrays belong to the picture analysed now and may be used for the next one."""
        return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in alert.items()}

    def _settle_waiting(self, now: float, camera: str = "") -> None:
        """Alerts whose last look is done go out, or not. `camera`: a picture of this one has just been analysed."""
        if camera:
            self._looked[camera] = now
        for state in list(self._waiting):
            look = state.last_look
            if look:
                self._settle(state, now)
            if not look:
                self._waiting.remove(state)
        self._settle_checks()
        self._settle_cues(now)

    def _settle(self, state: PersonTrackState, now: float) -> None:
        look = state.last_look
        # Several cameras take turns, so a person not seen for a moment may simply not have been looked at. A camera that
        # sends nothing any more, or in whose picture nothing moves, is another matter: then the person counts as gone.
        looked = self._looked.get((look.open or look.queue[0]).alert["camera_name"], now)
        looked = now if now - looked > CAMERA_QUIET_SEC else looked
        try:
            if look.open is not None:
                self.hand_states.ask(state.hands, looked, wait=not self._async_temporal)
            held = look.settle(looked, state.hands, state.last_seen, self.hand_states.works)
        except Exception:
            self.hand_states.failed("Eldeki esya degerlendirilemedi")
            held = look.settle(looked, state.hands, state.last_seen, False)
        if held is not None:
            self._examine(state, held, now)
        elif look.dropped and not look:
            state.pending_alert = None  # what was seen up to now came from the same harmless movement
            state.persistent.cues.clear()
            if look.dropped == "own":
                state.own_shown_until = now + 2.0
            self._logger.info("Uyari gonderilmedi: %s (kisi %s)", HAND_SKIPS.get(look.dropped, HAND_SKIPS["held"]), state.track_id)
            if look.dropped == "empty" and look.lost is not None:
                self._wonder(state, look.lost)
        look.lost = None  # it holds pictures

    def finish_recording(self, now: float) -> None:
        """A recording has ended: alerts that still wait are settled as if everybody had left the picture."""
        for _ in range(40):
            if not self._waiting and not self._cues:
                break
            now += 0.5
            self._settle_waiting(now, self._active_camera_name)

    def _settle_idle(self) -> None:
        """No new picture right now. An answer may have come all the same, or whoever caused an alert has left."""
        if not self._waiting and not self.clip_checks.waiting and not self._cues:
            return
        try:
            self._settle_waiting(time.time())
        except Exception:
            self._logger.exception("Bekleyen uyari gonderilemedi")

    def _examine(self, state: PersonTrackState, held: Held, now: float) -> None:
        """Before anybody is told, the AI on this computer watches the whole clip (`clip_ai`)."""
        alert, checks = held.alert, self.clip_checks
        camera, at = alert["camera"], float(alert["at"])
        if camera is None or held.trigger == "exit_without_checkout" or not checks.open:
            self._report(state, held, now)
            return
        same = checks.same_clip(state, at, held.moment)
        if same is not None:
            if same.held.weak and not held.weak:  # the stronger of the two
                same.held = replace(held, moment=held.moment or same.held.moment, alert=self._keep_picture(alert))
            return
        held.alert = self._keep_picture(alert)
        before = alert.get("before") or camera.snapshot_ring_buffer_before(at, BEFORE_SEC)
        if not checks.add(Check(state, held, camera, at, before, kept=alert.get("after") or [])):
            self._report(state, held, now)
        elif held.trigger == INSERT_TRIGGER:
            state.insertion.consume()

    def _wonder(self, state: PersonTrackState, held: Held) -> None:
        """Something was noticed that is not worth an alert. The AI may watch the clip, and only if it is sure somebody is told."""
        alert = held.alert
        camera, at = alert["camera"], float(alert["at"])
        if camera is None or not self.clip_checks.spare(time.time()):
            return
        held.alert = self._keep_picture(alert)
        before = alert.get("before") or camera.snapshot_ring_buffer_before(at, BEFORE_SEC)
        if self.clip_checks.add(Check(state, held, camera, at, before, sure_only=True)):
            self.hand_states.ask(state.hands, held.ts, wait=not self._async_temporal)

    def _mark_vlm_own_item(self, state: PersonTrackState, now: float, duration_sec: float = 5.0) -> None:
        """Gemini VLM confirmed the object is the shopper's own personal item.

        Immediately clears any red alert light / focus ring / pending local cues and arms a short
        own-item shield for this episode so the same own-item movement never lights up or notifies.
        Automatically disarms at once if the shopper reaches outward or into a shelf for a new item.
        """
        state.alert_shown_until = -1e9
        state.vlm_cleared_at = float(now)
        state.own_shown_until = max(float(getattr(state, "own_shown_until", -1e9)), float(now) + 4.0)
        state.own_return_suppress_until = max(
            float(getattr(state, "own_return_suppress_until", -1e9)), float(now) + float(duration_sec)
        )
        state.pending_alert = None
        if getattr(state, "last_look", None) is not None:
            state.last_look.clear()
        if getattr(state, "persistent", None) is not None:
            state.persistent.cues.clear()
        if getattr(state, "conceal_window", None) is not None:
            state.conceal_window.clear()
        if getattr(state, "shop_crop", None) is not None:
            state.shop_crop.reset()
        shield = getattr(state, "own_shield", None)
        if shield is not None and hasattr(shield, "arm_from_vlm"):
            shield.arm_from_vlm(float(now), duration_sec=float(duration_sec))
        focus_map = getattr(self, "_focus_until", None)
        if isinstance(focus_map, dict):
            tid_i = int(getattr(state, "track_id", -1))
            for k in [k for k in focus_map if len(k) == 2 and int(k[1]) == tid_i]:
                focus_map.pop(k, None)

    def _record_vlm_telemetry(self) -> None:
        verifier = getattr(self, "vlm_verifier", None)
        if verifier is None:
            return
        self.stats["vlm_status"] = {
            "resting": bool(getattr(verifier, "resting", False)),
            "no_answer": str(getattr(verifier, "no_answer", "") or ""),
            "calls_today": int(getattr(verifier, "calls_today", 0) or 0),
            "quota": dict(getattr(verifier, "last_quota", {}) or {}),
        }

    def _settle_checks(self) -> None:
        """Alerts whose clip has been watched go out, or not."""
        clock = time.time()
        for check in self.clip_checks.waiting:  # the hands are forgotten after a while
            if check.sure_only and check.hands is None and check.person.hands.known_until(check.held.ts) >= check.held.ts:
                check.hands = check.person.hands.say(check.held.ts)
        for check in self.clip_checks.step(clock) if self.clip_checks.waiting else ():
            state, held = check.person, check.held
            if check.sure_only and (check.verdict != CONFIRMED or check.hands == "own"):  # whose it is, the AI cannot know
                self._logger.info("Yapay zeka supheli ani dogrulamadi, uyari yok (kisi %s)", state.track_id)
            elif check.verdict == HARMLESS:
                self._logger.info("Uyari gonderilmedi: yapay zeka klipte gizleme gormedi (kisi %s)", state.track_id)
            elif not held.weak or held.moment or not 0.0 <= check.at - state.persistent.last_fired < PERSIST_COOLDOWN_SEC:
                held.alert.update(at=check.at, before=check.before, after=check.after, check=check)
                self._report(state, held, check.at)  # by the time it happened: the answers may come close together
                if not bool(getattr(self.config, "vlm_check_enabled", False)):
                    state.alert_shown_until = clock + ALERT_SHOWN_SEC
                    self._focus_until[held.alert["camera_name"], state.track_id] = clock + 5.0

    def _report(self, state: PersonTrackState, held: Held, now: float) -> None:
        """Tell the staff, unless it belongs to an alert they already have."""
        alert, trigger, cam = held.alert, held.trigger, held.alert["camera_name"]
        inp = held.inp
        reported_lately = 0.0 <= now - state.acts.last <= OWN_ITEM_DISTRUST_SEC
        shield = getattr(state, "own_shield", None)
        if (
            not reported_lately
            and trigger != "exit_without_checkout"
            and shield is not None
            and hasattr(shield, "is_vlm_own_vetoed")
            and shield.is_vlm_own_vetoed(now)
        ):
            state.alert_shown_until = -1e9
            if held.weak:
                state.persistent.last_fired = float("-inf")
            self._logger.info("Uyari atlandi (VLM kendi esyasi kalkani aktif): %s, kisi %s", cam, state.track_id)
            return
        strong = sustained_evidence(inp.t_mean, inp.t_checks, inp.conf_t, inp.t_dual)
        wait = VLM_CLEARED_WAIT_STRONG_SEC if strong else VLM_CLEARED_WAIT_SEC
        if not held.moment and 0.0 <= now - getattr(state, "vlm_cleared_at", -1e9) < wait:
            if held.weak:
                state.persistent.last_fired = float("-inf")  # nobody was told: the note may come once the wait is over
            return
        if held.weak:
            state.persistent.last_fired = now
        else:  # a weak panel note must not hold back a confirmed alert after it
            state.last_alert_time = now
            state.shop_crop.reset()
        if trigger == INSERT_TRIGGER:
            state.insertion.consume()
        paced = self._camera_alert_times.get(cam)
        level = alert_level(trigger, alert["calib_features"], held.inp.conf_t)
        if alert.get("check") is not None and alert["check"].verdict == CONFIRMED:
            level = "alarm"  # the rules saw it, and the AI that watched the whole clip as well
        next_ep = bool(
            state.episode.is_consecutive_episode(now)
            or (state.acts.over and state.acts.last > 0.0 and (now - state.acts.last) >= REARM_GAP_SEC)
        )
        window = self._merge_window(state, held.moment, cam)
        if 0.0 <= now - state.silenced_at < (INSERT_MERGE_SEC if level == "alarm" else window or CAMERA_ALERT_MERGE_SEC):
            level = None  # still the movement that was compared and dropped a moment ago
        else:
            level = self._camera_paced_level(
                level,
                now,
                trigger,
                window,
                cam,
                track_id=int(state.track_id),
                bbox=alert.get("bbox"),
                next_episode=next_ep,
            )
        state.acts.reported(now)
        if level is not None or held.moment:  # merged: the video of the alert just before shows the hand going in
            state.insertion.reported(now, 2 if level == "alarm" or trigger == INSERT_TRIGGER else 1)
        # Only paint the live box RED & focus ring here when Cloud VLM is OFF; when VLM is ON, _raise_alert() turns them on ONLY after Gemini confirms!
        if not bool(getattr(self.config, "vlm_check_enabled", False)):
            state.alert_shown_until = now + ALERT_SHOWN_SEC
            self._focus_until[held.alert["camera_name"], state.track_id] = now + 5.0
        if level == "alarm":
            state.last_alarm_time = now
        if level is not None:
            # Slice vlm_tube to the current episode BEFORE advancing episode_start_ts
            raw_vlm_tube = alert.get("vlm_tube")
            if raw_vlm_tube is not None and state.episode.episode_num >= 1:
                sliced_vlm = state.episode.slice_vlm_frames(raw_vlm_tube, getattr(state, "pinned_shelf_vlm_frame", None))
                if len(sliced_vlm) >= 2:
                    alert["vlm_tube"] = sliced_vlm
            ep_num = state.episode.record_alert(now)
            alert["episode_num"] = ep_num
            alert["reason"] = format_episode_reason(str(alert.get("reason", "")), ep_num)
            last_tids = getattr(self, "_camera_last_alert_tid", None)
            if isinstance(last_tids, dict):
                last_tids[cam] = int(state.track_id)
            self._raise_alert(state, held.inp, trigger, paced, level=level, **alert)

    def _tracks_of(self, camera_name: str) -> Tuple[Dict[int, PersonTrackState], Dict[int, PersonTrackState]]:
        """The people in front of a camera and those who have just left. `self.tracks` is of the camera analysed right now,
        which is another one by the time an alert that waited goes out."""
        slot = next((s for s in getattr(self, "slots", ()) if s.name == camera_name), None)
        if slot is not None:
            return slot.tracks, slot.lost_tracks
        return getattr(self, "tracks", {}), getattr(self, "_lost_tracks", {})

    def _people_paths(self, camera_name: str) -> Dict[int, List[Tuple[float, Tuple[float, float, float, float]]]]:
        """When and where everybody has been in front of a camera lately, by track id."""
        here, left = self._tracks_of(camera_name)
        people = [*list(left.items()), *list(here.items())]
        return {int(tid): list(st.path) for tid, st in people if getattr(st, "path", None)}

    def record_alert_feedback(self, alert_id: str, verdict: str, false_alarm_reason: str = "") -> Optional[Dict[str, Any]]:
        v_low = str(verdict or "").strip().lower()
        matched: Optional[Dict[str, Any]] = None
        for item in self.alerts_history:
            if str(item.get("id", "")) == str(alert_id):
                matched = item
                break
        result = self.alert_store.record_feedback(alert_id, verdict) if self.alert_store is not None else None
        if result is None and matched is not None and self.alert_store is not None:
            try:
                self.alert_store.save_alert(matched)
                result = self.alert_store.record_feedback(alert_id, verdict)
            except OSError:
                result = None
        new_status = "keep_evidence" if v_low == "keep_evidence" else (
            result["status"] if result else ("caught" if v_low in ("confirmed", "caught", "hirsizlik") else "false_alarm")
        )
        if matched is not None:
            matched["status"] = new_status
            if false_alarm_reason:
                matched["false_alarm_reason"] = false_alarm_reason
            matched["keep_evidence"] = v_low == "keep_evidence" or (new_status == "caught" and bool(matched.get("keep_evidence")))
            if new_status == "false_alarm":
                self._forget_clothes(matched)
        # Update Incident Case + structured false-alarm reason metadata
        try:
            self.incidents.record_feedback_meta(alert_id, verdict, reason=false_alarm_reason)
        except Exception as exc:
            self._logger.warning("Vaka geri bildirimi kaydedilemedi (%s): %s", alert_id, exc)
        # Feed Serverless Store-Local Auto-Calibrator & Pilot Active-Learning Labeled Archive (theft events ONLY)
        # Alerts read back from the database after a restart carry no event_type, only the reason text
        kind, why = str((matched or {}).get("event_type") or ""), str((matched or {}).get("reason") or "")
        is_theft_event = kind == "theft" or (not kind and why != FALL_ALERT_MESSAGE)
        if v_low != "keep_evidence" and is_theft_event:
            try:
                cal_sum = self.calibrator.record_verdict(alert_id, verdict, alert_record=matched)
                self.stats["calibration"] = cal_sum
            except Exception as exc:
                self._logger.warning("Magaza kalibrasyonu guncellenemedi: %s", exc)
            if self.config.active_learning_enabled:
                try:
                    self.active_learner.record_operator_label(matched, verdict, false_alarm_reason=false_alarm_reason)
                except Exception as exc:
                    self._logger.warning("Aktif ogrenme etiketi kaydedilemedi (%s): %s", alert_id, exc)
            vlm_ctx = getattr(self, "vlm_context", None)
            if vlm_ctx is not None:
                try:
                    cam_fb = str((matched or {}).get("camera_name") or self._active_camera_name or self.config.camera_name)
                    vlm_ctx.record_feedback(cam_fb, verdict, false_alarm_reason=false_alarm_reason)
                except Exception as exc:
                    self._logger.warning("Magaza VLM hafizasi guncellenemedi (%s): %s", alert_id, exc)
        out = dict(result or {"id": alert_id, "status": new_status})
        out["learned"] = self._learned_note(alert_id, v_low, matched, is_theft_event)
        told = getattr(self, "on_verdict", None)
        if told is not None:
            told(str(alert_id), new_status)
        return out

    def _forget_clothes(self, alert: Dict[str, Any]) -> None:
        """The alert was wrong, or its record is gone: nobody is looked for by the clothes of that person any more."""
        for memory, whom in (
            (getattr(self, "repeat_clothing", None), (str(alert.get("id", "")),)),
            (getattr(self, "cross_camera", None), (str(alert.get("camera_name", "")), int(alert.get("track_id") or 0))),
        ):
            if memory is not None:
                memory.forget(*whom)

    def clean_records(self) -> Dict[str, Any]:
        """Deletes what has been kept long enough, wherever this engine has it (the rule is in alert_store.py)."""
        if self.alert_store is None:
            return {"removed_files": 0, "freed_mb": 0.0, "expired": [], "forgotten": []}
        try:
            done = self.alert_store.cleanup()
            gone = set(done["expired"]) | set(done["forgotten"])
            for item in [a for a in self.alerts_history if str(a.get("id", "")) in gone]:
                item.update({key: "" for key in MEDIA_KEYS}, suspect_image_base64="", video_status="expired")
                if str(item.get("id", "")) in done["forgotten"]:
                    self.alerts_history.remove(item)
            self.incidents.forget_all_but(self.alert_store.ids())
        except (OSError, sqlite3.Error) as exc:
            self._logger.warning("Eski kayitlar silinemedi: %s", exc)
            return {"removed_files": 0, "freed_mb": 0.0, "expired": [], "forgotten": []}
        if done["removed_files"]:
            self._logger.info("Suresi dolan %d kayit dosyasi silindi (%.1f MB).", done["removed_files"], done["freed_mb"])
        told = getattr(self, "on_alerts_gone", None)
        if gone and told is not None:
            told(sorted(gone), False)
        return done

    def delete_alert(self, alert_id: str) -> bool:
        """Everything recorded of an alert goes now: pictures, video, copies, the row and its place in a case.

        Raises OSError when a file cannot be deleted, a video that is being watched for example."""
        aid = str(alert_id)
        row = self.alert_store.delete_alert(aid) if self.alert_store is not None else None
        shown = [a for a in self.alerts_history if str(a.get("id", "")) == aid]
        if row is None and not shown:
            return False
        self._deleted_alerts.append(aid)  # its clip may still be being recorded
        for item in shown:
            self.alerts_history.remove(item)
            self._forget_clothes(item)
        self.stats["total_alerts"] = len(self.alerts_history)
        self.incidents.forget([aid])
        told = getattr(self, "on_alerts_gone", None)
        if told is not None:
            told([aid], True)
        return True

    def _learned_note(self, alert_id: str, verdict: str, alert: Optional[Dict[str, Any]], is_theft: bool) -> Dict[str, Any]:
        """What the verdict changed, in words for the person who gave it."""
        if verdict == "keep_evidence":
            return {"applied": False, "text": "Kanıt saklandı."}
        if not is_theft:
            return {"applied": False, "text": "Karar kaydedildi."}
        cam = str((alert or {}).get("camera_name") or "")
        if self.calibrator.memory.verdict_of(alert_id) is None:
            return {"applied": False, "text": "Karar kaydedildi. Bu uyarının hareket izi olmadığı için hemen ayar yapılamadı."}
        wrong, right = self.calibrator.memory.counts(cam)
        what = (
            "Öğrenildi: aynı hareket bu kamerada artık uyarı vermez."
            if verdict in ("false_alarm", "false", "yanlis")
            else "Öğrenildi: bu harekete benzeyenler bu kamerada artık daha kolay yakalanır."
        )
        return {"applied": True, "text": f"{what} ({cam}: {right} doğru, {wrong} yanlış örnek)"}

    def _check_zone_rules(self, frame: np.ndarray, now: float) -> None:
        cam_z_rules = self.zone_manager.zones.get(self._active_camera_name) or {}
        if not (cam_z_rules.get("restricted") or cam_z_rules.get("loitering")) or self._frame_people is None:
            return
        ids, boxes, kps_seq, confs_seq = self._frame_people
        people = []
        for idx, (tid, box) in enumerate(zip(ids, boxes)):
            kp = kps_seq[idx] if (kps_seq is not None and idx < len(kps_seq)) else None
            cf = confs_seq[idx] if (confs_seq is not None and idx < len(confs_seq)) else None
            people.append((int(tid), box, kp, cf))
        if not people:
            return
        fh, fw = frame.shape[:2]
        loiter_sec = float(self.config.loiter_seconds if self.config.loiter_seconds != 60.0 else self.config.loitering_seconds)
        z_events = self.zone_rules.update(
            self._active_camera_name,
            cam_z_rules,
            people,
            (fw, fh),
            now,
            loiter_seconds=max(1.0, loiter_sec),
        )
        for zev in z_events:
            self._emit_alert(
                frame=frame,
                bbox=tuple(int(v) for v in zev["bbox"]),
                confidence=0.88,
                reason=str(zev["reason"]),
                track_id=int(zev["track_id"]),
                calib_features={"trigger": str(zev["event_type"]), "dwell_sec": float(zev.get("dwell_sec", 0.0))},
                level="alarm",
                event_type=str(zev["event_type"]),
            )

    def _goes_to_telegram(self, level: str, event_type: str) -> bool:
        """Every confirmed alarm goes to Telegram Patron + Cashier/Security recipients, what is not certain to the owner alone
        (`send_telegram_alert_async`), and only with `notify_suspects`."""
        from pilot_store_features import resolve_telegram_recipients

        if time.time() < self._telegram_muted_until:
            return False
        wanted = level == "alarm" or self.config.notify_suspects
        has_rcpt = bool(
            resolve_telegram_recipients(
                self.config.telegram_chat_id,
                getattr(self.config, "telegram_staff_chat_ids", ""),
                role="alarm" if level == "alarm" else "note",
            )
            or str(self.config.telegram_chat_id or "").strip()
        )
        return bool(wanted and self.config.telegram_bot_token and has_rcpt)

    def _alarm_followed(self, camera: str, track_id: int, alert_ts: float) -> bool:
        """A note turned into an alarm while its clip was recording: the alarm brings its own video, one message is enough."""
        person, ts = self._last_alarm.get(camera, (-1, 0.0))
        return person == track_id and 0.0 < ts - alert_ts < REARM_GAP_SEC

    def _movement_trace(self, tube: List[np.ndarray], spare: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """The movement in these pictures as the main video model sees it; `spare`: its last answer about this person."""
        self._load_aux_once()
        while 0 < len(tube) < 4:  # the model takes four pictures or more
            tube = [p for p in tube for _ in range(2)]
        ready = bool(tube) and self.temporal_verifier is not None and getattr(self.temporal_verifier, "available", False)
        res = self.temporal_verifier.predict_with_embedding(tube) if ready else None
        return spare if res is None or res[3] is None else res[3]

    def _store_vlm_context(self, camera_name: str) -> str:
        """Build sanitized per-store/camera dynamic context memory for Gemini VLM."""
        parts: List[str] = []
        vctx = getattr(self, "vlm_context", None)
        if vctx is not None:
            try:
                base = vctx.build_context(
                    camera_name,
                    sector=str(getattr(self.config, "sector", "market") or "market"),
                    custom_notes=str(getattr(self.config, "store_vlm_notes", "") or ""),
                )
                if base:
                    parts.append(base)
            except Exception:
                pass
        if bool(getattr(self.config, "basket_filter_enabled", True)):
            bcol = str(getattr(self.config, "basket_color", "auto") or "auto")
            parts.append(
                f"Open retail shopping baskets ({bcol}) and carts are normal checkout carry, NOT theft."
            )
        phb = getattr(self, "peak_hour_booster", None)
        if phb is not None:
            try:
                phb.update_from_alerts(self.alerts_history)
                pnote = phb.context_note()
                if pnote:
                    parts.append(pnote)
            except Exception:
                pass
        return " | ".join(parts)[:280]

    def _raise_alert(
        self, state: PersonTrackState, inp: DecisionInputs, trigger: str, paced: Optional[Tuple[float, float]], **alert: Any
    ) -> None:
        """Send out an alert about a person and keep what the movement looked like, so that a verdict can teach something.

        The last answer of the video model about them will not do: a quick alert comes before the first one, and otherwise
        it may show what they did seconds before the act. So the model is asked about the pictures up to now. Where staff
        called an alert of this camera wrong, the new one waits for that answer (TRACE_WAIT_SEC at most, meanwhile its
        video goes on) and is dropped when it is the same movement again (`level_after_verdicts`).

        `paced`: last alert times of this camera before this one; a dropped alert must not hold back the next person's.
        """
        tube, spare = alert.pop("tube"), alert.pop("spare")
        vlm_tube = alert.pop("vlm_tube", None) or tube
        unanswered = alert.pop("unanswered", False)
        cam, camera, memory = alert["camera_name"], alert["camera"], self.calibrator.memory
        reserved = self._camera_alert_times.get(cam)
        use_cloud_vlm = bool(getattr(self.config, "vlm_check_enabled", False)) and trigger != "exit_without_checkout" and not unanswered
        if self._profile_key == "eco" and not use_cloud_vlm:
            self._emit_alert(**alert)  # no video model and no cloud VLM
            clock_now = max(float(inp.now), float(getattr(state, "last_seen", 0.0) or 0.0))
            state.alert_shown_until = max(float(getattr(state, "alert_shown_until", 0.0)), clock_now + ALERT_SHOWN_SEC)
            focus_map = getattr(self, "_focus_until", None)
            if isinstance(focus_map, dict):
                focus_map[cam, state.track_id] = clock_now + 5.0
            return
        # One incident, one question: was the cloud AI asked about this person a moment ago?
        kind = QuestionBudget.ALARM if alert["level"] == "alarm" else QuestionBudget.NOTE
        people: People = ()
        earlier: Optional[Question] = None
        asked: List[Question] = []  # the last one is the one this alert goes by
        if use_cloud_vlm:
            people = ((int(state.track_id), alert["bbox"]),)
            earlier = self.questions.about(cam, people, inp.now, IncidentQuestions.KNOWN_SEC)
            if earlier is not None and not self.questions.take(earlier) and earlier.answer_for(inp.now) is None:
                earlier = None  # it was about something else
            if earlier is not None and earlier.rang or earlier is None and not self._may_ask(kind):
                use_cloud_vlm = False  # called a thief a moment ago, or no answer to be had: the engine's own level stands
            else:
                asked.append(earlier or self.questions.ask(cam, people, inp.now, Question.ALERT))
        waits = memory.counts(cam)[0] > 0 or use_cloud_vlm
        if waits:
            alert = self._keep_picture(alert)
        if waits and camera is not None and alert.get("before") is None:  # it forgets its pictures after seven seconds
            alert["before"] = camera.snapshot_ring_buffer_before(alert["at"], float(self.config.clip_pre_seconds))
        turn, sent = threading.Lock(), []  # the id of the alert once it is out, "" when it was dropped
        emitted_ref: List[Dict[str, Any]] = []
        limit_ref: List[threading.Timer] = []

        def _rings_unseen() -> bool:
            """The cloud AI gave no answer (quota, network): only a sure, repeated act of a person rings without it.

            Every note of the common triggers used to become an alarm then. On four recordings of ordinary shoppers that
            meant 23 phone alarms instead of 6."""
            return float(alert.get("confidence") or 0.0) >= 0.75 and int(alert.get("episode_num") or 1) >= 2

        def _by_cloud(vlm_res: Dict[str, Any], level: str, reason: str) -> Tuple[Optional[str], str]:
            new, why = apply_vlm_verdict(vlm_res, level, trigger, reason, _from_shelf(state, inp.now))
            if new == "alarm" and asked and asked[-1].theft and not self.questions.rings(asked[-1]) and level != "alarm":
                return level, reason  # another alert of the same incident has rung already
            return new, why

        def _go_on(vec: Optional[np.ndarray] = None, answered: bool = False, vlm_res: Optional[Dict[str, Any]] = None) -> None:
            if answered and limit_ref:
                try:
                    limit_ref[0].cancel()
                except Exception:
                    pass
            late_upgrade_ev: Optional[Dict[str, Any]] = None
            with turn:  # the answer and the end of the waiting time may come together
                if not sent:
                    level = alert["level"]
                    if memory.counts(cam)[0] > 0 and vec is not None:
                        level = level_after_verdicts(inp, trigger, level, memory.shift(cam, vec))
                    if level is not None and use_cloud_vlm and vlm_res is not None:
                        level, new_reason = _by_cloud(vlm_res, level, str(alert.get("reason", "")))
                        alert["reason"] = new_reason
                        if vlm_res.get("available"):
                            cf = alert.get("calib_features")
                            if isinstance(cf, dict):
                                cf["vlm_verdict"] = str(vlm_res.get("verdict", ""))
                                cf["vlm_conf"] = float(vlm_res.get("confidence") or 0.0)
                            # It answered and did not see a theft: a note stays a note (panel; Telegram with `notify_suspects`).
                        else:
                            vlm_err = str(vlm_res.get("reason") or "unavailable")
                            self._logger.warning("Bulut VLM cevap vermedi (%s): yerel kararla devam ediliyor (%s, %s)", vlm_err, cam, trigger)
                            if level == "suspect" and _rings_unseen():
                                level = "alarm"
                    elif level == "suspect" and use_cloud_vlm and vlm_res is None and not answered:
                        # Wait-limit timer fired before VLM replied (slow network / 2-stage escalation)
                        self._logger.warning("Bulut VLM zaman asimina ugradi: yerel kararla devam ediliyor (%s, %s)", cam, trigger)
                        if _rings_unseen():
                            level = "alarm"
                    if level != alert["level"] and reserved is not None and self._camera_alert_times.get(cam) == reserved:
                        before = paced or (float("-inf"), float("-inf"))
                        if level is None:
                            self._camera_alert_times[cam] = before
                        elif level == "alarm":
                            self._camera_alert_times[cam] = (reserved[0], max(reserved[0], before[1]))
                        else:
                            self._camera_alert_times[cam] = (reserved[0], before[1])
                    if level is None:
                        sent.append("")
                        dropped_by_vlm = bool(use_cloud_vlm and vlm_res and vlm_res.get("available"))
                        if dropped_by_vlm:
                            state.vlm_cleared_at = inp.now
                            if abs(state.last_alert_time - inp.now) < 1.0:
                                state.last_alert_time = float("-inf")
                            if abs(state.persistent.last_fired - inp.now) < 1.0:
                                state.persistent.last_fired = float("-inf")
                            if abs(state.episode.last_alert_ts - inp.now) < 1.0:
                                state.episode.episode_num = max(0, state.episode.episode_num - 1)
                                state.episode.rearmed = True
                                state.episode.last_alert_ts = float("-inf") if state.episode.episode_num == 0 else state.episode.last_alert_ts
                            if is_own_item_verdict(vlm_res):
                                self._mark_vlm_own_item(state, inp.now)
                        else:
                            state.silenced_at = inp.now
                        state.alert_shown_until = -1e9
                        self.stats["learned_skips"] = int(self.stats.get("learned_skips", 0)) + 1
                        skip_src = f"VLM:{(vlm_res or {}).get('verdict', 'normal')}" if dropped_by_vlm else "verdict_memory"
                        self._logger.info("Uyari gonderilmedi (%s): %s, %s", skip_src, cam, trigger)
                        return
                    alert["level"] = level
                    ev_out = self._emit_alert(**alert)
                    clock_now = max(float(inp.now), float(getattr(state, "last_seen", 0.0) or 0.0))
                    state.alert_shown_until = max(float(getattr(state, "alert_shown_until", 0.0)), clock_now + ALERT_SHOWN_SEC)
                    focus_map = getattr(self, "_focus_until", None)
                    if isinstance(focus_map, dict):
                        focus_map[cam, state.track_id] = clock_now + 5.0
                    emitted_ref.append(ev_out)
                    sent.append(str(ev_out.get("id", "")))
                    memory.expect(sent[0], cam)
                else:
                    # Late VLM confirmation after wait timer: retroactively upgrade suspect -> alarm & send Telegram!
                    if (
                        answered
                        and sent[0]
                        and emitted_ref
                        and use_cloud_vlm
                        and vlm_res is not None
                        and vlm_res.get("available")
                        and str(emitted_ref[0].get("level", "")) == "suspect"
                    ):
                        up_lvl, up_reason = _by_cloud(vlm_res, "suspect", str(emitted_ref[0].get("reason", "")))
                        if up_lvl == "alarm":
                            emitted_ref[0]["level"] = "alarm"
                            emitted_ref[0]["reason"] = readable(up_reason)
                            late_upgrade_ev = dict(emitted_ref[0])
                if answered and sent[0]:
                    try:
                        memory.remember(sent[0], cam, vec)
                    except OSError as exc:
                        self._logger.warning("Hareket izi kaydedilemedi: %s", exc)
            if late_upgrade_ev is not None:
                if self.alert_store is not None:
                    try:
                        self.alert_store.save_alert(late_upgrade_ev)
                    except Exception:
                        pass
                if self._goes_to_telegram("alarm", str(late_upgrade_ev.get("event_type", "theft"))):
                    vp_str = str(late_upgrade_ev.get("video_path") or "")
                    vp_path = Path(vp_str) if self.config.telegram_video and vp_str and Path(vp_str).is_file() else None
                    send_telegram_alert_async(
                        self.config.telegram_bot_token,
                        self.config.telegram_chat_id,
                        late_upgrade_ev,
                        video_path=vp_path,
                        logger=self._logger,
                        ad_footer=self.config.ad_telegram_footer,
                        reply_markup=build_alert_inline_keyboard(str(late_upgrade_ev.get("id", ""))),
                        extra_chat_ids=str(getattr(self.config, "telegram_staff_chat_ids", "") or ""),
                    )
                    self._logger.info("Geciken VLM onayi ile Telegram alarmi gonderildi: id=%s", late_upgrade_ev.get("id", ""))

        def _ask() -> None:
            vec: Optional[np.ndarray] = None
            vlm_res: Optional[Dict[str, Any]] = None
            # Call Cloud VLM FIRST (zero CPU R(2+1)D stall before sending frames to Gemini!)
            if use_cloud_vlm:
                question = asked[0]
                if question is earlier:
                    question.done.wait(VLM_ANSWER_SEC)
                    vlm_res = question.answer_for(inp.now)
                    if vlm_res is None and self._may_ask(kind):
                        question = self.questions.ask(cam, people, inp.now, Question.ALERT)
                        asked.append(question)
                if question is not earlier:
                    try:
                        eff_vlm_tube, post_added = collect_post_trigger_frames(
                            vlm_tube,
                            lambda: list(state.vlm_tube),
                            float(inp.now),
                            wait_sec=0.0,
                            is_running=lambda: bool(getattr(self, "running", True)),
                        )
                        vlm_res = self.vlm_verifier.verify(
                            eff_vlm_tube,
                            trigger=trigger,
                            camera_name=cam,
                            blur_faces=True,
                            escalate_borderline=True,
                            distant_cctv=bool(float(getattr(inp, "height_frac", 1.0)) < 0.34),
                            store_context=self._store_vlm_context(cam),
                            has_post_trigger=(post_added > 0),
                        )
                    except Exception as exc:
                        self._logger.warning("Bulut VLM dogrulama hatasi: %s", exc)
                    self.questions.answered(question, vlm_res)
                    self._record_vlm_telemetry()
            if self._profile_key != "eco" and (not use_cloud_vlm or memory.counts(cam)[0] > 0 or (vlm_res and vlm_res.get("verdict") == "theft")):
                try:
                    self._pace_video_models()
                    vec = self._movement_trace(tube, spare)
                except Exception as exc:
                    self._logger.warning("Hareket izi alinamadi: %s", exc)
            _go_on(vec, True, vlm_res)

        if waits:
            base_trace_wait = _trace_wait_sec()
            wait_limit = max(base_trace_wait, VLM_ANSWER_SEC) if use_cloud_vlm else base_trace_wait
            self._alarm_wait_until = time.time() + wait_limit
            limit = threading.Timer(wait_limit, _go_on)
            limit.daemon = True
            limit_ref.append(limit)
            limit.start()
        else:
            _go_on()
        if self._async_temporal:
            if use_cloud_vlm:
                # Run Cloud VLM alert verification on its own thread so slow CPU R(2+1)D jobs never stall Telegram alarms
                threading.Thread(target=_ask, name=f"vlm-alert-{state.track_id}", daemon=True).start()
            else:
                self._temporal_worker.submit_first(_ask)
        else:  # measuring tools
            _ask()

    def _may_ask(self, kind: int) -> bool:
        verifier = getattr(self, "vlm_verifier", None)
        if getattr(verifier, "resting", False):
            return False  # the quota is used up or the line is down: whatever is certain goes out at once
        budget = getattr(verifier, "budget", None)
        return budget is None or budget.take(kind)

    def _alert_pending(self, person: PersonTrackState) -> bool:
        """An alert about them is ready, and their hands or its clip are still being looked at."""
        return bool(person.last_look) or any(c.person is person and not c.sure_only for c in self.clip_checks.waiting)

    def _settle_cues(self, now: float) -> None:
        """The cloud AI is asked about the cues whose turn has come, unless the rules have raised an alert meanwhile: then
        that one asks. What nobody could answer is not simply forgotten (`_unanswered`)."""
        for cue in list(self._cues):
            waited = now - cue.since
            told = max(max(p.last_alert_time, p.last_alarm_time, p.persistent.last_fired) for p in cue.persons)
            wait = CUE_HELD_SEC if any(self._alert_pending(p) for p in cue.persons) else 0.0 if cue.urgent else CUE_WAIT_SEC
            if told < cue.at and not cue.failed and -1.0 <= waited < wait:
                continue
            self._cues.remove(cue)
            if told >= cue.at:
                continue
            if cue.failed:
                self._unanswered(cue, now)
            elif cue.new_act or not self.questions.quiet(cue.camera, cue.people, cue.at, cue.prio):
                p0 = cue.persons[0]
                p0_reported = 0.0 <= cue.at - p0.acts.last <= OWN_ITEM_DISTRUST_SEC
                if not p0_reported and getattr(p0, "own_shield", None) is not None and p0.own_shield.is_vetoed(cue.at):
                    continue
                if cue.at < p0.own_shown_until:
                    cue.held = None  # they have just put back their own item: without an answer nobody is told
                if self._may_ask((QuestionBudget.STRONG, QuestionBudget.MEDIUM, QuestionBudget.WEAK)[min(cue.prio, 2)]):
                    cue.ask(self.questions.ask(cue.camera, cue.people, cue.at, cue.prio))
                else:
                    self._unanswered(cue, now)

    def _no_answer(self, cue: Cue, question: Question) -> None:
        """For the threads that ask."""
        if not self.questions.answered(question, None):  # else an alert waits for it and asks itself now
            cue.failed = True
            self._cues.append(cue)  # `_settle_cues` goes on with it

    def _unanswered(self, cue: Cue, now: float) -> None:
        """No answer (quota, network). A strong cue becomes a note, unless the hands show that nothing was taken."""
        self.stats["vlm_unanswered"] = int(self.stats.get("vlm_unanswered", 0)) + 1
        person, held = cue.persons[0], cue.held
        said = person.hands.say(cue.at) if held is not None and self.hand_states.works else ""
        if (
            held is None
            or said in ("held", "wait", "out")
            or harmless(held.inp, said)
            or not cue.new_act and 0.0 <= cue.at - person.persistent.last_fired < PERSIST_COOLDOWN_SEC
        ):
            self._logger.info("Kontrol cevapsiz kaldi, uyari yok (%s, kisi %s)", cue.camera, person.track_id)
            return
        self._examine(person, held, now)

    def _maybe_cloud_vlm_rescue(
        self,
        *,
        state: PersonTrackState,
        now: float,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        kps: Optional[np.ndarray],
        confs: Optional[np.ndarray],
        bag_box: Optional[Tuple[int, int, int, int]],
        calib_features: Dict[str, float],
        camera_name: str,
        trigger_kind: str = "vlm_candidate",
        escalate_borderline: bool = False,
        custom_prefix: str = "",
        distant_cctv: bool = False,
        min_gap_sec: float = 5.0,
        extra_baseline_frame: Optional[Any] = None,
        cue_summary: str = "",
        inp: Optional[DecisionInputs] = None,
    ) -> None:
        """Silently asks Cloud VLM (2-stage Gemini with Pro reasoning) about mid-confidence local cues.

        Not at once: one incident is to cost one question (`_settle_cues`). `inp`: what the rules saw at this moment.

        Uses the lossless prioritized `ConcurrentVLMDispatcher` (6 parallel workers + 16-slot queue
        keyed by `(camera, track_id, episode_num)`) so simultaneous thieves and back-to-back episodes
        after hand reset are NEVER dropped and NEVER contaminated with Episode #1's stale frames.
        """
        tid = int(state.track_id)
        reported_lately_v = 0.0 <= now - state.acts.last <= OWN_ITEM_DISTRUST_SEC
        if not reported_lately_v and getattr(state, "own_shield", None) is not None and state.own_shield.is_vetoed(now):
            return
        if now < state.last_vlm_rescue_ts:
            state.last_vlm_rescue_ts = -1e9
        rival = next((c for c in self._cues if c.about(state) and not c.failed), None)
        if rival is None and now - state.last_vlm_rescue_ts < float(min_gap_sec):
            return
        ep_gap = min(REARM_GAP_SEC, float(min_gap_sec))
        ep_ready = state.episode.can_fire_next(now, min_gap_sec=ep_gap)
        long_cd = max(15.0, float(self.config.cooldown_seconds))
        since_last = now - max(state.last_alert_time, state.last_alarm_time)
        if state.episode.episode_num > 0:
            if not ep_ready and since_last < long_cd:
                return
        elif since_last < long_cd and not state.acts.again(now):
            return

        # Slice vlm_tube strictly to the current episode so Episode #2 never sees Episode #1's frames
        pinned_f = extra_baseline_frame if extra_baseline_frame is not None else getattr(state, "pinned_shelf_vlm_frame", None)
        vlm_frames = state.episode.slice_vlm_frames(list(state.vlm_tube), pinned_f)
        if len(vlm_frames) < 2:
            return

        next_ep_idx = int(state.episode.episode_num) + 1
        job_key = (str(camera_name), tid, next_ep_idx, round(float(now), 2))
        if trigger_kind in (
            "shelf_sweep",
            "fast_snatch_conceal",
            "pose_rule",
            "bag_rule",
            INSERT_TRIGGER,
            "shelf_reach_conceal",
            "object_tracked_conceal",
            "multi_cue_corroborated",
            "grab_and_run",
            "open_bag_drop",
            "waistband_tuck",
        ):
            prio = 0
        elif escalate_borderline or trigger_kind in (
            INSERT_TRIGGER,
            "bag_rule",
            "item_vanish_conceal",
            "bulge_conceal",
            "walkout_unpaid_exit",
            "in_store_consumption",
            "package_tamper_detag",
            "crouch_conceal",
        ):
            prio = 1
        elif distant_cctv:
            prio = 2
        else:
            prio = 3

        people = ((tid, tuple(int(v) for v in bbox)),)
        new_act = state.episode.is_consecutive_episode(now, min_gap_sec=ep_gap)
        if rival is not None and rival.prio <= prio or not new_act and self.questions.quiet(camera_name, people, now, prio):
            return
        crop_frames = list(state.crop_tube)
        spare_emb = state.last_emb_512
        frame_copy = frame.copy()
        kps_copy = None if kps is None else np.asarray(kps, dtype=np.float32).copy()
        confs_copy = None if confs is None else np.asarray(confs, dtype=np.float32).copy()
        co_present_copy = sorted(
            t for t in getattr(self, "_frame_co_present", {}).get(camera_name, set()) if int(t) != tid
        )
        now_wall = time.time()
        c_ts = float(getattr(state, "last_conceal_wall_ts", 0.0) or 0.0)
        at_ts = c_ts if (c_ts > 0.0 and 0.0 <= (now_wall - c_ts) <= 15.0) else now_wall
        cam_ref = self.camera
        before = cam_ref.snapshot_ring_buffer_before(at_ts, float(self.config.clip_pre_seconds)) if cam_ref is not None else None
        memory = self.calibrator.memory
        base_msg = f"{custom_prefix} {ALERT_MESSAGE}".strip() if custom_prefix else ALERT_MESSAGE
        urgent = trigger_kind in (
            "grab_and_run",
            "fast_snatch_conceal",
            "pose_rule",
            "bag_rule",
            INSERT_TRIGGER,
            "object_tracked_conceal",
        )

        def _worker(question: Question) -> None:
            with self._vlm_rescue_lock:
                self._vlm_rescue_inflight.add(tid)
                self._camera_vlm_rescue_ts[camera_name] = now
            try:
                after = cam_ref.snapshot_ring_buffer_after(at_ts) if cam_ref is not None else None  # soon forgotten
                # Zero artificial post-trigger sleep: send available frames immediately for instant alert speed!
                eff_frames, post_added = collect_post_trigger_frames(
                    vlm_frames,
                    lambda: list(state.vlm_tube),
                    float(now),
                    wait_sec=0.0,
                    is_running=lambda: bool(getattr(self, "running", True)),
                )
                # Upgrade #3: On low-res RTSP Sub-Stream cameras, grab 1 crisp 1080p/4K Main-Stream HD keyframe on demand
                ms_grab = getattr(self, "mainstream_grabber", None)
                cam_src = str(getattr(cam_ref, "source", "") or "")
                if (
                    distant_cctv
                    and ms_grab is not None
                    and cam_src.lower().startswith("rtsp://")
                    and frame_copy.shape[1] <= 720
                ):
                    fh_f, fw_f = max(1, frame_copy.shape[0]), max(1, frame_copy.shape[1])
                    nb = (
                        bbox[0] / float(fw_f),
                        bbox[1] / float(fh_f),
                        bbox[2] / float(fw_f),
                        bbox[3] / float(fh_f),
                    )
                    hd_pair = ms_grab.grab_hd_person_and_context(
                        cam_src, nb, blur_face=True, prepare=getattr(cam_ref, "prepare_frame", None)
                    )
                    if hd_pair is not None:
                        eff_frames.append((float(now) + 0.15, hd_pair[0], None, hd_pair[1], None, ()))  # the heads are hidden already

                store_ctx_full = self._store_vlm_context(camera_name)
                if cue_summary:
                    store_ctx_full = f"{cue_summary} | {store_ctx_full}".strip(" |")[:280]
                res = self.vlm_verifier.verify(
                    eff_frames,
                    trigger=trigger_kind,
                    camera_name=camera_name,
                    blur_faces=True,
                    escalate_borderline=escalate_borderline,
                    distant_cctv=distant_cctv,
                    store_context=store_ctx_full,
                    has_post_trigger=(post_added > 0),
                )
                verdict = str(res.get("verdict") or "").lower()
                conf = float(res.get("confidence") or 0.0)
                reason_tr = str(res.get("reason_tr") or "").strip()
                item_seen = str(res.get("item_seen") or "").strip().lower()
                hand_after = str(res.get("hand_after") or "").strip().lower()
                cot_veto = (
                    hand_after == "put_back"
                    or (
                        item_seen == "no"
                        and trigger_kind not in ("grab_and_run", "bulge_conceal")
                    )
                )
                # Tiered VLM acceptance (zero empty-hand false alarms + crisp recall on corroborated/fast cues):
                min_vlm_conf = (
                    0.70
                    if (prio == 0 or (escalate_borderline and bool(res.get("escalated"))))
                    else (0.74 if prio == 1 else 0.82)
                )
                self._record_vlm_telemetry()
                self._logger.info(
                    "VLM aday sonucu (%s, %s): avail=%s verdict=%s conf=%.2f (esik=%.2f) item=%s hand=%s%s",
                    camera_name,
                    trigger_kind,
                    bool(res.get("available")),
                    verdict,
                    conf,
                    min_vlm_conf,
                    item_seen or "-",
                    hand_after or "-",
                    f" reason={res.get('reason')}" if not res.get("available") and res.get("reason") else "",
                )
                if not res.get("available"):
                    if cue.held is not None:
                        cue.held.alert["after"] = after
                    self._no_answer(cue, question)
                    return
                if self.questions.answered(question, res):
                    return  # the rules have raised an alert meanwhile, and it goes by this answer
                if is_own_item_verdict(res):
                    self._mark_vlm_own_item(state, now)
                    self._logger.info("VLM kendi esyasi dogruladi -> isik/bildirim engellendi (%s, kisi %s)", camera_name, tid)
                    return
                if verdict == "theft" and not cot_veto and conf >= min_vlm_conf:
                    eats = eats_or_drinks(res, trigger_kind)
                    level = "suspect" if eats and not _from_shelf(state, now) else "alarm"
                    if level != "alarm" and 0.0 <= now - state.eating_noted_ts < EATING_NOTE_SEC:
                        return
                    vec: Optional[np.ndarray] = None
                    try:
                        vec = self._movement_trace(crop_frames, spare_emb)
                    except Exception as exc:
                        self._logger.warning("VLM aday hareket izi alinamadi: %s", exc)
                    if memory.counts(camera_name)[0] > 0 and vec is not None and memory.shift(camera_name, vec) >= 0.14:
                        self.stats["learned_skips"] = int(self.stats.get("learned_skips", 0)) + 1
                        self._logger.info("Uyari gonderilmedi (verdict_memory/vlm_candidate): %s", camera_name)
                        return
                    if level == "alarm" and not self.questions.rings(question):
                        return
                    feats = dict(calib_features)
                    feats["vlm_verdict"] = verdict
                    feats["vlm_conf"] = conf
                    msg = EATING_MESSAGE if eats else base_msg
                    if reason_tr:
                        msg += f" [AI Dogrulama: {reason_tr}]"
                    if level == "alarm":
                        ep_num = state.episode.record_alert(now)
                        msg = format_episode_reason(msg, ep_num)
                        state.last_alert_time = now
                        state.last_alarm_time = now
                        state.acts.reported(now)
                        state.alert_shown_until = time.time() + ALERT_SHOWN_SEC
                        self._focus_until[camera_name, tid] = now + 5.0
                        self._camera_last_alert_tid[camera_name] = tid
                        CameraPacer(
                            times=self._camera_alert_times,
                            recent_alarms=self._camera_recent_alarms,
                        ).record_external_alarm(camera_name, now, track_id=tid, bbox=bbox)
                    else:  # nothing was hidden: it holds back no alert about them
                        ep_num = max(1, int(state.episode.episode_num))
                        state.eating_noted_ts = now
                    ev = self._emit_alert(
                        frame=frame_copy,
                        bbox=bbox,
                        confidence=max(0.82, min(0.99, conf)),
                        reason=msg,
                        track_id=tid,
                        kps=kps_copy,
                        confs=confs_copy,
                        bag_box=bag_box,
                        calib_features=feats,
                        level=level,
                        camera_name=camera_name,
                        camera=cam_ref,
                        at=at_ts,
                        before=before,
                        after=after,
                        episode_num=ep_num,
                        co_present_tids=co_present_copy,
                    )
                    aid = str(ev.get("id", ""))
                    if aid and vec is not None:
                        try:
                            memory.remember(aid, camera_name, vec)
                        except OSError as exc:
                            self._logger.warning("VLM aday hareket izi kaydedilemedi: %s", exc)
            except Exception as exc:
                self._logger.warning("Bulut VLM aday dogrulama hatasi: %s", exc)
                if not question.done.is_set():
                    self._no_answer(cue, question)
            finally:
                with self._vlm_rescue_lock:
                    self._vlm_rescue_inflight.discard(tid)

        def _send(question: Question) -> None:
            dispatcher = getattr(self, "_vlm_dispatcher", None)
            if dispatcher is not None:
                if not dispatcher.submit(job_key, lambda: _worker(question), priority=prio, async_mode=bool(self._async_temporal)):
                    self._no_answer(cue, question)
                self.stats["vlm_queue"] = dispatcher.stats()
            elif self._async_temporal:
                threading.Thread(target=_worker, args=(question,), name=f"vlm-rescue-{tid}", daemon=True).start()
            else:
                _worker(question)

        cue = Cue(
            camera_name, (state,), people, now, prio, _send, now if rival is None else rival.since, new_act=new_act, urgent=urgent
        )
        # Without an answer only multi-corroborated / tracked-object / sprint cues become an unanswered note;
        # single-signal pose/fast-snatch cues MUST be verified by Gemini so empty-hand gestures NEVER false-alarm!
        _unanswered_ok = trigger_kind in (
            "grab_and_run",
            "shelf_sweep",
            "object_tracked_conceal",
            "multi_cue_corroborated",
            "open_bag_drop",
            "waistband_tuck",
        )
        if prio == 0 and _unanswered_ok and inp is not None:
            cue.held = Held(now, trigger_kind, trigger_kind, inp, False, {
                "frame": frame_copy, "bbox": bbox, "kps": kps_copy, "confs": confs_copy, "bag_box": bag_box, "at": at_ts,
                "tube": crop_frames, "vlm_tube": vlm_frames, "spare": spare_emb, "before": before, "unanswered": True,
                "confidence": max(0.60, min(0.75, max(inp.s_peak, inp.t_shop, inp.mm_p or 0.0))),
                "reason": base_msg.replace("KRITIK: ", ""), "track_id": tid, "calib_features": dict(calib_features),
                "camera_name": camera_name, "camera": cam_ref, "co_present_tids": co_present_copy,
            })
            self.hand_states.ask(state.hands, now, wait=not self._async_temporal)
        if rival is not None:
            self._cues.remove(rival)
        self._cues.append(cue)
        state.last_vlm_rescue_ts = now

    def _verify_team_event(self, tev: Any, frame: np.ndarray, camera_name: str, now: float) -> None:
        """Silently verifies a 2-person coordinated handoff or shielding event via Cloud VLM.

        The weakest cue: only asked about when nothing else has been asked, or waits, about either of the two."""
        persons = tuple(self.tracks[t] for t in tev.tids if t in self.tracks)
        people = tuple((int(p.track_id), p.last_bbox) for p in persons)
        if (
            len(persons) < 2
            or any(self._alert_pending(p) or any(c.about(p) for c in self._cues) for p in persons)
            or self.questions.quiet(camera_name, people, now, TEAM_CUE)
        ):
            return
        frame_copy = frame.copy()
        now_wall = time.time()
        c_ts = max((float(getattr(p, "last_conceal_wall_ts", 0.0) or 0.0) for p in persons), default=0.0)
        at_ts = c_ts if (c_ts > 0.0 and 0.0 <= (now_wall - c_ts) <= 15.0) else now_wall
        cam_ref = self.camera
        before = cam_ref.snapshot_ring_buffer_before(at_ts, float(self.config.clip_pre_seconds)) if cam_ref is not None else None

        def _worker(question: Question) -> None:
            try:
                after = cam_ref.snapshot_ring_buffer_after(at_ts) if cam_ref is not None else None
                res = self.vlm_verifier.verify(
                    tev.frames,
                    trigger=tev.kind,
                    camera_name=camera_name,
                    blur_faces=True,
                    hand_zoom=False,
                    escalate_borderline=True,
                )
                if not res.get("available"):
                    self._no_answer(cue, question)
                    return
                if self.questions.answered(question, res):
                    return
                if is_own_item_verdict(res):
                    for p_st in persons:
                        self._mark_vlm_own_item(p_st, now)
                    return
                verdict = str(res.get("verdict") or "").lower()
                conf = float(res.get("confidence") or 0.0)
                reason_tr = str(res.get("reason_tr") or "").strip()
                if verdict == "theft" and conf >= 0.72 and not eats_or_drinks(res) and self.questions.rings(question):
                    label = "EKIP PASLASMA SUPHESI" if tev.kind == "team_handoff" else "PERDELEME / GOZCU SUPHESI"
                    msg = f"KRITIK: {label} (ID:{tev.tids[0]} & ID:{tev.tids[1]})!"
                    if reason_tr:
                        msg += f" [AI Dogrulama: {reason_tr}]"
                    for t_id in tev.tids:
                        self._focus_until[camera_name, int(t_id)] = now + 8.0
                    self._emit_alert(
                        frame=frame_copy,
                        bbox=tev.union_bbox,
                        confidence=max(0.84, min(0.99, conf)),
                        reason=msg,
                        track_id=int(tev.tids[0]),
                        calib_features={
                            "trigger": tev.kind,
                            "vlm_verdict": verdict,
                            "vlm_conf": conf,
                            "team_partner_id": float(tev.tids[1]),
                        },
                        level="alarm",
                        camera_name=camera_name,
                        camera=cam_ref,
                        at=at_ts,
                        before=before,
                        after=after,
                    )
            except Exception as exc:
                self._logger.warning("Ekip VLM dogrulama hatasi: %s", exc)
                if not question.done.is_set():
                    self._no_answer(cue, question)

        def _send(question: Question) -> None:
            if self._async_temporal:
                threading.Thread(target=_worker, args=(question,), name=f"vlm-team-{tev.tids[0]}-{tev.tids[1]}", daemon=True).start()
            else:
                _worker(question)

        cue = Cue(camera_name, persons, people, now, TEAM_CUE, _send, now)
        self._cues.append(cue)

    def _emit_alert(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        confidence: float,
        reason: str,
        track_id: int,
        kps: Optional[np.ndarray] = None,
        confs: Optional[np.ndarray] = None,
        bag_box: Optional[Tuple[int, int, int, int]] = None,
        calib_features: Optional[Dict[str, float]] = None,
        level: str = "alarm",
        event_type: str = "theft",
        camera_name: str = "",
        camera: Any = None,
        at: float = 0.0,
        before: Optional[List[Tuple[float, np.ndarray]]] = None,
        after: Optional[List[Tuple[float, np.ndarray]]] = None,
        check: Optional[Check] = None,
        episode_num: int = 1,
        co_present_tids: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """`camera_name`, `camera`, `at` (clock time), `before` and `after` (pictures up to then and since): for an alert
        that waited; by default the camera analysed now. `check`: the AI has watched its clip."""
        cam_ref = camera or self.camera
        cam_emit_name = camera_name or self._active_camera_name or self.config.camera_name
        alert_id = str(uuid.uuid4())[:8]
        alert_ts = at or time.time()
        if event_type == "theft":
            self.camera_trials.noticed(cam_emit_name, alert_ts, level)
        cam_sched = getattr(self, "cam_scheduler", None)
        if cam_sched is not None:
            cam_sched.boost_camera(cam_emit_name, alert_ts)
        if event_type == "theft" and level == "alarm":
            active_th = getattr(self, "active_thieves", None)
            if active_th is not None:
                reason = active_th.decorate_reason(cam_emit_name, track_id, level, reason, alert_ts)
            cc_tr = getattr(self, "cross_camera", None)
            if cc_tr is not None:
                st_ref = self._tracks_of(cam_emit_name)[0].get(int(track_id))
                if st_ref is not None and st_ref.torso_hist is not None:
                    cc_tr.register_suspect(cam_emit_name, int(track_id), st_ref.torso_hist, alert_ts)
            rc_mem = getattr(self, "repeat_clothing", None)
            if rc_mem is not None:
                try:
                    rc_res = rc_mem.check_and_record(frame, bbox, cam_emit_name, alert_ts, alert_id)
                    if rc_res.get("matched"):
                        reason += f" [Bugün benzer giyinmiş biri için de uyarı geldi: {rc_res['last_camera']}]"
                except Exception:
                    pass
        if check is not None and check.verdict == CONFIRMED:
            reason += CONFIRMED_NOTE
        reason = readable(reason)
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        pad_x, pad_y = int((x2 - x1) * 0.22), int((y2 - y1) * 0.14)
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        body_crop = frame[cy1:cy2, cx1:cx2]
        if body_crop.size == 0:
            body_crop = frame
            cx1, cy1 = 0, 0

        ts = datetime.fromtimestamp(alert_ts)
        ts_str = ts.strftime("%Y%m%d_%H%M%S")
        body_file = self.alerts_path / f"body_{ts_str}_{alert_id}.jpg"

        full_file = self.alerts_path / f"frame_{ts_str}_{alert_id}.jpg"
        clip_file = self.alerts_path / f"clip_{ts_str}_{alert_id}.mp4"

        if self.config.focus_zoom_enabled and body_crop.size > 0:
            body_copy = highlight_body_evidence(body_crop, bbox, (cx1, cy1), kps=kps, confs=confs, bag_box=bag_box)
        else:
            body_copy = body_crop.copy()
        kvkk_blur = bool(getattr(self.config, "kvkk_blur_faces", True))
        paths_then = self._people_paths(cam_emit_name) if kvkk_blur else {}
        if kvkk_blur:  # the heads of all people in view, not only of the one the alert is about
            heads = heads_of_everybody(frame, list(paths_then.values()), alert_ts)
            bh, bw = body_copy.shape[:2]
            body_copy = blur_faces_for_kvkk(
                body_copy, bbox=bbox, crop_origin=(cx1, cy1), kps=kps, confs=confs,
                head_boxes=heads_in(heads, (cx1, cy1, cx1 + bw, cy1 + bh), (bh, bw)),
            )
        head_px = estimate_head_box_pixels(bbox, (h, w), crop_origin=(0, 0), kps=kps, confs=confs) if kvkk_blur else None
        head_norm: Optional[Tuple[float, float, float, float]] = (
            (head_px[0] / float(w), head_px[1] / float(h), head_px[2] / float(w), head_px[3] / float(h))
            if (head_px is not None and w > 1 and h > 1)
            else None
        )

        frame_copy = (
            blur_faces_for_kvkk(frame, bbox=bbox, crop_origin=(0, 0), kps=kps, confs=confs, head_boxes=heads)
            if kvkk_blur
            else frame.copy()
        )

        def _everybodys_paths() -> List[List[Tuple[float, Tuple[float, float, float, float]]]]:
            """From the first second of the clip to the last: a path is too short to hold both ends at the end."""
            now_paths = self._people_paths(cam_emit_name)
            joined = [path + [p for p in now_paths.pop(tid, ()) if p[0] > path[-1][0]] for tid, path in paths_then.items()]
            return joined + list(now_paths.values())

        _, crop_buf = cv2.imencode(".jpg", body_copy, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        event = {
            "id": alert_id,
            "timestamp": ts.strftime("%d.%m.%Y %H:%M:%S"),
            "camera_name": camera_name or self._active_camera_name or self.config.camera_name,
            "track_id": track_id,
            "confidence": round(confidence * 100, 1),
            "reason": reason,
            "suspect_image_base64": base64.b64encode(crop_buf.tobytes()).decode("ascii"),
            "suspect_image_path": str(body_file.resolve()),
            "face_image_path": "",
            "full_frame_path": str(full_file.resolve()),
            "video_path": str(clip_file.resolve()),
            "video_status": "recording",
            "video_duration_sec": 0.0,
            "status": "pending",
            "signal_timeline": build_signal_timeline(
                confidence, reason, calib_features=calib_features, ts_str=ts.strftime("%d.%m.%Y %H:%M:%S"),
                clip_score=None if check is None else check.score,
            ),
            "calib_features": dict(calib_features) if calib_features else {},
            "level": level,
            "event_type": str(event_type or "theft"),
            "episode_num": int(max(1, episode_num)),
            "co_present_tids": sorted(
                {
                    int(t)
                    for t in (
                        co_present_tids
                        if co_present_tids is not None
                        else getattr(self, "_frame_co_present", {}).get(cam_emit_name, ())
                    )
                    if int(t) > 0 and int(t) != int(track_id)
                }
            ),
            "detect_latency_ms": float(self.stats.get("latency_ms", 0.0)),
        }

        # Group into KVKK-safe Incident Case (same shopper across aisles/session; NEVER merges co-present distinct people)
        torso_sig = compute_torso_signature(body_crop)
        self.incidents.assign_case(event, torso_sig=torso_sig, co_present_tids=event["co_present_tids"])

        self.alerts_history.insert(0, event)
        if len(self.alerts_history) > 100:
            self.alerts_history.pop()
        self.stats["total_alerts"] = len(self.alerts_history)
        if calib_features is not None:
            self.calibrator.remember_alert_features(alert_id, event["camera_name"], calib_features)

        # Offload all disk JPEG writes + SQLite persistence + optional Telegram body-only alert
        tg_markup = build_alert_inline_keyboard(alert_id)

        def _persist_evidence() -> None:
            try:
                cv2.imwrite(str(body_file), body_copy, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                cv2.imwrite(str(full_file), frame_copy, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            except Exception as exc:
                self._logger.warning("Kanit goruntusu kaydedilemedi: %s", exc)
            if self.alert_store is not None:
                try:
                    self.alert_store.save_alert(event)
                except Exception as exc:
                    self._logger.warning("Alarm DB kaydi basarisiz: %s", exc)
                self._saved_alerts = getattr(self, "_saved_alerts", 0) + 1
                if self._saved_alerts % 10 == 0:
                    self.clean_records()  # many alerts in a short time: the disk limit
            if level == "alarm" and self.config.email_sender and self.config.email_password and self.config.email_receiver:
                send_email_alert_async(
                    self.config.email_sender,
                    self.config.email_password,
                    self.config.email_receiver,
                    self.config.smtp_server,
                    int(self.config.smtp_port or 587),
                    event,
                    logger=self._logger,
                )

        self._io_worker.submit(_persist_evidence)

        if level == "alarm":
            self._last_alarm[event["camera_name"]] = (track_id, alert_ts)
        pre_sec_cfg = float(self.config.clip_pre_seconds)
        ring_pre = (
            cam_ref.snapshot_ring_buffer_before(alert_ts, pre_sec_cfg)
            if cam_ref is not None
            else []
        )
        # Merge earlier `before` snapshot + fresh `ring_pre` so the full [alert_ts - pre_sec_cfg, alert_ts] window
        # is covered without missing early shelf pickup frames even if the alert waited for VLM verification.
        if before and ring_pre:
            if float(before[0][0]) <= float(ring_pre[0][0]) + 0.15 and len(before) >= len(ring_pre):
                pre_pairs = before
            else:
                cutoff_pre = alert_ts - pre_sec_cfg - 0.15
                combined_pre = sorted(list(before) + list(ring_pre), key=lambda p: float(p[0]))
                pre_pairs = []
                for p_ts, p_fr in combined_pre:
                    if float(p_ts) < cutoff_pre or float(p_ts) > alert_ts + 0.05:
                        continue
                    if pre_pairs and abs(float(p_ts) - float(pre_pairs[-1][0])) < 0.02:
                        continue
                    pre_pairs.append((p_ts, p_fr))
                if not pre_pairs:
                    pre_pairs = ring_pre if len(ring_pre) >= len(before) else before
        else:
            pre_pairs = before or ring_pre or [(alert_ts, frame_copy)]
        if not pre_pairs:
            h0, w0 = frame_copy.shape[:2]
            small_ref = cv2.resize(frame_copy, (640, max(2, int(h0 * (640.0 / w0))))) if w0 > 640 else frame_copy
            pre_pairs = [(alert_ts, small_ref)]

        def _since(ts: float) -> List[Tuple[float, np.ndarray]]:
            later = cam_ref.snapshot_ring_buffer_after(ts) if cam_ref is not None else []
            if not after:
                return later
            if not later:
                return list(after)
            # Merge earlier `after` snapshot + live ring-buffer frames cleanly sorted with zero middle gap
            merged = list(after)
            last_a_ts = float(merged[-1][0])
            merged.extend(p for p in later if float(p[0]) > last_a_ts + 1e-4)
            return merged

        def _update_db(ev_done: Dict[str, Any]) -> None:
            if alert_id in getattr(self, "_deleted_alerts", ()):  # somebody deleted it while it was being recorded
                clip_file.unlink(missing_ok=True)
                return
            if self.alert_store is not None:
                try:
                    self.alert_store.update_video(
                        str(ev_done.get("id", "")),
                        str(ev_done.get("video_status", "failed")),
                        float(ev_done.get("video_duration_sec", 0.0)),
                    )
                except Exception as db_exc:
                    self._logger.warning("kayit kuyrugu DB guncelleme hatasi: %s", db_exc)
            if self.on_video_ready is not None:
                try:
                    self.on_video_ready(ev_done)
                except Exception as exc:
                    self._logger.warning("Video hazir bildirimi gonderilemedi: %s", exc)

        to_telegram, hint = self._goes_to_telegram(level, event_type), ""
        if to_telegram and level != "alarm":
            notes_left = self._note_budget.take(event["camera_name"], alert_ts)
            to_telegram = notes_left >= 0
            if notes_left == 0:
                hint = (
                    "Bu kameradan kısa sürede çok sayıda kesin olmayan olay geldi. Bir süre bunların 2 dakikada yalnız biri "
                    "gönderilecek; hepsi Olaylar sayfasında. 🚨 kesin alarmlar her zaman gelir."
                )
        if not to_telegram:
            if not (self.config.telegram_bot_token and self.config.telegram_chat_id):
                tg_skip = "token/chat_id eksik"
            elif time.time() < self._telegram_muted_until:
                tg_skip = "telegram sessizde"
            elif level != "alarm" and not self.config.notify_suspects:
                tg_skip = "level=suspect (notify_suspects=False)"
            else:
                tg_skip = "supheli bildirim kotasi"
            self._logger.info("Telegram bildirimi atlandi (id=%s, %s)", alert_id, tg_skip)

        # INSTANT Telegram notification at T+0.05s (KVKK face-blurred snapshot + action buttons!)
        # Staff gets buzzed IMMEDIATELY instead of waiting 12+ seconds for the 15s MP4 video to record & encode!
        # The full 15s KVKK-blurred video arrives automatically right below it once ClipRecorderQueue finishes.
        if to_telegram and level == "alarm" and time.time() >= self._telegram_muted_until:
            instant_jpg = crop_buf.tobytes() if (self.config.telegram_video and crop_buf is not None) else None
            send_telegram_instant_alert_async(
                self.config.telegram_bot_token,
                self.config.telegram_chat_id,
                event,
                photo_bytes=instant_jpg,
                logger=self._logger,
                ad_footer=self.config.ad_telegram_footer,
                reply_markup=tg_markup,
                hint=hint,
                extra_chat_ids=str(getattr(self.config, "telegram_staff_chat_ids", "") or ""),
            )

        def _send_telegram(clip: Optional[Path]) -> None:
            """The short clip is ready ~2 s after the alert and already dynamically head-blurred by ClipRecorderQueue."""
            if time.time() < self._telegram_muted_until or (level != "alarm" and self._alarm_followed(event["camera_name"], track_id, alert_ts)):
                if clip is not None:
                    clip.unlink(missing_ok=True)
                return
            if clip is not None and not self.config.telegram_video:  # the owner wants no picture to leave the shop
                clip.unlink(missing_ok=True)
                clip = None
            send_telegram_alert_async(
                self.config.telegram_bot_token,
                self.config.telegram_chat_id,
                event,
                video_path=clip,
                logger=self._logger,
                ad_footer=self.config.ad_telegram_footer,
                reply_markup=tg_markup,
                hint=hint,
                extra_chat_ids=str(getattr(self.config, "telegram_staff_chat_ids", "") or ""),
            )

        focus_norm: Optional[Tuple[float, float, float]] = None
        if self.config.focus_zoom_enabled and w > 1 and h > 1:
            fcx, fcy, frad = compute_focus_point(bbox, kps=kps, confs=confs, bag_box=bag_box)
            focus_norm = (fcx / float(w), fcy / float(h), frad / float(min(w, h)))

        self.clip_queue.submit(
            event=event,
            pre_frames=pre_pairs,
            out_path=clip_file,
            alert_ts=alert_ts,
            post_seconds=float(self.config.clip_post_seconds),
            pre_seconds=pre_sec_cfg,
            clip_fps=float(self.config.clip_fps),
            get_post_frames=_since if after or cam_ref is not None else None,
            on_finish=_update_db,
            on_drop=_update_db,
            logger=self._logger,
            focus_norm=focus_norm,
            quick_path=self.alerts_path / f"tg_clip_{ts_str}_{alert_id}.mp4" if to_telegram else None,
            quick_post_seconds=float(self.config.clip_post_seconds),
            on_quick=_send_telegram if to_telegram else None,
            kvkk_blur=kvkk_blur,
            head_norm=head_norm,
            person_paths=_everybodys_paths,
        )
        self.stats["recording_clips"] = self.clip_queue.active_count
        self.stats["clip_queue_pending"] = self.clip_queue.pending_count

        # Sub-millisecond event-driven pub/sub (ZeroMQ PUB + optional Redis Streams)
        self.event_bus.publish(
            "alert",
            {
                "id": alert_id,
                "camera_name": event["camera_name"],
                "track_id": track_id,
                "confidence": event["confidence"],
                "reason": reason,
                "video_path": event["video_path"],
            },
        )
        if self.on_alert is not None:
            self.on_alert(event)
        return event
