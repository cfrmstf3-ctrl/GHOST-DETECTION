"""Cloud VLM Cue Settlement, Priority Rescue & Team Verification Mixin (`vlm_rescue_mixin.py`).

Extracted from `detector_alerts.py` for clean modular architecture.
Handles:
  - Question budget gating (`_may_ask`, `_alert_pending`)
  - Coalesced cue settlement & unanswered fallback (`_settle_cues`, `_no_answer`, `_unanswered`)
  - Lossless prioritized Cloud VLM verification (`_maybe_cloud_vlm_rescue`) with on-demand
    1080p/4K RTSP Main-Stream HD keyframe capture for BOTH distant shoppers AND small-item/palm cues
  - 2-person coordinated team handoff / shielding verification (`_verify_team_event`)
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from advanced_blindspots import wants_small_item_hd_grab
from alert_decision import (
    INSERT_TRIGGER,
    OWN_ITEM_DISTRUST_SEC,
    PERSIST_COOLDOWN_SEC,
    REARM_GAP_SEC,
    CameraPacer,
    DecisionInputs,
    format_episode_reason,
    harmless,
)
from body_intake_rule import ALERT_MESSAGE
from detection_boosters import collect_post_trigger_frames
from detector_models import PersonTrackState
from last_look import Held
from vlm_verifier import Question, QuestionBudget, eats_or_drinks, is_own_item_verdict


def _alerts_const(name: str, default: float) -> float:
    """Read live module constants from `detector_alerts` so test monkeypatches remain respected."""
    mod = sys.modules.get("detector_alerts")
    return float(getattr(mod, name, default)) if mod is not None else float(default)


def _alerts_sym(name: str) -> Any:
    import detector_alerts as _da
    return getattr(_da, name)


class VLMRescueMixin:
    """Mixin providing Cloud VLM cue settlement, prioritized rescue, and team verification."""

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
        cue_wait = _alerts_const("CUE_WAIT_SEC", 0.25)
        cue_held = _alerts_const("CUE_HELD_SEC", 1.0)
        for cue in list(self._cues):
            waited = now - cue.since
            told = max(max(p.last_alert_time, p.last_alarm_time, p.persistent.last_fired) for p in cue.persons)
            wait = cue_held if any(self._alert_pending(p) for p in cue.persons) else 0.0 if cue.urgent else cue_wait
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

    def _no_answer(self, cue: Any, question: Question) -> None:
        """For the threads that ask."""
        if not self.questions.answered(question, None):  # else an alert waits for it and asks itself now
            cue.failed = True
            self._cues.append(cue)  # `_settle_cues` goes on with it

    def _unanswered(self, cue: Any, now: float) -> None:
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
        """Silently asks Cloud VLM (Gemini 3 Flash) about local cues with zero-delay dispatch.

        Uses the lossless prioritized `ConcurrentVLMDispatcher` (6 parallel workers + 16-slot queue
        keyed by `(camera, track_id, episode_num)`) so simultaneous thieves and back-to-back episodes
        after hand reset are NEVER dropped and NEVER contaminated with Episode #1's stale frames.
        """
        Cue = _alerts_sym("Cue")
        alert_shown_sec = _alerts_const("ALERT_SHOWN_SEC", 4.0)
        eating_note_sec = _alerts_const("EATING_NOTE_SEC", 180.0)
        eating_msg = _alerts_sym("EATING_MESSAGE")
        from_shelf_fn = _alerts_sym("_from_shelf")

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
            "stroller_cart_conceal",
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
                # On low-res RTSP Sub-Stream cameras, grab 1 crisp 1080p/4K Main-Stream HD keyframe on demand
                # for BOTH distant shoppers AND small-item / palm / stroller concealment cues (<60% height)!
                ms_grab = getattr(self, "mainstream_grabber", None)
                cam_src = str(getattr(cam_ref, "source", "") or "")
                fh_f, fw_f = max(1, frame_copy.shape[0]), max(1, frame_copy.shape[1])
                bh_frac = (bbox[3] - bbox[1]) / float(fh_f)
                if ms_grab is not None and wants_small_item_hd_grab(
                    trigger_kind,
                    distant_cctv=distant_cctv,
                    bbox_height_frac=bh_frac,
                    cam_source=cam_src,
                    frame_width=fw_f,
                ):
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
                    level = "suspect" if eats and not from_shelf_fn(state, now) else "alarm"
                    if level != "alarm" and 0.0 <= now - state.eating_noted_ts < eating_note_sec:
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
                    msg = eating_msg if eats else base_msg
                    if reason_tr:
                        msg += f" [AI Dogrulama: {reason_tr}]"
                    if level == "alarm":
                        ep_num = state.episode.record_alert(now)
                        msg = format_episode_reason(msg, ep_num)
                        state.last_alert_time = now
                        state.last_alarm_time = now
                        state.acts.reported(now)
                        state.alert_shown_until = time.time() + alert_shown_sec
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
        Cue = _alerts_sym("Cue")
        team_cue_prio = int(_alerts_const("TEAM_CUE", 4))
        persons = tuple(self.tracks[t] for t in tev.tids if t in self.tracks)
        people = tuple((int(p.track_id), p.last_bbox) for p in persons)
        if (
            len(persons) < 2
            or any(self._alert_pending(p) or any(c.about(p) for c in self._cues) for p in persons)
            or self.questions.quiet(camera_name, people, now, team_cue_prio)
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

        cue = Cue(camera_name, persons, people, now, team_cue_prio, _send, now)
        self._cues.append(cue)
