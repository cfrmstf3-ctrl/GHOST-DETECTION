"""Track Lifecycle, Re-ID Bridging, Hand-Watch Sync & Shelf Overlay Helpers.

Extracted from `detector_pose_pipeline.py` so person-tracking bookkeeping stays isolated
from live concealment inference rules.
"""

from __future__ import annotations

from typing import Any, Optional, Set, Tuple

import cv2
import numpy as np

from detector_models import PersonTrackState
from distant_cctv import find_distant_track_bridge
from evidence_pipeline import shelf_polygons_pixels


class PoseTrackManagerMixin:
    """Re-ID track lifecycle, pruning, hand-watch sync, and shelf drawing."""

    def _mark_role(self, tid: int, bbox: Tuple[int, int, int, int], frame: np.ndarray, reaching: bool, now: float) -> str:
        scene = self._active_scene
        if scene is None:
            return ""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        nx = ((x1 + x2) * 0.5) / max(1, w)
        ny = (y1 + 0.82 * max(1, y2 - y1)) / max(1, h)
        return scene.observe(tid, nx, ny, reaching, now)

    @staticmethod
    def _compute_torso_hist(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        tx1 = max(0, int(x1 + 0.20 * bw))
        tx2 = min(fw, int(x2 - 0.20 * bw))
        ty1 = max(0, int(y1 + 0.16 * bh))
        ty2 = min(fh, int(y1 + 0.58 * bh))
        crop = frame[ty1:ty2, tx1:tx2]
        if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
            return None
        small = cv2.resize(crop, (16, 16), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        h_h = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten()
        h_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
        h_v = cv2.calcHist([hsv], [2], None, [4], [0, 256]).flatten()
        vec = np.concatenate([h_h, h_s, h_v]).astype(np.float32)
        nrm = float(np.linalg.norm(vec))
        return (vec / nrm) if nrm > 1e-6 else None

    def _get_or_restore_track(
        self,
        tid: int,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        now: float,
        on_screen: Set[int],
    ) -> PersonTrackState:
        """State of this track id; a new id takes over the state of a similar person who just vanished nearby."""
        st = self.tracks.get(tid)
        if st is not None:
            return st
        x1, y1, x2, y2 = bbox
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        sz = max(24.0, float(max(x2 - x1, y2 - y1)))
        new_hist = self._compute_torso_hist(frame, bbox)

        best_lost_id: Optional[int] = None
        best_score = -1.0
        missing = [(k, v) for k, v in self.tracks.items() if k not in on_screen]
        for lid, lst in list(self._lost_tracks.items()) + missing:
            dt = now - lst.last_seen
            if dt < 0.0 or dt > 10.0:
                self._lost_tracks.pop(lid, None)
                continue
            lx1, ly1, lx2, ly2 = lst.last_bbox
            lsz = max(24.0, float(max(lx2 - lx1, ly2 - ly1)))
            ratio = sz / max(1.0, lsz)
            if ratio < 0.42 or ratio > 2.35:
                continue
            dist = float(np.hypot(cx - 0.5 * (lx1 + lx2), cy - 0.5 * (ly1 + ly2)))
            if dist > 1.75 * max(sz, lsz):
                continue
            app_sim = 0.70
            if new_hist is not None and lst.torso_hist is not None:
                app_sim = float(np.dot(new_hist, lst.torso_hist))
                if app_sim < 0.52:
                    continue
            comb = app_sim - 0.25 * (dist / max(1.0, max(sz, lsz)))
            if comb > best_score:
                best_score = comb
                best_lost_id = lid

        bridged_distant = False
        if best_lost_id is None and new_hist is not None:
            bridge_id = find_distant_track_bridge(
                bbox=bbox,
                frame_shape=frame.shape[:2],
                now=now,
                new_hist=new_hist,
                candidates=list(self._lost_tracks.items()) + missing,
                max_gap_sec=3.8,
            )
            if bridge_id is not None:
                best_lost_id = bridge_id
                bridged_distant = True

        if best_lost_id is not None:
            restored = self._lost_tracks.pop(best_lost_id, None) or self.tracks.pop(best_lost_id)
            restored.track_id = tid
            restored.last_seen = now
            restored.last_bbox = bbox
            if new_hist is not None:
                restored.torso_hist = new_hist
            self.tracks[tid] = restored
            ov_mon = getattr(self, "overhead_monitor", None)
            if ov_mon is not None:
                ov_mon.transfer_track(self._active_camera_name or self.config.camera_name, best_lost_id, tid)
            if bridged_distant:
                self.stats["distant_track_bridges"] = int(self.stats.get("distant_track_bridges", 0)) + 1
            return restored

        created = PersonTrackState(track_id=tid, first_seen=now, last_seen=now, torso_hist=new_hist)
        self.tracks[tid] = created
        return created

    def _save_and_prune_tracks(self, now: float) -> None:
        n_cams = len(getattr(self, "slots", ()) or ())
        stale_sec = 5.0 if n_cams >= 16 else 8.0
        stale = [tid for tid, st in self.tracks.items() if now - st.last_seen > stale_sec]
        for tid in stale:
            st = self.tracks.pop(tid, None)
            if st is not None and (
                st.signals.shop_ema >= 0.15
                or st.intake.source
                or len(st.crop_tube) >= 3
                or len(st.vlm_tube) >= 2
            ):
                # In large 12+ camera deployments, release heavy frame arrays on vanished tracks to cap RAM
                if n_cams >= 12 and (now - st.last_alert_time) > 15.0:
                    st.vlm_tube.clear()
                    st.crop_tube.clear()
                self._lost_tracks[tid] = st
            self._focus_until.pop((self._active_camera_name, tid), None)
        for lid in list(self._lost_tracks.keys()):
            if (now - self._lost_tracks[lid].last_seen) > 10.0:
                self._lost_tracks.pop(lid, None)
        max_lost = 12 if n_cams >= 16 else 16
        if len(self._lost_tracks) > max_lost:
            oldest = sorted(self._lost_tracks.items(), key=lambda kv: kv[1].last_seen)[: len(self._lost_tracks) - max_lost]
            for lid, _ in oldest:
                self._lost_tracks.pop(lid, None)
        # Support up to 160 simultaneous people in one crowded camera without ID thrashing while freeing inactive tubes
        max_tracks = 90 if self._profile_key == "eco" else 160
        if len(self.tracks) > max_tracks:
            ranked = sorted(
                self.tracks.items(),
                key=lambda kv: (
                    1 if (kv[1].signals.shop_ema >= 0.15 or kv[1].intake.source) else 0,
                    kv[1].last_seen,
                ),
            )
            for tid, _ in ranked[: len(self.tracks) - max_tracks]:
                self.tracks.pop(tid, None)

    def _watch_hands(self, now: float, frame: np.ndarray, *people: Any) -> None:
        """Keep what the hands of everybody in view look like, for the last look before an alert."""
        seen = self.hand_watch.add(self._active_camera_name, now, frame, *people)
        self.hand_states.add(
            now,
            frame,
            seen,
            {tid: state.hands for tid, state in self.tracks.items()},
            {tid: state.intake.candidate_bag_box for tid, state in self.tracks.items()},
        )

    def _draw_shelf(
        self, annotated: np.ndarray, shelf_px: Optional[Tuple[int, int, int, int]], camera_name: Optional[str] = None
    ) -> None:
        """Draw ONLY user-drawn shelf polygon(s)/rect as a thin line; draw NOTHING if undrawn."""
        fh, fw = annotated.shape[:2]
        polys = shelf_polygons_pixels(self.shelves, camera_name or self._active_camera_name, fw, fh)
        if polys:
            cv2.polylines(annotated, polys, isClosed=True, color=(255, 180, 40), thickness=1, lineType=cv2.LINE_AA)
            self.stats["shelf_ready"] = True
            return
        if shelf_px is None:
            self.stats["shelf_ready"] = False
            return
        rx1, ry1, rx2, ry2 = shelf_px
        cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (255, 180, 40), 1, cv2.LINE_AA)
        self.stats["shelf_ready"] = True
