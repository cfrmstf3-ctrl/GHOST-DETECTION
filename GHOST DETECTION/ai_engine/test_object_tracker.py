"""Unit & integration tests for Persistent Object-in-Hand Tracker (`object_tracker.py`)."""

from __future__ import annotations

import cv2
import numpy as np

from object_tracker import (
    ObjectInHandTracker,
    draw_tracked_items,
    segment_held_object_bbox,
)


def _make_person_frame(
    *,
    r_palm: tuple[int, int] = (340, 190),
    l_palm: tuple[int, int] = (140, 210),
    item_at: tuple[int, int] | None = (340, 190),
    bag_box: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int], np.ndarray, np.ndarray]:
    """Synthetic scene: neutral store aisle, shopper wearing dark grey shirt, optional vivid snack box."""
    frame = np.full((420, 560, 3), (185, 192, 198), dtype=np.uint8)
    person_bbox = (180, 50, 310, 380)
    # Draw shopper's dark grey hoodie/torso
    cv2.rectangle(frame, (195, 110), (295, 310), (75, 78, 82), -1)
    if bag_box is not None:
        cv2.rectangle(frame, (bag_box[0], bag_box[1]), (bag_box[2], bag_box[3]), (45, 55, 75), -1)

    kps = np.zeros((17, 2), dtype=np.float32)
    confs = np.zeros((17,), dtype=np.float32)
    # Hips
    kps[11], confs[11] = (220.0, 235.0), 0.95
    kps[12], confs[12] = (270.0, 235.0), 0.95
    # Left elbow -> left wrist (projects near l_palm)
    kps[7], confs[7] = (float(l_palm[0] + 35), float(l_palm[1] - 10)), 0.95
    kps[9], confs[9] = (float(l_palm[0] + 8), float(l_palm[1] - 2)), 0.95
    # Right elbow -> right wrist (projects near r_palm)
    kps[8], confs[8] = (float(r_palm[0] - 35), float(r_palm[1] - 10)), 0.95
    kps[10], confs[10] = (float(r_palm[0] - 8), float(r_palm[1] - 2)), 0.95

    # Skin-colored palms
    cv2.circle(frame, l_palm, 13, (135, 165, 210), -1)
    cv2.circle(frame, r_palm, 13, (135, 165, 210), -1)

    if item_at is not None:
        ix, iy = item_at
        # High-contrast red/yellow retail snack box (non-COCO SKU)
        cv2.rectangle(frame, (ix - 15, iy - 16), (ix + 15, iy + 16), (25, 35, 225), -1)
        cv2.rectangle(frame, (ix - 11, iy - 6), (ix + 11, iy + 6), (20, 235, 245), -1)
        cv2.line(frame, (ix - 13, iy), (ix + 13, iy), (15, 15, 15), 2)
    return frame, person_bbox, kps, confs


def test_1_visual_non_coco_object_lock_track_and_pocket_concealment() -> None:
    tr = ObjectInHandTracker()
    # Frames 1-3: shopper holds vivid snack box in right hand outside torso -> locks ESYA #1
    for i, rx in enumerate((360, 352, 344)):
        f, pbox, kps, confs = _make_person_frame(r_palm=(rx, 195), item_at=(rx, 195))
        upd = tr.update("Kamera 1", 1, 10.0 + i * 0.35, f, pbox, kps, confs)
    assert upd.holding_item and len(upd.active_items) == 1
    locked_id = upd.active_items[0].item_id
    assert upd.active_items[0].source == "visual"

    # Frame 4: object moves into pocket/waist zone (255, 245)
    f4, pbox, kps, confs = _make_person_frame(r_palm=(255, 245), item_at=(255, 245))
    upd4 = tr.update("Kamera 1", 1, 11.2, f4, pbox, kps, confs, hand_inside_r=True)
    assert upd4.concealment is None

    # Frames 5-6: hand emerges empty outside torso & object VANISHED -> ObjectConcealmentEvent!
    f5, pbox, kps, confs = _make_person_frame(r_palm=(345, 200), item_at=None)
    upd5 = tr.update("Kamera 1", 1, 11.7, f5, pbox, kps, confs)
    f6, pbox, kps, confs = _make_person_frame(r_palm=(355, 200), item_at=None)
    upd6 = tr.update("Kamera 1", 1, 12.1, f6, pbox, kps, confs)
    ev = upd5.concealment or upd6.concealment
    assert ev is not None, "Expected ObjectConcealmentEvent after object vanished in pocket"
    assert ev.item_id == locked_id
    assert ev.target_zone == "pocket_waist"
    assert ev.confidence >= 0.78
    print("OK test_1_visual_non_coco_object_lock_track_and_pocket_concealment")


def test_2_hand_to_hand_transfer_keeps_same_item_no_false_alarm() -> None:
    tr = ObjectInHandTracker()
    # Acquire in Right hand
    for i in range(3):
        f, pbox, kps, confs = _make_person_frame(r_palm=(355, 190), l_palm=(135, 190), item_at=(355, 190))
        upd = tr.update("Kamera 1", 2, 20.0 + i * 0.3, f, pbox, kps, confs)
    assert len(upd.active_items) == 1
    orig_id = upd.active_items[0].item_id
    assert upd.active_items[0].side == "R"

    # Transfer object cleanly to Left hand -> SAME item_id stays tracked, side switches to "L", ZERO concealment!
    for i in range(3):
        f, pbox, kps, confs = _make_person_frame(r_palm=(355, 190), l_palm=(135, 190), item_at=(135, 190))
        upd = tr.update("Kamera 1", 2, 21.0 + i * 0.3, f, pbox, kps, confs)
        assert upd.concealment is None
    assert upd.holding_item and upd.active_items[0].item_id == orig_id
    assert upd.active_items[0].side == "L"
    print("OK test_2_hand_to_hand_transfer_keeps_same_item_no_false_alarm")


def test_3_placed_back_on_shelf_vetoes_false_alarm() -> None:
    tr = ObjectInHandTracker()
    # Acquire object in Right hand at (380, 185)
    for i in range(3):
        f, pbox, kps, confs = _make_person_frame(r_palm=(380, 185), item_at=(380, 185))
        upd = tr.update("Kamera 1", 3, 30.0 + i * 0.3, f, pbox, kps, confs)
    assert upd.holding_item

    # Shopper leaves the object sitting on the shelf at (380, 185) while hand moves back toward pocket (250, 240)
    f_put, pbox, kps, confs = _make_person_frame(r_palm=(250, 240), item_at=(380, 185))
    # First move hand far enough from (380, 185) so object is clearly stationary at shelf, NOT moving with hand
    upd_a = tr.update("Kamera 1", 3, 31.2, f_put, pbox, kps, confs, hand_inside_r=True)
    # Even if template briefly matched at (380, 185) via last_cx/cy, once shopper steps away it must NOT fire conceal!
    f_walk, pbox2, kps2, confs2 = _make_person_frame(r_palm=(150, 220), l_palm=(120, 220), item_at=(380, 185))
    upd_b = tr.update("Kamera 1", 3, 31.8, f_walk, pbox2, kps2, confs2)
    upd_c = tr.update("Kamera 1", 3, 32.3, f_walk, pbox2, kps2, confs2)
    assert upd_a.concealment is None and upd_b.concealment is None and upd_c.concealment is None
    assert upd_b.placed_back or upd_c.placed_back or not upd_c.holding_item
    print("OK test_3_placed_back_on_shelf_vetoes_false_alarm")


def test_4_empty_hand_and_open_carry_never_false_alarm() -> None:
    tr = ObjectInHandTracker()
    # A) Empty bare hand reaches out, goes into pocket, emerges empty -> ZERO locks, ZERO alarms
    for t, rx, ry, inside in ((40.0, 350, 190, False), (40.4, 345, 190, False), (40.9, 250, 245, True), (41.5, 350, 195, False)):
        f, pbox, kps, confs = _make_person_frame(r_palm=(rx, ry), item_at=None)
        upd = tr.update("Kamera 1", 4, t, f, pbox, kps, confs, hand_inside_r=inside)
        assert not upd.holding_item and upd.concealment is None

    # B) Openly carrying item across 8 frames outside torso -> stays HELD, ZERO alarm
    tr2 = ObjectInHandTracker()
    for i in range(8):
        rx = 340 + i * 8
        f, pbox, kps, confs = _make_person_frame(r_palm=(rx, 190), item_at=(rx, 190))
        upd = tr2.update("Kamera 1", 5, 50.0 + i * 0.3, f, pbox, kps, confs)
        assert upd.concealment is None
    assert upd.holding_item and upd.active_items[0].state == "HELD"
    print("OK test_4_empty_hand_and_open_carry_never_false_alarm")


def test_5_yolo_object_lock_bag_concealment_and_hud_render() -> None:
    tr = ObjectInHandTracker()
    bag_box = (315, 225, 385, 325)
    # Frame 1: YOLO detects an item box directly at right hand (360, 175) -> immediate YOLO lock!
    f1, pbox, kps, confs = _make_person_frame(r_palm=(360, 175), item_at=(360, 175), bag_box=bag_box)
    upd1 = tr.update(
        "Kamera 1", 6, 60.0, f1, pbox, kps, confs,
        bag_box=bag_box, yolo_item_box=(345, 159, 375, 191), yolo_item_side="R",
    )
    assert upd1.holding_item and upd1.active_items[0].source == "yolo"

    # Render live HUD with tracked object box & verify pixels drawn
    vis = f1.copy()
    draw_tracked_items(vis, upd1.active_items)
    assert not np.array_equal(vis, f1)

    # Frame 2: item drops into bag (350, 265)
    f2, pbox, kps, confs = _make_person_frame(r_palm=(350, 265), item_at=(350, 265), bag_box=bag_box)
    tr.update("Kamera 1", 6, 60.5, f2, pbox, kps, confs, bag_box=bag_box, hand_inside_r=True)

    # Frames 3-4: hand leaves bag empty -> YOLO bag concealment event!
    ev = None
    for dt in (61.0, 61.5):
        f_out, pbox, kps, confs = _make_person_frame(r_palm=(365, 175), item_at=None, bag_box=bag_box)
        upd = tr.update("Kamera 1", 6, dt, f_out, pbox, kps, confs, bag_box=bag_box)
        if upd.concealment is not None:
            ev = upd.concealment
    assert ev is not None and ev.source == "yolo" and ev.target_zone == "bag" and ev.confidence >= 0.86
    vis2 = f_out.copy()
    draw_tracked_items(vis2, (), concealment=ev)
    assert not np.array_equal(vis2, f_out)
    print("OK test_5_yolo_object_lock_bag_concealment_and_hud_render")


def test_6_multiscale_and_rotated_item_tracking() -> None:
    tr = ObjectInHandTracker()
    # Acquire vivid rectangular item (width=24, height=34) at (355, 190)
    for i in range(3):
        f, pbox, kps, confs = _make_person_frame(r_palm=(355, 190), item_at=(355, 190))
        upd = tr.update("Kamera 1", 16, 70.0 + i * 0.3, f, pbox, kps, confs)
    assert upd.holding_item and len(upd.active_items) == 1
    orig_id = upd.active_items[0].item_id

    # Next frame: item scales up ~18% AND rotates 90 degrees (wider horizontal bar)
    f_rot, pbox, kps, confs = _make_person_frame(r_palm=(362, 192), item_at=None)
    ix, iy = 362, 192
    cv2.rectangle(f_rot, (ix - 19, iy - 13), (ix + 19, iy + 13), (25, 35, 225), -1)
    cv2.rectangle(f_rot, (ix - 7, iy - 10), (ix + 7, iy + 10), (20, 235, 245), -1)
    cv2.line(f_rot, (ix, iy - 12), (ix, iy + 12), (15, 15, 15), 2)
    upd_r = tr.update("Kamera 1", 16, 71.0, f_rot, pbox, kps, confs)
    assert upd_r.holding_item and upd_r.active_items[0].item_id == orig_id
    assert upd_r.concealment is None
    print("OK test_6_multiscale_and_rotated_item_tracking")


def test_7_floor_drop_veto_no_false_alarm() -> None:
    tr = ObjectInHandTracker()
    # Acquire item in Right hand at (345, 210)
    for i in range(3):
        f, pbox, kps, confs = _make_person_frame(r_palm=(345, 210), item_at=(345, 210))
        upd = tr.update("Kamera 1", 17, 80.0 + i * 0.3, f, pbox, kps, confs)
    assert upd.holding_item

    # Item falls steeply downward toward floor (y = 245 -> 295 -> 355, near bottom of person_bbox y2=380)
    dropped = False
    for idx, iy in enumerate((250, 300, 355)):
        f_drop, pbox, kps, confs = _make_person_frame(r_palm=(345, min(280, iy)), item_at=(345, iy))
        upd = tr.update("Kamera 1", 17, 81.0 + idx * 0.2, f_drop, pbox, kps, confs)
        assert upd.concealment is None, "Accidental floor drop must NEVER trigger theft concealment!"
        if upd.dropped_floor:
            dropped = True
    assert dropped, "Expected floor_drop veto to trigger on steep downward drop to feet"
    print("OK test_7_floor_drop_veto_no_false_alarm")


def test_8_motion_assisted_busy_shelf_lock() -> None:
    tr = ObjectInHandTracker()
    # Busy striped shelf background
    bg = np.full((420, 560, 3), (170, 175, 180), dtype=np.uint8)
    for y_s in range(0, 420, 28):
        cv2.line(bg, (300, y_s), (559, y_s), (110, 130, 145), 3)
    # Prime previous frame with static shelf, then move colorful object across hand
    f0, pbox, kps, confs = _make_person_frame(r_palm=(340, 190), item_at=None)
    f0[:, 315:] = bg[:, 315:]
    tr.update("Kamera 1", 18, 90.0, f0, pbox, kps, confs)

    for i, rx in enumerate((352, 368, 384)):
        f, pbox, kps, confs = _make_person_frame(r_palm=(rx, 190), item_at=(rx, 190))
        # Blend busy shelf behind non-item background region
        shelf_mask = (f[:, 315:, 0] == 185) & (f[:, 315:, 1] == 192)
        f[:, 315:][shelf_mask] = bg[:, 315:][shelf_mask]
        upd = tr.update("Kamera 1", 18, 90.2 + i * 0.25, f, pbox, kps, confs)
    assert upd.holding_item and len(upd.active_items) == 1
    print("OK test_8_motion_assisted_busy_shelf_lock")


def test_9_own_item_pulled_from_pocket_and_returned_no_concealment() -> None:
    """Own item pulled out of pocket (own_origin or palm-just-exited-body) is tagged is_own_item=True,
    renders green KENDI ESYASI HUD, never counts as holding a store item, and returns silently with ZERO concealment!"""
    tr = ObjectInHandTracker()
    # 1) Palm starts INSIDE own pocket/torso zone at t=100.0
    f0, pbox0, kps0, confs0 = _make_person_frame(r_palm=(235, 275), item_at=None)
    upd0 = tr.update("Kamera 1", 19, 100.0, f0, pbox0, kps0, confs0, hand_inside_r=True)
    assert not upd0.holding_item and not upd0.holding_own_item and upd0.concealment is None

    # 2) Palm exits pocket holding own phone/wallet (within 1.8s -> auto-tagged is_own_item=True even without explicit flag!)
    for i, rx in enumerate((340, 355, 360, 350)):
        f, pbox, kps, confs = _make_person_frame(r_palm=(rx, 190), item_at=(rx, 190))
        upd = tr.update("Kamera 1", 19, 100.3 + i * 0.25, f, pbox, kps, confs)
    assert upd.holding_own_item is True, "Own item pulled from pocket was not tagged holding_own_item!"
    assert upd.holding_item is False, "Own item MUST NOT count as holding_item (store item)!"
    assert len(upd.active_items) == 1 and upd.active_items[0].is_own_item is True
    # HUD draw smoke test with green KENDI ESYASI tag
    canvas = f.copy()
    draw_tracked_items(canvas, upd.active_items, None)
    assert not np.array_equal(canvas, f)

    # 3) Person puts own item back into pocket (2 frames inside pocket) -> own_item_returned=True, ZERO concealment!
    f_in, pbox_in, kps_in, confs_in = _make_person_frame(r_palm=(235, 275), item_at=None)
    upd_in1 = tr.update("Kamera 1", 19, 101.50, f_in, pbox_in, kps_in, confs_in, hand_inside_r=True)
    upd_in2 = tr.update("Kamera 1", 19, 101.75, f_in, pbox_in, kps_in, confs_in, hand_inside_r=True)
    assert upd_in1.concealment is None and upd_in2.concealment is None, "Returning own item MUST NEVER trigger concealment!"
    assert (upd_in1.own_item_returned or upd_in2.own_item_returned) is True, "Returning own item must set own_item_returned=True!"

    # 4) Explicit own_origin_r=True (e.g., from BodyIntakeState KENDINDEN) also tags is_own_item=True
    for i, rx in enumerate((345, 355, 360)):
        f2, pbox2, kps2, confs2 = _make_person_frame(r_palm=(rx, 190), item_at=(rx, 190))
        upd2 = tr.update("Kamera 1", 20, 110.0 + i * 0.25, f2, pbox2, kps2, confs2, own_origin_r=True)
    assert upd2.holding_own_item is True and upd2.holding_item is False
    print("OK test_9_own_item_pulled_from_pocket_and_returned_no_concealment")


if __name__ == "__main__":
    test_1_visual_non_coco_object_lock_track_and_pocket_concealment()
    test_2_hand_to_hand_transfer_keeps_same_item_no_false_alarm()
    test_3_placed_back_on_shelf_vetoes_false_alarm()
    test_4_empty_hand_and_open_carry_never_false_alarm()
    test_5_yolo_object_lock_bag_concealment_and_hud_render()
    test_6_multiscale_and_rotated_item_tracking()
    test_7_floor_drop_veto_no_false_alarm()
    test_8_motion_assisted_busy_shelf_lock()
    test_9_own_item_pulled_from_pocket_and_returned_no_concealment()
    print("ALL_OBJECT_TRACKER_TESTS_PASSED")
