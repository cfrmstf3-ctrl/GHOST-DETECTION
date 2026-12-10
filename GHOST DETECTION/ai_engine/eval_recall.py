"""Recall-focused evaluation of Ghost Detection v2.1.0 Live Hybrid Rule.

Live rule evaluated (identical to ShopliftingDetector._analyze_pose_model):
  1. Wrist conf > 0.22 AND person box area > 18% of frame -> body_intake_rule decides.
     Own-item return silences both body_intake_rule and shoplifting crop model.
  2. Wrist conf <= 0.22 OR person box area <= 18% of frame -> body_intake_rule stays silent;
     person box is expanded 2x and shoplifting OpenVINO model runs ONLY on that crop.
     2 consecutive recall-favoring samples (threshold=0.22, not suppressed by normal class) trigger alert.
  3. Single alert per person track (20s cooldown).

Strictly read-only on test_videolar/. Writes results to GHOST DETECTION/eval_recall_result.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ENGINE_DIR.parent
VIDEOS_ROOT = PROJECT_ROOT.parent / "test_videolar" / "paket_5000"
OUT_JSON = PROJECT_ROOT / "eval_recall_result.json"

sys.path.insert(0, str(ENGINE_DIR))

from body_intake_rule import (
    BodyIntakeState,
    ShopCropRuleState,
    expand_box_2x,
    should_use_pose_rule,
)
from detector import (
    COCO_BAG_CLASSES,
    COCO_CELL_PHONE,
    COCO_RETAIL_ITEMS,
    OneEuroPoseFilter,
    PersonTracker,
)
from fast_backend import load_yolo, predict


def is_closeup_portrait(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    aspect = bh / float(bw)
    fills = (bh / float(fh)) >= 0.55 and (bw / float(fw)) >= 0.40
    cut_off = y2 >= fh - 6
    head_below_edge = y1 >= int(fh * 0.08)
    return aspect < 1.30 and fills and cut_off and head_below_edge


def run_bag_phone_crop(obj_model: Any, frame: np.ndarray, center_xy: Optional[Tuple[int, int]]) -> Dict[str, Any]:
    if obj_model is None or center_xy is None:
        return {"phone": False, "bag_box": None, "ms": 0.0}
    t0 = time.perf_counter()
    fh, fw = frame.shape[:2]
    cx, cy = int(center_xy[0]), int(center_xy[1])
    half = 80
    cx1, cy1 = max(0, cx - half), max(0, cy - half)
    cx2, cy2 = min(fw, cx + half), min(fh, cy + half)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
        return {"phone": False, "bag_box": None, "ms": 0.0}
    target_cls = sorted(COCO_RETAIL_ITEMS | {COCO_CELL_PHONE})
    res = obj_model.predict(crop, imgsz=160, conf=0.25, classes=target_cls, verbose=False)
    phone = False
    bag_box = None
    if res and res[0].boxes is not None and len(res[0].boxes) > 0:
        oxy = res[0].boxes.xyxy.cpu().numpy()
        ocl = res[0].boxes.cls.cpu().numpy().astype(int)
        for ob, ol in zip(oxy, ocl):
            if int(ol) == COCO_CELL_PHONE:
                phone = True
            elif int(ol) in COCO_BAG_CLASSES and bag_box is None:
                bag_box = (int(ob[0]) + cx1, int(ob[1]) + cy1, int(ob[2]) + cx1, int(ob[3]) + cy1)
    return {"phone": phone, "bag_box": bag_box, "ms": (time.perf_counter() - t0) * 1000.0}


def run_shop_2x_crop(shop_model: Any, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Tuple[float, float, float]:
    t0 = time.perf_counter()
    fh, fw = frame.shape[:2]
    ex1, ey1, ex2, ey2 = expand_box_2x(bbox, fw, fh)
    crop = frame[ey1:ey2, ex1:ex2]
    if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
        return 0.0, 0.0, 0.0
    res = shop_model.predict(crop, imgsz=320, conf=0.15, iou=0.45, verbose=False)
    shop_score = 0.0
    normal_score = 0.0
    if res and res[0].boxes is not None and len(res[0].boxes) > 0:
        confs = res[0].boxes.conf.cpu().numpy()
        clss = res[0].boxes.cls.cpu().numpy().astype(int)
        names = res[0].names or {0: "normal", 1: "suspicious", 2: "shoplifting"}
        for cf, cl in zip(confs, clss):
            cname = str(names.get(int(cl), "")).lower()
            val = float(cf)
            if "normal" in cname or cname.startswith("not_"):
                if val > normal_score:
                    normal_score = val
            elif "shoplifting" in cname or "suspicious" in cname or int(cl) in (1, 2):
                if val > shop_score:
                    shop_score = val
    return shop_score, normal_score, (time.perf_counter() - t0) * 1000.0


def eval_clip(
    pose_model: Any,
    obj_model: Any,
    shop_model: Any,
    video_path: Path,
    step: int = 2,
    shop_thr: float = 0.22,
) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"ok": False, "alert": False, "frames": 0, "total_ms": 0.0, "rule1_hits": 0, "rule2_hits": 0}
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1.0 or fps > 120.0:
        fps = 25.0

    tracker = PersonTracker()
    tracks: Dict[int, Dict[str, Any]] = {}
    frame_idx = 0
    analyzed = 0
    alerted = False
    rule1_hits = 0
    rule2_hits = 0
    total_ms = 0.0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frame_idx += 1
        if frame_idx % step != 0:
            continue
        fh, fw = frame.shape[:2]
        if fw > 960:
            frame = cv2.resize(frame, (960, max(2, int(fh * 960 / fw))), interpolation=cv2.INTER_AREA)
            fh, fw = frame.shape[:2]

        now = frame_idx / float(fps)
        t0 = time.perf_counter()
        results = predict(pose_model, [frame], 320, 0.25, False, iou=0.45, agnostic_nms=True)
        frame_ms = (time.perf_counter() - t0) * 1000.0
        analyzed += 1

        res = results[0] if results else None
        if res is None or res.boxes is None or len(res.boxes) == 0:
            total_ms += frame_ms
            continue

        xyxy = res.boxes.xyxy.cpu().numpy()
        ids = tracker.assign(xyxy)
        kp_xy = res.keypoints.xy.cpu().numpy() if (res.keypoints is not None and res.keypoints.xy is not None) else None
        kp_cf = res.keypoints.conf.cpu().numpy() if (res.keypoints is not None and res.keypoints.conf is not None) else None

        for i, box in enumerate(xyxy):
            tid = int(ids[i])
            bbox = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
            st = tracks.get(tid)
            if st is None:
                st = {
                    "intake": BodyIntakeState(),
                    "shop_crop": ShopCropRuleState(),
                    "filter": OneEuroPoseFilter(),
                    "last_seen": now,
                    "last_alert_time": -1e9,
                    "phone_until": -1e9,
                    "own_suppress_until": -1e9,
                }
                tracks[tid] = st
            st["last_seen"] = now
            if is_closeup_portrait(frame, bbox) or now <= st["phone_until"]:
                continue

            kps_f = None
            kcf_f = None
            if kp_xy is not None and i < len(kp_xy):
                raw_kps = kp_xy[i]
                kcf_f = kp_cf[i] if kp_cf is not None else np.ones(len(raw_kps), dtype=np.float32)
                kps_f = st["filter"].filter(raw_kps, kcf_f, now)

            if should_use_pose_rule(bbox, fw, fh, kps_f, kcf_f):
                st["shop_crop"].reset()
                out = st["intake"].update(
                    now=now,
                    kps=kps_f,
                    confs=kcf_f,
                    bbox=bbox,
                    shelf_polys=[],
                    cashier_polys=[],
                    cooldown_sec=20.0,
                    outside_min_sec=0.35,
                )
                if out.get("own_returned") or out.get("state") == "KENDINDEN":
                    st["own_suppress_until"] = max(st["own_suppress_until"], now + 4.0)
                    st["shop_crop"].reset()
                if out["needs_bag_check"]:
                    st["intake"].candidate_checked = True
                    cand = run_bag_phone_crop(obj_model, frame, out["bag_crop_center"])
                    frame_ms += cand["ms"]
                    if cand["phone"]:
                        st["intake"].suppress_phone(now, duration=4.0)
                        st["phone_until"] = now + 4.0
                        out["alert"] = False
                    elif cand["bag_box"] is not None:
                        st["intake"].set_episode_bag_box(
                            cand["bag_box"], kps_f, kcf_f, bbox, active_side=out.get("active_bag_side", "")
                        )
                if out["alert"] and (now - st["last_alert_time"]) >= 20.0:
                    st["last_alert_time"] = now
                    alerted = True
                    rule1_hits += 1
                    break
            else:
                if now > st["own_suppress_until"]:
                    s_sc, n_sc, c_ms = run_shop_2x_crop(shop_model, frame, bbox)
                    frame_ms += c_ms
                    if st["shop_crop"].update(s_sc, n_sc, threshold=shop_thr, required_consecutive=2):
                        if (now - st["last_alert_time"]) >= 20.0:
                            st["last_alert_time"] = now
                            alerted = True
                            rule2_hits += 1
                            break
                else:
                    st["shop_crop"].reset()

        total_ms += frame_ms
        stale = [tid for tid, s in tracks.items() if now - s["last_seen"] > 8.0]
        for tid in stale:
            del tracks[tid]
        if alerted:
            break

    cap.release()
    return {
        "ok": True,
        "alert": alerted,
        "frames": analyzed,
        "total_ms": total_ms,
        "rule1_hits": rule1_hits,
        "rule2_hits": rule2_hits,
    }


def eval_dataset(
    name: str,
    folder: Path,
    pose_model: Any,
    obj_model: Any,
    shop_model: Any,
    shop_thr: float = 0.22,
) -> Dict[str, Any]:
    clips: List[Tuple[Path, int]] = []
    for cls_name, label in (("shoplifting", 1), ("normal", 0)):
        cdir = folder / cls_name
        if cdir.is_dir():
            for p in sorted(cdir.rglob("*")):
                if p.suffix.lower() in (".mp4", ".avi", ".mkv"):
                    clips.append((p, label))

    tp = fn = fp = tn = 0
    total_frames = 0
    total_ms = 0.0
    r1_pos = r2_pos = 0
    t0 = time.time()

    for idx, (vp, y) in enumerate(clips, 1):
        r = eval_clip(pose_model, obj_model, shop_model, vp, step=2, shop_thr=shop_thr)
        pred = 1 if r["alert"] else 0
        if y == 1 and pred == 1:
            tp += 1
            r1_pos += r["rule1_hits"]
            r2_pos += r["rule2_hits"]
        elif y == 1 and pred == 0:
            fn += 1
        elif y == 0 and pred == 1:
            fp += 1
        else:
            tn += 1
        total_frames += r["frames"]
        total_ms += r["total_ms"]
        if idx % 100 == 0 or idx == len(clips):
            el = time.time() - t0
            print(f"[{name}] {idx}/{len(clips)} ({el:.1f}s) | TP={tp} FN={fn} FP={fp} TN={tn}", flush=True)

    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    precision = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
    avg_ms = total_ms / max(1, total_frames)
    passed = recall >= 0.95

    row = {
        "kume": name,
        "klip": len(clips),
        "yakalama": round(recall, 4),
        "yanlis_alarm": round(fpr, 4),
        "kesinlik": round(precision, 4),
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "ortalama_ms": round(avg_ms, 2),
        "hedef_0_95_gecti": passed,
        "kural1_tp": r1_pos,
        "kural2_tp": r2_pos,
    }
    print(f"RESULT {name}: {json.dumps(row, ensure_ascii=False)}", flush=True)
    return row


def main() -> None:
    pose_model, p_loaded, p_bk, _ = load_yolo("yolov8n-pose.pt", target_imgsz=320)
    obj_model, o_loaded, o_bk, _ = load_yolo("yolov8n.pt", target_imgsz=160)
    shop_model, s_loaded, s_bk, _ = load_yolo("shoplifting_model.pt", target_imgsz=320)
    print(
        f"Loaded pose={Path(p_loaded).name}({p_bk}) | obj160={Path(o_loaded).name}({o_bk}) | shop320={Path(s_loaded).name}({s_bk})",
        flush=True,
    )

    rows = [
        eval_dataset("kisa_klipler", VIDEOS_ROOT / "kisa_klipler", pose_model, obj_model, shop_model, shop_thr=0.22),
        eval_dataset("dcsass_shoplifting", VIDEOS_ROOT / "dcsass_shoplifting", pose_model, obj_model, shop_model, shop_thr=0.22),
    ]

    all_passed = all(r["hedef_0_95_gecti"] for r in rows)
    recall_summary = ", ".join(f"{r['kume']}={r['yakalama']:.4f} (%{r['yakalama']*100:.2f})" for r in rows)
    if all_passed:
        final_line = f"Olculen yakalama: {recall_summary}. Hedef 0.95 tuttu."
    else:
        final_line = f"Olculen yakalama: {recall_summary}. 95 yakalama tutmadi. Olculen yakalama bu dosyadadir."

    report = {
        "hedef_yakalama": 0.95,
        "esik_shoplifting_crop": 0.22,
        "ardisik_ornek": 2,
        "kumeler": rows,
        "sonuc": final_line,
    }
    # Write clean JSON with final line clearly stating measured recall & status
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"SAVED: {OUT_JSON}", flush=True)
    print(final_line, flush=True)


if __name__ == "__main__":
    main()
