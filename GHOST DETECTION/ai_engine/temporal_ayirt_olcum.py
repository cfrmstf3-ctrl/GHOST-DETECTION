"""Measure the temporal (R(2+1)D) model's raw discriminative power per clip, independent of the hand
rule. For each clip: detect the main person each frame, cut person crops in three styles and run the
temporal verifier over a sliding 16-frame tube per style:

  tight  - the bare person box
  train  - the padding the model was trained with (HAZIR_YOLO_DATASET/temporal_egit.py: 20 % / 14 %)
  live2x - the 2x box the live engine currently feeds it (body_intake_rule.expand_box_2x)

Recorded per style: the max shoplifting probability, and the max over windows of the lower of two
consecutive windows ("sustained"), which is what a direct alarm that needs two agreeing windows sees.
If missed thefts score clearly higher than normal clips, the temporal model is worth wiring in as a
second candidate source; if not, it cannot rescue those clips either.
"""
from __future__ import annotations

import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE))

STYLES = tuple(s.strip() for s in os.environ.get("GHOST_MEASURE_STYLES", "tight,train,live2x").split(",") if s.strip())


def _crop(frame, box, style: str):
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    bw, bh = x2 - x1, y2 - y1
    if style == "train":
        px, py = bw * 0.20, bh * 0.14
        x1, y1, x2, y2 = x1 - px, y1 - py, x2 + px, y2 + py
    elif style == "live2x":
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        x1, y1, x2, y2 = cx - bw, cy - bh, cx + bw, cy + bh
    x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
    x2, y2 = min(fw, int(round(x2))), min(fh, int(round(y2)))
    if x2 - x1 < 12 or y2 - y1 < 24:
        return None
    return frame[y1:y2, x1:x2]


def _run(args: Tuple[str, str]) -> Dict[str, Any]:
    label, clip = args
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import cv2
    import numpy as np

    from fast_backend import load_yolo, predict
    from temporal_verifier import TemporalActionVerifier

    pose = load_yolo("yolo26n-pose.pt", target_imgsz=448)[0]
    tv = TemporalActionVerifier(str(ENGINE / "temporal_action_model_int8.onnx"))
    if not tv.available:
        return {"clip": Path(clip).name, "label": label, "error": "temporal model unavailable"}

    cap = cv2.VideoCapture(clip)
    tubes: Dict[str, List[np.ndarray]] = {s: [] for s in STYLES}
    peak = {s: 0.0 for s in STYLES}
    sustained = {s: 0.0 for s in STYLES}
    prev = {s: 0.0 for s in STYLES}
    windows = 0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % 2:  # the live engine analyses about every 2nd frame
            continue
        h, w = frame.shape[:2]
        if w > 960:
            frame = cv2.resize(frame, (960, max(2, round(h * 960.0 / w))), interpolation=cv2.INTER_AREA)
        r = predict(pose, [frame], 448, 0.30, False)[0]
        if r.boxes is None or len(r.boxes.xyxy) == 0:
            continue
        xy = r.boxes.xyxy.cpu().numpy() if hasattr(r.boxes.xyxy, "cpu") else np.asarray(r.boxes.xyxy)
        areas = (xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1])
        box = xy[int(np.argmax(areas))]  # largest person: the closest, most reliable one
        got = False
        for s in STYLES:
            c = _crop(frame, box, s)
            if c is None or c.size == 0:
                continue
            got = True
            tubes[s].append(cv2.resize(c, (112, 112), interpolation=cv2.INTER_AREA))
            if len(tubes[s]) > 24:
                tubes[s].pop(0)
        lead = tubes[STYLES[0]]
        if not got or len(lead) < 16 or len(lead) % 4:
            continue
        windows += 1
        for s in STYLES:
            if len(tubes[s]) < 16:
                continue
            res = tv.predict_with_embedding(list(tubes[s]), use_tta=False)
            if res is None:
                continue
            p = float(res[1])
            peak[s] = max(peak[s], p)
            sustained[s] = max(sustained[s], min(p, prev[s]))
            prev[s] = p
    cap.release()
    out: Dict[str, Any] = {"clip": Path(clip).name, "label": label, "windows": windows, "frames": idx}
    for s in STYLES:
        out[f"{s}_peak"] = round(peak[s], 4)
        out[f"{s}_sus"] = round(sustained[s], 4)
    return out


def main() -> None:
    import argparse

    import numpy as np

    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help="label=@listfile (one clip path per line)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    jobs: List[Tuple[str, str]] = []
    for spec in args.set:
        label, src = spec.split("=", 1)
        items = [l.strip() for l in Path(src[1:]).read_text().splitlines() if l.strip()]
        jobs.extend((label, c) for c in items)
    random.Random(3).shuffle(jobs)  # interleave labels so partial results are already comparable

    print(f"{len(jobs)} klip, {args.workers} isci", flush=True)
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_run, jobs):
            rows.append(res)
            tag = " ".join(f"{s}={res.get(s + '_peak', '-')}/{res.get(s + '_sus', '-')}" for s in STYLES)
            print(f"[{len(rows)}/{len(jobs)}] {res.get('label'):10s} {tag} {res.get('clip', '')}", flush=True)

    summary: Dict[str, Any] = {}
    for lab in dict.fromkeys(r["label"] for r in rows):
        summary[lab] = {}
        for s in STYLES:
            for kind in ("peak", "sus"):
                vals = np.array([r[f"{s}_{kind}"] for r in rows if r["label"] == lab and f"{s}_{kind}" in r])
                if vals.size:
                    summary[lab][f"{s}_{kind}"] = {
                        "n": int(vals.size),
                        "median": round(float(np.median(vals)), 3),
                        **{f">={t}": int((vals >= t).sum()) for t in (0.5, 0.7, 0.82, 0.9, 0.95)},
                    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
