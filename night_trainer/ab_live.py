#!/usr/bin/env python3
"""Canlı motoru, ikinci zamansal modelin farklı sürümleriyle aynı 31 kesitte (21 hırsızlık + 10 normal) çalıştırır.

Kollar:
  tek  : ikinci model yok (yalnız ana model, telefon eşiği 0,72)
  v3   : üründeki ikinci model (dikkat: bu kesitlerin videolarını eğitimde görmüştür)
  <ad> : checkpoints/cv/<ad>/ modelleri; her video, o videoyu eğitimde GÖRMEMİŞ kat modeliyle denenir
Her kesit ayrı süreçte çalışır (önceki kesitten durum taşınmaz). Bulut VLM kapalıdır, dışarı görüntü gitmez.
Kullanım: python ab_live.py run tek v3 mixup_t2 [--jobs 4] [--only 3] | python ab_live.py score tek v3 mixup_t2
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ucf_live_audit as U

N = Path(__file__).resolve().parent
OUT = N / "cache" / "ab_live"
NOWHERE = "http://127.0.0.1:9/"


def cuts():
    theft, normal = [], []
    for p, ev in U.video_set("tune", 20):
        for a, b in ev:
            s = max(0, a - 20)
            theft.append((str(p), s, min(b + 10, s + 75), [[a - s, b - s]]))
        if not ev and len(normal) < 10:
            normal.append((str(p), 30, 130, []))
    # hırsızlık ve normal dönüşümlü: yarıda kesilirse sonuç yine dengeli
    return [x for i in range(max(len(theft), len(normal))) for x in theft[i:i + 1] + normal[i:i + 1]]


MALL = Path("/home/kpojk/Masaüstü/ghost_5060/ek_veri/mall_rahulsonboro/normal")  # yalnız ölçüm: eğitim için izin yok


def wide_cuts():
    """Geniş normal küme (yanlış alarm ölçümü): market kamerası kayıtları + `cuts()` içinde olmayan UCF normalleri."""
    groups, mall = {}, []
    for f in sorted(MALL.glob("*.mp4")):
        groups.setdefault(f.stem.split("_clip_")[0], []).append(str(f))
    for files in groups.values():
        mall += [("|".join(files[i:i + 4]), 0, 40, []) for i in range(0, len(files), 8)]
    ucf = [p for p, ev in U.video_set("tune", 0) if not ev][10:]
    ucf = [(str(p), 30, 90, []) for p in ucf[:: max(1, len(ucf) // 60)][:60]]
    return [x for i in range(max(len(mall), len(ucf))) for x in mall[i:i + 1] + ucf[i:i + 1]]


VLM_BUDGET = 100  # kullanıcının izin verdiği toplam Gemini isteği; ikinci aşamaya çıkan istek iki sayılır
VLM_URL = "https://ghost-detection-pro.vercel.app/api/vlm/verify"


def spend(n, limit=VLM_BUDGET):
    """Süreçler arası ortak sayaç; sınırı aşacaksa False döner."""
    import fcntl

    with open(N / "cache" / "ab_live" / "gemini_sayac.txt", "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        used = int(f.read() or 0)
        if used + n > limit:
            return False
        f.truncate(0)
        f.write(str(used + n))
    return True


def watch_vlm(auditor, mode, folder):
    """Gemini açık ölçüm. `kuru`: istek göndermez, yalnız sayar. `yok`: sunucu cevap vermiyor. `gercek`: sayaçla sınırlı gerçek istek. Her çağrı kaydedilir."""
    import time

    import vlm_verifier as VV

    real, calls = auditor.det.vlm_verifier, []
    real.url = VLM_URL
    send = real.verify

    def verify(frames, **kw):
        row = {"t": round(auditor.cur_sec, 2), "trigger": kw.get("trigger", ""), "escalate": bool(kw.get("escalate_borderline"))}
        if mode == "kuru":
            res = {"available": True, "verdict": "uncertain", "confidence": 0.5}
        elif mode == "yok":  # kota bitti / internet yok
            res = {"available": False, "verdict": "uncertain", "reason": "HTTP 429: quota"}
        elif not spend(1):
            res = {"available": False, "verdict": "uncertain", "reason": "test_butcesi_bitti"}
        else:
            t0 = time.time()
            res = send(frames, **kw)
            if res.get("escalated"):
                spend(1, VLM_BUDGET + 20)
            row["sn"] = round(time.time() - t0, 1)
            time.sleep(max(0.0, 9.0 - (time.time() - t0)))  # iki süreçle dakikada 15 istek sınırının altında
        row.update({k: v for k, v in res.items() if k != "quota"})
        if mode == "gercek":
            folder.mkdir(parents=True, exist_ok=True)
            import cv2
            import numpy as np
            picks = [VV._unpack_item(p)[1] for p in VV._sample_chronological(frames, max_frames=8, pick_sharpest=True, action_dense=True)]
            cv2.imwrite(str(folder / f"{len(calls):02d}.jpg"), np.hstack([cv2.resize(i, (200, 300)) for i in picks if i is not None]))
        calls.append(row)
        return res

    real.verify = verify
    auditor.cfg.vlm_check_enabled = True
    return calls


def clean_cuts():
    """Hiçbir modelin eğitimde görmediği hırsızlıklar: UCF test + elle işaretlenmiş market canlandırmaları (yalnız ölçüm)."""
    from ingest_new_theft_2026_12 import MALL as SPANS

    out = []
    for p, ev in U.video_set("test", 1):
        for a, b in ev:
            s = max(0, a - 20)
            out.append((str(p), s, min(b + 10, s + 75), [[a - s, b - s]]))
    for f in sorted((MALL.parent / "theft").glob("*.mp4")):
        spans = sorted(SPANS.get(f.stem[-8:], ([], []))[0])
        events = []
        for a, b in spans:  # bitişik saklamalar tek olay
            if events and a - events[-1][1] <= U.MERGE_SEC:
                events[-1][1] = max(events[-1][1], b)
            else:
                events.append([a, b])
        if events:
            out.append((str(f), 0, 60, events))
    return out


WIDE = os.environ.get("AB_SET") == "genis"  # alt süreçlere de geçer
if WIDE:
    OUT, cuts = OUT / "genis", wide_cuts
if os.environ.get("AB_SET") == "temiz":
    OUT, cuts = OUT / "temiz", clean_cuts


def key(cut):
    return f"{Path(cut[0].split("|")[0]).stem}@{cut[1]:.0f}"


def second_model(arm, cut):
    arm = arm.split("@")[0]  # ad@pay: ikinci modelin karardaki payı (varsayılan üründeki değer)
    if arm == "tek":
        return ""
    if arm == "v3":
        return str(U.AI_ENGINE / "temporal_action_model_v3_int8.onnx")
    folder = N / "checkpoints" / "cv" / arm
    fold = json.loads((folder / "folds.json").read_text()).get(Path(cut[0].split("|")[0]).stem.replace("_x264", ""))
    return str(folder / ("full_int8.onnx" if fold is None else f"f{fold}_int8.onnx"))  # katlarda yoksa eğitimde hiç yoktur


def one(index, second, out, share=""):
    """Alt süreç: tek kesit."""
    import cv2

    src, a, b, events = cuts()[index]
    sys.path.insert(0, str(U.AI_ENGINE))
    from temporal_verifier import TemporalActionVerifier as T

    load = T._load_second
    T._load_second = lambda self, path: load(self, Path(second)) if second else None
    from eval_false_alarms import Auditor

    with tempfile.TemporaryDirectory() as tmp:
        auditor = Auditor("balanced", 0.65)
        verifier = auditor.det.temporal_verifier
        assert not auditor.cfg.vlm_check_enabled and verifier.available and verifier.has_second == bool(second)
        if share:
            verifier.second_share = float(share)
        mode, calls = os.environ.get("AB_VLM", ""), []
        if mode:
            calls = watch_vlm(auditor, mode, Path(out).with_suffix(""))
        row, offset = None, 0.0
        # Market kayıtları birbirini izlemeyen 10 sn'lik parçalar: her biri ayrı işlenir. Uç uca eklenince takipçi ek
        # yerinde bir kişiyi başkasına bağlıyor ve sahte alarm doğuyordu.
        for n, part in enumerate(src.split("|")):
            dst, w = Path(tmp) / f"cut{n}.avi", None
            cap = cv2.VideoCapture(part)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps < a + 5:
                a, b = 0, b - a  # kısa video: baştan
            cap.set(cv2.CAP_PROP_POS_MSEC, a * 1000)
            for _ in range(int((b - a) * fps)):
                ok, frame = cap.read()
                if not ok:
                    break
                k = 1920 / max(frame.shape[:2])
                if k < 1:
                    frame = cv2.resize(frame, (round(frame.shape[1] * k), round(frame.shape[0] * k)), interpolation=cv2.INTER_AREA)
                if w is None:
                    w = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"MJPG"), fps, (frame.shape[1], frame.shape[0]))
                    w.set(cv2.VIDEOWRITER_PROP_QUALITY, 97)
                w.write(frame)
            w.release()
            first = len(calls)
            r = auditor.audit(dst, trace=True)
            dst.unlink()
            for c in calls[first:]:
                c["t"] = round(c["t"] + offset, 2)
            r["alert_secs"] = [round(t + offset, 1) for t in r["alert_secs"]]
            for e in r["trace"]:
                e["now"] += offset
                e["tid"] += 1000 * n
            if row is None:
                row = r
            else:
                for k in ("alert_secs", "levels", "triggers", "reasons", "trace"):
                    row[k] += r[k]
                for k in ("alerts", "alarm_alerts", "duration_sec"):
                    row[k] += r[k]
            offset += r["duration_sec"]
        if mode:
            row["gemini"] = calls
    row.pop("fall_trace", None)
    row.pop("alert_features", None)
    row.update(cut=key((src, a)), events=events, second=second)
    Path(out).write_text(json.dumps(row, default=float))
    sys.stdout.flush()
    os._exit(0)


def run(arms, jobs, only):
    todo = []
    picks = os.environ.get("AB_CUTS", "").split()  # yalnız bu kesitler
    for i, cut in list(enumerate(cuts()))[: only or None]:
        if picks and key(cut) not in picks:
            continue
        for arm in arms:
            out = OUT / (arm + ("_gemini_" + os.environ["AB_VLM"] if os.environ.get("AB_VLM") else "")) / f"{key(cut)}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                todo.append((i, arm, cut, out))
    cores = max(1, (os.cpu_count() or 4) // jobs)
    free = list(range(jobs))

    def work(t):
        i, arm, cut, out = t
        slot = free.pop()
        with tempfile.TemporaryDirectory(prefix="ghost_ab_") as data:
            env = {**os.environ, "GHOST_NO_AUTOSTART": "1", "GHOST_DATA_DIR": data, "GHOST_VLM_URL": NOWHERE, "CUDA_VISIBLE_DEVICES": "",
                   "OMP_NUM_THREADS": str(cores), "GHOST_TEMPORAL_BACKEND": "onnx"}
            cmd = ["nice", "taskset", "-c", f"{slot * cores}-{slot * cores + cores - 1}", sys.executable, __file__, "one", str(i), second_model(arm, cut), str(out), arm.partition("@")[2]]
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        free.append(slot)
        print(f"{arm} {key(cut)} {'tamam' if out.exists() else 'HATA: ' + r.stderr[-600:]}", flush=True)
        return out.exists()

    with ThreadPoolExecutor(jobs) as pool:
        ok = list(pool.map(work, todo))
    return all(ok)


def score(arms):
    rows = {a: {f.stem: json.loads(f.read_text()) for f in (OUT / a).glob("*.json")} for a in arms}
    common = set.intersection(*(set(r) for r in rows.values()))
    print(f"ortak kesit: {len(common)}")
    for a in arms:
        r = [rows[a][k] for k in sorted(common)]
        for label, only in (("telefon", True), ("panel dahil", False)):
            s = U.score_rows(r, only)
            print(f"{a:10s} {label:11s} yakalama {s['olay_yakalama']:6s} yanlis {s['yanlis_alarm']:3d} dogru={s['tetik_dogru']} yanlis={s['tetik_yanlis']}")
        print(f"{a:10s} yakalanan (telefon): {[x['cut'] for x in r if x['events'] and U.score_rows([x])['olay_yakalama'][0] == '1']}")


if __name__ == "__main__":
    if sys.argv[1] == "one":
        one(int(sys.argv[2]), *sys.argv[3:6])
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score"))
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.arms)
    else:
        sys.exit(0 if run(a.arms, a.jobs, a.only) else 1)
