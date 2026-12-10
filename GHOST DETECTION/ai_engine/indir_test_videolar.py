"""Parallel, resumable downloader for a 5,000-video labeled CCTV shoplifting benchmark
(short + long videos) from public Hugging Face repositories.

Downloads into `<repo>/test_videolar/paket_5000/`:
  - kisa_klipler/      (MNNIT: 182 short clips — 92 shoplifting, 90 normal)
  - sd2_uzun/          (Shoplifting Dataset 2.0: 276 LONG clips — 109 shoplifting, 167 normal/see-and-let)
  - dcsass_shoplifting/(DCSASS Shoplifting: 889 clips — 152 shoplifting, 737 normal)
  - shop_dataset/      (Shop DataSet: 855 medium/long store clips — 324 shoplifting, 531 normal)
  - s3_cctv/           (S3 custom CCTV: 612 clips — 213 shoplifting, 399 normal)
  - ucf_uzun/          (UCF-Crime LONG full-length CCTV: up to 150 long clips — 50 shoplifting, 100 normal)
  - dcsass_ek/         (DCSASS Stealing + Normal CCTV clips to reach target total = 5,000 videos)

Usage:
  python indir_test_videolar.py --target 5000 --workers 12
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Dict, List, Tuple

import requests

ENGINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = ENGINE_DIR.parents[1]
OUT_ROOT = REPO_ROOT / "test_videolar" / "paket_5000"

REPO_TCC = "menezes-luis/tcc-shoplifting"
REPO_COL = "NaveenKumarGottipalli/Shoplifting_DataCollection"


def _hf_resolve_url(repo: str, path: str) -> str:
    quoted = "/".join(urllib.parse.quote(p, safe="") for p in path.split("/"))
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{quoted}"


def _hf_list_recursive(repo: str, sub: str) -> List[dict]:
    quoted = "/".join(urllib.parse.quote(p, safe="") for p in sub.split("/"))
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{quoted}"
    out: List[dict] = []
    pages = 0
    while url and pages < 40:
        pages += 1
        r = requests.get(url, params={"recursive": "true"} if "cursor" not in url else None, timeout=25)
        if not r.ok:
            break
        out.extend(r.json())
        nxt = None
        for part in r.headers.get("Link", "").split(","):
            if 'rel="next"' in part:
                nxt = part.split(";")[0].strip().strip("<>")
        url = nxt
    return out


def _fetch_csv_labels(repo: str, csv_path: str) -> Dict[str, int]:
    url = _hf_resolve_url(repo, csv_path)
    r = requests.get(url, timeout=20)
    labels: Dict[str, int] = {}
    if not r.ok:
        return labels
    for line in r.text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[2] in ("0", "1"):
            labels[parts[0]] = int(parts[2])
    return labels


def _collect_download_plan(target_total: int, max_ucf_long: int = 120) -> List[Tuple[str, Path, int]]:
    """Build deterministic list of (url, local_dest_path, size_bytes) up to target_total."""
    plan: List[Tuple[str, Path, int]] = []
    seen_dest: set[Path] = set()

    def add_item(url: str, dest: Path, size: int) -> None:
        if dest in seen_dest:
            return
        seen_dest.add(dest)
        plan.append((url, dest, size))

    # 1) MNNIT -> kisa_klipler (182)
    print("[1/7] MNNIT (kisa_klipler) listeleniyor...", flush=True)
    for f in _hf_list_recursive(REPO_TCC, "Shoplifting - MNNIT"):
        p = f.get("path", "")
        if not p.lower().endswith((".mp4", ".avi", ".mkv")):
            continue
        cls = "shoplifting" if "/shoplifting/" in p.lower() else "normal"
        add_item(_hf_resolve_url(REPO_TCC, p), OUT_ROOT / "kisa_klipler" / cls / Path(p).name, int(f.get("size", 0)))

    # 2) Shoplifting Dataset 2.0 -> sd2_uzun (276 LONG clips)
    print("[2/7] Shoplifting Dataset 2.0 (sd2_uzun - uzun klipler) listeleniyor...", flush=True)
    for f in _hf_list_recursive(REPO_TCC, "Shoplifting Dataset 2.0"):
        p = f.get("path", "")
        if not p.lower().endswith((".mp4", ".avi", ".mkv")):
            continue
        low = p.lower()
        if "/shoplifting/" in low:
            cls = "shoplifting"
        elif "/see and let/" in low:
            cls = "see_and_let_normal"
        else:
            cls = "normal"
        add_item(_hf_resolve_url(REPO_TCC, p), OUT_ROOT / "sd2_uzun" / cls / Path(p).name, int(f.get("size", 0)))

    # 3) DCSASS Shoplifting (889 clips, exact CSV labels)
    print("[3/7] DCSASS Shoplifting (889 klip) listeleniyor...", flush=True)
    shop_csv = _fetch_csv_labels(REPO_TCC, "DCSASS_Dataset/Shoplifting.csv")
    for f in _hf_list_recursive(REPO_TCC, "DCSASS_Dataset"):
        p = f.get("path", "")
        if not p.lower().endswith(".mp4"):
            continue
        stem = Path(p).stem
        if stem not in shop_csv:
            continue
        cls = "shoplifting" if shop_csv[stem] == 1 else "normal"
        add_item(_hf_resolve_url(REPO_TCC, p), OUT_ROOT / "dcsass_shoplifting" / cls / Path(p).name, int(f.get("size", 0)))

    # 4) Shop DataSet (855 medium/long store clips)
    print("[4/7] Shop DataSet (855 magaza videosu) listeleniyor...", flush=True)
    for f in _hf_list_recursive(REPO_COL, "Shop DataSet"):
        p = f.get("path", "")
        if not p.lower().endswith((".mp4", ".avi", ".mkv")):
            continue
        low = p.lower()
        cls = "normal" if "non shop" in low else "shoplifting"
        add_item(_hf_resolve_url(REPO_COL, p), OUT_ROOT / "shop_dataset" / cls / Path(p).name, int(f.get("size", 0)))

    # 5) S3 Custom CCTV (612 shoplifting + normal clips; skip violence)
    print("[5/7] S3 CCTV (612 klip) listeleniyor...", flush=True)
    for f in _hf_list_recursive(REPO_COL, "S3/data/customdataset"):
        p = f.get("path", "")
        if not p.lower().endswith((".mp4", ".avi", ".mkv")):
            continue
        low = p.lower()
        if "/shoplifting/" in low:
            cls = "shoplifting"
        elif "/normal/" in low:
            cls = "normal"
        else:
            continue
        add_item(_hf_resolve_url(REPO_COL, p), OUT_ROOT / "s3_cctv" / cls / Path(p).name, int(f.get("size", 0)))

    # 6) UCF-Crime LONG full-length CCTV videos (50 shoplifting + up to 70 normal, capped by size so fast)
    print("[6/7] UCF-Crime (uzun guvenlik kameralari) listeleniyor...", flush=True)
    ucf_shop = [
        f for f in _hf_list_recursive(REPO_COL, "UCF/UCF_Crimes/Videos/Shoplifting")
        if f.get("path", "").lower().endswith(".mp4")
    ]
    ucf_shop.sort(key=lambda x: int(x.get("size", 0)))
    for f in ucf_shop[: min(50, max_ucf_long // 2)]:
        p = f["path"]
        add_item(_hf_resolve_url(REPO_COL, p), OUT_ROOT / "ucf_uzun" / "shoplifting" / Path(p).name, int(f.get("size", 0)))

    ucf_norm = [
        f for f in _hf_list_recursive(REPO_COL, "UCF/UCF_Crimes/Videos/Testing_Normal_Videos_Anomaly")
        if f.get("path", "").lower().endswith(".mp4")
    ]
    ucf_norm.sort(key=lambda x: int(x.get("size", 0)))
    for f in ucf_norm[: max(0, max_ucf_long - min(50, max_ucf_long // 2))]:
        p = f["path"]
        add_item(_hf_resolve_url(REPO_COL, p), OUT_ROOT / "ucf_uzun" / "normal" / Path(p).name, int(f.get("size", 0)))

    # 7) Extra DCSASS clips (Stealing theft=1 + real normal=0 CCTV segments) to reach exact target_total (5000)
    remaining = max(0, target_total - len(plan))
    if remaining > 0:
        print(f"[7/7] Hedefe ({target_total}) ulasmak icin {remaining} ek DCSASS CCTV klibi listeleniyor...", flush=True)
        extra_cats = [
            ("Stealing", True),    # label=1 -> shoplifting/theft, label=0 -> normal
            ("Burglary", False),   # only label=0 (normal surveillance)
            ("Robbery", False),    # only label=0 (normal surveillance)
            ("Vandalism", False),  # only label=0 (normal surveillance)
            ("Arrest", False),     # only label=0 (normal surveillance)
            ("Assault", False),    # only label=0 (normal surveillance)
            ("Abuse", False),      # only label=0 (normal surveillance)
        ]
        for cat, keep_pos_as_theft in extra_cats:
            if len(plan) >= target_total:
                break
            csv_map = _fetch_csv_labels(REPO_COL, f"DCSASS Dataset/Labels/{cat}.csv")
            if not csv_map:
                continue
            files = _hf_list_recursive(REPO_COL, f"DCSASS Dataset/{cat}")
            for f in files:
                if len(plan) >= target_total:
                    break
                p = f.get("path", "")
                if not p.lower().endswith(".mp4"):
                    continue
                stem = Path(p).stem
                if stem not in csv_map:
                    continue
                lbl = csv_map[stem]
                if lbl == 1 and keep_pos_as_theft:
                    cls = "shoplifting"
                elif lbl == 0:
                    cls = "normal"
                else:
                    continue
                add_item(_hf_resolve_url(REPO_COL, p), OUT_ROOT / "dcsass_ek" / cls / f"{cat}_{Path(p).name}", int(f.get("size", 0)))

    return plan[:target_total]


def _download_one(item: Tuple[str, Path, int]) -> Tuple[bool, str, int]:
    url, dest, expected_size = item
    if dest.is_file() and dest.stat().st_size > 1024:
        return True, "cached", int(dest.stat().st_size)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(10, 60)) as r:
                if not r.ok:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                written = 0
                with open(tmp, "wb") as fp:
                    for chunk in r.iter_content(chunk_size=131072):
                        if chunk:
                            fp.write(chunk)
                            written += len(chunk)
            if written > 512:
                tmp.replace(dest)
                return True, "downloaded", written
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    tmp.unlink(missing_ok=True)
    return False, f"failed:{dest.name}", 0


def main() -> None:
    parser = argparse.ArgumentParser(description="5000 etiketli CCTV hirstizlik/normal test videosu indirici")
    parser.add_argument("--target", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-ucf-long", type=int, default=120)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    plan = _collect_download_plan(args.target, max_ucf_long=args.max_ucf_long)

    by_grp: Dict[str, Dict[str, int]] = {}
    tot_mb = 0.0
    for _url, dest, sz in plan:
        grp = dest.parents[1].name
        cls = "shoplifting" if "shop" in dest.parent.name.lower() else "normal"
        by_grp.setdefault(grp, {"shoplifting": 0, "normal": 0})
        by_grp[grp][cls] += 1
        tot_mb += sz / (1024 * 1024)

    summary = {"hedef": args.target, "planlanan": len(plan), "tahmini_mb": round(tot_mb, 1), "gruplar": by_grp}
    print("INDIRME PLANI:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.plan_only:
        return

    t0 = time.time()
    ok_n = cached_n = fail_n = 0
    bytes_dl = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for i, (ok, status, nbytes) in enumerate(pool.map(_download_one, plan), start=1):
            if ok:
                ok_n += 1
                if status == "cached":
                    cached_n += 1
                else:
                    bytes_dl += nbytes
            else:
                fail_n += 1
            if i % 100 == 0 or i == len(plan):
                mb = bytes_dl / (1024 * 1024)
                dt = max(0.1, time.time() - t0)
                print(
                    f"ILERLEME {i}/{len(plan)} | ok={ok_n} (cache={cached_n}) hata={fail_n} | "
                    f"{mb:.1f} MB ({mb/dt:.1f} MB/s) | {dt:.0f}s",
                    flush=True,
                )

    manifest = {
        **summary,
        "indirilen_ok": ok_n,
        "hata": fail_n,
        "sure_sn": round(time.time() - t0, 1),
        "klasor": str(OUT_ROOT.resolve()),
    }
    (OUT_ROOT / "paket_ozet.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("INDIRME TAMAMLANDI:", json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
