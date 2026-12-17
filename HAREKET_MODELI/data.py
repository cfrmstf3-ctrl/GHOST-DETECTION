"""Clips -> per-person 4-second samples, with a leak-free split.

A "bag" is one labelled clip; its samples are (person, time window) pairs. A theft label
only says that SOMEONE in the clip conceals something at SOME moment, so training picks
the most suspicious sample of a theft bag (multiple-instance learning, see train.py).

Each sample is one JPEG: an 8x8 mosaic of 64 square crops. The crop rectangle is fixed
for the whole window, so optical flow shows the person moving and not the crop moving.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from model import FRAMES, SIZE

# Never trained or tuned on: the same 8 real-store cameras as earlier reports.
TEST_CAMERAS = {"010", "013", "021", "022", "036", "038", "045", "054"}
VAL_CAMERAS = {"001", "009", "024", "050"}
WINDOW_SEC = 4.0
CACHE_SIZE = 144
GRID = 8
DET_FRAMES = 6
MAX_PEOPLE = 4
MAX_WINDOWS = 8
FLOW_CLIP = 8.0
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ---------------------------------------------------------------- clip list and split

def _hash_split(key: str) -> str:
    return "val" if zlib.crc32(key.encode()) % 100 < 15 else "train"


def build_bags(root: Path) -> List[dict]:
    """One dict per labelled clip: id, set, label, split, files (played back to back), focus."""
    bags: List[dict] = []
    ucf: Dict[str, Dict[int, Tuple[int, Path]]] = {}
    for lab, y in (("shoplifting", 1), ("normal", 0)):
        for f in sorted((root / "dcsass_shoplifting" / lab).rglob("*.mp4")):
            m = re.fullmatch(r"Shoplifting(\d+)_x264_(\d+)", f.stem)
            if m:
                ucf.setdefault(m[1], {})[int(m[2])] = (y, f)
    for cam, segs in sorted(ucf.items()):
        split = "test" if cam in TEST_CAMERAS else "val" if cam in VAL_CAMERAS else "train"
        for k, (y, f) in sorted(segs.items()):
            near = [j for j in (k - 1, k + 1) if j in segs]
            # A normal segment next to a theft segment would show part of the theft in its
            # 4 s window. Skip it for training; the test keeps every segment.
            if split != "test" and y == 0 and any(segs[j][0] for j in near):
                continue
            files = [segs[j][1] for j in (k - 1, k, k + 1) if j in segs]
            bags.append(dict(id=f"ucf_{cam}_{k}", set="ucf", label=y, split=split, group=cam,
                             files=[str(p.relative_to(root)) for p in files], focus=files.index(f)))

    # Same UCF source family; the theft videos in ucf_uzun are untrimmed duplicates of the
    # segments above (test cameras included), so only its normal videos are used.
    for f in sorted((root / "ucf_uzun" / "normal").rglob("*.mp4")):
        bags.append(dict(id=f"ucfn_{f.stem}", set="ucf", label=0, split=_hash_split(f.stem), group=f.stem,
                         files=[str(f.relative_to(root))], focus=None))

    seen = set()
    for name in ("sd2_uzun", "shop_dataset", "kisa_klipler", "s3_cctv"):
        for lab, y in (("shoplifting", 1), ("normal", 0)):
            for f in sorted((root / name / lab).rglob("*.*")):
                if f.suffix.lower() not in (".mp4", ".avi", ".mov", ".mkv"):
                    continue
                digest = hashlib.md5(f.read_bytes()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                # "shop_lifter_110" and "shop_lifter_110_1" are cuts of one recording
                group = re.sub(r"(\d+)(_\d+)+$", r"\1", f.stem)
                # kisa_klipler and s3_cctv show the same actors in the same room, so validating
                # on one while training on the other would flatter the result: train only.
                fam = "sd" if name in ("sd2_uzun", "shop_dataset") else name
                bags.append(dict(id=f"{name}_{lab}_{f.stem}", set=fam, label=y,
                                 split=_hash_split(f"{fam}/{group}") if fam == "sd" else "train",
                                 group=f"{fam}/{group}",
                                 files=[str(f.relative_to(root))], focus=None))
    for b in bags:
        b["id"] = re.sub(r"[^\w.-]+", "_", b["id"])
    return bags


# ---------------------------------------------------------------- sample extraction

def _probe(path: Path) -> Tuple[float, int]:
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 25.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return (fps if 1.0 <= fps <= 120.0 else 25.0), n


def _read(files: List[Path], start: float, end: float, max_side: int = 640) -> Tuple[List[np.ndarray], List[float]]:
    """Frames of the concatenated files between two times; at most ~20 per second."""
    frames, times, offset = [], [], 0.0
    for p in files:
        fps, n = _probe(p)
        if offset + n / fps > start and offset < end:
            cap = cv2.VideoCapture(str(p))
            i, last = 0, -1.0
            while True:
                t = offset + i / fps
                if t >= end or not cap.grab():
                    break
                if t >= start - 1e-6 and t - last >= 0.049:
                    ok, img = cap.retrieve()
                    if ok:
                        s = max_side / max(img.shape[:2])
                        if s < 1:
                            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                        frames.append(img)
                        times.append(t)
                        last = t
                i += 1
            cap.release()
        offset += n / fps
    return frames, times


def windows_of(files: List[Path], focus: Optional[int]) -> List[Tuple[float, float]]:
    meta = [_probe(p) for p in files]
    durs = [n / f for f, n in meta]
    total = sum(durs)
    if total <= 0:
        return []
    if focus is not None:  # 4 s centred on the labelled segment
        mid = sum(durs[:focus]) + durs[focus] / 2
        a = min(max(0.0, mid - WINDOW_SEC / 2), max(0.0, total - WINDOW_SEC))
        return [(a, min(total, a + WINDOW_SEC))]
    if total <= WINDOW_SEC + 0.5:
        return [(0.0, total)]
    starts = np.arange(0.0, total - WINDOW_SEC + 0.01, WINDOW_SEC / 2)
    if len(starts) > MAX_WINDOWS:
        starts = np.linspace(0.0, total - WINDOW_SEC, MAX_WINDOWS)
    return [(float(a), float(a) + WINDOW_SEC) for a in starts]


class PersonFinder:
    """torchvision COCO detector (BSD-3), so this package needs no AGPL component."""

    def __init__(self, device: str) -> None:
        from torchvision.models import detection as D

        self.device = device
        if device == "cuda":
            self.net = D.fasterrcnn_resnet50_fpn_v2(weights=D.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1)
        else:
            w = D.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1
            self.net = D.fasterrcnn_mobilenet_v3_large_320_fpn(weights=w)
        self.net.to(device).eval()

    @torch.no_grad()
    def __call__(self, images: List[np.ndarray]) -> List[np.ndarray]:
        x = [torch.from_numpy(im[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).to(self.device) for im in images]
        out = []
        for r in self.net(x):
            keep = (r["labels"] == 1) & (r["scores"] >= 0.5)
            out.append(r["boxes"][keep].cpu().numpy())
        return out


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return float(i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i))


def link_people(dets: List[np.ndarray]) -> List[np.ndarray]:
    """Greedy IoU linking over a few frames -> union box per person, longest-seen first."""
    tracks: List[List[np.ndarray]] = []
    for boxes in dets:
        free = list(range(len(tracks)))
        for b in boxes:
            j = max(free, key=lambda k: _iou(tracks[k][-1], b), default=None)
            if j is not None and _iou(tracks[j][-1], b) > 0.15:
                tracks[j].append(b)
                free.remove(j)
            else:
                tracks.append([b])
    tracks = [t for t in tracks if len(t) >= 2] or tracks
    tracks.sort(key=lambda t: (-len(t), -float(np.prod(t[0][2:] - t[0][:2]))))
    return [np.concatenate([np.min([b[:2] for b in t], 0), np.max([b[2:] for b in t], 0)]) for t in tracks[:MAX_PEOPLE]]


def square_crop(box: Optional[np.ndarray], w: int, h: int, pad: float = 0.15) -> Tuple[int, int, int]:
    """(x, y, side); may leave the image, see crop_frames."""
    if box is None:
        side = max(w, h)
        return (w - side) // 2, (h - side) // 2, side
    side = int(max(box[2] - box[0], box[3] - box[1], 24) * (1 + 2 * pad))
    return int((box[0] + box[2]) / 2 - side / 2), int((box[1] + box[3]) / 2 - side / 2), side


def crop_frames(frames: List[np.ndarray], rect: Tuple[int, int, int], size: int) -> np.ndarray:
    x, y, side = rect
    s = size / side
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    h, w = frames[0].shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + side), min(h, y + side)
    out = np.zeros((len(frames), size, size, 3), np.uint8)
    dx0, dy0 = int(round((x0 - x) * s)), int(round((y0 - y) * s))
    dx1, dy1 = min(size, int(round((x1 - x) * s))), min(size, int(round((y1 - y) * s)))
    if dx1 > dx0 and dy1 > dy0:
        for i, f in enumerate(frames):
            out[i, dy0:dy1, dx0:dx1] = cv2.resize(f[y0:y1, x0:x1], (dx1 - dx0, dy1 - dy0), interpolation=interp)
    return out


def to_64(times: List[float], start: float, end: float) -> np.ndarray:
    """Index of the latest real frame at each of 64 evenly spaced times (as live does)."""
    grid = np.linspace(start, end, FRAMES, endpoint=False)
    return np.clip(np.searchsorted(np.asarray(times), grid + 1e-6, side="right") - 1, 0, len(times) - 1)


def extract(bags: List[dict], root: Path, cache: Path, device: str) -> None:
    """Writes cache/img/*.jpg and cache/index.jsonl. Stopping and restarting is safe."""
    (cache / "img").mkdir(parents=True, exist_ok=True)
    index = cache / "index.jsonl"
    done = {json.loads(s)["id"] for s in index.read_text("utf-8").splitlines()} if index.exists() else set()
    todo = [b for b in bags if b["id"] not in done]
    print(f"hazirlanacak klip: {len(todo)} (hazir: {len(done)})", flush=True)
    if not todo:
        return
    find = PersonFinder(device)
    with index.open("a", encoding="utf-8") as fh:
        for n, b in enumerate(todo, 1):
            files = [root / f for f in b["files"]]
            samples = []
            for wi, (a, z) in enumerate(windows_of(files, b["focus"])):
                frames, times = _read(files, a, z)
                if len(frames) < 8:
                    continue
                picks = np.linspace(0, len(frames) - 1, DET_FRAMES).round().astype(int)
                h, w = frames[0].shape[:2]
                frames = [f if f.shape[:2] == (h, w) else cv2.resize(f, (w, h)) for f in frames]
                people = link_people(find([frames[i] for i in picks]))
                idx = to_64(times, a, z)
                for pi, box in enumerate(people or [None]):
                    crops = crop_frames(frames, square_crop(box, w, h), CACHE_SIZE)[idx]
                    mosaic = crops.reshape(GRID, GRID, CACHE_SIZE, CACHE_SIZE, 3).swapaxes(1, 2)
                    mosaic = mosaic.reshape(GRID * CACHE_SIZE, GRID * CACHE_SIZE, 3)
                    name = f"{b['id']}_w{wi}p{pi}.jpg"
                    ok, buf = cv2.imencode(".jpg", mosaic, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if ok:
                        (cache / "img" / name).write_bytes(buf.tobytes())
                        samples.append(dict(img=name, person=box is not None, start=round(a, 2)))
            fh.write(json.dumps({**b, "samples": samples}) + "\n")
            fh.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} klip", flush=True)


# ---------------------------------------------------------------- tensors

def load_mosaic(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"bozuk onbellek dosyasi: {path}")
    v = img.reshape(GRID, CACHE_SIZE, GRID, CACHE_SIZE, 3).swapaxes(1, 2)
    return v.reshape(FRAMES, CACHE_SIZE, CACHE_SIZE, 3)


def compute_flow(video: np.ndarray) -> np.ndarray:
    """(64, S, S, 3) BGR -> (2, 64, S, S) float32 in [-1, 1]; camera shake removed."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in video]
    out = np.zeros((2, len(video), *video.shape[1:3]), np.float32)
    for t in range(1, len(gray)):
        if np.array_equal(gray[t], gray[t - 1]):
            continue  # repeated frame: no motion
        f = dis.calc(gray[t - 1], gray[t], None)
        f -= np.median(f.reshape(-1, 2), axis=0)
        out[:, t] = f.transpose(2, 0, 1)
    return np.clip(out / FLOW_CLIP, -1.0, 1.0)


def to_tensors(video: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    rgb = (video[..., ::-1].astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(rgb.transpose(3, 0, 1, 2)), compute_flow(video)


def center(video: np.ndarray) -> np.ndarray:
    o = (CACHE_SIZE - SIZE) // 2
    return np.ascontiguousarray(video[:, o:o + SIZE, o:o + SIZE])


def augment(v: np.ndarray, rng: random.Random) -> np.ndarray:
    # Live analysis may see only 5-20 frames a second: hold frames at a random rate.
    if rng.random() < 0.6:
        hold = rng.uniform(1.0, 3.4)
        v = v[(np.floor(np.arange(FRAMES) / hold) * hold).astype(int)]
    if rng.random() < 0.3:  # slightly faster or slower action
        speed = rng.uniform(0.8, 1.25)
        idx = (FRAMES - 1) / 2 + (np.arange(FRAMES) - (FRAMES - 1) / 2) * speed
        v = v[np.clip(idx.round().astype(int), 0, FRAMES - 1)]
    side = rng.randint(int(CACHE_SIZE * 0.72), CACHE_SIZE)
    x, y = rng.randint(0, CACHE_SIZE - side), rng.randint(0, CACHE_SIZE - side)
    v = np.stack([cv2.resize(f[y:y + side, x:x + side], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR) for f in v])
    if rng.random() < 0.5:
        v = v[:, :, ::-1]
    if rng.random() < 0.15:  # black-and-white / night camera
        v = np.repeat(v.mean(-1, keepdims=True).astype(np.uint8), 3, -1)
    if rng.random() < 0.3:  # low-resolution camera
        k = rng.randint(40, 90)
        v = np.stack([cv2.resize(cv2.resize(f, (k, k), interpolation=cv2.INTER_AREA), (SIZE, SIZE)) for f in v])
    lut = np.clip((np.arange(256) / 255.0) ** rng.uniform(0.7, 1.4) * 255 * rng.uniform(0.8, 1.2)
                  + rng.uniform(-18, 18), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(lut[v])


class Samples(Dataset):
    """items: (image file, label, bag number)"""

    def __init__(self, cache: Path, items: List[Tuple[str, int, int]], train: bool) -> None:
        self.dir, self.items, self.train = cache / "img", items, train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        cv2.setNumThreads(0)
        name, y, bag = self.items[i]
        v = load_mosaic(self.dir / name)
        v = augment(v, random.Random(int(torch.randint(2**31, (1,))))) if self.train else center(v)
        rgb, flow = to_tensors(v)
        return torch.from_numpy(rgb), torch.from_numpy(flow), float(y), bag


def load_index(cache: Path) -> List[dict]:
    rows = [json.loads(s) for s in (cache / "index.jsonl").read_text("utf-8").splitlines()]
    return [r for r in rows if r["samples"]]
