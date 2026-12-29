#!/usr/bin/env python3
"""R(2+1)D-18 kişi-tüpü modelini DCSASS/SD2/MNNIT + UCF-Crime train tüpleriyle baştan sona ince ayarlar.

Sızıntı önlemi: gruplar kaynak videodur; UCF test ve DCSASS holdout videoları eğitime/doğrulamaya girmez.
Seçim yalnızca doğrulama grubunda (eğitimde olmayan UCF train videoları) yapılır.
Kullanım: python train_temporal_v3.py --name a --seed 0 [--epochs 12]
"""
import argparse, hashlib, json, re, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

N = Path(__file__).resolve().parent
P = Path("/home/kpojk/Masaüstü/ghost_5060/HAZIR_YOLO_DATASET")
BLOCK = {34, 36, 38, 40, 41, 10, 13, 21, 22}  # UCF test + DCSASS holdout hırsızlık videoları
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1, 1)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def group(f):
    m = re.search(r"(Shoplifting\d+|Normal_Videos_?\d+)_x264", f)
    return m.group(1) if m else re.sub(r"_t\d+_w\d+\.npy$", "", f)


def items(new=True):
    """`new`: 29 Aralık 2026 setleri (ingest_new_theft_2026_12.py); yalnızca eğitime girer, kopyalar atılır."""
    tr, te = [], []
    for d in ("temporal_tubes_v2", "temporal_tubes_ucf"):
        man = json.loads((P / d / "manifest.json").read_text())
        man = man if isinstance(man, list) else next(v for v in man.values() if isinstance(v, list))
        for x in {x["file"]: x for x in man}.values():
            p = P / d / x["file"]
            if not p.is_file():
                continue
            g = group(x["file"])
            m = re.match(r"Shoplifting(\d+)$", g)
            if d.endswith("ucf") and x["split"] == "test":
                te.append((p, x["label"], g, x["source"]))
            elif not (m and int(m.group(1)) in BLOCK):
                tr.append((p, x["label"], g, x["source"]))
    extra = P / "temporal_tubes_yeni"
    if new and extra.is_dir():
        copies = json.loads((extra / "kopyalar.json").read_text())
        for f in sorted(extra.glob("manifest_*.json")):
            tr += [(extra / x["file"], x["label"], x["video"], x["source"]) for x in json.loads(f.read_text()) if x["file"] not in copies]
    test_groups = {t[2] for t in te}
    return [t for t in tr if t[2] not in test_groups], te


def load(it):
    # Tüpler zaten RGB kaydedilir (temporal_egit.py, ucf_tubes.py). İlk sürüm kanalları burada bir daha ters çeviriyordu:
    # temporal_action_model_v3_int8.onnx (5f7e259) mavi tenli insanlarla eğitildi, canlıda ise doğru renk görüyor.
    if len(it) < 2000:
        return torch.from_numpy(np.stack([np.load(t[0]) for t in it])).permute(0, 4, 1, 2, 3)
    # 9000 tüp 5,5 GB tutar: diskteki tek dosyadan okunur, bellek dolunca sistem sayfaları bırakabilir.
    key = hashlib.md5("".join(f"{t[0]}{t[0].stat().st_mtime_ns}" for t in it).encode()).hexdigest()[:12]
    file = N / "cache" / f"tupler_{key}.npy"
    if not file.exists():
        file.parent.mkdir(exist_ok=True)
        tmp = file.with_suffix(".tmp")
        X = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(it), 16, 112, 112, 3))
        for i, t in enumerate(it):
            X[i] = np.load(t[0])
        X.flush()
        del X
        tmp.rename(file)
    return torch.from_numpy(np.load(file, mmap_mode="c")).permute(0, 4, 1, 2, 3)


def norm(x):
    return (x.float() / 255 - MEAN.to(x.device)) / STD.to(x.device)


def augment(x):
    b = x.shape[0]
    x = x.float()
    if torch.rand(1) < 0.5:
        x = x.flip(-1)
    # tek örnek bazında kırpma/ölçek, parlaklık, düşük çözünürlük (gerçek CCTV) ve zaman kayması
    s = torch.empty(b, device=x.device).uniform_(0.75, 1.0)
    th = torch.zeros(b, 2, 3, device=x.device)
    th[:, 0, 0] = th[:, 1, 1] = s
    th[:, :, 2] = (torch.rand(b, 2, device=x.device) * 2 - 1) * (1 - s)[:, None]
    c, t, h, w = x.shape[1:]
    grid = F.affine_grid(th, (b, c * t, h, w), align_corners=False)
    x = F.grid_sample(x.reshape(b, c * t, h, w), grid, align_corners=False, padding_mode="border")
    if torch.rand(1) < 0.35:
        k = int(torch.randint(36, 90, (1,)))
        x = F.interpolate(F.interpolate(x, (k, k), mode="area"), (h, w), mode="bilinear")
    x = x.reshape(b, c, t, h, w)
    x = x * torch.empty(b, 1, 1, 1, 1, device=x.device).uniform_(0.7, 1.3) + torch.empty(b, 1, 1, 1, 1, device=x.device).uniform_(-20, 20)
    if torch.rand(1) < 0.3:
        x = x.mean(1, keepdim=True).expand_as(x)
    if torch.rand(1) < 0.5:
        a = int(torch.randint(0, 4, (1,))); e = int(torch.randint(12, 17, (1,)))
        x = x[:, :, torch.linspace(a, e - 1, t).round().long()]
    return norm(x.clamp(0, 255))


@torch.no_grad()
def predict(m, X):
    m.eval(); o = []
    for i in range(0, len(X), 64):
        x = norm(X[i:i + 64].cuda())
        with torch.autocast("cuda"):
            o.append(((m(x).float().softmax(1) + m(x.flip(-1)).float().softmax(1)) / 2)[:, 2].cpu())
    return torch.cat(o).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args(); torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed)
    tr, te = items()
    vr = np.random.RandomState(7)  # doğrulama bölmesi tohumdan bağımsız
    ug = sorted({t[2] for t in tr if t[3].startswith("ucf")})
    sh = [g for g in ug if g.startswith("Shop")]; no = [g for g in ug if not g.startswith("Shop")]
    val_g = set(vr.permutation(sh)[: max(6, len(sh) // 4)]) | set(vr.permutation(no)[: len(no) // 6])
    va = [t for t in tr if t[2] in val_g and t[3].startswith("ucf")]; tr = [t for t in tr if t[2] not in val_g]
    print("egitim", len(tr), "poz", sum(t[1] == 2 for t in tr), "| dogrulama", len(va), "poz", sum(t[1] == 2 for t in va), "| test", len(te), flush=True)
    X, Xv = load(tr), load(va); y = torch.tensor([t[1] for t in tr]); yv = np.array([t[1] == 2 for t in va])
    # sınıf dengesi + gerçek CCTV (ucf/dcsass) pozitiflerine ek ağırlık
    real = np.array([t[3].startswith(("ucf", "dcsass")) for t in tr]); w = np.zeros(len(tr))
    for c, share in ((0, 0.50), (1, 0.08), (2, 0.42)):
        for r, rs in ((True, 0.65), (False, 0.35)):
            k = (y.numpy() == c) & (real == r)
            if k.any(): w[k] = share * (rs if c != 1 else 1.0) / k.sum()
    w /= w.sum()
    m = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
    m.fc = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(512, 3)); m.cuda()
    for n, q in m.named_parameters():
        if n.startswith(("stem", "layer1")): q.requires_grad = False
    hd = [q for n, q in m.named_parameters() if n.startswith("fc")]; bb = [q for n, q in m.named_parameters() if q.requires_grad and not n.startswith("fc")]
    B, steps = 32, 110
    opt = torch.optim.AdamW([{"params": bb, "lr": a.lr}, {"params": hd, "lr": a.lr * 10}], weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, a.lr * 10], total_steps=a.epochs * steps, pct_start=0.15)
    ema = torch.optim.swa_utils.AveragedModel(m, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.995), use_buffers=True)
    sc = torch.amp.GradScaler(); best = 0.0
    for ep in range(1, a.epochs + 1):
        m.train(); t0 = time.time(); L = 0.0
        for mod in (m.stem, m.layer1): mod.eval()
        for idx in rng.choice(len(tr), (steps, B), p=w):
            xb = augment(X[idx].cuda(non_blocking=True)); yb = y[idx].cuda()
            with torch.autocast("cuda"):
                loss = F.cross_entropy(m(xb), yb, label_smoothing=0.1)
            opt.zero_grad(); sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            sc.step(opt); sc.update(); sch.step(); ema.update_parameters(m); L += loss.item()
        av = auc(yv, predict(ema.module, Xv))
        if av > best:
            best = av; torch.save({k: v.half() if v.is_floating_point() else v for k, v in ema.module.state_dict().items()}, N / f"checkpoints/vid2/{a.name}.pt")
        print(f"ep {ep} kayip {L/steps:.3f} dogrulama AUC {av:.3f} en iyi {best:.3f} {time.time()-t0:.0f}sn", flush=True)


if __name__ == "__main__":
    main()
