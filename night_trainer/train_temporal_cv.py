#!/usr/bin/env python3
"""R(2+1)D kişi-tüpü modeli: ayar seçimi için video bazında 4 katlı çapraz doğrulama.

train_temporal_v3.py tek bölmede (25 hırsızlık tüpü) seçim yapıyor ve 3-4. turdan sonra ezberliyordu. Burada her
gerçek CCTV videosu (UCF train + DCSASS) tam bir kez doğrulamaya girer; aynı videonun tüm kaynaklardaki tüpleri aynı kattadır.
UCF test ve DCSASS holdout videoları hiç kullanılmaz. Kaldığı yerden devam eder (biten kat atlanır).
Kullanım: python train_temporal_cv.py [--arms mixup_eski,mixup_zenodo] | --report
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from train_temporal_v3 import augment, auc, items, load, predict

OUT = Path(__file__).resolve().parent / "checkpoints" / "cv"
FOLDS = 4
CONFIGS = {
    "base": dict(lr=1e-4, freeze=("stem", "layer1"), mixup=0.0),
    "lowlr": dict(lr=3e-5, freeze=("stem", "layer1"), mixup=0.0),
    "frozen": dict(lr=1e-4, freeze=("stem", "layer1", "layer2", "layer3"), mixup=0.0),
    "mixup": dict(lr=1e-4, freeze=("stem", "layer1"), mixup=0.3),
}


DATA = {"eski": (), "zenodo": ("zenodo",), "hepsi": ("zenodo", "mall"), "ra": ("ra_",), "ra_zenodo": ("ra_", "zenodo")}  # sonradan gelen setlerden hangileri eğitime girer
NEW = ("zenodo", "mall", "ra_")
# koşu adı -> (ayar, veri)
ARMS = {"mixup_eski": ("mixup", "eski"), "mixup_zenodo": ("mixup", "zenodo"), "mixup_hepsi": ("mixup", "hepsi"), "lowlr_zenodo": ("lowlr", "zenodo"),
        "mixup_ra": ("mixup", "ra"), "mixup_ra_zenodo": ("mixup", "ra_zenodo"), "mixup_ra10": ("mixup", "ra")}
RA_SHARE = {"mixup_ra10": 0.1}  # RetailAction'ın normal ve geri koyma örneklerindeki payı; yazmayan koşularda 0.4


def is_real(t):
    """Gerçek güvenlik kamerası: seçim ölçütü olan doğrulama videoları."""
    return t[3].startswith(("ucf", "dcsass"))


def scored(t):
    return is_real(t) or t[3].startswith("zenodo")


def allowed(t, data):
    return not t[3].startswith(NEW) or t[3].startswith(DATA[data])


def fold_of(tr):
    """Gerçek CCTV videolarını katlara dağıtır; hırsızlık içerenler ve içermeyenler ayrı ayrı dengelenir."""
    rng, out = np.random.RandomState(11), {}
    for kind in (is_real, lambda t: t[3].startswith("zenodo")):  # gerçek CCTV'nin katları yeni veriden etkilenmez
        pos = {t[2] for t in tr if kind(t) and t[1] == 2}
        for groups in (sorted(pos), sorted({t[2] for t in tr if kind(t)} - pos)):
            for i, g in enumerate(rng.permutation(groups)):
                out[g] = i % FOLDS
    return out


def sample_weights(tr, y, ra_share=0.4):
    """RetailAction yalnız normal müşteri: normal payının `ra_share` kadarı, yoksa "tavan kamerası = normal" ezberlenir."""
    real, w = np.array([is_real(t) or t[3] == "mall_cctv_norm" for t in tr]), np.zeros(len(tr))
    for c, share in ((0, 0.50), (1, 0.08), (2, 0.42)):
        for r, rs in ((True, 0.65), (False, 0.35)):
            k = (y == c) & (real == r)
            if k.any():
                w[k] = share * (rs if c != 1 else 1.0) / k.sum()
        ra = (y == c) & np.array([t[3].startswith("ra_") for t in tr])
        rest = (y == c) & ~ra
        if ra.any() and rest.any():
            w[ra] = ra_share * share / ra.sum()
            w[rest] *= (1 - ra_share) * share / w[rest].sum()
    return w / w.sum()


def train(X, y, w, cfg, epochs, steps, seed=0, after_epoch=None, stop=0, rows=None):
    """`rows`: eğitime giren satırlar; X kopyalanmaz (y ve w yalnızca bu satırlar içindir)."""
    rows = np.arange(len(y)) if rows is None else rows
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    m = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
    m.fc = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(512, 3))
    m.cuda()
    for n, q in m.named_parameters():
        q.requires_grad = not n.startswith(cfg["freeze"])
    head = list(m.fc.parameters())
    body = [q for n, q in m.named_parameters() if q.requires_grad and not n.startswith("fc")]
    opt = torch.optim.AdamW([{"params": body, "lr": cfg["lr"]}, {"params": head, "lr": 1e-3}], weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [cfg["lr"], 1e-3], total_steps=epochs * steps, pct_start=0.15)
    ema = torch.optim.swa_utils.AveragedModel(m, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.99), use_buffers=True)
    sc = torch.amp.GradScaler()
    for ep in range(1, (stop or epochs) + 1):
        m.train()
        for name in cfg["freeze"]:
            getattr(m, name).eval()
        t0, total = time.time(), 0.0
        for idx in rng.choice(len(y), (steps, 32), p=w):
            xb, yb = augment(X[rows[idx]].cuda(non_blocking=True)), F.one_hot(torch.from_numpy(y[idx]).cuda(), 3).float()
            if cfg["mixup"]:
                lam, perm = float(rng.beta(cfg["mixup"], cfg["mixup"])), torch.randperm(len(yb), device="cuda")
                xb, yb = lam * xb + (1 - lam) * xb[perm], lam * yb + (1 - lam) * yb[perm]
            with torch.autocast("cuda"):
                loss = F.cross_entropy(m(xb), yb, label_smoothing=0.1)
            opt.zero_grad()
            sc.scale(loss).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            sc.step(opt)
            sc.update()
            sch.step()
            ema.update_parameters(m)
            total += loss.item()
        if after_epoch:
            after_epoch(ep, ema.module, total / steps, time.time() - t0)
    return ema.module


def report():
    for arm in ARMS:
        parts = [np.load(f) for f in sorted(OUT.glob(f"{arm}_f*.npz"))]
        if not parts:
            continue
        y, s = np.concatenate([p["y"] for p in parts]), np.concatenate([p["s"] for p in parts], 1)
        src = np.concatenate([p["src"] for p in parts])
        print(f"{arm}: {len(parts)}/{FOLDS} kat")
        for label, k in (("gercek CCTV", ~np.char.startswith(src, "zenodo")), ("zenodo", np.char.startswith(src, "zenodo"))):
            for e, se in enumerate(s, 1):
                yk, sk = y[k], se[k]
                thr = np.quantile(sk[~yk], 0.95)
                print(f"  {label:11s} tur {e}: AUC {auc(yk, sk):.3f} | %5 yanlis alarmda yakalama {(sk[yk] > thr).mean():.2f} (esik {thr:.2f}) | {int(yk.sum())}/{int((~yk).sum())}")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--epochs", type=int, default=5, help="öğrenme hızı takvimi")
    ap.add_argument("--stop", type=int, default=3, help="takvimin kaçıncı turunda durulacağı (sonrası ezber)")
    ap.add_argument("--steps", type=int, default=110)
    ap.add_argument("--smoke", action="store_true", help="kisa uctan uca deneme, ayri klasore yazar")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        OUT = OUT / "deneme"
    if a.report:
        return report()
    OUT.mkdir(parents=True, exist_ok=True)
    tr, _ = items()
    folds, X, y = fold_of(tr), load(tr), np.array([t[1] for t in tr])
    for k in range(FOLDS):  # kat kat ilerler: yarıda kesilirse koşular yine karşılaştırılabilir
        held = np.array([folds.get(t[2]) == k for t in tr])
        va = np.flatnonzero(held & np.array([scored(t) for t in tr]))
        for arm in a.arms.split(","):
            file = OUT / f"{arm}_f{k}.npz"
            if file.exists():
                continue
            cfg, data = ARMS[arm]
            fit = np.flatnonzero(~held & np.array([allowed(t, data) for t in tr]))
            assert not {tr[i][2] for i in va} & {tr[i][2] for i in fit}
            Xv, yv, scores = X[va], y[va] == 2, []
            real = np.array([is_real(tr[i]) for i in va])

            def after(ep, model, loss, sec, arm=arm, k=k, n=len(fit), Xv=Xv, yv=yv, scores=scores, real=real):
                torch.cuda.empty_cache()  # eğitimin ayırdığı parçalı bellek 8 GB kartta ölçüme yer bırakmıyor
                scores.append(predict(model, Xv))
                torch.cuda.empty_cache()
                print(f"{arm} kat {k} ({n} ornek) tur {ep} kayip {loss:.3f} AUC gercek {auc(yv[real], scores[-1][real]):.3f} zenodo {auc(yv[~real], scores[-1][~real]):.3f} {sec:.0f}sn", flush=True)

            train(X, y[fit], sample_weights([tr[i] for i in fit], y[fit], RA_SHARE.get(arm, 0.4)), CONFIGS[cfg], a.epochs, a.steps, after_epoch=after, stop=a.stop, rows=fit)
            np.savez(file, y=yv, s=np.stack(scores), src=np.array([tr[i][3] for i in va]), names=np.array([tr[i][0].name for i in va]))
    report()


if __name__ == "__main__":
    main()
