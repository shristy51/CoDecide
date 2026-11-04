"""Leave-one-dataset-out training of the CoDecide student.

Trains on every dataset in the cache except --holdout and reports the novelty
metrics on the held-out dataset after each epoch. Writes two checkpoints:
    <out>/codecide_<holdout>_heldout.pt       epoch with the best held-out onset AUC
    <out>/codecide_<holdout>_heldout_last.pt  last epoch
With --holdout none it trains on everything and writes <out>/codecide.pt (last epoch).

    python scripts/train.py --cache data/train_cache.pt --holdout virat --out checkpoints/

Per-epoch log, measured on the held-out GOPs against the teacher's onset target:
  WHEN-auc   AUC of the novelty score for onset vs non-onset cells where content is present
  latch      fraction of present, non-onset cells scored > 0.5 (the head staying on)
  onset-AP   average precision of the onset cells
  WHERE-auc  AUC of each cell's GOP-max novelty for "this cell has an onset"
  |dt|       median bins between the GOP's novelty peak and the first onset
  gate       GOPs decoded correctly at a threshold that keeps every novel training GOP
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from codecide.augment import GenericPasteDataset, build_novelty_bank  # noqa: E402
from codecide.config import TrainConfig                               # noqa: E402
from codecide.labels import make_onset                                # noqa: E402
from codecide.model import CoDecideNet                                # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
#  held-out metrics                                                           #
# --------------------------------------------------------------------------- #
def auc_fast(scores, labels):
    labels = labels.astype(bool)
    npos = int(labels.sum()); nneg = labels.size - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(scores.size, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1)
    return float((ranks[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def _ap(scores, labels):
    labels = labels.astype(bool)
    if labels.sum() == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    lb = labels[order]
    tp = np.cumsum(lb)
    prec = tp / np.arange(1, lb.size + 1)
    rec = tp / lb.sum()
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def smoothmax(logits, tau):
    z = logits.reshape(logits.size(0), -1)
    return (torch.logsumexp(tau * z, dim=1) - math.log(z.size(1))) / tau


@torch.no_grad()
def predict(model, X, batch):
    nov = []
    for i in range(0, X.shape[0], batch):
        _, n = model(X[i:i + batch].float().to(DEVICE))
        nov.append(torch.sigmoid(n).cpu())
    return torch.cat(nov).numpy()


@torch.no_grad()
def evaluate(model, X, Y, S, cfg, gate_thr=None):
    """Onset AUC among present cells (WHEN), latch rate, onset AP, tile AUC (WHERE),
    peak timing error and the GOP-level decode gate."""
    model.eval()
    lc = cfg.label
    onset, present = make_onset(Y.float(), S.float(), lc.floor, lc.close_r, lc.onset_w)
    onset = onset.numpy().astype(bool)
    present = present.numpy().astype(bool)
    nov = predict(model, X, cfg.batch)
    T = X.shape[1]

    pm = present & (np.arange(T)[None, :, None, None] > 0)
    sc = nov[pm]; lb = onset[pm]
    when_auc = auc_fast(sc, lb)
    latch = float((sc[~lb] > 0.5).mean()) if (~lb).any() else float("nan")

    tmask = (np.arange(T)[None, :, None, None] > 0) & np.ones_like(onset, bool)
    when_ap = _ap(nov[tmask], onset[tmask])

    where_auc = auc_fast(nov.max(1).reshape(-1), onset.any(1).reshape(-1))

    offs = []
    gmax = nov.reshape(nov.shape[0], T, -1).max(-1)
    for g in range(nov.shape[0]):
        oe = onset[g].any(-1).any(-1)
        if oe.any():
            offs.append(int(np.argmax(gmax[g])) - int(np.argmax(oe)))
    timing = float(np.median(np.abs(offs))) if offs else float("nan")

    glab = onset.any(-1).any(-1).any(-1)
    peaks = gmax.max(1)
    gate = {}
    if gate_thr is not None:
        dec = peaks >= gate_thr
        gate = {"correct": int((dec == glab).sum()), "n": len(glab),
                "miss": int((~dec & glab).sum()), "wasted": int((dec & ~glab).sum())}
    return {"when_auc": when_auc, "latch": latch, "when_ap": when_ap,
            "where_auc": where_auc, "timing": timing, "peaks": peaks,
            "glab": glab, "gate": gate}


def freeze_gate_thr(peaks, glab, recall=1.0):
    ng = np.sort(peaks[glab])
    if ng.size == 0:
        return 0.5
    k = min(int(np.floor((1 - recall) * ng.size)), ng.size - 1)
    return float(ng[k])


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/train_cache.pt")
    ap.add_argument("--holdout", required=True, help="dataset name in the cache to hold out, or none")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--name", default=None, help="checkpoint stem (default codecide_<holdout>_heldout)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    cfg = TrainConfig()
    if a.epochs is not None:
        cfg.epochs = a.epochs
    if a.seed is not None:
        cfg.seed = a.seed
    os.makedirs(a.out, exist_ok=True)
    holdout = None if a.holdout.lower() == "none" else a.holdout
    stem = os.path.join(a.out, a.name or (f"codecide_{holdout}_heldout" if holdout else "codecide"))

    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)

    d = torch.load(a.cache, weights_only=False)
    X, Y, S = d["X"], d["Y"], d["S"]
    floor = float(d["new_floor"])
    cfg.label.floor = floor
    ds = np.array([str(s) for s in d["datasets"]])
    if holdout is not None and holdout not in set(ds):
        raise SystemExit(f"--holdout {holdout} not in the cache datasets {sorted(set(ds.tolist()))}")
    is_te = ds == holdout
    tr = np.where(~is_te)[0]; te = np.where(is_te)[0]
    Xtr, Ytr, Str = X[tr], Y[tr], S[tr]
    Xte, Yte, Ste = X[te], Y[te], S[te]

    mc, lc = cfg.model, cfg.label

    on_tr, _ = make_onset(Ytr.float(), Str.float(), floor, lc.close_r, lc.onset_w)
    onfrac = float(on_tr.mean().clamp(min=1e-6))
    presfrac = float((Str.float() > 0).float().mean().clamp(min=1e-6))
    nov_pw = torch.tensor(min((1 - onfrac) / onfrac, cfg.nov_pw_cap), device=DEVICE)
    pres_pw = torch.tensor(min((1 - presfrac) / presfrac, cfg.pres_pw_cap), device=DEVICE)

    print(f"device={DEVICE}  holdout={a.holdout}  seed={cfg.seed}  model={mc}")
    print(f"train {len(tr)} GOPs | holdout {len(te)} GOPs | onset-frac {onfrac:.4f} "
          f"nov_pw {float(nov_pw):.1f} hardneg {cfg.hard_neg_w} sparse {cfg.sparse_w}")

    model = CoDecideNet(in_ch=mc.in_ch, hid=mc.hid, mem=mc.mem,
                        ema_decay=mc.ema_decay, detach=mc.detach).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)

    bank = build_novelty_bank(Xtr, Ytr, Str, floor)
    dset = GenericPasteDataset(Xtr, Ytr, Str, bank, floor, cfg.aug, seed=cfg.seed)
    dl = DataLoader(dset, batch_size=cfg.batch, shuffle=True, drop_last=True)

    def pres_loss(logits, target):
        return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pres_pw)

    def nov_loss(logits, onset, present):
        w = torch.ones_like(onset)
        hard = (present > 0) & (onset < 0.5)
        w = torch.where(hard, w.new_tensor(cfg.hard_neg_w), w)
        w[:, 0] = 0.0
        bce = F.binary_cross_entropy_with_logits(
            logits, onset, weight=w, pos_weight=nov_pw, reduction="sum")
        return bce / (w > 0).sum().clamp(min=1)

    def sparsity(logits, onset, present):
        p = torch.sigmoid(logits)
        latch = (present > 0) & (onset < 0.5)
        latch[:, 0] = False
        return (p * latch).sum() / latch.sum().clamp(min=1)

    def save(path, ep, gate_thr):
        torch.save({"model": model.state_dict(), "floor": floor, "gate_thr": gate_thr,
                    "holdout": a.holdout, "config": cfg.as_dict(), "epoch": ep}, path)

    best_key = (-1.0, 1.0); best_ep = -1
    for ep in range(1, cfg.epochs + 1):
        model.train(); tot = 0.0
        for xb, yb, sb in dl:
            xb = xb.float().to(DEVICE)
            onset, present = make_onset(yb.float(), sb.float(), floor, lc.close_r, lc.onset_w)
            onset = onset.to(DEVICE); present = present.to(DEVICE)
            sbin = (sb.float() > 0).float().to(DEVICE)
            glab = onset.amax(dim=(1, 2, 3))
            opt.zero_grad()
            pres, nov = model(xb)
            decode_loss = F.binary_cross_entropy_with_logits(smoothmax(nov, cfg.tau), glab)
            loss = (pres_loss(pres, sbin)
                    + nov_loss(nov, onset, present)
                    + cfg.sparse_w * sparsity(nov, onset, present)
                    + cfg.decode_w * decode_loss)
            loss.backward(); opt.step()
            tot += loss.item() * xb.size(0)
        sched.step()

        etr = evaluate(model, Xtr, Ytr, Str, cfg)
        gate_thr = freeze_gate_thr(etr["peaks"], etr["glab"])
        if holdout is None:
            print(f"ep {ep:2d} | loss {tot/len(dset):.4f} | train WHEN-auc {etr['when_auc']:.3f} "
                  f"latch {etr['latch']:.2f}", flush=True)
            continue
        ete = evaluate(model, Xte, Yte, Ste, cfg, gate_thr=gate_thr)
        key = (ete["when_auc"], -ete["latch"]); flag = ""
        if key > best_key:
            best_key = key; best_ep = ep
            save(stem + ".pt", ep, gate_thr)
            flag = "  <- best"
        g = ete["gate"]
        print(f"ep {ep:2d} | loss {tot/len(dset):.4f} | WHEN-auc {ete['when_auc']:.3f} "
              f"latch {ete['latch']:.2f} onset-AP {ete['when_ap']:.3f} "
              f"WHERE-auc {ete['where_auc']:.3f} |dt| {ete['timing']:.0f} | "
              f"gate {g.get('correct','-')}/{g.get('n','-')} miss {g.get('miss','-')} "
              f"wast {g.get('wasted','-')}{flag}", flush=True)

    if holdout is None:
        save(stem + ".pt", cfg.epochs, gate_thr)
        print(f"\nsaved last epoch -> {stem}.pt")
        return
    save(stem + "_last.pt", cfg.epochs, gate_thr)
    print(f"\nBEST ep{best_ep} [{a.holdout}] WHEN-auc {best_key[0]:.3f} latch {-best_key[1]:.2f} "
          f"-> {stem}.pt | last ep{cfg.epochs} -> {stem}_last.pt")


if __name__ == "__main__":
    main()
