"""Novelty paste augmentation (applied at data-loading time).

Real novelty is extremely rare, so we synthesise "quiet-then-active = novel" vs
"active-all-along = not novel" contrasts WITHOUT touching the cached data:

  build_novelty_bank()  -- extract every real novelty event from the TRAINING
      GOPs as a small spatio-temporal patch (mv/residual/mask + newness/presence
      targets over the full T-step trajectory), preserving onset timing.

  GenericPasteDataset   -- for each host GOP, clone it and either relocate its
      own event to a quiet spot (novelty host) or paste bank events, transformed
      by generic_transform() over the full plausible novelty manifold (direction,
      magnitude, coherence, size, duration), at prior-sampled top/side-biased
      quiet footprints (empty host).  Real cached tensors are never modified.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .config import AugConfig

# event-extraction limits
MIN_AREA = 1
MAX_AREA = 40
PAD = 1
N_LOC_TRIES = 16


# --------------------------------------------------------------------------- #
#  event bank                                                                 #
# --------------------------------------------------------------------------- #
def build_novelty_bank(X, Y, S, floor, verbose=True):
    """Extract real novelty events as (T,4,h,w) input + (T,h,w) targets.

    X:(N,T,4,H,W)  Y:(N,T,H,W) newness  S:(N,T,H,W) presence.  All read-only.
    """
    Xn, Yn, Sn = X.float(), Y.float(), S.float()
    N, T, C, H, W = Xn.shape
    bank = []
    for n in range(N):
        any_pos = (Yn[n] >= floor).any(0).numpy().astype(np.uint8)
        if any_pos.sum() == 0:
            continue
        ncc, lab = cv2.connectedComponents(any_pos, connectivity=8)
        for c in range(1, ncc):
            ys, xs = np.where(lab == c)
            area = len(ys)
            if area < MIN_AREA or area > MAX_AREA:
                continue
            y0 = max(0, ys.min() - PAD); y1 = min(H, ys.max() + 1 + PAD)
            x0 = max(0, xs.min() - PAD); x1 = min(W, xs.max() + 1 + PAD)
            xp = Xn[n, :, :, y0:y1, x0:x1].clone()
            tp = Yn[n, :, y0:y1, x0:x1].clone()
            sp = Sn[n, :, y0:y1, x0:x1].clone()
            bank.append(dict(dx=xp[:, 0], dy=xp[:, 1], res=xp[:, 2], msk=xp[:, 3],
                             tgt=tp, pres=sp))
    if verbose:
        areas = [e["tgt"].shape[-1] * e["tgt"].shape[-2] for e in bank]
        print(f"novelty bank: {len(bank)} events "
              f"(box cells min/med/max = "
              f"{min(areas)}/{int(np.median(areas))}/{max(areas)})")
    return bank


# --------------------------------------------------------------------------- #
#  generic transform (fills the plausible novelty manifold)                   #
# --------------------------------------------------------------------------- #
def _rotate_field(dx, dy, theta):
    ct, st = np.cos(theta), np.sin(theta)
    return dx * ct - dy * st, dx * st + dy * ct


def _resize(a, h, w, mode):
    squeeze = a.dim() == 3
    if squeeze:
        a = a.unsqueeze(1)
    if mode == "maxlabel":
        if h <= a.shape[-2] and w <= a.shape[-1]:
            a = F.adaptive_max_pool2d(a, (h, w))
        else:
            a = F.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)
    else:
        a = F.interpolate(a, size=(h, w), mode=mode,
                          align_corners=False if mode == "bilinear" else None)
    return a.squeeze(1) if squeeze else a


def generic_transform(ev, rng, cfg: AugConfig, floor=0.4):
    """Return jittered (dx,dy,res,msk,tgt,pres) spanning the novelty manifold."""
    dx, dy = ev["dx"].clone().float(), ev["dy"].clone().float()
    res, msk = ev["res"].clone().float(), ev["msk"].clone().float()
    tgt, pres = ev["tgt"].clone().float(), ev["pres"].clone().float()

    # orientation flips (sign-correct)
    if rng.random() < 0.5:
        dx = torch.flip(dx, [-1]) * -1; dy = torch.flip(dy, [-1])
        res = torch.flip(res, [-1]); msk = torch.flip(msk, [-1])
        tgt = torch.flip(tgt, [-1]); pres = torch.flip(pres, [-1])
    if rng.random() < 0.5:
        dy = torch.flip(dy, [-2]) * -1; dx = torch.flip(dx, [-2])
        res = torch.flip(res, [-2]); msk = torch.flip(msk, [-2])
        tgt = torch.flip(tgt, [-2]); pres = torch.flip(pres, [-2])

    # optional 90-deg spatial rotation
    if rng.random() < cfg.p_spatial_rot90:
        k = int(rng.integers(1, 4))
        dx, dy, res, msk, tgt, pres = (torch.rot90(a, k, dims=(-2, -1))
                                       for a in (dx, dy, res, msk, tgt, pres))
        dx, dy = _rotate_field(dx, dy, k * np.pi / 2)

    # direction: full-circle rotation
    if cfg.rotate_full:
        theta = float(rng.uniform(0, 2 * np.pi))
        dx, dy = _rotate_field(dx, dy, theta)

    # coherence: per-cell angular jitter
    j = float(rng.uniform(*cfg.coh_jitter))
    if j > 1e-3:
        noise = torch.from_numpy(rng.normal(0, j, size=dx.shape).astype(np.float32))
        cn, sn = torch.cos(noise), torch.sin(noise)
        dx, dy = dx * cn - dy * sn, dx * sn + dy * cn

    # magnitude: log-uniform motion scale + independent residual scale
    s = float(np.exp(rng.uniform(np.log(cfg.mv_scale[0]), np.log(cfg.mv_scale[1]))))
    dx *= s; dy *= s
    mag = torch.sqrt(dx * dx + dy * dy)
    over = mag > cfg.mv_cap
    if over.any():
        scale = torch.where(over, cfg.mv_cap / (mag + 1e-6), torch.ones_like(mag))
        dx *= scale; dy *= scale
    res *= float(rng.uniform(*cfg.res_scale))

    # size: spatial resize
    T, h, w = tgt.shape
    fs = float(rng.uniform(*cfg.size_scale))
    nh = max(2, int(round(h * fs))); nw = max(2, int(round(w * fs)))
    if (nh, nw) != (h, w):
        dx = _resize(dx, nh, nw, "bilinear"); dy = _resize(dy, nh, nw, "bilinear")
        res = _resize(res, nh, nw, "bilinear"); msk = _resize(msk, nh, nw, "nearest")
        tgt = _resize(tgt, nh, nw, "maxlabel"); pres = _resize(pres, nh, nw, "maxlabel")

    # duration: temporal stretch (resample along T, keep length T)
    ds = float(rng.uniform(*cfg.dur_scale))
    if abs(ds - 1.0) > 1e-2:
        def _tstretch(a):
            aa = a.reshape(a.shape[0], -1).transpose(0, 1).unsqueeze(0)
            L = a.shape[0]
            nl = max(1, int(round(L * ds)))
            aa = F.interpolate(aa, size=nl, mode="linear", align_corners=False)
            out = torch.zeros(a.shape[0], a.shape[1], a.shape[2])
            take = min(L, nl)
            aa = aa.squeeze(0).transpose(0, 1).reshape(nl, a.shape[1], a.shape[2])
            out[:take] = aa[:take]
            return out
        dx, dy, res, msk, tgt, pres = map(_tstretch, (dx, dy, res, msk, tgt, pres))

    # onset delay
    r = int(rng.integers(0, cfg.roll_max + 1))
    if r > 0:
        def _delay(a):
            a = torch.roll(a, r, dims=0); a[:r] = 0; return a
        dx, dy, res, msk, tgt, pres = map(_delay, (dx, dy, res, msk, tgt, pres))

    return dx, dy, res, msk, tgt, pres


# --------------------------------------------------------------------------- #
#  placement helpers                                                          #
# --------------------------------------------------------------------------- #
def _quietest_box(emap, rng, H, Wd, h, w, avoid=None):
    """Pick the lowest-energy hxw footprint among random candidates."""
    best = None; best_e = None
    for _ in range(N_LOC_TRIES):
        r0 = int(rng.integers(0, H - h + 1))
        c0 = int(rng.integers(0, Wd - w + 1))
        if avoid is not None:
            ar0, ar1, ac0, ac1 = avoid
            if not (r0 + h <= ar0 or r0 >= ar1 or c0 + w <= ac0 or c0 >= ac1):
                continue
        e = emap[r0:r0 + h, c0:c0 + w].sum().item()
        if best_e is None or e < best_e:
            best_e = e; best = (r0, c0)
    return best


def under_covered_prior(H, W):
    """Placement weight favouring the teacher's dead zones (top + sides)."""
    rows = np.linspace(0, 1, H)[:, None]
    cols = np.linspace(0, 1, W)[None, :]
    top_w = np.exp(-1.2 * rows)
    edge_w = 1.0 + 0.8 * (np.minimum(cols, 1 - cols) < 0.15)
    w = (0.8 + top_w) * edge_w
    return (w / w.sum()).astype(np.float32)


def sample_position(rng, H, W, h, w, emap, prior, tries=24, quiet_w=0.5):
    """Sample a quiet hxw footprint, biased toward the under-covered prior."""
    e_norm = float(emap.max()) + 1e-6
    cands, scores = [], []
    for _ in range(tries):
        r0 = int(rng.integers(0, H - h + 1)); c0 = int(rng.integers(0, W - w + 1))
        cy = (r0 + h / 2) / H * (prior.shape[0] - 1)
        cx = (c0 + w / 2) / W * (prior.shape[1] - 1)
        pos = prior[int(cy), int(cx)] / prior.max()
        quiet = 1.0 - emap[r0:r0 + h, c0:c0 + w].mean().item() / e_norm
        cands.append((r0, c0)); scores.append((1 - quiet_w) * pos + quiet_w * quiet)
    if not cands:
        return None
    p = np.array(scores); p = np.clip(p, 1e-6, None); p = p / p.sum()
    return cands[int(rng.choice(len(cands), p=p))]


def _relocate_own(x, y, yp, rng, floor):
    """Move a novelty host's own event(s) to a silent spot in the SAME GOP."""
    H, Wd = y.shape[-2], y.shape[-1]
    any_pos = (y >= floor).any(0).numpy().astype(np.uint8)
    if any_pos.sum() == 0:
        return
    ncc, lab = cv2.connectedComponents(any_pos, connectivity=8)
    emap = (x[:, 0].abs() + x[:, 1].abs() + x[:, 2]).sum(0)
    for c in range(1, ncc):
        ys, xs = np.where(lab == c)
        area = len(ys)
        if area < MIN_AREA or area > MAX_AREA:
            continue
        y0 = max(0, ys.min() - PAD); y1 = min(H, ys.max() + 1 + PAD)
        x0 = max(0, xs.min() - PAD); x1 = min(Wd, xs.max() + 1 + PAD)
        h, w = y1 - y0, x1 - x0
        loc = _quietest_box(emap, rng, H, Wd, h, w, avoid=(y0, y1, x0, x1))
        if loc is None:
            continue
        r0, c0 = loc
        src_x = x[:, :, y0:y1, x0:x1].clone()
        dst_x = x[:, :, r0:r0 + h, c0:c0 + w].clone()
        x[:, :, r0:r0 + h, c0:c0 + w] = src_x
        x[:, :, y0:y1, x0:x1] = dst_x
        for arr in (y, yp):
            src = arr[:, y0:y1, x0:x1].clone()
            dst = arr[:, r0:r0 + h, c0:c0 + w].clone()
            arr[:, r0:r0 + h, c0:c0 + w] = src
            arr[:, y0:y1, x0:x1] = dst


# --------------------------------------------------------------------------- #
#  dataset                                                                     #
# --------------------------------------------------------------------------- #
class GenericPasteDataset(Dataset):
    """Clones each host GOP and pastes/relocates novelty on the fly.

    novelty host -> relocate its own event(s) to a quiet spot.
    empty host   -> paste 1..max_events generic-transformed bank events at
                    prior-sampled (top/side-biased) quiet footprints.
    Real cached tensors are never modified.
    """

    def __init__(self, X, Y, S, bank, floor, cfg: AugConfig, seed=0):
        self.X, self.Y, self.S = X, Y, S
        self.bank = bank
        self.floor = floor
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.prior = (under_covered_prior(X.shape[-2], X.shape[-1])
                      if cfg.position_prior else None)

    def __len__(self):
        return self.X.shape[0]

    def _paste(self, x, y, yp):
        ev = self.bank[int(self.rng.integers(0, len(self.bank)))]
        dx, dy, res, msk, tgt, pres = generic_transform(ev, self.rng, self.cfg,
                                                         self.floor)
        T, h, w = tgt.shape
        H, Wd = y.shape[-2], y.shape[-1]
        if h > H or w > Wd:
            return
        emap = (x[:, 0].abs() + x[:, 1].abs() + x[:, 2]).sum(0)
        if self.prior is not None:
            loc = sample_position(self.rng, H, Wd, h, w, emap, self.prior)
        else:
            loc = _quietest_box(emap, self.rng, H, Wd, h, w)
        if loc is None:
            return
        r0, c0 = loc
        xr = x[:, :, r0:r0 + h, c0:c0 + w]
        yr = y[:, r0:r0 + h, c0:c0 + w]; ypr = yp[:, r0:r0 + h, c0:c0 + w]
        ev_mag = torch.sqrt(dx * dx + dy * dy)
        host_mag = torch.sqrt(xr[:, 0] ** 2 + xr[:, 1] ** 2)
        take = ev_mag > host_mag
        xr[:, 0] = torch.where(take, dx, xr[:, 0])
        xr[:, 1] = torch.where(take, dy, xr[:, 1])
        xr[:, 2] = torch.maximum(xr[:, 2], res)
        xr[:, 3] = torch.maximum(xr[:, 3], msk)
        y[:, r0:r0 + h, c0:c0 + w] = torch.maximum(yr, tgt)
        yp[:, r0:r0 + h, c0:c0 + w] = torch.maximum(ypr, pres)

    def __getitem__(self, i):
        x = self.X[i].float().clone()
        y = self.Y[i].float().clone()
        yp = self.S[i].float().clone()
        if bool((y >= self.floor).any()):
            if self.rng.random() < self.cfg.relocate_prob:
                _relocate_own(x, y, yp, self.rng, self.floor)
        elif self.bank and self.rng.random() < self.cfg.paste_prob:
            k = int(self.rng.integers(1, self.cfg.max_events + 1))
            for _ in range(k):
                self._paste(x, y, yp)
        return x, y, yp
