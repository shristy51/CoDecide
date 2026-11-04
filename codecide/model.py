"""CoDecideNet: the compressed-domain student.

Per temporal bin the encoder sees [mv_x, mv_y, log1p(nzc), mb_type/2] plus a
surprise prior (motion magnitude x residual). The presence head predicts where
content changed. The novelty head measures how far each cell's feature has
drifted from (a) an EMA of the GOP so far and (b) a ConvGRU memory, both started
from the first bin, so the drift is zero at the start of the GOP, rises when a
new object enters and falls back as the references absorb it.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGRUCell(nn.Module):
    def __init__(self, in_ch: int, hid_ch: int, k: int = 3):
        super().__init__()
        p = k // 2
        self.hid_ch = hid_ch
        self.conv_zr = nn.Conv2d(in_ch + hid_ch, 2 * hid_ch, k, padding=p)
        self.conv_h = nn.Conv2d(in_ch + hid_ch, hid_ch, k, padding=p)

    def forward(self, x, h):
        if h is None:
            h = x.new_zeros(x.size(0), self.hid_ch, x.size(2), x.size(3))
        zr = torch.sigmoid(self.conv_zr(torch.cat([x, h], 1)))
        z, r = zr.chunk(2, 1)
        n = torch.tanh(self.conv_h(torch.cat([x, r * h], 1)))
        return (1 - z) * n + z * h


def surprise_prior(xt):
    """xt (B,4,H,W) [mv_x, mv_y, log1p(nzc), mb_type/2] -> (B,1,H,W) prior."""
    mv_mag = torch.sqrt(xt[:, 0] ** 2 + xt[:, 1] ** 2 + 1e-6)
    motion_gate = torch.tanh(mv_mag)
    resid = xt[:, 2]
    resid_n = resid / (resid.amax(dim=(1, 2), keepdim=True) + 1e-6)
    coded = xt[:, 3].clamp(0, 1)
    p = motion_gate * resid_n * (0.5 + 0.5 * coded)
    return p.clamp(0, 1).unsqueeze(1)


class CoDecideNet(nn.Module):
    """Warm-start EMA + GRU divergence novelty model.

    forward(x): x is (B, T, C=4, H, W) -> (pres, nov)
      pres : (B, T, H, W) presence logits
      nov  : (B, T, H, W) transient-onset novelty logits
    """

    def __init__(self, in_ch: int = 4, hid: int = 48, mem: int = 32,
                 detach: bool = True, ema_decay: float = 0.75):
        super().__init__()
        self.hid = hid
        self.mem = mem
        self.detach = detach
        self.ema_decay = ema_decay

        enc_in = in_ch + 1                     # + surprise prior
        self.enc = nn.Sequential(
            nn.Conv2d(enc_in, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
            nn.Conv2d(32, hid, 3, padding=1), nn.GroupNorm(8, hid), nn.ReLU(inplace=True),
        )
        self.pres_head = nn.Sequential(
            nn.Conv2d(hid, hid, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(hid, 1, 1),
        )
        self.nov_adapter = nn.Sequential(
            nn.Conv2d(hid, mem, 3, padding=1), nn.GroupNorm(8, mem), nn.ReLU(inplace=True),
        )
        self.gru = ConvGRUCell(mem, mem)
        # nov head sees [d_ema, relu(d_ema), d_h, relu(d_h)] -> mem * 2 * 2 channels
        self.nov_head = nn.Sequential(
            nn.Conv2d(mem * 4, mem, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(mem, 1, 1),
        )

    def forward(self, x):                      # x: (B,T,C,H,W)
        B, Tt, C, H, W = x.shape
        h = None
        ema = None
        pres_out, nov_out = [], []
        for t in range(Tt):
            xt = x[:, t]
            xin = torch.cat([xt, surprise_prior(xt)], 1)
            f = self.enc(xin)
            pres_out.append(self.pres_head(f))
            fa = self.nov_adapter(f.detach() if self.detach else f)
            if h is None:                      # warm start: seed states from I-frame feature
                h = fa.detach()
            if ema is None:
                ema = fa.detach()
            d_ema = fa - ema
            d_h = fa - h
            feats = [d_ema, F.relu(d_ema), d_h, F.relu(d_h)]
            nov_out.append(self.nov_head(torch.cat(feats, 1)))
            h = self.gru(fa, h)
            ema = self.ema_decay * ema + (1 - self.ema_decay) * fa.detach()
        pres = torch.stack(pres_out, 1).squeeze(2)
        nov = torch.stack(nov_out, 1).squeeze(2)
        return pres, nov


if __name__ == "__main__":
    m = CoDecideNet()
    n = sum(p.numel() for p in m.parameters())
    pres, nov = m(torch.randn(2, 32, 4, 24, 24))
    print(f"CoDecideNet: params {n/1e3:.1f}k  pres {tuple(pres.shape)} nov {tuple(nov.shape)}")
