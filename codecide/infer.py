"""Student inference: which frames of a GOP to decode, and which macroblocks.

For each GOP the student scores T = 32 temporal bins. A bin whose spatial-max
novelty is >= theta is novel and its middle frame is decoded and detected. The
decoder reconstructs the GOP up to the last novel frame (f_stop; the I-frame only
if no bin fires), and within that chain only the macroblocks of the presence
mask (presence >= 0.5 in any bin) plus every intra macroblock.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import ModelConfig
from .features import T, pool_gop
from .model import CoDecideNet

PRESENCE_THR = 0.5


def load_model(path, cfg: ModelConfig | None = None, device=None):
    cfg = cfg or ModelConfig()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = CoDecideNet(in_ch=cfg.in_ch, hid=cfg.hid, mem=cfg.mem, ema_decay=cfg.ema_decay,
                    detach=cfg.detach)
    ck = torch.load(path, map_location=device, weights_only=False)
    m.load_state_dict(ck["model"] if "model" in ck else ck)
    return m.to(device).eval()


@dataclass
class GopScores:
    keyframe: int
    bin_frames: np.ndarray      # (T,) middle frame of each bin
    novelty: np.ndarray         # (T,) spatial-max novelty per bin (bin 0 forced to 0)
    presence: np.ndarray        # (24, 24) max presence over the GOP
    novelty_maps: np.ndarray    # (T, 24, 24) per-bin novelty

    def selected(self, thr):
        """Frames of the novel bins."""
        return sorted(int(self.bin_frames[b]) for b in np.where(self.novelty >= thr)[0])

    def novelty_map(self, frame):
        """(24, 24) novelty of the bin whose middle frame is `frame`."""
        return self.novelty_maps[int(np.where(self.bin_frames == frame)[0][0])]


@torch.no_grad()
def score_gop(model, x, keyframe):
    """x[F, 4, mb_h, mb_w] (features.gop_features) -> GopScores."""
    Xb, _, _ = pool_gop(x)
    dev = next(model.parameters()).device
    pres, nov = model(torch.from_numpy(Xb[None].astype(np.float32)).to(dev))
    maps = torch.sigmoid(nov)[0].cpu().numpy()
    nov = maps.reshape(T, -1).max(1)
    nov[0] = 0.0                                   # the first bin is never novel
    pres = torch.sigmoid(pres)[0].max(0).values.cpu().numpy()
    bins = np.array_split(np.arange(x.shape[0]), T)
    bin_frames = np.array([keyframe + int(b.mean()) for b in bins])
    return GopScores(keyframe, bin_frames, nov, pres, maps)


def decode_decision(scores: GopScores, x, thr):
    """(f_stop, mask[mb_h, mb_w] uint8) for selective decoding of this GOP."""
    sel = scores.selected(thr)
    f_stop = max(sel) - scores.keyframe if sel else 0
    mb_h, mb_w = x.shape[2], x.shape[3]
    ri = (np.arange(mb_h) * 24 // mb_h).clip(0, 23)
    ci = (np.arange(mb_w) * 24 // mb_w).clip(0, 23)
    mask = (scores.presence >= PRESENCE_THR)[np.ix_(ri, ci)]
    for off in range(1, min(f_stop, x.shape[0]) + 1):     # intra MBs along the chain
        mask |= np.rint(x[off - 1, 3].astype(np.float32) * 2) == 1
    return f_stop, mask.astype(np.uint8)
