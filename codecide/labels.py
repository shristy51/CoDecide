"""Transient onset label derived on the fly from the teacher targets.

onset = rising edge of the (flicker-closed) newness run, widened forward to
ONSET_W bins, with t=0 masked (undetectable under warm start).  This is the
target that makes the novelty head transient: it fires at entry and is trained
to be silent while the object merely persists.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _tmax(a, r):
    """Symmetric max-pool along time T of (B,T,H,W)."""
    B, T, H, W = a.shape
    z = a.permute(0, 2, 3, 1).reshape(B * H * W, 1, T)
    z = F.max_pool1d(z, kernel_size=2 * r + 1, stride=1, padding=r)
    return z.reshape(B, H, W, T).permute(0, 3, 1, 2)


def temporal_close(a, r):
    """Morphological close along time (dilate then erode) to bridge flicker."""
    if r <= 0:
        return a
    return -_tmax(-_tmax(a, r), r)


def make_onset(y, s, floor, close_r: int = 2, onset_w: int = 2):
    """Return (onset, present) transient labels from newness y & presence s.

    y, s : (B, T, H, W) teacher newness / presence.
    onset: rising edge of the flicker-closed newness run, widened forward to
           onset_w bins, t=0 masked.
    present: presence indicator (s > 0).
    """
    a = (y >= floor).float()
    ac = (temporal_close(a, close_r) > 0.5).float()
    prev = torch.zeros_like(ac)
    prev[:, 1:] = ac[:, :-1]
    onset = ((ac > 0.5) & (prev < 0.5)).float()
    onset[:, 0] = 0.0
    if onset_w > 1:                            # widen the entry window forward
        o = onset.clone()
        for k in range(1, onset_w):
            o[:, k:] = torch.maximum(o[:, k:], onset[:, :-k])
        onset = o
    present = (s > 0).float()
    return onset, present
