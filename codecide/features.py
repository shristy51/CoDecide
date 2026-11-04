"""Compressed-domain student input: bitstream -> per-GOP feature tensor.

Per P-frame, on the macroblock grid (entropy decoding only, no pixels):

    x[f] = [mv_x, mv_y, log1p(nzc), mb_type / 2]          float16

mv is the per-macroblock motion vector in pixels (clipped to +-64), nzc the
number of non-zero residual coefficients, and mb_type 0 = skip, 1 = intra,
2 = inter. ``pool_gop`` then average-pools a GOP to 24x24 cells, divides the
MV channels by 16 and averages T = 32 temporal bins, giving the (T, 4, 24, 24)
student input. Teacher maps are max-pooled into the same bins.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np

from cd_extractor import CDExtractor

T = 32
GRID = 24


def rasterize_mvs(mvs: np.ndarray, mb_h: int, mb_w: int) -> np.ndarray:
    """Sparse motion vectors (N, 10) -> dense (mb_h, mb_w, 2) in pixels, clipped to +-64."""
    grid = np.zeros((mb_h, mb_w, 2), dtype=np.float32)
    if mvs.shape[0] == 0:
        return grid
    scale = mvs[:, 9].astype(np.float32)
    scale[scale == 0] = 1.0
    mx = mvs[:, 7] / scale
    my = mvs[:, 8] / scale
    col = mvs[:, 5] // 16
    row = mvs[:, 6] // 16
    valid = (row >= 0) & (row < mb_h) & (col >= 0) & (col < mb_w)
    grid[row[valid], col[valid], 0] = mx[valid]
    grid[row[valid], col[valid], 1] = my[valid]
    np.clip(grid, -64.0, 64.0, out=grid)
    return grid


def mv_field(mvs: np.ndarray) -> dict:
    """Motion vectors (N, 10) of one frame -> {src_x, src_y, dx, dy} for propagation.

    Keeps vectors that reference the previous frame; (dx, dy) is the forward
    displacement of the block content from t-1 to t, sub-pixel.
    """
    if mvs.shape[0] == 0:
        return {k: np.empty(0, np.float32) for k in ("src_x", "src_y", "dx", "dy")}
    keep = mvs[:, 0] < 0
    m = mvs[keep] if keep.any() else mvs
    scale = m[:, 9].astype(np.float32)
    scale[scale == 0] = 1.0
    dx = -m[:, 7].astype(np.float32) / scale
    dy = -m[:, 8].astype(np.float32) / scale
    return {"src_x": m[:, 5].astype(np.float32) - dx, "src_y": m[:, 6].astype(np.float32) - dy,
            "dx": dx, "dy": dy}


def gop_features(video: str, gop: int = 250, keyframes=None, pad: bool = False,
                 fields: list | None = None,
                 frame_threads: bool = True) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (keyframe, x[F, 4, mb_h, mb_w] float16) per GOP in one decoding pass.

    keyframes: only build these GOPs (all if None). pad: zero-pad every GOP to
    gop - 1 P-frames, as the training data was built (affects only a short last
    GOP). fields: if a list is given, the motion field of every frame is appended
    to it (see mv_field), for box propagation without a second decode.
    frame_threads: multi-threaded entropy decoding (same output, about 6x faster).
    """
    P = gop - 1
    gi = -1
    frames: list = []

    def build(kf):
        if not frames:
            return None
        mb_h, mb_w = frames[0][1].shape
        n = P if pad else len(frames)
        x = np.zeros((n, 4, mb_h, mb_w), np.float16)
        for i, (mv, nzc, mbt) in enumerate(frames):
            x[i, 0] = mv[..., 0]
            x[i, 1] = mv[..., 1]
            x[i, 2] = np.log1p(nzc.astype(np.float32)).astype(np.float16)
            x[i, 3] = (mbt.astype(np.float32) / 2.0).astype(np.float16)
        return kf, x

    def wanted(g):
        return keyframes is None or g * gop in keyframes

    with CDExtractor(video, decode_frames=False, frame_threads=frame_threads) as ext:
        for fd in ext:
            if fields is not None:
                fields.append(mv_field(fd.mvs))
            if fd.meta.frame_type == "I":
                if gi >= 0 and wanted(gi):
                    out = build(gi * gop)
                    if out is not None:
                        yield out
                gi += 1
                frames = []
            elif gi >= 0 and wanted(gi) and len(frames) < P:
                h, w = fd.nzc_map.shape
                frames.append((rasterize_mvs(fd.mvs, h, w).astype(np.float16),
                               fd.nzc_map, fd.heatmap))
    if gi >= 0 and wanted(gi):
        out = build(gi * gop)
        if out is not None:
            yield out


def _resample(a, n_out, axis):
    n = a.shape[axis]
    if n == n_out:
        return a
    if n >= n_out:
        parts = [p.mean(axis=axis, keepdims=True) for p in np.array_split(a, n_out, axis=axis)]
        return np.concatenate(parts, axis=axis)
    idx = (np.arange(n_out) * n // n_out).clip(0, n - 1)
    return np.take(a, idx, axis=axis)


def pool_hw(a):
    """Average-pool the last two axes to GRID x GRID."""
    return _resample(_resample(a, GRID, -2), GRID, -1)


def pool_gop(x, y_newness=None, y_presence=None, T=T):
    """Per-GOP arrays -> (X (T,4,24,24), Y (T,24,24), S (T,24,24)) float32.

    The model is run on float32 inputs; the training cache stores them as float16.

    X: spatial mean-pool, MV / 16, mean over each temporal bin.
    Y: teacher novelty, max over each bin. S: teacher presence > 0, max over each bin.
    """
    x = pool_hw(x.astype(np.float32))
    x[:, 0:2] /= 16.0
    bins = np.array_split(np.arange(x.shape[0]), T)
    X = np.stack([x[b].mean(0) for b in bins], 0).astype(np.float32)
    Y = S = None
    if y_newness is not None:
        yn = y_newness.astype(np.float32)
        Y = np.stack([yn[b].max(0) for b in bins], 0)
    if y_presence is not None:
        ys = y_presence.astype(np.float32)
        S = np.stack([(ys[b] > 0).max(0) for b in bins], 0).astype(np.float32)
    return X, Y, S
