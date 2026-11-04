"""Smoke test for the patched FFmpeg on any fixed-GOP H.264 video.

    python ffmpeg/smoke_test.py video.mp4 [--gop 250]

Checks
  1. entropy-only extraction yields per-MB maps for every frame;
  2. selective decode with a full mask and f_stop = L-1 equals a normal decode;
  3. strict temporal stop emits exactly f_stop + 1 frames per GOP;
  4. with an empty mask, a P-frame equals its reference wherever the mask is 0
     (masked-out macroblocks are copied, not reconstructed).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cd_extractor import CDExtractor, selective_decode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--gop", type=int, default=250)
    a = ap.parse_args()
    L = a.gop

    with CDExtractor(a.video, decode_frames=False) as ext:
        meta = [(fd.meta.frame_type, fd.heatmap.shape, fd.nzc_map.shape, len(fd.mvs))
                for fd in ext]
    n = len(meta)
    mb_h, mb_w = meta[0][1]
    iframes = [i for i, m in enumerate(meta) if m[0] == "I"]
    assert all(m[1] == m[2] == (mb_h, mb_w) for m in meta), "map shapes differ"
    assert iframes == list(range(0, n, L)), f"I-frames are not every {L} frames"
    ng = len(iframes)
    print(f"[1] extraction: {n} frames, {ng} GOPs, MB grid {mb_h}x{mb_w}  OK")

    # 2. full mask, decode everything == normal decode (first two GOPs)
    m = min(n, 2 * L)
    full = np.ones((mb_h, mb_w), np.uint8)
    ref = []
    with CDExtractor(a.video, decode_frames=True) as ext:
        for i, fd in enumerate(ext):
            if i >= m:
                break
            ref.append(fd.frame)
    dec = {g: (L - 1, full) for g in range(ng)}
    for idx, frame in selective_decode(a.video, dec, gop=L):
        if idx >= m:
            break
        assert np.array_equal(frame, ref[idx]), f"frame {idx} differs from full decode"
    print(f"[2] full mask + f_stop=L-1 equals normal decode on {m} frames  OK")

    # 3. strict stop: f_stop + 1 frames per GOP
    stops = {g: [0, 17, L // 2, L - 1][g % 4] for g in range(ng)}
    counts = [0] * ng
    for idx, _ in selective_decode(a.video, {g: (stops[g], full) for g in range(ng)}, gop=L):
        counts[idx // L] += 1
    expect = [min(stops[g] + 1, n - g * L) for g in range(ng)]
    assert counts == expect, f"emitted {counts[:8]} expected {expect[:8]}"
    print(f"[3] strict temporal stop emits f_stop+1 frames per GOP  OK")

    # 4. empty mask: masked-out MBs copy the reference (IP stream, 1 reference)
    empty = np.zeros((mb_h, mb_w), np.uint8)
    frames = []
    for idx, frame in selective_decode(a.video, {g: (5, empty) for g in range(ng)}, gop=L):
        if idx >= 6:
            break
        frames.append(frame)
    # Pixels stay equal up to the in-loop deblocking filter, which still runs on
    # macroblock edges, so allow a few small changes.
    for k in range(1, len(frames)):
        d = np.abs(frames[k].astype(int) - frames[k - 1].astype(int))
        frac, mx = float((d > 0).mean()), int(d.max())
        assert frac < 0.05 and mx <= 16, f"P-frame {k} changed under an empty mask ({frac:.3f}, {mx})"
    print(f"[4] empty mask: P-frames 1..5 copy the I-frame (up to deblocking)  OK")


if __name__ == "__main__":
    main()
