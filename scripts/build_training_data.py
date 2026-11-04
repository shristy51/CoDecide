"""Build the student's training data: compressed-domain inputs + teacher targets.

Step 1 (per GOP, resumable, shardable across GPUs): one entropy-only pass per
video for the inputs, and the DINOv2 teacher over the GOP's frames. Writes
<out-dir>/<clip>_gop<keyframe>.npz with
    x          (P, 4, mb_h, mb_w) f16   mv_x, mv_y, log1p(nzc), mb_type/2
    y_newness  (P, 24, 24)       f16   teacher novelty
    y_spatial  (P, 24, 24)       u8    teacher presence
    y_decoded  (P,)              bool  frames banked by the teacher
Step 2 (--pack): pools every GOP to T = 32 bins and writes one cache file
    X (N,T,4,24,24), Y (N,T,24,24), S (N,T,24,24), names, datasets, new_floor
in the order of the GOP list. This is the file scripts/train.py reads.

    python scripts/build_training_data.py --gops data/train_gops.txt \
        --videos virat=/data/VIRAT/videos --videos meva=/data/MEVA/videos \
        --videos shanghaitech=/data/ShanghaiTech/videos \
        --out-dir work/train_gops [--shard 0/2 --device cuda:0]
    python scripts/build_training_data.py --gops data/train_gops.txt \
        --out-dir work/train_gops --pack data/train_cache.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ffmpeg"))
from codecide.features import gop_features, pool_gop  # noqa: E402

GOP = 250
NEW_FLOOR = 0.4           # teacher novelty above which a cell counts as novel


def read_gops(path):
    rows = []
    with open(path) as fh:
        for ln in fh:
            if ln.strip() and not ln.startswith("#"):
                ds, clip, kf = ln.split()
                rows.append((ds, clip, int(kf)))
    return rows


def npz_path(out_dir, clip, kf):
    return os.path.join(out_dir, f"{clip}_gop{kf:06d}.npz")


def find_video(roots, ds, clip):
    for r in roots.get(ds, []):
        p = os.path.join(r, clip + ".mp4")
        if os.path.exists(p):
            return p
    return None


def build(rows, roots, out_dir, device, shard):
    from codecide.teacher import NoveltyTeacher

    want = defaultdict(set)
    for ds, clip, kf in rows:
        if not os.path.exists(npz_path(out_dir, clip, kf)):
            want[(ds, clip)].add(kf)
    videos = sorted(want)
    if shard:
        i, n = (int(v) for v in shard.split("/"))
        videos = videos[i::n]
    print(f"{sum(len(want[v]) for v in videos)} GOPs to build from {len(videos)} videos", flush=True)

    teacher = NoveltyTeacher(device)
    t0, done = time.time(), 0
    for vi, (ds, clip) in enumerate(videos):
        vp = find_video(roots, ds, clip)
        if vp is None:
            print(f"  missing video: {ds}/{clip}", flush=True)
            continue
        for kf, x in gop_features(vp, GOP, keyframes=want[(ds, clip)], pad=True):
            labels = teacher.gop_labels(vp, kf, GOP)
            if labels is None:
                continue
            yn, ys, yd = labels
            out = npz_path(out_dir, clip, kf)
            np.savez_compressed(out + ".tmp.npz", x=x, y_newness=yn, y_spatial=ys, y_decoded=yd,
                                dataset=ds, clip=clip, keyframe=kf, gop=GOP)
            os.replace(out + ".tmp.npz", out)
            done += 1
        print(f"  [{vi + 1}/{len(videos)}] {done} GOPs  {time.time() - t0:.0f}s", flush=True)


def pack(rows, out_dir, out_path):
    import torch

    X, Y, S, names, datasets = [], [], [], [], []
    for ds, clip, kf in rows:
        with np.load(npz_path(out_dir, clip, kf)) as d:
            xb, yb, sb = pool_gop(d["x"], d["y_newness"], d["y_spatial"])
        X.append(xb.astype(np.float16)); Y.append(yb.astype(np.float16)); S.append(sb.astype(np.float16))
        names.append(f"{clip}_gop{kf:06d}"); datasets.append(ds)
    torch.save({"X": torch.from_numpy(np.stack(X)), "Y": torch.from_numpy(np.stack(Y)),
                "S": torch.from_numpy(np.stack(S)), "names": names, "datasets": datasets,
                "new_floor": NEW_FLOOR, "T": X[0].shape[0]}, out_path)
    print(f"saved {len(names)} GOPs -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gops", required=True, help="GOP list: dataset clip keyframe per line")
    ap.add_argument("--videos", action="append", default=[],
                    help="dataset=dir (repeatable; several dirs per dataset allowed)")
    ap.add_argument("--out-dir", required=True, help="per-GOP npz directory")
    ap.add_argument("--pack", default=None, help="write the pooled training cache to this file")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", default=None, help="i/N: build every N-th video starting at i")
    a = ap.parse_args()

    rows = read_gops(a.gops)
    if a.pack:
        pack(rows, a.out_dir, a.pack)
        return
    roots = defaultdict(list)
    for v in a.videos:
        ds, d = v.split("=", 1)
        roots[ds].append(d)
    os.makedirs(a.out_dir, exist_ok=True)
    build(rows, roots, a.out_dir, a.device, a.shard)


if __name__ == "__main__":
    main()
