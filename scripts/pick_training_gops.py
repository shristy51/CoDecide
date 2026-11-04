"""GOP lists for training on your own videos.

  list   every GOP of the videos in some directories (optionally a random sample),
         as candidates to label with scripts/build_training_data.py;
  pick   the training GOPs from labelled candidates: per dataset, the GOPs with at
         least --min-frames novel frames ranked by their number of novel cells (up
         to --novel), plus --empty random GOPs where the teacher never fires.

    python scripts/pick_training_gops.py list --videos mycam=/data/mycam --sample 2000 \
        --out work/candidates.txt
    python scripts/build_training_data.py --gops work/candidates.txt \
        --videos mycam=/data/mycam --out-dir work/train_gops
    python scripts/pick_training_gops.py pick --gops work/candidates.txt \
        --labels work/train_gops --out work/train_gops.txt
    python scripts/build_training_data.py --gops work/train_gops.txt \
        --out-dir work/train_gops --pack work/train_cache.pt

The paper's list (data/train_gops.txt) was picked from the three datasets in the
same way (roughly 220 novel and 200 empty GOPs per dataset).
"""
from __future__ import annotations

import argparse
import glob
import os
import random

import cv2
import numpy as np

NEW_FLOOR = 0.4


def cmd_list(a):
    rows = []
    for spec in a.videos:
        ds, d = spec.split("=", 1)
        for vp in sorted(glob.glob(os.path.join(d, "*.mp4"))):
            n = int(cv2.VideoCapture(vp).get(cv2.CAP_PROP_FRAME_COUNT))
            clip = os.path.splitext(os.path.basename(vp))[0]
            rows += [(ds, clip, k) for k in range(0, n - a.gop + 1, a.gop)]   # full GOPs only
    if a.sample and len(rows) > a.sample:
        rows = sorted(random.Random(a.seed).sample(rows, a.sample))
    write(a.out, rows)


def cmd_pick(a):
    rows = [ln.split() for ln in open(a.gops) if ln.strip() and not ln.startswith("#")]
    per_ds = {}
    for ds, clip, kf in rows:
        p = os.path.join(a.labels, f"{clip}_gop{int(kf):06d}.npz")
        if not os.path.exists(p):
            continue
        with np.load(p) as z:
            nov = z["y_newness"].astype(np.float32) >= NEW_FLOOR
        per_ds.setdefault(ds, []).append((int(nov.any((1, 2)).sum()), int(nov.sum()), ds, clip, int(kf)))
    rng = random.Random(a.seed)
    out = []
    for ds, items in sorted(per_ds.items()):
        novel = sorted((i for i in items if i[0] >= a.min_frames), key=lambda i: -i[1])[:a.novel]
        empty = [i for i in items if i[0] == 0]
        rng.shuffle(empty)
        out += [i[2:] for i in novel + empty[:a.empty]]
        print(f"{ds}: {len(novel)} novel + {min(a.empty, len(empty))} empty GOPs")
    rng.shuffle(out)
    write(a.out, out)


def write(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("# dataset\tclip\tkeyframe\n")
        for ds, clip, kf in rows:
            fh.write(f"{ds}\t{clip}\t{kf}\n")
    print(f"{len(rows)} GOPs -> {path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("list")
    l.add_argument("--videos", action="append", required=True, help="dataset=dir (repeatable)")
    l.add_argument("--gop", type=int, default=250)
    l.add_argument("--sample", type=int, default=0, help="keep this many random GOPs (0: all)")
    p = sub.add_parser("pick")
    p.add_argument("--gops", required=True, help="the labelled candidate list")
    p.add_argument("--labels", required=True, help="per-GOP npz dir from build_training_data.py")
    p.add_argument("--min-frames", type=int, default=4, help="novel frames for a GOP to count as novel")
    p.add_argument("--novel", type=int, default=220, help="novel GOPs per dataset")
    p.add_argument("--empty", type=int, default=200, help="empty GOPs per dataset")
    for s in (l, p):
        s.add_argument("--out", required=True)
        s.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cmd_list(a) if a.cmd == "list" else cmd_pick(a)


if __name__ == "__main__":
    main()
