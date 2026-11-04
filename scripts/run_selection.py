"""Frame selection for a list of clips at one or more thresholds.

Writes, per threshold, <out>/<name>_thr<theta>.json  {clip: {gop_idx: [frame, ...]}}
(GOPs without a novel frame are omitted; their I-frame is always decoded). One
forward pass per GOP serves every threshold. eval/od.py scores these files.

For each threshold it also prints Sel (fraction of frames sent to the detector)
and Dec (fraction decoded). These need no labels, so a sweep over thresholds on
unlabelled footage is how to pick theta for a decode budget on a new camera.

    python scripts/run_selection.py --ckpt checkpoints/codecide_virat_heldout.pt \
        --videos /data/VIRAT --clips data/eval_virat.txt --thr 0.62 --out results/virat
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import cv2

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ffmpeg"))
from codecide.features import gop_features              # noqa: E402
from codecide.infer import load_model, score_gop        # noqa: E402


def find_video(dirs, clip):
    for d in dirs:
        for ext in (".mp4", ".avi"):
            p = os.path.join(d, clip + ext)
            if os.path.exists(p):
                return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--videos", action="append", required=True, help="video dir (repeatable)")
    ap.add_argument("--clips", default=None,
                    help="text file, one clip name per line (default: every .mp4 in --videos)")
    ap.add_argument("--thr", required=True, help="comma-separated thresholds")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="selection")
    ap.add_argument("--gop", type=int, default=250)
    a = ap.parse_args()

    model = load_model(a.ckpt)
    thrs = [float(t) for t in a.thr.split(",")]
    if a.clips:
        with open(a.clips) as fh:
            clips = sorted({ln.strip() for ln in fh if ln.strip()})
    else:
        clips = sorted({os.path.splitext(f)[0] for d in a.videos for f in os.listdir(d)
                        if f.endswith(".mp4")})
    os.makedirs(a.out, exist_ok=True)

    sel = {t: defaultdict(dict) for t in thrs}
    n_frames, n_sel, n_dec = 0, {t: 0 for t in thrs}, {t: 0 for t in thrs}
    for ci, clip in enumerate(clips, 1):
        vp = find_video(a.videos, clip)
        if vp is None:
            print(f"  missing video: {clip}", flush=True)
            continue
        n = int(cv2.VideoCapture(vp).get(cv2.CAP_PROP_FRAME_COUNT))
        n_frames += n
        for kf, x in gop_features(vp, a.gop, pad=True):
            s = score_gop(model, x, kf)
            for t in thrs:
                frames = [f for f in s.selected(t) if f < n]
                n_sel[t] += 1 + len(frames)                       # I-frame + novel frames
                n_dec[t] += (max(frames) - kf if frames else 0) + 1
                if s.selected(t):
                    sel[t][clip][str(kf // a.gop)] = s.selected(t)
        if ci % 20 == 0:
            print(f"  ...{ci}/{len(clips)} clips", flush=True)

    for t in thrs:
        path = os.path.join(a.out, f"{a.name}_thr{t:.2f}.json")
        with open(path, "w") as fh:
            json.dump({c: {g: sel[t][c][g] for g in sorted(sel[t][c], key=int)}
                       for c in sorted(sel[t])}, fh)
        print(f"thr {t:.2f}: Sel {n_sel[t] / max(n_frames, 1):.4f}  "
              f"Dec {n_dec[t] / max(n_frames, 1):.4f} -> {path}")


if __name__ == "__main__":
    main()
