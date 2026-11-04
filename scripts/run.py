"""Run CoDecide on videos: select frames, decode selectively, detect, propagate.

For every video:
  1. entropy-decode the bitstream and let the student pick, per GOP, the novel
     frames (novelty >= --thr) and the macroblocks to reconstruct;
  2. decode selectively (each GOP only up to its last novel frame, only the
     presence macroblocks) and run the detector on the I-frames and novel frames;
  3. propagate the detections to every other frame with the codec motion vectors.

Writes <out>/<video>.boxes.jsonl (one line per frame: {"frame", "boxes": [[x1, y1,
x2, y2, score, cls], ...]}), <out>/<video>.decisions.json (per GOP: keyframe,
novel frames, f_stop and the macroblock mask) and <out>/<video>.summary.json.
scripts/render.py turns these into a video.

    python scripts/run.py --ckpt checkpoints/codecide_virat_heldout.pt \
        --videos clip.mp4 --thr 0.6 --out results/run
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ffmpeg"))
from cd_extractor import CDExtractor, selective_decode            # noqa: E402
from codecide import propagation as prop                          # noqa: E402
from codecide.features import gop_features, mv_field             # noqa: E402
from codecide.infer import decode_decision, load_model, score_gop  # noqa: E402


def list_videos(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, "*.mp4")))
        else:
            out.append(p)
    return out


def run_video(video, model, detector, a):
    t0 = time.time()
    # 1. selection from the compressed domain
    decisions, anchors, log = {}, set(), []
    for kf, x in gop_features(video, a.gop, pad=True):
        s = score_gop(model, x, kf)
        f_stop, mask = decode_decision(s, x, a.thr)
        if a.no_spatial:
            mask[:] = 1
        decisions[kf // a.gop] = (f_stop, mask)
        anchors.add(kf)
        anchors.update(s.selected(a.thr))
        log.append({"keyframe": kf, "novel": s.selected(a.thr), "f_stop": f_stop,
                    "mask": ["".join(map(str, row)) for row in mask],
                    "novelty_maps": {str(f): np.round(s.novelty_map(f), 3).tolist()
                                     for f in s.selected(a.thr)}})

    # 2. selective decoding + detection on the anchors
    dets, n_decoded, H, W = {}, 0, None, None
    for idx, frame in selective_decode(video, decisions, gop=a.gop):
        n_decoded += 1
        if frame is None:
            continue
        H, W = frame.shape[:2]
        if idx in anchors:
            r = detector.predict(frame, imgsz=a.imgsz, conf=a.conf, half=a.half,
                                 classes=a.classes or None, verbose=False)[0].boxes
            dets[idx] = [[*map(float, b), float(s), int(c)] for b, s, c in
                         zip(r.xyxy.cpu().numpy(), r.conf.cpu().numpy(), r.cls.cpu().numpy())]

    # 3. propagation along the motion vectors (second entropy-only pass)
    name = os.path.splitext(os.path.basename(video))[0]
    with open(os.path.join(a.out, f"{name}.decisions.json"), "w") as fh:
        json.dump(log, fh)
    n_frames = 0
    active, vels = [], []
    with CDExtractor(video, decode_frames=False) as ext, \
            open(os.path.join(a.out, f"{name}.boxes.jsonl"), "w") as fh:
        for t, fd in enumerate(ext):
            if t in dets:
                active = [[b[0], b[1], b[2], b[3], b[5], b[4]] for b in dets[t]]
                vels = [None] * len(active)
            else:
                active, vels = prop.propagate_step(active, vels, mv_field(fd.mvs), W, H)
            fh.write(json.dumps({"frame": t, "boxes": [[round(b[0], 1), round(b[1], 1),
                                 round(b[2], 1), round(b[3], 1), round(b[5], 3), int(b[4])]
                                 for b in active]}) + "\n")
            n_frames += 1

    summary = {"video": video, "thr": a.thr, "frames": n_frames,
               "detected_frames": len(dets), "decoded_frames": n_decoded,
               "sel": len(dets) / max(n_frames, 1), "dec": n_decoded / max(n_frames, 1),
               "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(a.out, f"{name}.summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--videos", nargs="+", required=True, help="video files or directories")
    ap.add_argument("--thr", type=float, default=0.6, help="novelty threshold theta")
    ap.add_argument("--out", required=True)
    ap.add_argument("--detector", default="yolo11x.pt", help="Ultralytics weights")
    ap.add_argument("--classes", default="", help="COCO ids to detect, e.g. 0,2,5,7 (default all)")
    ap.add_argument("--conf", type=float, default=0.20, help="detector score threshold")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--half", action="store_true", help="fp16 detector")
    ap.add_argument("--gop", type=int, default=250, help="GOP length of the encoded videos")
    ap.add_argument("--no-spatial", action="store_true", help="reconstruct full frames")
    a = ap.parse_args()
    a.classes = [int(c) for c in a.classes.split(",") if c.strip()]

    from ultralytics import YOLO
    model = load_model(a.ckpt)
    detector = YOLO(a.detector)
    os.makedirs(a.out, exist_ok=True)
    for v in list_videos(a.videos):
        s = run_video(v, model, detector, a)
        print(f"{os.path.basename(v)}: {s['frames']} frames, detector on {s['detected_frames']} "
              f"({100 * s['sel']:.1f}%), decoded {s['decoded_frames']} ({100 * s['dec']:.1f}%), "
              f"{s['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
