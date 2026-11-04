"""Per-component latency of CoDecide and of the two reference pipelines.

For every video, each stage is timed on its own (wall clock, GPU synchronised):

    entropy     entropy-only pass over the bitstream: student features + motion fields
    student     pooling, CoDecideNet forward and the per-GOP decode decision
    decode_sel  selective decoding (each GOP up to its last novel frame, ROI macroblocks)
    decode_full plain decoding of every frame
    det_anchor  detector on the I-frames and novel frames
    propagate   motion-vector box propagation to every frame

The dense detector is not run on every frame: its cost is the measured per-frame
detector time times the number of frames. The three pipelines are

    Dense     decode_full + detector on every frame
    Filter    decode_full + det_anchor + propagate (a selector that needs pixels)
    CoDecide  entropy + student + decode_sel + det_anchor + propagate

Decode times are the best of --reps runs. Times are summed over all videos and
reported in seconds per 1000 frames; they depend on the CPU, GPU and disk.

    python scripts/benchmark.py --ckpt checkpoints/codecide_virat_heldout.pt \
        --videos /data/VIRAT --clips data/eval_virat.txt --thr 0.62 --out work/bench_virat.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ffmpeg"))
from cd_extractor import CDExtractor, selective_decode            # noqa: E402
from codecide import propagation as prop                          # noqa: E402
from codecide.features import gop_features                       # noqa: E402
from codecide.infer import decode_decision, load_model, score_gop  # noqa: E402

STAGES = ("entropy", "student", "decode_sel", "decode_full", "det_anchor", "propagate")


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def best_of(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts)


def full_decode(video):
    with CDExtractor(video, decode_frames=True) as ext:
        for _ in ext:
            pass


def sel_decode(video, decisions, gop):
    for _ in selective_decode(video, decisions, gop=gop):
        pass


def measure(video, model, detector, a):
    t = dict.fromkeys(STAGES, 0.0)

    # entropy pass and student, timed separately within the same generator loop
    fields, decisions, anchors = [], {}, set()
    it = gop_features(video, a.gop, pad=True, fields=fields)
    while True:
        t0 = time.perf_counter()
        try:
            kf, x = next(it)
        except StopIteration:
            t["entropy"] += time.perf_counter() - t0
            break
        t["entropy"] += time.perf_counter() - t0
        sync(); t0 = time.perf_counter()
        s = score_gop(model, x, kf)
        decisions[kf // a.gop] = decode_decision(s, x, a.thr)
        sync(); t["student"] += time.perf_counter() - t0
        anchors.add(kf)
        anchors.update(s.selected(a.thr))
    n = len(fields)
    anchors = {f for f in anchors if f < n}
    n_dec = sum(min(f_stop + 1, n - gi * a.gop) for gi, (f_stop, _) in decisions.items())

    t["decode_full"] = best_of(lambda: full_decode(video), a.reps)
    t["decode_sel"] = best_of(lambda: sel_decode(video, decisions, a.gop), a.reps)

    # detector on the anchors (frames from a separate, untimed selective decode)
    dets, H, W, warm = {}, None, None, False
    for idx, frame in selective_decode(video, decisions, gop=a.gop):
        if frame is None or idx not in anchors:
            continue
        H, W = frame.shape[:2]
        kw = dict(imgsz=a.imgsz, conf=a.conf, half=a.half, classes=a.classes or None, verbose=False)
        if not warm:
            detector.predict(frame, **kw); warm = True
        sync(); t0 = time.perf_counter()
        r = detector.predict(frame, **kw)[0].boxes
        dets[idx] = [[*map(float, b), float(c), int(k)] for b, c, k in
                     zip(r.xyxy.cpu().numpy(), r.conf.cpu().numpy(), r.cls.cpu().numpy())]
        sync(); t["det_anchor"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    active, vels = [], []
    for f in range(n):
        if f in dets:
            active = [[b[0], b[1], b[2], b[3], b[5], b[4]] for b in dets[f]]
            vels = [None] * len(active)
        else:
            active, vels = prop.propagate_step(active, vels, fields[f], W, H)
    t["propagate"] = time.perf_counter() - t0

    return {"video": os.path.basename(video), "frames": n, "decoded": n_dec,
            "anchors": len(dets), **{f"t_{k}": round(v, 5) for k, v in t.items()}}


def summarise(clips):
    n = sum(c["frames"] for c in clips)
    s = {k: sum(c[f"t_{k}"] for c in clips) for k in STAGES}
    n_anchor = sum(c["anchors"] for c in clips)
    det_frame = s["det_anchor"] / max(n_anchor, 1)
    per_k = {k: 1000 * v / n for k, v in s.items()}
    per_k["det_dense"] = 1000 * det_frame
    pipes = {
        "Dense": per_k["decode_full"] + per_k["det_dense"],
        "Filter": per_k["decode_full"] + per_k["det_anchor"] + per_k["propagate"],
        "CoDecide": sum(per_k[k] for k in ("entropy", "student", "decode_sel",
                                            "det_anchor", "propagate")),
    }
    return {"videos": len(clips), "frames": n, "decoded_frac": sum(c["decoded"] for c in clips) / n,
            "anchor_frac": n_anchor / n, "det_ms_per_frame": 1000 * det_frame,
            "s_per_1000_frames": {k: round(v, 3) for k, v in per_k.items()},
            "pipelines_s_per_1000_frames": {k: round(v, 3) for k, v in pipes.items()}}


def report(sm):
    p, q = sm["s_per_1000_frames"], sm["pipelines_s_per_1000_frames"]
    print(f"\n{sm['videos']} videos, {sm['frames']} frames | decoded {100 * sm['decoded_frac']:.1f}% | "
          f"detector on {100 * sm['anchor_frac']:.2f}% at {sm['det_ms_per_frame']:.1f} ms/frame")
    print("seconds per 1000 frames")
    rows = [("entropy decode", "entropy"), ("student", "student"),
            ("selective decode", "decode_sel"), ("full decode", "decode_full"),
            ("detector @ anchors", "det_anchor"), ("detector @ every frame", "det_dense"),
            ("MV propagation", "propagate")]
    for name, k in rows:
        print(f"  {name:24s}{p[k]:9.3f}")
    print("pipelines")
    for k, v in q.items():
        print(f"  {k:24s}{v:9.3f} s   {1000 / v:7.0f} fps   {q['Dense'] / v:6.1f}x vs Dense")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--videos", action="append", required=True, help="video dir or file (repeatable)")
    ap.add_argument("--clips", default=None, help="text file, one clip name per line")
    ap.add_argument("--limit", type=int, default=0, help="time only the first N videos")
    ap.add_argument("--thr", type=float, required=True)
    ap.add_argument("--gop", type=int, default=250)
    ap.add_argument("--reps", type=int, default=3, help="best-of-N for the decode timings")
    ap.add_argument("--detector", default="yolo11x.pt")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--classes", default="", help="COCO ids (default all)")
    ap.add_argument("--half", action="store_true", help="fp16 detector")
    ap.add_argument("--out", required=True, help="output json")
    a = ap.parse_args()
    a.classes = [int(c) for c in a.classes.split(",") if c.strip()]

    if a.clips:
        names = [ln.strip() for ln in open(a.clips) if ln.strip()]
        videos = [next((os.path.join(d, c + ".mp4") for d in a.videos
                        if os.path.exists(os.path.join(d, c + ".mp4"))), None) for c in names]
        videos = [v for v in videos if v]
    else:
        videos = sorted(os.path.join(d, f) for d in a.videos if os.path.isdir(d)
                        for f in os.listdir(d) if f.endswith(".mp4"))
        videos += [v for v in a.videos if os.path.isfile(v)]
    if a.limit:
        videos = videos[:a.limit]

    from ultralytics import YOLO
    model = load_model(a.ckpt)
    detector = YOLO(a.detector)
    score_gop(model, np.zeros((a.gop - 1, 4, 68, 120), np.float16), 0)   # warm-up
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"{len(videos)} videos | GPU: {device} | thr {a.thr} | decode best of {a.reps}", flush=True)

    clips = []
    for i, v in enumerate(videos, 1):
        c = measure(v, model, detector, a)
        clips.append(c)
        print(f"[{i}/{len(videos)}] {c['video']}: {c['frames']} frames, "
              + " ".join(f"{k}={c[f't_{k}']:.2f}s" for k in STAGES), flush=True)

    sm = summarise(clips)
    sm.update(device=device, thr=a.thr, imgsz=a.imgsz, half=a.half, reps=a.reps)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump({"summary": sm, "clips": clips}, fh, indent=1)
    report(sm)


if __name__ == "__main__":
    main()
