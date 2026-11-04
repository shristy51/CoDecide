"""OD: moving-object recall of the selective pipeline against dense detection.

The detector runs only on anchor frames: every GOP's I-frame plus the frames in
a selection file (scripts/run_selection.py; omit --sel for I-frames only). Its
boxes are propagated forward with codec motion vectors to all other frames and
matched, frame by frame, against the dense detector's boxes on every frame.

  OD   fraction of moving reference boxes recovered (score >= --conf, IoU >= --iou).
       A reference box is moving when its track (greedy IoU linking of the dense
       boxes) travels more than --move-px pixels.
  Sel  fraction of frames sent to the detector.
  Dec  fraction of frames decoded (per GOP, the I-frame up to the last anchor).

Dense detections come from scripts/dense_detect.py, one npz per clip.

    python eval/od.py --videos /data/VIRAT --clips data/eval_virat.txt \
        --dense /data/VIRAT/dense --classes 2,5,7 --sel results/virat/selection_thr0.62.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "ffmpeg"))
sys.path.insert(0, HERE)
import numpy as np                                            # noqa: E402
from codecide import propagation as prop                      # noqa: E402
from metrics import Recall, match                        # noqa: E402


def find_video(dirs, clip):
    for d in dirs:
        for ext in (".mp4", ".avi"):
            p = os.path.join(d, clip + ext)
            if os.path.exists(p):
                return p
    return None


def load_dense(path, classes, conf):
    """frame -> [[x1,y1,x2,y2,score,cls]] for detections of `classes` with score >= conf."""
    d = np.load(path, allow_pickle=True)
    fr, xyxy, sc, cls = d["frame_idx"], d["xyxy"], d["score"], d["cls"]
    keep = (np.isin(cls, list(classes)) if classes else np.ones(len(cls), bool)) & (sc >= conf)
    out = {}
    for f, b, s, c in zip(fr[keep], xyxy[keep], sc[keep], cls[keep]):
        out.setdefault(int(f), []).append([float(b[0]), float(b[1]), float(b[2]), float(b[3]),
                                           float(s), int(c)])
    return out


def moving_flags(per_frame, move_px, link_iou):
    """Tag every dense box: (frame, idx) -> moving, via greedy IoU tracks."""
    tracks, box_tid, active, next_tid = {}, {}, [], 0
    for f in sorted(per_frame):
        boxes = per_frame[f]
        used = [False] * len(active)
        assigned = [-1] * len(boxes)
        cand = [(prop.iou(b, lb), bi, ai) for bi, b in enumerate(boxes)
                for ai, (_, lb) in enumerate(active)]
        for v, bi, ai in sorted([c for c in cand if c[0] >= link_iou], key=lambda c: -c[0]):
            if assigned[bi] < 0 and not used[ai]:
                assigned[bi] = active[ai][0]
                used[ai] = True
        new_active = []
        for bi, b in enumerate(boxes):
            tid = assigned[bi]
            if tid < 0:
                tid, next_tid = next_tid, next_tid + 1
            tracks.setdefault(tid, []).append((0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])))
            box_tid[(f, bi)] = tid
            new_active.append((tid, b))
        active = new_active
    moving = {}
    for tid, pts in tracks.items():
        cx0, cy0 = pts[0]
        moving[tid] = max((cx - cx0) ** 2 + (cy - cy0) ** 2 for cx, cy in pts) ** 0.5 > move_px
    return {k: moving[t] for k, t in box_tid.items()}


def anchor_frames(sel_for_clip, gop, n_total):
    """I-frames of every GOP plus the selected frames, clamped to the video."""
    frames = {gi * gop for gi in range((n_total + gop - 1) // gop)}
    for frs in (sel_for_clip or {}).values():
        frames.update(frs)
    return {f for f in frames if 0 <= f < n_total}


def decoded_frames(anchors, gop, n_total):
    total = 0
    for g0 in range(0, n_total, gop):
        in_gop = [a for a in anchors if g0 <= a < min(g0 + gop, n_total)]
        total += (max(in_gop) if in_gop else g0) - g0 + 1
    return total


def eval_clip(clip, a, sel, rec):
    vpath = find_video(a.videos, clip)
    dpath = os.path.join(a.dense, f"{clip}.npz")
    if vpath is None or not os.path.exists(dpath):
        print(f"  skipped {clip} (video or dense detections missing)", flush=True)
        return 0, 0, 0
    cap = cv2.VideoCapture(vpath)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    ref = load_dense(dpath, a.classes, a.conf)
    mov = moving_flags(ref, a.move_px, a.link_iou)
    seed = load_dense(dpath, a.classes, a.seed_conf)
    anchors = anchor_frames(sel.get(clip) if sel else None, a.gop, n_total)
    mvf = prop.mv_fields(vpath, n_total, a.mv_cache, a.mv_fp16, clip) or [None] * n_total

    active, vels = [], []
    for t in range(n_total):
        if t in anchors:
            active = [[b[0], b[1], b[2], b[3], 1, b[4]] for b in seed.get(t, [])]
            vels = [None] * len(active)
        else:
            active, vels = prop.propagate_step(active, vels, mvf[t] if t < len(mvf) else None, W, H)
        dets = [[b[0], b[1], b[2], b[3], b[5]] for b in active]
        gts = ref.get(t, [])
        rec.add([mov[(t, i)] for i in range(len(gts))], match(dets, gts, a.iou), a.conf)
    return len(anchors), n_total, decoded_frames(anchors, a.gop, n_total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", action="append", required=True, help="video dir (repeatable)")
    ap.add_argument("--clips", required=True, help="text file, one clip name per line")
    ap.add_argument("--dense", required=True, help="dense detections dir (scripts/dense_detect.py)")
    ap.add_argument("--classes", default="", help="COCO ids to score, e.g. 2,5,7 (default: all)")
    ap.add_argument("--sel", default=None, help="selection json (omit: I-frames only)")
    ap.add_argument("--mv-cache", default=None, help="motion-field cache dir, filled on first use")
    ap.add_argument("--mv-fp16", action="store_true", help="store motion-field caches in fp16")
    ap.add_argument("--gop", type=int, default=250)
    ap.add_argument("--conf", type=float, default=0.30, help="operating score threshold")
    ap.add_argument("--seed-conf", type=float, default=0.20, help="score threshold at anchors")
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--move-px", type=float, default=30.0)
    ap.add_argument("--link-iou", type=float, default=0.30)
    ap.add_argument("--out-json", default=None, help="also write the raw counts here")
    a = ap.parse_args()
    a.classes = {int(c) for c in a.classes.split(",") if c.strip()}

    sel = None
    if a.sel:
        with open(a.sel) as fh:
            sel = {c: {int(g): [int(f) for f in fr] for g, fr in gops.items()}
                   for c, gops in json.load(fh).items()}
    with open(a.clips) as fh:
        clips = sorted({ln.strip() for ln in fh if ln.strip()})

    rec = Recall()
    n_anchor = n_frames = n_dec = 0
    for i, clip in enumerate(clips, 1):
        na, nf, nd = eval_clip(clip, a, sel, rec)
        n_anchor += na; n_frames += nf; n_dec += nd
        if i % 10 == 0:
            print(f"  ...{i}/{len(clips)}", flush=True)

    print(f"anchors: {os.path.basename(a.sel) if a.sel else 'I-frames only'}  clips: {len(clips)}  "
          f"frames: {n_frames}")
    print(f"OD  {rec.value('moving'):.4f}   (moving boxes {rec.n['moving']}, all-box recall {rec.value('all'):.4f})")
    print(f"Sel {n_anchor / max(n_frames, 1):.4f}   ({n_anchor} frames detected)")
    print(f"Dec {n_dec / max(n_frames, 1):.4f}   ({n_dec} frames decoded)")
    if a.out_json:
        with open(a.out_json, "w") as fh:
            json.dump({"clips": len(clips), "frames": n_frames, "detected": n_anchor,
                       "decoded": n_dec, "moving": rec.n["moving"], "moving_hit": rec.hit["moving"],
                       "all": rec.n["all"], "all_hit": rec.hit["all"]}, fh, indent=2)


if __name__ == "__main__":
    main()
