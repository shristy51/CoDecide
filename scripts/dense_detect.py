"""Dense reference detections: run the detector on every frame of every video.

Writes <out>/<clip>.npz with frame_idx (M,) int32, xyxy (M, 4) float32,
score (M,) float32 and cls (M,) int32 for all detections with score >= --conf.
eval/od.py compares the selective pipeline against these.

    python scripts/dense_detect.py --videos /data/VIRAT --clips data/eval_virat.txt \
        --out /data/VIRAT/dense --imgsz 1024 --half
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", action="append", required=True, help="video dir (repeatable)")
    ap.add_argument("--clips", required=True, help="text file, one clip name per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--detector", default="yolo11x.pt")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()

    from ultralytics import YOLO
    det = YOLO(a.detector)
    os.makedirs(a.out, exist_ok=True)
    with open(a.clips) as fh:
        clips = sorted({ln.strip() for ln in fh if ln.strip()})

    for ci, clip in enumerate(clips, 1):
        dst = os.path.join(a.out, f"{clip}.npz")
        vp = next((os.path.join(d, clip + e) for d in a.videos for e in (".mp4", ".avi")
                   if os.path.exists(os.path.join(d, clip + e))), None)
        if os.path.exists(dst) or vp is None:
            continue
        fr, xyxy, sc, cls = [], [], [], []
        cap = cv2.VideoCapture(vp)
        idx, done = 0, False
        while not done:
            batch = []
            while len(batch) < a.batch:
                ok, frame = cap.read()
                if not ok:
                    done = True
                    break
                batch.append(frame)
            if not batch:
                break
            for k, r in enumerate(det.predict(batch, imgsz=a.imgsz, conf=a.conf, half=a.half,
                                              verbose=False)):
                b = r.boxes
                n = len(b)
                fr.append(np.full(n, idx + k, np.int32))
                xyxy.append(b.xyxy.cpu().numpy().astype(np.float32))
                sc.append(b.conf.cpu().numpy().astype(np.float32))
                cls.append(b.cls.cpu().numpy().astype(np.int32))
            idx += len(batch)
        cap.release()
        np.savez_compressed(dst, frame_idx=np.concatenate(fr), xyxy=np.concatenate(xyxy),
                            score=np.concatenate(sc), cls=np.concatenate(cls))
        print(f"[{ci}/{len(clips)}] {clip}: {idx} frames", flush=True)


if __name__ == "__main__":
    main()
