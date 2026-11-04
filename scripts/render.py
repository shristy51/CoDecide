"""Side-by-side video of a run: what CoDecide decodes, and the resulting boxes.

    python scripts/render.py --video clip.mp4 --run results/run --out clip_codecide.mp4 [--gif clip.gif]

Left: what is decoded. Frames after the GOP's last novel frame are skipped
(dimmed); frames that go to the detector are framed (blue: I-frame, red: novel
frame). Around each novel frame the student's novelty map is shown in red,
fading out over --hold frames.
Right: the boxes (the panel title says whether the detector ran or they were propagated).
Bottom: the GOP timeline (decoded part, novel frames, current frame).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess

import cv2
import numpy as np

COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
BLUE, RED, GRAY, WHITE = (230, 140, 40), (40, 40, 230), (90, 90, 90), (255, 255, 255)
BOX = (0, 255, 255)   # yellow, visible on grass and asphalt


def put(img, text, org, scale=0.6, color=WHITE, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--run", required=True, help="output dir of scripts/run.py")
    ap.add_argument("--out", required=True, help="output mp4 (H.264)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=0, help="number of frames (0: to the end)")
    ap.add_argument("--width", type=int, default=640, help="width of each panel")
    ap.add_argument("--gop", type=int, default=250)
    ap.add_argument("--gif", default=None, help="also write a GIF (every 2nd frame, 12 fps)")
    ap.add_argument("--hold", type=int, default=12,
                    help="show a novelty map this many frames around its frame, fading out")
    ap.add_argument("--map-lo", type=float, default=0.2, help="novelty below this is not shaded")
    a = ap.parse_args()

    name = os.path.splitext(os.path.basename(a.video))[0]
    dec = {d["keyframe"]: d for d in json.load(open(os.path.join(a.run, f"{name}.decisions.json")))}
    boxes = [json.loads(ln)["boxes"] for ln in open(os.path.join(a.run, f"{name}.boxes.jsonl"))]

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    end = n_total if a.frames <= 0 else min(n_total, a.start + a.frames)
    s = a.width / W0
    pw, ph = a.width, int(round(H0 * s / 2) * 2)
    strip = 70
    out_w, out_h = 2 * pw, ph + strip
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{out_w}x{out_h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "23", a.out], stdin=subprocess.PIPE)

    n_det = n_dec = 0
    for t in range(n_total):
        ok, frame = cap.read()
        if not ok or t >= end:
            break
        kf = (t // a.gop) * a.gop
        d = dec.get(kf, {"novel": [], "f_stop": 0, "mask": None})
        off = t - kf
        decoded = off <= d["f_stop"]
        detected = off == 0 or t in d["novel"]
        if t < a.start:
            continue
        n_dec += decoded
        n_det += detected
        n_shown = t - a.start + 1

        img = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
        left = img.copy()
        if not decoded:
            left = (left * 0.25).astype(np.uint8)
            put(left, "skipped (not decoded)", (12, ph // 2), 0.8, (200, 200, 200), 2)
        near = sorted((f for f in d["novel"] if abs(t - f) <= a.hold), key=lambda f: abs(t - f))
        if near and d.get("novelty_maps"):
            nm = np.array(d["novelty_maps"][str(near[0])], np.float32)
            nm = cv2.resize(nm, (pw, ph), interpolation=cv2.INTER_CUBIC)
            fade = 1.0 - abs(t - near[0]) / (a.hold + 1)
            alpha = np.clip((nm - a.map_lo) / (1.0 - a.map_lo), 0, 1)[..., None] * 0.6 * fade
            left = (left * (1 - alpha) + np.array(RED, np.float32) * alpha).astype(np.uint8)
            if abs(t - near[0]) <= 4:                       # outline only within the bin
                cnts, _ = cv2.findContours((nm >= 0.5).astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(left, cnts, -1, RED, 2)
        if detected:
            col = BLUE if off == 0 else RED
            cv2.rectangle(left, (2, 2), (pw - 3, ph - 3), col, 6)
            put(left, "I-frame -> detector" if off == 0 else "novel -> detector", (12, 56), 0.7, col, 2)
        put(left, "decoded by CoDecide", (12, 26), 0.7)

        right = img.copy()
        for b in boxes[t] if t < len(boxes) else []:
            x1, y1, x2, y2 = (int(v * s) for v in b[:4])
            cv2.rectangle(right, (x1, y1), (x2, y2), (0, 0, 0), 5)
            cv2.rectangle(right, (x1, y1), (x2, y2), BOX, 3)
            put(right, COCO.get(int(b[5]), str(int(b[5]))), (x1, max(14, y1 - 6)), 0.5, BOX, 2)
        put(right, "detected" if detected else "propagated with motion vectors", (12, 26), 0.7)

        bar = np.full((strip, out_w, 3), 30, np.uint8)
        x0, x1 = 20, out_w - 20
        X = lambda o: int(x0 + (x1 - x0) * o / (a.gop - 1))
        cv2.rectangle(bar, (x0, 18), (x1, 34), GRAY, -1)
        cv2.rectangle(bar, (x0, 18), (X(d["f_stop"]), 34), (200, 200, 200), -1)
        for f in d["novel"]:
            cv2.line(bar, (X(f - kf), 12), (X(f - kf), 40), RED, 3)
        cv2.line(bar, (X(off), 8), (X(off), 44), (0, 220, 255), 2)
        put(bar, f"GOP {kf // a.gop}: decodes frames 0-{d['f_stop']} of {a.gop}, "
                 f"{len(d['novel'])} novel  |  so far: detector on {n_det}/{n_shown} frames "
                 f"({100 * n_det / n_shown:.1f}%), decoded {n_dec}/{n_shown} "
                 f"({100 * n_dec / n_shown:.1f}%)", (x0, 62), 0.5)
        ff.stdin.write(np.vstack([np.hstack([left, right]), bar]).tobytes())

    cap.release()
    ff.stdin.close()
    ff.wait()
    print(f"wrote {a.out}")
    if a.gif:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.out, "-vf",
                        "select='not(mod(n,2))',setpts=N/12/TB,fps=12,scale=960:-1:flags=lanczos,"
                        "split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer",
                        a.gif], check=True)
        print(f"wrote {a.gif}")


if __name__ == "__main__":
    main()
