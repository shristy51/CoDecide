"""Forward-only motion-vector box propagation.

The detector runs only on anchor frames (each GOP's I-frame plus the frames the
student selects). Every other frame gets its boxes by advancing the previous
frame's boxes one step forward along the codec motion field. A box is dropped
once more than ``EXIT_OUT_FRAC`` of its area has left the frame.

This is the propagator behind every number in the paper, with the experimental
options that were off in those runs removed.

Motion fields
-------------
``mv_fields(video)`` returns one dict per frame with the forward displacement of
each macroblock from frame t-1 to t: ``src_x, src_y`` (block position in t-1)
and ``dx, dy`` (pixels). They come from the entropy-only pass of the patched
decoder (the same vectors FFmpeg exports with ``+export_mvs``) and can be cached
per video. The paper's VIRAT caches are fp32, its MEVA and ShanghaiTech caches
fp16 (``compact=True``); use the same setting to reproduce the logs bit for bit.
"""
from __future__ import annotations

import math
import os

import numpy as np

FG_MIN_MAG = 0.5        # px/frame; slower blocks are background
EXIT_OUT_FRAC = 0.6     # drop a box once this fraction of it is outside the frame

VEL_COST_W = 0.15       # weight of velocity disagreement in block-to-box assignment
VEL_SMOOTH = 0.5        # EMA on per-box velocity
VEL_GATE_ABS = 2.0      # a block is assignable to a box only if its motion is within
VEL_GATE_REL = 1.5      #   max(ABS, REL * box speed) of the box's velocity
COAST_MIN_SPEED = 1.0   # px/frame; a box without blocks that moved faster coasts
COAST_DECAY = 0.9       # velocity kept per coasted frame
SHARE_IOU_MIN = 0.30    # a starved box inherits an overlapping co-mover's motion
SHARE_FG_FRAC = 0.60    #   only if this fraction of its interior is moving
REACQ_DIAG_MULT = 1.5   # a box with no block inside borrows the nearest moving block
REACQ_MAX_PX = 40.0     #   within min(REACQ_MAX_PX, REACQ_DIAG_MULT * diagonal)

_KEYS = ("src_x", "src_y", "dst_x", "dst_y", "dx", "dy", "w", "h")   # older caches
_KEYS_COMPACT = ("src_x", "src_y", "dx", "dy")


# --------------------------------------------------------------------------- #
#  motion fields                                                              #
# --------------------------------------------------------------------------- #
def extract_mv_fields(video_path, n_frames):
    """Per-frame motion fields from the bitstream; fields[t] is t-1 -> t."""
    from cd_extractor import CDExtractor
    from .features import mv_field

    fields = []
    with CDExtractor(str(video_path), decode_frames=False) as ext:
        for fd in ext:
            if len(fields) >= n_frames:
                break
            fields.append(mv_field(fd.mvs))
    empty = {k: np.empty(0, np.float32) for k in _KEYS_COMPACT}
    return fields + [empty] * (n_frames - len(fields))


def _save_fields(path, fields, compact):
    counts = np.array([len(f.get("dx", [])) if f else 0 for f in fields], np.int64)
    data = {"counts": counts, "n": np.int64(len(fields))}
    keys = _KEYS_COMPACT
    dtype = np.float16 if compact else np.float32
    for k in keys:
        parts = [np.asarray(f.get(k, []), dtype) if f else np.empty(0, dtype) for f in fields]
        data[k] = np.concatenate(parts) if parts else np.empty(0, dtype)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp.{os.getpid()}.npz"
    np.savez(tmp, **data)
    os.replace(tmp, path)


def _load_fields(path):
    z = np.load(path)
    counts = z["counts"]
    n = int(z["n"])
    offs = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    keys = _KEYS if "dst_x" in z.files else _KEYS_COMPACT
    arrs = {k: z[k].astype(np.float32, copy=False) for k in keys}
    return [{k: arrs[k][offs[t]:offs[t + 1]] for k in keys} for t in range(n)]


def mv_fields(video_path, n_frames, cache_dir=None, compact=False, vid=None):
    """Motion fields for the first ``n_frames``, cached under ``cache_dir``.

    With compact=True the fields are fp16-rounded whether or not they come from
    the cache, so a first run and a cached run give the same result.
    """
    if cache_dir is None:
        fields = extract_mv_fields(video_path, n_frames)
        return _round16(fields) if compact else fields
    if vid is None:
        vid = os.path.splitext(os.path.basename(video_path))[0]
    path = os.path.join(cache_dir, f"{vid}.npz")
    if os.path.exists(path):
        try:
            fields = _load_fields(path)
            if len(fields) >= n_frames:
                return fields[:n_frames]
        except Exception:
            pass
    fields = extract_mv_fields(video_path, n_frames)
    if not os.path.exists(path):                             # never overwrite a cache file
        try:
            _save_fields(path, fields, compact)
        except Exception:
            pass
    return _round16(fields) if compact else fields


def _round16(fields):
    return [{k: v.astype(np.float16).astype(np.float32) for k, v in f.items()} for f in fields]


# --------------------------------------------------------------------------- #
#  box geometry                                                               #
# --------------------------------------------------------------------------- #
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def step_box(box, ddx, ddy):
    """Translate a box [x1,y1,x2,y2,cls,score] by (ddx, ddy)."""
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    cx = 0.5 * (x1 + x2) + ddx
    cy = 0.5 * (y1 + y2) + ddy
    hw = max(1.0, 0.5 * (x2 - x1))
    hh = max(1.0, 0.5 * (y2 - y1))
    return [cx - hw, cy - hh, cx + hw, cy + hh, int(box[4]), float(box[5])]


def visible_frac(box, W, H):
    """Fraction of the box area inside the [0, W] x [0, H] frame."""
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if area <= 0:
        return 0.0
    ix = max(0.0, min(x2, W) - max(x1, 0.0))
    iy = max(0.0, min(y2, H) - max(y1, 0.0))
    return (ix * iy) / area


def clamp_box(box, W, H):
    x1 = min(max(float(box[0]), 0.0), W)
    y1 = min(max(float(box[1]), 0.0), H)
    x2 = min(max(float(box[2]), 0.0), W)
    y2 = min(max(float(box[3]), 0.0), H)
    return [x1, y1, x2, y2, int(box[4]), float(box[5])]


# --------------------------------------------------------------------------- #
#  one propagation step                                                       #
# --------------------------------------------------------------------------- #
def advance_boxes(active, vels, mvf):
    """Advance all active boxes one frame with exclusive block assignment.

    Each moving block goes to the one box that contains it and best explains it
    (distance to the box centre plus agreement with the box's velocity), so two
    boxes that overlap at an anchor follow their own objects once they diverge.
    A box with no blocks inherits the motion of a strongly overlapping co-mover,
    coasts on its velocity if it was moving, borrows the nearest moving block if
    it is smaller than a macroblock, and otherwise holds. Returns (boxes, vels).
    """
    n = len(active)
    if n == 0:
        return [], []

    centers = [((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5) for b in active]
    diags = [max(1.0, math.hypot(b[2] - b[0], b[3] - b[1])) for b in active]

    have_mv = bool(mvf) and len(mvf.get("dx", [])) > 0
    assigned = [[] for _ in range(n)]
    if have_mv:
        px = np.asarray(mvf["src_x"], np.float32)
        py = np.asarray(mvf["src_y"], np.float32)
        dx = np.asarray(mvf["dx"], np.float32)
        dy = np.asarray(mvf["dy"], np.float32)
        mag = np.sqrt(dx * dx + dy * dy)
        fg = mag >= FG_MIN_MAG
        fpx, fpy, fdx, fdy = px[fg], py[fg], dx[fg], dy[fg]
        for j in range(len(dx)):
            if mag[j] < FG_MIN_MAG:
                continue
            bx, by = px[j], py[j]
            best_i, best_c = -1, 1e18
            for i, b in enumerate(active):
                if not (b[0] <= bx <= b[2] and b[1] <= by <= b[3]):
                    continue
                v = vels[i]
                if v is not None:
                    dev = math.hypot(dx[j] - v[0], dy[j] - v[1])
                    spd = math.hypot(v[0], v[1])
                    if dev > max(VEL_GATE_ABS, VEL_GATE_REL * spd):
                        continue
                cx, cy = centers[i]
                c = math.hypot(bx - cx, by - cy) / diags[i]
                if v is not None:
                    c += VEL_COST_W * math.hypot(dx[j] - v[0], dy[j] - v[1])
                if c < best_c:
                    best_c, best_i = c, i
            if best_i >= 0:
                assigned[best_i].append(j)

    own_mv = [None] * n
    for i in range(n):
        a = assigned[i]
        if a:
            own_mv[i] = (float(np.median(dx[a])), float(np.median(dy[a])))

    box_mv = list(own_mv)
    if have_mv:
        for i in range(n):
            if box_mv[i] is not None:
                continue
            b = active[i]
            inside = (px >= b[0]) & (px <= b[2]) & (py >= b[1]) & (py <= b[3])
            tot = int(np.count_nonzero(inside))
            frac_fg = float(np.mean(mag[inside] >= FG_MIN_MAG)) if tot else 0.0
            if frac_fg < SHARE_FG_FRAC:
                continue
            best_j, best_iou = -1, SHARE_IOU_MIN
            for j in range(n):
                if j == i or own_mv[j] is None:
                    continue
                ij = iou(b, active[j])
                if ij >= best_iou:
                    best_iou, best_j = ij, j
            if best_j >= 0:
                box_mv[i] = own_mv[best_j]

    boxes, new_vels = [], []
    for i, (b, v) in enumerate(zip(active, vels)):
        mv = box_mv[i]
        spd = math.hypot(v[0], v[1]) if v is not None else 0.0
        if mv is not None:                          # own or inherited blocks
            mdx, mdy = mv
            newv = (mdx, mdy) if v is None else (
                (1 - VEL_SMOOTH) * v[0] + VEL_SMOOTH * mdx,
                (1 - VEL_SMOOTH) * v[1] + VEL_SMOOTH * mdy)
        elif spd >= COAST_MIN_SPEED:                # no blocks but moving: coast
            mdx, mdy = v[0] * COAST_DECAY, v[1] * COAST_DECAY
            newv = (mdx, mdy)
        else:                                       # reacquire or hold
            got = None
            if have_mv and fpx.size:
                any_inside = bool(np.any(
                    (px >= b[0]) & (px <= b[2]) & (py >= b[1]) & (py <= b[3])))
                if not any_inside:
                    cx, cy = centers[i]
                    R = min(REACQ_MAX_PX, REACQ_DIAG_MULT * diags[i])
                    d2 = (fpx - cx) ** 2 + (fpy - cy) ** 2
                    j = int(np.argmin(d2))
                    if d2[j] <= R * R:
                        cand = (float(fdx[j]), float(fdy[j]))
                        if v is None:
                            got = cand
                        else:
                            dev = math.hypot(cand[0] - v[0], cand[1] - v[1])
                            if dev <= max(VEL_GATE_ABS, VEL_GATE_REL * spd):
                                got = cand
            if got is not None:
                mdx, mdy = got
                newv = got if v is None else (
                    (1 - VEL_SMOOTH) * v[0] + VEL_SMOOTH * got[0],
                    (1 - VEL_SMOOTH) * v[1] + VEL_SMOOTH * got[1])
            else:
                mdx = mdy = 0.0
                newv = (v[0] * 0.5, v[1] * 0.5) if v is not None else None
        boxes.append(step_box(b, mdx, mdy))
        new_vels.append(newv)
    return boxes, new_vels


def propagate_step(active, vels, mvf, W, H):
    """advance_boxes, then clamp to the frame and drop boxes that have left it."""
    stepped, svels = advance_boxes(active, vels, mvf)
    out, out_v = [], []
    for nb, v in zip(stepped, svels):
        nb = clamp_box(nb, W, H)
        if visible_frac(nb, W, H) >= (1.0 - EXIT_OUT_FRAC):
            out.append(nb)
            out_v.append(v)
    return out, out_v
