"""Label-free novelty teacher (frozen DINOv2 ViT-L/14 with registers).

For every P-frame of a GOP the teacher gives two 24x24 maps:

  presence  L7 motion region R: patches whose layer-7 token has no close match
            (1 - max cos > R_THR) anywhere in the I-frame, accumulated over the
            last WINDOW frames.
  novelty   per object blob, the fraction of its patches that find no partner
            in the memory. Blobs are connected components of the patches in R
            that layer 15 separates from the static background of the same frame
            (this drops shadows and uncovered background). Each blob of at least
            MIN_BLOB patches is re-embedded from a crop around its path, its moving
            patches are isolated by same-position layer-7 change vs the I-frame,
            and their layer-23 tokens are matched one-to-one (Hungarian) against
            the crops of all memory frames. Unmatched = cost >= MATCH_THR.

Bank-on-decode: a frame whose blob scores above FLAG_THR is added to the memory,
so the object is matched from then on and fires once. The memory holds only the
I-frame at the start of each GOP.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment

IMG = 336                 # DINOv2 input side -> 24x24 patch grid
LAYERS = (7, 15, 23)
R_THR = 0.08              # layer-7 change defining the motion region
OBJ_THR = 0.20            # layer-15 distance from static background for object patches
MATCH_THR = 0.35          # layer-23 match cost (1 - cos) counted as unmatched
FLAG_THR = 0.40           # blob novelty above this fires (and banks the frame)
FG_THR = 0.15             # same-position layer-7 change isolating the mover in a crop
MIN_BLOB = 3              # smallest blob (patches) that is scored
WINDOW = 6                # frames accumulated into the motion region

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


class NoveltyTeacher:
    def __init__(self, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        local = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main")
        if os.path.isdir(local):
            self.model = torch.hub.load(local, "dinov2_vitl14_reg", source="local", trust_repo=True)
        else:
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_reg", trust_repo=True)
        self.model = self.model.to(self.device).eval()
        self.G = IMG // 14
        self._mean = torch.tensor(_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(_STD, device=self.device).view(1, 3, 1, 1)
        self._frames: dict = {}
        self._video = None
        self._tok_cache: dict = {}
        self._crop_cache: dict = {}
        self._H, self._W = 1080, 1920

    # ---- frames and embeddings ------------------------------------------------------
    def _load_gop(self, video, start, count):
        """Decode `count` frames from `start` in one sequential pass."""
        self._frames, self._video = {}, video
        cap = cv2.VideoCapture(video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for f in range(start, start + count):
            ok, bgr = cap.read()
            if not ok:
                break
            self._frames[f] = bgr
        cap.release()

    def _bgr(self, video, frame):
        if self._video == video and frame in self._frames:
            return self._frames[frame]
        cap = cv2.VideoCapture(video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, bgr = cap.read()
        cap.release()
        return bgr if ok else None

    def _embed(self, rgb):
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255
        x = (F.interpolate(x, size=(IMG, IMG), mode="bicubic", align_corners=False) - self._mean) / self._std
        with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.float16,
                                             enabled=self.device.type == "cuda"):
            outs = self.model.get_intermediate_layers(x, n=list(LAYERS), norm=True)
        return {l: F.normalize(o[0].float(), dim=-1) for l, o in zip(LAYERS, outs)}

    def tokens(self, video, frame):
        """{layer: (G*G, D) normalised patch tokens} of a full frame."""
        key = (video, frame)
        if key in self._tok_cache:
            return self._tok_cache[key]
        bgr = self._bgr(video, frame)
        if bgr is None:
            return None
        d = self._embed(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if len(self._tok_cache) > 300:
            self._tok_cache.clear()
        self._tok_cache[key] = d
        return d

    def _crop_tokens(self, video, frame, box):
        key = (video, frame, box)
        if key in self._crop_cache:
            return self._crop_cache[key]
        x0, y0, x1, y1 = box
        bgr = self._bgr(video, frame)
        if bgr is None or y1 <= y0 or x1 <= x0:
            return None
        rc = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        if rc.size == 0:
            return None
        d = self._embed(rc)
        if len(self._crop_cache) > 500:
            self._crop_cache.clear()
        self._crop_cache[key] = d
        return d

    # ---- stages ---------------------------------------------------------------------
    def _motion_region(self, video, frame, iframe):
        """Layer-7 motion region R over the last WINDOW frames (bool G*G)."""
        ref = self.tokens(video, iframe)
        if ref is None:
            return None
        R = np.zeros(self.G * self.G, bool)
        for t in range(max(iframe + 1, frame - WINDOW + 1), frame + 1):
            cur = self.tokens(video, t)
            if cur is None:
                continue
            n7 = (1 - (cur[7] @ ref[7].T).max(1).values).clamp(min=0).cpu().numpy()
            R |= (n7 > R_THR)
        return R

    def _object_patches(self, cur, R_idx, nonR_idx):
        """Patches of R that layer 15 separates from the static background."""
        if len(nonR_idx) < 3:
            return []
        objn = (1 - (cur[15][R_idx] @ cur[15][nonR_idx].T).max(1).values).clamp(min=0).cpu().numpy()
        return [R_idx[i] for i in range(len(R_idx)) if objn[i] > OBJ_THR]

    def _crop_box(self, video, gbb, frame, iframe):
        """Pixel crop covering a blob's path since the I-frame."""
        ref = self.tokens(video, iframe)
        G = self.G
        Racc = np.zeros(G * G, bool)
        for t in range(iframe + 1, frame + 1):
            cur = self.tokens(video, t)
            if cur is None:
                continue
            Racc |= ((1 - (cur[7] @ ref[7].T).max(1).values).clamp(min=0).cpu().numpy() > R_THR)
        c0, r0, c1, r1 = gbb
        near = np.zeros((G, G), bool)
        near[max(0, r0 - 2):min(G, r1 + 3), max(0, c0 - 2):min(G, c1 + 3)] = True
        sel = Racc.reshape(G, G) & near
        if sel.sum() < 2:
            sel = near
        ys, xs = np.where(sel)
        H, W = self._H, self._W
        cy = (ys.mean() + .5) * H / G
        cx = (xs.mean() + .5) * W / G
        half = max(max((ys.max() - ys.min() + 1) * H / G,
                       (xs.max() - xs.min() + 1) * W / G) * 1.3, 90)
        return (int(max(0, cx - half)), int(max(0, cy - half)),
                int(min(W, cx + half)), int(min(H, cy + half)))

    def _blob_novelty(self, video, box, frame, memory):
        """Fraction of the blob's moving patches with no layer-23 partner in memory."""
        cur = self._crop_tokens(video, frame, box)
        ifr = self._crop_tokens(video, memory[0], box)
        if cur is None or ifr is None:
            return 0.0
        G = self.G
        ii, jj = np.mgrid[0:G, 0:G]
        border = ((ii < 1) | (ii >= G - 1) | (jj < 1) | (jj >= G - 1)).ravel()
        samepos = (1 - (cur[7] * ifr[7]).sum(-1)).clamp(min=0).cpu().numpy()
        mover = np.where((samepos > FG_THR) & (~border))[0]
        if len(mover) < 2:
            return 0.0
        mem = [e for e in (self._crop_tokens(video, mf, box) for mf in memory) if e is not None]
        if not mem:
            return 0.0
        refcat = torch.cat([e[23] for e in mem], 0)
        cost = (1 - (cur[23][mover] @ refcat.T)).cpu().numpy()
        r, c = linear_sum_assignment(cost)
        return float((cost[r, c] >= MATCH_THR).mean())

    def _frame_maps(self, video, frame, iframe, memory):
        """One P-frame -> (novelty G x G, presence G x G, fired)."""
        G = self.G
        R = self._motion_region(video, frame, iframe)
        presence = (R.reshape(G, G).astype(np.uint8) if R is not None
                    else np.zeros((G, G), np.uint8))
        nov = np.zeros((G, G), np.float32)
        if R is None:
            return nov, presence, False
        R_idx, nonR_idx = np.where(R)[0], np.where(~R)[0]
        if len(R_idx) < 3 or len(nonR_idx) < 3:
            return nov, presence, False
        cur = self.tokens(video, frame)
        if cur is None:
            return nov, presence, False
        objmask = np.zeros((G, G), bool)
        for p in self._object_patches(cur, R_idx, nonR_idx):
            objmask[p // G, p % G] = True
        lab, n = label(objmask)
        fired = False
        for k in range(1, n + 1):
            ys, xs = np.where(lab == k)
            if len(ys) < MIN_BLOB:
                continue
            box = self._crop_box(video, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
                                 frame, iframe)
            rf = self._blob_novelty(video, box, frame, memory)
            nov[ys, xs] = rf
            if rf > FLAG_THR:
                fired = True
        return nov, presence, fired

    # ---- public ---------------------------------------------------------------------
    def gop_labels(self, video, keyframe, gop=250):
        """Teacher maps for the gop - 1 P-frames after `keyframe`.

        Returns (novelty (P,24,24) float16, presence (P,24,24) uint8, banked (P,) bool),
        or None if the keyframe cannot be read.
        """
        G, P = self.G, gop - 1
        self._load_gop(video, keyframe, gop)
        ibgr = self._bgr(video, keyframe)
        if ibgr is None:
            return None
        self._H, self._W = ibgr.shape[0], ibgr.shape[1]
        nov = np.zeros((P, G, G), np.float16)
        pres = np.zeros((P, G, G), np.uint8)
        banked = np.zeros(P, bool)
        memory = [keyframe]
        for pos in range(P):
            f = keyframe + 1 + pos
            m, s, fired = self._frame_maps(video, f, keyframe, memory)
            nov[pos] = m.astype(np.float16)
            pres[pos] = s
            if fired:
                memory.append(f)
                banked[pos] = True
        self.clear_cache()
        return nov, pres, banked

    def clear_cache(self):
        self._tok_cache.clear()
        self._crop_cache.clear()
        self._frames, self._video = {}, None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
