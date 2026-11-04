"""Box matching and moving-object recall."""
from __future__ import annotations


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match(dets, gts, thr):
    """Greedy matching in descending score order at IoU >= thr.

    dets: [[x1,y1,x2,y2,score],...]   gts: [[x1,y1,x2,y2,...],...]
    Returns, per reference box, the score of the detection matched to it (-1 if none).
    """
    used = [False] * len(gts)
    score = [-1.0] * len(gts)
    for i in sorted(range(len(dets)), key=lambda k: -dets[k][4]):
        d = dets[i]
        best_j, best = -1, thr
        for j, g in enumerate(gts):
            if not used[j]:
                v = iou(d, g)
                if v >= best:
                    best, best_j = v, j
        if best_j >= 0:
            used[best_j] = True
            score[best_j] = d[4]
    return score


class Recall:
    """Reference-box recall at an operating score, overall and for moving boxes."""

    def __init__(self):
        self.n = {"all": 0, "moving": 0}
        self.hit = {"all": 0, "moving": 0}

    def add(self, moving, match_score, conf):
        for mov, s in zip(moving, match_score):
            hit = s >= conf
            for k in ("all", "moving") if mov else ("all",):
                self.n[k] += 1
                self.hit[k] += hit

    def value(self, key="moving"):
        return self.hit[key] / max(self.n[key], 1)
