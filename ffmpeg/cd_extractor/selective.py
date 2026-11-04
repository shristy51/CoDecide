"""Selective decoding: per-GOP temporal stop and macroblock mask.

A decision for GOP g is ``(f_stop, mask)``:

  f_stop  last frame offset in the GOP to decode (0 = I-frame only). With
          strict_temporal_stop (the setting used in the paper) every non-I slice
          past f_stop is skipped, so the decoder emits exactly f_stop + 1 frames
          for that GOP.
  mask    (mb_h, mb_w) uint8, constant over the GOP. Macroblocks with mask > 0 are
          reconstructed normally. The others are entropy-decoded (their MVs, NZC
          and MB type are still exported) but not reconstructed: the co-located
          16x16 block of the first reference frame is copied instead. I-frames are
          always reconstructed in full.

Every GOP of the video needs a decision. Decisions are streamed to the decoder
through a named pipe as ``b"SDP1" + int32 gop_idx, f_stop, n_mb`` followed by
the ``n_mb`` mask bytes in row-major order.
"""
from __future__ import annotations

import os
import struct
import tempfile
import threading
from typing import Iterator

import numpy as np

from . import CDExtractor

MAGIC = b"SDP1"


def pack_decision(gop_idx: int, f_stop: int, mask: np.ndarray) -> bytes:
    mb = np.ascontiguousarray(mask, dtype=np.uint8).ravel(order="C")
    return MAGIC + struct.pack("<iii", int(gop_idx), int(f_stop), mb.size) + mb.tobytes()


def selective_decode(video_path: str, decisions: dict, gop: int = 250,
                     strict_temporal_stop: bool = True,
                     wait_timeout_ms: int = 60000) -> Iterator[tuple[int, object]]:
    """Decode ``video_path`` under per-GOP decisions; yield (frame_idx, frame).

    decisions: {gop_idx: (f_stop, mask)} for every GOP, mask (mb_h, mb_w).
    frame is a BGR uint8 array. GOPs are assumed to start every ``gop`` frames
    (fixed-GOP encoding), so frame_idx = gop_idx * gop + offset.
    """
    tmpd = tempfile.mkdtemp(prefix="cd_decision_")
    fifo = os.path.join(tmpd, "decisions.fifo")
    os.mkfifo(fifo)

    def writer():
        try:
            with open(fifo, "wb") as fp:    # unblocks once the decoder opens the pipe
                for gi in sorted(decisions):
                    f_stop, mask = decisions[gi]
                    fp.write(pack_decision(gi, f_stop, mask))
                    fp.flush()
        except BrokenPipeError:             # caller stopped reading early
            pass

    wt = threading.Thread(target=writer, daemon=True)
    wt.start()

    ext = CDExtractor(video_path, decode_frames=True)
    ext.configure_selective_decode(
        enabled=True, decision_pipe=fifo, wait_for_masks=True,
        mask_wait_timeout_ms=wait_timeout_ms, gop_size=gop,
        strict_temporal_stop=strict_temporal_stop)
    gi, off = -1, 0
    try:
        with ext:
            for fd in ext:
                if fd.meta.frame_type == "I":
                    gi, off = gi + 1, 0
                yield gi * gop + off, fd.frame
                off += 1
    finally:
        wt.join(timeout=1.0)
        try:
            os.remove(fifo)
            os.rmdir(tmpd)
        except OSError:
            pass
