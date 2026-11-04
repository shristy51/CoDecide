"""
cd_extractor — H.264 compressed-domain extractor.

Usage
-----
from cd_extractor import CDExtractor

with CDExtractor("video.mp4", decode_frames=False) as ext:
    for fd in ext:
        fd.frame         # (H,W,3) uint8 BGR, None when decode_frames=False
        fd.mvs           # (N,10) int32 motion vectors (mv-extractor layout)
        fd.heatmap       # (mb_h,mb_w) uint8 macroblock type: 0=skip, 1=intra, 2=inter
        fd.nzc_map       # (mb_h,mb_w) uint16 non-zero coefficients per macroblock
        fd.residual_map  # (mb_h,mb_w) residual energy per macroblock
        fd.meta          # FrameMeta (frame_type, size, MB counts, QP stats)

Selective decoding (per-GOP temporal stop and macroblock mask): see selective.py.
"""

import ctypes
import os
from collections import namedtuple
from typing import Iterator, Optional



# ------------------------------------------------------------------ #
#  Pre-load patched FFmpeg libs so the C extension finds them
# ------------------------------------------------------------------ #
_FFMPEG_ROOT = os.environ.get(
    "FFMPEG_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "FFmpeg"))
)

def _load_patched_libs():
    """Load patched FFmpeg shared libs with RTLD_GLOBAL so the extension finds them."""
    order = ["libavutil", "libswresample", "libavcodec", "libavformat", "libswscale"]
    for name in order:
        lib_dir = os.path.join(_FFMPEG_ROOT, name)
        so = os.path.join(lib_dir, f"{name}.so")
        if os.path.exists(so):
            ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)

_load_patched_libs()

from cd_extractor.cdcap import CDCap  # noqa: E402 — must come after lib pre-load


# ------------------------------------------------------------------ #
#  Public types
# ------------------------------------------------------------------ #

FrameMeta = namedtuple("FrameMeta", [
    "frame_type",   # str: 'I', 'P', or 'B'
    "width",
    "height",
    "pkt_size",
    "intra_mbs",
    "inter_mbs",
    "skip_mbs",
    "total_nzc",
    "qp_mean",      # float, -1.0 when unavailable
    "qp_min",       # int,   -1   when unavailable
    "qp_max",       # int,   -1   when unavailable
])

FrameData = namedtuple("FrameData", ["frame", "mvs", "heatmap", "nzc_map", "residual_map", "meta"])


# ------------------------------------------------------------------ #
#  CDExtractor
# ------------------------------------------------------------------ #

class CDExtractor:
    """
    Iterate over an H.264 video yielding compressed-domain signals per frame.

    Parameters
    ----------
    path : str
        Path to the H.264 video file.
    decode_frames : bool
        When True  (default) each iteration yields a BGR frame ndarray.
        When False the frame field is None and pixel reconstruction is
        skipped entirely inside the FFmpeg decoder — faster for pure
        feature extraction.
    """

    def __init__(self, path: str, decode_frames: bool = True,
                 frame_threads: bool = False):
        self._path = path
        self._decode_frames = decode_frames
        self._frame_threads = frame_threads
        self._selective_decode = False
        self._decision_pipe = ""
        self._wait_for_masks = False
        self._mask_wait_timeout_ms = 0
        self._gop_size = 30
        self._strict_temporal_stop = False
        self._cap: Optional[CDCap] = None

    def configure_selective_decode(
        self,
        enabled: bool,
        decision_pipe: str = "",
        wait_for_masks: bool = False,
        mask_wait_timeout_ms: int = 0,
        gop_size: int = 30,
        strict_temporal_stop: bool = False,
    ) -> None:
        self._selective_decode = bool(enabled)
        self._decision_pipe = decision_pipe or ""
        self._wait_for_masks = bool(wait_for_masks)
        self._mask_wait_timeout_ms = int(mask_wait_timeout_ms)
        self._gop_size = int(gop_size)
        self._strict_temporal_stop = bool(strict_temporal_stop)

    def open(self):
        cap = CDCap()
        cap.set_decode_frames(self._decode_frames)
        cap.set_frame_threads(self._frame_threads)
        cap.set_selective_decode(self._selective_decode)
        cap.set_decision_pipe(self._decision_pipe)
        cap.set_wait_for_masks(self._wait_for_masks)
        cap.set_mask_wait_timeout_ms(self._mask_wait_timeout_ms)
        cap.set_gop_size(self._gop_size)
        cap.set_strict_temporal_stop(self._strict_temporal_stop)
        if not cap.open(self._path):
            raise RuntimeError(f"CDExtractor: could not open '{self._path}'")
        self._cap = cap

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.close()

    def __iter__(self) -> Iterator[FrameData]:
        if self._cap is None:
            raise RuntimeError("CDExtractor: call open() or use as context manager first.")
        while True:
            ret, frame, mvs, heatmap, nzc_map, residual_map, raw_meta = self._cap.read()
            if not ret:
                break
            meta = FrameMeta(*raw_meta)
            yield FrameData(frame=frame, mvs=mvs, heatmap=heatmap,
                            nzc_map=nzc_map, residual_map=residual_map, meta=meta)

    # ---------------------------------------------------------------- #
    #  Convenience: read all frames into memory
    # ---------------------------------------------------------------- #

    def read_all(self) -> list:
        """Return a list of FrameData for every frame in the video."""
        return list(self)


from .selective import selective_decode, pack_decision  # noqa: E402,F401
