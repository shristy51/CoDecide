# Patched FFmpeg (H.264)

FFmpeg with CoDecide's changes to the H.264 decoder, plus the `cd_extractor`
Python binding. It does two things.

1. **Compressed-domain extraction** (training data and inference input). Entropy
   decoding only, no pixel reconstruction. Per frame it returns the motion
   vectors, the macroblock type map (0 = skip, 1 = intra, 2 = inter) and the
   per-macroblock NZC map.
2. **Selective reconstruction.** Per GOP, a decision `(f_stop, mask)`:
   frames after `f_stop` are not decoded, and in the decoded P-frames only the
   macroblocks in `mask` are reconstructed. The others copy the co-located block
   of the reference frame. I-frames are always reconstructed in full.

The changes to upstream FFmpeg (commit `571dd04ca2`) are in
`codecide_changes.diff`.

## Build

```bash
bash ffmpeg/build.sh
```

## Use

```python
from cd_extractor import CDExtractor, selective_decode

# 1. extraction
with CDExtractor("video.mp4", decode_frames=False) as ext:
    for fd in ext:
        fd.mvs, fd.heatmap, fd.nzc_map      # MVs, MB type, NZC

# 2. selective reconstruction: {gop_idx: (f_stop, mask[mb_h, mb_w])} for every GOP
for frame_idx, frame in selective_decode("video.mp4", decisions, gop=250):
    ...
```

`python ffmpeg/smoke_test.py video.mp4` runs a quick check on any fixed-GOP
H.264 file.
