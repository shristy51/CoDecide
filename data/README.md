# Data

## Videos

Every video is re-encoded to H.264 with a fixed GOP of 250 frames, no B-frames
and one reference frame:

```bash
ffmpeg -i SRC -c:v libx264 -preset superfast -crf 21 -bf 0 \
    -g 250 -keyint_min 250 -sc_threshold 0 \
    -x264-params no-scenecut=1:open-gop=0:keyint=250:min-keyint=250 \
    -pix_fmt yuv420p -an <clip>.mp4
```

The scripts find a clip as `<dir>/<clip>.mp4`, with `<clip>` as in the lists in
this folder. A dataset may span several directories; pass each with `--videos`.

| Dataset | Source | `<clip>` |
|---|---|---|
| [VIRAT Ground 2.0](https://viratdata.org) | `VIRAT_S_*.mp4` | file name without `.mp4` |
| [MEVA](https://mevadata.org) (KF1) | `<clip>.r13.avi` | file name without `.r13.avi` |
| [ShanghaiTech Campus](https://svip-lab.github.io/dataset/campus_dataset.html), training | `training/videos/*.avi` | file name without `.avi` |
| ShanghaiTech Campus, test | `testing/frames/<clip>/*.jpg` | folder name |

The ShanghaiTech test set comes as JPEG frames. We first wrote each folder to a
24 fps video and then re-encoded it as above:

```bash
ffmpeg -framerate 24 -i testing/frames/<clip>/%03d.jpg -c:v libx264 -preset superfast \
    -crf 21 -bf 0 -g 30 -keyint_min 30 -sc_threshold 0 -x264-params no-scenecut=1:open-gop=0 \
    -pix_fmt yuv420p tmp/<clip>.mp4
```

## Compute

Measured on one RTX 2000 Ada (16 GB):

| Step | Time |
|---|---|
| Teacher labels (`build_training_data.py`) | about 1 min per GOP, ~1 day for the 1569 GOPs |
| Training one student (`train.py`, 40 epochs) | ~30 min |
| Selection (`run_selection.py`) | ~25 min for the VIRAT evaluation set |
| Dense detection (`dense_detect.py`, YOLO11x) | ~40 ms per frame |
| OD evaluation (`eval/od.py`) | ~30 min for VIRAT; shard the clip list for MEVA |

## How much data

| Dataset | Training GOPs (videos) | Evaluation clips | Evaluation frames |
|---|---|---|---|
| VIRAT | 322 (126) | 119 (`eval_virat.txt`) | 473,416 |
| MEVA | 736 (220) | 796 (`eval_meva.txt`, clips with moving vehicles) | 7,164,981 |
| ShanghaiTech | 511 (322) | 107 (`eval_shanghaitech.txt`, test split) | 40,791 |
| Total | 1569 (668) | 1022 | 7,679,188 |

Each student trains on the GOPs of two datasets and is evaluated on the clips
of the third, which it has never seen.

## Training data

`train_gops.txt` lists the 1569 GOPs the students were trained on
(`dataset clip keyframe`, in training order). It holds novelty-rich GOPs,
ranked by the teacher's novel-cell count, plus GOPs where the teacher never
fires, from all three datasets. Each leave-one-dataset-out student trains on
the rows of the other two datasets.

Build it in two steps (the first needs a GPU for the DINOv2 teacher and can be
sharded with `--shard i/N`):

```bash
python scripts/build_training_data.py --gops data/train_gops.txt \
    --videos virat=/data/VIRAT --videos meva=/data/MEVA \
    --videos shanghaitech=/data/ShanghaiTech --out-dir work/train_gops

python scripts/build_training_data.py --gops data/train_gops.txt \
    --out-dir work/train_gops --pack data/train_cache.pt
```

`train_cache.pt` holds `X (N,32,4,24,24)` inputs, `Y (N,32,24,24)` teacher
novelty, `S (N,32,24,24)` teacher presence, `names`, `datasets` and
`new_floor = 0.4`.
