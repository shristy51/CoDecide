# CoDecide

Code for **CoDecide: Content-Adaptive Video Decoding for High-Throughput Video
Analytics** (WACV 2027).
[[arXiv]](https://arxiv.org/abs/2611.06455)

CoDecide decides which frames of an H.264 video are worth decoding, using only
the compressed bitstream. A small student network reads motion vectors, residual
coefficient counts and macroblock types after entropy decoding, and predicts
where new content appears. Only those frames are decoded (and only the active
macroblocks are reconstructed), a detector runs on them, and its boxes are
propagated to the skipped frames with the codec's motion vectors. The student is
trained without labels, from a frozen DINOv2 novelty teacher.

## Install

```bash
conda create -n codecide python=3.11 && conda activate codecide
pip install -r requirements.txt
bash ffmpeg/build.sh          # patched FFmpeg + the cd_extractor binding
```

The detector weights (YOLO11x) are downloaded by Ultralytics on first use.

## Run on your videos

CoDecide reads the H.264 bitstream, so encode your videos with a fixed GOP and
no B-frames first (any source format works):

```bash
ffmpeg -i input.mov -c:v libx264 -preset superfast -crf 21 -bf 0 \
    -g 250 -keyint_min 250 -sc_threshold 0 \
    -x264-params no-scenecut=1:open-gop=0:keyint=250:min-keyint=250 \
    -pix_fmt yuv420p -an my_videos/clip.mp4

python scripts/run.py --ckpt checkpoints/codecide_virat_heldout.pt \
    --videos my_videos/ --thr 0.6 --out results/run --half
```

For every video this writes per-frame boxes (`<video>.boxes.jsonl`) and a summary
with the fraction of frames sent to the detector and the fraction decoded. A
higher `--thr` decodes fewer frames. `--classes` restricts the detector (COCO
ids), `--no-spatial` reconstructs full frames.

The three checkpoints are the leave-one-dataset-out students of the paper, each
trained on two of VIRAT, MEVA and ShanghaiTech. Any of them can be used on new
footage.

### Choosing the threshold

`--thr` trades decoding for recall. To pick it for a new camera, run the student
on some of its footage at several thresholds and take the one that meets your
decode budget. This needs no labels:

```bash
python scripts/run_selection.py --ckpt checkpoints/codecide_virat_heldout.pt \
    --videos my_videos/ --thr 0.5,0.6,0.7,0.8,0.9 --out work/sweep
# one line per threshold, e.g. on VIRAT:  thr 0.62: Sel 0.0096  Dec 0.2941
# (Sel: fraction of frames detected, Dec: fraction decoded)
```

The paper calibrates each held-out dataset this way (VIRAT 0.62, MEVA 0.55,
ShanghaiTech 0.90).

## Train on your own videos

```bash
python scripts/pick_training_gops.py list --videos mycam=/data/mycam --sample 2000 \
    --out work/candidates.txt                        # candidate GOPs
python scripts/build_training_data.py --gops work/candidates.txt \
    --videos mycam=/data/mycam --out-dir work/train_gops       # teacher labels (GPU)
python scripts/pick_training_gops.py pick --gops work/candidates.txt \
    --labels work/train_gops --out work/train_gops.txt          # novel + empty GOPs
python scripts/build_training_data.py --gops work/train_gops.txt \
    --out-dir work/train_gops --pack work/train_cache.pt
python scripts/train.py --cache work/train_cache.pt --holdout none --out work/
```

`--holdout <dataset>` holds one dataset out and reports novelty metrics on it
after every epoch (explained at the top of `scripts/train.py`). The teacher takes
about a minute per GOP; see `data/README.md` for compute times.

## Repository

```
ffmpeg/          patched FFmpeg: compressed-domain extraction and selective decoding
codecide/        features, teacher, student model, training targets, inference, propagation
scripts/         run.py, render.py, run_selection.py, train.py, build_training_data.py,
                 pick_training_gops.py, dense_detect.py, benchmark.py
eval/            od.py: moving-object recall against dense detection
data/            training GOP list, evaluation clip lists, data README
checkpoints/     the three paper students
```

## Reproduce the paper

**Training data and training** (see `data/README.md` for the data):

```bash
python scripts/build_training_data.py --gops data/train_gops.txt \
    --videos virat=/data/VIRAT --videos meva=/data/MEVA \
    --videos shanghaitech=/data/ShanghaiTech --out-dir work/train_gops
python scripts/build_training_data.py --gops data/train_gops.txt \
    --out-dir work/train_gops --pack data/train_cache.pt
for d in virat meva shanghaitech; do
    python scripts/train.py --cache data/train_cache.pt --holdout $d --out checkpoints/
done
```

Each run trains on the other two datasets and writes
`checkpoints/codecide_<dataset>_heldout.pt`.

**Object detection (OD) on a held-out dataset**, here VIRAT:

```bash
python scripts/dense_detect.py --videos /data/VIRAT --clips data/eval_virat.txt \
    --out work/dense/virat --imgsz 1024 --half
python scripts/run_selection.py --ckpt checkpoints/codecide_virat_heldout.pt \
    --videos /data/VIRAT --clips data/eval_virat.txt --thr 0.62 --out work/sel --name virat
python eval/od.py --videos /data/VIRAT --clips data/eval_virat.txt \
    --dense work/dense/virat --classes 2,5,7 --sel work/sel/virat_thr0.62.json \
    --mv-cache work/mv/virat
```

Settings per dataset, and what `eval/od.py` prints with the released checkpoints:

| Dataset | `--thr` | `--classes` | detector `--imgsz` | `--mv-fp16` | OD | Sel | Dec |
|---|---|---|---|---|---|---|---|
| VIRAT | 0.62 | 2,5,7 (vehicles) | 1024 | no | 0.783 | 0.96% | 29.4% |
| MEVA | 0.55 | 2,5,7 (vehicles) | 1024 | yes | 0.784 | 0.67% | 15.6% |
| ShanghaiTech | 0.90 | 0 (person) | 960 | yes | 0.597 | 1.87% | 45.5% |

OD is the recall of moving objects relative to dense detection, Sel the fraction
of frames sent to the detector and Dec the fraction decoded. `--mv-fp16` sets how
the motion-field cache is stored; the paper's MEVA and ShanghaiTech caches were
fp16, which moves OD by about 0.002.

### Component latency

`scripts/benchmark.py` times every stage of the pipeline on its own and reports
seconds per 1000 frames, for CoDecide and for two reference pipelines (Dense:
decode and detect every frame; Filter: decode every frame, detect on CoDecide's
frames, propagate):

```bash
python scripts/benchmark.py --ckpt checkpoints/codecide_virat_heldout.pt \
    --videos /data/VIRAT --clips data/eval_virat.txt --thr 0.62 \
    --classes 0,1,2,3,5,7 --out work/bench_virat.json
```

The absolute times depend on the CPU, GPU and disk, so expect different numbers
on your machine. What carries over is how the time splits across the stages.
For reference, on one RTX 2000 Ada (YOLO11x, fp32, imgsz 1024), 10 VIRAT clips
and the 107 ShanghaiTech test clips:

| Stage (s / 1000 frames) | VIRAT | ShanghaiTech |
|---|---|---|
| entropy decode | 0.52 | 0.23 |
| student | 0.20 | 0.13 |
| selective decode | 1.21 | 0.30 |
| detector on selected frames | 0.33 | 0.70 |
| MV propagation | 0.80 | 0.20 |
| **CoDecide total** | **3.06** | **1.56** |
| full decode (Filter, Dense) | 4.67 | 0.69 |
| detector on every frame (Dense) | 37.8 | 37.2 |

Decode times are the best of `--reps` runs (default 3). The dense detector is not
run on every frame; its cost is the measured per-frame detector time times the
number of frames.

## Examples

<p align="center">
  <img src="assets/example_virat.gif" width="800" alt="A car enters (VIRAT)"><br>
  <em>A car enters (VIRAT)</em><br><br>
  <img src="assets/example_virat_2.gif" width="800" alt="A person walks in (VIRAT)"><br>
  <em>A person walks in (VIRAT)</em><br><br>
  <img src="assets/example_sh.gif" width="800" alt="A cyclist and two pedestrians enter (ShanghaiTech)"><br>
  <em>A cyclist and two pedestrians enter (ShanghaiTech)</em><br><br>
  <img src="assets/example_meva.gif" width="560" alt="A person walks out from behind a wall (MEVA)"><br>
  <em>A person walks out from behind a wall (MEVA)</em>
</p>

Left: what CoDecide decodes. The red frame marks a frame the student found novel
and sent to the detector, with its novelty map in red; dimmed frames are never
decoded. Right: detections on the novel frames and I-frames, propagated to all
other frames with motion vectors. Bottom: the GOP, the part that is decoded and
the novel frames. Made with `scripts/run.py` and `scripts/render.py`, with
`--thr` 0.62 (VIRAT car), 0.8 (VIRAT person), 0.90 (ShanghaiTech) and 0.7 (MEVA). Between
detections the boxes are only shifted along the motion vectors: their size is not
updated, so they can lag objects that move fast or away from the camera.

## Citation

```bibtex
@inproceedings{shah2027codecide,
  title     = {CoDecide: Content-Adaptive Video Decoding for High-Throughput Video Analytics},
  author    = {Shah, Shristy and Moeslund, Thomas B. and Nasrollahi, Kamal},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

The paper is also on arXiv: [arXiv:2611.06455](https://arxiv.org/abs/2611.06455).
