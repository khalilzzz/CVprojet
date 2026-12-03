# Do generated videos respect the geometry of a camera?

Course project for CSC_51073_EP (Image Analysis and Computer Vision, École polytechnique).

A real video is filmed by a camera in a rigid 3D scene; a generator only learns what such videos
look like. From the physics of a camera we predict three differences, then check them on real /
generated pairs of the same scene with methods of the course implemented by us in numpy:
- P1, rigid scene: the three-view reprojection error is higher in the generated clip
  (Structure-from-Motion lecture: cameras from F, triangulation from two frames, camera DLT in
  RANSAC, reprojection error in a third frame);
- P2, stable texture: the fine texture changes more in the generated clip once the motion is
  compensated by optical flow;
- P3, white sensor noise: the noise of the generated clip has less energy at high frequency
  (Fourier spectrum of the noise residual).

Every error grows with the camera motion, so the clips are compared at equal image motion (SIFT
matches; F by RANSAC and the normalized 8-point algorithm, drawn as epipolar lines). On our 15
pairs, at equal motion, P1 holds in 9 of 12 comparable pairs, P2 in 8 of 11, P3 in 14 of 15, and
no pair goes the other way.

- Report: `report/main.pdf` (LaTeX source `report/main.tex`); study guide in French:
  `report/guide_projet.pdf`
- Code: `src/`, parameters: `configs/`, tests: `tests/`

## 1. Install

Python 3.10 or newer (tested with 3.13 on Windows 11 and Linux).

```bash
python -m pip install -r requirements.txt
python -m pytest -q          # 55 tests on synthetic data, about 1 minute, no video needed
```

`ffmpeg` is not needed separately: `imageio-ffmpeg` brings its own binary.

## 2. Data

The videos are not in the git repository (too large). Put the real clips in
`data/raw/videos/real/` and the generated ones in `data/raw/videos/fake/`, named
`vidN.mp4` and `vidNfake.mp4` (or `vidNfake2.mp4`, `vidNfakeomni.mp4`, ...).

- `python extract.py data/raw/videos/real/vid5.mp4` saves the first frame of a real clip
  (lossless PNG in `data/processed/first_frames/`), to give to an image-to-video generator.
- `data/raw/` is never modified. Normalized copies are written to `data/processed/`: 24 fps,
  short side 1080 px, H.264 CRF 18. A clip is only made smaller, never enlarged, so both clips of a
  pair must be at least 1080p.
- When the frames are read, the first and the last 0.5 s are dropped, since the generator was given
  the real first and last frames; the rest of the clip is kept, without any crop
  (`frames` block of `configs/pipeline.yaml`). Both clips of a pair are cut to the shorter one.

## 3. Demo: real and generated side by side

```bash
python demo.py data/raw/videos/real/vid6.mp4 data/raw/videos/fake/vid6fake.mp4
```

- What it does: every frame of both clips is measured by our code. It writes a
  1920x1080 video to `results/demo/<real>_vs_<fake>.mp4`, then plays it in a window.
- On the frames: the two clips side by side and one method at a time:
  - matched points (red: fit F, grey: rejected) and epipolar lines of F (green);
  - the three-view test with its reprojection errors;
  - the texture change after flow compensation;
  - the noise residual and its spectrum (outside the circle: high frequency).

  Below the frames, a table of 4 values is updated at every frame: image motion, three-view
  error, texture change, high-frequency share.
- Decision at every frame (bottom line, `src/demo/verdict.py`): the three predictions are applied as
  rules, without using the names of the clips. With the frames seen so far, each rule compares the two
  clips at equal image motion and votes for the one that looks generated (larger three-view error,
  larger texture change, smaller high-frequency share). A rule does not vote when the gap is under
  5 %, when the motions overlap on less than 30 % of the frames, or with fewer than 24 frames. The
  clip named by at least two rules is framed in orange, so you see whether the decision changes while
  the clips play. The last chapter gives the final decision with each ratio and its 95 % interval
  (block bootstrap). It compares two clips of the same scene; it is not a detector.
  Settings in the `verdict` block of `configs/demo.yaml`.
- The medians and the verdict are also written to `results/demo/<real>_vs_<fake>.csv`.
- Time: about 6 min for two 6 s clips at 1080p on 6 CPU processes the first time, and longer for
  longer clips. The measures are then cached in `results/demo/cache/`, and the video is written in
  about 1 min.
- Memory: the demo keeps both clips in colour; two 10 s clips at 1080p take a few GB.
- Keys in the window: `space` pause, `left`/`right` (or `a`/`d`) one frame, `1`-`6` chapter,
  `f` full screen, `q` or `Esc` quit.
- Options:
  - `--no-window`: only write the MP4;
  - `--no-video`: no MP4 and no window, only the verdict in the terminal and the CSV (a few
    seconds once the measures are cached);
  - `--speed 0.5`: fixed slow motion (the default, `auto`, stretches the clip over all
    chapters);
  - `--force`: recompute the measures;
  - `--workers N`: number of processes.
- Chapter list and durations: `configs/demo.yaml`.

## 4. Study of the pairs: do the predictions hold?

```bash
python -m src.eval.pair_study --workers 4
```

- The pairs are listed in `configs/pair_study.yaml` (real, generated); add a line for a new pair.
- Every pair goes through the per-frame measures of the demo (same cache).
- For each measure: median over the frames, generated / real ratio with a 95 % interval
  (moving-block bootstrap of the frames), and the same ratio at equal image motion.
- Then, per measure: in how many pairs the generated clip is higher, lower, or not different,
  and a sign test. The expected direction is higher for the three-view error and the texture
  change, lower for the high-frequency share.
- Output in `results/pair_study/`: `per_pair.csv`, `summary.csv`, `heatmap.png`.
- Memory: a cached clip takes about 25 MB per second of video; use 3 or 4 workers on a 16 GB laptop.

## 5. Other tools

```bash
python -m src.geometry.demo                    # synthetic check of F -> report/figures/geometry_synthetic.png
cd report && latexmk -pdf main.tex             # compile the report (MiKTeX or TeX Live)
```

## 6. Code map

| Path | Content | Course |
|---|---|---|
| `src/geometry/homogeneous.py` | homogeneous coordinates, `[t]x` | EP4 slide 73 |
| `src/geometry/normalization.py` | course and Hartley normalization | EP4 slides 102-104 |
| `src/geometry/ransac.py` | generic RANSAC, adaptive number of rounds, refit on inliers | EP3 slides 100-112 |
| `src/geometry/fundamental.py` | 8-point and normalized 8-point, rank 2, RANSAC estimate of F | EP4 slides 98-104 |
| `src/geometry/errors.py` | algebraic error, Sampson distance (RANSAC residual), epipolar distance | EP4; H&Z eq. 11.9 |
| `src/geometry/multiview.py` | cameras from F, triangulation, camera DLT, three-view error | Session 7 |
| `src/geometry/synthetic.py`, `synth_video.py` | synthetic scenes and clips with known geometry | tests |
| `src/features/video_epipolar.py` | V1: SIFT matches, F, image motion, three-view test | Sessions 3, 4, 7 |
| `src/features/video_temporal.py` | V3: flow warping residual of the fine texture, forward-backward check | Sessions 3, 6 |
| `src/features/image_frequency.py` | I1: noise residual spectrum, high-frequency share | Sessions 1-2 |
| `src/demo/measure.py` | per-frame measures of a clip (shared by the demo and the study), cache | Sessions 1-7 |
| `src/demo/render.py`, `demo.py` | drawing of the demo frames, MP4 and window | |
| `src/demo/verdict.py` | three rules (three-view error, texture, noise) vote at equal motion, 2 of 3 decide; block bootstrap intervals | Sessions 1-2, 3, 6, 7 |
| `src/eval/pair_study.py` | study of the real / generated pairs | |
| `src/data/normalize.py` | normalization of the clips (ffmpeg) | |
| `extract.py` | first frame of a real clip, for image-to-video generation | |

OpenCV is used for SIFT, Farnebäck flow, median filtering and video reading, and in the tests to
check our implementations (`cv2.findFundamentalMat`).

## 7. Layout

```
configs/    parameters (YAML): pipeline.yaml (measures), demo.yaml, pair_study.yaml, geometry.yaml
data/       raw/ (never modified), processed/
report/     LaTeX report, French study guide, figures
src/        data, geometry, features, demo, eval
results/    demo videos and cache, pair study (not versioned)
tests/      unit tests on synthetic data
demo.py     side-by-side demo
extract.py  first frame of a clip for image-to-video generation
```

Seeds are fixed (`seed` in the configs), and every parameter is in a YAML file.
