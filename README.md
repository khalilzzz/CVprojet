# Do generated videos respect the geometry of a camera?

Course project for CSC_51073_EP (Image Analysis and Computer Vision, École polytechnique).

We film or collect real clips, generate clips of the same scenes with image-to-video
generators (from the first frame of the real clip), and compare each real / generated pair
with methods of the course implemented by us in numpy:
- the three-view test of the Structure-from-Motion lecture (triangulation from two frames,
  camera DLT in RANSAC, reprojection error in a third frame);
- the image motion between frames (SIFT matches; F by RANSAC and the normalized 8-point
  algorithm, drawn as epipolar lines);
- temporal coherence by optical flow (fine texture that changes after motion compensation);
- the share of the noise energy at high frequency (Fourier spectrum of the noise residual).

- Report: `report/main.pdf` (LaTeX source `report/main.tex`); study guide in French:
  `report/guide_projet.pdf`
- Code: `src/`, parameters: `configs/`, tests: `tests/`

## 1. Install

Python 3.10 or newer (tested with 3.13 on Windows 11 and Linux).

```bash
python -m pip install -r requirements.txt
python -m pytest -q          # 54 tests on synthetic data, about 1 minute, no video needed
```

`ffmpeg` is not needed separately: `imageio-ffmpeg` brings its own binary.

## 2. Data

The videos are not in the git repository (too large). Put the real clips in
`data/raw/videos/real/` and the generated ones in `data/raw/videos/fake/`, named
`vidN.mp4` and `vidNfake.mp4` (or `vidNfake2.mp4`, `vidNfakeomni.mp4`, ...).

- `python extract.py data/raw/videos/real/vid5.mp4` saves the first frame of a real clip
  (lossless PNG in `data/processed/first_frames/`), to give to an image-to-video generator.
- `data/raw/` is never modified. Normalized copies are written to `data/processed/`: 24 fps,
  same short side for both clips (1080 px in the demo and the study), H.264 CRF 18.

## 3. Demo: real and generated side by side

```bash
python demo.py data/raw/videos/real/vid6.mp4 data/raw/videos/fake/vid6fake.mp4 --short-side 1080
```

- What it does: every frame of both clips is measured by our code. It writes a
  1920x1080 video to `results/demo/<real>_vs_<fake>_1080p.mp4`, then plays it in a window.
- On the frames: the two clips side by side and one method at a time:
  - V1: matched points (red: fit F, grey: rejected) and epipolar lines of F (green);
  - the three-view test with its reprojection errors;
  - V3: the texture change after flow compensation;
  - I1: the noise residual and its spectrum (outside the circle: high frequency).

  Below the frames, a table of 4 values is updated at every frame: image motion, three-view
  error, V3 texture change, I1 high-frequency share.
- Verdict (last chapter, `src/demo/verdict.py`): the three-view error of the two clips is compared
  at equal image motion (log-linear fit on the frames, 95 % interval by block bootstrap). It says
  whether the generated clip agrees less with a real camera, the real one does, there is no
  measurable difference, or the motions of the two clips are too different to compare. V3 and I1
  are shown as agreeing or not. It compares two clips of the same scene; it is not a detector.
  Settings in the `verdict` block of `configs/demo.yaml`.
- The medians and the verdict are also written to `results/demo/<real>_vs_<fake>_1080p.csv`.
- Time: about 6 min for two 6 s clips at 1080p on 6 CPU processes the first time. The measures
  are then cached in `results/demo/cache/`, and the video is written in about 1 min.
- Keys in the window: `space` pause, `left`/`right` (or `a`/`d`) one frame, `1`-`6` chapter,
  `f` full screen, `q` or `Esc` quit.
- Options:
  - `--short-side 1080`: keep 1080p (both clips must be at least 1080p); without it, 720p;
  - `--no-window`: only write the MP4;
  - `--no-video`: no MP4 and no window, only the verdict in the terminal and the CSV (a few
    seconds once the measures are cached);
  - `--speed 0.5`: fixed slow motion (the default, `auto`, stretches the clip over all
    chapters);
  - `--force`: recompute the measures;
  - `--workers N`: number of processes.
- Chapter list and durations: `configs/demo.yaml`.

## 4. Study of the pairs: which measure differs, and in which direction?

```bash
python -m src.eval.pair_study --workers 4
```

- The pairs are listed in `configs/pair_study.yaml` (real, generated); add a line for a new pair.
- Every pair goes through the per-frame measures of the demo, at 1080p (same cache).
- For each measure: median over the frames, generated / real ratio with a 95 % interval
  (moving-block bootstrap of the frames), and the same ratio at equal image motion.
- Then, per measure: in how many pairs the generated clip is higher, lower, or not different,
  and a sign test.
- Output in `results/pair_study/`: `per_pair.csv`, `summary.csv`, `heatmap.png`.
- Memory: a cached clip takes about 140 MB; use few workers on a laptop.

## 5. Other tools

```bash
python -m src.geometry.demo                    # synthetic check of F -> results/figures/geometry_synthetic.png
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
| `src/demo/verdict.py` | comparison of two clips at equal motion, block bootstrap | Session 7 |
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
results/    demo videos and cache, pair study, figures (not versioned)
tests/      unit tests on synthetic data
demo.py     side-by-side demo
extract.py  first frame of a clip for image-to-video generation
```

Seeds are fixed (`seed` in the configs), and every parameter is in a YAML file.
