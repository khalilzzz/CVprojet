# Do generated videos respect the geometry of a camera?

Course project, Image Analysis and Computer Vision (CSC_51073_EP), École polytechnique.
Khalil Ayadi and Ahmed Marrakchi.

A real video is filmed by a camera in a rigid 3D scene. A video generator only learns what such
videos look like. From the physics of a camera we predict three differences, and we check them on
15 real / generated pairs of the same scene, with the methods of the course implemented by us in
numpy:

1. **Three-view error** (rigid scene): points followed over three frames are triangulated from the
   first two, the camera of the third frame is estimated by DLT inside RANSAC, and the
   reprojection error is measured. Prediction: higher in the generated clip.
2. **Texture change** (stable texture): the fine texture of frame t-1 is brought onto frame t by the
   optical flow, and the part that still changes is measured. Prediction: higher in the generated clip.
3. **High-frequency share of the noise** (sensor noise is white): share of the power spectrum of the
   noise residual above 0.25 cycle/px. Prediction: lower in the generated clip.

Every error grows with the camera motion, so the two clips of a pair are compared at equal image
motion. At 1080p, at equal motion, the generated clip has the higher three-view error in 9 of the 12
comparable pairs, the higher texture change in 8 of 11, and the lower high-frequency share in 10 of
11; no pair goes the other way for the first two. At 720p only the three-view error still separates
the clips.

| What | Where |
|---|---|
| Report (PDF and LaTeX source) | `report/main.pdf`, `report/main.tex` |
| Demo video (15 s, vid6) | made by `python demo.py ...` (section 4.1), sent with the submission |
| Code | `src/`, `demo.py`, `extract.py` |
| All parameters | `configs/*.yaml` |
| Unit tests | `tests/` |

## 1. Install

Python 3.10 or newer. We ran everything with Python 3.13 on Windows 11.

Get the code (clone the repository or unzip the archive of the submission), then:

```bash
cd CVprojet                        # the folder of the code
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate      # Linux, macOS
python -m pip install -r requirements.txt
```

`ffmpeg` is not needed separately: the `imageio-ffmpeg` package brings its own binary.
Versions we used: numpy 2.2.6, scipy 1.16.1, opencv-python 5.0.0, pandas 2.3.1,
matplotlib 3.10.5, pillow 11.3.0, imageio-ffmpeg 0.8.1, PyYAML 6.0.2, pytest 9.1.1.

All commands below are run from the root of the repository.

## 2. Check the code without any video (about 1 min)

```bash
python -m pytest -q              # 57 tests on synthetic data
python -m src.geometry.demo      # our F on a synthetic pair with 30 % wrong matches
```

- The tests build synthetic scenes and clips with a known geometry. They check our
  implementations against the ground truth and against OpenCV: RANSAC (number of draws of the
  course table), 8-point and normalized 8-point algorithms, Sampson distance, cameras from F,
  triangulation, camera DLT, three-view error, the texture and noise measures, the equal-motion
  rules and the statistics of the study.
- The second command prints the number of true matches found and writes
  `report/figures/geometry_synthetic.png`.

## 3. Data

The videos are not in the git repository (685 MB). They are sent with the submission as
`CVprojet_videos.zip`. Unzip it at the root of the repository, so that the clips land in
`data/raw/videos/real/` and `data/raw/videos/fake/`:

```
data/raw/videos/real/vid5.mp4  vid6.mp4  vid8.mp4  ...  vid21.mp4          (13 real clips)
data/raw/videos/fake/vid5fakeomni.mp4  vid5fakeseedance2.mp4  vid6fake.mp4  ...  (15 generated clips)
```

- Real clips: stock footage (Pexels), filmed by a moving camera in a still scene, at least 1080p.
- Generated clips: Gemini Omni or Seedance in image-to-video mode, given the first and the last
  frame of the real clip (sometimes also a frame from the middle) and a prompt that describes the
  same camera motion.
- The 15 pairs are listed in `configs/pair_study.yaml` (`vid5` has two generated clips, and so does
  `vid14`).
- `data/raw/` is only read. Every clip is first normalized the same way and written to
  `data/processed/videos/`: 24 fps, short side 1080 px (never enlarged), H.264 CRF 18, no sound.
- When the frames are read, the first and last 0.5 s are dropped, since the generator was given
  the real first and last frames. Both clips of a pair are cut to the same length.

## 4. Reproduce the results

### 4.1 Demo video on one pair (vid6, Section 10 and Figures 6-7 of the report)

```bash
python demo.py data/raw/videos/real/vid6.mp4 data/raw/videos/fake/vid6fake.mp4
```

- Every frame of both clips is measured by our code. The command writes a 15 s video of
  1920x1080 pixels to `results/demo/vid6_vs_vid6fake.mp4`, the values to
  `results/demo/vid6_vs_vid6fake.csv`, then plays the video in a window.
- On the video: the two clips side by side and one method per chapter, a table with the four values of
  both clips updated at every frame, and the decision of the three rules at the bottom.
- Keys in the window: `space` pause, `left`/`right` (or `a`/`d`) one frame, `1`-`6` chapter,
  `f` full screen, `q` or `Esc` quit.
- Expected end of the terminal output:

  ```
  GENERATED CLIP ACCORDING TO THE THREE RULES: vid6fake
    three-view error: AI = 1.51 x real [1.41; 1.63], motion overlap 80% -> vid6fake
    texture change: AI = 2.00 x real [1.73; 2.46], motion overlap 74% -> vid6fake
    high-frequency share: AI = 0.92 x real [0.91; 0.93], motion overlap 74% -> vid6fake
  ```

- Time: about 5 min the first time on 4 processes, then the measures are cached in
  `results/demo/cache/` and the video is written in about 1 min.
- Options: `--no-window` (only the MP4), `--no-video` (only the verdict and the CSV),
  `--speed 0.5` (fixed slow motion), `--lang fr` (texts in French), `--force` (measure again),
  `--workers N` (number of processes).

### 4.2 Study of the 15 pairs at 1080p (Section 8, Table 2 and Figure 5 of the report)

```bash
python -m src.eval.pair_study --workers 4
```

- For each pair and each measure: median over the frames, generated / real ratio with a 95 %
  interval (moving-block bootstrap of the frames), and the same ratio at equal image motion.
  Then, per measure, the number of pairs where the generated clip is higher, lower or the same.
- Output in `results/pair_study/`: `per_pair.csv`, `summary.csv`, `heatmap.png`.
- Time and memory: about 1 h on our laptop the first time, and the cache takes 5.4 GB. With
  16 GB of RAM, use 3 or 4 processes.
- Expected `summary.csv` (counts at equal motion):

  | Measure | Comparable pairs | Generated higher | Generated lower | Same |
  |---|---|---|---|---|
  | three-view error | 12 | 9 | 0 | 3 |
  | texture change | 11 | 8 | 0 | 3 |
  | high-frequency share | 11 | 1 | 10 | 0 |

  Raw ratios: the generated camera moves less in 10 of 15 pairs, and the high-frequency share is
  lower in 14 of 15.

### 4.3 Stress test at 720p (Section 9, Table 3 of the report)

```bash
python -m src.eval.pair_study --config configs/pair_study_720.yaml --workers 4
```

- Same study with every clip brought down to 720p, written to `results/pair_study_720/`.
  About 35 min the first time, cache 2.6 GB.
- Expected counts at equal motion (12 comparable pairs for each measure): three-view error 9
  higher, 1 lower, 2 same; texture change 5 higher, 3 lower, 4 same; high-frequency share 2 higher,
  9 lower, 1 same.

### 4.4 Figures of the report

```bash
python -m src.eval.report_figures   # after 4.2: equal_motion, texture_vid6, noise_vid6, heatmap, demo frames
python -m src.geometry.demo         # geometry_synthetic.png
cd report && latexmk -pdf main.tex  # compile the report (MiKTeX or TeX Live)
```

The figures are written to `report/figures/`. The script reads the measures from the cache of
4.2, so it takes about 30 s.

## 5. Test on your own pair

```bash
python demo.py path/to/real.mp4 path/to/generated.mp4
```

The method needs two clips of the same still scene (no people or cars crossing), filmed by a
camera that moves, both at least 1080p. A generated clip is easy to get with any image-to-video
generator: `python extract.py path/to/real.mp4` saves the first frame of the real clip as a
lossless PNG in `data/processed/first_frames/`, to give to the generator with a prompt that
describes the camera motion. The rules compare two clips of one scene; they are not a detector
for a single clip.

## 6. Reproducibility

- Every parameter is in a YAML file of `configs/`: `pipeline.yaml` (normalization, frames, SIFT,
  RANSAC, three-view test, noise), `demo.yaml` (frame gaps, chapters, rules), `pair_study.yaml`
  (pairs, bootstrap), and the `_720` versions for the stress test.
- Random draws (RANSAC, bootstrap) use fixed seeds: one generator per clip and per frame, made from
  `seed` in the config, so the result does not depend on the number of processes. With the same
  package versions, the numbers are identical from one run to the next. Another version of OpenCV
  can find slightly different SIFT points and move the ratios a little.
- The measures of a clip are cached in `results/demo/cache/`. The name of a cache file depends on
  the clip file, the number of frames, the settings and a code version, so a stale result is never
  reused. Add `--force` to the demo to measure again.
- The demo, the study and the figures call the same measure code (`src/demo/measure.py`), so they
  give the same numbers.

## 7. Code map

| Path | Content |
|---|---|
| `src/geometry/homogeneous.py` | homogeneous coordinates, cross-product matrix `[t]x` |
| `src/geometry/normalization.py` | normalization of the points (course version and Hartley) |
| `src/geometry/ransac.py` | generic RANSAC, adaptive number of draws, refit on the inliers |
| `src/geometry/fundamental.py` | 8-point and normalized 8-point algorithms, rank 2, RANSAC estimate of F |
| `src/geometry/errors.py` | algebraic error, Sampson distance, epipolar distance |
| `src/geometry/multiview.py` | cameras from F, triangulation, camera DLT, three-view error |
| `src/geometry/synthetic.py`, `synth_video.py` | synthetic scenes and clips with a known geometry (tests) |
| `src/geometry/demo.py` | synthetic check of F, figure of the report |
| `src/features/video_epipolar.py` | SIFT matches, image motion, F, three-view test |
| `src/features/video_temporal.py` | texture change after optical-flow compensation, forward-backward check |
| `src/features/image_frequency.py` | noise residual, power spectrum, high-frequency share |
| `src/data/normalize.py` | normalization of the clips (ffmpeg) |
| `src/demo/measure.py` | per-frame measures of a clip, shared by the demo, the study and the figures; cache |
| `src/demo/verdict.py` | the three rules at equal motion, 2 of 3 decide; bootstrap intervals |
| `src/demo/render.py` | drawing of the demo frames |
| `src/eval/pair_study.py` | study of the real / generated pairs |
| `src/eval/report_figures.py` | figures of the report from the measured pairs |
| `src/utils/config.py` | reading of the YAML files, seeds |
| `demo.py` | side-by-side demo: measures, MP4, window |
| `extract.py` | first frame of a real clip, for image-to-video generation |

OpenCV is used for SIFT, the Farnebäck optical flow, median filtering and video reading, and in the
tests to check our implementations (`cv2.findFundamentalMat`). RANSAC, F, the cameras, the
triangulation, the camera DLT, the equal-motion fit and the bootstrap are ours.

## 8. Layout

```
configs/    parameters (YAML)
data/       raw/ (videos, only read), processed/ (normalized clips)
report/     LaTeX report, figures
src/        geometry, features, data, demo, eval, utils
results/    demo videos, cache, study outputs (not versioned)
tests/      unit tests on synthetic data
demo.py     side-by-side demo
extract.py  first frame of a clip for image-to-video generation
```
