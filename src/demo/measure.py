# Cours : Sessions 1-7 : mesures image par image pour la démo (V1 mouvement et droites épipolaires, test à trois vues, V3 flot, I1 spectre)
"""we made this file to measure a clip frame by frame. it is the heart of the project: the demo draws
what it measures, and the pair study compares the numbers of a real and a generated clip.
for every frame t we compute four things:
- V1, sessions 3 and 4: SIFT matches between frames t - 10 and t, F with our RANSAC and normalized
  8-point algorithm, and the image motion. the demo draws the matches and the epipolar lines
- three views, session 7: points followed over t - 24, t - 12 and t, triangulated from the first
  two frames, the camera of the third found by DLT in RANSAC, and the reprojection error. it uses
  the same steps and the same random draws as video_epipolar.triplet_stats, but keeps the points so
  that the demo can draw them
- V3, session 6: the optical flow between t - 1 and t, and how much the fine texture changes once
  the motion is compensated
- I1, sessions 1 and 2: the share of the noise energy at high frequency in frame t
the slow part is SIFT, RANSAC and the flow, about 1 s per frame at 1080p. it runs on several
processes and the result is saved in results/demo/cache/, so a clip is never measured twice"""
from __future__ import annotations

import hashlib
import json
import pickle
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.features import image_frequency as i1
from src.features import video_epipolar as v1
from src.features import video_temporal as v3
from src.geometry.fundamental import estimate_F_ransac
from src.geometry.multiview import (cameras_from_F, estimate_camera_ransac, project,
                                    reprojection_error, triangulate)
from src.utils.config import REPO_ROOT

CODE_VERSION = "demo-2026-11-30a"           # part of the cache key, change it to force new measures
CACHE = REPO_ROOT / "results" / "demo" / "cache"
NAN = float("nan")


# ---------------------------------------------------------------- reading
# reads the colour frames of a normalized clip and returns them with the fps. it drops the first
# skip_s seconds and the last skip_end_s seconds because the generator was given the real first and
# last frames, so the clip is almost a copy of the real one there. it keeps at most duration_s
# seconds, the whole clip when duration_s is empty, and can crop the top and the bottom the same
# way for every clip when a generator puts a watermark there
def read_clip(path: Path, frames_cfg: dict) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    skip = int(round(frames_cfg.get("skip_s", 0.0) * fps))                  # frames to drop at the start
    n_max = int(round((frames_cfg.get("duration_s") or 1e6) * fps))          # frames to keep
    out, i = [], 0
    while len(out) < n_max:
        ok, f = cap.read()
        if not ok:
            break                                                           # end of the file
        if i >= skip:
            h = f.shape[0]
            out.append(f[int(round(frames_cfg.get("crop_top", 0.0) * h)):
                         h - int(round(frames_cfg.get("crop_bottom", 0.0) * h))])
        i += 1
    cap.release()
    end = int(round(frames_cfg.get("skip_end_s", 0.0) * fps))               # frames to drop at the end
    if end:
        out = out[:-end]
    if not out:
        raise ValueError(f"no frame read from {path}")
    return out, fps


# ---------------------------------------------------------------- three views, with the points
# three-view test of session 7 on three frames, like video_epipolar.triplet_stats but keeping
# the points so that the demo can draw them. f1, f2 and f3 hold the points and descriptors of the
# three frames and c is the v1 config. it returns the followed points a1, a2 and a3, where the 3D
# points land in frame 3, the errors and their median, or none when there are too few points
def three_view_points(f1, f2, f3, shape, rng: np.random.Generator, c: dict) -> dict | None:
    m = c["matching"]
    (p1, d1), (p2, d2), (p3, d3) = f1, f2, f3
    m12 = v1.match_descriptors(d1, d2, m["ratio"], m.get("mutual", True))
    m23 = v1.match_descriptors(d2, d3, m["ratio"], m.get("mutual", True))
    if len(m12) < c["min_matches"] or len(m23) < c["min_matches"]:
        return None
    fc = c["fundamental"]
    x1, x2 = p1[m12[:, 0]], p2[m12[:, 1]]
    F, mask, _ = estimate_F_ransac(x1, x2, rng, img_shapes=(shape, shape),
                                   normalization=fc["normalization"], threshold_px=fc["threshold_px"],
                                   p=fc["p"], max_iters=fc["max_iters"])
    if F is None:
        return None
    to3 = dict(zip(m23[:, 0].tolist(), m23[:, 1].tolist()))                 # point of frame 2 -> point of frame 3
    keep = [j for j in np.flatnonzero(mask) if int(m12[j, 1]) in to3]       # fit F and seen in the three frames
    if len(keep) < 12:
        return None
    a1, a2 = x1[keep], x2[keep]
    a3 = p3[[to3[int(m12[j, 1])] for j in keep]]
    P1, P2 = cameras_from_F(F)                                              # two cameras from F
    X = triangulate(P1, P2, a1, a2)                                         # 3D points from frames 1 and 2
    tv = c["three_view"]
    M, inl, _ = estimate_camera_ransac(X, a3, rng, threshold_px=tv["threshold_px"],
                                       max_iters=tv["max_iters"])           # camera of frame 3
    if M is None or inl.sum() < 6:
        return None
    err = reprojection_error(M, X, a3)                                      # the measure, in pixels
    return dict(a1=a1.astype(np.float32), a2=a2.astype(np.float32), a3=a3.astype(np.float32),
                proj=project(M, X).astype(np.float32), err=err.astype(np.float32), inliers=inl,
                err_med=float(np.median(err)))


# ---------------------------------------------------------------- one chunk of frames
# random generator of one frame of one video, so a frame always gets the same random draws
# whatever process or chunk computes it
def _frame_rng(seed: int, video_id: str, t: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), zlib.crc32(video_id.encode("utf-8")), int(t)])


# measures frames start to end - 1 of one clip, this is what one process runs. grays holds the
# frames from offset to end - 1, and the frames before start are only there because the measures
# of frame t need frames t - 1, t - 10, t - 12 and t - 24
def measure_chunk(args) -> list[dict]:
    video_id, start, end, offset, grays, cfg = args
    c1, d = cfg["v1"], cfg["demo"]
    gap, k = int(d["v1_gap"]), int(d["three_view_gap"])                    # 10 and 12 frames
    mc = c1["matching"]
    feats = v1.sift_features(grays, mc["n_features"], mc.get("grid", (8, 8)))   # sift once per frame
    out = []
    for t in range(start, end):
        lt = t - offset                                                     # position of frame t in grays
        g = grays[lt]
        rng = _frame_rng(cfg["seed"], video_id, t)
        m: dict = dict(t=t)
        if lt >= gap:                                                    # V1, two views
            (p1, d1), (p2, d2) = feats[lt - gap], feats[lt]
            mm = v1.match_descriptors(d1, d2, mc["ratio"], mc.get("mutual", True))
            x, xp = p1[mm[:, 0]], p2[mm[:, 1]]
            row, F, mask = v1.pair_stats(x, xp, g.shape, rng, c1)
            m["v1"] = dict(x=x.astype(np.float32), xp=xp.astype(np.float32), mask=mask, F=F, row=row)
        if lt >= 2 * k:                                                  # session 7, three views
            m["tv"] = three_view_points(feats[lt - 2 * k], feats[lt - k], feats[lt], g.shape, rng, c1)
        m["i1"] = i1.frame_hf_ratio(g, cfg["i1"])[0]                     # I1, this frame
        if lt >= 1:                                                      # V3, frames t-1 and t
            a = grays[lt - 1]
            hres, ok, _ = v3.residual_map(a, g)
            half = (g.shape[1] // 2, g.shape[0] // 2)                    # maps kept at half size for the drawing
            m["v3"] = dict(stats=v3.pair_stats(a, g),
                           hres=cv2.resize(np.clip(hres * (255 / 25), 0, 255).astype(np.uint8), half,
                                           interpolation=cv2.INTER_AREA),
                           bad=cv2.resize((~ok).astype(np.uint8) * 255, half,
                                          interpolation=cv2.INTER_AREA))
        out.append(m)
    return out


# ---------------------------------------------------------------- spectrum shown in the demo
# for the drawing only: the log spectrum of the noise averaged over the frames seen so far, as a
# small 200 x 200 image on which the demo draws the circle f = 0.25
def i1_series(grays: list[np.ndarray], c: dict) -> list[dict]:
    acc, out = None, []
    for n, g in enumerate(grays, start=1):
        logp = i1.frame_hf_ratio(g, c)[1]
        acc = logp if acc is None else acc + logp
        avg = acc / n                                                     # running mean of the spectra
        lo, hi = np.percentile(avg, [5, 99.5])                            # contrast stretch
        img = np.clip((avg - lo) / max(hi - lo, 1e-6), 0, 1)
        out.append(dict(inset=cv2.resize((img * 255).astype(np.uint8), (200, 200),
                                         interpolation=cv2.INTER_AREA)))
    return out


# ---------------------------------------------------------------- whole clips, cached
# name of the cache file of a clip: it changes when the clip file, the number of frames, the
# settings or the code version change, so an old result is never reused by mistake
def _key(path: Path, video_id: str, n: int, cfg: dict) -> str:
    st = Path(path).stat()
    blob = json.dumps(dict(id=video_id, size=st.st_size, mtime=int(st.st_mtime), n=n,
                           cfg={k: cfg[k] for k in ("seed", "frames", "v1", "i1", "demo")},
                           code=[CODE_VERSION, v1.CODE_VERSION, v3.CODE_VERSION, i1.CODE_VERSION]),
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


# measures whole clips, from the cache when possible, otherwise on `workers` processes
# each clip is given as its id, its normalized file and its grayscale frames. for each id it
# returns the measures of every frame and the spectra drawn by the demo
def measure_clips(clips: list[tuple[str, Path, list[np.ndarray]]], cfg: dict, workers: int = 6,
                  force: bool = False, log=print) -> dict[str, dict]:
    d = cfg["demo"]
    need = max(int(d["v1_gap"]), 2 * int(d["three_view_gap"]), 1)          # frames needed before a chunk
    results, tasks, keys = {}, [], {}
    CACHE.mkdir(parents=True, exist_ok=True)
    for vid, path, grays in clips:
        keys[vid] = CACHE / f"{vid}_{_key(path, vid, len(grays), cfg)}.pkl"
        if keys[vid].exists() and not force:
            results[vid] = pickle.loads(keys[vid].read_bytes())             # already measured
            log(f"[measure] {vid}: {len(grays)} frames from cache")
            continue
        n_chunks = max(1, workers // max(1, len(clips)))                     # split the clip between the processes
        bounds = np.linspace(0, len(grays), n_chunks + 1).round().astype(int)
        for s, e in zip(bounds[:-1], bounds[1:]):
            if e > s:
                off = max(0, s - need)
                tasks.append((vid, int(s), int(e), off, grays[off:e], cfg))
    if tasks:
        log(f"[measure] {len(tasks)} chunks of frames on {workers} processes "
            f"(SIFT, RANSAC, flow: about 1 s per frame and per clip)")
        per: dict[str, list] = {}
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for (vid, *_), res in zip(tasks, ex.map(measure_chunk, tasks)):
                    per.setdefault(vid, []).extend(res)
                    log(f"[measure] {vid}: frames up to {res[-1]['t']} done")
        else:
            for task in tasks:
                per.setdefault(task[0], []).extend(measure_chunk(task))
        for vid, path, grays in clips:
            if vid not in per:
                continue
            frames = sorted(per[vid], key=lambda m: m["t"])                  # put the chunks back in order
            res = dict(frames=frames, i1=i1_series(grays, cfg["i1"]))
            keys[vid].write_bytes(pickle.dumps(res, protocol=pickle.HIGHEST_PROTOCOL))   # save to the cache
            results[vid] = res
    return results


# ---------------------------------------------------------------- indicator series
# for every frame, the median of the values seen so far, ignoring the frames that were not measured
def _running_median(v: np.ndarray) -> np.ndarray:
    out = np.full(len(v), NAN)
    for t in range(len(v)):
        w = v[: t + 1]
        w = w[np.isfinite(w)]
        if len(w):
            out[t] = float(np.median(w))
    return out


# reads a value deep inside the dict of a frame, and gives nan when the frame was not measured
def _get(m: dict, *path):
    for p in path:
        if m is None:
            return NAN
        m = m.get(p) if isinstance(m, dict) else None
    return NAN if m is None else float(m)


# the four values of the table of the demo, with their label, the chapter where they are
# highlighted and their number of decimals. each one is measured on every frame and shown as the
# median of the frames seen so far
INDICATORS = [
    ("v1_motion", "Mouvement de la caméra entre t−10 et t (px)", "v1", 1),
    ("tv_err", "Erreur à trois vues (px)", "tv", 3),
    ("v3_hf", "Changement de texture après compensation", "v3", 3),
    ("i1_hf", "Part du bruit en haute fréquence", "i1", 3),
]


# turns the measures of a clip into one curve per value, together with its running median
def indicator_series(res: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    fr = res["frames"]
    raw = {
        "v1_motion": [_get(m.get("v1"), "row", "median_flow_px") for m in fr],
        "tv_err": [_get(m.get("tv"), "err_med") for m in fr],
        "v3_hf": [_get(m.get("v3"), "stats", "v3_hf_res_norm") for m in fr],
        "i1_hf": [m.get("i1", NAN) for m in fr],
    }
    out = {}
    for key, *_ in INDICATORS:
        curve = np.asarray(raw[key], float)
        out[key] = (curve, _running_median(curve))
    return out
