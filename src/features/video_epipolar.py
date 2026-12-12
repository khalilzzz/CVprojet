# Cours : Session 3 (SIFT, ratio test, RANSAC), Session 4 (Stereo) et Session 7 (SfM) : V1, mouvement image et test à trois vues
"""we made this file for V1. it follows points between frames and uses them for two things.
the first one is the image motion. we find the same SIFT points in frames t - 10 and t and take how
far they moved, the median in pixels. it does not show a fake by itself, but every error grows when
the camera moves more and generated cameras often move less, so we always need it to compare two
clips fairly. on the same matches we estimate F with RANSAC and the normalized 8-point algorithm,
and the demo draws its epipolar lines, which all meet at the epipole by construction.
the second one is the three-view test of session 7. points followed over three frames are
triangulated from the first two, the camera of the third frame is estimated by DLT, and
reproj3_med_px is how far the 3D points land from where they are seen in the third frame. a real
camera in a still scene gives a small error, the noise of the points, while a deforming scene does
not. the demo and the pair study call these functions frame by frame through src/demo/measure.py"""
from __future__ import annotations

import zlib

import cv2
import numpy as np
import pandas as pd

from src.geometry.fundamental import estimate_F_ransac
from src.geometry.multiview import three_view_error

CODE_VERSION = "v1-2026-11-30a"     # part of the cache key of the demo measures
TRIPLET_COLUMNS = ["video", "delta", "t", "valid", "n_tracks", "reproj3_med_px", "reproj3_q90_px",
                   "reproj3_inlier_ratio", "reproj12_med_px", "median_flow_px"]


# one random generator per video, so the random draws of one video do not depend on the others
def video_rng(seed: int, video_id: str) -> np.random.Generator:
    return np.random.default_rng([int(seed), zlib.crc32(video_id.encode("utf-8"))])


# ---------------------------------------------------------------- features and matching
# picks at most n keypoints spread over a grid of cells: the same quota of best points in
# every cell first, then the best remaining ones
# without this, all the points would sit on the most textured area and F would be poorly constrained
def select_on_grid(pts: np.ndarray, response: np.ndarray, shape: tuple[int, int],
                   n: int, grid: tuple[int, int]) -> np.ndarray:
    if len(pts) <= n:
        return np.arange(len(pts))
    h, w = shape
    gy, gx = grid
    cell = (np.clip((pts[:, 1] * gy / h).astype(int), 0, gy - 1) * gx
            + np.clip((pts[:, 0] * gx / w).astype(int), 0, gx - 1))     # cell number of each point
    order = np.lexsort((-response, cell))               # by cell, best response first
    cell_sorted = cell[order]
    start = np.r_[0, np.flatnonzero(np.diff(cell_sorted)) + 1]          # first point of each cell
    rank = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))   # rank inside its cell
    quota = int(np.ceil(n / (gx * gy)))
    keep = order[rank < quota]
    if len(keep) > n:
        keep = keep[np.argsort(-response[keep])[:n]]
    elif len(keep) < n:                                 # some cells were poor: fill with the best others
        rest = np.setdiff1d(np.arange(len(pts)), keep)
        keep = np.r_[keep, rest[np.argsort(-response[rest])[: n - len(keep)]]]
    return np.sort(keep)


# sift keypoints and descriptors of each frame, spread over the grid
# returns, for each frame, the positions of its points and their 128-number descriptors
def sift_features(frames: list[np.ndarray], n_features: int, grid=(8, 8)):
    sift = cv2.SIFT_create(nfeatures=0)
    out = []
    for f in frames:
        kp = sift.detect(f, None)
        if not kp:
            out.append((np.zeros((0, 2)), np.zeros((0, 128), np.float32)))   # flat frame: no point
            continue
        pts = np.array([k.pt for k in kp], dtype=float)
        resp = np.array([k.response for k in kp])
        keep = select_on_grid(pts, resp, f.shape[:2], n_features, tuple(grid))
        kp, des = sift.compute(f, [kp[i] for i in keep])                    # descriptors of the kept points only
        pts = np.array([k.pt for k in kp], dtype=float).reshape(-1, 2)
        out.append((pts, des if des is not None else np.zeros((0, 128), np.float32)))
    return out


# matches the descriptors of two frames as on EP3 slides 48 to 51, and returns pairs of indices,
# i in frame 1 and j in frame 2. a match is kept if j is the nearest neighbour of i and clearly
# better than the second one, which is the lowe ratio test d1 < ratio * d2, and if i is also the
# nearest neighbour of j, which is the mutual check
def match_descriptors(des1: np.ndarray, des2: np.ndarray, ratio: float,
                      mutual: bool = True) -> np.ndarray:
    if len(des1) < 2 or len(des2) < 2:
        return np.zeros((0, 2), dtype=int)
    a, b = np.ascontiguousarray(des1, np.float32), np.ascontiguousarray(des2, np.float32)
    bf = cv2.BFMatcher(cv2.NORM_L2)                     # exact nearest neighbours
    knn = bf.knnMatch(a, b, k=2)                        # the two nearest neighbours of each point of frame 1
    fwd = np.array([(m.queryIdx, m.trainIdx, m.distance, n.distance) for m, n in knn])
    keep = fwd[:, 2] < ratio * fwd[:, 3]                # lowe ratio test
    i, j = fwd[:, 0].astype(int), fwd[:, 1].astype(int)
    if mutual:
        back = np.full(len(b), -1)
        for m in bf.match(b, a):                        # nearest neighbour of each point of frame 2
            back[m.queryIdx] = m.trainIdx
        keep &= back[j] == i
    return np.stack([i[keep], j[keep]], axis=1)


# ---------------------------------------------------------------- one pair of frames
# one pair of frames: F by ransac, which the demo draws, and the image motion, which is the median
# displacement of the matches. it returns the numbers, F or none, and the matches that fit F
def pair_stats(x: np.ndarray, xp: np.ndarray, shape, rng, cfg: dict):
    n = len(x)
    row = dict(n_matches=n, valid=False)
    if n < cfg["min_matches"]:
        return row, None, np.zeros(n, dtype=bool)       # too few matches to say anything
    fc = cfg["fundamental"]
    F, mask, _ = estimate_F_ransac(x, xp, rng, img_shapes=(shape, shape),
                                   normalization=fc["normalization"],
                                   threshold_px=fc["threshold_px"], p=fc["p"],
                                   max_iters=fc["max_iters"])
    if F is None or mask.sum() < 8:
        return row, None, np.zeros(n, dtype=bool)
    row.update(valid=True, median_flow_px=float(np.median(np.linalg.norm(xp - x, axis=1))))
    return row, F, mask


# ---------------------------------------------------------------- three frames
# follows points over three frames. f1, f2 and f3 hold the points and descriptors of the frames and
# c is the v1 config. we match frames 1-2 and 2-3, estimate F of frames 1-2 with our ransac, and keep
# the matches that fit F and whose point in frame 2 also has a match in frame 3. it returns F and the
# positions a1, a2, a3 of the followed points, or none when there are fewer than 12 of them
def follow_three_views(f1, f2, f3, shape, rng, c: dict):
    m = c["matching"]
    (p1, d1), (p2, d2), (p3, d3) = f1, f2, f3
    m12 = match_descriptors(d1, d2, m["ratio"], m.get("mutual", True))
    m23 = match_descriptors(d2, d3, m["ratio"], m.get("mutual", True))
    if len(m12) < c["min_matches"] or len(m23) < c["min_matches"]:
        return None
    fc = c["fundamental"]
    x1, x2 = p1[m12[:, 0]], p2[m12[:, 1]]
    F, mask, _ = estimate_F_ransac(x1, x2, rng, img_shapes=(shape, shape),
                                   normalization=fc["normalization"],
                                   threshold_px=fc["threshold_px"], p=fc["p"],
                                   max_iters=fc["max_iters"])
    if F is None:
        return None
    to3 = dict(zip(m23[:, 0].tolist(), m23[:, 1].tolist()))      # keypoint of frame 2 -> frame 3
    keep = [j for j in np.flatnonzero(mask) if int(m12[j, 1]) in to3]   # fit F and are also seen in frame 3
    if len(keep) < 12:
        return None
    a3 = p3[[to3[int(m12[j, 1])] for j in keep]]
    return F, x1[keep], x2[keep], a3


# three-view test on frames i, i + k and i + 2k, the maths are in src/geometry/multiview.py
# the followed points are triangulated from the first two frames, the third camera is estimated
# and the reprojection error is measured. returns a dict of numbers, or none when it fails
def triplet_stats(feats, i: int, k: int, shape, rng, cfg: dict) -> dict | None:
    tracks = follow_three_views(feats[i], feats[i + k], feats[i + 2 * k], shape, rng, cfg)
    if tracks is None:
        return None
    F, a1, a2, a3 = tracks
    tv = cfg["three_view"]
    out = three_view_error(F, a1, a2, a3, rng, threshold_px=tv["threshold_px"],
                           max_iters=tv["max_iters"])
    if out is None:
        return None
    out["median_flow_px"] = float(0.5 * (np.median(np.linalg.norm(a2 - a1, axis=1))
                                         + np.median(np.linalg.norm(a3 - a2, axis=1))))   # motion of these points
    return out


# ---------------------------------------------------------------- one clip
# three-view test on all the triplets t, t + k, t + 2k of a list of grayscale frames, for every
# gap k of cfg["v1"]["three_view"]["gaps"], one triplet every `stride` frames
# tests/test_synth_measures.py uses it on the synthetic clips: the growth of the error with k sees
# a slowly deforming scene and not a blur
def three_view_table(frames: list[np.ndarray], video_id: str, cfg: dict, seed: int = 0) -> pd.DataFrame:
    v1 = cfg["v1"]
    rng = video_rng(seed, video_id)
    m, tv = v1["matching"], v1["three_view"]
    feats = sift_features(frames, m["n_features"], m.get("grid", (8, 8)))   # sift once for all the triplets
    rows = []
    for gap in tv["gaps"]:
        for t in range(0, len(frames) - 2 * gap, tv["stride"]):
            out = triplet_stats(feats, t, gap, frames[0].shape, rng, v1)
            rows.append(dict(video=video_id, delta=gap, t=t, valid=out is not None) | (out or {}))
    return pd.DataFrame(rows).reindex(columns=TRIPLET_COLUMNS)
