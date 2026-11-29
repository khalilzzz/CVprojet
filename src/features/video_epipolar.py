# Cours : Session 3 (SIFT, ratio test, RANSAC), Session 4 (Stereo) et Session 7 (SfM) : V1, mouvement image et test à trois vues
"""V1: image motion between frames and the three-view test of the SfM lecture.

For each pair (t, t + delta):
1. SIFT keypoints spread over a grid, matched with the Lowe ratio test (EP3 slide 51)
   and a mutual nearest-neighbour check,
2. F by RANSAC + normalized 8-point algorithm (our implementation, src/geometry): its inliers
   and epipolar lines are drawn on the figures (they meet at the epipole by construction),
3. ``median_flow_px``: median displacement of the matches, the image motion. It is not a cue
   by itself but every other measure depends on it, so real and generated clips are compared
   at equal motion.

For each triplet (t, t + k, t + 2k): the three-view test (Session 7). The points that fit F
between the first two frames are triangulated, the third camera is estimated by DLT in
RANSAC, and ``reproj3_med_px`` is the median reprojection error in the third frame. A rigid
scene seen by a camera reprojects within the localisation noise of the points.

Used frame by frame by the demo and the pair study (src/demo/measure.py).
"""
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


def video_rng(seed: int, video_id: str) -> np.random.Generator:
    """One generator per video, so a result does not depend on the other videos of the run."""
    return np.random.default_rng([int(seed), zlib.crc32(video_id.encode("utf-8"))])


# ---------------------------------------------------------------- features and matching
def select_on_grid(pts: np.ndarray, response: np.ndarray, shape: tuple[int, int],
                   n: int, grid: tuple[int, int]) -> np.ndarray:
    """Indices of at most n keypoints, spread over a grid: best responses of each cell
    first (same quota per cell), then the best remaining ones."""
    if len(pts) <= n:
        return np.arange(len(pts))
    h, w = shape
    gy, gx = grid
    cell = (np.clip((pts[:, 1] * gy / h).astype(int), 0, gy - 1) * gx
            + np.clip((pts[:, 0] * gx / w).astype(int), 0, gx - 1))
    order = np.lexsort((-response, cell))               # by cell, best response first
    cell_sorted = cell[order]
    start = np.r_[0, np.flatnonzero(np.diff(cell_sorted)) + 1]
    rank = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))
    quota = int(np.ceil(n / (gx * gy)))
    keep = order[rank < quota]
    if len(keep) > n:
        keep = keep[np.argsort(-response[keep])[:n]]
    elif len(keep) < n:
        rest = np.setdiff1d(np.arange(len(pts)), keep)
        keep = np.r_[keep, rest[np.argsort(-response[rest])[: n - len(keep)]]]
    return np.sort(keep)


def sift_features(frames: list[np.ndarray], n_features: int, grid=(8, 8)):
    """SIFT keypoints and descriptors of each frame: list of ((N, 2) points, (N, 128) descriptors)."""
    sift = cv2.SIFT_create(nfeatures=0)
    out = []
    for f in frames:
        kp = sift.detect(f, None)
        if not kp:
            out.append((np.zeros((0, 2)), np.zeros((0, 128), np.float32)))
            continue
        pts = np.array([k.pt for k in kp], dtype=float)
        resp = np.array([k.response for k in kp])
        keep = select_on_grid(pts, resp, f.shape[:2], n_features, tuple(grid))
        kp, des = sift.compute(f, [kp[i] for i in keep])
        pts = np.array([k.pt for k in kp], dtype=float).reshape(-1, 2)
        out.append((pts, des if des is not None else np.zeros((0, 128), np.float32)))
    return out


def match_descriptors(des1: np.ndarray, des2: np.ndarray, ratio: float,
                      mutual: bool = True) -> np.ndarray:
    """Nearest-neighbour matching in descriptor space (EP3 slides 48-51).

    A match (i, j) is kept if j is the nearest neighbour of i, if d1 < ratio * d2
    (Lowe ratio test), and, when ``mutual``, if i is also the nearest neighbour of j.
    The nearest neighbours come from OpenCV's brute-force matcher (exact, L2).
    Returns (M, 2) index pairs.
    """
    if len(des1) < 2 or len(des2) < 2:
        return np.zeros((0, 2), dtype=int)
    a, b = np.ascontiguousarray(des1, np.float32), np.ascontiguousarray(des2, np.float32)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(a, b, k=2)
    fwd = np.array([(m.queryIdx, m.trainIdx, m.distance, n.distance) for m, n in knn])
    keep = fwd[:, 2] < ratio * fwd[:, 3]
    i, j = fwd[:, 0].astype(int), fwd[:, 1].astype(int)
    if mutual:
        back = np.full(len(b), -1)
        for m in bf.match(b, a):
            back[m.queryIdx] = m.trainIdx
        keep &= back[j] == i
    return np.stack([i[keep], j[keep]], axis=1)


# ---------------------------------------------------------------- one pair of frames
def pair_stats(x: np.ndarray, xp: np.ndarray, shape, rng, cfg: dict):
    """One frame pair: F by RANSAC (for the figures) and the image motion.
    Returns (row, F or None, F inlier mask)."""
    n = len(x)
    row = dict(n_matches=n, valid=False)
    if n < cfg["min_matches"]:
        return row, None, np.zeros(n, dtype=bool)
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
def triplet_stats(feats, i: int, k: int, shape, rng, cfg: dict) -> dict | None:
    """Three-view test on frames (i, i + k, i + 2k), see src/geometry/multiview.py.

    Points are followed over the three frames through their keypoint in the middle frame.
    F of the first two frames comes from our RANSAC; the points that fit it are
    triangulated, the third camera is estimated, and the reprojection error is measured.
    """
    m = cfg["matching"]
    (p1, d1), (p2, d2), (p3, d3) = feats[i], feats[i + k], feats[i + 2 * k]
    m12 = match_descriptors(d1, d2, m["ratio"], m.get("mutual", True))
    m23 = match_descriptors(d2, d3, m["ratio"], m.get("mutual", True))
    if len(m12) < cfg["min_matches"] or len(m23) < cfg["min_matches"]:
        return None
    fc = cfg["fundamental"]
    x1, x2 = p1[m12[:, 0]], p2[m12[:, 1]]
    F, mask, _ = estimate_F_ransac(x1, x2, rng, img_shapes=(shape, shape),
                                   normalization=fc["normalization"],
                                   threshold_px=fc["threshold_px"], p=fc["p"],
                                   max_iters=fc["max_iters"])
    if F is None:
        return None
    to3 = dict(zip(m23[:, 0].tolist(), m23[:, 1].tolist()))      # keypoint of frame 2 -> frame 3
    keep = [j for j in np.flatnonzero(mask) if int(m12[j, 1]) in to3]
    if len(keep) < 12:
        return None
    a1, a2 = x1[keep], x2[keep]
    a3 = p3[[to3[int(m12[j, 1])] for j in keep]]
    tv = cfg["three_view"]
    out = three_view_error(F, a1, a2, a3, rng, threshold_px=tv["threshold_px"],
                           max_iters=tv["max_iters"])
    if out is None:
        return None
    out["median_flow_px"] = float(0.5 * (np.median(np.linalg.norm(a2 - a1, axis=1))
                                         + np.median(np.linalg.norm(a3 - a2, axis=1))))
    return out


# ---------------------------------------------------------------- one clip
def three_view_table(frames: list[np.ndarray], video_id: str, cfg: dict, seed: int = 0) -> pd.DataFrame:
    """Three-view test on the triplets (t, t + k, t + 2k) of a list of grayscale frames, for
    every gap k of ``cfg["v1"]["three_view"]["gaps"]``, one triplet every ``stride`` frames.
    Used on the synthetic clips (tests/test_synth_measures.py): the growth of the error with k
    sees a slowly deforming scene and not a blur."""
    v1 = cfg["v1"]
    rng = video_rng(seed, video_id)
    m, tv = v1["matching"], v1["three_view"]
    feats = sift_features(frames, m["n_features"], m.get("grid", (8, 8)))
    rows = []
    for gap in tv["gaps"]:
        for t in range(0, len(frames) - 2 * gap, tv["stride"]):
            out = triplet_stats(feats, t, gap, frames[0].shape, rng, v1)
            rows.append(dict(video=video_id, delta=gap, t=t, valid=out is not None) | (out or {}))
    return pd.DataFrame(rows).reindex(columns=TRIPLET_COLUMNS)
