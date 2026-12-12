# Cours : Session 7 (Structure from Motion) : triangulation, calibration d'une caméra par DLT, erreur de reprojection
"""we made this file for the three-view test, our main geometric measure, built with the tools of the
Structure-from-Motion lecture. two frames are enough to place a point in 3D, so a third frame must
see that point exactly where the 3D scene says it should be. a real camera in a still scene passes
this test up to the noise of the points, a scene that deforms over time does not. for points
followed over three frames:
1. we build two cameras from F, P1 = [I | 0] and P2 = [[e']x F | e'], as in Hartley and Zisserman
   result 9.14
2. we triangulate each point from frames 1 and 2 with the linear DLT
3. we estimate the camera of frame 3 from the 3D-2D pairs inside RANSAC. this is the camera
   calibration of the course: A vec(M) = 0, two equations per point, at least 6 points
4. we measure the reprojection error in frame 3, in pixels
we need no calibration K. the reconstruction is only projective, but that is enough to reproject.
F alone only puts a point on a line while this test puts it on a point, and it still works when
the camera goes straight ahead, where intersecting two epipolar lines would fail"""
from __future__ import annotations

import numpy as np

from .homogeneous import from_h, skew, to_h
from .normalization import T_hartley, apply_T
from .ransac import ransac


# two projective cameras that agree with F: P1 = [I | 0] and P2 = [[e']x F | e']
# e' is the epipole of image 2 (F^T e' = 0), the last left singular vector of F
def cameras_from_F(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    U, _, _ = np.linalg.svd(F)
    e2 = U[:, -1]                                   # epipole of image 2: F^T e' = 0
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([skew(e2) @ F, e2[:, None]])
    return P1, P2


# linear triangulation of N matches x1 <-> x2 seen by cameras P1 and P2
# each view gives two equations, one for x and one for y, so there are 4 equations for the 4
# unknowns of X. we solve them by SVD and return homogeneous 3D points
def triangulate(P1: np.ndarray, P2: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    A = np.stack([x1[:, 0:1] * P1[2] - P1[0], x1[:, 1:2] * P1[2] - P1[1],
                  x2[:, 0:1] * P2[2] - P2[0], x2[:, 1:2] * P2[2] - P2[1]], axis=1)   # one 4 x 4 system per point
    _, _, Vt = np.linalg.svd(A)
    return Vt[:, -1, :]                             # smallest singular vector of each system


# projects homogeneous 3D points with a 3x4 camera P and returns pixels
def project(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):      # points at infinity give inf, handled later
        return from_h(X @ P.T)


# distance in pixels between where the camera P sees the 3D points X and where they really are, x
def reprojection_error(P: np.ndarray, X: np.ndarray, x: np.ndarray) -> np.ndarray:
    e = np.linalg.norm(project(P, X) - x, axis=1)
    return np.where(np.isfinite(e), e, np.inf)                # a point that cannot be projected never fits


# 3x4 camera matrix M from at least 6 pairs of 3D points X and image points x
# each pair gives two equations, as in the camera calibration part of course 7
# the 11 unknowns of M need 6 points; points are normalized first, as for F
def camera_dlt(X: np.ndarray, x: np.ndarray) -> np.ndarray:
    X, x = np.asarray(X, float), np.asarray(x, float)
    if len(X) < 6:
        raise ValueError("the camera DLT needs at least 6 points")
    T = T_hartley(x)                                          # normalize the image points
    xn = apply_T(T, x)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)         # 3D points scaled to norm 1
    z = np.zeros_like(Xn)
    rows_x = np.hstack([-Xn, z, xn[:, 0:1] * Xn])             # equation on x for each point
    rows_y = np.hstack([z, -Xn, xn[:, 1:2] * Xn])             # equation on y for each point
    A = np.vstack([rows_x, rows_y])
    _, _, Vt = np.linalg.svd(A, full_matrices=A.shape[0] < 12)
    M = np.linalg.inv(T) @ Vt[-1].reshape(3, 4)               # undo the normalization
    return M / np.linalg.norm(M)


# robust camera of one frame: ransac with samples of 6 points and the reprojection error
# it returns M, the inlier mask and the number of draws
def estimate_camera_ransac(X: np.ndarray, x: np.ndarray, rng: np.random.Generator,
                           threshold_px: float = 2.0, p: float = 0.99, max_iters: int = 1000):
    X, x = np.asarray(X, float), np.asarray(x, float)

    # camera from the points idx, none if the result is not a valid matrix
    def fit(idx):
        M = camera_dlt(X[idx], x[idx])
        return M if np.all(np.isfinite(M)) else None

    # reprojection error of every point with the camera M
    def residuals(M):
        return reprojection_error(M, X, x)

    return ransac(len(X), fit, residuals, s=6, threshold=threshold_px, rng=rng, p=p,
                  max_iters=max_iters)


# the whole three-view test: triangulate from frames 1 and 2, estimate the camera of frame 3,
# measure the reprojection error in frame 3
# x1, x2 and x3 are the positions of the same points in the three frames, and x1, x2 fit F12
# returns none when there are too few points or the third camera cannot be found. besides the
# numbers, it returns for every point where it lands in frame 3 (proj), its error (err) and
# whether ransac kept it for the camera (inliers), which the demo draws
def three_view_error(F12: np.ndarray, x1: np.ndarray, x2: np.ndarray, x3: np.ndarray,
                     rng: np.random.Generator, threshold_px: float = 2.0,
                     max_iters: int = 1000) -> dict | None:
    if len(x1) < 12:
        return None                                           # 6 for the dlt, some margin for ransac
    P1, P2 = cameras_from_F(F12)
    X = triangulate(P1, P2, x1, x2)
    M, mask, _ = estimate_camera_ransac(X, x3, rng, threshold_px=threshold_px, max_iters=max_iters)
    if M is None or mask.sum() < 6:
        return None
    e3 = reprojection_error(M, X, x3)                         # the measure: error in frame 3
    e12 = 0.5 * (reprojection_error(P1, X, x1) + reprojection_error(P2, X, x2))   # error in frames 1 and 2, for reference
    return dict(n_tracks=int(len(x1)), reproj3_med_px=float(np.median(e3)),
                reproj3_q90_px=float(np.quantile(e3, 0.9)),
                reproj3_inlier_ratio=float(mask.mean()),
                reproj12_med_px=float(np.median(e12)),
                proj=project(M, X), err=e3, inliers=mask)
