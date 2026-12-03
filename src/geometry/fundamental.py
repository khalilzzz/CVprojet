# Cours : Session 4 (Stereo) : estimation de F, algorithme des 8 points normalisé (EP4 slides 98-104) + RANSAC (Session 3)
"""we made this file to estimate the fundamental matrix F between two frames, with the algorithm and
the notation of the course. when a camera moves in a still scene, a point x of frame 1 can only
appear in frame 2 on one line, its epipolar line, and all these lines are given by one 3x3 matrix
F with x'^T F x = 0. each match u, v <-> u', v' gives one linear equation in the 9 entries of F:
    [u u', v u', u', u v', v v', v', u, v, 1] . [f11, f12, f13, f21, f22, f23, f31, f32, f33] = 0
with 8 matches or more we solve this system with an SVD, which is the 8-point algorithm. we
normalize the points first with normalization.py and we force F to have rank 2. RANSAC around it
removes the wrong matches. we use F in two places: the demo draws its epipolar lines, and the
three-view test builds its first two cameras from it"""
from __future__ import annotations

import numpy as np

from .errors import sampson_distance
from .normalization import T_hartley, T_image_bounds, apply_T
from .ransac import ransac


# closest rank-2 matrix: the smallest singular value is set to 0, as on EP4 slide 100
# a true F has rank 2 because all the epipolar lines meet at one point, the epipole
def enforce_rank2(F: np.ndarray) -> np.ndarray:
    U, D, Vt = np.linalg.svd(F)
    return U @ np.diag([D[0], D[1], 0.0]) @ Vt


# plain 8-point algorithm on 8 matches or more, without normalization, as on EP4 slide 101
def eight_point(x: np.ndarray, xp: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    xp = np.asarray(xp, dtype=float)
    if len(x) < 8:
        raise ValueError("the 8-point algorithm needs at least 8 matches")
    u, v = x[:, 0], x[:, 1]
    up, vp = xp[:, 0], xp[:, 1]
    # one row per match, the equation at the top of this file
    A = np.stack([u * up, v * up, up, u * vp, v * vp, vp, u, v, np.ones_like(u)], axis=1)
    # the solution of A f = 0 is the singular vector of the smallest singular value
    _, _, Vt = np.linalg.svd(A, full_matrices=A.shape[0] < 9)   # only V is needed and A is N x 9
    F = Vt[-1].reshape(3, 3)
    return enforce_rank2(F)


# normalized 8-point algorithm of EP4 slide 104: normalize the points with T and T', solve, then undo
# the normalization with F = T'^T F^ T, the result is scaled to norm 1
def normalized_eight_point(x: np.ndarray, xp: np.ndarray,
                           Tx: np.ndarray, Txp: np.ndarray) -> np.ndarray:
    F_hat = eight_point(apply_T(Tx, x), apply_T(Txp, xp))
    F = Txp.T @ F_hat @ Tx
    return F / np.linalg.norm(F)


# returns the two normalization matrices, T for image 1 and T' for image 2
# "course" uses the sizes of the two images, "hartley" uses the points themselves
def normalization_transforms(x: np.ndarray, xp: np.ndarray, mode: str = "course",
                             img_shapes: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
    if mode == "course":
        if img_shapes is None:
            raise ValueError("course normalization needs img_shapes=((h1, w1), (h2, w2))")
        (h1, w1), (h2, w2) = img_shapes
        return T_image_bounds(w1, h1), T_image_bounds(w2, h2)
    if mode == "hartley":
        return T_hartley(x), T_hartley(xp)
    raise ValueError(f"unknown normalization mode: {mode}")


# robust F: ransac with samples of 8 matches, and the sampson distance in pixels as residual
# it returns F, the inlier mask and the number of draws, and F is none if no model was found
def estimate_F_ransac(
    x: np.ndarray,
    xp: np.ndarray,
    rng: np.random.Generator,
    img_shapes: tuple | None = None,
    normalization: str = "course",
    threshold_px: float = 1.0,
    p: float = 0.99,
    max_iters: int = 5000,
) -> tuple[np.ndarray | None, np.ndarray, int]:
    x = np.asarray(x, dtype=float)
    xp = np.asarray(xp, dtype=float)
    Tx, Txp = normalization_transforms(x, xp, normalization, img_shapes)   # computed once for all draws

    # fits F on the matches idx, none if the result is not a valid matrix
    def fit(idx: np.ndarray):
        F = normalized_eight_point(x[idx], xp[idx], Tx, Txp)
        return F if np.all(np.isfinite(F)) else None

    # distance in pixels of every match to the model F
    def residuals(F: np.ndarray) -> np.ndarray:
        return sampson_distance(F, x, xp)

    return ransac(len(x), fit, residuals, s=8, threshold=threshold_px,
                  rng=rng, p=p, max_iters=max_iters)
