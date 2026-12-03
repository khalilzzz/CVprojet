# Cours : Session 4 (Stereo) : normalisation des coordonnées pour l'algorithme des 8 points (EP4 slides 102-104)
"""we made this file because the 8-point algorithm is fragile on raw pixels. a pixel coordinate is
around 1000, the product of two of them around a million, and the linear system mixes these sizes
with 1, so the SVD gives a bad F. before solving, we move the points into a small box around 0 with
a matrix T, we solve there, and we undo T at the end. the course version maps the image onto the
square [-1, 1] x [-1, 1]. hartley's version centres the points on 0 and scales them so that their
mean distance to 0 is the square root of 2"""
from __future__ import annotations

import numpy as np


# normalization of the course, EP4 slide 103: the image [0, w] x [0, h] goes to [-1, 1] x [-1, 1]
def T_image_bounds(w: float, h: float) -> np.ndarray:
    return np.array([[2.0 / w, 0.0, -1.0],
                     [0.0, 2.0 / h, -1.0],
                     [0.0, 0.0, 1.0]])


# hartley normalization: moves the centre of the points to 0 and scales them so that their
# mean distance to 0 is the square root of 2
def T_hartley(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    c = pts.mean(axis=0)                                  # centre of the points
    mean_dist = np.linalg.norm(pts - c, axis=1).mean()
    s = np.sqrt(2.0) / max(mean_dist, 1e-12)              # scale, protected against all points equal
    return np.array([[s, 0.0, -s * c[0]],
                     [0.0, s, -s * c[1]],
                     [0.0, 0.0, 1.0]])


# applies a 3x3 normalization T to pixel points
def apply_T(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    return pts @ T[:2, :2].T + T[:2, 2]
