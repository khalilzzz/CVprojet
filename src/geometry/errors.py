# Cours : Session 4 (Stereo) : erreurs épipolaires
"""we made this file to measure how far a match is from agreeing with a fundamental matrix F. if x in
image 1 and x' in image 2 are the same 3D point seen by a camera, then x'^T F x = 0, as on EP4 slide
98. with real data it is never exactly 0, so we need a distance in pixels to decide which matches
agree with F. RANSAC uses the Sampson distance for that. it is, to first order, the smallest move
of the two points that would make the match fit F. it is not in the slides, it comes from Hartley
and Zisserman, equation 11.9"""
from __future__ import annotations

import numpy as np

from .homogeneous import from_h, to_h


# |x'^T F x| for each match. it is zero for a perfect match, but it has no unit, it is not in pixels
def algebraic_error(F: np.ndarray, x: np.ndarray, xp: np.ndarray) -> np.ndarray:
    return np.abs(np.einsum("ij,jk,ik->i", to_h(xp), F, to_h(x)))


# sampson distance in pixels: the algebraic error divided by the size of its gradient
# d = |x'^T F x| / sqrt((Fx)_1^2 + (Fx)_2^2 + (F^T x')_1^2 + (F^T x')_2^2)
def sampson_distance(F: np.ndarray, x: np.ndarray, xp: np.ndarray) -> np.ndarray:
    xh, xph = to_h(x), to_h(xp)
    Fx = xh @ F.T            # epipolar lines in image 2
    Ftxp = xph @ F           # epipolar lines in image 1
    num = np.einsum("ij,ij->i", xph, Fx)                          # x'^T F x for each match
    den = Fx[:, 0] ** 2 + Fx[:, 1] ** 2 + Ftxp[:, 0] ** 2 + Ftxp[:, 1] ** 2
    return np.abs(num) / np.sqrt(np.maximum(den, 1e-300))         # the max avoids a division by 0


# mean of the two point-to-line distances: x' to its epipolar line F x, and x to F^T x'
# used in the tests to compare an estimated F with the true one
def symmetric_epipolar_distance(F: np.ndarray, x: np.ndarray, xp: np.ndarray) -> np.ndarray:
    xh, xph = to_h(x), to_h(xp)
    Fx = xh @ F.T
    Ftxp = xph @ F
    num = np.abs(np.einsum("ij,ij->i", xph, Fx))
    d2 = num / np.maximum(np.hypot(Fx[:, 0], Fx[:, 1]), 1e-300)       # distance of x' to the line F x
    d1 = num / np.maximum(np.hypot(Ftxp[:, 0], Ftxp[:, 1]), 1e-300)   # distance of x to the line F^T x'
    return 0.5 * (d1 + d2)
