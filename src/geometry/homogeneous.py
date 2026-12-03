# Cours : Session 4 (Stereo) : coordonnées homogènes, produit vectoriel (EP4 slides 6, 73-75)
"""we made this file for the small tools of projective geometry that the rest of the code uses. in the
course an image point u, v is written x = [u, v, 1], with a 1 added at the end. this turns
projections and lines into simple matrix products. a line l = [a, b, c] goes through x when
l . x = 0, and the epipolar line of a point x in the other image is l' = F x"""
from __future__ import annotations

import numpy as np


# adds a 1 at the end of each point, so N x 2 pixel points become N x 3 homogeneous points
def to_h(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    return np.concatenate([pts, np.ones(pts.shape[:-1] + (1,))], axis=-1)


# goes back to pixels: divides by the last coordinate and drops it
def from_h(pts_h: np.ndarray) -> np.ndarray:
    pts_h = np.asarray(pts_h, dtype=float)
    return pts_h[..., :-1] / pts_h[..., -1:]


# builds the 3x3 matrix [t]x such that [t]x v is the cross product t x v, as on EP4 slide 73,
# we use it to build the second camera from F, P2 = [[e']x F | e']
def skew(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=float).ravel()
    return np.array([[0.0, -t[2], t[1]],
                     [t[2], 0.0, -t[0]],
                     [-t[1], t[0], 0.0]])
