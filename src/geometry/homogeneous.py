# Cours : Session 4 (Stereo) : coordonnées homogènes, dualité point-droite, produit vectoriel (EP4 slides 6, 73-75)
"""Homogeneous coordinates helpers.

Conventions (course): an image point (u, v) is x = (u, v, 1)^T. A line l = (a, b, c)
contains x iff l^T x = 0 (an epipolar line is l' = F x).
"""
from __future__ import annotations

import numpy as np


def to_h(pts: np.ndarray) -> np.ndarray:
    """(N, 2) Cartesian points -> (N, 3) homogeneous points with w = 1."""
    pts = np.asarray(pts, dtype=float)
    return np.concatenate([pts, np.ones(pts.shape[:-1] + (1,))], axis=-1)


def from_h(pts_h: np.ndarray) -> np.ndarray:
    """(N, 3) homogeneous points -> (N, 2) Cartesian points (divide by w)."""
    pts_h = np.asarray(pts_h, dtype=float)
    return pts_h[..., :-1] / pts_h[..., -1:]


def skew(t: np.ndarray) -> np.ndarray:
    """[t]_x, the 3x3 skew-symmetric matrix such that [t]_x v = t x v (EP4 slide 73)."""
    t = np.asarray(t, dtype=float).ravel()
    return np.array([[0.0, -t[2], t[1]],
                     [t[2], 0.0, -t[0]],
                     [-t[1], t[0], 0.0]])
