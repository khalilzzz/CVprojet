# Cours : Session 4 (Stereo) : modèle sténopé x = K [R | t] X (EP4 slides 10-14) ; données synthétiques pour les tests
"""we made this file to test our geometry code on data where we know the right answer. we place random
3D points, look at them with two pinhole cameras that we choose, x = K [R | t] X, and add pixel
noise and wrong matches. we then know the true F = K^-T [t]x R K^-1, as on EP4 slides 85 to 91,
and the tests check that our 8-point algorithm and RANSAC find it back, and compare them with
opencv. camera 1 is [I | 0] and camera 2 sends a 3D point X to K times R X + t"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .homogeneous import from_h, skew, to_h

W, H = 1280, 720                       # size of the synthetic images


# calibration matrix with a focal length of f pixels and the principal point at the image centre
def make_K(f: float = 1000.0, w: int = W, h: int = H) -> np.ndarray:
    return np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])


# random rotation of an angle between 30 % and 100 % of max_deg around a random axis
def random_rotation(rng: np.random.Generator, max_deg: float) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = np.radians(rng.uniform(0.3 * max_deg, max_deg))
    return Rotation.from_rotvec(axis * angle).as_matrix()


# projects 3D points with the camera K [R | t] and returns pixels
def project(K: np.ndarray, R: np.ndarray, t: np.ndarray, X: np.ndarray) -> np.ndarray:
    return from_h((X @ R.T + t) @ K.T)


# true for the points that fall inside a w x h image
def _inside(x: np.ndarray, w: int, h: int) -> np.ndarray:
    return (x[:, 0] >= 0) & (x[:, 0] < w) & (x[:, 1] >= 0) & (x[:, 1] < h)


# replaces a share `ratio` of the points xp by random points, which makes wrong matches
# returns the mask of the points that are still correct
def _add_outliers(xp: np.ndarray, ratio: float, rng: np.random.Generator,
                  w: int, h: int) -> np.ndarray:
    n = len(xp)
    n_out = int(round(ratio * n))
    out_idx = rng.choice(n, size=n_out, replace=False)
    xp[out_idx] = rng.uniform([0, 0], [w, h], size=(n_out, 2))
    inlier = np.ones(n, dtype=bool)
    inlier[out_idx] = False
    return inlier


# a 3D scene seen by two cameras with a real translation between them, so that F is well defined
# returns the noisy matches x, xp, the clean ones, the true F, K, R, t and the inlier mask
def two_view_scene(rng: np.random.Generator, n: int = 200, noise_px: float = 0.5,
                   outlier_ratio: float = 0.0, w: int = W, h: int = H) -> dict:
    K = make_K(rng.uniform(800, 1200), w, h)
    R = random_rotation(rng, 8.0)
    t = np.array([rng.uniform(0.5, 1.0) * rng.choice([-1, 1]), rng.uniform(-0.3, 0.3),
                  rng.uniform(-0.3, 0.3)])                     # mostly sideways translation
    X_list, x_list, xp_list = [], [], []
    while sum(len(a) for a in x_list) < n:                     # draw until n points are seen by both cameras
        x = rng.uniform([0, 0], [w, h], size=(4 * n, 2))       # random pixels of camera 1
        Z = rng.uniform(4.0, 12.0, size=(4 * n, 1))            # random depths
        X = (to_h(x) @ np.linalg.inv(K).T) * Z                 # back-project to 3D
        Xc2 = X @ R.T + t
        xp = project(K, R, t, X)
        ok = (Xc2[:, 2] > 0.1) & _inside(xp, w, h)             # in front of camera 2 and inside its image
        X_list.append(X[ok]); x_list.append(x[ok]); xp_list.append(xp[ok])
    X = np.concatenate(X_list)[:n]
    x_clean = np.concatenate(x_list)[:n]
    xp_clean = np.concatenate(xp_list)[:n]
    F = np.linalg.inv(K).T @ skew(t) @ R @ np.linalg.inv(K)   # true fundamental matrix
    F /= np.linalg.norm(F)
    x = x_clean + rng.normal(scale=noise_px, size=x_clean.shape)      # pixel noise
    xp = xp_clean + rng.normal(scale=noise_px, size=xp_clean.shape)
    inlier = _add_outliers(xp, outlier_ratio, rng, w, h)
    return dict(x=x, xp=xp, x_clean=x_clean, xp_clean=xp_clean, X=X, F=F, K=K, R=R, t=t,
                inlier=inlier, shape=(h, w))
