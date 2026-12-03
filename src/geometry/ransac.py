# Cours : Session 3 (Features, Warping, RANSAC, Panoramas) : RANSAC (EP3 slides 100-112)
"""we made this file because SIFT matches between two frames always contain wrong matches, often 10
to 50 percent of them, and a least-squares fit on all of them would be ruined. we use RANSAC as in
the course. we draw the smallest sample that defines a model, which is 8 matches for F and 6 points
for a camera, we fit the model, we count how many data agree with it, we repeat, and we keep the
model that most data agree with. the number of draws adapts to the share of wrong data found so
far, and the best model is fitted again on all its inliers at the end. the function is generic:
the caller gives the fit and the residual, so the same code is used for F and for the camera DLT"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np


# number of draws needed so that, with probability p, at least one sample of size s has no
# outlier, when a share e of the data are outliers: N = log(1 - p) / log(1 - (1 - e)^s)
def ransac_num_iters(p: float, e: float, s: int) -> int:
    if e <= 0.0:
        return 1                                   # no outlier: one draw is enough
    if e >= 1.0:
        return 10**9                               # only outliers: no number of draws is enough
    good = (1.0 - e) ** s                          # chance that one sample is outlier-free
    denom = math.log1p(-good) if good < 1.0 else -math.inf
    if denom == 0.0:
        return 10**9                               # good is so small that the log rounds to 0
    return int(math.ceil(math.log(1.0 - p) / denom))


# generic ransac. n_data is the number of data, fit turns a list of indices into a model or none
# when the sample is degenerate, residuals gives one residual per data for a model, s is the size
# of the smallest sample, and a data is an inlier when its residual is below threshold. it returns
# the model, the inlier mask and the number of draws, and the model is none if nothing was found
def ransac(
    n_data: int,
    fit: Callable[[np.ndarray], Any],
    residuals: Callable[[Any], np.ndarray],
    s: int,
    threshold: float,
    rng: np.random.Generator,
    p: float = 0.99,
    max_iters: int = 5000,
    refit: bool = True,
    refit_rounds: int = 3,
) -> tuple[Any, np.ndarray, int]:
    if n_data < s:
        return None, np.zeros(n_data, dtype=bool), 0            # not even one sample

    best_model, best_mask, best_count, best_cost = None, np.zeros(n_data, dtype=bool), -1, np.inf
    n_needed = max_iters                                         # updated as better models are found
    it = 0
    while it < min(n_needed, max_iters):
        it += 1
        idx = rng.choice(n_data, size=s, replace=False)          # minimal sample
        model = fit(idx)
        if model is None:
            continue                                             # degenerate sample, draw again
        r = residuals(model)
        mask = r < threshold                                     # who agrees with this model
        count = int(mask.sum())
        cost = float(r[mask].sum())                              # tie-break: smaller residuals win
        if count > best_count or (count == best_count and cost < best_cost):
            best_model, best_mask, best_count, best_cost = model, mask, count, cost
            e = 1.0 - count / n_data                             # outlier share seen by the best model
            n_needed = ransac_num_iters(p, e, s)

    if best_model is None:
        return None, best_mask, it

    # final least-squares fit on all the inliers, as on EP3 slide 112. the inliers are recomputed
    # with the new model and this is repeated until they do not change
    if refit:
        for _ in range(refit_rounds):
            if best_mask.sum() < s:
                break
            model = fit(np.flatnonzero(best_mask))
            if model is None:
                break
            mask = residuals(model) < threshold
            if mask.sum() < s:
                break
            stable = np.array_equal(mask, best_mask)
            best_model, best_mask = model, mask
            if stable:
                break
    return best_model, best_mask, it
