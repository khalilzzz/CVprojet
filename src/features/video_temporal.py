# Cours : Session 6 (Dense Matching) et Session 3 (Warping) : V3, cohérence temporelle par flot optique
"""we made this file for the measure V3. it checks whether the fine texture of a clip stays stable
from one frame to the next. in a camera video, if we move frame t+1 back onto frame t with the
optical flow, which tells how each pixel moved, the two frames match up to the sensor noise, except
where something was hidden. generated videos often boil: small details change from frame to frame
even where the motion is compensated. for each pair of consecutive frames we compute the dense
farneback flow of opencv forward and backward. a pixel is kept only if going forward then backward
brings it back to where it started, which removes hidden areas and flow mistakes. then we warp the
fine texture of frame t+1 onto frame t and take the median difference on the kept pixels, divided
by the level of fine detail of frame t (its texture and its noise). this is v3_hf_res_norm, the
share of the fine detail that changes once the motion is compensated, and a higher value means
more texture that changes for no reason. a real clip never gives 0, because the sensor noise is
new at every frame"""
from __future__ import annotations

import cv2
import numpy as np

CODE_VERSION = "v3-2026-11-30a"     # part of the cache key of the demo measures
FB = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)   # farneback settings


# dense optical flow from a to b: for each pixel of a, where it went in b
def _flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(a, b, None, **FB)


# fine texture of an image: the image minus a blurred copy of itself
def _highpass(img: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    f = img.astype(np.float32)
    return f - cv2.GaussianBlur(f, (0, 0), sigma)


# the steps of v3 on two grayscale frames a and b: flow forward and backward, forward-backward check,
# fine texture of a and fine texture of b warped onto a. it returns the fine texture of a, the
# texture change of every pixel, the mask of the pixels that pass the check and the flow length
def _warp_residual(a: np.ndarray, b: np.ndarray):
    h, w = a.shape
    fwd, bwd = _flow(a, b), _flow(b, a)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = gx + fwd[..., 0], gy + fwd[..., 1]                    # where each pixel of a lands in b
    inside = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
    b_at = cv2.remap(bwd, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)   # backward flow at that place
    mag = np.hypot(fwd[..., 0], fwd[..., 1])
    ok = inside & (np.hypot(*(fwd + b_at).transpose(2, 0, 1)) < 0.5 + 0.05 * mag)    # forward-backward check
    ha = _highpass(a)
    hres = np.abs(ha - cv2.remap(_highpass(b), mx, my, cv2.INTER_LINEAR))          # texture change after warping
    return ha, hres, ok, mag


# v3 measure of two grayscale frames a and b, empty when too few pixels pass the check. the median
# change of the kept pixels is divided by the level of fine detail of a (texture and noise), a
# robust standard deviation: 1.4826 times the median of |fine texture|
def pair_stats(a: np.ndarray, b: np.ndarray) -> dict:
    ha, hres, ok, _ = _warp_residual(a, b)
    if ok.sum() < 100:
        return {}
    detail = 1.4826 * np.median(np.abs(ha)) + 1e-6
    return dict(v3_hf_res_norm=float(np.median(hres[ok]) / detail))


# same steps as pair_stats, but returns the whole maps for the drawing of the demo:
# the texture change per pixel, the mask of pixels that pass the check, and the flow length
def residual_map(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, hres, ok, mag = _warp_residual(a, b)
    return hres, ok, mag


FEATURES = ["v3_hf_res_norm"]


# v3 of a list of frames: the median over pairs of consecutive frames taken every `stride` frames,
# with at most max_pairs pairs spread over the clip. the tests use it
def frames_features(frames: list[np.ndarray], stride: int, max_pairs: int) -> dict:
    starts = list(range(0, len(frames) - 1, stride))
    if len(starts) > max_pairs:
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, max_pairs).round().astype(int)]
    rows = [pair_stats(frames[t], frames[t + 1]) for t in starts]
    rows = [r for r in rows if r]                                  # drop the pairs that failed the check
    out = {k: (float(np.nanmedian([r[k] for r in rows])) if rows and
               np.isfinite([r[k] for r in rows]).any() else np.nan) for k in FEATURES}
    out["v3_n_pairs"] = len(rows)
    return out
