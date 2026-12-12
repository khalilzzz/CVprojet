# Cours : Sessions 1-2 (filtrage, rééchantillonnage, Fourier) : I1, part de haute fréquence du bruit
"""we made this file for the measure I1. it looks at the noise of a frame rather than at what the
frame shows. a camera sensor adds noise to every pixel on its own, without looking at the
neighbours, so this noise is white: a large part of its energy is at high spatial frequency, in
the fine grain the size of a pixel. a generator has no sensor. it decodes its frames from a smaller
latent grid with upsampling layers, so its grain is smoother and has less energy at high frequency.
for each frame we keep only the noise by removing a 3x3 median filtered copy of the frame, we take
the power spectrum of this noise on the central square with a Hann window, and i1_hf_ratio is the
share of that power above 0.25 cycles per pixel. the finest possible frequency is 0.5. on our 15
pairs this share is lower in the generated clip in 14 pairs"""
from __future__ import annotations

import cv2
import numpy as np

CODE_VERSION = "i1-2026-11-30a"     # part of the cache key of the demo measures
HF_CUT = 0.25          # cycles/pixel: above = high frequency


# noise residual: the frame minus its median filtered copy. the median keeps edges and flat areas,
# so what is left is mostly noise and the finest texture
def noise_residual(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    g = np.ascontiguousarray(gray, dtype=np.uint8)
    return g.astype(np.float32) - cv2.medianBlur(g, ksize).astype(np.float32)


# central size x size square of an image, smaller when the image itself is smaller
def _center_square(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(size, h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return img[y:y + s, x:x + s]


# log10 power spectrum of the central square, with the zero frequency in the middle
# the hann window fades the borders to 0, so the cut edges do not create fake frequencies
def log_spectrum(img: np.ndarray, size: int) -> np.ndarray:
    a = _center_square(img.astype(np.float64), size)
    a = a - a.mean()
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    F = np.fft.fftshift(np.fft.fft2(a * win))
    return np.log10(np.abs(F) ** 2 + 1e-8)                 # + 1e-8 avoids taking the log of 0


# frequency in cycles per pixel of each cell of a centred n x n spectrum, 0 in the middle
def radial_frequency(n: int) -> np.ndarray:
    k = np.fft.fftshift(np.fft.fftfreq(n))
    return np.hypot(*np.meshgrid(k, k))


# share of the power above HF_CUT. the zero frequency is the mean brightness, so it is left out
def hf_ratio(res_logp: np.ndarray) -> float:
    f = radial_frequency(res_logp.shape[0])
    power = 10.0 ** res_logp                               # back from log10 to power
    return float(power[f > HF_CUT].sum() / power[f > 0.0].sum())


# the i1 measure of one frame, and the log spectrum of its noise that the demo draws. c is the i1
# block of the config, with the crop and the size of the median filter
def frame_hf_ratio(gray: np.ndarray, c: dict) -> tuple[float, np.ndarray]:
    logp = log_spectrum(noise_residual(gray, c.get("median_ksize", 3)), c["crop"])
    return hf_ratio(logp), logp


# i1 of a list of frames, the median of the values of each frame. the tests use it
def frames_features(frames: list[np.ndarray], cfg: dict) -> dict:
    return dict(i1_hf_ratio=float(np.median([frame_hf_ratio(g, cfg)[0] for g in frames])))
