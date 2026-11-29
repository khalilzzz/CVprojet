# Cours : Sessions 1-2 (filtrage, rééchantillonnage, Fourier) : I1, part de haute fréquence du bruit
"""I1: share of the noise energy at high frequency.

A camera sensor adds noise to every pixel independently, so the noise of a camera frame is
close to white: much of its energy sits at high spatial frequency. A generator decodes its
frames from a latent grid with upsampling layers; its "noise" is smoother. On our 15 real /
generated pairs (src/eval/pair_study.py), this share is lower in the generated clip in 13 pairs.

For each frame (grayscale, after the same crop as V1):
1. noise residual r = I - median3(I)   (the median filter removes the scene, keeps the noise),
2. Hann window, 2D FFT of the central square, power spectrum of the residual,
3. ``i1_hf_ratio``: share of the residual power above f = 0.25 cycles/pixel (0.5 = Nyquist).

The feature of a video is the median over frames spread over the clip.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.data.frames import read_frames

CODE_VERSION = "i1-2026-11-30a"
HF_CUT = 0.25          # cycles/pixel: above = high frequency


def noise_residual(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    g = np.ascontiguousarray(gray, dtype=np.uint8)
    return g.astype(np.float32) - cv2.medianBlur(g, ksize).astype(np.float32)


def _center_square(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(size, h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return img[y:y + s, x:x + s]


def log_spectrum(img: np.ndarray, size: int) -> np.ndarray:
    """Centred log10 power spectrum of the central size x size square (Hann window)."""
    a = _center_square(img.astype(np.float64), size)
    a = a - a.mean()
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    F = np.fft.fftshift(np.fft.fft2(a * win))
    return np.log10(np.abs(F) ** 2 + 1e-8)


def radial_frequency(n: int) -> np.ndarray:
    """Frequency (cycles/pixel) of each cell of a centred n x n spectrum."""
    k = np.fft.fftshift(np.fft.fftfreq(n))
    return np.hypot(*np.meshgrid(k, k))


def hf_ratio(res_logp: np.ndarray) -> float:
    """Share of the power of a centred log10 spectrum above HF_CUT (the DC term excluded)."""
    f = radial_frequency(res_logp.shape[0])
    power = 10.0 ** res_logp
    return float(power[f > HF_CUT].sum() / power[f > 0.0].sum())


def frame_hf_ratio(gray: np.ndarray, c: dict) -> tuple[float, np.ndarray]:
    """i1_hf_ratio of one frame, and the log spectrum of its noise residual (for figures).
    c: the ``i1`` config (crop, median_ksize)."""
    logp = log_spectrum(noise_residual(gray, c.get("median_ksize", 3)), c["crop"])
    return hf_ratio(logp), logp


def frames_features(frames: list[np.ndarray], cfg: dict) -> dict:
    """I1 feature of a list of grayscale frames: median of the per-frame share."""
    return dict(i1_hf_ratio=float(np.median([frame_hf_ratio(g, cfg)[0] for g in frames])))


def video_features(path: Path, cfg: dict) -> dict:
    """cfg: keys ``frames`` and ``i1`` of the pipeline config."""
    fr, c = cfg["frames"], cfg["i1"]
    vf = read_frames(path, skip_s=fr["skip_s"], crop_bottom=fr["crop_bottom"],
                     crop_top=fr["crop_top"], duration_s=fr.get("duration_s"))
    idx = np.unique(np.linspace(0, len(vf.frames) - 1, c["n_frames"]).round().astype(int))
    return frames_features([vf.frames[i] for i in idx], c)


def image_features(path: Path, cfg: dict) -> dict:
    """I1 feature of one still image (cfg: key ``i1``)."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise IOError(f"cannot read image {path}")
    return frames_features([g], cfg["i1"])
