"""I1 (frequency) and V3 (temporal) on synthetic data with a known answer."""
import cv2
import numpy as np

from src.features import image_frequency as i1
from src.features import video_temporal as v3

I1_CFG = dict(crop=128, median_ksize=3)


def _natural(rng, n=160):
    """Image with a 1/f amplitude spectrum, like a natural image."""
    f = i1.radial_frequency(n)
    spec = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.maximum(f, 1.0 / n)
    img = np.real(np.fft.ifft2(np.fft.ifftshift(spec)))
    img = (img - img.min()) / (img.max() - img.min())
    return (40 + 170 * img + rng.normal(0, 2.0, img.shape)).clip(0, 255).astype(np.uint8)


def test_i1_white_noise_is_high_frequency():
    rng = np.random.default_rng(0)
    white = rng.normal(0, 1, (256, 256))
    logp = i1.log_spectrum(white, 256)
    assert abs(i1.hf_ratio(logp) - (1 - np.pi * 0.25 ** 2)) < 0.03   # share of the square outside f = 0.25


def test_i1_smooth_noise_has_a_lower_high_frequency_share():
    """Camera-like noise (independent per pixel) against the same noise decoded from a 2x
    coarser grid (bilinear upsampling, like a latent decoder)."""
    rng = np.random.default_rng(1)
    camera = [(128 + rng.normal(0, 6.0, (160, 160))).clip(0, 255).astype(np.uint8) for _ in range(3)]
    decoded = [(128 + cv2.resize(rng.normal(0, 6.0, (80, 80)), (160, 160),
                                 interpolation=cv2.INTER_LINEAR)).clip(0, 255).astype(np.uint8)
               for _ in range(3)]
    a, b = i1.frames_features(camera, I1_CFG), i1.frames_features(decoded, I1_CFG)
    assert b["i1_hf_ratio"] < a["i1_hf_ratio"] - 0.1


def _shifted_clip(rng, n=6, boil=0.0):
    """A textured image translated by 1 px per frame; `boil` adds fresh fine texture each frame."""
    base = cv2.GaussianBlur(rng.normal(128, 40, (140, 180)).astype(np.float32), (0, 0), 1.2)
    frames = []
    for k in range(n):
        f = np.roll(base, k, axis=1)[:, 10:170]
        f = f + boil * rng.normal(0, 1, f.shape)
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    return frames


def test_v3_boiling_texture_raises_warp_residual():
    rng = np.random.default_rng(2)
    stable = v3.frames_features(_shifted_clip(rng), stride=1, max_pairs=10)
    boiling = v3.frames_features(_shifted_clip(rng, boil=6.0), stride=1, max_pairs=10)
    assert boiling["v3_hf_res_norm"] > 2 * stable["v3_hf_res_norm"]
