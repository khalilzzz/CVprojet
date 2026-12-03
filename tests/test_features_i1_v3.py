# Cours : Sessions 1-2 et 6 : tests de I1 et V3
"""we made this file to check that I1 and V3 measure what we say they measure. white noise, like the
noise of a camera sensor, has much more energy at high frequency than noise decoded from a coarser
grid. a texture that boils from frame to frame raises V3, while a texture that only moves does not"""
import cv2
import numpy as np

from src.features import image_frequency as i1
from src.features import video_temporal as v3

I1_CFG = dict(crop=128, median_ksize=3)


# an image whose spectrum falls like 1/f, like a natural image
def _natural(rng, n=160):
    f = i1.radial_frequency(n)
    spec = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.maximum(f, 1.0 / n)
    img = np.real(np.fft.ifft2(np.fft.ifftshift(spec)))
    img = (img - img.min()) / (img.max() - img.min())
    return (40 + 170 * img + rng.normal(0, 2.0, img.shape)).clip(0, 255).astype(np.uint8)


# for white noise, the share above f = 0.25 is the share of the spectrum area outside that circle
def test_i1_white_noise_is_high_frequency():
    rng = np.random.default_rng(0)
    white = rng.normal(0, 1, (256, 256))
    logp = i1.log_spectrum(white, 256)
    assert abs(i1.hf_ratio(logp) - (1 - np.pi * 0.25 ** 2)) < 0.03   # share of the square outside f = 0.25


# noise like a camera's against the same noise drawn on a grid twice coarser and enlarged, the way a
# decoder does: the enlarged one has less high frequency
def test_i1_smooth_noise_has_a_lower_high_frequency_share():
    rng = np.random.default_rng(1)
    camera = [(128 + rng.normal(0, 6.0, (160, 160))).clip(0, 255).astype(np.uint8) for _ in range(3)]
    decoded = [(128 + cv2.resize(rng.normal(0, 6.0, (80, 80)), (160, 160),
                                 interpolation=cv2.INTER_LINEAR)).clip(0, 255).astype(np.uint8)
               for _ in range(3)]
    a, b = i1.frames_features(camera, I1_CFG), i1.frames_features(decoded, I1_CFG)
    assert b["i1_hf_ratio"] < a["i1_hf_ratio"] - 0.1


# a textured image moved by 1 pixel per frame, boil adds new fine texture at each frame
def _shifted_clip(rng, n=6, boil=0.0):
    base = cv2.GaussianBlur(rng.normal(128, 40, (140, 180)).astype(np.float32), (0, 0), 1.2)
    frames = []
    for k in range(n):
        f = np.roll(base, k, axis=1)[:, 10:170]
        f = f + boil * rng.normal(0, 1, f.shape)
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    return frames


# a texture that boils gives a much larger v3 than a texture that only moves
def test_v3_boiling_texture_raises_warp_residual():
    rng = np.random.default_rng(2)
    stable = v3.frames_features(_shifted_clip(rng), stride=1, max_pairs=10)
    boiling = v3.frames_features(_shifted_clip(rng, boil=6.0), stride=1, max_pairs=10)
    assert boiling["v3_hf_res_norm"] > 2 * stable["v3_hf_res_norm"]
