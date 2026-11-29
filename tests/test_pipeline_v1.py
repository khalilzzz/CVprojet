"""Tests of the V1 pieces: frame reading, keypoint selection, matching, pair statistics."""
import cv2
import numpy as np

from src.demo.measure import read_clip
from src.features.video_epipolar import (match_descriptors, pair_stats, select_on_grid,
                                         video_rng)
from src.geometry.synthetic import two_view_scene

V1_CFG = dict(min_matches=16,
              fundamental=dict(normalization="course", threshold_px=1.5, p=0.99, max_iters=2000))


def _write_video(path, n, fps, size=(96, 64)):
    """Frame k shows its index in two flat halves: left = k // 16, right = k % 16, coded as
    grey levels 16 * digit + 8. The step of 16 survives the JPEG quantization of every
    OpenCV build (a step of 2 did not on Linux)."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert w.isOpened()
    half = size[0] // 2
    for k in range(n):
        f = np.empty((size[1], size[0], 3), np.uint8)
        f[:, :half] = 16 * (k // 16) + 8
        f[:, half:] = 16 * (k % 16) + 8
        w.write(f)
    w.release()


def _index(frame):
    """Inverse of _write_video, read away from the edges and the middle line (JPEG ringing)."""
    h, w = frame.shape[:2]
    left = float(frame[8:h - 8, 8:w // 2 - 8].mean())
    right = float(frame[8:h - 8, w // 2 + 8:w - 8].mean())
    return 16 * int(round((left - 8) / 16)) + int(round((right - 8) / 16))


def test_read_clip_skip_and_duration(tmp_path):
    p = tmp_path / "v.avi"
    _write_video(p, n=90, fps=30)
    frames, fps = read_clip(p, dict(skip_s=0.5, duration_s=1.0))
    assert fps == 30 and len(frames) == 30
    assert [_index(f) for f in frames] == list(range(15, 45))     # frames match their index


def test_read_clip_crops_the_bottom(tmp_path):
    p = tmp_path / "v.avi"
    _write_video(p, n=10, fps=24, size=(200, 100))
    frames, _ = read_clip(p, dict(skip_s=0.0, crop_bottom=0.1))
    assert frames[0].shape[:2] == (90, 200)


def test_select_on_grid_spreads_keypoints():
    rng = np.random.default_rng(0)
    # 5000 strong keypoints packed in one corner, 500 weak ones everywhere
    corner = rng.uniform(0, 40, size=(5000, 2))
    spread = rng.uniform(0, 400, size=(500, 2))
    pts = np.vstack([corner, spread])
    resp = np.r_[np.full(5000, 10.0), np.full(500, 1.0)]
    keep = select_on_grid(pts, resp, (400, 400), n=640, grid=(8, 8))
    assert len(keep) == 640 == len(set(keep.tolist()))
    assert (keep >= 5000).sum() > 300        # most weak-but-spread keypoints survive
    by_response = np.argsort(-resp)[:640]
    assert (by_response >= 5000).sum() == 0  # a pure top-response choice keeps none of them


def test_match_descriptors_mutual_and_ratio():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(60, 128)).astype(np.float32)
    perm = rng.permutation(60)
    b = a[perm] + 0.01 * rng.normal(size=(60, 128)).astype(np.float32)
    m = match_descriptors(a, b, ratio=0.75, mutual=True)
    assert len(m) == 60
    assert np.all(perm[m[:, 1]] == m[:, 0])                       # every match is the true one
    # an ambiguous descriptor (two equal candidates) is rejected by the ratio test
    b2 = np.vstack([b, b[:1]])
    m2 = match_descriptors(a, b2, ratio=0.75, mutual=False)
    assert perm[0] not in m2[:, 0]


def test_match_descriptors_mutual_rejects_one_way_matches():
    a = np.zeros((3, 4), np.float32)
    a[0, 0], a[1, 0], a[2, 1] = 1.0, 1.2, 5.0
    b = np.zeros((2, 4), np.float32)
    b[0, 0], b[1, 2] = 1.0, 9.0
    one_way = match_descriptors(a, b, ratio=0.99, mutual=False)
    both = match_descriptors(a, b, ratio=0.99, mutual=True)
    assert {0, 1} <= set(one_way[:, 0].tolist())                  # a0 and a1 both pick b0
    assert both[:, 0].tolist() == [0]                             # only a0 is b0's nearest


def test_pair_stats_finds_F_and_the_image_motion():
    rng = np.random.default_rng(2)
    sc = two_view_scene(rng, n=300, noise_px=0.3, outlier_ratio=0.1)
    row, F, mask = pair_stats(sc["x"], sc["xp"], sc["shape"], video_rng(0, "a"), V1_CFG)
    assert row["valid"] and F is not None and mask.mean() > 0.8
    flow = np.median(np.linalg.norm(sc["xp"] - sc["x"], axis=1))
    assert np.isclose(row["median_flow_px"], flow)
    pair = row["median_flow_px"]
    shifted, _, _ = pair_stats(sc["x"], sc["x"] + 5.0, sc["shape"], video_rng(0, "a"), V1_CFG)
    assert np.isclose(shifted["median_flow_px"], 5.0 * np.sqrt(2)) and pair > 0


def test_pair_stats_too_few_matches_is_invalid():
    x = np.random.default_rng(4).uniform(0, 100, size=(10, 2))
    row, F, mask = pair_stats(x, x + 1.0, (100, 100), video_rng(0, "a"), V1_CFG)
    assert not row["valid"] and F is None and not mask.any()


def test_video_rng_is_per_video_and_reproducible():
    a1, a2 = video_rng(0, "vid1").random(4), video_rng(0, "vid1").random(4)
    b = video_rng(0, "vid2").random(4)
    assert np.array_equal(a1, a2) and not np.array_equal(a1, b)
