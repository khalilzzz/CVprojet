# Cours : Sessions 3-4 : tests de la lecture des clips et de V1
"""we made this file to check the pieces of V1: reading a clip with the right start, length and crop,
spreading the sift points over a grid, matching with the ratio test and the mutual check, and the
image motion"""
import cv2
import numpy as np

from src.demo.measure import read_clip
from src.features.video_epipolar import (match_descriptors, pair_stats, select_on_grid,
                                         video_rng)
from src.geometry.synthetic import two_view_scene

V1_CFG = dict(min_matches=16,
              fundamental=dict(normalization="course", threshold_px=1.5, p=0.99, max_iters=2000))


# writes a small test video where each frame shows its own index as two grey levels, which are
# still readable after jpeg compression
def _write_video(path, n, fps, size=(96, 64)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert w.isOpened()
    half = size[0] // 2
    for k in range(n):
        f = np.empty((size[1], size[0], 3), np.uint8)
        f[:, :half] = 16 * (k // 16) + 8
        f[:, half:] = 16 * (k % 16) + 8
        w.write(f)
    w.release()


# reads back the index written by _write_video
def _index(frame):
    h, w = frame.shape[:2]
    left = float(frame[8:h - 8, 8:w // 2 - 8].mean())
    right = float(frame[8:h - 8, w // 2 + 8:w - 8].mean())
    return 16 * int(round((left - 8) / 16)) + int(round((right - 8) / 16))


# read_clip drops the first 0.5 s and keeps 1 s, and the frames come in the right order
def test_read_clip_skip_and_duration(tmp_path):
    p = tmp_path / "v.avi"
    _write_video(p, n=90, fps=30)
    frames, fps = read_clip(p, dict(skip_s=0.5, duration_s=1.0))
    assert fps == 30 and len(frames) == 30
    assert [_index(f) for f in frames] == list(range(15, 45))     # frames match their index


# read_clip drops the first and the last 0.5 s when duration_s is empty
def test_read_clip_skips_both_ends(tmp_path):
    p = tmp_path / "v.avi"
    _write_video(p, n=90, fps=30)
    frames, _ = read_clip(p, dict(skip_s=0.5, skip_end_s=0.5, duration_s=None))
    assert [_index(f) for f in frames] == list(range(15, 75))


# read_clip removes the bottom 10 % of the frame
def test_read_clip_crops_the_bottom(tmp_path):
    p = tmp_path / "v.avi"
    _write_video(p, n=10, fps=24, size=(200, 100))
    frames, _ = read_clip(p, dict(skip_s=0.0, crop_bottom=0.1))
    assert frames[0].shape[:2] == (90, 200)


# the grid keeps points everywhere, while keeping only the strongest would put them all in one corner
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


# matching finds the true pairs, and the ratio test rejects an ambiguous point
def test_match_descriptors_mutual_and_ratio():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(60, 128)).astype(np.float32)
    perm = rng.permutation(60)
    b = a[perm] + 0.01 * rng.normal(size=(60, 128)).astype(np.float32)
    m = match_descriptors(a, b, ratio=0.75, mutual=True)
    assert len(m) == 60
    assert np.all(perm[m[:, 1]] == m[:, 0])                       # every match is the true one
    # a descriptor with two equal candidates is ambiguous, so the ratio test rejects it
    b2 = np.vstack([b, b[:1]])
    m2 = match_descriptors(a, b2, ratio=0.75, mutual=False)
    assert perm[0] not in m2[:, 0]


# the mutual check rejects a match that is only nearest in one direction
def test_match_descriptors_mutual_rejects_one_way_matches():
    a = np.zeros((3, 4), np.float32)
    a[0, 0], a[1, 0], a[2, 1] = 1.0, 1.2, 5.0
    b = np.zeros((2, 4), np.float32)
    b[0, 0], b[1, 2] = 1.0, 9.0
    one_way = match_descriptors(a, b, ratio=0.99, mutual=False)
    both = match_descriptors(a, b, ratio=0.99, mutual=True)
    assert {0, 1} <= set(one_way[:, 0].tolist())                  # a0 and a1 both pick b0
    assert both[:, 0].tolist() == [0]                             # only a0 is b0's nearest


# on a synthetic pair, F is found and the image motion is the median displacement of the matches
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


# with fewer matches than min_matches, nothing is estimated
def test_pair_stats_too_few_matches_is_invalid():
    x = np.random.default_rng(4).uniform(0, 100, size=(10, 2))
    row, F, mask = pair_stats(x, x + 1.0, (100, 100), video_rng(0, "a"), V1_CFG)
    assert not row["valid"] and F is None and not mask.any()


# the random generator is the same for the same video and different between videos
def test_video_rng_is_per_video_and_reproducible():
    a1, a2 = video_rng(0, "vid1").random(4), video_rng(0, "vid1").random(4)
    b = video_rng(0, "vid2").random(4)
    assert np.array_equal(a1, a2) and not np.array_equal(a1, b)
