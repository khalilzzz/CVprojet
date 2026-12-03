# Cours : Session 7 : la croissance de l'erreur à trois vues sur des vidéos synthétiques
"""we made this file to check what the three-view error reacts to, on synthetic clips with a known
geometry made by src/geometry/synth_video.py. the same rigid scene is rendered clean, blurred, which
only changes the rendering, and slowly deformed, which is a drift of the 3D scene. the growth of the
error with the frame gap ignores the blur and sees the drift. these are the numbers of the
synthetic check of the report"""
import copy

import pytest

from src.features import video_epipolar as v1
from src.geometry.synth_video import render_video
from src.utils.config import load_config

N = 64


# growth of the three-view error between the gaps k = 5 and k = 24 on one synthetic clip
def _measures(**kw):
    cfg = copy.deepcopy(load_config("configs/pipeline.yaml"))
    cfg["v1"]["three_view"]["gaps"] = [5, 24]
    frames = render_video(seed=0, n_frames=N, **kw)["frames"]
    trip = v1.three_view_table(frames, "synthetic", cfg, 0)
    r = trip[trip["valid"]].groupby("delta")["reproj3_med_px"].median()
    return dict(reproj_growth=r[24] / r[5])


# the three clips, clean, blurred and drifting, computed once for all the tests of the file
@pytest.fixture(scope="module")
def measures():
    return dict(clean=_measures(), blur=_measures(blur_sigma=1.5), drift=_measures(drift_px=4.0))


# blur changes the rendering only, so the growth stays about the same
def test_three_view_growth_ignores_blur(measures):
    ratio = measures["blur"]["reproj_growth"] / measures["clean"]["reproj_growth"]
    assert 0.7 < ratio < 1.35


# a scene that deforms over time makes the error grow much faster
def test_three_view_growth_sees_drift(measures):
    assert measures["drift"]["reproj_growth"] > 1.6 * measures["clean"]["reproj_growth"]
    assert measures["drift"]["reproj_growth"] > 1.6 * measures["blur"]["reproj_growth"]
