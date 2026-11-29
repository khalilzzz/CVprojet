import numpy as np

from src.geometry.homogeneous import from_h, skew, to_h


def test_to_from_h_roundtrip():
    pts = np.array([[1.0, 2.0], [3.5, -4.0]])
    assert np.allclose(from_h(to_h(pts) * 7.0), pts)


def test_skew_is_cross_product():
    rng = np.random.default_rng(0)
    t, v = rng.normal(size=3), rng.normal(size=3)
    assert np.allclose(skew(t) @ v, np.cross(t, v))
    assert np.allclose(skew(t), -skew(t).T)
