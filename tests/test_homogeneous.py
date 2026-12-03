# Cours : Session 4 (Stereo) : tests des coordonnées homogènes
"""we made this file to check the small projective tools of src/geometry/homogeneous.py: going to
homogeneous coordinates and back, and the cross product matrix [t]x used to build cameras"""
import numpy as np

from src.geometry.homogeneous import from_h, skew, to_h


# adding a 1 then dividing by it gives the same points back, even after scaling
def test_to_from_h_roundtrip():
    pts = np.array([[1.0, 2.0], [3.5, -4.0]])
    assert np.allclose(from_h(to_h(pts) * 7.0), pts)


# [t]x v must equal the cross product t x v, and [t]x must be antisymmetric
def test_skew_is_cross_product():
    rng = np.random.default_rng(0)
    t, v = rng.normal(size=3), rng.normal(size=3)
    assert np.allclose(skew(t) @ v, np.cross(t, v))
    assert np.allclose(skew(t), -skew(t).T)
