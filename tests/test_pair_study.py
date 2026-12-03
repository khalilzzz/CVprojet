# Cours : hors cours (statistiques) : tests de l'étude des paires
"""we made this file to check the statistics of the pair study in src/eval/pair_study.py. the ratio of
the medians and its bootstrap interval must see a real shift and not plain noise, and the sign test
must give the right probabilities"""
import numpy as np

from src.eval import pair_study as ps


# a 1.5x shift is found with an interval above 1, pure noise gives no difference
def test_median_ratio_detects_a_shift_and_not_noise():
    rng = np.random.default_rng(0)
    a = np.exp(rng.normal(0, 0.1, 140))
    r = ps.median_ratio(a, 1.5 * np.exp(rng.normal(0, 0.1, 140)), 500, 12, rng)
    assert 1.4 < r["ratio"] < 1.6 and ps.call(r["lo"], r["hi"]) == "fake_higher"
    r = ps.median_ratio(a, np.exp(rng.normal(0, 0.1, 140)), 500, 12, rng)
    assert ps.call(r["lo"], r["hi"]) == "same"


# with 5 frames nothing is computed
def test_median_ratio_needs_enough_frames():
    rng = np.random.default_rng(1)
    r = ps.median_ratio(np.ones(5), np.ones(5), 100, 12, rng)
    assert not np.isfinite(r["ratio"]) and ps.call(r["lo"], r["hi"]) == ""


# 10 out of 10 is very unlikely by chance, 5 out of 10 is what chance gives, 8 out of 10 gives p = 0.109
def test_sign_test():
    assert ps.sign_test(10, 10) < 0.002
    assert ps.sign_test(5, 10) == 1.0
    assert abs(ps.sign_test(8, 10) - 0.109375) < 1e-9
