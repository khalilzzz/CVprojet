# Cours : Session 7 : tests de la décision des trois règles de la démo
"""we made this file to check src/demo/verdict.py on made-up series where we know the answer. a larger
value at equal motion must be seen, more motion alone must not count as a difference, the three rules
must name the generated clip on either side, and they must stay silent when the motions differ too
much or when too few frames are measured"""
import numpy as np

from src.demo import verdict


# made-up per-frame series where error = factor * motion^0.5 * noise, like the demo measures
def _series(motion, factor, rng, n=120, slope=0.5, noise=0.08):
    m = motion * np.exp(rng.normal(0, 0.3, n))
    err = factor * m ** slope * np.exp(rng.normal(0, noise, n))
    s = {"v1_motion": (m, None), "tv_err": (err, None)}
    s["v3_hf"] = (0.1 * err, None)                                   # follows the error
    s["i1_hf"] = (0.8 / factor * np.exp(rng.normal(0, noise, n)), None)   # lower when generated
    return s


# an error 1.5 times larger at the same motion is seen in all three intervals, each in its own direction
def test_intervals_see_a_larger_error_at_equal_motion():
    rng = np.random.default_rng(0)
    tv, v3, i1 = verdict.intervals(_series(10, 1.0, rng), _series(10, 1.5, rng))
    assert 1.3 < tv["ratio"] < 1.7 and tv["lo"] > 1
    assert v3["call"] == "fake_higher" and i1["call"] == "real_higher"


# a clip that only moves more has a larger raw error but the same law, so no difference
def test_more_motion_alone_is_not_a_difference():
    rng = np.random.default_rng(1)
    real, fake = _series(10, 1.0, rng), _series(16, 1.0, rng)   # the generated clip moves 1.6x more
    tv = verdict.intervals(real, fake)[0]
    assert tv["raw_ratio"] > 1.15
    assert tv["lo"] < 1 < tv["hi"] and tv["call"] == "same"
    assert verdict.decide(real, fake)["decision"] is None


# cameras that move in completely different ranges have almost no common motion
def test_motions_that_do_not_overlap_are_seen():
    rng = np.random.default_rng(2)
    tv = verdict.intervals(_series(2, 1.0, rng), _series(200, 1.5, rng))[0]
    assert tv["overlap"] < verdict.DEFAULTS["min_overlap"]


# with 10 frames nothing is measured and no rule votes
def test_too_few_frames_give_nothing():
    rng = np.random.default_rng(3)
    real, fake = _series(10, 1.0, rng, n=10), _series(10, 1.5, rng, n=10)
    assert all(not np.isfinite(r["ratio"]) for r in verdict.intervals(real, fake))
    d = verdict.decide(real, fake)
    assert d["decision"] is None and all(v["status"] == "wait" for v in d["votes"].values())


# the three rules name the generated clip whatever side it is on, and the live decision has one
# entry per frame
def test_three_rules_name_the_generated_clip_on_either_side():
    rng = np.random.default_rng(4)
    real, fake = _series(10, 1.0, rng), _series(10, 1.5, rng)
    assert verdict.decide(real, fake)["decision"] == 1
    assert verdict.decide(fake, real)["decision"] == 0
    d = verdict.decide(real, fake)
    assert d["count"] == [0, 3] and all(v["status"] == "vote" for v in d["votes"].values())
    run = verdict.live(real, fake)
    assert len(run) == 120 and run[0]["decision"] is None and run[-1]["decision"] == 1


# the same clip twice gives no decision, and cameras that never move the same way give none either
def test_three_rules_stay_silent_without_a_difference():
    rng = np.random.default_rng(5)
    a = _series(10, 1.0, rng)
    assert verdict.decide(a, a)["decision"] is None
    assert verdict.decide(_series(2, 1.0, rng), _series(200, 1.5, rng))["decision"] is None
