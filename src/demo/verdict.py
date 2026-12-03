# Cours : Sessions 7 (trois vues), 6 (flot, texture), 1-2 (bruit, Fourier) et 3 (mouvement image) : décision des trois règles
"""we made this file to say which of two clips of the same scene looks generated. it uses three
values, and each one gives one rule that we derived from the physics of a camera before looking at
the data:
    three-view reprojection error (tv_err, session 7): the generated clip has the larger error,
        because its frames do not come from one rigid scene seen by one camera
    texture change after flow compensation (v3_hf, sessions 3 and 6): the generated clip has the
        larger change, because its fine texture is redrawn at every frame
    high frequency share of the noise (i1_hf, sessions 1-2): the generated clip has the smaller
        share, because it has no sensor noise and its decoder smooths the finest details
each rule votes for one clip, and the clip named by at least two rules out of three is called
generated. no rule is more important than another.
the image motion (v1_motion) does not vote. it is the variable we correct for: all three values
change when the camera moves more, and the generated camera often moves less, so each rule compares
the two clips at equal motion. on the frames of both clips we fit
    log value = a + b * log motion + c * is_second_clip
and exp of c tells how many times larger the value of the second clip is at the same motion. a rule
does not vote when this ratio is within 5 % of 1, when the motions of the two clips barely overlap
(the fit would have to guess), or when too few frames are measured.
decide gives the decision with all the frames, live gives it at every frame with the frames seen so
far, so the demo shows whether the decision changes. intervals gives, for the same three values, a
95 % interval of the ratio from a bootstrap that draws blocks of 12 consecutive frames, because frames
next to each other are not independent. the demo prints these intervals next to the votes, they do
not change the decision. all of this compares two clips of the same scene, it is not a detector"""
from __future__ import annotations

import numpy as np

# default settings, the demo can change them in the verdict block of configs/demo.yaml
DEFAULTS = dict(motion="v1_motion", min_motion_px=0.3, min_overlap=0.3, min_frames=24,
                n_boot=1000, block=12, seed=0)

LABELS = dict(tv_err="erreur à trois vues", v3_hf="changement de texture",
              i1_hf="bruit en haute fréquence")
SHORT = dict(tv_err="Trois vues", v3_hf="Texture", i1_hf="Bruit")

# the three rules: for each value, the clip that looks generated is the one where it is higher,
# or lower for the high frequency share of the noise
RULES = dict(tv_err="higher", v3_hf="higher", i1_hf="lower")
DEAD_ZONE = 0.05       # a ratio within 5 % of 1 does not vote, it is the size of the ransac noise


# keeps the frames where both the value and the motion are measured and the camera moves at
# least min_motion pixels, and returns their logs
def _clean(values: np.ndarray, motion: np.ndarray, min_motion: float):
    ok = np.isfinite(values) & np.isfinite(motion) & (values > 0) & (motion > min_motion)
    return np.log(values[ok]), np.log(motion[ok])


# least squares of log value on 1, log motion and is_second_clip, it returns a, b and c
def _fit(lr, mr, lf, mf) -> np.ndarray:
    y = np.r_[lr, lf]
    X = np.c_[np.ones(len(y)), np.r_[mr, mf], np.r_[np.zeros(len(lr)), np.ones(len(lf))]]
    return np.linalg.lstsq(X, y, rcond=None)[0]


# indices of a moving-block bootstrap sample: random blocks of `block` consecutive frames,
# glued together until n frames
def _blocks(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    block = min(block, n)
    k = int(np.ceil(n / block))                            # number of blocks needed
    starts = rng.integers(0, n - block + 1, k)
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


# share of the frames of both clips whose motion is inside the range that both clips cover
# 0 means the two cameras never move the same way, so they cannot be compared
def motion_overlap(mr: np.ndarray, mf: np.ndarray) -> float:
    lo, hi = max(mr.min(), mf.min()), min(mr.max(), mf.max())
    if hi <= lo:
        return 0.0
    m = np.r_[mr, mf]
    return float(np.mean((m >= lo) & (m <= hi)))


# generated / real ratio of the value `key` at equal motion, with its 95 % interval
# real and fake are the series given by measure.indicator_series. it also returns the motion
# overlap and the plain ratio of the medians, without the motion correction
def ratio_at_equal_motion(real: dict, fake: dict, key: str, c: dict,
                          rng: np.random.Generator) -> dict:
    lr, mr = _clean(real[key][0], real[c["motion"]][0], c["min_motion_px"])
    lf, mf = _clean(fake[key][0], fake[c["motion"]][0], c["min_motion_px"])
    out = dict(key=key, n_real=len(lr), n_fake=len(lf), ratio=np.nan, lo=np.nan, hi=np.nan,
               overlap=np.nan, raw_ratio=np.nan)
    if min(len(lr), len(lf)) < c["min_frames"]:
        return out                                         # too few measured frames
    out["overlap"] = motion_overlap(mr, mf)
    out["raw_ratio"] = float(np.exp(np.median(lf) - np.median(lr)))
    out["ratio"] = float(np.exp(_fit(lr, mr, lf, mf)[2]))  # this is exp of c
    boot = []
    for _ in range(int(c["n_boot"])):                      # same fit on resampled frames
        i, j = _blocks(len(lr), c["block"], rng), _blocks(len(lf), c["block"], rng)
        boot.append(_fit(lr[i], mr[i], lf[j], mf[j])[2])
    out["lo"], out["hi"] = (float(v) for v in np.exp(np.percentile(boot, [2.5, 97.5])))
    return out


# reads one interval: "fake_higher" if it is above 1, "real_higher" if below, else "same"
def _call(r: dict) -> str:
    if not np.isfinite(r["ratio"]):
        return "n/a"
    return "fake_higher" if r["lo"] > 1 else "real_higher" if r["hi"] < 1 else "same"


# the ratio and its 95 % interval for each of the three values, in the order of RULES. the demo
# shows them next to the votes; they do not change the decision, which comes from decide
def intervals(real: dict, fake: dict, cfg: dict | None = None) -> list[dict]:
    c = dict(DEFAULTS, **(cfg or {}))
    rng = np.random.default_rng(c["seed"])
    out = [ratio_at_equal_motion(real, fake, key, c, rng) for key in RULES]
    for r in out:
        r["call"] = _call(r)
    return out


# ---------------------------------------------------------------- decision of the three rules
# which of two clips a and b looks generated, using only the frames before `upto`. the clips are not
# told apart by their names: for each rule we fit the ratio b / a at equal motion like above, and the
# rule votes for b, for a, or not at all when the ratio is within the dead zone, when the motions do
# not overlap enough, or when too few frames are measured yet. the clip that gets at least two
# votes out of three is called generated, otherwise there is no decision
def decide(a: dict, b: dict, cfg: dict | None = None, upto: int | None = None) -> dict:
    c = dict(DEFAULTS, **(cfg or {}))
    votes = {}
    for key, rule in RULES.items():
        la, ma = _clean(a[key][0][:upto], a[c["motion"]][0][:upto], c["min_motion_px"])
        lb, mb = _clean(b[key][0][:upto], b[c["motion"]][0][:upto], c["min_motion_px"])
        v = dict(ratio=np.nan, vote=None, status="wait")              # wait: not enough frames yet
        if min(len(la), len(lb)) >= c["min_frames"]:
            v["ratio"] = float(np.exp(_fit(la, ma, lb, mb)[2]))
            if motion_overlap(ma, mb) < c["min_overlap"]:
                v["status"] = "not_comparable"
            elif abs(np.log(v["ratio"])) < np.log1p(DEAD_ZONE):
                v["status"] = "small"                                    # less than 5 % apart
            else:
                b_higher = v["ratio"] > 1
                v["vote"] = int(b_higher == (rule == "higher"))         # 1 means clip b looks generated
                v["status"] = "vote"
        votes[key] = v
    count = [sum(v["vote"] == side for v in votes.values()) for side in (0, 1)]
    decision = next((side for side in (0, 1) if count[side] >= 2 and count[side] > count[1 - side]), None)
    return dict(decision=decision, votes=votes, count=count)


# the decision at every frame t, using the frames 0 to t of both clips, so the demo can show
# whether it changes its mind while the clips play
def live(a: dict, b: dict, cfg: dict | None = None) -> list[dict]:
    n = min(len(a["v1_motion"][0]), len(b["v1_motion"][0]))
    return [decide(a, b, cfg, t + 1) for t in range(n)]


# one ratio as a french sentence, for example 'erreur à trois vues : IA = 1,54 × réel [1,40 ; 1,65]'
def describe(r: dict) -> str:
    if not np.isfinite(r["ratio"]):
        return f"{LABELS.get(r['key'], r['key'])} : non mesurable"
    f = lambda v: f"{v:.2f}".replace(".", ",")  # noqa: E731   french decimal comma
    return f"{LABELS.get(r['key'], r['key'])} : IA = {f(r['ratio'])} × réel [{f(r['lo'])} ; {f(r['hi'])}]"


# the intervals as flat rows, for the csv written next to the demo video
def rows(ints: list[dict]) -> list[dict]:
    return [dict(indicator=r["key"], ratio_at_equal_motion=r["ratio"], ci_low=r["lo"],
                 ci_high=r["hi"], raw_ratio=r["raw_ratio"], motion_overlap=r["overlap"],
                 n_real=r["n_real"], n_fake=r["n_fake"], call=r["call"]) for r in ints]
