# Cours : Sessions 1-7 (mouvement V1, trois vues, V3, I1) : étude des paires réel / généré
"""Study of our real / generated pairs: which measure differs between a real clip and the
generated clip of the same scene, and in which direction?

No decision is taken here. For every pair and every measure:
- the per-frame values of both clips come from the demo measures (src/demo/measure.py, cached
  in results/demo/cache/): image motion, three-view reprojection error, V3 texture change,
  I1 high-frequency share of the noise;
- raw comparison: median over the frames, generated / real ratio of the medians, 95 % interval
  by a moving-block bootstrap of the frames of each clip;
- comparison at equal image motion (three views, V3, I1): the log-linear fit of
  src/demo/verdict.py, with the share of frames in the common motion range.

Then, per measure: in how many pairs is the generated clip higher, lower, or not different.

    python -m src.eval.pair_study                 # pairs of configs/pair_study.yaml
    python -m src.eval.pair_study --workers 8

Output in results/pair_study/: per_pair.csv (one row per pair and measure), summary.csv,
heatmap.png.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data.normalize import PROCESSED, normalize_video
from src.demo import measure, verdict
from src.utils.config import REPO_ROOT, load_config

# key, label, compared at equal motion too
PER_FRAME = [
    ("v1_motion", "V1 image motion (px)", False),
    ("tv_err", "three-view reprojection error (px)", True),
    ("v3_hf", "V3 texture change after flow (/ noise)", True),
    ("i1_hf", "I1 high-frequency share of the noise", True),
]
LABELS = {k: lab for k, lab, _ in PER_FRAME}


# ---------------------------------------------------------------- measures of one pair
def pair_series(real: Path, fake: Path, cfg: dict, out_dir: Path, workers: int) -> tuple[list, list, list]:
    """Indicator series of both clips (demo measures, cached)."""
    paths = [real, fake]
    ids = [p.stem for p in paths]
    if ids[0] == ids[1]:
        ids = [ids[0] + "_real", ids[1] + "_fake"]
    norm = [normalize_video(p, cfg["normalize"], out_dir=out_dir, name=i) for p, i in zip(paths, ids)]
    colour, fps = zip(*[measure.read_clip(p, cfg["frames"]) for p in norm])
    n = min(len(c) for c in colour)
    grays = [[cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in c[:n]] for c in colour]
    del colour
    meas = measure.measure_clips([(i, p, g) for i, p, g in zip(ids, norm, grays)], cfg,
                                 workers=workers, log=lambda s: print(s, flush=True))
    series = [measure.indicator_series(meas[i]) for i in ids]
    return ids, series, [g[0].shape for g in grays]


# ---------------------------------------------------------------- statistics
def _block_draw(x: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    block = min(block, len(x))
    starts = rng.integers(0, len(x) - block + 1, int(np.ceil(len(x) / block)))
    return np.concatenate([x[s:s + block] for s in starts])[:len(x)]


def median_ratio(a: np.ndarray, b: np.ndarray, n_boot: int, block: int,
                 rng: np.random.Generator) -> dict:
    """median(b) / median(a) with a 95 % moving-block bootstrap interval (frames of each clip
    resampled separately; the order of the frames is kept inside a block)."""
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    out = dict(real=np.nan, fake=np.nan, ratio=np.nan, lo=np.nan, hi=np.nan, n_real=len(a), n_fake=len(b))
    if min(len(a), len(b)) < max(block, 10):
        return out
    ma, mb = np.median(a), np.median(b)
    out.update(real=float(ma), fake=float(mb))
    if ma <= 0 or mb <= 0:
        return out
    boot = [np.median(_block_draw(b, block, rng)) / np.median(_block_draw(a, block, rng))
            for _ in range(n_boot)]
    out.update(ratio=float(mb / ma), lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)))
    return out


def call(lo: float, hi: float) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return ""
    return "fake_higher" if lo > 1 else "fake_lower" if hi < 1 else "same"


def sign_test(k: int, n: int) -> float:
    """Two-sided binomial test of k successes out of n against 1/2."""
    if n == 0:
        return np.nan
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def study_pair(ids, series, sc: dict, vcfg: dict, rng) -> list[dict]:
    sr, sf = series
    rows = []
    for key, _, motion_dep in PER_FRAME:
        r = median_ratio(sr[key][0], sf[key][0], int(sc["n_boot"]), int(sc["block"]), rng)
        row = dict(real_id=ids[0], fake_id=ids[1], key=key, **r, call=call(r["lo"], r["hi"]))
        if motion_dep:
            m = verdict.ratio_at_equal_motion(sr, sf, key, dict(vcfg, n_boot=int(sc["n_boot"])), rng)
            row.update(ratio_eqm=m["ratio"], lo_eqm=m["lo"], hi_eqm=m["hi"], motion_overlap=m["overlap"],
                       call_eqm=call(m["lo"], m["hi"]) if m["overlap"] >= vcfg["min_overlap"] else "not_comparable")
        rows.append(row)
    return rows


def summarize(d: pd.DataFrame) -> pd.DataFrame:
    out = []
    for key in [k for k, *_ in PER_FRAME]:
        x = d[d.key == key]
        ratio = x.ratio.astype(float)
        fin = ratio[np.isfinite(ratio)]
        row = dict(key=key, label=LABELS[key], n_pairs=len(fin),
                   fake_higher=int((x.call == "fake_higher").sum()),
                   fake_lower=int((x.call == "fake_lower").sum()),
                   same=int((x.call == "same").sum()),
                   ratio_gt_1=int((fin > 1).sum()),
                   median_ratio=float(np.median(fin)) if len(fin) else np.nan,
                   sign_test_p=sign_test(int((fin > 1).sum()), len(fin)))
        if "call_eqm" in x and x.call_eqm.notna().any():
            row.update(eqm_comparable=int(x.call_eqm.isin(["fake_higher", "fake_lower", "same"]).sum()),
                       eqm_fake_higher=int((x.call_eqm == "fake_higher").sum()),
                       eqm_fake_lower=int((x.call_eqm == "fake_lower").sum()),
                       eqm_same=int((x.call_eqm == "same").sum()))
        out.append(row)
    return pd.DataFrame(out)


def heatmap(d: pd.DataFrame, path: Path) -> None:
    """log2 of the generated / real ratio per pair and measure; * = 95 % interval excludes 1."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k, *_ in PER_FRAME]
    pairs = list(dict.fromkeys(d.fake_id))
    M = np.full((len(keys), len(pairs)), np.nan)
    S = np.full(M.shape, "", dtype=object)
    for _, r in d.iterrows():
        i, j = keys.index(r.key), pairs.index(r.fake_id)
        if np.isfinite(r.ratio) and r.ratio > 0:
            M[i, j] = np.log2(r.ratio)
        S[i, j] = "*" if r.get("call") in ("fake_higher", "fake_lower") else ""
    fig, ax = plt.subplots(figsize=(2.5 + 0.75 * len(pairs), 0.8 * len(keys) + 2.2))
    lim = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1
    lim = min(max(lim, 0.5), 2.0)
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{2 ** M[i, j]:.2f}{S[i, j]}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(pairs)), pairs, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(keys)), [LABELS[k] for k in keys], fontsize=8)
    fig.colorbar(im, ax=ax, label="log2(generated / real)")
    ax.set_title("Generated / real ratio of the medians (* : 95 % interval excludes 1)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Which measures differ between real and generated clips of our pairs?")
    ap.add_argument("--config", default="configs/pair_study.yaml")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()
    sc = load_config(args.config)
    dcfg = load_config(sc["demo_config"])
    cfg = load_config(dcfg["pipeline_config"])
    cfg["demo"] = dcfg["demo"]
    out_dir = PROCESSED
    if int(sc["short_side"]) != int(cfg["normalize"]["short_side"]):
        cfg["normalize"] = {**cfg["normalize"], "short_side": int(sc["short_side"])}
        out_dir = PROCESSED.parent / f"videos_{sc['short_side']}"
    vcfg = dict(verdict.DEFAULTS, **(dcfg.get("verdict") or {}))
    workers = args.workers or int(cfg["demo"].get("workers", 6))
    rng = np.random.default_rng(sc.get("seed", 0))
    out = REPO_ROOT / sc["output"]
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for real, fake in sc["pairs"]:
        real, fake = REPO_ROOT / real, REPO_ROOT / fake
        if not (real.exists() and fake.exists()):
            print(f"[study] missing {real.name if not real.exists() else fake.name}: pair skipped")
            continue
        src_fps = [cv2.VideoCapture(str(p)).get(cv2.CAP_PROP_FPS) for p in (real, fake)]
        ids, series, shapes = pair_series(real, fake, cfg, out_dir, workers)
        for r in study_pair(ids, series, sc, vcfg, rng):
            r.update(fps_real=round(src_fps[0], 2), fps_fake=round(src_fps[1], 2),
                     size=f"{shapes[0][1]}x{shapes[0][0]}")
            rows.append(r)
        print(f"[study] {ids[0]} vs {ids[1]} done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out / "per_pair.csv", index=False)
    s = summarize(d)
    s.to_csv(out / "summary.csv", index=False)
    heatmap(d, out / "heatmap.png")

    pd.set_option("display.width", 250)
    tag = d.call.map({"fake_higher": " +", "fake_lower": " -", "same": " ="}).fillna("")
    cell = d.ratio.map(lambda v: f"{v:.2f}" if np.isfinite(v) else "nan") + tag
    tab = d.assign(cell=cell).pivot(index="key", columns="fake_id", values="cell")
    print("\ngenerated / real ratio of the medians (+ / - : 95 % interval above / below 1, = : not different)")
    print(tab.loc[[k for k, *_ in PER_FRAME], list(dict.fromkeys(d.fake_id))].to_string())
    eq = d.dropna(subset=["call_eqm"])
    if len(eq):
        tag = eq.call_eqm.map({"fake_higher": " +", "fake_lower": " -", "same": " =", "not_comparable": " nc"})
        cell = eq.ratio_eqm.map(lambda v: f"{v:.2f}" if np.isfinite(v) else "nan") + tag
        print("\nsame, at equal image motion (nc: motions of the two clips too different)")
        print(eq.assign(cell=cell).pivot(index="key", columns="fake_id", values="cell")
              .loc[[k for k, _, m in PER_FRAME if m], list(dict.fromkeys(d.fake_id))].to_string())
    print("\nsummary per measure")
    print(s.drop(columns="label").to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"\n[study] -> {out}")


if __name__ == "__main__":
    main()
