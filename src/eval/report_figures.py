"""we made this file to draw again every figure of the report that comes from our pairs, so that
anyone can check them. it reads the per-frame measures from the cache of the demo and of the pair
study (results/demo/cache/), so run the pair study first, otherwise the clips are measured here.
    python -m src.eval.report_figures
it writes to report/figures/:
- equal_motion.png: the three-view error against the image motion for vid6 and vid8, one dot per
  frame, with the fit at equal motion of src/demo/verdict.py
- texture_vid6.png: the steps of the texture change on a crop of vid6 and vid6fake
- noise_vid6.png: the steps of the high-frequency share of the noise on vid6 and vid6fake
- pair_heatmap.png: a copy of results/pair_study/heatmap.png
- demo_v1.jpg, demo_three_view.jpg, demo_texture.jpg, demo_i1.jpg, demo_verdict.jpg: five frames
  of the demo video of vid6, drawn by src/demo/render.py
the synthetic check of F, geometry_synthetic.png, is drawn by python -m src.geometry.demo"""
from __future__ import annotations

import argparse
import shutil

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")                  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator  # noqa: E402

from src.data.normalize import PROCESSED, normalize_video  # noqa: E402
from src.demo import measure, render, verdict  # noqa: E402
from src.eval.pair_study import pair_series  # noqa: E402
from src.features import image_frequency as i1  # noqa: E402
from src.features import video_temporal as v3  # noqa: E402
from src.utils.config import REPO_ROOT, load_config  # noqa: E402

FIG = REPO_ROOT / "report" / "figures"
REAL_DIR, FAKE_DIR = REPO_ROOT / "data/raw/videos/real", REPO_ROOT / "data/raw/videos/fake"
BLUE, RED = "#1f77b4", "#d62728"
# frames of the demo video of vid6 shown in the report: chapter and source frame
DEMO_FRAMES = [("demo_v1", "v1", 27), ("demo_three_view", "tv", 51), ("demo_texture", "v3", 72),
               ("demo_i1", "i1", 93), ("demo_verdict", "summary", 117)]


def configs() -> tuple[dict, dict, dict]:
    dcfg = load_config("configs/demo.yaml")
    cfg = load_config(dcfg["pipeline_config"])
    cfg["demo"] = dcfg["demo"]
    vc = dict(verdict.DEFAULTS, **(dcfg.get("verdict") or {}))
    return dcfg, cfg, vc


# the per-frame curves of one pair, from the cache
def load(real: str, fake: str, cfg: dict, workers: int):
    pr, pf = REAL_DIR / f"{real}.mp4", FAKE_DIR / f"{fake}.mp4"
    ids, (sr, sf), _ = pair_series(pr, pf, cfg, PROCESSED, workers)
    return ids, sr, sf, (pr, pf)


# the normalized frames of a clip, in colour, as the demo reads them
def colour_frames(path, name: str, cfg: dict) -> list[np.ndarray]:
    p = normalize_video(path, cfg["normalize"], out_dir=PROCESSED, name=name)
    return measure.read_clip(p, cfg["frames"])[0]


# ---------------------------------------------------------------- 1. equal motion, vid6 and vid8
# one dot per frame, the common range of motion in grey, and the two fitted lines of the
# equal-motion comparison, y = A m^b for the real clip and e^c A m^b for the generated one
def eqm_panel(ax, real, fake, xt, yt, cfg, vc, workers) -> None:
    _, sr, sf, _ = load(real, fake, cfg, workers)
    lr, mr = verdict._clean(sr["tv_err"][0], sr["v1_motion"][0], vc["min_motion_px"])
    lf, mf = verdict._clean(sf["tv_err"][0], sf["v1_motion"][0], vc["min_motion_px"])
    a, b, c = verdict._fit(lr, mr, lf, mf)
    raw = np.exp(np.median(lf) - np.median(lr))
    print(f"[figures] {real}: raw ratio {raw:.3f}, at equal motion e^c = {np.exp(c):.3f}, slope b = {b:.3f}, "
          f"motion overlap {verdict.motion_overlap(mr, mf):.2f}")
    ax.scatter(np.exp(mr), np.exp(lr), s=7, c=BLUE, alpha=0.55, label="real clip, one dot per frame")
    ax.scatter(np.exp(mf), np.exp(lf), s=7, c=RED, alpha=0.55, label="generated clip")
    lo, hi = max(mr.min(), mf.min()), min(mr.max(), mf.max())
    ax.axvspan(np.exp(lo), np.exp(hi), color="0.87", zorder=0, label="common range of motion")
    g = np.linspace(min(mr.min(), mf.min()), max(mr.max(), mf.max()), 50)
    ax.plot(np.exp(g), np.exp(a + b * g), c=BLUE, lw=2, label=r"fitted $y$, real: $A\,m^b$")
    ax.plot(np.exp(g), np.exp(a + c + b * g), c=RED, lw=2, ls="--", label=r"fitted $y$, generated: $e^c A\,m^b$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis, t in ((ax.xaxis, xt), (ax.yaxis, yt)):
        axis.set_major_locator(FixedLocator(t))
        axis.set_major_formatter(FixedFormatter([str(v) for v in t]))
        axis.set_minor_locator(NullLocator())
    ax.set_xlabel("image motion $m$ (px)")
    ax.set_title(f"{real}: raw ratio {raw:.2f}, at equal motion $e^c$ = {np.exp(c):.2f}", fontsize=9)
    ax.grid(alpha=0.3)


def equal_motion(cfg, vc, workers) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), dpi=200)
    eqm_panel(axs[0], "vid6", "vid6fake", [10, 15, 20, 30, 40], [0.3, 0.4, 0.6, 0.8, 1.0, 1.5], cfg, vc, workers)
    eqm_panel(axs[1], "vid8", "vid8fake2", [7, 10, 15, 20, 30], [0.4, 0.5, 0.6, 0.8, 1.0], cfg, vc, workers)
    axs[0].set_ylabel("three-view error $y$ (px)")
    hd, lb = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(hd, lb, loc="lower center", ncol=5, fontsize=7.5, frameon=False)
    fig.savefig(FIG / "equal_motion.png")
    plt.close(fig)


# the frame whose value is closest to the median of the clip, so the figure shows a typical frame
def typical(v: np.ndarray) -> tuple[int, float, float]:
    ok = np.isfinite(v)
    med = np.median(v[ok])
    t = int(np.nanargmin(np.where(ok, np.abs(v - med), np.nan)))
    return t, float(v[t]), float(med)


# ---------------------------------------------------------------- 2. texture change, vid6
# for the real and the generated clip: a crop of frame t - 1, its fine details, the details of
# frame t brought back onto t - 1 by the flow, and the change divided by the detail level
def texture(grays, series, size: int = 160) -> None:
    fig, axs = plt.subplots(2, 4, figsize=(10, 5.3), dpi=200)
    im = None
    for row, (g, s, name) in enumerate(zip(grays, series, ("real", "generated"))):
        t, val, med = typical(s["v3_hf"][0])
        a, b = g[t - 1], g[t]
        ha, hres, ok, mag = v3._warp_residual(a, b)
        h, w = a.shape
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        fwd = v3._flow(a, b)
        hb_back = cv2.remap(v3._highpass(b), gx + fwd[..., 0], gy + fwd[..., 1], cv2.INTER_LINEAR)
        # crop: a textured window (detail in the top quarter) where almost every pixel passes the
        # forward-backward check, and among them the one whose own value is closest to the value
        # of the frame, so the crop is typical of the frame
        wins = []
        for y in range(0, h - size, 20):
            for x in range(0, w - size, 20):
                o = ok[y:y + size, x:x + size]
                if o.mean() > 0.95:
                    dw = 1.4826 * np.median(np.abs(ha[y:y + size, x:x + size])) + 1e-6
                    wins.append((dw, float(np.median(hres[y:y + size, x:x + size][o]) / dw), y, x))
        q = np.quantile([wv[0] for wv in wins], 0.75)
        dw, vw, y, x = min((wv for wv in wins if wv[0] >= q), key=lambda wv: abs(wv[1] - val))
        sl = np.s_[y:y + size, x:x + size]
        r = np.where(ok, hres / dw, np.nan)[sl]
        print(f"[figures] texture {name}: frame {t}, value {val:.3f}, clip median {med:.3f}, crop value {vw:.3f}")
        lim = 2.5 * dw
        axs[row, 0].imshow(a[sl], cmap="gray", vmin=0, vmax=255)
        axs[row, 1].imshow(ha[sl], cmap="gray", vmin=-lim, vmax=lim)
        axs[row, 2].imshow(hb_back[sl], cmap="gray", vmin=-lim, vmax=lim)
        cmap = plt.get_cmap("magma").copy()
        cmap.set_bad("#4da6ff")
        im = axs[row, 3].imshow(r, cmap=cmap, vmin=0, vmax=1.5, interpolation="nearest")
        axs[row, 0].set_ylabel(f"{name}\nframe {t} of the clip", fontsize=9)
        axs[row, 3].set_xlabel(f"median {vw:.2f} (whole frame {val:.2f})", fontsize=8)
        for ax in axs[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    heads = ["1. frame $a=t-1$\n(crop of %d px)" % size, "2. details $D(a)$", "3. details of $b=t$,\nbrought back onto $a$",
             "4. change $r$ / detail level\n(blue: removed by the check)"]
    for ax, hd in zip(axs[0], heads):
        ax.set_title(hd, fontsize=8.5)
    cb = fig.colorbar(im, ax=axs[:, 3], fraction=0.05, pad=0.13)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(FIG / "texture_vid6.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 3. noise spectrum, vid6
# for the real and the generated clip: a zoom on the frame, its noise residual and the power
# spectrum of the residual, then the power against the frequency averaged over all the frames
def noise(grays, series, c: dict, zoom: int = 96) -> None:
    fig = plt.figure(figsize=(10, 5.0), dpi=200)
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.35])
    prof_ax = fig.add_subplot(gs[:, 3])
    for row, (g, s, name, col) in enumerate(zip(grays, series, ("real", "generated"), (BLUE, RED))):
        t, val, med = typical(s["i1_hf"][0])
        hval, logp = i1.frame_hf_ratio(g[t], c)
        res = i1.noise_residual(g[t], c.get("median_ksize", 3))
        sq, rq = i1._center_square(g[t], c["crop"]), i1._center_square(res, c["crop"])
        c0 = (sq.shape[0] - zoom) // 2
        zs = np.s_[c0:c0 + zoom, c0:c0 + zoom]
        print(f"[figures] noise {name}: frame {t}, value {val:.3f}, clip median {med:.3f}")
        ax0, ax1, ax2 = (fig.add_subplot(gs[row, k]) for k in range(3))
        ax0.imshow(sq[zs], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax1.imshow(rq[zs], cmap="gray", vmin=-8, vmax=8, interpolation="nearest")
        n = logp.shape[0]
        lo, hi = np.percentile(logp, [2, 99.8])
        ax2.imshow(logp, cmap="inferno", vmin=lo, vmax=hi, extent=(-0.5, 0.5, 0.5, -0.5))
        ax2.add_patch(Circle((0, 0), 0.25, fill=False, ec="cyan", lw=1.2))
        ax2.set_xticks([-0.5, -0.25, 0, 0.25, 0.5])
        ax2.set_yticks([])
        ax2.tick_params(labelsize=6)
        ax0.set_ylabel(f"{name}\nframe {t} of the clip", fontsize=9)
        ax2.set_title(f"$h$ = {hval:.2f} (share outside the circle)", fontsize=8)
        for ax in (ax0, ax1):
            ax.set_xticks([])
            ax.set_yticks([])
        if row == 0:
            ax0.set_title(f"frame, {zoom}$\\times${zoom} px zoom", fontsize=8.5)
            ax1.set_title("1. noise $\\rho$ = frame $-$ median 3$\\times$3", fontsize=8.5)
            ax2.set_title("2. power spectrum of $\\rho$ (512$\\times$512)\n" + ax2.get_title(), fontsize=8)
        else:
            ax2.set_xlabel("frequency $f_x$ (cycle/px)", fontsize=7)
        # radial profile of every frame (mean power of a ring / mean power), averaged over the clip
        f = i1.radial_frequency(n)
        edges = np.linspace(0, 0.5, 26)
        k = np.digitize(f, edges) - 1
        keep = (f > 0) & (k < 25)
        cnt = np.bincount(k[keep], minlength=25)
        profs = []
        for gt in g:
            p = 10.0 ** i1.frame_hf_ratio(gt, c)[1]
            profs.append(np.bincount(k[keep], weights=p[keep], minlength=25) / cnt / p[f > 0].mean())
        prof_ax.plot(0.5 * (edges[1:] + edges[:-1]), np.mean(profs, axis=0), c=col, lw=2,
                     label=f"{name} (clip median $h$ = {med:.2f})")
    prof_ax.axvspan(0.25, 0.5, color="0.9", zorder=0)
    prof_ax.text(0.375, 0.02, "high frequency", ha="center", va="bottom", fontsize=8,
                 transform=prof_ax.get_xaxis_transform())
    prof_ax.set_yscale("log")
    prof_ax.set_xlim(0, 0.5)
    prof_ax.set_xlabel("frequency $|f|$ (cycle/px)", fontsize=8)
    prof_ax.set_ylabel("power of a ring / mean power", fontsize=8)
    prof_ax.set_title("3. power against frequency,\nmean over all the frames", fontsize=8.5)
    prof_ax.tick_params(labelsize=7)
    prof_ax.legend(fontsize=7.5)
    prof_ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "noise_vid6.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 4. frames of the demo video
def demo_frames(ids, colour, cfg, dcfg, workers) -> None:
    grays = [[cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in c] for c in colour]
    norm = [normalize_video(p, cfg["normalize"], out_dir=PROCESSED, name=i)
            for p, i in zip((REAL_DIR / "vid6.mp4", FAKE_DIR / "vid6fake.mp4"), ids)]
    meas = measure.measure_clips([(i, p, g) for i, p, g in zip(ids, norm, grays)], cfg, workers=workers)
    meas = [meas[i] for i in ids]
    series = [measure.indicator_series(m) for m in meas]
    vcfg = dict(dcfg.get("verdict") or {}, seed=cfg.get("seed", 0))
    ints = verdict.intervals(series[0], series[1], vcfg)
    rend = render.Renderer(tuple(ids), tuple(colour), tuple(meas), tuple(series), 24.0, cfg["demo"],
                           [c["key"] for c in dcfg["chapters"]], intervals=ints, verdict_cfg=vcfg)
    for name, chapter, t in DEMO_FRAMES:
        cv2.imwrite(str(FIG / f"{name}.jpg"), rend.frame(t, chapter), [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> None:
    ap = argparse.ArgumentParser(description="Draw the figures of the report from the measured pairs.")
    ap.add_argument("--workers", type=int, default=4, help="processes, only used if a clip is not in the cache")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    dcfg, cfg, vc = configs()
    equal_motion(cfg, vc, args.workers)

    ids, sr, sf, (pr, pf) = load("vid6", "vid6fake", cfg, args.workers)
    colour = [colour_frames(p, i, cfg) for p, i in zip((pr, pf), ids)]
    n = min(len(c) for c in colour)
    colour = [c[:n] for c in colour]
    grays = [[cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in c] for c in colour]
    texture(grays, [sr, sf])
    noise(grays, [sr, sf], cfg["i1"])
    demo_frames(ids, colour, cfg, dcfg, args.workers)

    heat = REPO_ROOT / "results" / "pair_study" / "heatmap.png"
    if heat.exists():
        shutil.copyfile(heat, FIG / "pair_heatmap.png")
    else:
        print("[figures] results/pair_study/heatmap.png not found: run python -m src.eval.pair_study first")
    print(f"[figures] done -> {FIG}")


if __name__ == "__main__":
    main()
