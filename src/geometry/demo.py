# Cours : Sessions 3-4 : figure de contrôle du cœur géométrique sur données synthétiques
"""we made this file to show on one picture that our F estimation works. we build a synthetic pair of
images where 30 % of the matches are wrong, we run our RANSAC and normalized 8-point algorithm,
and we draw the matches it keeps in green, the ones it rejects in red, and some epipolar lines. it
also prints how many true matches were found and how far the estimated F is from the clean data.
run it from the project folder with python -m src.geometry.demo. it writes the figure of the
report straight to report/figures/geometry_synthetic.png"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")                  # draw to a file, no window
import matplotlib.pyplot as plt
import numpy as np

from src.geometry.errors import symmetric_epipolar_distance
from src.geometry.fundamental import estimate_F_ransac
from src.geometry.homogeneous import to_h
from src.geometry.synthetic import two_view_scene
from src.utils.config import REPO_ROOT, load_config, set_seed


# draws the line a x + b y + c = 0 across a w x h image
def _draw_line(ax, l, w, h, **kw):
    a, b, c = l
    if abs(b) > abs(a):                    # rather horizontal: y as a function of x
        xs = np.array([0.0, w])
        ax.plot(xs, -(a * xs + c) / b, **kw)
    else:                                  # rather vertical: x as a function of y
        ys = np.array([0.0, h])
        ax.plot(-(b * ys + c) / a, ys, **kw)


# builds the synthetic pair, estimates F, prints the check and saves the figure
def main() -> None:
    cfg = load_config("configs/geometry.yaml")
    rng = set_seed(cfg["seed"])

    sc = two_view_scene(rng, n=200, noise_px=0.5, outlier_ratio=0.3)     # 200 matches, 30 % wrong
    F, mask, n_iters = estimate_F_ransac(
        sc["x"], sc["xp"], rng, img_shapes=(sc["shape"],) * 2,
        normalization=cfg["fundamental"]["normalization"],
        threshold_px=cfg["fundamental"]["threshold_px"],
        p=cfg["ransac"]["p"], max_iters=cfg["ransac"]["max_iters"])
    err = np.median(symmetric_epipolar_distance(F, sc["x_clean"], sc["xp_clean"]))   # error on noise-free points
    truth = sc["inlier"]
    print(f"F: {mask.sum()} inliers / {len(mask)}, {n_iters} iterations, "
          f"recall {(mask & truth).sum() / truth.sum():.3f}, "
          f"median epipolar distance to clean data {err:.3f} px")

    h, w = sc["shape"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    lines2 = to_h(sc["x"]) @ F.T                                         # epipolar lines in image 2
    for i in np.flatnonzero(mask)[:15]:
        _draw_line(ax, lines2[i], w, h, color="tab:green", lw=0.6, alpha=0.7)
    ax.scatter(*sc["xp"][mask].T, s=6, c="tab:green", label="inliers")
    ax.scatter(*sc["xp"][~mask].T, s=10, c="tab:red", marker="x", label="outliers")
    ax.set(xlim=(0, w), ylim=(h, 0), aspect="equal",
           title=f"Epipolar lines in image 2 (median error {err:.2f} px)")
    ax.legend(loc="lower right", fontsize=8)

    out = REPO_ROOT / "report" / "figures" / "geometry_synthetic.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
