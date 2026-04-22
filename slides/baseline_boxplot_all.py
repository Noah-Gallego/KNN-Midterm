import os
import sys

import matplotlib.pyplot as plt
import numpy as np


CSUB_BLUE = "#003594"
CSUB_GOLD = "#FDB913"


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    data = np.load(os.path.join(here, "baseline_cv.npz"))
    names = ["euclidean", "manhattan", "chebyshev", "minkowski"]
    ks = list(range(1, 16))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes = axes.ravel()
    for ax, name in zip(axes, names):
        mat = data[name]
        medians = np.median(mat, axis=1)
        bp = ax.boxplot(mat.T, positions=ks, widths=0.55, patch_artist=True,
                        boxprops=dict(facecolor=CSUB_BLUE, edgecolor="black", alpha=0.55),
                        medianprops=dict(color=CSUB_GOLD, linewidth=2),
                        whiskerprops=dict(color="black"),
                        capprops=dict(color="black"),
                        flierprops=dict(marker="o", markersize=2,
                                        markerfacecolor="gray", alpha=0.25))
        ax.plot(ks, medians, color=CSUB_GOLD, marker="o", linewidth=2, zorder=5,
                markeredgecolor="black", markersize=6)
        ax.set_xlabel("k")
        ax.set_ylabel("accuracy")
        ax.set_ylim(0, 1.0)
        ax.set_title(name, color=CSUB_BLUE, fontweight="bold", fontsize=14)
        ax.set_xticks(ks)
        ax.grid(True, alpha=0.3)

    fig.suptitle("accuracy by k, 5,000 shuffles per box",
                 color=CSUB_BLUE, fontweight="bold", fontsize=16, y=1.0)
    fig.tight_layout()
    out = os.path.join(here, "assets", "baseline_boxplots_all.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")
