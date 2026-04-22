import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knn import euclidean, load_data


CSUB_BLUE = "#003594"
CSUB_GOLD = "#FDB913"

if __name__ == "__main__":
    X_train, y_train, _, _ = load_data()
    X = X_train.astype(float)

    # leave-one-out at k=1 on raw pixels to surface errors
    failures = []
    for i in range(len(X)):
        mask = np.ones(len(X), dtype=bool)
        mask[i] = False
        dists = np.array([euclidean(X[i], t) for t in X[mask]])
        order = np.argsort(dists)
        train_idx = np.where(mask)[0]
        pred = y_train[train_idx[order[0]]]
        if pred != y_train[i]:
            failures.append((i, pred))
    print(f"{len(failures)} LOO failures on raw pixels (k=1, euclidean)")

    shown = failures[:24]
    cols = 6
    rows = (len(shown) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 2.2))
    axes = np.atleast_2d(axes)

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        ax.axis("off")

    for idx, (i, pred) in enumerate(shown):
        ax = axes[idx // cols, idx % cols]
        ax.imshow(X[i].reshape(32, 32), cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(f"true {y_train[i]}   pred {pred}", fontsize=12,
                     color="crimson", fontweight="bold")
        ax.axis("on")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(CSUB_GOLD)
            spine.set_linewidth(2)

    fig.suptitle("Raw-pixel KNN mistakes (k=1, euclidean)",
                 color=CSUB_BLUE, fontweight="bold", fontsize=14)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "raw_mistakes.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")
