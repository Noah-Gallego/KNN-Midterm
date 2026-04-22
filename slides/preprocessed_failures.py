import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knn import load_data, minkowski, preprocess


CSUB_BLUE = "#003594"
CSUB_GOLD = "#FDB913"


if __name__ == "__main__":
    X_train, y_train, _, _ = load_data()
    X = preprocess(X_train)

    # leave-one-out at k=1, minkowski
    failures = []
    for i in range(len(X)):
        mask = np.ones(len(X), dtype=bool)
        mask[i] = False
        dists = np.array([minkowski(X[i], t) for t in X[mask]])
        order = np.argsort(dists)
        train_idx = np.where(mask)[0]
        pred = y_train[train_idx[order[0]]]
        if pred != y_train[i]:
            failures.append((i, pred))
    print(f"{len(failures)} failures after preprocessing (k=1, minkowski)")

    cols = 6
    rows = (len(failures) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 2.2))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")

    # show raw image, not preprocessed, so misclassifications read clearly
    for idx, (i, pred) in enumerate(failures):
        ax = axes[idx // cols, idx % cols]
        ax.imshow(X_train[i].reshape(32, 32), cmap="gray_r", vmin=0, vmax=1)
        ax.axis("on")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"true {y_train[i]}   pred {pred}", fontsize=12,
                     color="crimson", fontweight="bold")
        for spine in ax.spines.values():
            spine.set_edgecolor(CSUB_GOLD)
            spine.set_linewidth(2)

    fig.suptitle("mistakes after preprocessing (k=1, minkowski)",
                 color=CSUB_BLUE, fontweight="bold", fontsize=14)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "assets", "preprocessed_failures.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")
