import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knn import load_data, minkowski, preprocess


if __name__ == "__main__":
    X_train, y_train, _, _ = load_data()
    X_pre = preprocess(X_train)

    # leave-one-out predictions at k=1
    failures = []
    for i in range(len(X_pre)):
        mask = np.ones(len(X_pre), dtype=bool)
        mask[i] = False
        dists = np.array([minkowski(X_pre[i], t) for t in X_pre[mask]])
        order = np.argsort(dists)
        train_idx = np.where(mask)[0]
        pred = y_train[train_idx[order[0]]]
        if pred != y_train[i]:
            failures.append((i, pred, train_idx[order[:5]]))
    print(f"{len(failures)} LOO failures out of {len(X_pre)}")

    shown = failures[:8]
    ncols = 6
    fig, axes = plt.subplots(len(shown), ncols, figsize=(2 * ncols, 2 * len(shown)))
    if len(shown) == 1:
        axes = axes[None, :]

    for row, (i, pred, top5) in enumerate(shown):
        ax = axes[row, 0]
        ax.imshow(X_pre[i].reshape(32, 32), cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(f"query  true={y_train[i]}  pred={pred}", fontsize=9, color="crimson")
        ax.set_xticks([]); ax.set_yticks([])
        for j, tidx in enumerate(top5):
            ax = axes[row, 1 + j]
            ax.imshow(X_pre[tidx].reshape(32, 32), cmap="gray_r", vmin=0, vmax=1)
            match = "match" if y_train[tidx] == y_train[i] else "diff"
            ax.set_title(f"nn{j+1}  label={y_train[tidx]} ({match})", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle("Leave-one-out failures: query vs 5 nearest training neighbors", y=1.0)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "failures.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
