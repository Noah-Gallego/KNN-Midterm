import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knn import load_data


CSUB_GOLD = "#FDB913"

if __name__ == "__main__":
    X_train, y_train, _, _ = load_data()

    # 10 rows (class) x 8 cols (samples per class)
    ncols = 8
    fig, axes = plt.subplots(10, ncols, figsize=(ncols * 1.1, 11))
    for c in range(10):
        idxs = np.where(y_train == c)[0][:ncols]
        for j in range(ncols):
            ax = axes[c, j]
            if j < len(idxs):
                img = X_train[idxs[j]].reshape(32, 32)
                ax.imshow(img, cmap="gray_r", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CCCCCC")
        # label the class on the left
        axes[c, 0].set_ylabel(str(c), rotation=0, fontsize=16, fontweight="bold",
                               labelpad=18, va="center", color="#003594")

    # highlight a couple of visually "weird" ones (heuristic: pick the samples whose
    # pixel count is farthest from their class mean)
    weird = []
    for c in range(10):
        idxs = np.where(y_train == c)[0]
        counts = X_train[idxs].sum(axis=1)
        mu = counts.mean()
        # farthest-from-mean among the first 8 shown
        shown = idxs[:ncols]
        scounts = X_train[shown].sum(axis=1)
        w = int(np.argmax(np.abs(scounts - mu)))
        weird.append((c, w))

    for c, j in weird[:4]:
        ax = axes[c, j]
        for spine in ax.spines.values():
            spine.set_edgecolor(CSUB_GOLD)
            spine.set_linewidth(3)

    fig.suptitle("")  # no title per spec
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "digits_grid.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")
