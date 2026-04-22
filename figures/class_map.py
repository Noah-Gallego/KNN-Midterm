import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knn import load_data, preprocess


if __name__ == "__main__":
    X_train, y_train, _, _ = load_data()
    X_train = preprocess(X_train)

    mean = X_train.mean(axis=0)
    _, _, Vt = np.linalg.svd(X_train - mean, full_matrices=False)
    proj = (X_train - mean) @ Vt[:2].T

    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.cm.tab10
    for c in range(10):
        mask = y_train == c
        ax.scatter(proj[mask, 0], proj[mask, 1], color=cmap(c), label=str(c),
                   s=120, alpha=0.8, edgecolors="black", linewidths=0.5)
        # annotate centroid
        cx, cy = proj[mask, 0].mean(), proj[mask, 1].mean()
        ax.text(cx, cy, str(c), ha="center", va="center", fontsize=14,
                fontweight="bold", color="white",
                bbox=dict(facecolor=cmap(c), edgecolor="black", boxstyle="circle,pad=0.3"))

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Training data in 2D PCA space   (labeled markers = class centroids)")
    ax.legend(title="class", loc="best", ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "class_map.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
