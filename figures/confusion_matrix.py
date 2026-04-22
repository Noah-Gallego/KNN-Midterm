import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knn import knn, load_data, minkowski, preprocess


if __name__ == "__main__":
    X_train, y_train, _, _ = load_data()
    X_train = preprocess(X_train)

    n_trials = 500
    val_frac = 0.15
    rng = np.random.default_rng(0)
    n_val = max(1, int(round(len(X_train) * val_frac)))

    cm = np.zeros((10, 10), dtype=int)
    for t in range(n_trials):
        idx = rng.permutation(len(X_train))
        val, tr = idx[:n_val], idx[n_val:]
        preds = knn(X_train[val], X_train[tr], y_train[tr], k=1, dist_fn=minkowski)
        for true, pred in zip(y_train[val], preds):
            cm[true, pred] += 1

    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(f"Confusion matrix (k=1, minkowski, {n_trials} CV trials)")
    for i in range(10):
        for j in range(10):
            if cm_norm[i, j] >= 0.01:
                ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="row-normalized rate")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "confusion_matrix.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
    print("per-class accuracy:")
    for c in range(10):
        print(f"  {c}: {cm_norm[c, c]:.3f}")
