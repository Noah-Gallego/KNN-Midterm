import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knn import (chebyshev, cross_validate, euclidean, load_data, manhattan,
                 minkowski)


CSUB_BLUE = "#003594"
CSUB_GOLD = "#FDB913"

if __name__ == "__main__":
    X_train, y_train, _, _ = load_data()
    X_train = X_train.astype(float)

    distances = {
        "euclidean": euclidean,
        "manhattan": manhattan,
        "chebyshev": chebyshev,
        "minkowski": minkowski,
    }
    ks = list(range(1, 16))
    n_trials = 5000

    results = {}
    for name, fn in distances.items():
        print(f"cross-validating {name} (no preprocessing) ...", flush=True)
        results[name] = np.array([cross_validate(X_train, y_train, k, fn, n_trials=n_trials) for k in ks])

    summary = {}
    print("\nRAW-PIXEL k selection (argmax vs 1-SE rule):")
    for name, mat in results.items():
        means = mat.mean(axis=1)
        ses = mat.std(axis=1) / np.sqrt(mat.shape[1])
        k_best = int(np.argmax(means))
        threshold = means[k_best] - ses[k_best]
        k_1se = int(next(i for i in range(len(means)) if means[i] >= threshold))
        summary[name] = (ks[k_1se], means[k_1se], ses[k_1se])
        print(f"  {name:10s}  best k={ks[k_best]:2d} ({means[k_best]:.3f}±{ses[k_best]:.3f})   "
              f"1-SE k={ks[k_1se]:2d} ({means[k_1se]:.3f}±{ses[k_1se]:.3f})")

    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_cv.npz"),
             **{name: mat for name, mat in results.items()})
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_summary.txt"), "w") as f:
        f.write("distance,k_1se,accuracy,se\n")
        for name, (k, m, s) in summary.items():
            f.write(f"{name},{k},{m:.4f},{s:.4f}\n")

    # Single-distance boxplot (euclidean as the initial baseline shown first)
    mat = results["euclidean"]
    medians = np.median(mat, axis=1)
    fig, ax = plt.subplots(figsize=(10, 5))
    bp = ax.boxplot(mat.T, positions=ks, widths=0.6, patch_artist=True,
                    boxprops=dict(facecolor=CSUB_BLUE, edgecolor="black", alpha=0.6),
                    medianprops=dict(color=CSUB_GOLD, linewidth=2),
                    whiskerprops=dict(color="black"),
                    capprops=dict(color="black"),
                    flierprops=dict(marker="o", markersize=2, markerfacecolor="gray", alpha=0.3))
    ax.plot(ks, medians, color=CSUB_GOLD, marker="o", linewidth=2, zorder=5,
            markeredgecolor="black", markersize=7)
    ax.set_xlabel("k")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_title(f"Euclidean KNN on raw pixels — 85/15 CV, {n_trials} trials")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "baseline_boxplot_euclidean.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")

    # Combined 4-distance overlay, no preprocessing
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [CSUB_BLUE, CSUB_GOLD, "#4A6FB8", "#B8860B"]
    for (name, mat), color in zip(results.items(), colors):
        means = mat.mean(axis=1)
        ses = mat.std(axis=1) / np.sqrt(mat.shape[1])
        line, = ax.plot(ks, means, marker="o", color=color, linewidth=2, label=name)
        ax.fill_between(ks, means - ses, means + ses, alpha=0.15, color=color)
    ax.set_xlabel("k")
    ax.set_ylabel("mean CV accuracy")
    ax.set_title(f"Raw pixels — accuracy vs k for 4 distance metrics ({n_trials} trials)")
    ax.set_xticks(ks)
    ax.set_ylim(0, 0.7)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "baseline_all_distances.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
