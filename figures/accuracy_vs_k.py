import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knn import (chebyshev, cross_validate, euclidean, load_data, manhattan,
                 minkowski, preprocess)


if __name__ == "__main__":
    X_train, y_train, _, _ = load_data()
    X_train = preprocess(X_train)

    distances = {
        "euclidean": euclidean,
        "manhattan": manhattan,
        "chebyshev": chebyshev,
        "minkowski": minkowski,
    }
    ks = list(range(1, 16))
    n_trials = 500

    fig, ax = plt.subplots(figsize=(10, 6))
    for name, fn in distances.items():
        print(f"  {name}...", flush=True)
        accs = np.array([cross_validate(X_train, y_train, k, fn, n_trials=n_trials) for k in ks])
        means = accs.mean(axis=1)
        ses = accs.std(axis=1) / np.sqrt(n_trials)
        k_best = int(np.argmax(means))
        threshold = means[k_best] - ses[k_best]
        k_1se = int(next(i for i in range(len(means)) if means[i] >= threshold))
        line, = ax.plot(ks, means, marker="o", label=f"{name} (1-SE k={ks[k_1se]})")
        ax.fill_between(ks, means - ses, means + ses, alpha=0.2, color=line.get_color())

    ax.set_xlabel("k")
    ax.set_ylabel("mean CV accuracy (85/15 split)")
    ax.set_title(f"Accuracy vs k by distance metric   (bands = ±1 SE over {n_trials} trials)")
    ax.set_xticks(ks)
    ax.set_ylim(0.3, 0.8)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "accuracy_vs_k.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
