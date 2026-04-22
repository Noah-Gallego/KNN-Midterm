import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knn import bbox_resize, center, gaussian_blur, load_data, rotate


if __name__ == "__main__":
    X_train, y_train, _, _ = load_data()

    # one example per class
    picks = [np.where(y_train == c)[0][0] for c in range(10)]

    stages = ["original", "bbox_resize", "center", "rotate", "gaussian_blur"]
    fig, axes = plt.subplots(10, len(stages), figsize=(2 * len(stages), 20))

    for row, idx in enumerate(picks):
        img = X_train[idx].reshape(32, 32).astype(float)
        steps = [img]
        steps.append(bbox_resize(steps[-1]))
        steps.append(center(steps[-1]))
        steps.append(rotate(steps[-1]))
        steps.append(gaussian_blur(steps[-1]))

        for col, (stage, s) in enumerate(zip(stages, steps)):
            ax = axes[row, col]
            ax.imshow(s, cmap="gray_r", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(stage)
            if col == 0:
                ax.set_ylabel(f"class {y_train[idx]}", fontsize=12)

    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preview.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
