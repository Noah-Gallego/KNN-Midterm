import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


CSUB_BLUE = "#003594"
CSUB_GOLD = "#FDB913"


if __name__ == "__main__":
    kernel_int = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]])
    kernel = kernel_int / 16.0

    # Two-panel view: (1) integer weights heatmap, (2) normalized kernel surface-ish
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    ax = axes[0]
    im = ax.imshow(kernel_int, cmap="YlOrBr", vmin=0, vmax=4)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(kernel_int[i, j]), ha="center", va="center",
                    fontsize=30, fontweight="bold",
                    color="white" if kernel_int[i, j] >= 3 else CSUB_BLUE)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("3x3 gaussian weights",
                 color=CSUB_BLUE, fontweight="bold", fontsize=15)

    # divider note
    ax.text(1, 3.4, "divide every weight by 16 so they sum to 1",
            ha="center", va="center", fontsize=12, color=CSUB_BLUE, style="italic")

    # surface-ish panel: show the kernel as a 3d-look matrix with circles sized by weight
    ax = axes[1]
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.5, 2.5)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    # background grid
    for i in range(3):
        for j in range(3):
            rect = Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#F3F4F6",
                             edgecolor="#D1D5DB")
            ax.add_patch(rect)
    # circles sized by weight
    for i in range(3):
        for j in range(3):
            w = kernel[i, j]
            radius = 0.12 + 0.35 * (w / kernel.max())
            circle = plt.Circle((j, i), radius, color=CSUB_BLUE, alpha=0.85)
            ax.add_patch(circle)
            ax.text(j, i + 0.65, f"{w:.3f}", ha="center", va="center",
                    fontsize=11, color=CSUB_BLUE)
    ax.set_title("normalized weights (sum = 1)",
                 color=CSUB_BLUE, fontweight="bold", fontsize=15)

    fig.suptitle("gaussian blur kernel: center pixels count more, corners less",
                 color=CSUB_BLUE, fontweight="bold", fontsize=16, y=1.02)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "gaussian_kernel.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")
