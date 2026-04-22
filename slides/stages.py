import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knn import bbox_resize, center, gaussian_blur, load_data, rotate


CSUB_BLUE = "#003594"

STAGE_NAMES = ["original", "bbox resize", "center", "rotate", "blur"]


def render_pipeline(img):
    a = img.astype(float)
    b = bbox_resize(a)
    c = center(b)
    d = rotate(c)
    e = gaussian_blur(d)
    return [a, b, c, d, e]


if __name__ == "__main__":
    X_train, y_train, _, _ = load_data()

    # Pick one representative per digit for a 10-row pipeline figure
    rows = []
    for cls in range(10):
        i = int(np.where(y_train == cls)[0][0])
        rows.append((cls, i))

    # wide layout: 5 rows (stages) x 10 cols (digits)
    fig, axes = plt.subplots(5, len(rows), figsize=(len(rows) * 1.1, 5 * 1.2))
    for c, (cls, i) in enumerate(rows):
        stages = render_pipeline(X_train[i].reshape(32, 32))
        for r, s in enumerate(stages):
            ax = axes[r, c]
            ax.imshow(s, cmap="gray_r", vmin=0, vmax=max(1.0, s.max()))
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(STAGE_NAMES[r], fontsize=10, color=CSUB_BLUE,
                              fontweight="bold", rotation=0, ha="right", va="center", labelpad=8)
            if r == 0:
                ax.set_title(str(cls), fontsize=12, color=CSUB_BLUE, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "pipeline_all_digits.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")

    # Also a single-row "hero" shot with big panels (one per stage)
    hero_idx = int(np.where(y_train == 3)[0][0])
    stages = render_pipeline(X_train[hero_idx].reshape(32, 32))
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.5))
    for j, (s, n) in enumerate(zip(stages, STAGE_NAMES)):
        ax = axes[j]
        ax.imshow(s, cmap="gray_r", vmin=0, vmax=max(1.0, s.max()))
        ax.set_title(n, fontsize=14, color=CSUB_BLUE, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "pipeline_hero.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")

    # Four "how each stage works" callout panels — before/after per stage
    callout = np.where(y_train == 4)[0][0]
    base = X_train[callout].reshape(32, 32).astype(float)
    a = base
    b = bbox_resize(a)
    c = center(b)
    d = rotate(c)
    e = gaussian_blur(d)
    panels = [
        ("bbox-resize", "tight crop → rescale to 20px, pad to 32x32", a, b),
        ("center",       "shift image so pixel centroid sits at (15.5, 15.5)", b, c),
        ("rotate",       "moment-based deskew removes horizontal shear", c, d),
        ("gaussian",     "3x3 [1,2,1]/4 separable blur softens edges", d, e),
    ]
    for name, subtitle, before, after in panels:
        fig, axes = plt.subplots(1, 2, figsize=(6, 3.5))
        axes[0].imshow(before, cmap="gray_r", vmin=0, vmax=max(1.0, before.max()))
        axes[0].set_title("before", fontsize=12)
        axes[1].imshow(after, cmap="gray_r", vmin=0, vmax=max(1.0, after.max()))
        axes[1].set_title("after", fontsize=12)
        for ax in axes:
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{name} — {subtitle}", color=CSUB_BLUE, fontweight="bold")
        fig.tight_layout()
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "assets", f"stage_{name.replace('-', '_')}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"saved {out}")
