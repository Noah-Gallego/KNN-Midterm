import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knn import bbox_resize, center, load_data, rotate


CSUB_BLUE = "#003594"
CSUB_GOLD = "#FDB913"

KERNEL = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16.0


def frame(input_img, output_so_far, r, c, title):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), dpi=110)

    ax = axes[0]
    ax.imshow(input_img, cmap="gray_r", vmin=0, vmax=max(1.0, input_img.max()))
    # window rectangle over (r-1..r+1, c-1..c+1)
    rect = Rectangle((c - 1.5, r - 1.5), 3, 3, fill=False,
                     edgecolor=CSUB_GOLD, linewidth=2.5)
    ax.add_patch(rect)
    ax.set_title("input (3x3 window)", color=CSUB_BLUE, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[1]
    ax.imshow(output_so_far, cmap="gray_r", vmin=0, vmax=1)
    ax.set_title("output (blurred, built up)", color=CSUB_BLUE, fontweight="bold")
    # mark the current output cell
    rect = Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False,
                     edgecolor=CSUB_GOLD, linewidth=2.5)
    ax.add_patch(rect)
    ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(title, color=CSUB_BLUE, fontweight="bold", fontsize=13)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)
    return Image.fromarray(img)


if __name__ == "__main__":
    X_train, y_train, _, _ = load_data()
    # pick a nice legible digit, apply bbox + center + rotate to make it clean
    i = int(np.where(y_train == 3)[0][0])
    img = X_train[i].reshape(32, 32).astype(float)
    img = bbox_resize(img)
    img = center(img)
    img = rotate(img)

    # input with reflect pad
    p = np.pad(img, 1)
    out = np.zeros_like(img)

    # subsample positions to keep GIF small (stride-2 scan, still full coverage)
    positions = [(r, c) for r in range(0, 32, 2) for c in range(0, 32, 2)]

    frames = []
    title = "Gaussian blur — 3x3 kernel [1,2,1;2,4,2;1,2,1]/16"
    # initial frame
    frames.append(frame(img, out, 0, 0, title))
    for idx, (r, c) in enumerate(positions):
        window = p[r:r + 3, c:c + 3]
        out[r, c] = float((window * KERNEL).sum())
        if idx % 4 == 0 or idx == len(positions) - 1:
            frames.append(frame(img, out, r, c, title))

    # full final pass fills every pixel (compute full output cleanly)
    full = np.zeros_like(img)
    for r in range(32):
        for c in range(32):
            full[r, c] = float((p[r:r + 3, c:c + 3] * KERNEL).sum())
    frames.append(frame(img, full, 31, 31, title + "   (done — output same size 32x32)"))

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "blur_sliding.gif")
    frames[0].save(out_path, save_all=True, append_images=frames[1:],
                   duration=120, loop=0, optimize=True)
    print(f"saved {out_path}  ({len(frames)} frames)")

    # also save a static 4-panel snapshot in case GIF isn't shown
    idxs = [0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, fi in zip(axes, idxs):
        ax.imshow(np.asarray(frames[fi]))
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Gaussian blur sliding window (snapshots)", color=CSUB_BLUE, fontweight="bold")
    fig.tight_layout()
    snap = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "blur_snapshots.png")
    fig.savefig(snap, dpi=130, bbox_inches="tight")
    print(f"saved {snap}")
