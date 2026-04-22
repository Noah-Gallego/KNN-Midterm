import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knn import load_data


CSUB_BLUE = "#003594"
CSUB_GOLD = "#FDB913"


def bilinear_resize(crop, nh, nw):
    h, w = crop.shape
    yi = np.linspace(0, h - 1, nh)
    xi = np.linspace(0, w - 1, nw)
    y0 = np.floor(yi).astype(int); y1 = np.minimum(y0 + 1, h - 1)
    x0 = np.floor(xi).astype(int); x1 = np.minimum(x0 + 1, w - 1)
    fy = (yi - y0)[:, None]
    fx = (xi - x0)[None, :]
    return (crop[y0][:, x0] * (1 - fy) * (1 - fx)
          + crop[y1][:, x0] * fy * (1 - fx)
          + crop[y0][:, x1] * (1 - fy) * fx
          + crop[y1][:, x1] * fy * fx)


def render(original, bbox, crop, resized, placed, title):
    fig, axes = plt.subplots(1, 4, figsize=(12, 4), dpi=110)

    ax = axes[0]
    ax.imshow(original, cmap="gray_r", vmin=0, vmax=1)
    ax.set_title("1. find bounding box", color=CSUB_BLUE, fontweight="bold", fontsize=12)
    if bbox is not None:
        y0, y1, x0, x1 = bbox
        rect = Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0 + 1, y1 - y0 + 1,
                         fill=False, edgecolor=CSUB_GOLD, linewidth=2.5)
        ax.add_patch(rect)
    ax.set_xlim(-0.5, 31.5); ax.set_ylim(31.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[1]
    if crop is not None:
        ax.imshow(crop, cmap="gray_r", vmin=0, vmax=1)
        ax.set_xlim(-0.5, crop.shape[1] - 0.5)
        ax.set_ylim(crop.shape[0] - 0.5, -0.5)
    ax.set_title("2. crop", color=CSUB_BLUE, fontweight="bold", fontsize=12)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("#F0F0F0")

    ax = axes[2]
    if resized is not None:
        ax.imshow(resized, cmap="gray_r", vmin=0, vmax=1)
        ax.set_xlim(-0.5, resized.shape[1] - 0.5)
        ax.set_ylim(resized.shape[0] - 0.5, -0.5)
    ax.set_title("3. scale longest side to 20px",
                 color=CSUB_BLUE, fontweight="bold", fontsize=12)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("#F0F0F0")

    ax = axes[3]
    ax.imshow(placed, cmap="gray_r", vmin=0, vmax=1)
    ax.set_title("4. paste centered into 32x32",
                 color=CSUB_BLUE, fontweight="bold", fontsize=12)
    ax.set_xlim(-0.5, 31.5); ax.set_ylim(31.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([])
    # draw a dashed rectangle around the placed content
    if placed.sum() > 0:
        ys, xs = np.where(placed > 0.01)
        if len(ys):
            y0, y1 = ys.min(), ys.max()
            x0, x1 = xs.min(), xs.max()
            rect = Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0 + 1, y1 - y0 + 1,
                             fill=False, edgecolor=CSUB_GOLD,
                             linewidth=2, linestyle="--")
            ax.add_patch(rect)

    fig.suptitle(title, color=CSUB_BLUE, fontweight="bold", fontsize=14)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)
    return Image.fromarray(img)


def frames_for_example(img):
    ys, xs = np.where(img > 0)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    bbox = (y0, y1, x0, x1)
    crop = img[y0:y1 + 1, x0:x1 + 1].astype(float)

    h, w = crop.shape
    target = 20
    scale = target / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = bilinear_resize(crop, nh, nw)

    placed = np.zeros((32, 32))
    py, px = (32 - nh) // 2, (32 - nw) // 2
    placed[py:py + nh, px:px + nw] = resized

    original_padded = img.astype(float)
    blank_crop = np.zeros_like(crop)
    blank_resized = np.zeros((nh, nw))
    blank_placed = np.zeros((32, 32))

    t = "bbox resize: make every digit the same size and position"
    return [
        render(original_padded, None, blank_crop, blank_resized, blank_placed, t),
        render(original_padded, bbox, blank_crop, blank_resized, blank_placed, t),
        render(original_padded, bbox, crop, blank_resized, blank_placed, t),
        render(original_padded, bbox, crop, resized, blank_placed, t),
        render(original_padded, bbox, crop, resized, placed, t),
    ]


if __name__ == "__main__":
    X_train, y_train, _, _ = load_data()

    # pick a small/off-center example so bbox resize has obvious effect
    candidates = [int(np.where(y_train == c)[0][0]) for c in range(10)]
    # choose the one with smallest bbox (most dramatic)
    def bbox_area(i):
        img = X_train[i].reshape(32, 32)
        ys, xs = np.where(img > 0)
        return (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
    i = min(candidates, key=bbox_area)
    img = X_train[i].reshape(32, 32).astype(float)

    frames = frames_for_example(img)
    # hold each step for a moment
    hold = 700
    durations = [hold] * len(frames)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "bbox_resize.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=True)
    print(f"saved {out}  ({len(frames)} frames)")

    # Also a static 4-panel showing the final result
    fig, axes = plt.subplots(1, 4, figsize=(12, 4))
    axes[0].imshow(img, cmap="gray_r", vmin=0, vmax=1)
    ys, xs = np.where(img > 0)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    axes[0].add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0 + 1, y1 - y0 + 1,
                                 fill=False, edgecolor=CSUB_GOLD, linewidth=2.5))
    axes[0].set_title("1. find bounding box", color=CSUB_BLUE, fontweight="bold")

    crop = img[y0:y1 + 1, x0:x1 + 1]
    axes[1].imshow(crop, cmap="gray_r", vmin=0, vmax=1)
    axes[1].set_title("2. crop", color=CSUB_BLUE, fontweight="bold")

    h, w = crop.shape
    scale = 20 / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = bilinear_resize(crop, nh, nw)
    axes[2].imshow(resized, cmap="gray_r", vmin=0, vmax=1)
    axes[2].set_title("3. scale to 20px", color=CSUB_BLUE, fontweight="bold")

    placed = np.zeros((32, 32))
    py, px = (32 - nh) // 2, (32 - nw) // 2
    placed[py:py + nh, px:px + nw] = resized
    axes[3].imshow(placed, cmap="gray_r", vmin=0, vmax=1)
    axes[3].set_title("4. paste into 32x32", color=CSUB_BLUE, fontweight="bold")

    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "bbox_resize_static.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")
