import os

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


# Distance Functions
def euclidean(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


def manhattan(a, b):
    return np.sum(np.abs(a - b))


def chebyshev(a, b):
    return np.max(np.abs(a - b))


def minkowski(a, b, p=3):
    return np.sum(np.abs(a - b) ** p) ** (1 / p)


def hamming(a, b):
    return np.sum(a != b)


# Read in Data
def load_split(split_dir):
    files = sorted(f for f in os.listdir(split_dir) if f.endswith(".png"))
    X = np.zeros((len(files), 32 * 32), dtype=np.int8)
    y = np.zeros(len(files), dtype=np.int8)
    for i, name in enumerate(files):
        stem = os.path.splitext(name)[0].lstrip("T")
        y[i] = int(stem[-1])
        im = Image.open(os.path.join(split_dir, name))
        for m in range(32):
            for n in range(32):
                pix = im.getpixel((n, m))
                s = pix[0] + pix[1] + pix[2] if isinstance(pix, tuple) else pix
                X[i, m * 32 + n] = 1 if s == 0 else 0
    return X, y


def load_data(data_dir="data/png"):
    X_train, y_train = load_split(os.path.join(data_dir, "train"))
    X_test, y_test = load_split(os.path.join(data_dir, "test"))
    return X_train, y_train, X_test, y_test


# Preprocessing
def bbox_resize(img, target=20):
    ys, xs = np.where(img > 0)
    if len(xs) == 0:
        return img.astype(float)
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(float)
    h, w = crop.shape
    scale = target / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    yi = np.linspace(0, h - 1, nh)
    xi = np.linspace(0, w - 1, nw)
    y0 = np.floor(yi).astype(int); y1 = np.minimum(y0 + 1, h - 1)
    x0 = np.floor(xi).astype(int); x1 = np.minimum(x0 + 1, w - 1)
    fy = (yi - y0)[:, None]
    fx = (xi - x0)[None, :]
    resized = (crop[y0][:, x0] * (1 - fy) * (1 - fx)
             + crop[y1][:, x0] * fy * (1 - fx)
             + crop[y0][:, x1] * (1 - fy) * fx
             + crop[y1][:, x1] * fy * fx)
    out = np.zeros((32, 32))
    py, px = (32 - nh) // 2, (32 - nw) // 2
    out[py:py + nh, px:px + nw] = resized
    return out


def center(img):
    ys, xs = np.where(img > 0)
    if len(xs) == 0:
        return img
    dy = 15.5 - ys.mean()
    dx = 15.5 - xs.mean()
    h, w = img.shape
    p = np.pad(img, 1)
    yy, xx = np.indices((h, w))
    y_in = yy - dy + 1
    x_in = xx - dx + 1
    y0 = np.floor(y_in).astype(int); y1 = y0 + 1
    x0 = np.floor(x_in).astype(int); x1 = x0 + 1
    fy = y_in - y0
    fx = x_in - x0
    y0 = np.clip(y0, 0, h + 1); y1 = np.clip(y1, 0, h + 1)
    x0 = np.clip(x0, 0, w + 1); x1 = np.clip(x1, 0, w + 1)
    return (p[y0, x0] * (1 - fy) * (1 - fx)
          + p[y1, x0] * fy * (1 - fx)
          + p[y0, x1] * (1 - fy) * fx
          + p[y1, x1] * fy * fx)


def rotate(img):
    total = img.sum()
    if total < 1e-6:
        return img
    ys, xs = np.indices(img.shape)
    cy = (ys * img).sum() / total
    cx = (xs * img).sum() / total
    mu11 = ((xs - cx) * (ys - cy) * img).sum() / total
    mu02 = ((ys - cy) ** 2 * img).sum() / total
    skew = mu11 / mu02 if mu02 > 1e-6 else 0
    h, w = img.shape
    p = np.pad(img, 1)
    yy, xx = np.indices((h, w))
    x_in = xx + skew * (yy - cy) + 1
    x0 = np.floor(x_in).astype(int); x1 = x0 + 1
    fx = x_in - x0
    x0 = np.clip(x0, 0, w + 1); x1 = np.clip(x1, 0, w + 1)
    return p[yy + 1, x0] * (1 - fx) + p[yy + 1, x1] * fx


def gaussian_blur(img):
    # separable 3x3 Gaussian: [1, 2, 1] / 4 applied horizontally then vertically
    p = np.pad(img, 1)
    h = (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) / 4
    return (h[:-2] + 2 * h[1:-1] + h[2:]) / 4


def preprocess(X):
    out = np.zeros((len(X), 32 * 32), dtype=float)
    for i in range(len(X)):
        img = X[i].reshape(32, 32).astype(float)
        img = bbox_resize(img)
        img = center(img)
        img = rotate(img)
        img = gaussian_blur(img)
        out[i] = img.ravel()
    return out


# KNN
def knn(X_query, X_train, y_train, k, dist_fn):
    preds = np.zeros(len(X_query), dtype=y_train.dtype)
    for i, x in enumerate(X_query):
        dists = np.array([dist_fn(x, t) for t in X_train])
        nearest = y_train[np.argsort(dists)[:k]]
        vals, counts = np.unique(nearest, return_counts=True)
        preds[i] = vals[np.argmax(counts)]
    return preds


# Cross Validation
def cross_validate(X, y, k, dist_fn, n_trials=100, val_frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(len(X) * val_frac)))
    accs = np.zeros(n_trials)
    for t in range(n_trials):
        idx = rng.permutation(len(X))
        val, tr = idx[:n_val], idx[n_val:]
        preds = knn(X[val], X[tr], y[tr], k, dist_fn)
        accs[t] = np.mean(preds == y[val])
    return accs


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_data()
    X_train = preprocess(X_train)
    X_test = preprocess(X_test)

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
        print(f"cross-validating {name} ...", flush=True)
        results[name] = np.array([cross_validate(X_train, y_train, k, fn, n_trials=n_trials) for k in ks])

    print("\nk selection (argmax vs 1-SE rule):")
    for name, mat in results.items():
        means = mat.mean(axis=1)
        ses = mat.std(axis=1) / np.sqrt(mat.shape[1])
        k_best = int(np.argmax(means))
        threshold = means[k_best] - ses[k_best]
        k_1se = int(next(i for i in range(len(means)) if means[i] >= threshold))
        print(f"  {name:10s}  best k={ks[k_best]:2d} ({means[k_best]:.3f}±{ses[k_best]:.3f})   "
              f"1-SE k={ks[k_1se]:2d} ({means[k_1se]:.3f}±{ses[k_1se]:.3f})")

    fig, axes = plt.subplots(len(distances), 1, figsize=(10, 3 * len(distances)), sharex=True)
    for ax, (name, mat) in zip(axes, results.items()):
        medians = np.median(mat, axis=1)
        ax.boxplot(mat.T, positions=ks, widths=0.6)
        ax.plot(ks, medians, color="tab:red", marker="o", linewidth=1.5, zorder=3)
        ax.set_title(f"{name} — accuracy vs k (85/15 CV, {n_trials} trials)")
        ax.set_ylabel("accuracy")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("k")
    fig.tight_layout()
    fig.savefig("boxplot_accuracy.png", dpi=150)
    print("\nsaved boxplot_accuracy.png")
