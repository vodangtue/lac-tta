"""fig_corruptions.png: RESISC45 test images under the ten benchmark corruptions at severity 5 (lac.corruptions).

  python scripts/render_corruptions.py --cache RES/cache --out RES/figures/fig_corruptions.png [--images 3] [--seed 0]

Reads the verified RESISC45 test image cache (lac.data.resisc45_cache_path; built by prep), picks --images images of
different classes (deterministic in --seed), applies every corruption of lac.corruptions.TEST_CORRUPTIONS with
lac.corruptions.corrupt at severity 5 (one fixed corruption seed per image) and draws clean + 10 corrupted columns.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--images", type=int, default=3); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--severity", type=int, default=5)
    a = ap.parse_args()
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lac import data as D
    from lac.corruptions import TEST_CORRUPTIONS, corrupt
    X, Y = D.load_image_cache(D.resisc45_cache_path(a.cache, "test"), D.resisc45_provenance("test"))
    rng = np.random.default_rng(a.seed); y = Y.numpy()
    classes = rng.choice(np.unique(y), a.images, replace=False)
    idx = [int(np.flatnonzero(y == c)[rng.integers((y == c).sum())]) for c in classes]
    cols = ["clean"] + list(TEST_CORRUPTIONS)
    fig, axs = plt.subplots(a.images, len(cols), figsize=(1.25 * len(cols), 1.3 * a.images + 0.3), squeeze=False)
    for r, i in enumerate(idx):
        x = X[i:i + 1].float() / 255
        for c, name in enumerate(cols):
            img = x if name == "clean" else corrupt(x, name, a.severity, 1000 * a.seed + r)
            axs[r, c].imshow(img[0].permute(1, 2, 0).clamp(0, 1).numpy()); axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
            if r == 0: axs[r, c].set_title(name.replace("_", " "), fontsize=7)
    fig.tight_layout(pad=0.2); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=200); print("wrote", a.out)


if __name__ == "__main__":
    main()
