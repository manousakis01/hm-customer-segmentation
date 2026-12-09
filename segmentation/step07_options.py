"""Step 7. List the options: silhouette and smallest group for every K. Nothing is chosen yet."""

import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from segmentation import config
from segmentation.common import require, save_figure, save_table, style
from segmentation.step04_columns import FORM


def main() -> None:
    require(config.PREPARED, config.KMEANS_RESULTS)
    X = pd.read_parquet(config.PREPARED)[FORM].to_numpy()
    with open(config.KMEANS_RESULTS, "rb") as f:
        results = pickle.load(f)

    rows = []
    for k, r in results.items():
        sizes = np.bincount(r["labels"]) / len(X)
        sil = silhouette_score(X, r["labels"], sample_size=min(config.SILHOUETTE_SAMPLE, len(X)),
                               random_state=config.SEED)
        rows.append({"k": k, "silhouette": round(float(sil), 3),
                     "smallest_group_pct": round(100 * float(sizes.min()), 1),
                     "kept": bool(sizes.min() >= config.MIN_GROUP_SHARE)})
    table = pd.DataFrame(rows)
    save_table(table, "step07_options")

    style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.4))
    ax1.plot(table["k"], table["silhouette"], marker="o")
    ax1.axhspan(0.25, 0.5, color="#fef3c7", zorder=0, label="weak structure (0.25 to 0.5)")
    ax1.set(xlabel="Number of groups (K)", ylabel="Average silhouette", title="How clearly the groups separate")
    ax1.legend(loc="upper right", fontsize=8)
    inertia = [results[k]["inertia"] for k in table["k"]]
    ax2.plot(table["k"], inertia, marker="o", color="#E69F00")
    ax2.set(xlabel="Number of groups (K)", ylabel="Within-group distance", title="Elbow plot")
    fig.tight_layout()
    save_figure(fig, "step07_options")


if __name__ == "__main__":
    main()
