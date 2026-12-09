"""Step 6. Find the groups: k-means for K = 2 to 10, with 50 random starts each.

Writes data/processed/kmeans_results.pkl: for every K, the labels, the centres and the
within-group distance (inertia).
"""

import pickle

import pandas as pd
from sklearn.cluster import KMeans

from segmentation import config
from segmentation.common import require, save_table
from segmentation.step04_columns import FORM


def fit(X, k: int, n_init: int = config.N_INIT, seed: int = config.SEED) -> KMeans:
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)


def main() -> None:
    require(config.PREPARED)
    X = pd.read_parquet(config.PREPARED)[FORM].to_numpy()
    results, rows = {}, []
    for k in config.K_RANGE:
        km = fit(X, k)
        results[k] = {"labels": km.labels_, "centres": km.cluster_centers_, "inertia": km.inertia_}
        rows.append({"k": k, "inertia": round(float(km.inertia_), 1), "iterations": int(km.n_iter_)})
        print(f"K = {k}: inertia {km.inertia_:,.1f}")
    with open(config.KMEANS_RESULTS, "wb") as f:
        pickle.dump(results, f)
    save_table(pd.DataFrame(rows), "step06_kmeans", show=False)


if __name__ == "__main__":
    main()
