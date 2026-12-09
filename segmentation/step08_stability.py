"""Step 8. Check the groups are real, and choose.

For every K: draw a bootstrap sample (customers drawn with replacement), run k-means on it,
and measure how well each original group comes back (Jaccard: customers in both / in either).
Repeated 100 times (Hennig 2007). Then every group of every K is described from its centre
in original units, so the choice of K can be made from the goal (set CHOSEN_K in config.py).
"""

import json
import pickle

import numpy as np
import pandas as pd

from segmentation import config
from segmentation.common import require, save_table
from segmentation.step04_columns import FORM
from segmentation.step05_prepare import to_original
from segmentation.step06_kmeans import fit

BOOT_N_INIT = 10  # fewer starts per bootstrap run: 900 fits instead of 4,500


def jaccard_per_group(X, labels: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    idx = rng.choice(len(X), size=len(X), replace=True)
    boot = fit(X[idx], k, n_init=BOOT_N_INIT, seed=int(rng.integers(1_000_000)))
    drawn = np.unique(idx)
    orig = labels[drawn]
    new = boot.predict(X[drawn])
    scores = np.zeros(k)
    for c in range(k):
        a = orig == c
        best = 0.0
        for d in range(k):
            b = new == d
            union = np.sum(a | b)
            if union:
                best = max(best, np.sum(a & b) / union)
        scores[c] = best
    return scores


def describe_centres(df: pd.DataFrame, centres: np.ndarray, labels: np.ndarray, params: dict) -> pd.DataFrame:
    original = to_original(centres, params)
    out = pd.DataFrame(original, columns=FORM)
    out.insert(0, "group", range(len(centres)))
    out.insert(1, "customers", np.bincount(labels, minlength=len(centres)))
    out["bought_target_after_pct"] = [100 * df.loc[labels == g, "bought_target_after"].mean()
                                      for g in range(len(centres))]
    return out.round({"trips_per_month": 2, "items_per_trip": 1, "price_index": 2,
                      "online_share": 2, "other_share": 2, "recency_days": 0,
                      "bought_target_after_pct": 1})


def main() -> None:
    require(config.PREPARED, config.KMEANS_RESULTS, config.CUSTOMER_TABLE)
    df = pd.read_parquet(config.CUSTOMER_TABLE)
    X = pd.read_parquet(config.PREPARED)[FORM].to_numpy()
    params = json.loads((config.PROCESSED / "prepare_params.json").read_text())
    with open(config.KMEANS_RESULTS, "rb") as f:
        results = pickle.load(f)

    rng = np.random.default_rng(config.SEED)
    stability, summary, centres = {}, [], []
    for k, r in results.items():
        scores = np.array([jaccard_per_group(X, r["labels"], k, rng)
                           for _ in range(config.BOOTSTRAP_REPS)])
        mean = scores.mean(axis=0)
        stability[k] = mean
        summary.append({"k": k, "weakest_group_jaccard": round(float(mean.min()), 3),
                        "average_jaccard": round(float(mean.mean()), 3),
                        "stable": bool(mean.min() >= 0.75)})
        desc = describe_centres(df, r["centres"], r["labels"], params)
        desc.insert(0, "k", k)
        desc["jaccard"] = mean.round(3)
        centres.append(desc)
        print(f"K = {k}: weakest group {mean.min():.3f}")

    with open(config.STABILITY_RESULTS, "wb") as f:
        pickle.dump(stability, f)
    save_table(pd.DataFrame(summary), "step08_stability")
    save_table(pd.concat(centres, ignore_index=True), "step08_centres", show=False)
    print("\nEvery group of every K, in original units: outputs/tables/step08_centres.csv")


if __name__ == "__main__":
    main()
