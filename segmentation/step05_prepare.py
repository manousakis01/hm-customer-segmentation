"""Step 5. Prepare the columns: per month, log of skewed amounts, then a 0-to-1 scale.

Writes data/processed/prepared.parquet (customer_id + the six columns, each from 0 to 1)
and report/figures/step05_prepare.png.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from segmentation import config
from segmentation.common import require, save_figure, save_table, style
from segmentation.step04_columns import FORM

# Skewed: a few customers have very large values. log(1 + x) turns "times bigger" into "steps bigger".
LOG = ["trips_per_month", "items_per_trip", "price_index"]
# Capping at these percentiles before the 0-to-1 scale, so one extreme customer does not
# squeeze everyone else into a corner of the scale.
CAP = (0.005, 0.995)

LABELS = {
    "trips_per_month": "Trips per month",
    "items_per_trip": "Items per trip",
    "price_index": "Price index (1 = typical H&M item)",
    "online_share": "Share bought online",
    "other_share": "Share of non-top items",
    "recency_days": "Days since last trip",
}


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    out = pd.DataFrame({"customer_id": df["customer_id"]})
    params = {}
    for col in FORM:
        x = df[col].astype(float)
        if col in LOG:
            x = np.log1p(x)
        low, high = x.quantile(CAP[0]), x.quantile(CAP[1])
        if col in ("online_share", "other_share"):
            low, high = 0.0, 1.0  # already shares; keep their natural ends
        x = x.clip(low, high)
        out[col] = (x - low) / (high - low)
        params[col] = {"log": col in LOG, "low": float(low), "high": float(high)}
    return out, params


def to_original(scaled: np.ndarray, params: dict) -> np.ndarray:
    """Undo the 0-to-1 scale and the log, so a centre reads in original units."""
    original = np.empty_like(scaled, dtype=float)
    for j, col in enumerate(FORM):
        p = params[col]
        x = scaled[:, j] * (p["high"] - p["low"]) + p["low"]
        original[:, j] = np.expm1(x) if p["log"] else x
    return original


def main() -> None:
    require(config.CUSTOMER_TABLE)
    df = pd.read_parquet(config.CUSTOMER_TABLE)
    prepared, params = prepare(df)
    prepared.to_parquet(config.PREPARED, index=False)
    (config.PROCESSED / "prepare_params.json").write_text(json.dumps(params, indent=2))

    rows = []
    for col in FORM:
        p = params[col]
        x = np.log1p(df[col]) if p["log"] else df[col]
        rows.append({"column": col, "log": p["log"],
                     "median_before": round(float(df[col].median()), 3),
                     "max_before": round(float(df[col].max()), 3),
                     "capped_customers": int(((x < p["low"]) | (x > p["high"])).sum()),
                     "share_at_zero_pct": round(100 * float((df[col] == 0).mean()), 1)})
    save_table(pd.DataFrame(rows), "step05_preparation")

    style()
    fig, axes = plt.subplots(2, len(FORM), figsize=(15, 4.6))
    for j, col in enumerate(FORM):
        axes[0, j].hist(df[col], bins=40, color="#9aa5b1")
        axes[0, j].set_title(LABELS[col], fontsize=9)
        axes[1, j].hist(prepared[col], bins=40, color="#0072B2")
        axes[1, j].set_xlim(0, 1)
    axes[0, 0].set_ylabel("Before\n(customers)")
    axes[1, 0].set_ylabel("After: 0 to 1\n(customers)")
    fig.tight_layout()
    save_figure(fig, "step05_prepare")


if __name__ == "__main__":
    main()
