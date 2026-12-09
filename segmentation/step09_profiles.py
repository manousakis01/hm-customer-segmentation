"""Step 9. Describe the groups of the chosen K: size, medians, describe columns, a plain name.

Names are built from the centre, so they stay right if the group numbers change:
channel (online or store), recency (recent or lapsing), and basket breadth when two groups
share the same channel and recency.
"""

import json
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from segmentation import config
from segmentation.common import COLORS, require, save_figure, save_table, style
from segmentation.step04_columns import FORM
from segmentation.step05_prepare import LABELS, to_original

RECENT_DAYS = 60     # centre recency below this: "recent"
ONLINE_SHARE = 0.5   # centre online share above this: "online"


def name_groups(centres_original: pd.DataFrame) -> dict[int, str]:
    base = {}
    for g, c in centres_original.iterrows():
        when = "Recent" if c["recency_days"] < RECENT_DAYS else "Lapsing"
        where = "online" if c["online_share"] > ONLINE_SHARE else "store"
        base[g] = f"{when} {where} shoppers"
    names = {}
    for g, name in base.items():
        twins = [h for h, other in base.items() if other == name]
        if len(twins) > 1:
            ranked = sorted(twins, key=lambda h: centres_original.loc[h, "other_share"])
            name += ", tops only" if ranked.index(g) == 0 else ", tops + extras"
        names[g] = name
    return names


def group_assignments() -> tuple[pd.DataFrame, dict[int, str], np.ndarray]:
    """The customer table with its chosen-K group and name."""
    df = pd.read_parquet(config.CUSTOMER_TABLE)
    params = json.loads((config.PROCESSED / "prepare_params.json").read_text())
    with open(config.KMEANS_RESULTS, "rb") as f:
        r = pickle.load(f)[config.CHOSEN_K]
    with open(config.STABILITY_RESULTS, "rb") as f:
        jaccard = pickle.load(f)[config.CHOSEN_K]
    centres = pd.DataFrame(to_original(r["centres"], params), columns=FORM)
    names = name_groups(centres)
    df["group"] = r["labels"]
    df["segment"] = df["group"].map(names)
    return df, names, jaccard


def profile(df: pd.DataFrame, names: dict, jaccard: np.ndarray) -> pd.DataFrame:
    def summarise(part: pd.DataFrame) -> dict:
        return {
            "customers": len(part),
            "share_pct": 100 * len(part) / len(df),
            "trips_per_month": part["trips_per_month"].median(),
            "items_per_trip": part["items_per_trip"].median(),
            "price_index": part["price_index"].median(),
            "online_pct": 100 * part["online_share"].mean(),
            "non_top_items_pct": 100 * part["other_share"].mean(),
            "days_since_last": part["recency_days"].median(),
            "tenure_days": part["tenure_days"].median(),
            "age": part["age"].median(),
            "ladieswear_pct": 100 * part["share_ladieswear"].mean(),
            "divided_pct": 100 * part["share_divided"].mean(),
            "menswear_pct": 100 * part["share_menswear"].mean(),
            "kids_pct": 100 * part["share_kids"].mean(),
            "main_top_type": part["main_top_type"].mode().iloc[0],
            "club_active_pct": 100 * (part["club_member_status"] == "ACTIVE").mean(),
            "fashion_news_pct": 100 * part["fashion_news"].mean(),
            "came_back_12w_pct": 100 * part["bought_after"].mean(),
            "bought_trousers_or_shoes_12w_pct": 100 * part["bought_target_after"].mean(),
            "bought_trousers_12w_pct": 100 * part["bought_trousers_after"].mean(),
            "bought_shoes_12w_pct": 100 * part["bought_shoes_after"].mean(),
        }

    rows = []
    for g, name in names.items():
        row = {"group": g, "segment": name, **summarise(df[df["group"] == g]), "jaccard": jaccard[g]}
        rows.append(row)
    rows.sort(key=lambda r: (r["segment"].split()[0] != "Recent", -r["customers"]))
    rows.append({"group": -1, "segment": "All customers in scope", **summarise(df), "jaccard": np.nan})
    return pd.DataFrame(rows).round(2)


def figures(df: pd.DataFrame, table: pd.DataFrame) -> None:
    style()
    groups = table[table["group"] >= 0]
    colour = {g: COLORS[i] for i, g in enumerate(groups["group"])}

    # Each group's average on every forming column, as a difference from all customers.
    X = pd.read_parquet(config.PREPARED)[FORM]
    diff = X.groupby(df["group"]).mean() - X.mean()
    diff = diff.loc[groups["group"]]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    im = ax.imshow(diff.to_numpy(), cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
    ax.set_xticks(range(len(FORM)), [LABELS[c] for c in FORM], rotation=25, ha="right")
    ax.set_yticks(range(len(groups)), groups["segment"])
    ax.grid(False)
    for i in range(diff.shape[0]):
        for j in range(diff.shape[1]):
            ax.text(j, i, f"{diff.iat[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="vs all customers (0-to-1 scale)")
    ax.set_title("What sets each group apart (red = higher than average, blue = lower)")
    save_figure(fig, "step09_profile_heatmap")

    # A 2-D map of the customers (principal components) coloured by group
    xy = PCA(n_components=2, random_state=config.SEED).fit(X)
    pts = xy.transform(X)
    rng = np.random.default_rng(config.SEED)
    show = rng.choice(len(X), size=min(6000, len(X)), replace=False)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for g, name in zip(groups["group"], groups["segment"]):
        m = show[df["group"].to_numpy()[show] == g]
        ax.scatter(pts[m, 0], pts[m, 1], s=5, alpha=0.5, color=colour[g], label=name)
    var = xy.explained_variance_ratio_
    ax.set(xlabel=f"Component 1 ({var[0]:.0%} of variation)", ylabel=f"Component 2 ({var[1]:.0%})",
           title="6,000 customers, coloured by group")
    ax.legend(markerscale=3, fontsize=8, loc="best", frameon=True)
    save_figure(fig, "step09_map")

    # Who went on to buy trousers or shoes by themselves in the next 12 weeks
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = np.arange(len(groups))
    ax.barh(y, groups["bought_trousers_or_shoes_12w_pct"], color=[colour[g] for g in groups["group"]])
    overall = table.iloc[-1]["bought_trousers_or_shoes_12w_pct"]
    ax.axvline(overall, color="#52606d", linestyle="--", linewidth=1)
    ax.text(overall, len(groups) - 0.4, f" all in scope {overall:.1f}%", color="#52606d", fontsize=8)
    ax.set_yticks(y, groups["segment"])
    ax.invert_yaxis()
    ax.set(xlabel="% who bought trousers or shoes, Jul to Sep 2020 (no campaign)")
    save_figure(fig, "step09_outcome")


def main() -> None:
    require(config.CUSTOMER_TABLE, config.KMEANS_RESULTS, config.STABILITY_RESULTS)
    df, names, jaccard = group_assignments()
    table = profile(df, names, jaccard)
    save_table(table, "step09_profiles")
    tops = (df.groupby("segment")["main_top_type"].value_counts(normalize=True)
              .groupby(level=0).head(3).mul(100).round(1).rename("pct").reset_index())
    save_table(tops, "step09_top_types", show=False)
    figures(df, table)


if __name__ == "__main__":
    main()
