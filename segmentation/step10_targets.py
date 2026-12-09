"""Step 10. Choose targets and test.

Knock out groups that fail a condition from step 1, filter customer by customer, hold back
a random control group, and compare with a plain rule-based selection.
Writes data/processed/campaign_target_list.csv (customer IDs stay out of the repo).
"""

import numpy as np
import pandas as pd

from segmentation import config
from segmentation.common import require, save_table
from segmentation.step09_profiles import group_assignments, profile

MAX_RECENCY = 90       # filter: bought in the last 90 days before the cutoff
CONTROL_SHARE = 0.15   # held back at random, not contacted
Z_ALPHA, Z_POWER = 1.96, 0.84  # 5% two-sided test, 80% power

OFFERS = {
    "Recent online shoppers, tops + extras":
        "App and web: 'complete the look' trousers next to the tops in their basket",
    "Recent online shoppers, tops only":
        "Email with outfits built around the tops they bought, free delivery on a first pair of trousers or shoes",
    "Recent store shoppers":
        "Club-app coupon on trousers and shoes, redeemable in store",
}


def decide(row: pd.Series) -> tuple[str, str]:
    if row["share_pct"] < 100 * config.MIN_GROUP_SHARE:
        return "Knock out", "Too small for its own campaign"
    if row["jaccard"] < 0.75:
        return "Knock out", "Not stable enough to act on"
    if row["segment"].startswith("Lapsing"):
        return ("Knock out", f"Last visit {row['days_since_last']:.0f} days ago (median); only "
                f"{row['came_back_12w_pct']:.0f}% came back at all. A win-back problem, not a cross-sell one")
    return "Keep", OFFERS[row["segment"]]


def mde(p: float, n_treat: int, n_control: int) -> float:
    """Smallest lift in percentage points the test can detect."""
    return 100 * (Z_ALPHA + Z_POWER) * np.sqrt(p * (1 - p) * (1 / n_treat + 1 / n_control))


def main() -> None:
    require(config.CUSTOMER_TABLE, config.KMEANS_RESULTS, config.STABILITY_RESULTS)
    df, names, jaccard = group_assignments()
    table = profile(df, names, jaccard)
    groups = table[table["group"] >= 0].copy()
    groups[["decision", "reason"]] = groups.apply(decide, axis=1, result_type="expand")
    save_table(groups[["segment", "customers", "share_pct", "days_since_last", "online_pct",
                       "came_back_12w_pct", "bought_trousers_or_shoes_12w_pct", "jaccard",
                       "decision", "reason"]], "step10_decisions")

    keep = groups.loc[groups["decision"] == "Keep", "segment"].tolist()
    rows, targets = [], []
    for seg in keep:
        part = df[df["segment"] == seg]
        n0 = len(part)
        part = part[part["club_member_status"] == "ACTIVE"]
        n1 = len(part)
        part = part[part["recency_days"] <= MAX_RECENCY]
        rows.append({"segment": seg, "in_group": n0, "club_member": n1, "bought_last_90_days": len(part),
                     "median_price_index": round(float(part["price_index"].median()), 2),
                     "baseline_pct": round(100 * float(part["bought_target_after"].mean()), 1)})
        targets.append(part.assign(segment=seg))
    funnel = pd.DataFrame(rows)

    target = pd.concat(targets, ignore_index=True)
    rng = np.random.default_rng(config.SEED)
    target["arm"] = np.where(rng.random(len(target)) < CONTROL_SHARE, "control", "contact")
    arms = target.groupby(["segment", "arm"]).size().unstack()
    funnel["contact"] = funnel["segment"].map(arms["contact"])
    funnel["control"] = funnel["segment"].map(arms["control"])
    funnel["detectable_lift_pp"] = [round(mde(r.baseline_pct / 100, r.contact, r.control), 1)
                                    for r in funnel.itertuples()]
    total = {"segment": "Campaign target", "in_group": funnel["in_group"].sum(),
             "club_member": funnel["club_member"].sum(), "bought_last_90_days": len(target),
             "contact": int((target["arm"] == "contact").sum()),
             "control": int((target["arm"] == "control").sum()),
             "baseline_pct": round(100 * float(target["bought_target_after"].mean()), 1)}
    total["detectable_lift_pp"] = round(mde(total["baseline_pct"] / 100, total["contact"], total["control"]), 1)
    funnel = pd.concat([funnel, pd.DataFrame([total])], ignore_index=True)
    save_table(funnel, "step10_targets")

    target[["customer_id", "segment", "arm"]].to_csv(config.TARGET_LIST, index=False)
    print(f"\nTarget list ({len(target):,} customers) -> {config.TARGET_LIST.relative_to(config.ROOT)}")

    # Was grouping needed? The same filters applied to everyone in scope, without groups.
    rule = df[(df["club_member_status"] == "ACTIVE") & (df["recency_days"] <= MAX_RECENCY)]
    overlap = rule["customer_id"].isin(target["customer_id"]).sum()
    comparison = pd.DataFrame([
        {"selection": "Segmentation: 3 recent groups + filters", "customers": len(target),
         "bought_trousers_or_shoes_12w_pct": round(100 * target["bought_target_after"].mean(), 1),
         "came_back_12w_pct": round(100 * target["bought_after"].mean(), 1)},
        {"selection": "Plain rule: club member, bought in last 90 days", "customers": len(rule),
         "bought_trousers_or_shoes_12w_pct": round(100 * rule["bought_target_after"].mean(), 1),
         "came_back_12w_pct": round(100 * rule["bought_after"].mean(), 1)},
        {"selection": "Picked by the rule but not by the segmentation", "customers": len(rule) - overlap,
         "bought_trousers_or_shoes_12w_pct": round(100 * rule.loc[~rule["customer_id"].isin(target["customer_id"]), "bought_target_after"].mean(), 1),
         "came_back_12w_pct": round(100 * rule.loc[~rule["customer_id"].isin(target["customer_id"]), "bought_after"].mean(), 1)},
    ])
    save_table(comparison, "step10_rule_comparison")


if __name__ == "__main__":
    main()
