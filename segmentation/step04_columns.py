"""Step 4. Choose the columns.

Builds one row per customer in scope (tops-only, repeat, still active) with every candidate
column, then applies the guide's rules: correlation (rule 3), near-zero variance (rule 4)
and customers per column (rule 5). Writes data/processed/tops_only_customers.parquet.
"""

import numpy as np
import pandas as pd

from segmentation import config
from segmentation.common import connect, require, save_table

# Columns that form the groups. Roles of every other column are listed in ROLES below.
FORM = ["trips_per_month", "items_per_trip", "price_index", "online_share", "other_share",
        "recency_days"]

ROLES = [
    # column, role, reason
    ("trips_per_month", "Form groups", "How often they come back: each visit is a chance to sell trousers or shoes"),
    ("items_per_trip", "Form groups", "Basket size: a big basket has room for one more item"),
    ("price_index", "Form groups", "Price level, so the offer shows trousers and shoes they can afford"),
    ("online_share", "Form groups", "Online or in store: decides the channel (app recommendation or in-store display)"),
    ("other_share", "Form groups", "Share of non-top items (bags, socks, underwear): do they already shop beyond tops?"),
    ("recency_days", "Form groups", "Days since the last visit: a recent customer is more likely to react"),
    ("trips", "Describe", "Same behaviour as trips per month, but grows with tenure (rule 3)"),
    ("items, tops", "Describe", "Totals that follow trips and basket size (rule 3)"),
    ("spend_index", "Describe", "Total spend = items x price (rule 3)"),
    ("tenure_days", "Describe", "How long they have been a customer; already inside trips per month"),
    ("share_ladieswear / divided / menswear / sport / kids", "Describe", "Who they shop for: decides which trousers and shoes to show, not whether to target"),
    ("top_types, main_top_type", "Describe", "Which tops they buy"),
    ("age", "Describe", "A customer fact, not a behaviour (rule 2)"),
    ("club_member_status", "Filter", "Only active club members can be contacted with a personal offer"),
    ("fashion_news, news_frequency", "Describe", "Whether they read H&M news: a second contact channel"),
    ("bought_target_after", "Describe", "Bought trousers or shoes in the 12 weeks after the cutoff. Checks the groups, never forms them"),
    ("customer_id, postal_code", "Leave out", "Just labels"),
]


def build_customer_table(con) -> pd.DataFrame:
    tx = config.TRANSACTIONS_CLEAN
    wardrobe = ", ".join(f"'{c}'" for c in config.WARDROBE)
    targets = ", ".join(f"'{c}'" for c in config.TARGET_CATEGORIES)
    cutoff = f"DATE '{config.CUTOFF}'"
    median_price = con.execute(f"SELECT MEDIAN(price) FROM '{tx}' WHERE t_dat <= {cutoff}").fetchall()[0][0]

    con.sql(f"CREATE TABLE hist AS SELECT * FROM '{tx}' WHERE t_dat <= {cutoff}")
    con.sql(f"""CREATE TABLE per_customer AS SELECT
            customer_id,
            COUNT(*) AS items,
            COUNT(DISTINCT t_dat) AS trips,
            MIN(t_dat) AS first_day,
            MAX(t_dat) AS last_day,
            SUM((category = 'top')::INT) AS tops,
            SUM((category IN ({wardrobe}))::INT) AS wardrobe_items,
            SUM((category = 'other')::INT) AS other_items,
            AVG(price) / {median_price} AS price_index,
            SUM(price) / {median_price} AS spend_index,
            AVG((sales_channel_id = 2)::INT) AS online_share,
            AVG((index_group_name = 'Ladieswear')::INT) AS share_ladieswear,
            AVG((index_group_name = 'Divided')::INT) AS share_divided,
            AVG((index_group_name = 'Menswear')::INT) AS share_menswear,
            AVG((index_group_name = 'Sport')::INT) AS share_sport,
            AVG((index_group_name = 'Baby/Children')::INT) AS share_kids,
            COUNT(DISTINCT CASE WHEN category = 'top' THEN product_type_name END) AS top_types,
            MODE(CASE WHEN category = 'top' THEN product_type_name END) AS main_top_type
        FROM hist GROUP BY customer_id""")
    con.sql(f"""CREATE TABLE outcome AS SELECT customer_id,
            1 AS bought_after,
            MAX((category IN ({targets}))::INT) AS bought_target_after,
            MAX((category = 'trousers')::INT) AS bought_trousers_after,
            MAX((category = 'shoes')::INT) AS bought_shoes_after
        FROM '{tx}' WHERE t_dat > {cutoff} AND t_dat <= DATE '{config.OUTCOME_END}'
        GROUP BY customer_id""")

    funnel = con.sql(f"""
        WITH c AS (SELECT p.*, COALESCE(o.bought_target_after, 0) AS conv
                   FROM per_customer p LEFT JOIN outcome o USING (customer_id))
        SELECT 'Bought anything before the cutoff' AS stage, COUNT(*) AS customers, AVG(conv) AS conv FROM c
        UNION ALL SELECT '... and at least one top', COUNT(*), AVG(conv) FROM c WHERE tops > 0
        UNION ALL SELECT '... and never trousers, other bottoms, dresses, outerwear or shoes', COUNT(*), AVG(conv)
            FROM c WHERE tops > 0 AND wardrobe_items = 0
        UNION ALL SELECT '... on at least {config.MIN_TRIPS} different days', COUNT(*), AVG(conv)
            FROM c WHERE tops > 0 AND wardrobe_items = 0 AND trips >= {config.MIN_TRIPS}
        UNION ALL SELECT '... and bought in the last {config.ACTIVE_DAYS} days (in scope)', COUNT(*), AVG(conv)
            FROM c WHERE tops > 0 AND wardrobe_items = 0 AND trips >= {config.MIN_TRIPS}
                     AND last_day > {cutoff} - {config.ACTIVE_DAYS}
        UNION ALL SELECT 'For comparison: every repeat, active customer', COUNT(*), AVG(conv)
            FROM c WHERE trips >= {config.MIN_TRIPS} AND last_day > {cutoff} - {config.ACTIVE_DAYS}
        """).df()
    funnel["bought_trousers_or_shoes_next_12_weeks"] = (100 * funnel.pop("conv")).round(1)
    save_table(funnel, "step04_population")

    df = con.sql(f"""
        SELECT p.*, c.age, c.club_member_status, c.fashion_news, c.news_frequency,
               COALESCE(o.bought_after, 0) AS bought_after,
               COALESCE(o.bought_target_after, 0) AS bought_target_after,
               COALESCE(o.bought_trousers_after, 0) AS bought_trousers_after,
               COALESCE(o.bought_shoes_after, 0) AS bought_shoes_after
        FROM per_customer p
        JOIN '{config.CUSTOMERS_CLEAN}' c USING (customer_id)
        LEFT JOIN outcome o USING (customer_id)
        WHERE p.tops > 0 AND p.wardrobe_items = 0 AND p.trips >= {config.MIN_TRIPS}
          AND p.last_day > {cutoff} - {config.ACTIVE_DAYS}
        ORDER BY customer_id""").df()

    cutoff_ts = pd.Timestamp(config.CUTOFF)
    df["tenure_days"] = (cutoff_ts - pd.to_datetime(df["first_day"])).dt.days
    df["recency_days"] = (cutoff_ts - pd.to_datetime(df["last_day"])).dt.days
    # Trips per month since the first purchase. A floor of one month stops a customer who
    # came twice last week from looking like a 9-visits-a-month regular.
    months = np.maximum(df["tenure_days"], 30) / 30.44
    df["trips_per_month"] = df["trips"] / months
    df["items_per_trip"] = df["items"] / df["trips"]
    df["other_share"] = df["other_items"] / df["items"]
    return df


def near_zero_variance(s: pd.Series) -> tuple[float, int]:
    """caret's test: ratio of the most common value to the second, and number of distinct values."""
    counts = s.round(6).value_counts()
    ratio = counts.iloc[0] / counts.iloc[1] if len(counts) > 1 else np.inf
    return float(ratio), int(len(counts))


def main() -> None:
    require(config.TRANSACTIONS_CLEAN, config.CUSTOMERS_CLEAN)
    con = connect()
    df = build_customer_table(con)
    df.to_parquet(config.CUSTOMER_TABLE, index=False)
    print(f"\n{len(df):,} customers in scope -> {config.CUSTOMER_TABLE.relative_to(config.ROOT)}")

    candidates = FORM + ["trips", "items", "spend_index", "tenure_days"]
    corr = df[candidates].corr(method="spearman").round(2)
    corr.insert(0, "column", corr.index)
    save_table(corr, "step04_correlation")

    nzv = []
    for col in FORM:
        ratio, distinct = near_zero_variance(df[col])
        top = df[col].round(6).value_counts(normalize=True)
        nzv.append({"column": col, "most_common_value": round(float(top.index[0]), 3),
                    "share_most_common": round(100 * float(top.iloc[0]), 1),
                    "ratio_to_second": round(ratio, 1), "distinct_values": distinct,
                    "fails_rule_4": ratio > 19 and distinct < 0.1 * len(df)})
    save_table(pd.DataFrame(nzv), "step04_near_zero_variance")

    save_table(pd.DataFrame(ROLES, columns=["column", "role", "reason"]), "step04_roles", show=False)
    per_column = len(df) / len(FORM)
    print(f"\nRule 5: {len(df):,} customers / {len(FORM)} columns = {per_column:,.0f} per column (need 100)")


if __name__ == "__main__":
    main()
