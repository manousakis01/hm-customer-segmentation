"""Step 3. Clean the data. Every rule and the rows it removes are written to a log table.

Writes data/processed/{transactions,articles,customers}_clean.parquet.
"""

import pandas as pd

from segmentation import config
from segmentation.common import category_sql, connect, require, save_table
from segmentation.step02_understand import raw_views


def main() -> None:
    require(config.ARTICLES_CSV, config.CUSTOMERS_CSV, config.TRANSACTIONS_CSV)
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    con = connect()
    raw_views(con)
    con.sql("CREATE TABLE tx AS SELECT * FROM raw_transactions")
    log = []

    def count(sql: str) -> int:
        return int(con.execute(sql).fetchall()[0][0])

    n_start = count("SELECT COUNT(*) FROM tx")
    log.append(("Start", "", n_start, 0))

    removed = count("SELECT COUNT(*) FROM tx WHERE article_id NOT IN (SELECT article_id FROM raw_articles)")
    con.sql("DELETE FROM tx WHERE article_id NOT IN (SELECT article_id FROM raw_articles)")
    log.append(("Article missing from the catalogue", "Its category is unknown", None, removed))

    removed = count("SELECT COUNT(*) FROM tx WHERE customer_id NOT IN (SELECT customer_id FROM raw_customers)")
    con.sql("DELETE FROM tx WHERE customer_id NOT IN (SELECT customer_id FROM raw_customers)")
    log.append(("Customer missing from the customer table", "Cannot be described or contacted", None, removed))

    removed = count("SELECT COUNT(*) FROM tx WHERE price <= 0 OR price IS NULL")
    con.sql("DELETE FROM tx WHERE price <= 0 OR price IS NULL")
    log.append(("Price zero, negative or empty", "Not a real sale", None, removed))

    resellers = con.sql(f"""
        SELECT customer_id FROM tx GROUP BY customer_id, t_dat
        HAVING COUNT(*) > {config.MAX_ITEMS_PER_DAY}""").df()["customer_id"].unique()
    con.register("resellers", pd.DataFrame({"customer_id": resellers}))
    removed = count("SELECT COUNT(*) FROM tx WHERE customer_id IN (SELECT customer_id FROM resellers)")
    con.sql("DELETE FROM tx WHERE customer_id IN (SELECT customer_id FROM resellers)")
    log.append((f"Customer bought more than {config.MAX_ITEMS_PER_DAY} items on one day "
                f"({len(resellers):,} customers, all their rows)",
                "Looks like a reseller or a shared account, not one household", None, removed))

    duplicates = count("""SELECT COALESCE(SUM(n - 1), 0) FROM (
        SELECT COUNT(*) AS n FROM tx
        GROUP BY t_dat, customer_id, article_id, price, sales_channel_id HAVING COUNT(*) > 1)""")
    log.append(("Identical rows (same day, customer, article, price, channel): kept",
                "The file has no quantity column. Two units bought together appear as two rows", None, 0))

    n_end = count("SELECT COUNT(*) FROM tx")
    log.append(("Transactions left", "", n_end, n_start - n_end))
    log_df = pd.DataFrame(log, columns=["rule", "why", "rows", "removed"]).astype({"rows": "Int64"})
    save_table(log_df, "step03_cleaning_log")
    print(f"Identical rows kept as quantities: {duplicates:,}")

    con.sql(f"""COPY (
        SELECT article_id, product_code, prod_name, product_type_name, product_group_name,
               index_group_name, garment_group_name, {category_sql()} AS category
        FROM raw_articles) TO '{config.ARTICLES_CLEAN}' (FORMAT PARQUET)""")
    con.sql(f"""COPY (
        SELECT t.t_dat, t.customer_id, t.article_id, t.price, t.sales_channel_id,
               a.category, a.product_type_name, a.index_group_name
        FROM tx t JOIN '{config.ARTICLES_CLEAN}' a USING (article_id)
        ORDER BY t.customer_id, t.t_dat) TO '{config.TRANSACTIONS_CLEAN}' (FORMAT PARQUET)""")

    # Customer table: recode the account flags; impossible ages become empty (age only describes).
    bad_age = count(f"""SELECT COUNT(*) FROM raw_customers
        WHERE age IS NULL OR age < {config.MIN_AGE} OR age > {config.MAX_AGE}""")
    con.sql(f"""COPY (
        SELECT customer_id,
               CASE WHEN age BETWEEN {config.MIN_AGE} AND {config.MAX_AGE} THEN age END AS age,
               COALESCE(FN, 0)::INT AS fashion_news,
               COALESCE(Active, 0)::INT AS active_flag,
               COALESCE(club_member_status, 'UNKNOWN') AS club_member_status,
               CASE WHEN fashion_news_frequency IN ('Regularly', 'Monthly') THEN fashion_news_frequency
                    ELSE 'None' END AS news_frequency
        FROM raw_customers) TO '{config.CUSTOMERS_CLEAN}' (FORMAT PARQUET)""")
    customer_log = pd.DataFrame([
        ("Age empty or outside 16-99", "Kept; age set to empty. Age only describes groups", bad_age),
        ("FN / Active empty", "Empty means 'no' in this file, so recoded to 0", None),
        ("fashion_news_frequency 'NONE', 'None' or empty", "Merged into one level 'None'", None),
    ], columns=["rule", "action", "customers"]).astype({"customers": "Int64"})
    save_table(customer_log, "step03_customer_rules")


if __name__ == "__main__":
    main()
