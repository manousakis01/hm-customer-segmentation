"""Step 2. Understand the data: size of each table, the period, and the article categories."""

import pandas as pd

from segmentation import config
from segmentation.common import category_sql, connect, require, save_table


def raw_views(con) -> None:
    """Read the three Kaggle CSVs with explicit types (article IDs keep their leading zero)."""
    con.sql(f"""CREATE OR REPLACE VIEW raw_articles AS
        SELECT * FROM read_csv('{config.ARTICLES_CSV}', header = true, auto_detect = true,
                               types = {{'article_id': 'VARCHAR', 'product_code': 'VARCHAR'}})""")
    con.sql(f"""CREATE OR REPLACE VIEW raw_customers AS
        SELECT * FROM read_csv('{config.CUSTOMERS_CSV}', header = true, auto_detect = true)""")
    con.sql(f"""CREATE OR REPLACE VIEW raw_transactions AS
        SELECT * FROM read_csv('{config.TRANSACTIONS_CSV}', header = true,
            columns = {{'t_dat': 'DATE', 'customer_id': 'VARCHAR', 'article_id': 'VARCHAR',
                        'price': 'DOUBLE', 'sales_channel_id': 'INTEGER'}})""")


COLUMNS = [
    # table, column, meaning, kind
    ("transactions", "t_dat", "Day of the purchase", "Date"),
    ("transactions", "customer_id", "Who bought (hashed)", "Label"),
    ("transactions", "article_id", "What was bought: one colour variant of a product", "Label"),
    ("transactions", "price", "Price paid, rescaled by H&M (units not given)", "Behaviour (money)"),
    ("transactions", "sales_channel_id", "1 = store, 2 = online", "Behaviour (label)"),
    ("articles", "product_type_name", "Type of product: T-shirt, Trousers, Sneakers, ... (131 values)", "Label"),
    ("articles", "product_group_name", "Coarser group: Garment Upper body, Shoes, ... (19 values)", "Label"),
    ("articles", "index_group_name", "Department: Ladieswear, Menswear, Divided, Sport, Baby/Children", "Label"),
    ("articles", "garment_group_name", "Garment family: Jersey Basic, Knitwear, ...", "Label"),
    ("articles", "colour, appearance, name, description", "What the article looks like", "Label / text"),
    ("customers", "age", "Age in years", "Customer fact"),
    ("customers", "club_member_status", "ACTIVE, PRE-CREATE or LEFT CLUB", "Account setting"),
    ("customers", "fashion_news_frequency", "Newsletter: Regularly, Monthly or None", "Account setting"),
    ("customers", "FN, Active", "1 if subscribed to fashion news / active, empty otherwise", "Account setting"),
    ("customers", "postal_code", "Postal code (hashed)", "Label"),
]


def main() -> None:
    require(config.ARTICLES_CSV, config.CUSTOMERS_CSV, config.TRANSACTIONS_CSV)
    con = connect()
    raw_views(con)

    sizes = con.sql("""
        SELECT 'transactions' AS "table", COUNT(*) AS rows, 5 AS columns,
               CAST(MIN(t_dat) AS VARCHAR) || ' to ' || CAST(MAX(t_dat) AS VARCHAR) AS period
        FROM raw_transactions
        UNION ALL SELECT 'articles', COUNT(*), 25, '' FROM raw_articles
        UNION ALL SELECT 'customers', COUNT(*), 7, '' FROM raw_customers""").df()
    save_table(sizes, "step02_tables")
    save_table(pd.DataFrame(COLUMNS, columns=["table", "column", "meaning", "kind"]),
               "step02_columns", show=False)

    con.sql(f"""CREATE TABLE art AS SELECT article_id, product_type_name, product_group_name,
                {category_sql()} AS category FROM raw_articles""")
    cats = con.sql("""
        WITH sold AS (
            SELECT a.category, COUNT(*) AS items, COUNT(DISTINCT t.customer_id) AS customers
            FROM raw_transactions t JOIN art a USING (article_id) GROUP BY 1),
        types AS (
            SELECT category, COUNT(*) AS articles,
                   STRING_AGG(DISTINCT product_type_name, ', ' ORDER BY product_type_name) AS product_types
            FROM art GROUP BY 1)
        SELECT category, articles, items, ROUND(100.0 * items / SUM(items) OVER (), 1) AS pct_items,
               customers, product_types
        FROM types JOIN sold USING (category) ORDER BY items DESC""").df()
    save_table(cats.drop(columns="product_types"), "step02_categories")
    cats.to_csv(config.TABLES / "step02_categories.csv", index=False)

    per_customer = con.execute("""
        SELECT QUANTILE_CONT(n, [0.25, 0.5, 0.75, 0.9]) AS q, AVG(n) AS mean
        FROM (SELECT customer_id, COUNT(DISTINCT t_dat) AS n FROM raw_transactions GROUP BY 1)""").fetchall()[0]
    online = con.execute("SELECT AVG((sales_channel_id = 2)::INT) FROM raw_transactions").fetchall()[0][0]
    print(f"\nShopping days per customer: quartiles {per_customer[0]}, mean {per_customer[1]:.1f}")
    print(f"Share of items bought online: {online:.1%}")


if __name__ == "__main__":
    main()
