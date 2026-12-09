"""Paths, dates and definitions shared by every step.

Everything a reader might want to change in one place: what counts as a "top", the
history and outcome windows, the cleaning thresholds, and the final choice of K.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "report" / "figures"

ARTICLES_CSV = RAW / "articles.csv"
CUSTOMERS_CSV = RAW / "customers.csv"
TRANSACTIONS_CSV = RAW / "transactions_train.csv"

TRANSACTIONS_CLEAN = PROCESSED / "transactions_clean.parquet"
ARTICLES_CLEAN = PROCESSED / "articles_clean.parquet"
CUSTOMERS_CLEAN = PROCESSED / "customers_clean.parquet"
CUSTOMER_TABLE = PROCESSED / "tops_only_customers.parquet"
PREPARED = PROCESSED / "prepared.parquet"
KMEANS_RESULTS = PROCESSED / "kmeans_results.pkl"
STABILITY_RESULTS = PROCESSED / "stability_results.pkl"
TARGET_LIST = PROCESSED / "campaign_target_list.csv"

# The data runs from 2018-09-20 to 2020-09-22. Behaviour is measured up to the cutoff;
# the last 12 weeks are kept aside to see who went on to buy trousers or shoes by themselves.
# That outcome only describes the groups. It never forms them.
CUTOFF = "2020-06-30"
OUTCOME_END = "2020-09-22"
ACTIVE_DAYS = 180  # "still a customer": bought something in the 6 months before the cutoff

# Article categories, built from H&M's own catalogue labels, checked in this order:
#   top        Garment Upper body, minus outerwear
#   outerwear  jackets, coats, blazers, waistcoats (buying only coats is not "buying tops")
#   trousers   the cross-sell product, together with shoes
#   bottom     other lower-body garments: shorts and skirts
#   full_body  dresses, jumpsuits, garment sets, dungarees
#   shoes      the other cross-sell product
#   other      everything else: underwear, socks, accessories, swimwear, nightwear, ...
OUTERWEAR_TYPES = ("Jacket", "Coat", "Blazer", "Tailored Waistcoat", "Outdoor Waistcoat")
TROUSER_TYPES = ("Trousers", "Leggings/Tights", "Outdoor trousers")
# A tops-only customer bought at least one top and nothing from these categories.
# "other" items (a bag, socks, underwear) are allowed: they are not an outfit choice.
WARDROBE = ("outerwear", "trousers", "bottom", "full_body", "shoes")
TARGET_CATEGORIES = ("trousers", "shoes")

# Step 3: a customer with more items than this on a single day is treated as a reseller
# or a data error, not a household.
MAX_ITEMS_PER_DAY = 50
MIN_AGE, MAX_AGE = 16, 99

# Step 1/4: who is in scope. One basket of tops is not a habit, so customers need at
# least this many shopping days before the cutoff, and a purchase in the last ACTIVE_DAYS.
MIN_TRIPS = 2

# Step 6 and 8 settings, from the class guide
K_RANGE = range(2, 11)
N_INIT = 50
SEED = 42
SILHOUETTE_SAMPLE = 20_000
BOOTSTRAP_SAMPLE = 20_000
BOOTSTRAP_REPS = 100
MIN_GROUP_SHARE = 0.05

# Step 8: the number of groups, chosen by reading outputs/tables/step08_*.csv
CHOSEN_K = 6
