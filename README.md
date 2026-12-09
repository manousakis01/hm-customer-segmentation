# H&M customer segmentation: from tops-only to trousers and shoes

Customer Analytics, homework 1 (AUEB). Emmanouil Manousakis.

**Objective:** I want customers who only buy tops to also buy trousers or shoes.

This repository applies the 10-step segmentation process from class to the
[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
data. The full write-up is **[`report/index.html`](report/index.html)**: open it in a browser.

## Result in short

- **23,236** customers bought tops on at least two days, never bought trousers, skirts, shorts,
  dresses, outerwear or shoes, and were still shopping in the six months before 30 June 2020.
  Only 9.0% of them bought trousers or shoes in the next 12 weeks, against 27.4% of all repeat customers.
- k-means on six behaviours gives **6 stable groups** (bootstrap overlap ≥ 0.97), split by
  channel (online / store), recency (recent / lapsing) and basket breadth.
- The **3 recent groups** are targeted, each with its own offer; the 3 lapsing groups are
  knocked out (they need a win-back first). After filters: **11,901 customers**, of whom
  10,117 are contacted and 1,784 form a random control group.

## Repository layout

```
├── report/
│   ├── index.html          Deliverable 1: the 10 steps, documented
│   └── figures/            figures used by the report (written by the code)
├── segmentation/           one module per code-based step
│   ├── config.py           paths, dates, category definitions, chosen K
│   ├── common.py           shared helpers (DuckDB, tables, figures)
│   ├── step02_understand.py
│   ├── step03_clean.py
│   ├── step04_columns.py
│   ├── step05_prepare.py
│   ├── step06_kmeans.py
│   ├── step07_options.py
│   ├── step08_stability.py
│   ├── step09_profiles.py
│   └── step10_targets.py
├── outputs/tables/         every table quoted in the report, as CSV
├── data/
│   ├── raw/                the Kaggle CSVs go here (not committed)
│   └── processed/          intermediate files (not committed)
├── run_all.py              runs steps 2 to 10 in order
├── pyproject.toml          dependencies (uv)
└── requirements.txt        the same dependencies, for pip
```

Step 1 (deciding the objective) has no code; it is written up in the report and its
definitions live in `segmentation/config.py`.

## How to run

**1. Get the data.** Accept the competition rules on
[Kaggle](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/rules),
download the data and put these three files, unzipped, in `data/raw/`:

```
data/raw/articles.csv
data/raw/customers.csv
data/raw/transactions_train.csv     (3.5 GB)
```

The images and `sample_submission.csv` are not needed. With the Kaggle CLI:

```bash
for f in articles.csv customers.csv transactions_train.csv; do
    kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f "$f" -p data/raw
done
cd data/raw && for z in *.zip; do unzip -o "$z" && rm "$z"; done && cd ../..
```

**2. Install and run** with [uv](https://docs.astral.sh/uv/) (Python 3.10 or newer):

```bash
uv sync
uv run python run_all.py
```

or with pip:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
```

The whole run takes about 3 minutes on a laptop (step 8, the 900 bootstrap runs, takes most of
it). DuckDB used about 8 GB of memory at its peak on a 24 GB machine; on smaller machines it
spills to disk and is slower. Every table is printed and saved to `outputs/tables/`,
and every figure to `report/figures/`. A single step can be run on its own once the earlier
ones have run, e.g. `uv run python -m segmentation.step09_profiles`, and
`uv run python run_all.py --from 6` restarts at step 6.

Results are deterministic (fixed seed 42).

## Changing the analysis

Everything a reader might want to change is in `segmentation/config.py`: what counts as a top
or trousers, the cutoff date, the scope filters (two shopping days, active in 180 days),
the number of random starts and bootstrap runs, and `CHOSEN_K`, the number of groups picked in
step 8 by reading `outputs/tables/step08_centres.csv`.

## Data licence

The H&M data is under the Kaggle competition rules and may not be redistributed, so `data/`
is git-ignored. Only aggregated tables (no customer IDs) and figures are in the repository.
The campaign target list with customer IDs is written to `data/processed/` and stays local.
