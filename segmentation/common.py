"""Small helpers used by several steps."""

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from segmentation import config  # noqa: E402

# The same colour order as the class guide, colour-blind safe (Okabe-Ito)
COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442",
          "#882255", "#44AA99", "#999933"]


def connect() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()


def require(*paths) -> None:
    missing = [p for p in paths if not p.exists()]
    if missing:
        names = ", ".join(str(p.relative_to(config.ROOT)) for p in missing)
        raise SystemExit(f"Missing {names}. See README.md: download the data, or run the earlier steps.")


def save_table(df: pd.DataFrame, name: str, show: bool = True) -> None:
    config.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.TABLES / f"{name}.csv", index=False)
    if show:
        with pd.option_context("display.width", 160, "display.max_columns", 30):
            print(f"\n{name}\n{df.to_string(index=False)}")


def save_figure(fig: plt.Figure, name: str) -> None:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e4e7eb", "grid.linewidth": 0.8,
        "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 11,
        "axes.prop_cycle": plt.cycler(color=COLORS),
    })


def category_sql() -> str:
    """SQL CASE that maps an article to its category (see config)."""
    outer = ", ".join(f"'{t}'" for t in config.OUTERWEAR_TYPES)
    trousers = ", ".join(f"'{t}'" for t in config.TROUSER_TYPES)
    return f"""
    CASE
        WHEN product_group_name = 'Garment Upper body' AND product_type_name NOT IN ({outer}) THEN 'top'
        WHEN product_group_name = 'Garment Upper body' THEN 'outerwear'
        WHEN product_type_name IN ({trousers}) THEN 'trousers'
        WHEN product_group_name = 'Garment Lower body' THEN 'bottom'
        WHEN product_group_name = 'Garment Full body' THEN 'full_body'
        WHEN product_group_name = 'Shoes' THEN 'shoes'
        ELSE 'other'
    END"""
