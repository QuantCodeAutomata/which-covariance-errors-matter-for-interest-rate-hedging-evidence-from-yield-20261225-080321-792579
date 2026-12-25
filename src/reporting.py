"""Common output helpers of the experiments: cells, tables and figures."""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

from matplotlib import pyplot as plt

from src import config, hedging

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def cells() -> list[tuple[str, int, str]]:
    """The nine market-portfolio cells as (market, portfolio column, portfolio name)."""
    return [
        (market, column, portfolio)
        for market in config.MARKETS
        for column, portfolio in enumerate(hedging.PORTFOLIOS)
    ]


def save_table(frame: pd.DataFrame, name: str) -> Path:
    """Write an aggregate table to results/<name>.csv."""
    if frame.empty:
        raise ValueError(f"Table {name} is empty")
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    frame.to_csv(path, index=False, float_format="%.6g")
    print(f"--- {name} ({len(frame)} rows)")
    print(frame.head(30).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    return path


def save_figure(figure: plt.Figure, name: str) -> Path:
    """Write a static figure to results/<name>.png and close it."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path
