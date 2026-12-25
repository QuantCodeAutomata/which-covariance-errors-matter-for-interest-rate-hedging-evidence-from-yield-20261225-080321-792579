"""Common-position and own-position projected reconstruction RMSE (Table 5).

Run with ``python -m exp.exp2``.
"""

import numpy as np
import pandas as pd

from src import config, diagnostics, reporting
from src import representations as r
from src.pipeline import MarketHistory, load_history, perturbed_history
from src.reporting import plt


def own_versus_full(projections: pd.DataFrame) -> pd.DataFrame:
    """Cells in which a model's own-position test MSE exceeds its MSE at Full positions."""
    wide = projections.pivot_table(
        index=["model", "market", "portfolio"], columns="position", values="rmse_bp", sort=False
    )
    greater = wide.Own > wide[r.FULL]
    summary = greater.groupby("model", sort=False).agg(["sum", "size"]).reset_index()
    return summary.rename(columns={"sum": "cells_own_above_full", "size": "cells"})


def perturbation_table(published: MarketHistory, perturbed: MarketHistory) -> pd.DataFrame:
    """Table 5 rows of one market before and after the input perturbation."""
    rows = []
    for label, history in (("published", published), ("perturbed", perturbed)):
        table = diagnostics.weighting_table(diagnostics.projection_table(history))
        table = table[table.market != "All"]
        table.insert(0, "inputs", label)
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def plot_weighting(table: pd.DataFrame) -> None:
    """Weighted-minus-ordinary projected RMSE per cell and position path."""
    cells = table[table.market != "All"]
    labels = [f"{m} {p}" for m, p in zip(cells.market, cells.portfolio)]
    paths = [*diagnostics.COMMON_POSITIONS, "Own"]
    figure, axis = plt.subplots(figsize=(11, 4.5))
    for k, path in enumerate(paths):
        axis.bar(np.arange(len(labels)) + (k - 2) * 0.16, cells[path].astype(float), 0.16, label=path)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(np.arange(len(labels)), labels, rotation=30, ha="right")
    axis.set_ylabel("R-AE minus AE projected RMSE (bp)")
    axis.set_title("Exposure weighting at common and own hedge positions")
    axis.legend(title="Position path", ncol=5)
    reporting.save_figure(figure, "exp2_weighting")


def main() -> None:
    """Reproduce Table 5 and the own-position checks of Section 6.2."""
    histories = [load_history(market) for market in config.MARKETS]
    projections = pd.concat([diagnostics.projection_table(h) for h in histories], ignore_index=True)
    table = diagnostics.weighting_table(projections)
    reporting.save_table(table, "exp2_table5_weighting")
    reporting.save_table(projections, "exp2_projected_rmse")
    reporting.save_table(diagnostics.decomposition_table(projections), "exp2_decomposition")
    reporting.save_table(diagnostics.inequality_summary(histories), "exp2_proposition2")
    reporting.save_table(own_versus_full(projections), "exp2_own_vs_full")
    published = histories[config.MARKETS.index(config.PERTURBATION_MARKET)]
    reporting.save_table(
        perturbation_table(published, perturbed_history(config.PERTURBATION_MARKET)),
        "exp2_perturbation_sensitivity",
    )
    plot_weighting(table)


if __name__ == "__main__":
    main()
