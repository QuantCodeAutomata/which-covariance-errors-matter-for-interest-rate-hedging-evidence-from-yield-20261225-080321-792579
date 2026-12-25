"""Historical monthly hedge risk across covariance estimators (Tables 2-4).

Run with ``python -m exp.exp1``.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import config, evaluation, inference, reporting
from src import representations as r
from src.pipeline import MarketHistory, load_history
from src.reporting import plt

PLOTTED = (r.PCA, r.WPCA, r.AE, r.RAE, r.SHRINK, r.FULL)


def plot_risk(risk: pd.DataFrame) -> None:
    """Volatility and ES of the hedged cells relative to Full."""
    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    labels = [f"{m} {p}" for m, _, p in reporting.cells()]
    keyed = risk.set_index(["market", "portfolio", "model"])
    models = [name for name in PLOTTED if name != r.FULL]
    for axis, column, title in zip(axes, ("volatility_bp", "es975_bp"), ("Volatility", "97.5% ES")):
        for k, name in enumerate(models):
            gaps = [
                keyed.loc[(m, p, name), column] - keyed.loc[(m, p, r.FULL), column]
                for m, _, p in reporting.cells()
            ]
            axis.bar(np.arange(len(labels)) + (k - 2) * 0.16, gaps, 0.16, label=name)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_ylabel(f"{title} minus Full (bp)")
        axis.set_title(f"{title} of exact repriced P&L relative to the Full hedge")
    axes[0].legend(ncol=5)
    axes[1].set_xticks(np.arange(len(labels)), labels, rotation=30, ha="right")
    reporting.save_figure(figure, "exp1_risk_gaps")


def market_tables(history: MarketHistory) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Risk levels and bootstrap contrasts of one market."""
    return evaluation.risk_table(history), evaluation.contrast_table(history)


def main() -> None:
    """Reproduce the historical comparison and write its tables."""
    histories = [load_history(market) for market in config.MARKETS]
    for h in histories:
        print(f"{h.market}: {len(h.months)} decisions {h.months[0]}..{h.months[-1]}, "
              f"{len(h.shocks)} evaluation intervals")
    with ProcessPoolExecutor(len(histories)) as pool:
        results = list(pool.map(market_tables, histories))
    risk = pd.concat([item[0] for item in results], ignore_index=True)
    contrasts = pd.concat([item[1] for item in results], ignore_index=True)
    contrasts["p_holm"] = inference.holm_adjust(contrasts.p_value.to_numpy())
    reporting.save_table(evaluation.contrast_summary(contrasts), "exp1_table2_contrasts")
    reporting.save_table(contrasts, "exp1_contrasts_by_cell")
    reporting.save_table(risk, "exp1_risk_levels")
    benchmarks = risk[~risk.model.str.contains(" res| diag| joint")]
    lowest = [
        {
            "metric": column,
            "model": name,
            "cells_lowest": int(count),
        }
        for column in ("volatility_bp", "es975_bp")
        for name, count in benchmarks.loc[
            benchmarks.groupby(["market", "portfolio"])[column].idxmin(), "model"
        ].value_counts().items()
    ]
    reporting.save_table(pd.DataFrame(lowest), "exp1_lowest_risk_counts")
    reporting.save_table(evaluation.orthogonality_table(histories), "exp1_table4_orthogonality")
    reporting.save_table(evaluation.training_checks(histories), "exp1_training_checks")
    reporting.save_table(evaluation.recovery_discrepancy(risk), "exp1_full_recovery")
    rmse = pd.concat([evaluation.reconstruction_rmse(h) for h in histories], ignore_index=True)
    reporting.save_table(rmse, "exp1_reconstruction_rmse")
    plot_risk(risk)


if __name__ == "__main__":
    main()
