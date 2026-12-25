"""Decision discrepancies and their relation to next-month P&L (Table 6, Section 6.3).

Run with ``python -m exp.exp3``.
"""

import pandas as pd

from src import config, diagnostics, reporting
from src import representations as r
from src.pipeline import load_history
from src.reporting import plt

SCORES = ("F", "G", "metric", "certificate", "distance")
OUTCOMES = ("distance", "regret", "pnl_change_mse", "delta_mse")


def plot_medians(table: pd.DataFrame) -> None:
    """Median projected discrepancy and median position distance per model."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    panels = (("G", "Median G (squared bp)"), ("distance", "Median position distance"))
    for axis, (column, label) in zip(axes, panels):
        axis.bar(table.model, table[column])
        axis.set_ylabel(label)
        axis.set_title(label)
        axis.tick_params(axis="x", rotation=30)
    figure.suptitle("Decision discrepancies against the Full covariance")
    reporting.save_figure(figure, "exp3_discrepancies")


def main() -> None:
    """Reproduce Table 6, the curvature-score correlations and the conditional split."""
    histories = [load_history(market) for market in config.MARKETS]
    panels = {
        name: pd.concat(
            [diagnostics.decision_panel(h, name) for h in histories], ignore_index=True
        )
        for name in r.REPRESENTATIONS
    }
    panel = pd.concat(panels.values(), ignore_index=True)
    table = diagnostics.discrepancy_table(panel)
    reporting.save_table(table, "exp3_table6_discrepancies")
    correlations = diagnostics.cell_correlations(panel, SCORES, OUTCOMES)
    medians = (
        correlations.groupby(["model", "score", "outcome"], sort=False)
        .spearman.median().reset_index(name="median_spearman")
    )
    reporting.save_table(medians, "exp3_curvature_correlations")
    splits = [
        {"outputs": outputs, **diagnostics.conditional_split(panels[plain], panels[weighted])}
        for outputs, plain, weighted in (
            ("refit", r.AE, r.RAE), ("joint", r.AE_JOINT, r.RAE_JOINT),
        )
    ]
    reporting.save_table(pd.DataFrame(splits), "exp3_conditional_split")
    plot_medians(table)


if __name__ == "__main__":
    main()
