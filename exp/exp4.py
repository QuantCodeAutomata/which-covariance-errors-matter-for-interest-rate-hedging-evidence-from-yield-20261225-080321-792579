"""Rolling model selection by past constrained hedge loss (Table 7, Section 6.4).

Run with ``python -m exp.exp4``.
"""

import numpy as np
import pandas as pd

from src import config, inference, reporting, selection
from src import representations as r
from src.pipeline import MarketHistory, load_history
from src.reporting import plt


def month_position(history: MarketHistory, month: str) -> int:
    """Index of a decision month "YYYY-MM"."""
    matches = np.flatnonzero(history.months == month)
    if len(matches) != 1:
        raise ValueError(f"{month} is not a decision month of {history.market}")
    return int(matches[0])


def sensitivity(histories: list[MarketHistory], scores: list[np.ndarray]) -> pd.DataFrame:
    """Validation lengths on a matched start and transaction costs on the main sample."""
    settings = [
        (window, month_position(histories[0], config.VALIDATION_MATCHED_START), cost)
        for window in config.VALIDATION_SENSITIVITY
        for cost in (0.0, config.TRANSACTION_COST_BP)
    ]
    settings += [
        (config.VALIDATION_MONTHS, config.VALIDATION_MONTHS, cost)
        for cost in (0.0, config.TRANSACTION_COST_BP)
    ]
    tables = []
    for window, start, cost in settings:
        risk = pd.concat([
            selection.risk_records(h, selection.build_strategies(h, s, window, start), start, cost)
            for h, s in zip(histories, scores)
        ])
        table = selection.summary_table(risk)
        table = table[table.rule == "Regret"]
        table.insert(0, "cost_bp", cost)
        table.insert(0, "first_month", histories[0].months[start])
        table.insert(0, "validation_months", window)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def plot_gaps(risk: pd.DataFrame) -> None:
    """Volatility gaps of regret selection against its references, per cell."""
    keyed = risk.set_index(["rule", "candidates", "market", "portfolio"]).volatility
    labels = [f"{m} {p}" for m, _, p in reporting.cells()]
    figure, axis = plt.subplots(figsize=(11, 4.5))
    for k, (tested, reference) in enumerate(selection.TESTED_PAIRS):
        gaps = [keyed.loc[(*tested, m, p)] - keyed.loc[(*reference, m, p)] for m, _, p in reporting.cells()]
        axis.bar(np.arange(len(labels)) + (k - 1) * 0.27, gaps, 0.27,
                 label=f"Regret of {tested[1]} minus {reference[0]}")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(np.arange(len(labels)), labels, rotation=30, ha="right")
    axis.set_ylabel("Volatility gap (bp)")
    axis.set_title("Selection by past constrained hedge loss")
    axis.legend()
    reporting.save_figure(figure, "exp4_selection_gaps")


def main() -> None:
    """Run the selection protocol and write Table 7 with its sensitivity checks."""
    histories = [load_history(market) for market in config.MARKETS]
    scores = [selection.validation_scores(h) for h in histories]
    start = config.VALIDATION_MONTHS
    strategies = [
        selection.build_strategies(h, s, config.VALIDATION_MONTHS, start)
        for h, s in zip(histories, scores)
    ]
    risk = pd.concat(
        [selection.risk_records(h, s, start, 0.0) for h, s in zip(histories, strategies)],
        ignore_index=True,
    )
    reporting.save_table(selection.summary_table(risk), "exp4_table7_selection")
    reporting.save_table(risk, "exp4_risk_by_cell")
    tests = pd.concat(
        [selection.paired_tests(h, s, start) for h, s in zip(histories, strategies)],
        ignore_index=True,
    )
    tests["p_holm"] = inference.holm_adjust(tests.p_value.to_numpy())
    reporting.save_table(tests, "exp4_selection_tests")
    reporting.save_table(selection.choice_counts(strategies), "exp4_choice_counts")
    reporting.save_table(
        selection.agreement(strategies, "Regret", "Repriced variance"), "exp4_regret_variance_agreement"
    )
    reporting.save_table(sensitivity(histories, scores), "exp4_sensitivity")
    plot_gaps(risk)
    print(f"Reference estimators: {r.FULL}, {r.SHRINK}; first decision {histories[0].months[start]}, "
          f"{len(histories[0].months) - start} decisions per cell")


if __name__ == "__main__":
    main()
