"""Tables 2, 3, 7 and the selection sensitivity with published network outputs.

The monthly scores and positions of the refitted AE and R-AE are replaced by those
of the authors' replication package; everything else is computed by ``src``. This
separates differences due to network training from the rest of the pipeline.

Run with ``python -m exp.reference_check``.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from data import data_loader
from exp.exp4 import sensitivity
from src import config, evaluation, hedging, inference, reporting, selection
from src import representations as r
from src.pipeline import INPUTS, MarketHistory, load_history

# Model names of the authors' files for the two refitted networks.
REFERENCE_MODELS = {r.AE: "AE_refit", r.RAE: "R-AE_refit"}
# Score columns of the authors' files in the order of ``selection.RULES``.
REFERENCE_COLUMNS = {
    "Curve RMSE": "mse", "Target RMSE": "target_mse", "F": "F2", "G": "G2",
    "Regret": "regret", "Repriced variance": "variance",
}


def substitute(history: MarketHistory, scores: np.ndarray, reference: pd.DataFrame) -> None:
    """Overwrite network positions and scores in place with the published ones."""
    portfolios = list(hedging.PORTFOLIOS)
    for name, model in REFERENCE_MODELS.items():
        rows = reference[reference.model == model]

        def table(column: str) -> np.ndarray:
            values = rows.pivot(index="month", columns="portfolio", values=column)
            # The published files number the decision months from zero.
            if list(values.index) != list(range(len(history.months))):
                raise ValueError(f"{history.market} {model}: decision months differ")
            return values[portfolios].to_numpy()

        history.positions[:, INPUTS.index(name)] = np.stack(
            [table(column) for column in ("h2", "h5", "h10")], axis=1
        )
        k = selection.CANDIDATES.index(name)
        for i, rule in enumerate(selection.RULES):
            scores[:, i, k] = table(REFERENCE_COLUMNS[rule])


def market_check(market: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, MarketHistory, np.ndarray]:
    """Risk levels, contrasts, selection risk, history and scores of one market."""
    history = load_history(market)
    scores = selection.validation_scores(history)
    substitute(history, scores, data_loader.load_reference_scores(market))
    start = config.VALIDATION_MONTHS
    strategies = selection.build_strategies(history, scores, start, start)
    return (
        evaluation.risk_table(history),
        evaluation.contrast_table(history),
        selection.risk_records(history, strategies, start, 0.0),
        history,
        scores,
    )


def main() -> None:
    """Write the tables that isolate the network-training differences."""
    with ProcessPoolExecutor(len(config.MARKETS)) as pool:
        results = list(pool.map(market_check, config.MARKETS))
    *tables, histories, scores = zip(*results)
    risk, contrasts, selected = (pd.concat(items, ignore_index=True) for items in tables)
    contrasts["p_holm"] = inference.holm_adjust(contrasts.p_value.to_numpy())
    summary = evaluation.contrast_summary(contrasts)
    # The joint fits are not published per month, so their contrasts are not repeated.
    summary = summary[~summary.astype(str).apply(lambda row: row.str.contains("joint").any(), axis=1)]
    reporting.save_table(summary, "check_table2_reference_networks")
    reporting.save_table(risk[risk.model.isin([r.AE, r.RAE, r.FULL])], "check_table3_reference_networks")
    reporting.save_table(selection.summary_table(selected), "check_table7_reference_networks")
    reporting.save_table(sensitivity(list(histories), list(scores)), "check_sensitivity_reference_networks")


if __name__ == "__main__":
    main()
