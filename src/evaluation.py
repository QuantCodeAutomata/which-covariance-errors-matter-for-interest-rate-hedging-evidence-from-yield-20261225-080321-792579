"""Historical risk comparisons and training diagnostics (Sections 6.1 and 6.2)."""

import numpy as np
import pandas as pd

from src import config, hedging, inference
from src import representations as r
from src.pipeline import INPUTS, MarketHistory

# Paired contrasts of Table 2, first minus second model.
CONTRASTS = (
    (r.RAE, r.AE),
    (r.AE, r.PCA),
    (r.RAE, r.WPCA),
    (r.AE, r.FULL),
    (r.RAE, r.FULL),
    (r.AE, r.AE_JOINT),
    (r.RAE, r.RAE_JOINT),
)


def strategy_pnl(history: MarketHistory) -> dict[str, np.ndarray]:
    """Exact repriced daily P&L (n, portfolios) of all covariance inputs and benchmarks."""
    pnl = {name: history.daily_pnl(history.position(name)) for name in INPUTS}
    for name, position in hedging.duration_hedges().items():
        pnl[name] = history.daily_pnl(np.repeat(position[None], len(history.months), axis=0))
    return pnl


def risk_table(history: MarketHistory) -> pd.DataFrame:
    """Volatility and 97.5% ES per portfolio and strategy."""
    records = []
    for name, pnl in strategy_pnl(history).items():
        values = inference.point_risk(pnl)
        for column, portfolio in enumerate(hedging.PORTFOLIOS):
            records.append({
                "market": history.market, "portfolio": portfolio, "model": name,
                "days": len(pnl), "volatility_bp": values[column, 0], "es975_bp": values[column, 1],
            })
    return pd.DataFrame(records)


def contrast_table(
    history: MarketHistory, draws: int = config.BOOTSTRAP_DRAWS
) -> pd.DataFrame:
    """Paired gaps of ``CONTRASTS`` with unadjusted bootstrap p-values.

    All strategies of one market share the circular block resamples; fitted
    models and positions are conditioned on.
    """
    pnl = strategy_pnl(history)
    names = sorted({name for pair in CONTRASTS for name in pair})
    size = len(hedging.PORTFOLIOS)
    stacked = np.hstack([pnl[name] for name in names])
    seed = [config.BOOTSTRAP_SEED, config.MARKETS.index(history.market)]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    point = inference.point_risk(stacked)
    samples = inference.bootstrap_risk(stacked, rng, draws)
    records = []
    for first, second in CONTRASTS:
        for column, portfolio in enumerate(hedging.PORTFOLIOS):
            i, j = names.index(first) * size + column, names.index(second) * size + column
            gap = point[i] - point[j]
            differences = samples[:, i] - samples[:, j]
            pvalues = inference.centered_pvalues(differences, gap)
            bounds = np.quantile(differences, [0.025, 0.975], axis=0)
            for k, metric in enumerate(inference.METRICS):
                records.append({
                    "market": history.market, "portfolio": portfolio,
                    "contrast": f"{first} - {second}", "metric": metric,
                    "gap_bp": gap[k], "ci_low_bp": bounds[0, k], "ci_high_bp": bounds[1, k],
                    "p_value": pvalues[k],
                })
    return pd.DataFrame(records)


def contrast_summary(contrasts: pd.DataFrame, alpha: float = config.HOLM_ALPHA) -> pd.DataFrame:
    """Table 2: median gap, lower counts and Holm-significant counts over the cells.

    ``contrasts`` must already contain the family-wise ``p_holm`` column.
    """
    records = []
    for (contrast, metric), group in contrasts.groupby(["contrast", "metric"], sort=False):
        significant = group.p_holm < alpha
        records.append({
            "contrast": contrast, "metric": metric, "cells": len(group),
            "median_gap_bp": group.gap_bp.median(), "lower": int((group.gap_bp < 0).sum()),
            "significant_lower": int((significant & (group.gap_bp < 0)).sum()),
            "significant_higher": int((significant & (group.gap_bp > 0)).sum()),
        })
    return pd.DataFrame(records)


def reconstruction_rmse(history: MarketHistory) -> pd.DataFrame:
    """Full-curve reconstruction RMSE in yield bp on the evaluation intervals."""
    return pd.DataFrame([
        {
            "market": history.market, "model": name,
            "rmse_yield_bp": float(np.sqrt(np.mean(history.error(name) ** 2))),
        }
        for name in r.REPRESENTATIONS
    ])


def position_distance(history: MarketHistory, first: str, second: str) -> np.ndarray:
    """||h_first - h_second||_2 per decision and portfolio, (T, portfolios)."""
    return np.linalg.norm(history.position(first) - history.position(second), axis=1)


def orthogonality_table(histories: list[MarketHistory]) -> pd.DataFrame:
    """Table 4: medians for joint fits and maxima for refitted networks."""
    rows = {
        "grad_B": "||grad_B L||_F", "grad_b": "||grad_b L||_2", "K": "||K||_F",
        "res_abs": "||C_res - C||_F", "res_rel": "||C_res - C||_F / ||C||_F",
    }
    columns = {
        "AE joint median": (r.AE_JOINT, np.median),
        "R-AE joint median": (r.RAE_JOINT, np.median),
        "AE refit max": (r.AE, np.max),
        "R-AE refit max": (r.RAE, np.max),
    }
    table = {"diagnostic": [*rows.values(), "||h_Cres - h_C||_2"]}
    for label, (name, statistic) in columns.items():
        values = [
            statistic(np.concatenate([h.diagnostic(key, name) for h in histories])) for key in rows
        ]
        distances = np.concatenate(
            [position_distance(h, f"{name} res", r.FULL).ravel() for h in histories]
        )
        table[label] = [*values, statistic(distances)]
    return pd.DataFrame(table)


def training_checks(histories: list[MarketHistory]) -> pd.DataFrame:
    """Stopping flags of the joint fits and the covariance and position effects of the refit."""
    records = []
    for joint, refit in ((r.AE_JOINT, r.AE), (r.RAE_JOINT, r.RAE)):
        change = [
            np.linalg.norm(h.covariance(refit) - h.covariance(joint), axis=(1, 2))
            / np.linalg.norm(h.covariance(joint), axis=(1, 2))
            for h in histories
        ]
        gradients = np.concatenate([
            np.maximum(h.diagnostic("grad_B", joint), h.diagnostic("grad_b", joint))
            for h in histories
        ])
        records.append({
            "network": refit,
            "fits": sum(len(h.months) for h in histories),
            "stopped_on_function_reduction": int(sum(h.diagnostic("function_stop", joint).sum() for h in histories)),
            "successful": int(sum(h.diagnostic("success", joint).sum() for h in histories)),
            "output_gradient_above_gtol": int((gradients > config.GTOL).sum()),
            "median_iterations": float(np.median(np.concatenate([h.diagnostic("iterations", joint) for h in histories]))),
            "median_relative_covariance_change": float(np.median(np.concatenate(change))),
            "median_position_change": float(np.median(np.concatenate(
                [position_distance(h, refit, joint).ravel() for h in histories]
            ))),
        })
    return pd.DataFrame(records)


def recovery_discrepancy(risk: pd.DataFrame, names: tuple[str, ...] = (r.PCA, r.WPCA, r.AE, r.RAE)) -> pd.DataFrame:
    """Largest absolute volatility and ES gap between C_res hedges and Full over the cells."""
    keyed = risk.set_index(["model", "market", "portfolio"])[["volatility_bp", "es975_bp"]]
    return pd.DataFrame([
        {
            "model": name,
            "max_abs_volatility_gap_bp": (keyed.loc[f"{name} res"] - keyed.loc[r.FULL]).volatility_bp.abs().max(),
            "max_abs_es_gap_bp": (keyed.loc[f"{name} res"] - keyed.loc[r.FULL]).es975_bp.abs().max(),
        }
        for name in names
    ])
