"""Projected reconstruction errors and decision discrepancies (Sections 6.2 and 6.3).

All functions use the monthly estimates in :class:`~src.pipeline.MarketHistory`.
The training sample covariance (Full) is the reference ``C`` and a
representation's reconstruction-only covariance is the candidate ``C_hat``.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import config, hedging, inference
from src import representations as r
from src.pipeline import MarketHistory

# Position paths of Table 5 at which both residual maps are projected.
COMMON_POSITIONS = ("Unhedged", r.FULL, r.AE, r.RAE)


def _positions(history: MarketHistory, name: str) -> np.ndarray:
    """Position path (T, m, p) of a covariance input or the unhedged path."""
    if name == "Unhedged":
        return np.zeros_like(history.position(r.FULL))
    return history.position(name)


def _exposure_path(positions: np.ndarray) -> np.ndarray:
    """v_t = s + H h_t for every decision, (T, d, p)."""
    return np.stack([hedging.exposures(h) for h in positions])


def projected_rmse(history: MarketHistory, model: str, positions: np.ndarray) -> np.ndarray:
    """E_{i,j} of Section 6.2: RMS of (s + H h_j)' eps_i over evaluation intervals.

    Args:
        history: monthly estimates of one market.
        model: representation whose reconstruction errors are projected.
        positions: monthly position path (T, m, p), fixed before each month.

    Returns:
        One value per portfolio in portfolio-value bp.
    """
    exposures = _exposure_path(positions)[history.month_index]
    projected = np.einsum("nd,ndp->np", history.error(model), exposures)
    return np.sqrt(np.mean(projected**2, axis=0))


def projection_table(history: MarketHistory) -> pd.DataFrame:
    """E_{i,j} of the four representations at the common and own positions."""
    records = []
    for model in r.FOUR:
        for path in (*COMMON_POSITIONS, "Own"):
            positions = _positions(history, model if path == "Own" else path)
            values = projected_rmse(history, model, positions)
            for portfolio, value in zip(hedging.PORTFOLIOS, values):
                records.append({
                    "market": history.market, "portfolio": portfolio,
                    "model": model, "position": path, "rmse_bp": value,
                })
    return pd.DataFrame(records)


def weighting_table(projections: pd.DataFrame) -> pd.DataFrame:
    """Table 5: E_{R,j} - E_{A,j} at common positions and E_{R,R} - E_{A,A}.

    The last row counts the cells with lower error under exposure weighting.
    """
    wide = projections.pivot_table(
        index=["market", "portfolio", "position"], columns="model", values="rmse_bp", sort=False
    )
    difference = (wide[r.RAE] - wide[r.AE]).unstack("position")[[*COMMON_POSITIONS, "Own"]]
    counts = (difference < 0).sum()
    table = difference.reset_index()
    total = pd.DataFrame([{"market": "All", "portfolio": "lower of 9", **counts.to_dict()}])
    return pd.concat([table, total], ignore_index=True)


def decomposition_table(projections: pd.DataFrame) -> pd.DataFrame:
    """Own-position difference split into reconstruction and position effects.

    Ordering of Section 6.2: (E_{R,A} - E_{A,A}) + (E_{R,R} - E_{R,A}); the
    symmetric attribution of MSE averages both orderings.
    """
    keyed = projections.set_index(["market", "portfolio", "model", "position"]).rmse_bp
    records = []
    for market, portfolio in keyed.index.droplevel(["model", "position"]).unique():
        value = lambda model, path: keyed.loc[(market, portfolio, model, path)]
        e_aa, e_ar = value(r.AE, r.AE), value(r.AE, r.RAE)
        e_ra, e_rr = value(r.RAE, r.AE), value(r.RAE, r.RAE)
        records.append({
            "market": market, "portfolio": portfolio,
            "E_AA_bp": e_aa, "E_RA_bp": e_ra, "E_RR_bp": e_rr,
            "reconstruction_effect_bp": e_ra - e_aa,
            "position_effect_bp": e_rr - e_ra,
            "total_bp": e_rr - e_aa,
            "symmetric_reconstruction_mse": 0.5 * ((e_ra**2 - e_aa**2) + (e_rr**2 - e_ar**2)),
            "symmetric_position_mse": 0.5 * ((e_ar**2 - e_aa**2) + (e_rr**2 - e_ra**2)),
        })
    return pd.DataFrame(records)


def own_position_inequality(
    covariance: np.ndarray, candidate: np.ndarray, h_full: np.ndarray, h_model: np.ndarray, rho: float
) -> tuple[np.ndarray, np.ndarray]:
    """Both sides of Proposition 2 for one decision, one value per portfolio.

    With D(h) = J_C(h) - J_{C_hat}(h) the proposition bounds
    D(h_{C_hat}) - D(h_C) below by ||dh||^2_{A_C} + ||dh||^2_{A_hat}.
    """
    def discrepancy(h: np.ndarray) -> np.ndarray:
        return hedging.objective(covariance, h, rho) - hedging.objective(candidate, h, rho)

    H, penalty = hedging.hedge_matrix(), hedging.penalty_matrix(rho)
    step = h_model - h_full
    curvature = H.T @ (covariance + candidate) @ H + 2 * penalty
    bound = np.einsum("ip,ij,jp->p", step, curvature, step)
    return discrepancy(h_model) - discrepancy(h_full), bound


def inequality_summary(histories: list[MarketHistory], tolerance: float = 1e-7) -> pd.DataFrame:
    """Proposition 2 over all decisions of the four representations."""
    records = []
    for model in r.FOUR:
        gaps, bounds, regrets = [], [], []
        for history in histories:
            for t in range(len(history.months)):
                gap, bound = own_position_inequality(
                    history.covariance(r.FULL)[t], history.covariance(model)[t],
                    history.position(r.FULL)[t], history.position(model)[t], history.rho[t],
                )
                gaps.append(gap)
                bounds.append(bound)
                regrets.append(
                    hedging.objective(history.covariance(r.FULL)[t], history.position(model)[t], history.rho[t])
                    - hedging.objective(history.covariance(r.FULL)[t], history.position(r.FULL)[t], history.rho[t])
                )
        gap, bound = np.concatenate(gaps), np.concatenate(bounds)
        regret = np.concatenate(regrets)
        records.append({
            "model": model, "decisions": gap.size,
            "holds": int((gap >= bound - tolerance).sum()),
            "holds_regret_bound": int(((gap >= regret - tolerance) & (regret >= -tolerance)).sum()),
            "min_difference_D": gap.min(), "min_slack": (gap - bound).min(),
            "median_difference_D": np.median(gap),
        })
    return pd.DataFrame(records)


def decision_scores(
    covariance: np.ndarray, candidate: np.ndarray, h_full: np.ndarray, h_model: np.ndarray,
    rho: float, limit: float = config.POSITION_LIMIT,
) -> dict[str, np.ndarray]:
    """Discrepancy and curvature scores of one decision (Section 6.3).

    Returns arrays with one entry per portfolio: global F, projected G, position
    distance, metric bound g' A_hat^{-1} g, certificate e' A_C^{-1} e, training
    regret J_C(h_hat) - J_C(h_C) and whether both hedges are interior.
    """
    H, penalty = hedging.hedge_matrix(), hedging.penalty_matrix(rho)
    error = candidate - covariance
    g = H.T @ error @ hedging.exposures(h_full)
    e = H.T @ error @ hedging.exposures(h_model)
    a_full = H.T @ covariance @ H + penalty
    a_model = H.T @ candidate @ H + penalty
    largest = np.maximum(np.abs(h_full).max(axis=0), np.abs(h_model).max(axis=0))
    return {
        "F": np.full(g.shape[1], np.linalg.norm(error)),
        "G": np.linalg.norm(g, axis=0),
        "distance": np.linalg.norm(h_model - h_full, axis=0),
        "metric": np.sum(g * np.linalg.solve(a_model, g), axis=0),
        "certificate": np.sum(e * np.linalg.solve(a_full, e), axis=0),
        "regret": hedging.objective(covariance, h_model, rho)
        - hedging.objective(covariance, h_full, rho),
        "interior": largest < limit - config.BOUND_TOL,
    }


def decision_panel(history: MarketHistory, model: str) -> pd.DataFrame:
    """Scores of every (month, portfolio) decision with next-month outcomes.

    ``pnl_change_mse`` is M_d, the mean squared incremental exact P&L of the
    month following the decision, and ``delta_mse`` the candidate-minus-Full
    mean squared P&L. The panel is kept in memory only.
    """
    full_pnl = history.daily_pnl(history.position(r.FULL))
    model_pnl = history.daily_pnl(history.position(model))
    frames = []
    for t, month in enumerate(history.months):
        scores = decision_scores(
            history.covariance(r.FULL)[t], history.covariance(model)[t],
            history.position(r.FULL)[t], history.position(model)[t], history.rho[t],
        )
        rows = history.month_index == t
        frame = pd.DataFrame(scores)
        frame["pnl_change_mse"] = np.mean((model_pnl[rows] - full_pnl[rows]) ** 2, axis=0)
        frame["delta_mse"] = np.mean(model_pnl[rows] ** 2 - full_pnl[rows] ** 2, axis=0)
        frame["month"], frame["portfolio"] = month, hedging.PORTFOLIOS
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True)
    panel["market"], panel["model"] = history.market, model
    panel["ratio"] = panel.distance / panel.G.where(panel.G > 0)
    return panel


def cell_correlations(
    panel: pd.DataFrame, scores: tuple[str, ...], outcomes: tuple[str, ...]
) -> pd.DataFrame:
    """Spearman correlation of every score-outcome pair within model and cell."""
    records = []
    for (model, market, portfolio), group in panel.groupby(["model", "market", "portfolio"], sort=False):
        for score in scores:
            for outcome in outcomes:
                records.append({
                    "model": model, "market": market, "portfolio": portfolio,
                    "score": score, "outcome": outcome,
                    "spearman": spearmanr(group[score], group[outcome]).statistic,
                })
    return pd.DataFrame(records)


def discrepancy_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Table 6: decision medians and median within-cell rank correlations."""
    medians = panel.groupby("model", sort=False)[["F", "G", "distance", "ratio"]].median()
    pairs = {
        "rho_F_distance": ("F", "distance"),
        "rho_G_distance": ("G", "distance"),
        "rho_distance_Md": ("distance", "pnl_change_mse"),
        "rho_distance_dM": ("distance", "delta_mse"),
    }
    for column, (score, outcome) in pairs.items():
        cells = cell_correlations(panel, (score,), (outcome,))
        medians[column] = cells.groupby("model", sort=False).spearman.median()
    medians["decisions"] = panel.groupby("model", sort=False).size()
    medians["interior_share"] = panel.groupby("model", sort=False).interior.mean()
    return medians.reset_index()


def conditional_split(
    plain: pd.DataFrame, weighted: pd.DataFrame,
    block: int = config.CONDITIONAL_BLOCK, draws: int = config.CONDITIONAL_DRAWS,
) -> dict[str, float]:
    """Next-month outcomes among decisions where weighting lowers G (Section 6.3).

    ``plain`` and ``weighted`` are decision panels of AE and R-AE. The interval
    of the pooled frequency difference resamples calendar months in circular
    blocks, common to all cells.
    """
    keys = ["month", "market", "portfolio"]
    pair = plain.set_index(keys).join(weighted.set_index(keys), lsuffix="_A", rsuffix="_R")
    if len(pair) != len(plain):
        raise ValueError("Panels of the two models do not match")
    lower_g = pair.G_R < pair.G_A
    farther = pair.distance_R > pair.distance_A
    worse = (pair.delta_mse_R - pair.delta_mse_A) > 0
    interior = pair.interior_A & pair.interior_R
    months = pair.index.get_level_values("month")

    def monthly(mask: pd.Series) -> np.ndarray:
        return mask.groupby(months).sum().sort_index().to_numpy(float)

    counts = np.stack([
        monthly(lower_g & farther & worse), monthly(lower_g & farther),
        monthly(lower_g & ~farther & worse), monthly(lower_g & ~farther),
    ], axis=1)
    size = len(counts)
    rng = np.random.default_rng(np.random.SeedSequence([config.SELECTION_SEED, size, block]))
    indices = inference.circular_block_indices(size, block, draws, rng)
    sums = inference.multiplicities(indices, size) @ counts
    resampled = sums[:, 0] / sums[:, 1] - sums[:, 2] / sums[:, 3]
    higher_far, far, higher_near, near = counts.sum(axis=0)
    low, high = np.quantile(resampled, [0.025, 0.975])
    return {
        "decisions": len(pair), "lower_G": int(lower_g.sum()), "farther": int(far),
        "farther_interior": int((lower_g & farther & interior).sum()),
        "higher_mse_farther": int(higher_far), "share_farther_pct": 100 * higher_far / far,
        "closer": int(near), "higher_mse_closer": int(higher_near),
        "share_closer_pct": 100 * higher_near / near,
        "difference_pp": 100 * (higher_far / far - higher_near / near),
        "ci_low_pp": 100 * low, "ci_high_pp": 100 * high,
    }
