"""Controlled yield-curve experiments of Section 7.1.

One path fits every representation on each training window, evaluates the hedges
with the common linearized P&L v(h)'x and, for the static Gaussian and
gamma = 1 designs, scores every decision against the analytic covariance C* and
against Full. The model set of the population diagnostics follows the authors'
``inference_and_monte_carlo/oracle_decision_scores.py``.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t

from data.generate_synthetic import nonlinear_name, population_covariance, yield_curve_path
from src import config, hedging
from src import representations as r
from src.diagnostics import decision_scores

# Representations whose hedges are evaluated on the test shocks.
SIM_MODELS = (r.PCA, r.WPCA, r.AE_JOINT, r.RAE_JOINT, r.AE, r.RAE)
# Candidates of the population diagnostics (21 model-portfolio groups).
DIAGNOSTIC_MODELS = (*SIM_MODELS, r.SHRINK)
SCORES = ("F", "G", "distance", "metric", "certificate")
ORACLE, FULL_REFERENCE = "Oracle", "Full"


def diagnostic_laws() -> dict[str, float]:
    """Scenario label -> gamma of the laws with population diagnostics."""
    return {nonlinear_name(gamma): gamma for gamma in config.SIM_DIAGNOSTIC_GAMMAS}


def common_face_scores(
    reference: np.ndarray, candidate: np.ndarray, h_reference: np.ndarray,
    h_candidate: np.ndarray, rho: float, limit: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduced metric g_F' A_hat_FF^-1 g_F and certificate e_F' A_C,FF^-1 e_F.

    Defined for portfolios whose two hedges share the free set and the binding
    limits (Corollary 1); other portfolios get NaN.
    """
    H, penalty = hedging.hedge_matrix(), hedging.penalty_matrix(rho)
    error = candidate - reference
    g = H.T @ error @ hedging.exposures(h_reference)
    e = H.T @ error @ hedging.exposures(h_candidate)
    a_candidate = H.T @ candidate @ H + penalty
    a_reference = H.T @ reference @ H + penalty
    face = lambda h: np.where(np.abs(h) >= limit - config.BOUND_TOL, np.sign(h), 0)
    first, second = face(h_reference), face(h_candidate)
    metric = np.full(g.shape[1], np.nan)
    certificate = np.full(g.shape[1], np.nan)
    for column in range(g.shape[1]):
        if not np.array_equal(first[:, column], second[:, column]):
            continue
        free = first[:, column] == 0
        block = np.ix_(free, free)
        gf, ef = g[free, column], e[free, column]
        metric[column] = gf @ np.linalg.solve(a_candidate[block], gf) if free.any() else 0.0
        certificate[column] = ef @ np.linalg.solve(a_reference[block], ef) if free.any() else 0.0
    return metric, certificate


def population_diagnostics(
    train: np.ndarray, gamma: float, covariances: dict[str, np.ndarray]
) -> list[dict]:
    """Scores of every candidate against C* and Full under both position limits."""
    oracle = population_covariance(gamma)
    full = covariances[r.FULL]
    rho = hedging.ridge_scale(full)
    records = []
    for limit in (config.POSITION_LIMIT, config.SIM_TIGHT_LIMIT):
        h_star = hedging.hedge_positions(oracle, rho, limit)
        h_full = hedging.hedge_positions(full, rho, limit)
        # Full enters against the oracle only, for its mean population regret.
        for model in (*DIAGNOSTIC_MODELS, r.FULL):
            candidate = covariances[model]
            h = hedging.hedge_positions(candidate, rho, limit)
            population_regret = np.maximum(
                hedging.objective(oracle, h, rho) - hedging.objective(oracle, h_star, rho), 0.0
            )
            for reference, matrix, h_ref in (
                (ORACLE, oracle, h_star), (FULL_REFERENCE, full, h_full)
            ):
                if model == r.FULL and reference == FULL_REFERENCE:
                    continue
                scores = decision_scores(matrix, candidate, h_ref, h, rho, limit)
                metric_free, certificate_free = common_face_scores(
                    matrix, candidate, h_ref, h, rho, limit
                )
                for column, portfolio in enumerate(hedging.PORTFOLIOS):
                    record = {name: scores[name][column] for name in SCORES}
                    record.update(
                        limit=limit, reference=reference, model=model, portfolio=portfolio,
                        regret=max(float(scores["regret"][column]), 0.0),
                        population_regret=float(population_regret[column]),
                        metric_free=metric_free[column], certificate_free=certificate_free[column],
                        interior=bool(scores["interior"][column]),
                    )
                    records.append(record)
    return records


def window_covariances(models: r.FittedModels) -> dict[str, np.ndarray]:
    """Reconstruction-only covariances of the representations plus Full and Shrink."""
    covariances = r.fitted_covariances(models)
    return {name: covariances[name] for name in (*SIM_MODELS, r.FULL, r.SHRINK)}


def run_path(path: int, max_iter: int = config.MAX_ITER) -> tuple[list[dict], list[dict]]:
    """Risk records and population-diagnostic records of one common-draw path."""
    risk_records, diagnostic_records = [], []
    laws = diagnostic_laws()
    for scenario, shocks, step in yield_curve_path(path):
        pnl: dict[str, list[np.ndarray]] = {}
        squared: dict[str, list[np.ndarray]] = {}
        for cut in range(config.SIM_TRAIN, len(shocks), step):
            train, test = shocks[cut - config.SIM_TRAIN:cut], shocks[cut:cut + step]
            models = r.fit_models(train, max_iter=max_iter)
            covariances = window_covariances(models)
            rho = hedging.ridge_scale(covariances[r.FULL])
            for name in (*SIM_MODELS, r.FULL):
                positions = hedging.hedge_positions(covariances[name], rho)
                pnl.setdefault(name, []).append(hedging.linear_pnl(test, positions))
                if name != r.FULL:
                    error = test - models.reconstruct(test, name)
                    squared.setdefault(name, []).append(np.mean(error**2, axis=1))
            if scenario in laws:
                for record in population_diagnostics(train, laws[scenario], covariances):
                    diagnostic_records.append({"path": path, "scenario": scenario, **record})
        for name, parts in pnl.items():
            values = np.concatenate(parts)
            vol, es = hedging.volatility(values), hedging.expected_shortfall(values)
            rmse = np.sqrt(np.mean(np.concatenate(squared[name]))) if name in squared else np.nan
            for column, portfolio in enumerate(hedging.PORTFOLIOS):
                risk_records.append({
                    "path": path, "scenario": scenario, "model": name, "portfolio": portfolio,
                    "vol_bp": vol[column], "es_975_bp": es[column], "rmse_bp": rmse,
                })
    return risk_records, diagnostic_records


def paired_contrasts(risk: pd.DataFrame, pairs: tuple[tuple[str, str], ...]) -> pd.DataFrame:
    """Mean paired differences across paths with pointwise 95% Student-t intervals."""
    wide = risk.pivot(index=["scenario", "portfolio", "path"], columns="model",
                      values=["vol_bp", "es_975_bp"])
    records = []
    for model, benchmark in pairs:
        for metric in ("vol_bp", "es_975_bp"):
            difference = wide[metric][model] - wide[metric][benchmark]
            for (scenario, portfolio), group in difference.groupby(level=[0, 1], sort=False):
                count = len(group)
                mean = group.mean()
                margin = t.ppf(0.975, count - 1) * group.std(ddof=1) / np.sqrt(count)
                records.append({
                    "scenario": scenario, "portfolio": portfolio, "model": model,
                    "benchmark": benchmark, "metric": metric, "mean_difference": mean,
                    "ci_low": mean - margin, "ci_high": mean + margin,
                    "paths": count, "paths_lower": int((group < 0).sum()),
                })
    return pd.DataFrame(records)


def _spearman(x: pd.Series, y: pd.Series) -> float:
    valid = x.notna() & y.notna()
    if valid.sum() < 3 or x[valid].nunique() < 2 or y[valid].nunique() < 2:
        return np.nan
    return float(spearmanr(x[valid], y[valid]).statistic)


def group_correlations(diagnostics: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of every score with population regret across paths.

    One row per (scenario, limit, reference, model, portfolio) group, with the
    mean population regret, the share of interior pairs and the median
    tightness regret / certificate.
    """
    keys = ["scenario", "limit", "reference", "model", "portfolio"]
    records = []
    for key, group in diagnostics.groupby(keys, sort=False):
        record = dict(zip(keys, key))
        for name in (*SCORES, "metric_free", "certificate_free"):
            record[f"rho_{name}"] = _spearman(group[name], group["population_regret"])
        positive = group["certificate"] > 1e-12
        record.update(
            paths=len(group),
            mean_population_regret=group["population_regret"].mean(),
            median_tightness=(group["regret"][positive] / group["certificate"][positive]).median(),
            share_interior=group["interior"].mean(),
        )
        records.append(record)
    return pd.DataFrame(records)


def median_correlations(groups: pd.DataFrame) -> pd.DataFrame:
    """Table 8: medians over the 21 model-portfolio groups of every law and reference."""
    keys = ["scenario", "limit", "reference"]
    columns = [c for c in groups.columns if c.startswith("rho_")] + ["median_tightness"]
    candidates = groups[groups.model.isin(DIAGNOSTIC_MODELS)]
    medians = candidates.groupby(keys, sort=False)[columns].median().reset_index()
    medians["groups"] = candidates.groupby(keys, sort=False).size().to_numpy()
    return medians
