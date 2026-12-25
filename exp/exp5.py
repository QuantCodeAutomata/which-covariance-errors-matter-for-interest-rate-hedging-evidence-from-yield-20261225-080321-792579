"""Controlled simulation experiments (Section 7.1, Figure 1, Table 8).

Usage: python -m exp.exp5 [--paths N] [--workers N]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from threadpoolctl import threadpool_limits

from data.generate_synthetic import ROTATING, STABLE, nonlinear_name
from src import config, hedging, simulation
from src import representations as r
from src.reporting import save_figure, save_table

PAIRS = ((r.AE_JOINT, r.PCA), (r.AE_JOINT, r.FULL), (r.AE, r.PCA), (r.AE, r.FULL),
         (r.RAE_JOINT, r.WPCA), (r.RAE, r.AE))
LAW_NAMES = {nonlinear_name(0.0): "Gaussian", nonlinear_name(1.0): "Nonlinear"}


def _single_thread() -> None:
    threadpool_limits(limits=1)


def run_paths(paths: int, workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Risk and diagnostic records of paths 0..paths-1."""
    risk, diagnostics = [], []
    with ProcessPoolExecutor(workers, initializer=_single_thread) as pool:
        for count, (rows, scores) in enumerate(pool.map(simulation.run_path, range(paths)), 1):
            risk.extend(rows)
            diagnostics.extend(scores)
            if count % 20 == 0 or count == paths:
                print(f"{count}/{paths} paths", flush=True)
    return pd.DataFrame(risk), pd.DataFrame(diagnostics)


def table_eight(medians: pd.DataFrame) -> pd.DataFrame:
    """Median correlations of the base configuration, rows as in Table 8."""
    base = medians[medians.limit == config.POSITION_LIMIT].copy()
    base["law"] = base.scenario.map(LAW_NAMES)
    columns = {"rho_F": "F", "rho_G": "G", "rho_distance": "D_h",
               "rho_metric": "Metric", "rho_certificate": "Certificate"}
    table = base[["law", "reference", "groups", *columns]].rename(columns=columns)
    return table.sort_values(["reference", "law"], ascending=[False, True])


def tight_limit_table(medians: pd.DataFrame) -> pd.DataFrame:
    """Oracle certificate tightness and reduced-metric correlations by position limit."""
    oracle = medians[medians.reference == simulation.ORACLE]
    table = oracle[["scenario", "limit", "median_tightness", "rho_metric", "rho_metric_free",
                    "rho_certificate"]].copy()
    table.insert(0, "law", table.pop("scenario").map(LAW_NAMES))
    return table


def figure_one(contrasts: pd.DataFrame) -> plt.Figure:
    """Ordinary joint-fit AE minus PCA or Full by nonlinearity strength (Figure 1)."""
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey="row")
    gammas = list(config.SIM_GAMMAS)
    names = [nonlinear_name(g) for g in gammas]
    joint = contrasts[(contrasts.model == r.AE_JOINT) & contrasts.scenario.isin(names)]
    for row, (metric, label) in enumerate((("vol_bp", "Volatility"), ("es_975_bp", "97.5% ES"))):
        for column, benchmark in enumerate((r.PCA, r.FULL)):
            axis = axes[row, column]
            for offset, portfolio in zip((-0.02, 0.0, 0.02), hedging.PORTFOLIOS):
                part = joint[(joint.metric == metric) & (joint.benchmark == benchmark)
                             & (joint.portfolio == portfolio)].set_index("scenario").loc[names]
                errors = [part.mean_difference - part.ci_low, part.ci_high - part.mean_difference]
                axis.errorbar([g + offset for g in gammas], part.mean_difference, yerr=errors,
                              marker="o", capsize=3, label=portfolio)
            axis.axhline(0, color="black", linewidth=0.8)
            axis.set_title(f"{label}: AE minus {benchmark}")
            axis.set_ylabel("Difference (portfolio-value bp)")
            if row == 1:
                axis.set_xlabel("Nonlinearity strength gamma")
    axes[0, 0].legend()
    figure.tight_layout()
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=config.SIM_PATHS)
    parser.add_argument("--workers", type=int, default=config.WORKERS)
    args = parser.parse_args()
    if args.paths < 3:
        parser.error("At least three paths are required")

    risk, diagnostics = run_paths(args.paths, args.workers)
    keys = ["scenario", "portfolio", "model"]
    means = risk.groupby(keys, sort=False)[["vol_bp", "es_975_bp", "rmse_bp"]].mean().reset_index()
    means["paths"] = args.paths
    save_table(means, "exp5_risk_means")
    contrasts = simulation.paired_contrasts(risk, PAIRS)
    save_table(contrasts, "exp5_contrasts")
    rmse = means[means.scenario.isin([STABLE, ROTATING]) & (means.portfolio == "Bullet")]
    save_table(rmse[["scenario", "model", "rmse_bp"]].dropna(), "exp5_curve_rmse")

    groups = simulation.group_correlations(diagnostics)
    save_table(groups, "exp5_group_diagnostics")
    medians = simulation.median_correlations(groups)
    save_table(table_eight(medians), "exp5_table8")
    save_table(tight_limit_table(medians), "exp5_position_limits")
    save_figure(figure_one(contrasts), "exp5_figure1")


if __name__ == "__main__":
    main()
