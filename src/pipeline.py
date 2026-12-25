"""Monthly rolling estimation shared by the historical experiments (Section 5).

At the opening of the first eligible interval of each month the last
``TRAIN_WINDOW`` changes ending by that opening are used to fit all
representations and to solve the hedge problem; the positions are held over the
month's intervals.
"""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data.data_loader import load_changes, tenor_columns
from src import config, hedging
from src import representations as r

# Every covariance input for which a hedge is solved.
INPUTS = (
    r.FULL,
    r.SHRINK,
    *r.REPRESENTATIONS,
    *(f"{name} {kind}" for name in r.REPRESENTATIONS for kind in ("res", "diag")),
)
DIAGNOSTICS = ("grad_B", "grad_b", "K", "res_abs", "res_rel", "iterations", "success", "function_stop")


@dataclass
class MarketHistory:
    """Monthly decisions and daily evaluation records of one market.

    Attributes:
        market: market code.
        months: decision months "YYYY-MM", length T.
        month_index: decision index of every evaluation interval, length n.
        shocks: evaluation shocks in yield bp, (n, 10).
        errors: reconstruction errors per representation, (n, 6, 10).
        rho: penalty scale per decision, (T,).
        covariances: candidate covariance per input, (T, inputs, 10, 10).
        positions: hedge per input, (T, inputs, instruments, portfolios).
        diagnostics: training diagnostics, (T, representations, len(DIAGNOSTICS)).
    """

    market: str
    months: np.ndarray
    month_index: np.ndarray
    shocks: np.ndarray
    errors: np.ndarray
    rho: np.ndarray
    covariances: np.ndarray
    positions: np.ndarray
    diagnostics: np.ndarray

    def position(self, name: str) -> np.ndarray:
        """Hedge of one covariance input, (T, instruments, portfolios)."""
        return self.positions[:, INPUTS.index(name)]

    def covariance(self, name: str) -> np.ndarray:
        """Candidate covariance of one input, (T, 10, 10)."""
        return self.covariances[:, INPUTS.index(name)]

    def error(self, name: str) -> np.ndarray:
        """Reconstruction errors of one representation on evaluation intervals, (n, 10)."""
        return self.errors[:, r.REPRESENTATIONS.index(name)]

    def diagnostic(self, key: str, name: str) -> np.ndarray:
        """Training diagnostic of one representation per decision, (T,)."""
        return self.diagnostics[:, r.REPRESENTATIONS.index(name), DIAGNOSTICS.index(key)]

    def daily_pnl(self, positions: np.ndarray, linear: bool = False) -> np.ndarray:
        """P&L of monthly positions (T, m, p) on every evaluation interval, (n, p)."""
        valuation = hedging.linear_pnl if linear else hedging.exact_pnl
        pnl = np.empty((len(self.shocks), positions.shape[2]))
        for t in range(len(self.months)):
            rows = self.month_index == t
            pnl[rows] = valuation(self.shocks[rows], positions[t])
        return pnl


def monthly_windows(changes: pd.DataFrame) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(month, training row indices, evaluation row indices) for every decision month.

    Evaluation intervals open on or after ``EVAL_START``; the training rows are
    the last ``TRAIN_WINDOW`` changes ending by the opening of the month's first one.
    """
    eligible = changes.previous_date >= config.EVAL_START
    month_of = changes.previous_date.dt.to_period("M")
    ends = changes.date.to_numpy()
    windows = []
    for month, block in changes[eligible].groupby(month_of[eligible]):
        opening = block.previous_date.iloc[0].to_datetime64()
        cut = int(ends.searchsorted(opening, side="right"))
        if cut < config.TRAIN_WINDOW:
            raise ValueError(f"{month}: fewer than {config.TRAIN_WINDOW} training changes")
        windows.append((str(month), np.arange(cut - config.TRAIN_WINDOW, cut), block.index.to_numpy()))
    return windows


def estimate_window(train: np.ndarray, evaluation: np.ndarray) -> dict[str, np.ndarray]:
    """All representations, candidate covariances, hedges and diagnostics of one window."""
    models = r.fit_models(train)
    full = r.sample_covariance(train)
    rho = hedging.ridge_scale(full)
    covariances = {r.FULL: full, r.SHRINK: r.shrinkage_covariance(train)}
    errors = np.empty((len(evaluation), len(r.REPRESENTATIONS), train.shape[1]))
    diagnostics = np.full((len(r.REPRESENTATIONS), len(DIAGNOSTICS)), np.nan)
    z = (train - models.center) / models.scale
    for index, name in enumerate(r.REPRESENTATIONS):
        errors[:, index] = evaluation - models.reconstruct(evaluation, name)
        fitted = models.reconstruct(train, name)
        parts = r.candidate_covariances(train, fitted)
        covariances[name] = parts["rec"]
        covariances[f"{name} res"] = parts["res"]
        covariances[f"{name} diag"] = parts["diag"]
        values = {
            "K": np.linalg.norm(parts["K"]),
            "res_abs": np.linalg.norm(parts["res"] - full),
            "res_rel": np.linalg.norm(parts["res"] - full) / np.linalg.norm(full),
        }
        if name not in (r.PCA, r.WPCA):
            weighted = name in (r.RAE, r.RAE_JOINT)
            fit = models.networks[r.RAE if weighted else r.AE]
            z_hat = (fitted - models.center) / models.scale
            values["grad_B"], values["grad_b"] = r.output_gradient_norms(
                fit.hidden(z), z, z_hat, r.exposure_weight() if weighted else None
            )
            values |= {
                "iterations": fit.iterations,
                "success": fit.success,
                "function_stop": fit.stopped_on_function,
            }
        for key, value in values.items():
            diagnostics[index, DIAGNOSTICS.index(key)] = value
    return {
        "rho": np.array(rho),
        "errors": errors,
        "diagnostics": diagnostics,
        "covariances": np.stack([covariances[name] for name in INPUTS]),
        "positions": np.stack([hedging.hedge_positions(covariances[name], rho) for name in INPUTS]),
    }


def _single_threaded_window(task: tuple[np.ndarray, np.ndarray]) -> dict[str, np.ndarray]:
    with threadpool_limits(limits=1):
        return estimate_window(*task)


def _cache_path(market: str, changes: pd.DataFrame) -> Path:
    """Cache file outside the repository, keyed by the data and all source parameters."""
    digest = hashlib.sha256(pd.util.hash_pandas_object(changes).values.tobytes())
    source = Path(__file__).parent
    for module in ("config.py", "hedging.py", "representations.py", "pipeline.py"):
        digest.update((source / module).read_bytes())
    digest.update(json.dumps(INPUTS).encode())
    return Path(config.DATA_CACHE_DIR) / f"history_{market}_{digest.hexdigest()[:16]}.npz"


def build_history(
    market: str, changes: pd.DataFrame, workers: int = config.WORKERS
) -> MarketHistory:
    """Run the monthly estimation of one market on a change table."""
    windows = monthly_windows(changes)
    shocks = changes[tenor_columns()].to_numpy()
    tasks = [(shocks[train], shocks[test]) for _, train, test in windows]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_single_threaded_window, tasks))
    return MarketHistory(
        market=market,
        months=np.array([month for month, _, _ in windows]),
        month_index=np.concatenate([np.full(len(test), t) for t, (_, _, test) in enumerate(windows)]),
        shocks=np.concatenate([shocks[test] for _, _, test in windows]),
        errors=np.concatenate([result["errors"] for result in results]),
        rho=np.array([result["rho"] for result in results]),
        covariances=np.stack([result["covariances"] for result in results]),
        positions=np.stack([result["positions"] for result in results]),
        diagnostics=np.stack([result["diagnostics"] for result in results]),
    )


def load_history(market: str, use_cache: bool = True) -> MarketHistory:
    """Monthly estimation results of one market, cached outside the repository."""
    changes = load_changes(market)
    path = _cache_path(market, changes)
    if use_cache and path.exists():
        with np.load(path, allow_pickle=False) as stored:
            return MarketHistory(market=market, **{key: stored[key] for key in stored.files})
    history = build_history(market, changes)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: value for key, value in vars(history).items() if key != "market"}
    np.savez(path, **arrays)
    return history


def perturbed_history(market: str) -> MarketHistory:
    """Estimation of one market after a relative input perturbation of rounding size."""
    changes = load_changes(market)
    noise = np.random.default_rng(config.PERTURBATION_SEED).standard_normal(
        (len(changes), len(config.MATURITIES))
    )
    changes[tenor_columns()] *= 1 + config.PERTURBATION_SCALE * noise
    return build_history(market, changes)
