"""Circular block-bootstrap inference for paired risk differences (Section 5.2).

A resample is represented by the multiplicity of every daily observation, so
volatility and 97.5% expected shortfall of all series are evaluated on common
draws without materializing resampled series.
"""

import numpy as np
from statsmodels.stats.multitest import multipletests

from src import config

METRICS = ("volatility", "ES")


def circular_block_indices(
    size: int, block: int, draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Indices of ``draws`` circular block resamples of ``size`` items, shape (draws, size)."""
    if size < 1 or block < 1:
        raise ValueError("Sample size and block length must be positive")
    starts = rng.integers(0, size, size=(draws, int(np.ceil(size / block))))
    indices = (starts[:, :, None] + np.arange(block)) % size
    return indices.reshape(draws, -1)[:, :size]


def multiplicities(indices: np.ndarray, size: int) -> np.ndarray:
    """How often each of ``size`` items occurs in every resample, shape (draws, size)."""
    draws = len(indices)
    offsets = indices + size * np.arange(draws)[:, None]
    return np.bincount(offsets.ravel(), minlength=draws * size).reshape(draws, size)


def weighted_risk(
    pnl: np.ndarray, weights: np.ndarray, tail: float = config.ES_TAIL
) -> np.ndarray:
    """Volatility and expected shortfall of every series under observation weights.

    Args:
        pnl: daily P&L, shape (n, series).
        weights: nonnegative integer multiplicities, shape (draws, n).
        tail: tail mass of the expected shortfall.

    Returns:
        Array of shape (draws, series, 2): volatility and expected shortfall.
    """
    weights = weights.astype(float)
    total = weights.sum(axis=1)
    mass = tail * total
    center = pnl.mean(axis=0)
    deviation = pnl - center
    first = weights @ deviation
    second = weights @ deviation**2
    variance = (second - first**2 / total[:, None]) / (total[:, None] - 1)
    result = np.empty((len(weights), pnl.shape[1], 2))
    result[..., 0] = np.sqrt(variance)
    for column in range(pnl.shape[1]):
        order = np.argsort(pnl[:, column], kind="stable")
        length = min(len(order), int(6 * mass.max()) + 50)
        while True:
            cumulative = np.cumsum(weights[:, order[:length]], axis=1)
            if (cumulative[:, -1] >= mass).all():
                break
            if length == len(order):
                raise ValueError("Tail mass exceeds the sample")
            length = min(len(order), 2 * length)
        used = np.diff(np.minimum(cumulative, mass[:, None]), axis=1, prepend=0.0)
        result[:, column, 1] = -(used @ pnl[order[:length], column]) / mass
    return result


def point_risk(pnl: np.ndarray) -> np.ndarray:
    """Sample volatility and expected shortfall, shape (series, 2)."""
    return weighted_risk(pnl, np.ones((1, len(pnl))))[0]


def bootstrap_risk(
    pnl: np.ndarray,
    rng: np.random.Generator,
    draws: int = config.BOOTSTRAP_DRAWS,
    block: int = config.BOOTSTRAP_BLOCK,
    chunk: int = 1000,
) -> np.ndarray:
    """Risk of every series on common circular block resamples, (draws, series, 2)."""
    parts = []
    for start in range(0, draws, chunk):
        count = min(chunk, draws - start)
        indices = circular_block_indices(len(pnl), block, count, rng)
        parts.append(weighted_risk(pnl, multiplicities(indices, len(pnl))))
    return np.concatenate(parts)


def centered_pvalues(draws: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Two-sided centred bootstrap p-values (1 + #{|d* - d| >= |d|}) / (B + 1)."""
    exceed = (np.abs(draws - point) >= np.abs(point)).sum(axis=0)
    return (1 + exceed) / (1 + len(draws))


def holm_adjust(pvalues: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values over the whole family (statsmodels multipletests)."""
    values = np.asarray(pvalues, dtype=float)
    return multipletests(values.ravel(), method="holm")[1].reshape(values.shape)
