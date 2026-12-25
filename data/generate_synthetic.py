"""Synthetic data of the controlled experiments (Sections 3.3, 7.1 and 7.2).

The draw order of the yield-curve laws follows the authors'
``model_sensitivity/regime_sim.py`` so that common draws are shared by all laws
of one path.
"""

from collections.abc import Iterator

import numpy as np
from scipy.fft import dct
from scipy.signal import lfilter

from src import config

STABLE = "Stable Gaussian"
ROTATING = "Rotating Gaussian"
HEAVY = "Stable Student-t"
ROLLING_LAWS = (STABLE, ROTATING, HEAVY)


def nonlinear_name(gamma: float) -> str:
    """Scenario label of the static nonlinear law with strength ``gamma``."""
    return f"Nonlinear gamma={gamma:g}"


def legendre_basis(count: int = 6, nodes: int = len(config.MATURITIES)) -> np.ndarray:
    """q_1..q_count: orthonormalized discrete Legendre polynomials, shape (nodes, count)."""
    grid = np.linspace(-1, 1, nodes)
    q, r = np.linalg.qr(np.polynomial.legendre.legvander(grid, count - 1))
    return q * np.sign(np.diag(r))


def scaled_loadings() -> tuple[np.ndarray, np.ndarray]:
    """(kappa_j q_j for j = 1..3, scaled q_4..q_6 of the nonlinear term)."""
    q = legendre_basis()
    return q[:, :3] * config.SIM_KAPPA, q[:, 3:] * config.SIM_NONLINEAR_SCALES


def rotated_loadings(angle: float) -> np.ndarray:
    """kappa_j (cos(angle) q_j + sin(angle) q_{j+3}), shape (nodes, 3)."""
    q = legendre_basis()
    return (np.cos(angle) * q[:, :3] + np.sin(angle) * q[:, 3:]) * config.SIM_KAPPA


def rotation_angles() -> np.ndarray:
    """theta_b = (b - 1) pi / 15 of the six test blocks (Section 7.1)."""
    return np.arange(config.SIM_ROTATING_BLOCKS) * np.pi / 15


def _quadratic_factors(factors: np.ndarray) -> np.ndarray:
    f1, f2, f3 = factors.T
    return np.column_stack(((f1 * f1 - 1) / np.sqrt(2), f1 * f2, (f3 * f3 - 1) / np.sqrt(2)))


def yield_curve_path(path: int) -> Iterator[tuple[str, np.ndarray, int]]:
    """All laws of one path as (scenario, shocks in yield bp, test block length).

    The first ``SIM_TRAIN`` rows of every series form the initial training window.
    The path uses ``SeedSequence(SIM_SEED, path)``.
    """
    rng = np.random.default_rng(np.random.SeedSequence([config.SIM_SEED, path]))
    n_static = config.SIM_TRAIN + config.SIM_TEST
    factors = rng.standard_normal((n_static, 3))
    noise = rng.standard_normal((n_static, len(config.MATURITIES))) * config.SIM_NOISE
    scaling = np.sqrt((config.SIM_T_DF - 2) / rng.chisquare(config.SIM_T_DF, size=(n_static, 1)))
    primary, curved = scaled_loadings()
    gaussian = factors @ primary.T + noise
    heavy = (factors * scaling) @ primary.T + noise

    n_rolling = config.SIM_TRAIN + config.SIM_ROTATING_BLOCKS * config.SIM_BLOCK
    rotating = gaussian[:n_rolling].copy()
    for block, angle in enumerate(rotation_angles()):
        start = config.SIM_TRAIN + block * config.SIM_BLOCK
        rows = slice(start, start + config.SIM_BLOCK)
        rotating[rows] = factors[rows] @ rotated_loadings(angle).T + noise[rows]

    for name, shocks in ((STABLE, gaussian), (ROTATING, rotating), (HEAVY, heavy)):
        yield name, shocks[:n_rolling], config.SIM_BLOCK
    nonlinear = _quadratic_factors(factors) @ curved.T
    for gamma in config.SIM_GAMMAS:
        yield nonlinear_name(gamma), gaussian + gamma * nonlinear, config.SIM_TEST


def population_covariance(gamma: float) -> np.ndarray:
    """Analytic C* of the static law with nonlinearity ``gamma``.

    The quadratic terms (f1^2 - 1)/sqrt(2), f1 f2 and (f3^2 - 1)/sqrt(2) have
    zero mean, unit variance and are uncorrelated with each other and with the
    linear factors.
    """
    primary, curved = scaled_loadings()
    return (
        primary @ primary.T
        + gamma**2 * curved @ curved.T
        + config.SIM_NOISE**2 * np.eye(len(config.MATURITIES))
    )


def instrument_normals(n: int, m: int, reps: int, rho: float = 0.0,
                       chunk: int = 200) -> Iterator[np.ndarray]:
    """Standard normals of the instrument design, chunks of shape (chunk, n, m + 1).

    The first m columns drive the principal coordinates, the last the target
    error. ``rho`` gives every column stationary AR(1) dependence. The stream
    of a given (n, m) is shared by all settings.
    """
    rng = np.random.default_rng([config.INSTR_SEED, n, m])
    for offset in range(0, reps, chunk):
        z = rng.standard_normal((min(chunk, reps - offset), n, m + 1))
        if rho:
            z[:, 1:] *= np.sqrt(1 - rho**2)
            z = lfilter([1.0], [1.0, -rho], z, axis=1)
        yield z


def instrument_population(
    m: int, weak_var: float, omitted_var: float, rotation_deg: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Training basis U, evaluation basis V, variances lambda and coefficients beta.

    U is the orthonormal DCT basis. V rotates each leading direction j towards
    direction j + k by ``rotation_deg``. The omitted variance is spread equally
    over the weak coordinates.
    """
    k = config.INSTR_K
    basis = dct(np.eye(m), axis=0, norm="ortho").T
    rotation = np.eye(m)
    angle = np.deg2rad(rotation_deg)
    for j in range(min(k, m - k)):
        pair = np.ix_([j, j + k], [j, j + k])
        rotation[pair] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    lam = np.r_[np.full(k, config.INSTR_LEADING_VAR), np.full(m - k, weak_var)]
    beta = np.r_[
        np.full(k, config.INSTR_LEADING_BETA_NORM / np.sqrt(k)),
        np.full(m - k, np.sqrt(omitted_var / weak_var / (m - k))),
    ]
    return basis, basis @ rotation, lam, beta
