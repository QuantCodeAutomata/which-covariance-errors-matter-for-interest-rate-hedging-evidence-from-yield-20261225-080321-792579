"""Target exposures, the box-constrained hedge of equation (1), repricing and risk."""

from itertools import product

import numpy as np

from src import config

MATURITY = np.asarray(config.MATURITIES, dtype=float)
HEDGE_INDEX = [config.MATURITIES.index(t) for t in config.HEDGE_MATURITIES]
PORTFOLIOS = tuple(config.TARGETS)


def target_weights() -> np.ndarray:
    """Market-value weights a of the three targets, shape (d, portfolios)."""
    weights = np.zeros((len(config.MATURITIES), len(PORTFOLIOS)))
    for column, nodes in enumerate(config.TARGETS.values()):
        for years, weight in nodes.items():
            weights[config.MATURITIES.index(years), column] = weight
    return weights


def target_sensitivity() -> np.ndarray:
    """s = -tau * a for each target, shape (d, portfolios) (Section 3.1)."""
    return -MATURITY[:, None] * target_weights()


def hedge_matrix() -> np.ndarray:
    """H with columns -tau_j e_j for the traded maturities (Section 3.1)."""
    matrix = np.zeros((len(config.MATURITIES), len(HEDGE_INDEX)))
    for column, index in enumerate(HEDGE_INDEX):
        matrix[index, column] = -MATURITY[index]
    return matrix


def ridge_scale(train_cov: np.ndarray, multiplier: float = config.RIDGE_MULTIPLIER) -> float:
    """rho: multiplier times the mean diagonal entry of the raw training covariance."""
    return multiplier * float(np.trace(train_cov)) / train_cov.shape[0]


def penalty_matrix(rho: float) -> np.ndarray:
    """P = rho diag(tau_j^2) over the hedge instruments."""
    return rho * np.diag(MATURITY[HEDGE_INDEX] ** 2)


def box_qp(quadratic: np.ndarray, linear: np.ndarray, limit: float) -> np.ndarray:
    """Minimize h'Qh + 2 b'h over [-limit, limit]^m for every column b of ``linear``.

    Q must be positive definite. The global minimum is found exactly by
    enumerating the faces of the box (each coordinate free, at its lower or at
    its upper limit), which suits the small instrument dimension of the hedge.

    Returns an array of shape (m, number of columns).
    """
    m = quadratic.shape[0]
    linear = linear.reshape(m, -1)
    solution = np.linalg.solve(quadratic, -linear)
    for column in np.flatnonzero((np.abs(solution) > limit).any(axis=0)):
        b = linear[:, column]
        best, best_value = None, np.inf
        for state in product((-1.0, 0.0, 1.0), repeat=m):
            h = np.array(state) * limit
            free = np.array(state) == 0
            if free.any():
                rhs = -b[free] - quadratic[np.ix_(free, ~free)] @ h[~free]
                h[free] = np.linalg.solve(quadratic[np.ix_(free, free)], rhs)
            if np.abs(h).max() <= limit + 1e-12:
                value = h @ quadratic @ h + 2 * b @ h
                if value < best_value:
                    best, best_value = h, value
        solution[:, column] = best
    return solution


def hedge_positions(
    covariance: np.ndarray, rho: float, limit: float = config.POSITION_LIMIT
) -> np.ndarray:
    """h_{C0} of equation (1) for all targets, shape (instruments, portfolios)."""
    H = hedge_matrix()
    quadratic = H.T @ covariance @ H + penalty_matrix(rho)
    return box_qp(quadratic, H.T @ covariance @ target_sensitivity(), limit)


def exposures(positions: np.ndarray) -> np.ndarray:
    """v(h) = s + H h, shape (d, portfolios)."""
    return target_sensitivity() + hedge_matrix() @ positions


def objective(covariance: np.ndarray, positions: np.ndarray, rho: float) -> np.ndarray:
    """J_C(h) = v(h)' C v(h) + h' P h for each portfolio."""
    v = exposures(positions)
    penalty = np.einsum("ip,ij,jp->p", positions, penalty_matrix(rho), positions)
    return np.einsum("ip,ij,jp->p", v, covariance, v) + penalty


def shock_returns(shocks_bp: np.ndarray) -> np.ndarray:
    """R_j(x) = 1e4 {exp(-tau_j x_j / 1e4) - 1} in portfolio-value bp (Section 3.1)."""
    return config.BP * np.expm1(-shocks_bp * MATURITY / config.BP)


def exact_pnl(shocks_bp: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """pi = a'R(x) + h'R_J(x), shape (dates, portfolios)."""
    returns = shock_returns(shocks_bp)
    return returns @ target_weights() + returns[:, HEDGE_INDEX] @ positions


def linear_pnl(shocks_bp: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Linearized P&L v(h)'x, shape (dates, portfolios)."""
    return shocks_bp @ exposures(positions)


def expected_shortfall(pnl: np.ndarray, tail: float = config.ES_TAIL) -> np.ndarray:
    """Historical expected shortfall of the loss -pnl along axis 0.

    The worst ``tail`` share of the empirical mass is averaged; the boundary
    observation receives the fractional remainder of n * tail (Section 3.1).
    """
    losses = -np.sort(np.asarray(pnl, dtype=float), axis=0)
    if losses.shape[0] == 0:
        raise ValueError("Expected shortfall of an empty sample")
    mass = tail * losses.shape[0]
    whole = int(np.floor(mass))
    total = losses[:whole].sum(axis=0)
    if mass > whole:
        total = total + (mass - whole) * losses[whole]
    return total / mass


def volatility(pnl: np.ndarray) -> np.ndarray:
    """Sample standard deviation of P&L along axis 0."""
    return np.std(pnl, axis=0, ddof=1)


def duration_hedges() -> dict[str, np.ndarray]:
    """Unhedged, DV01 (five-year instrument) and key-rate-duration positions (Appendix C).

    The key-rate hedge splits each node's duration between neighbouring hedge
    maturities by linear interpolation; both follow the authors' ``backtest.py``.
    """
    weights = target_weights()
    keys = MATURITY[HEDGE_INDEX]
    dv01 = np.zeros((len(keys), len(PORTFOLIOS)))
    dv01[list(keys).index(5.0)] = -(MATURITY @ weights) / 5.0
    shares = np.stack([np.interp(MATURITY, keys, unit) for unit in np.eye(len(keys))])
    key_rate = -((shares * MATURITY) @ weights) / keys[:, None]
    return {"Unhedged": np.zeros_like(dv01), "DV01": dv01, "KRD": key_rate}
