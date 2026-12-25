"""Instrument dimension reduction (Section 7.2, equation 5, Table 9).

Target Y = X' beta + eta with Gaussian principal coordinates. The reduced hedge
keeps the three leading sample directions, leaves the target unchanged and
solves the box problem in the original instrument coordinates. The design
follows the authors' ``inference_and_monte_carlo/instrument_design_grid.py``.
"""

import numpy as np
from scipy.optimize import lsq_linear

from data.generate_synthetic import instrument_normals, instrument_population
from src import config


def compression_threshold(n: int, m: int, k: int = config.INSTR_K) -> float:
    """Largest B_k / sigma^2 for which compression lowers variance (equation 5)."""
    assert n > m + 2 and m > k
    return (m - k) / (n - m - 2)


def known_basis_difference(
    n: int, m: int, k: int = config.INSTR_K, omitted_var: float = config.INSTR_B3,
    sigma2: float = config.INSTR_SIGMA2,
) -> float:
    """Expected reduced-minus-full residual variance with a known basis."""
    assert n > m + 2
    reduced = (sigma2 + omitted_var) * (n - 2) / (n - k - 2)
    return (reduced - sigma2 * (n - 2) / (n - m - 2)) / sigma2


def box_regression(quadratic: np.ndarray, linear: np.ndarray, limit: float) -> np.ndarray:
    """Minimize x'Ax - 2b'x over |x_j| <= limit for a stack of problems.

    ``quadratic`` is (reps, m, m), ``linear`` (reps, m). Interior solutions are
    the linear solves; the others use bounded-variable least squares.
    """
    x = np.linalg.solve(quadratic, linear[..., None])[..., 0]
    for i in np.flatnonzero(np.abs(x).max(axis=1) > limit):
        root = np.linalg.cholesky(quadratic[i]).T
        solution = lsq_linear(root, np.linalg.solve(root.T, linear[i]),
                              bounds=(-limit, limit), method="bvls", tol=1e-12,
                              max_iter=100 * len(linear[i]))
        if not solution.success:
            raise ArithmeticError(f"box regression failed: {solution.message}")
        x[i] = solution.x
    return x


def project_instruments(
    covariance: np.ndarray, cross: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Covariance and cross-moment of the instruments projected on k sample directions."""
    values, vectors = np.linalg.eigh(covariance)
    leading = vectors[:, :, -k:]
    reduced = (leading * values[:, None, -k:]) @ leading.transpose(0, 2, 1)
    reduced_cross = (leading @ (leading.transpose(0, 2, 1) @ cross[..., None]))[..., 0]
    return reduced, reduced_cross


def simulate_cell(
    n: int, m: int, *, ridge: float = config.INSTR_RIDGE, limit: float = config.INSTR_LIMIT,
    rho: float = 0.0, rotation_deg: float = 0.0, weak_var: float = config.INSTR_WEAK_VAR,
    omitted_var: float = config.INSTR_B3, reps: int = config.INSTR_REPS,
) -> dict[str, float]:
    """Reduced-minus-Full population variance over paired samples of one setting."""
    k = config.INSTR_K
    basis, evaluation, lam, beta = instrument_population(m, weak_var, omitted_var, rotation_deg)
    gaps, full_binds, reduced_binds = [], [], []
    for z in instrument_normals(n, m, reps, rho):
        factors = z[:, :, :m] * np.sqrt(lam)
        target = factors @ beta + np.sqrt(config.INSTR_SIGMA2) * z[:, :, m]
        returns = factors @ basis.T
        if rotation_deg:
            returns[:, n // 2:] = factors[:, n // 2:] @ evaluation.T
        returns -= returns.mean(axis=1, keepdims=True)
        target -= target.mean(axis=1, keepdims=True)
        transposed = returns.transpose(0, 2, 1)
        covariance = transposed @ returns / (n - 1)
        cross = (transposed @ target[..., None])[..., 0] / (n - 1)
        penalty = ridge * np.eye(m)
        reduced_cov, reduced_cross = project_instruments(covariance, cross, k)
        full = box_regression(covariance + penalty, cross, limit)
        reduced = box_regression(reduced_cov + penalty, reduced_cross, limit)
        excess_full = ((full @ evaluation - beta) ** 2 * lam).sum(axis=1)
        excess_reduced = ((reduced @ evaluation - beta) ** 2 * lam).sum(axis=1)
        gaps.append((excess_reduced - excess_full) / config.INSTR_SIGMA2)
        full_binds.append((np.abs(full) >= limit - config.BOUND_TOL).any(axis=1))
        reduced_binds.append((np.abs(reduced) >= limit - config.BOUND_TOL).any(axis=1))
    gap = np.concatenate(gaps)
    return {
        "difference": float(gap.mean()),
        "mc_standard_error": float(gap.std(ddof=1) / np.sqrt(len(gap))),
        "share_reduced_lower": float((gap < 0).mean()),
        "share_full_binding": float(np.concatenate(full_binds).mean()),
        "share_reduced_binding": float(np.concatenate(reduced_binds).mean()),
        "paired_samples": len(gap),
    }


def simulate_known_basis(n: int, m: int, reps: int = config.INSTR_REPS) -> dict[str, float]:
    """Monte Carlo check of equation 5: unrestricted slopes on the first k coordinates."""
    k = config.INSTR_K
    _, _, lam, beta = instrument_population(m, config.INSTR_WEAK_VAR, config.INSTR_B3)
    gaps = []
    for z in instrument_normals(n, m, reps):
        factors = z[:, :, :m] * np.sqrt(lam)
        target = factors @ beta + np.sqrt(config.INSTR_SIGMA2) * z[:, :, m]
        factors -= factors.mean(axis=1, keepdims=True)
        target -= target.mean(axis=1, keepdims=True)
        excess = {}
        for count in (k, m):
            kept = factors[:, :, :count]
            transposed = kept.transpose(0, 2, 1)
            slopes = np.linalg.solve(transposed @ kept, transposed @ target[..., None])[..., 0]
            omitted = (lam[count:] * beta[count:] ** 2).sum()
            excess[count] = (lam[:count] * (slopes - beta[:count]) ** 2).sum(axis=1) + omitted
        gaps.append((excess[k] - excess[m]) / config.INSTR_SIGMA2)
    gap = np.concatenate(gaps)
    return {"difference": float(gap.mean()),
            "mc_standard_error": float(gap.std(ddof=1) / np.sqrt(len(gap)))}
