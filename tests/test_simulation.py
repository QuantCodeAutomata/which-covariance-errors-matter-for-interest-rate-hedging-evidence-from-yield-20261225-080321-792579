"""Controlled yield-curve laws and population diagnostics (Section 7.1)."""

import numpy as np
import pandas as pd
import pytest

from data.generate_synthetic import (
    STABLE, legendre_basis, nonlinear_name, population_covariance, rotation_angles,
    yield_curve_path,
)
from src import config, hedging, representations, simulation


def test_legendre_vectors_are_orthonormal() -> None:
    q = legendre_basis()
    assert q.shape == (10, 6)
    assert q.T @ q == pytest.approx(np.eye(6), abs=1e-12)


def test_analytic_covariance_matches_a_large_sample() -> None:
    q = legendre_basis()
    expected = (q[:, :3] * np.square(config.SIM_KAPPA)) @ q[:, :3].T + 0.25**2 * np.eye(10)
    assert population_covariance(0.0) == pytest.approx(expected)
    curved = (q[:, 3:] * np.square(config.SIM_NONLINEAR_SCALES)) @ q[:, 3:].T
    assert population_covariance(1.0) - population_covariance(0.0) == pytest.approx(curved)


def test_laws_share_draws_and_nonlinearity_only_adds_three_directions() -> None:
    laws = {name: shocks for name, shocks, _ in yield_curve_path(0)}
    added = laws[nonlinear_name(1.0)] - laws[nonlinear_name(0.0)]
    q = legendre_basis()
    assert added - added @ q[:, 3:] @ q[:, 3:].T == pytest.approx(0.0, abs=1e-9)
    again = {name: shocks for name, shocks, _ in yield_curve_path(0)}
    assert all(np.array_equal(laws[name], again[name]) for name in laws)
    assert rotation_angles()[0] == 0 and rotation_angles()[-1] == pytest.approx(np.pi / 3)


def test_population_diagnostics_are_exact_for_the_oracle_certificate() -> None:
    train = next(shocks for name, shocks, _ in yield_curve_path(1) if name == STABLE)
    train = train[: config.SIM_TRAIN]
    models = representations.fit_models(train, max_iter=30)
    records = pd.DataFrame(simulation.population_diagnostics(
        train, 0.0, simulation.window_covariances(models)))
    assert (records.population_regret >= 0).all()
    oracle = records[(records.reference == simulation.ORACLE) & records.interior]
    assert oracle.certificate.to_numpy() == pytest.approx(
        oracle.population_regret.to_numpy(), rel=1e-6, abs=1e-8)


def test_penalty_uses_the_training_covariance_not_the_oracle() -> None:
    cov = np.diag(np.arange(1.0, 11.0))
    assert hedging.ridge_scale(cov) == pytest.approx(config.RIDGE_MULTIPLIER * 5.5)


def test_paired_contrasts_report_difference_and_interval() -> None:
    rows = [{"scenario": "s", "portfolio": "p", "path": path, "model": model,
             "vol_bp": path + shift, "es_975_bp": 2 * path + shift}
            for path in range(5) for model, shift in (("A", 1.0), ("B", 0.0))]
    out = simulation.paired_contrasts(pd.DataFrame(rows), (("A", "B"),))
    assert out.mean_difference.tolist() == pytest.approx([1.0, 1.0])
    assert out.ci_low.tolist() == pytest.approx([1.0, 1.0])
    assert (out.paths_lower == 0).all()
