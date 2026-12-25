"""Instrument dimension reduction (Section 7.2)."""

import numpy as np
import pytest

from data.generate_synthetic import instrument_normals, instrument_population
from src import config, instruments


def test_threshold_matches_the_values_of_the_paper() -> None:
    assert 100 * instruments.compression_threshold(252, 8, 3) == pytest.approx(2.07, abs=0.005)
    assert 100 * instruments.compression_threshold(756, 8, 3) == pytest.approx(0.67, abs=0.005)
    assert instruments.compression_threshold(756, 3, 2) == pytest.approx(1 / 751)


def test_analytic_difference_changes_sign_at_the_threshold() -> None:
    threshold = instruments.compression_threshold(252, 8)
    below = instruments.known_basis_difference(252, 8, omitted_var=0.99 * threshold)
    above = instruments.known_basis_difference(252, 8, omitted_var=1.01 * threshold)
    assert below < 0 < above


def test_known_basis_monte_carlo_agrees_with_equation_five() -> None:
    result = instruments.simulate_known_basis(64, 8, reps=2000)
    expected = instruments.known_basis_difference(64, 8)
    assert abs(result["difference"] - expected) < 4 * result["mc_standard_error"]


def test_population_has_the_stated_variances_and_omitted_variance() -> None:
    basis, evaluation, lam, beta = instrument_population(
        8, config.INSTR_WEAK_VAR, config.INSTR_B3, rotation_deg=30.0)
    assert basis.T @ basis == pytest.approx(np.eye(8), abs=1e-12)
    assert evaluation.T @ evaluation == pytest.approx(np.eye(8), abs=1e-12)
    assert lam[:3] == pytest.approx(1.0) and lam[3:] == pytest.approx(0.01)
    assert np.sum(lam[3:] * beta[3:] ** 2) == pytest.approx(config.INSTR_B3)


def test_samples_are_reproducible_and_serially_dependent_when_asked() -> None:
    first = next(instrument_normals(2000, 2, 4, rho=0.6))
    again = next(instrument_normals(2000, 2, 4, rho=0.6))
    assert np.array_equal(first, again)
    x = first[:, :, 0]
    autocorrelation = np.mean(x[:, 1:] * x[:, :-1]) / np.mean(x**2)
    assert autocorrelation == pytest.approx(0.6, abs=0.05)


def test_box_regression_respects_limits_and_optimality() -> None:
    rng = np.random.default_rng(1)
    factor = rng.standard_normal((20, 6, 6))
    quadratic = factor @ factor.transpose(0, 2, 1) + 0.1 * np.eye(6)
    linear = 3 * rng.standard_normal((20, 6))
    x = instruments.box_regression(quadratic, linear, 0.5)
    assert np.abs(x).max() <= 0.5 + 1e-10
    gradient = np.einsum("rij,rj->ri", quadratic, x) - linear
    free = np.abs(x) < 0.5 - 1e-8
    assert np.abs(gradient[free]).max(initial=0.0) < 1e-6
    assert np.all(gradient[~free] * np.sign(x[~free]) <= 1e-6)


def test_projection_on_all_directions_is_the_full_problem() -> None:
    rng = np.random.default_rng(2)
    factor = rng.standard_normal((3, 4, 9))
    covariance = factor @ factor.transpose(0, 2, 1) / 9
    cross = rng.standard_normal((3, 4))
    reduced, reduced_cross = instruments.project_instruments(covariance, cross, 4)
    assert reduced == pytest.approx(covariance)
    assert reduced_cross == pytest.approx(cross)


def test_compression_pays_only_at_the_shorter_history() -> None:
    short = instruments.simulate_cell(64, 8, reps=400)
    long = instruments.simulate_cell(756, 8, reps=400)
    assert short["difference"] < 0 < long["difference"]
