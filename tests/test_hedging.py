"""Tests of the hedge problem, repricing and risk measures."""

import numpy as np
import pytest
from scipy.optimize import minimize

from src import config, hedging


def test_targets_have_seven_year_duration_and_unit_value() -> None:
    weights = hedging.target_weights()
    np.testing.assert_allclose(weights.sum(axis=0), 1.0)
    np.testing.assert_allclose(hedging.MATURITY @ weights, 7.0)
    assert (hedging.target_sensitivity() <= 0).all()


def test_box_qp_matches_numerical_optimizer_with_binding_limits() -> None:
    rng = np.random.default_rng(1)
    for _ in range(50):
        root = rng.standard_normal((3, 5))
        quadratic = root @ root.T + 0.1 * np.eye(3)
        linear = rng.standard_normal(3) * 8
        exact = hedging.box_qp(quadratic, linear, 1.0)[:, 0]
        numeric = minimize(
            lambda h: h @ quadratic @ h + 2 * linear @ h,
            np.zeros(3),
            method="L-BFGS-B",
            bounds=[(-1, 1)] * 3,
            options={"ftol": 1e-15, "gtol": 1e-12},
        ).x
        np.testing.assert_allclose(exact, numeric, atol=1e-5)
        assert np.abs(exact).max() <= 1.0 + 1e-12


def test_exact_repricing_sign_and_convexity() -> None:
    up = np.full((1, 10), 100.0)
    returns = hedging.shock_returns(up)[0]
    assert (returns < 0).all()
    assert (returns > -hedging.MATURITY * 100).all()
    np.testing.assert_allclose(returns[0], 1e4 * np.expm1(-0.01))


def test_expected_shortfall_uses_fractional_boundary_weight() -> None:
    pnl = -np.arange(1.0, 101.0)
    # 2.5 observations: 100, 99 and half of 98.
    assert hedging.expected_shortfall(pnl) == pytest.approx((100 + 99 + 0.5 * 98) / 2.5)
    assert hedging.expected_shortfall(np.array([-3.0])) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        hedging.expected_shortfall(np.array([]))


def test_full_hedge_reduces_variance(synthetic_shocks: np.ndarray) -> None:
    covariance = np.cov(synthetic_shocks, rowvar=False)
    rho = hedging.ridge_scale(covariance)
    positions = hedging.hedge_positions(covariance, rho)
    unhedged = hedging.objective(covariance, np.zeros_like(positions), rho)
    assert (hedging.objective(covariance, positions, rho) < 0.1 * unhedged).all()
    assert np.abs(positions).max() <= config.POSITION_LIMIT
    # Offsetting a long target requires a net short duration hedge.
    assert (hedging.MATURITY[hedging.HEDGE_INDEX] @ positions < 0).all()
