"""Projected errors, decision scores and the conditional split (Sections 6.2 and 6.3)."""

import numpy as np
import pandas as pd
import pytest

from src import config, diagnostics, hedging
from src import representations as r


def random_covariances(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A positive definite reference and a perturbed candidate."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((10, 40)) * np.linspace(2, 8, 10)[:, None]
    other = base + rng.standard_normal((10, 40))
    return base @ base.T / 40, other @ other.T / 40


@pytest.mark.parametrize("seed", range(5))
def test_certificate_bounds_regret_and_interior_response(seed):
    covariance, candidate = random_covariances(seed)
    rho = hedging.ridge_scale(covariance)
    h_full = hedging.hedge_positions(covariance, rho)
    h_model = hedging.hedge_positions(candidate, rho)
    scores = diagnostics.decision_scores(covariance, candidate, h_full, h_model, rho)
    assert (scores["regret"] >= -1e-9).all()
    assert (scores["certificate"] >= scores["regret"] - 1e-9).all()
    assert (scores["metric"] >= -1e-12).all()
    inside = scores["interior"]
    np.testing.assert_allclose(scores["certificate"][inside], scores["regret"][inside], rtol=1e-6)
    gap, bound = diagnostics.own_position_inequality(covariance, candidate, h_full, h_model, rho)
    assert (gap >= bound - 1e-8).all()
    assert (gap >= scores["regret"] - 1e-8).all()


def test_identical_covariances_give_zero_discrepancy():
    covariance, _ = random_covariances(1)
    rho = hedging.ridge_scale(covariance)
    h = hedging.hedge_positions(covariance, rho)
    scores = diagnostics.decision_scores(covariance, covariance, h, h, rho)
    for key in ("F", "G", "distance", "metric", "certificate", "regret"):
        np.testing.assert_allclose(scores[key], 0, atol=1e-12)


def test_weighting_table_counts_lower_errors():
    records = []
    for portfolio, shift in zip(hedging.PORTFOLIOS, (-1.0, 1.0, -2.0)):
        for model in r.FOUR:
            for position in (*diagnostics.COMMON_POSITIONS, "Own"):
                value = 5.0 + (shift if model == r.RAE else 0.0)
                records.append({"market": "US", "portfolio": portfolio, "model": model,
                                "position": position, "rmse_bp": value})
    table = diagnostics.weighting_table(pd.DataFrame(records))
    assert table.iloc[-1]["Unhedged"] == 2
    assert table.iloc[0]["Own"] == pytest.approx(-1.0)


def synthetic_panel(distance: float, g: float, delta: np.ndarray) -> pd.DataFrame:
    """Decision panel over 40 months with constant scores."""
    months = [f"m{t:02d}" for t in range(40)]
    return pd.DataFrame({
        "month": months, "market": "US", "portfolio": "Bullet", "G": g,
        "distance": distance, "delta_mse": delta, "interior": True,
    })


def test_conditional_split_frequencies_and_interval():
    plain = synthetic_panel(1.0, 2.0, np.zeros(40))
    weighted = synthetic_panel(2.0, 1.0, np.where(np.arange(40) % 4 != 3, 1.0, -1.0))
    closer = weighted.index % 2 == 1
    weighted.loc[closer, "distance"] = 0.5
    split = diagnostics.conditional_split(plain, weighted, block=4, draws=999)
    assert (split["lower_G"], split["farther"], split["closer"]) == (40, 20, 20)
    assert split["share_farther_pct"] == pytest.approx(100.0)
    assert split["share_closer_pct"] == pytest.approx(50.0)
    assert split["ci_low_pp"] <= split["difference_pp"] <= split["ci_high_pp"]


@pytest.mark.market_data
def test_market_decisions(market_slice, monkeypatch):
    monkeypatch.setattr(config, "EVAL_START", "2020-10-01")
    monkeypatch.setattr(config, "TRAIN_WINDOW", 378)
    from src.pipeline import build_history

    history = build_history("US", market_slice["US"], workers=2)
    summary = diagnostics.inequality_summary([history])
    assert (summary.holds == summary.decisions).all()
    assert (summary.holds_regret_bound == summary.decisions).all()
    panel = diagnostics.decision_panel(history, r.PCA)
    assert len(panel) == 3 * len(history.months)
    assert (panel.certificate >= panel.regret - 1e-8).all()
    projections = diagnostics.projection_table(history)
    unhedged = projections[projections.position == "Unhedged"]
    assert (unhedged.rmse_bp > 0).all()
