"""Rolling model selection: past-only validation, turnover and costs."""

import numpy as np
import pytest

from src import config, hedging, pipeline, selection
from src import representations as r

CANDIDATE_COUNT = len(selection.CANDIDATES)


def synthetic_scores(months: int = 20) -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.random((months, len(selection.RULES), CANDIDATE_COUNT, 3))


def synthetic_history(months: int = 16, days: int = 5) -> pipeline.MarketHistory:
    """History with random positions per candidate and independent shocks."""
    rng = np.random.default_rng(2)
    positions = rng.uniform(-1, 1, (months, len(pipeline.INPUTS), 3, 3))
    return pipeline.MarketHistory(
        market="US", months=np.array([f"m{i}" for i in range(months)]),
        month_index=np.repeat(np.arange(months), days),
        shocks=rng.standard_normal((months * days, 10)) * 5, errors=np.empty(0),
        rho=np.full(months, 0.01), covariances=np.empty(0), positions=positions,
        diagnostics=np.empty(0),
    )


def test_choice_of_a_month_ignores_current_and_future_scores():
    scores = synthetic_scores()
    base = selection.select(scores, "Regret", 6, window=12, start=12)
    altered = scores.copy()
    altered[15:] = np.random.default_rng(9).random(altered[15:].shape)
    changed = selection.select(altered, "Regret", 6, window=12, start=12)
    np.testing.assert_array_equal(base[:4], changed[:4])


def test_choice_minimises_the_mean_of_the_preceding_window():
    scores = synthetic_scores()
    choices = selection.select(scores, "F", 4, window=6, start=8)
    k = selection.RULES.index("F")
    expected = scores[2:8, k, :4].mean(axis=0).argmin(axis=0)
    np.testing.assert_array_equal(choices[0], expected)


def test_ties_follow_the_listed_order():
    scores = np.ones((14, len(selection.RULES), CANDIDATE_COUNT, 3))
    assert (selection.select(scores, "Regret", 6, window=12, start=12) == 0).all()


def test_reconstruction_rules_exclude_direct_estimators():
    with pytest.raises(ValueError):
        selection.select(synthetic_scores(), "Curve RMSE", 6, window=12, start=12)
    with pytest.raises(ValueError):
        selection.select(synthetic_scores(), "Regret", 4, window=12, start=6)


def test_turnover_starts_from_zero_and_cost_hits_the_first_day():
    history = synthetic_history()
    strategy = selection.fixed_strategy(history, r.FULL, start=12)
    positions = history.position(r.FULL)[12:]
    np.testing.assert_allclose(strategy.turnover[0], np.abs(positions[0]).sum(axis=0))
    _, month_of = selection.evaluation_days(history, 12)
    net = selection.net_pnl(strategy, month_of, config.TRANSACTION_COST_BP)
    charged = strategy.pnl - net
    first = np.flatnonzero(np.diff(month_of, prepend=-1))
    np.testing.assert_allclose(charged[first], config.TRANSACTION_COST_BP * strategy.turnover)
    assert np.count_nonzero(charged.sum(axis=1)) == len(first)


def test_strategy_applies_the_hedge_of_the_decision_month():
    history = synthetic_history()
    choices = np.tile(np.array([0, 1, 2]), (4, 1))
    strategy = selection.run_strategy(history, choices, start=12)
    rows, month_of = selection.evaluation_days(history, 12)
    name = selection.CANDIDATES[1]
    expected = hedging.exact_pnl(history.shocks[rows][month_of == 2], history.position(name)[14])
    np.testing.assert_allclose(strategy.pnl[month_of == 2][:, 1], expected[:, 1])


def test_hindsight_hedge_has_zero_regret_and_scores_are_nonnegative(synthetic_shocks):
    window = pipeline.estimate_window(synthetic_shocks, synthetic_shocks[:21])
    history = pipeline.MarketHistory(
        market="US", months=np.array(["a"]), month_index=np.zeros(21, dtype=int),
        shocks=synthetic_shocks[:21], errors=window["errors"], rho=np.array([window["rho"]]),
        covariances=window["covariances"][None], positions=window["positions"][None],
        diagnostics=np.empty(0),
    )
    scores = selection.month_scores(history, 0)
    regret = scores[selection.RULES.index("Regret")]
    assert (regret >= -1e-9).all()
    reconstruction = scores[selection.RULES.index("Curve RMSE")]
    assert np.isfinite(reconstruction[:4]).all() and np.isnan(reconstruction[4:]).all()
