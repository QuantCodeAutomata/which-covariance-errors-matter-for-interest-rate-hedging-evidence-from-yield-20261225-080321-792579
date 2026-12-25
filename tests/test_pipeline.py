"""Monthly windows, absence of look-ahead and the pipeline on market data."""

import numpy as np
import pandas as pd
import pytest

from data.data_loader import tenor_columns
from src import config, hedging, pipeline
from src import representations as r


def synthetic_changes(days: int = 900, start: str = "1990-01-01") -> pd.DataFrame:
    """Business-day change table with ten nodes of independent noise."""
    dates = pd.bdate_range(start, periods=days + 1)
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(rng.standard_normal((days, 10)), columns=tenor_columns())
    frame.insert(0, "date", dates[1:])
    frame.insert(0, "previous_date", dates[:-1])
    return frame


def test_training_rows_end_at_the_first_opening_of_each_month(monkeypatch):
    monkeypatch.setattr(config, "EVAL_START", "1993-06-01")
    changes = synthetic_changes()
    windows = pipeline.monthly_windows(changes)
    assert windows
    for month, train, test in windows:
        assert len(train) == config.TRAIN_WINDOW
        opening = changes.previous_date.iloc[test[0]]
        assert changes.date.iloc[train].max() <= opening
        assert train.max() < test.min()
        assert str(opening.to_period("M")) == month


def test_too_short_history_is_rejected(monkeypatch):
    monkeypatch.setattr(config, "EVAL_START", "1990-03-01")
    with pytest.raises(ValueError):
        pipeline.monthly_windows(synthetic_changes(days=100))


def test_window_estimation_is_independent_of_evaluation_shocks(synthetic_shocks):
    first = pipeline.estimate_window(synthetic_shocks, synthetic_shocks[:5])
    second = pipeline.estimate_window(synthetic_shocks, 3 * synthetic_shocks[5:10])
    np.testing.assert_array_equal(first["positions"], second["positions"])
    full = first["positions"][pipeline.INPUTS.index(r.FULL)]
    for name in (r.PCA, r.WPCA, r.AE, r.RAE):
        recovered = first["positions"][pipeline.INPUTS.index(f"{name} res")]
        np.testing.assert_allclose(recovered, full, atol=1e-8)
    assert np.abs(first["positions"]).max() <= config.POSITION_LIMIT + 1e-12


def test_daily_pnl_applies_the_position_of_the_decision_month():
    shocks = np.ones((4, 10))
    positions = np.stack([np.zeros((3, 3)), np.ones((3, 3))])
    history = pipeline.MarketHistory(
        market="US", months=np.array(["a", "b"]), month_index=np.array([0, 0, 1, 1]),
        shocks=shocks, errors=np.empty(0), rho=np.zeros(2), covariances=np.empty(0),
        positions=positions[:, None], diagnostics=np.empty(0),
    )
    pnl = history.daily_pnl(positions)
    np.testing.assert_allclose(pnl[:2], hedging.exact_pnl(shocks[:2], positions[0]))
    np.testing.assert_allclose(pnl[2:], hedging.exact_pnl(shocks[2:], positions[1]))


@pytest.mark.market_data
def test_market_slice_history(market_slice, monkeypatch):
    monkeypatch.setattr(config, "EVAL_START", "2020-10-01")
    monkeypatch.setattr(config, "TRAIN_WINDOW", 378)
    changes = market_slice["US"]
    history = pipeline.build_history("US", changes, workers=2)
    assert list(history.months) == ["2020-10", "2020-11", "2020-12", "2021-01"]
    rmse = {name: np.sqrt(np.mean(history.error(name) ** 2)) for name in r.REPRESENTATIONS}
    assert rmse[r.PCA] < rmse[r.AE]
    full_vol = hedging.volatility(history.daily_pnl(history.position(r.FULL)))
    unhedged = hedging.volatility(history.daily_pnl(np.zeros_like(history.position(r.FULL))))
    assert (full_vol < unhedged).all()
    assert history.diagnostic("K", r.AE).max() < 1e-8
    assert history.diagnostic("K", r.AE_JOINT).min() > 1e-4
