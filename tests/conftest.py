"""Shared fixtures: synthetic shocks and a cached slice of the market data."""

import os

import numpy as np
import pytest
from dotenv import load_dotenv


def pytest_configure(config: pytest.Config) -> None:
    """Register the marker of tests that use downloaded market data."""
    config.addinivalue_line("markers", "market_data: uses the downloaded yield-change data")


@pytest.fixture(scope="session")
def synthetic_shocks() -> np.ndarray:
    """Three-factor ten-node shocks in yield bp, shape (756, 10)."""
    rng = np.random.default_rng(7)
    nodes = np.linspace(-1, 1, 10)
    loadings = np.linalg.qr(np.polynomial.legendre.legvander(nodes, 2))[0]
    factors = rng.standard_normal((756, 3)) * np.array([14.0, 7.0, 3.5])
    return factors @ loadings.T + 0.25 * rng.standard_normal((756, 10))


@pytest.fixture(scope="session")
def market_slice(request: pytest.FixtureRequest) -> dict:
    """Two years plus one month of US and Japanese yield changes, cached between runs."""
    load_dotenv()
    if not os.environ.get("DATALOADER_API_KEY"):
        pytest.skip("DATALOADER_API_KEY is not set")
    import pandas as pd

    from data.data_loader import load_changes

    cache = request.config.cache.mkdir("market_slice")
    result = {}
    for market in ("US", "JP"):
        path = cache / f"{market}.csv"
        if not path.exists():
            frame = load_changes(market)
            frame = frame[(frame.date >= "2019-01-01") & (frame.date <= "2021-01-31")]
            frame.to_csv(path, index=False)
        result[market] = pd.read_csv(path, parse_dates=["previous_date", "date"])
    return result
