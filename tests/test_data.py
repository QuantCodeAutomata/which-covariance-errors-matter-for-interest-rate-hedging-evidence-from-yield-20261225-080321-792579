"""Tests of the data loader on a slice of the market data."""

import pandas as pd
import pytest

from data.data_loader import DataError, tenor_columns, validate_changes


def test_validation_rejects_empty_and_unordered_tables() -> None:
    columns = ["previous_date", "date", *tenor_columns()]
    with pytest.raises(DataError):
        validate_changes(pd.DataFrame(columns=columns), "US")
    row = {name: [0.0, 0.0] for name in tenor_columns()}
    row["previous_date"] = pd.to_datetime(["2020-01-02", "2020-01-01"])
    row["date"] = pd.to_datetime(["2020-01-03", "2020-01-02"])
    with pytest.raises(DataError):
        validate_changes(pd.DataFrame(row), "US")


@pytest.mark.market_data
def test_slice_is_complete_ordered_and_in_basis_points(market_slice: dict) -> None:
    for market, frame in market_slice.items():
        validate_changes(frame, market)
        assert len(frame) > 400
        assert (frame.date - frame.previous_date).dt.days.median() == 1
        # Daily yield changes of a few basis points, not decimals or percent.
        assert 0.3 < frame[tenor_columns()].std().mean() < 15
