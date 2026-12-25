"""Bootstrap, multiplicity adjustment and risk summaries."""

import numpy as np
import pandas as pd
import pytest

from src import evaluation, hedging, inference


def test_circular_blocks_are_consecutive_and_wrap():
    indices = inference.circular_block_indices(10, 4, 50, np.random.default_rng(0))
    assert indices.shape == (50, 10)
    assert indices.min() >= 0 and indices.max() < 10
    steps = np.diff(indices[:, :4], axis=1) % 10
    assert (steps == 1).all()


def test_weighted_risk_matches_explicit_resamples():
    rng = np.random.default_rng(1)
    pnl = rng.standard_t(4, size=(300, 3))
    indices = inference.circular_block_indices(300, 20, 25, rng)
    result = inference.weighted_risk(pnl, inference.multiplicities(indices, 300))
    for draw, rows in enumerate(indices):
        np.testing.assert_allclose(result[draw, :, 0], hedging.volatility(pnl[rows]))
        np.testing.assert_allclose(result[draw, :, 1], hedging.expected_shortfall(pnl[rows]))


def test_centered_pvalues_and_holm():
    draws = np.array([[0.9], [1.1], [1.0], [3.5]])
    assert inference.centered_pvalues(draws, np.array([1.0]))[0] == pytest.approx(2 / 5)
    adjusted = inference.holm_adjust(np.array([0.01, 0.04, 0.03]))
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])


def test_contrast_summary_counts_directions_of_significant_gaps():
    frame = pd.DataFrame({
        "contrast": ["a"] * 3, "metric": ["ES"] * 3,
        "gap_bp": [-1.0, -0.5, 2.0], "p_holm": [0.01, 0.2, 0.01],
    })
    row = evaluation.contrast_summary(frame).iloc[0]
    assert (row.lower, row.significant_lower, row.significant_higher) == (2, 1, 1)
    assert row.median_gap_bp == -0.5
