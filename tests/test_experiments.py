"""Integration tests of the experiment workflows on reduced inputs."""

import sys

import numpy as np
import pandas as pd
import pytest

from exp import exp1, exp2, exp3, exp4, exp5, exp6, exp7
from src import config, pipeline, reporting

SLICE_SETTINGS = {
    "MARKETS": ("US", "JP"),
    "EVAL_START": "2020-08-01",
    "TRAIN_WINDOW": 378,
    "VALIDATION_MONTHS": 3,
    "VALIDATION_SENSITIVITY": (2, 3),
    "VALIDATION_MATCHED_START": "2020-11",
}


@pytest.fixture(scope="module")
def slice_results(market_slice: dict, tmp_path_factory: pytest.TempPathFactory):
    """Point the historical experiments at the cached slice and a temporary output folder."""
    root = tmp_path_factory.mktemp("slice")
    with pytest.MonkeyPatch.context() as patch:
        for name, value in SLICE_SETTINGS.items():
            patch.setattr(config, name, value)
        patch.setattr(config, "DATA_CACHE_DIR", str(root / "cache"))
        patch.setattr(pipeline, "load_changes", lambda market: market_slice[market])
        patch.setattr(reporting, "RESULTS_DIR", root)
        yield root


def read(root, name: str) -> pd.DataFrame:
    return pd.read_csv(root / f"{name}.csv")


@pytest.mark.market_data
def test_exp1_workflow(slice_results):
    exp1.main()
    orthogonality = read(slice_results, "exp1_table4_orthogonality")
    assert len(orthogonality) > 0
    rmse = read(slice_results, "exp1_reconstruction_rmse")
    assert set(rmse.market) == {"US", "JP"}
    risk = read(slice_results, "exp1_risk_levels")
    assert (risk.volatility_bp > 0).all()
    assert (slice_results / "exp1_risk_gaps.png").stat().st_size > 0


@pytest.mark.market_data
def test_exp2_workflow(slice_results):
    exp2.main()
    sensitivity = read(slice_results, "exp2_perturbation_sensitivity")
    assert set(sensitivity.inputs) == {"published", "perturbed"}
    inequality = read(slice_results, "exp2_proposition2")
    assert not inequality.filter(like="violation").to_numpy().any()
    assert (read(slice_results, "exp2_projected_rmse").select_dtypes("number") >= 0).all().all()


@pytest.mark.market_data
def test_exp3_workflow(slice_results):
    exp3.main()
    table = read(slice_results, "exp3_table6_discrepancies")
    assert len(table) == 6
    correlations = read(slice_results, "exp3_curvature_correlations")
    assert correlations.median_spearman.dropna().abs().max() <= 1 + 1e-9


@pytest.mark.market_data
def test_exp4_workflow(slice_results):
    exp4.main()
    table = read(slice_results, "exp4_table7_selection")
    assert len(table) > 0
    risk = read(slice_results, "exp4_risk_by_cell")
    assert (risk.filter(like="turnover") >= 0).all().all()
    tests = read(slice_results, "exp4_selection_tests")
    assert (tests.p_holm >= tests.p_value - 1e-12).all()


def test_exp5_workflow(tmp_path, monkeypatch):
    monkeypatch.setattr(reporting, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["exp5", "--paths", "3", "--workers", "2"])
    exp5.main()
    table = read(tmp_path, "exp5_table8")
    oracle = table[table.reference == "oracle"]
    np.testing.assert_allclose(oracle.Certificate, 1.0, atol=0.05)
    assert (tmp_path / "exp5_figure1.png").exists()


def test_exp6_workflow(tmp_path, monkeypatch):
    monkeypatch.setattr(reporting, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["exp6", "--reps", "20", "--workers", "2"])
    exp6.main()
    table = read(tmp_path, "exp6_table9")
    assert len(table) == len(config.INSTR_TABLE_M) * len(config.INSTR_TABLE_N)
    wide = table[(table.m == 8) & (table.n == 64)]
    assert wide.known_basis_analytic.item() < 0


def test_exp7_workflow(tmp_path, monkeypatch):
    monkeypatch.setattr(reporting, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["exp7"])
    exp7.main()
    assert list(tmp_path.glob("exp7_*.csv"))
