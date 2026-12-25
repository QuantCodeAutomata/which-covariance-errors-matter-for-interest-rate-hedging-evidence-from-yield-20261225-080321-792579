"""Theorem 1, Propositions 1-2 and the Section 4.3 counterexample."""

import numpy as np
import pytest

from exp.exp7 import PAPER_VALUES, check_pairs
from src import config, hedging, theory


def test_counterexample_reproduces_every_stated_rational_value() -> None:
    computed = theory.counterexample()
    for name, value in PAPER_VALUES.items():
        assert computed[name] == pytest.approx(float(value), abs=1e-12), name
    assert computed["squared error A"] < computed["squared error B"]
    assert computed["hedged variance A"] > computed["hedged variance B"]


def test_all_statements_hold_on_a_small_set_of_pairs() -> None:
    checks, designs = check_pairs(pairs=30)
    assert (checks.violations == 0).all()
    kernel = designs[designs.design == "kernel error"]
    assert (kernel["unchanged position"] == kernel.pairs).all()


def test_polytope_solver_agrees_with_the_box_solver_of_the_hedge() -> None:
    rng = np.random.default_rng(3)
    for _ in range(20):
        problem = theory.random_problem(rng, theory.BOX)
        A = problem.H.T @ problem.covariance @ problem.H + problem.P
        b = problem.H.T @ problem.covariance @ problem.s
        expected = hedging.box_qp(A, b, config.THEORY_BOX_LIMIT)[:, 0]
        assert theory.polytope_qp(A, b, problem.G, problem.k) == pytest.approx(expected, abs=1e-9)


def test_kernel_dimension_of_the_historical_design() -> None:
    rng = np.random.default_rng(0)
    assert theory.kernel_dimension(rng.normal(size=(10, 3)), rng.normal(size=10)) == 52


def test_unknown_constraint_set_is_rejected() -> None:
    with pytest.raises(ValueError):
        theory.constraint_set("ball", 3)
