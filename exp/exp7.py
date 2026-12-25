"""Numerical verification of Theorem 1, Propositions 1-2 and the Section 4.3 counterexample.

Usage: python -m exp.exp7
"""

from collections import defaultdict
from fractions import Fraction

import numpy as np
import pandas as pd

from src import config, theory
from src.reporting import save_table

# Values stated in Section 4.3.
PAPER_VALUES = {
    "squared error A": Fraction(1, 2), "squared error B": Fraction(1),
    "orthogonality |K| A": Fraction(0), "orthogonality |K| B": Fraction(0),
    "target variance A": Fraction(2), "target-instrument covariance A": Fraction(1),
    "instrument variance A": Fraction(1, 2),
    "h_A": Fraction(-5, 3), "h_B": Fraction(-10, 11), "h_Full": Fraction(-10, 11),
    "hedged variance A": Fraction(13, 9), "hedged variance B": Fraction(122, 121),
    "g (A)": Fraction(5, 11), "delta h (A)": Fraction(-25, 33),
    "regret (A)": Fraction(125, 198),
    "certificate (A)": Fraction(5, 6) ** 2 / Fraction(11, 10),
    "residual variance of A at h_Full": Fraction(50, 121),
    "residual variance of A at h_A": Fraction(25, 18),
}


def counterexample_table() -> pd.DataFrame:
    """Computed quantities next to the rational values of Section 4.3."""
    computed = theory.counterexample()
    rows = [{"quantity": name, "paper": str(value), "paper_value": float(value),
             "computed": computed[name], "abs_error": abs(computed[name] - float(value))}
            for name, value in PAPER_VALUES.items()]
    return pd.DataFrame(rows)


def check_pairs(pairs: int = config.THEORY_PAIRS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Residuals of every statement over random, invariant and near pairs.

    ``pairs`` random problems are split evenly over the three constraint sets; the
    same number of kernel-invariant and of small-perturbation box pairs exercise
    the "if" direction of the equivalence criterion and Remark 1.
    """
    rng = np.random.default_rng(config.THEORY_SEED)
    per_set = pairs // len(theory.CONSTRAINT_SETS)
    problems = [("random", kind, theory.random_problem(rng, kind))
                for kind in theory.CONSTRAINT_SETS for _ in range(per_set)]
    problems += [("kernel error", theory.FREE, theory.invariant_problem(rng))
                 for _ in range(per_set)]
    problems += [("small error", theory.BOX,
                  theory.random_problem(rng, theory.BOX, config.THEORY_SMALL_ERROR))
                 for _ in range(per_set)]

    residuals: dict[tuple[str, str], list[float]] = defaultdict(list)
    population: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for design, kind, problem in problems:
        q = theory.decision_quantities(problem)
        groups = {
            "Theorem 1": theory.theorem_one_residuals(problem, q),
            "Proposition 1": theory.proposition_one_residuals(problem, q),
            "Proposition 2": theory.proposition_two_residuals(problem, q),
            "Remark 2": theory.scale_residual(problem, q),
        }
        if kind == theory.BOX:
            groups["Corollary 1"] = theory.common_face_residuals(problem, q)
            groups["Remark 1"] = theory.strict_margin_residual(problem, q)
        for result, values in groups.items():
            for statement, value in values.items():
                residuals[(result, statement)].append(value)
        counts = population[(design, kind)]
        counts["pairs"] += 1
        counts["interior"] += theory.is_interior(problem, q)
        counts["unchanged position"] += bool(np.linalg.norm(q["delta"]) <= config.THEORY_TOL)

    checks = pd.DataFrame([
        {"result": result, "statement": statement, "pairs": len(values),
         "max_residual": max(values),
         "violations": int(sum(value > config.THEORY_TOL for value in values))}
        for (result, statement), values in residuals.items()])
    designs = pd.DataFrame([
        {"design": design, "constraint_set": kind, **counts}
        for (design, kind), counts in population.items()])
    return checks, designs


def kernel_table() -> pd.DataFrame:
    """Kernel dimension d(d+1)/2 - m of Corollary 2 for d = 10, m = 3."""
    rng = np.random.default_rng(config.THEORY_SEED)
    d, m = config.THEORY_KERNEL_D, config.THEORY_KERNEL_M
    computed = theory.kernel_dimension(rng.normal(size=(d, m)), rng.normal(size=d))
    return pd.DataFrame([{"d": d, "m": m, "symmetric_dimension": d * (d + 1) // 2,
                          "kernel_dimension": computed, "paper": d * (d + 1) // 2 - m}])


def main() -> None:
    checks, designs = check_pairs()
    save_table(checks, "exp7_theory_checks")
    save_table(designs, "exp7_pair_designs")
    save_table(counterexample_table(), "exp7_counterexample")
    save_table(kernel_table(), "exp7_kernel")


if __name__ == "__main__":
    main()
