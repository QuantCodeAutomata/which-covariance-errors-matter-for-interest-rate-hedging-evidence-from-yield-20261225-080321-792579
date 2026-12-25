"""Instrument dimension-reduction simulation (Section 7.2, equation 5, Table 9).

Usage: python -m exp.exp6 [--reps N] [--workers N]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from threadpoolctl import threadpool_limits

from src import config, instruments
from src.reporting import save_figure, save_table

SETTINGS = ("ridge", "limit", "rho", "rotation_deg", "weak_var", "omitted_var")
BASE = {
    "ridge": config.INSTR_RIDGE, "limit": config.INSTR_LIMIT, "rho": 0.0,
    "rotation_deg": 0.0, "weak_var": config.INSTR_WEAK_VAR, "omitted_var": config.INSTR_B3,
}
# One-factor variations of the eight-instrument design (Section 7.2); levels from the
# authors' instrument_design_grid.py.
VARIATIONS = {
    "ridge": (1e-3, config.INSTR_LARGE_RIDGE, config.INSTR_EXTREME_RIDGE),
    "limit": (1.0, config.INSTR_TIGHT_LIMIT, 0.25),
    "rho": (0.3, config.INSTR_AR),
    "rotation_deg": (15.0, config.INSTR_ROTATION_DEG),
    "weak_var": (0.001, 0.1),
    "omitted_var": (0.001, 0.003, 0.03, 0.05),
}
TABLE_COLUMNS = {
    "base": {}, "larger_ridge": {"ridge": config.INSTR_LARGE_RIDGE},
    "tighter_limits": {"limit": config.INSTR_TIGHT_LIMIT},
}


def grid() -> list[dict]:
    """Unique (m, n, setting) cells of Table 9 and the extended experiments."""
    cells = [dict(BASE, m=m, n=n) for m in config.INSTR_GRID_M for n in config.INSTR_GRID_N]
    for name, levels in VARIATIONS.items():
        cells += [dict(BASE, m=8, n=n, **{name: level})
                  for level in levels for n in config.INSTR_GRID_N]
    cells += [dict(BASE, m=4, n=n, **change)
              for n in config.INSTR_TABLE_N for change in TABLE_COLUMNS.values() if change]
    return cells


def _run_cell(job: tuple[dict, int]) -> dict:
    cell, reps = job
    with threadpool_limits(limits=1):
        return {**cell, **instruments.simulate_cell(**cell, reps=reps)}


def select(results: pd.DataFrame, change: dict) -> pd.DataFrame:
    """Cells of one setting: the base design with ``change`` applied."""
    for name, value in dict(BASE, **change).items():
        results = results[results[name] == value]
    return results


def table_nine(results: pd.DataFrame, reps: int) -> pd.DataFrame:
    """Reduced minus Full variance in units of residual variance, rows as in Table 9."""
    rows = []
    for m in config.INSTR_TABLE_M:
        for n in config.INSTR_TABLE_N:
            known = instruments.simulate_known_basis(n, m, reps)
            row = {"m": m, "n": n,
                   "known_basis_analytic": instruments.known_basis_difference(n, m),
                   "known_basis_monte_carlo": known["difference"],
                   "known_basis_mc_se": known["mc_standard_error"]}
            for column, change in TABLE_COLUMNS.items():
                match = select(results[(results.m == m) & (results.n == n)], change)
                assert len(match) == 1
                row[column] = match.difference.item()
                row[f"{column}_mc_se"] = match.mc_standard_error.item()
            rows.append(row)
    return pd.DataFrame(rows)


def threshold_table() -> pd.DataFrame:
    """Tolerable omitted variance B_k / sigma^2 quoted in Section 7.2."""
    cases = [(252, 8, 3), (756, 8, 3), (756, 3, 2)]
    return pd.DataFrame([
        {"n": n, "m": m, "k": k,
         "threshold_percent": 100 * instruments.compression_threshold(n, m, k)}
        for n, m, k in cases
    ])


def figure(results: pd.DataFrame) -> plt.Figure:
    """Base-design difference by training length, and the eight-instrument variants."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for m, part in select(results, {}).groupby("m"):
        part = part.sort_values("n")
        left.errorbar(part.n, part.difference, yerr=1.96 * part.mc_standard_error,
                      marker="o", label=f"m = {m}")
    variants = {"base": {}, "ridge 0.1": {"ridge": config.INSTR_EXTREME_RIDGE},
                "limits 0.5": {"limit": config.INSTR_TIGHT_LIMIT},
                "AR(1) 0.6": {"rho": config.INSTR_AR},
                "rotation 30 deg": {"rotation_deg": config.INSTR_ROTATION_DEG}}
    for label, change in variants.items():
        part = select(results[results.m == 8], change).sort_values("n")
        right.plot(part.n, part.difference, marker="o", label=label)
    for axis, title in ((left, "Base design"), (right, "Eight instruments")):
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xlabel("Training observations n")
        axis.set_ylabel("Reduced minus Full variance")
        axis.set_title(title)
        axis.legend()
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=config.INSTR_REPS)
    parser.add_argument("--workers", type=int, default=config.WORKERS)
    args = parser.parse_args()
    if args.reps < 2:
        parser.error("At least two paired samples are required")
    cells = grid()
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for count, row in enumerate(pool.map(_run_cell, [(c, args.reps) for c in cells]), 1):
            rows.append(row)
            if count % 20 == 0 or count == len(cells):
                print(f"{count}/{len(cells)} cells", flush=True)
    results = pd.DataFrame(rows)[["m", "n", *SETTINGS, "difference", "mc_standard_error",
                                  "share_reduced_lower", "share_full_binding",
                                  "share_reduced_binding", "paired_samples"]]
    save_table(results, "exp6_grid")
    with threadpool_limits(limits=1):
        save_table(table_nine(results, args.reps), "exp6_table9")
    save_table(threshold_table(), "exp6_thresholds")
    save_figure(figure(results), "exp6_instruments")


if __name__ == "__main__":
    main()
