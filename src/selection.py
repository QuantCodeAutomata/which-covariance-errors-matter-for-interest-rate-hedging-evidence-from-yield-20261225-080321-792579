"""Monthly rolling model selection by past validation scores (Sections 5.2 and 6.4).

Month ``t`` uses the estimator with the lowest average score over the completed
months ``t - L, ..., t - 1`` and applies that estimator's newly fitted hedge.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config, hedging, inference
from src import representations as r
from src.pipeline import MarketHistory

# Candidates in tie-breaking order; the first four are the representations.
CANDIDATES = (*r.FOUR, r.FULL, r.SHRINK)
RULES = ("Curve RMSE", "Target RMSE", "F", "G", "Regret", "Repriced variance")
# Reconstruction criteria are undefined for the direct estimators.
RECONSTRUCTION_RULES = ("Curve RMSE", "Target RMSE")
REFERENCE_RULE = "Curve RMSE"


def month_scores(history: MarketHistory, month: int) -> np.ndarray:
    """Validation scores of one completed month, (rules, candidates, portfolios).

    The observed shock covariance V_u of the month defines the hindsight hedge
    h_{V_u} with the decision's penalty and limits; reconstruction and
    covariance criteria are squared quantities. Undefined scores are NaN.
    """
    rows = history.month_index == month
    shocks = history.shocks[rows]
    observed = np.cov(shocks, rowvar=False)
    rho = history.rho[month]
    h_observed = hedging.hedge_positions(observed, rho)
    H = hedging.hedge_matrix()
    best = hedging.objective(observed, h_observed, rho)
    scores = np.full((len(RULES), len(CANDIDATES), len(hedging.PORTFOLIOS)), np.nan)
    for k, name in enumerate(CANDIDATES):
        covariance = history.covariance(name)[month]
        h = history.position(name)[month]
        difference = covariance - observed
        values = {
            "F": np.full(len(hedging.PORTFOLIOS), np.sum(difference**2)),
            "G": np.sum((H.T @ difference @ hedging.exposures(h_observed)) ** 2, axis=0),
            "Regret": hedging.objective(observed, h, rho) - best,
            "Repriced variance": np.var(hedging.exact_pnl(shocks, h), axis=0, ddof=1),
        }
        if name in r.FOUR:
            errors = history.error(name)[rows]
            values["Curve RMSE"] = np.full(len(hedging.PORTFOLIOS), np.mean(errors**2))
            values["Target RMSE"] = np.mean((errors @ hedging.target_sensitivity()) ** 2, axis=0)
        for rule, value in values.items():
            scores[RULES.index(rule), k] = value
    return scores


def validation_scores(history: MarketHistory) -> np.ndarray:
    """Scores of all months, (months, rules, candidates, portfolios)."""
    return np.stack([month_scores(history, t) for t in range(len(history.months))])


def select(scores: np.ndarray, rule: str, candidates: int, window: int, start: int) -> np.ndarray:
    """Chosen candidate index of every month from ``start``, (months, portfolios).

    Args:
        scores: output of :func:`validation_scores`.
        rule: validation criterion.
        candidates: 4 (representations) or 6 (adding Full and Shrink).
        window: completed validation months averaged with equal weights.
        start: first month with a decision; needs ``start >= window``.
    """
    if start < window:
        raise ValueError("Not enough completed months before the first decision")
    if candidates > len(r.FOUR) and rule in RECONSTRUCTION_RULES:
        raise ValueError(f"{rule} is not defined for the direct estimators")
    past = scores[:, RULES.index(rule), :candidates]
    average = np.stack([past[t - window:t].mean(axis=0) for t in range(start, len(scores))])
    if not np.isfinite(average).all():
        raise ValueError(f"Missing scores for rule {rule}")
    return average.argmin(axis=1)


@dataclass
class Strategy:
    """Daily P&L and monthly positions of one selection rule in one market.

    Attributes:
        choices: candidate index, (months, portfolios).
        pnl: exact repriced P&L, (days, portfolios).
        turnover: sum of absolute position changes per month, (months, portfolios).
    """

    choices: np.ndarray
    pnl: np.ndarray
    turnover: np.ndarray


def evaluation_days(history: MarketHistory, start: int) -> tuple[np.ndarray, np.ndarray]:
    """Row mask of the days from decision ``start`` and their month number from zero."""
    rows = history.month_index >= start
    return rows, history.month_index[rows] - start


def run_strategy(history: MarketHistory, choices: np.ndarray, start: int) -> Strategy:
    """Apply the chosen candidate's newly fitted hedge in every month."""
    positions = np.stack([history.position(name)[start:] for name in CANDIDATES], axis=1)
    if len(choices) != len(positions):
        raise ValueError("One choice per decision month is required")
    months = np.arange(len(choices))
    chosen = np.stack(
        [positions[months, choices[:, p], :, p] for p in range(choices.shape[1])], axis=2
    )
    rows, month_of = evaluation_days(history, start)
    shocks = history.shocks[rows]
    pnl = np.empty((len(shocks), choices.shape[1]))
    for t in months:
        pnl[month_of == t] = hedging.exact_pnl(shocks[month_of == t], chosen[t])
    changes = np.diff(chosen, axis=0, prepend=np.zeros_like(chosen[:1]))
    return Strategy(choices, pnl, np.abs(changes).sum(axis=1))


def fixed_strategy(history: MarketHistory, name: str, start: int) -> Strategy:
    """Strategy that always uses one candidate."""
    choices = np.full((len(history.months) - start, len(hedging.PORTFOLIOS)), CANDIDATES.index(name))
    return run_strategy(history, choices, start)


def build_strategies(
    history: MarketHistory, scores: np.ndarray, window: int, start: int
) -> dict[tuple[str, int], Strategy]:
    """All selection rules over four and six candidates and the fixed estimators.

    Keys are (rule, number of candidates); fixed estimators use (name, 1).
    """
    strategies = {
        (rule, size): run_strategy(history, select(scores, rule, size, window, start), start)
        for size in (len(r.FOUR), len(CANDIDATES))
        for rule in RULES
        if not (size > len(r.FOUR) and rule in RECONSTRUCTION_RULES)
    }
    for name in (r.FULL, r.SHRINK):
        strategies[(name, 1)] = fixed_strategy(history, name, start)
    return strategies


def net_pnl(strategy: Strategy, month_of: np.ndarray, cost_bp: float) -> np.ndarray:
    """P&L after a proportional cost charged on the first day of every month."""
    first = np.flatnonzero(np.diff(month_of, prepend=-1))
    net = strategy.pnl.copy()
    net[first] -= cost_bp * strategy.turnover
    return net


def risk_records(
    history: MarketHistory, strategies: dict[tuple[str, int], Strategy], start: int, cost_bp: float
) -> pd.DataFrame:
    """Volatility, ES and annualized turnover of every strategy and portfolio."""
    _, month_of = evaluation_days(history, start)
    records = []
    for (rule, size), strategy in strategies.items():
        net = net_pnl(strategy, month_of, cost_bp)
        volatility = hedging.volatility(net)
        shortfall = hedging.expected_shortfall(net)
        turnover = strategy.turnover.sum(axis=0) * config.PERIODS_PER_YEAR / len(month_of)
        for p, portfolio in enumerate(hedging.PORTFOLIOS):
            records.append({
                "market": history.market, "portfolio": portfolio, "rule": rule,
                "candidates": size, "volatility": volatility[p], "ES": shortfall[p],
                "turnover": turnover[p], "decisions": len(strategy.choices),
            })
    return pd.DataFrame(records)


# (rule, candidates) of the tested strategy and of its reference (Section 5.2).
TESTED_PAIRS = (
    (("Regret", 4), (REFERENCE_RULE, 4)),
    (("Regret", 6), (r.FULL, 1)),
    (("Regret", 6), (r.SHRINK, 1)),
)


def paired_tests(
    history: MarketHistory, strategies: dict[tuple[str, int], Strategy], start: int,
    draws: int = config.SELECTION_DRAWS, block: int = config.SELECTION_BLOCK, chunk: int = 1000,
) -> pd.DataFrame:
    """Circular month-block bootstrap of the selection contrasts of one market.

    Calendar months are resampled; the generator depends only on the number of
    months and the block length, so markets share the resampled months.
    """
    keys = list(dict.fromkeys(key for pair in TESTED_PAIRS for key in pair))
    pnl = np.hstack([strategies[key].pnl for key in keys])
    _, month_of = evaluation_days(history, start)
    months = int(month_of.max()) + 1
    rng = np.random.default_rng([config.SELECTION_SEED, months, block])
    month_weights = inference.multiplicities(
        inference.circular_block_indices(months, block, draws, rng), months
    )
    resampled = np.concatenate([
        inference.weighted_risk(pnl, month_weights[i:i + chunk][:, month_of])
        for i in range(0, draws, chunk)
    ])
    point = inference.point_risk(pnl)
    width = len(hedging.PORTFOLIOS)
    records = []
    for tested, reference in TESTED_PAIRS:
        for p, portfolio in enumerate(hedging.PORTFOLIOS):
            a, b = keys.index(tested) * width + p, keys.index(reference) * width + p
            difference = resampled[:, a] - resampled[:, b]
            gap = point[a] - point[b]
            pvalue = inference.centered_pvalues(difference, gap)
            low, high = np.quantile(difference, [0.025, 0.975], axis=0)
            for k, metric in enumerate(inference.METRICS):
                records.append({
                    "market": history.market, "portfolio": portfolio,
                    "comparison": f"{tested[0]}{tested[1]} - {reference[0]}",
                    "metric": metric, "gap_bp": gap[k], "ci_low": low[k], "ci_high": high[k],
                    "p_value": pvalue[k],
                })
    return pd.DataFrame(records)


def summary_table(risk: pd.DataFrame) -> pd.DataFrame:
    """Table 7: median paired gap, cells with lower risk and median annual turnover.

    Panel A compares rules over the four representations with the curve-RMSE
    selector; panel B compares six-candidate rules with each direct estimator.
    """
    cells = ["market", "portfolio"]
    keyed = risk.set_index(["rule", "candidates", *cells]).sort_index()
    panels = (
        ("A", len(r.FOUR), (REFERENCE_RULE, len(r.FOUR))),
        ("B", len(CANDIDATES), (r.FULL, 1)),
        ("B (vs Shrink)", len(CANDIDATES), (r.SHRINK, 1)),
    )
    records = []
    for panel, size, reference in panels:
        base = keyed.loc[reference]
        for rule in RULES:
            if (rule, size) not in keyed.index.droplevel(cells) or (rule, size) == reference:
                continue
            chosen = keyed.loc[(rule, size)]
            record = {"panel": panel, "rule": rule, "reference": reference[0]}
            for metric in inference.METRICS:
                gap = chosen[metric] - base[metric]
                record[f"median_gap_{metric}"] = gap.median()
                record[f"lower_{metric}"] = int((gap < 0).sum())
            record["median_turnover"] = chosen.turnover.median()
            record["reference_median_turnover"] = base.turnover.median()
            records.append(record)
    return pd.DataFrame(records)


def choice_counts(strategies_by_market: list[dict[tuple[str, int], Strategy]]) -> pd.DataFrame:
    """How often each rule picks each candidate over all markets and portfolios."""
    records = []
    for rule, size in strategies_by_market[0]:
        if size == 1:
            continue
        choices = np.concatenate([s[(rule, size)].choices.ravel() for s in strategies_by_market])
        counts = np.bincount(choices, minlength=len(CANDIDATES))
        records.append({
            "rule": rule, "candidates": size, "decisions": choices.size,
            **{name: int(count) for name, count in zip(CANDIDATES, counts)},
        })
    return pd.DataFrame(records)


def agreement(
    strategies_by_market: list[dict[tuple[str, int], Strategy]], first: str, second: str
) -> pd.DataFrame:
    """Decisions on which two rules choose the same candidate."""
    records = []
    for size in (len(r.FOUR), len(CANDIDATES)):
        same = np.concatenate([
            (s[(first, size)].choices == s[(second, size)].choices).ravel()
            for s in strategies_by_market
        ])
        records.append({
            "candidates": size, "rules": f"{first} / {second}",
            "same": int(same.sum()), "decisions": same.size,
        })
    return pd.DataFrame(records)
