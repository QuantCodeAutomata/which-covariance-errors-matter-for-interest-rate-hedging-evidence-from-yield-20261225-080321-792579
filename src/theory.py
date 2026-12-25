"""Numerical counterparts of the decision results of Section 4.

Every check returns non-negative residuals: the absolute error of an identity or
the positive part of a violated inequality. Zero up to rounding means the result
holds for the pair.
"""

from itertools import combinations
from typing import NamedTuple

import numpy as np
from scipy.optimize import nnls

from src import config, hedging

BOX, SIMPLEX, FREE = "box", "simplex", "unconstrained"
CONSTRAINT_SETS = (BOX, SIMPLEX, FREE)


class Problem(NamedTuple):
    """One decision: reference and candidate covariance, target, instruments, set."""

    covariance: np.ndarray  # C
    candidate: np.ndarray  # C hat
    s: np.ndarray
    H: np.ndarray
    P: np.ndarray
    G: np.ndarray  # the feasible set is {h : G h <= k}
    k: np.ndarray


def constraint_set(kind: str, m: int) -> tuple[np.ndarray, np.ndarray]:
    """(G, k) of the box, the simplex or the unconstrained set in dimension m."""
    if kind == BOX:
        return np.vstack([np.eye(m), -np.eye(m)]), np.full(2 * m, config.THEORY_BOX_LIMIT)
    if kind == SIMPLEX:
        return np.vstack([-np.eye(m), np.ones((1, m))]), np.r_[np.zeros(m), 1.0]
    if kind == FREE:
        return np.empty((0, m)), np.empty(0)
    raise ValueError(f"Unknown constraint set {kind!r}")


def polytope_qp(A: np.ndarray, b: np.ndarray, G: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Minimize h'Ah + 2b'h subject to Gh <= k by enumerating the KKT systems."""
    # Custom implementation: exact active-set enumeration for small dimensions (equation 1).
    m = len(b)
    best, best_value = None, np.inf
    for count in range(min(m, len(k)) + 1):
        for active in combinations(range(len(k)), count):
            E = G[list(active)]
            if count and np.linalg.matrix_rank(E) < count:
                continue
            system = np.block([[A, E.T], [E, np.zeros((count, count))]])
            z = np.linalg.solve(system, np.r_[-b, k[list(active)]])
            h = z[:m]
            if np.any(G @ h - k > config.THEORY_FEASIBILITY_TOL):
                continue
            if np.any(z[m:] < -config.THEORY_FEASIBILITY_TOL):
                continue
            value = h @ A @ h + 2 * b @ h
            if value < best_value:
                best, best_value = h, value
    if best is None:
        raise RuntimeError("No feasible KKT point; the constraint set may be empty")
    return best


def in_normal_cone(z: np.ndarray, h: np.ndarray, G: np.ndarray, k: np.ndarray) -> float:
    """Distance of z from the outward normal cone of {Gh <= k} at h."""
    active = G[k - G @ h <= config.BOUND_TOL]
    if len(active) == 0:
        return float(np.linalg.norm(z))
    return float(nnls(active.T, z)[1])


def decision_quantities(problem: Problem) -> dict[str, np.ndarray | float]:
    """Hedges, half-gradients, discrepancies and regret of Section 4.1-4.2."""
    C, Ch, s, H, P, G, k = problem
    A = H.T @ C @ H + P
    Ah = H.T @ Ch @ H + P
    b, bh = H.T @ C @ s, H.T @ Ch @ s
    h = polytope_qp(A, b, G, k)
    hh = polytope_qp(Ah, bh, G, k)
    delta = hh - h
    v, vh = s + H @ h, s + H @ hh
    r, rh = A @ h + b, Ah @ hh + bh  # half-gradients r_C(h_C), r_Chat(h_Chat)
    g = H.T @ (Ch - C) @ v
    e = H.T @ (Ch - C) @ vh
    return {
        "A": A, "Ah": Ah, "b": b, "h": h, "hh": hh, "delta": delta, "v": v, "vh": vh,
        "r": r, "rh": rh, "g": g, "e": e,
        "regret": float(delta @ A @ delta + 2 * r @ delta),
        "certificate": float(e @ np.linalg.solve(A, e)),
    }


def is_interior(problem: Problem, q: dict) -> bool:
    """True when no constraint is active at either solution."""
    limit = problem.k - config.BOUND_TOL
    return bool(np.all(problem.G @ q["h"] < limit) and np.all(problem.G @ q["hh"] < limit))


def theorem_one_residuals(problem: Problem, q: dict) -> dict[str, float]:
    """Equivalence criterion, metric projection, both bounds and the affine identity."""
    Ah, delta, g, r = q["Ah"], q["delta"], q["g"], q["r"]
    point = q["h"] - np.linalg.solve(Ah, r + g)
    projection = polytope_qp(Ah, -Ah @ point, problem.G, problem.k)
    cone = in_normal_cone(-(r + g), q["h"], problem.G, problem.k)
    same_position = np.linalg.norm(delta) <= config.THEORY_TOL
    criterion = cone <= config.THEORY_TOL
    residuals = {
        "equivalence criterion (item 1)": float(same_position != criterion),
        "metric projection (item 2)": float(np.linalg.norm(projection - q["hh"])),
        "variational bound (item 3)": max(0.0, delta @ Ah @ delta + r @ delta + g @ delta),
        "reference optimality r'dh >= 0 (item 3)": max(0.0, -r @ delta),
        "metric norm bound (item 3)": max(
            0.0, np.sqrt(delta @ Ah @ delta) - np.sqrt(g @ np.linalg.solve(Ah, g))),
        "Euclidean bound (item 3)": max(
            0.0, np.linalg.norm(delta) - np.linalg.norm(g) / np.linalg.eigvalsh(Ah)[0]),
    }
    if is_interior(problem, q):
        residuals["interior identity dh = -Ahat^-1 g (item 4)"] = float(
            np.linalg.norm(delta + np.linalg.solve(Ah, g)))
    return {name: float(value) for name, value in residuals.items()}


def proposition_one_residuals(problem: Problem, q: dict) -> dict[str, float]:
    """Regret chain, exact slack of the certificate and interior equality."""
    A, delta, e, rh = q["A"], q["delta"], q["e"], q["rh"]
    regret, certificate = q["regret"], q["certificate"]
    distance = delta @ A @ delta
    middle = -2 * e @ delta - distance
    shifted = delta + np.linalg.solve(A, e)
    slack = shifted @ A @ shifted - 2 * rh @ delta
    residuals = {
        "0 <= ||dh||^2 <= R_C": max(0.0, distance - regret, -distance),
        "R_C <= -2e'dh - ||dh||^2": max(0.0, regret - middle),
        "-2e'dh - ||dh||^2 <= certificate": max(0.0, middle - certificate),
        "exact slack identity": abs((certificate - regret) - slack),
    }
    if is_interior(problem, q):
        residuals["certificate equals regret at interior pairs"] = abs(certificate - regret)
    return {name: float(value) for name, value in residuals.items()}


def proposition_two_residuals(problem: Problem, q: dict) -> dict[str, float]:
    """Own-position inequality and, for orthogonal residuals, the variance identities."""
    C, Ch, s, H = problem.covariance, problem.candidate, problem.s, problem.H
    error = C - Ch  # Cov(epsilon) under training orthogonality

    def discrepancy(h: np.ndarray) -> float:
        v = s + H @ h
        return float(v @ error @ v)

    own = discrepancy(q["hh"]) - discrepancy(q["h"])
    delta = q["delta"]
    lower = delta @ q["A"] @ delta + delta @ q["Ah"] @ delta
    gradient = 2 * H.T @ error @ q["v"]
    return {
        "D(h_hat) - D(h_C) >= curvature terms": float(max(0.0, lower - own)),
        "D(h_hat) - D(h_C) >= R_C >= 0": float(max(0.0, q["regret"] - own, -q["regret"])),
        "g = -grad D(h_C)/2": float(np.linalg.norm(q["g"] + gradient / 2)),
    }


def common_face_residuals(problem: Problem, q: dict) -> dict[str, float]:
    """Corollary 1 formula and reduced certificate when both solutions share the face."""
    limit = config.THEORY_BOX_LIMIT
    free = np.abs(q["h"]) < limit - config.BOUND_TOL
    same_free = np.array_equal(free, np.abs(q["hh"]) < limit - config.BOUND_TOL)
    if not same_free or np.any(np.abs(q["h"][~free] - q["hh"][~free]) > config.BOUND_TOL):
        return {}
    delta, Ah, A = q["delta"], q["Ah"], q["A"]
    expected = np.zeros_like(delta)
    reduced = 0.0
    if free.any():
        block = np.ix_(free, free)
        expected[free] = -np.linalg.solve(Ah[block], q["g"][free])
        reduced = q["e"][free] @ np.linalg.solve(A[block], q["e"][free])
    return {
        "common-face displacement (Corollary 1)": float(np.linalg.norm(delta - expected)),
        "reduced certificate equals regret": float(abs(reduced - q["regret"])),
    }


def strict_margin_holds(problem: Problem, q: dict) -> bool:
    """Sufficient conditions of Remark 1 for retaining the reference active face."""
    limit = config.THEORY_BOX_LIMIT
    h, g, Ah, r = q["h"], q["g"], q["Ah"], q["r"]
    free = np.abs(h) < limit - config.BOUND_TOL
    binding = ~free
    if binding.any() and np.abs(r[binding]).min() <= config.THEORY_TOL:
        return False
    shift = 0.0
    if free.any():
        smallest = np.linalg.eigvalsh(Ah[np.ix_(free, free)])[0]
        shift = np.linalg.norm(g[free]) / smallest
        if np.linalg.norm(g[free]) >= smallest * (limit - np.abs(h[free])).min():
            return False
    if not binding.any():
        return True
    coupling = max(np.linalg.norm(Ah[j, free]) for j in np.flatnonzero(binding))
    return bool(np.abs(g[binding]).max() + coupling * shift < np.abs(r[binding]).min())


def strict_margin_residual(problem: Problem, q: dict) -> dict[str, float]:
    """One if Remark 1 applies but the active face changes, zero if it is retained."""
    if not strict_margin_holds(problem, q):
        return {}
    limit = config.THEORY_BOX_LIMIT
    faces = [np.where(np.abs(h) < limit - config.BOUND_TOL, 0.0, np.sign(h))
             for h in (q["h"], q["hh"])]
    return {"strict margin keeps the active face (Remark 1)":
            float(not np.array_equal(*faces))}


def scale_residual(problem: Problem, q: dict) -> dict[str, float]:
    """Remark 2: ||h_cC - h_C||_P <= (c - 1) ||h_C||_P and J_{cC,P} = c J_{C,P/c}."""
    c, C, s, H, P = (config.THEORY_SCALE, problem.covariance, problem.s, problem.H, problem.P)
    scaled = polytope_qp(c * H.T @ C @ H + P, c * H.T @ C @ s, problem.G, problem.k)
    rescaled = polytope_qp(H.T @ C @ H + P / c, q["b"], problem.G, problem.k)
    shift = scaled - q["h"]
    return {
        "scaled covariance equals rescaled penalty (Remark 2)":
            float(np.linalg.norm(scaled - rescaled)),
        "position shift bound under scaling (Remark 2)": float(max(
            0.0, np.sqrt(shift @ P @ shift) - (c - 1) * np.sqrt(q["h"] @ P @ q["h"]))),
    }


def random_problem(rng: np.random.Generator, kind: str, error_scale: float = 1.0) -> Problem:
    """Pair with C = C_hat + error covariance, random target, instruments and penalty.

    The distributions follow the authors' consistency check ``theory_checks.py``:
    standard normal factors of both covariances and P = R'R + 0.1 I.
    """
    d, m = config.THEORY_DIMENSION, config.THEORY_INSTRUMENTS
    H = rng.normal(size=(d, m))
    s = rng.normal(size=d)
    V, W = rng.normal(size=(d, d)), rng.normal(size=(d, d))
    candidate = V.T @ V
    R = rng.normal(size=(m, m))
    P = R.T @ R + config.THEORY_PENALTY_FLOOR * np.eye(m)
    covariance = candidate + error_scale * W.T @ W
    return Problem(covariance, candidate, s, H, P, *constraint_set(kind, m))


def kernel_dimension(H: np.ndarray, v: np.ndarray) -> int:
    """Dimension of the kernel of E -> H'E v on symmetric matrices (Corollary 2)."""
    d, m = H.shape
    rows, cols = np.triu_indices(d)
    images = np.zeros((m, len(rows)))
    for index, (i, j) in enumerate(zip(rows, cols)):
        E = np.zeros((d, d))
        E[i, j] = E[j, i] = 1.0
        images[:, index] = H.T @ E @ v
    return len(rows) - int(np.linalg.matrix_rank(images))


def invariant_problem(rng: np.random.Generator) -> Problem:
    """Interior reference with a non-zero covariance error in the Corollary 2 kernel."""
    d, m = config.THEORY_DIMENSION, config.THEORY_INSTRUMENTS
    base = random_problem(rng, FREE)
    C, s, H, P = base.covariance, base.s, base.H, base.P
    h = np.linalg.solve(H.T @ C @ H + P, -H.T @ C @ s)
    v = s + H @ h
    # Columns spanning the orthogonal complement of both range(H) and v.
    basis = np.linalg.svd(np.column_stack([H, v]))[0][:, m + 1:]
    weights = rng.normal(size=(d - m - 1, d - m - 1))
    E = basis @ (weights + weights.T) @ basis.T
    # Half of the smallest eigenvalue keeps C + E positive semidefinite.
    E *= 0.5 * np.linalg.eigvalsh(C)[0] / np.abs(np.linalg.eigvalsh(E)).max()
    return Problem(C, C + E, s, H, P, base.G, base.k)


def counterexample() -> dict[str, float]:
    """All quantities of the Section 4.3 counterexample."""
    C = np.array([[2.0, 1.0], [1.0, 1.0]])
    s, H = np.array([1.0, 0.0]), np.array([[0.0], [1.0]])
    P = np.array([[0.1]])
    maps = {"A": np.array([[1.0, 0.0], [0.5, 0.0]]), "B": np.array([[0.0, 1.0], [0.0, 1.0]])}
    limit = config.POSITION_LIMIT
    full = hedging.box_qp(H.T @ C @ H + P, H.T @ C @ s, limit)[:, 0]
    out = {"h_Full": full[0]}
    for name, M in maps.items():
        candidate = M @ C @ M.T
        residual = (np.eye(2) - M) @ C @ (np.eye(2) - M).T
        h = hedging.box_qp(H.T @ candidate @ H + P, H.T @ candidate @ s, limit)[:, 0]
        v = s + H @ h
        out[f"squared error {name}"] = np.trace(residual)
        out[f"orthogonality |K| {name}"] = np.abs(M @ C @ (np.eye(2) - M).T).max()
        out[f"target variance {name}"] = s @ candidate @ s
        out[f"target-instrument covariance {name}"] = (H.T @ candidate @ s)[0]
        out[f"instrument variance {name}"] = (H.T @ candidate @ H)[0, 0]
        out[f"h_{name}"] = h[0]
        out[f"hedged variance {name}"] = v @ C @ v
    E = maps["A"] @ C @ maps["A"].T - C
    residual_a = -E  # orthogonal residuals: Cov(epsilon) = C - C_rec
    v_full, v_a = s + H @ full, s + H[:, 0] * out["h_A"]
    A_C = (H.T @ C @ H + P)[0, 0]
    delta = out["h_A"] - full[0]
    r_c = A_C * full[0] + (H.T @ C @ s)[0]
    out["g (A)"] = (H.T @ E @ v_full)[0]
    out["delta h (A)"] = delta
    out["regret (A)"] = A_C * delta**2 + 2 * r_c * delta
    out["certificate (A)"] = (H.T @ E @ v_a)[0] ** 2 / A_C
    out["residual variance of A at h_Full"] = v_full @ residual_a @ v_full
    out["residual variance of A at h_A"] = v_a @ residual_a @ v_a
    return {name: float(value) for name, value in out.items()}
