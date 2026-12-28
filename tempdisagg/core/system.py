"""Sparse systems of linear constraints and quadratic adjustment under them.

This module is the common engine of the reconcilers. It solves

    minimise   1/2 (y - p)' P (y - p)
    subject to A y = b,   lower <= G y <= upper,

where ``p`` is a preliminary estimate and ``P`` a positive semidefinite
penalty. Every constraint row carries a label and a kind, so redundancy,
contradictions and residuals are reported in the terms of the caller.

Equalities
    Dependent rows are found within each connected component of the constraint
    graph (rows sharing variables), by Gram-Schmidt with reorthogonalisation in
    the given priority order. A dependent row is dropped if its value is the
    implied one and is a contradiction otherwise. The KKT system of the
    remaining rows is solved by sparse LU.

Inequalities
    Only needed when the equality solution violates one. Feasibility is
    established first by linear programming (HiGHS), which measures the
    smallest violation any solution must incur. The quadratic programme is then
    solved by a primal-dual interior-point method (Mehrotra, 1992) and
    *polished*: with the active set fixed, the equality-constrained problem is
    solved exactly and accepted only if it satisfies the optimality conditions.

Residuals are always computed with the original rows, not with scaled ones.

Reference: Mehrotra, S. (1992). On the implementation of a primal-dual interior
point method. SIAM Journal on Optimization, 2(4), 575-601.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from tempdisagg.exceptions import InfeasibleConstraintError, NumericalError

#: Relative tolerance of the linear-dependence test.
DEPENDENCE_TOLERANCE: float = 1e-10
#: Tolerance of consistency and residual checks, relative to the size of the
#: terms of each row (so it does not depend on the units of the data).
CONSISTENCY_TOLERANCE: float = 1e-8
#: Rounding allowance relative to the largest value of the system.
ROUNDING_TOLERANCE: float = 1e-11
#: Interior-point settings.
MAX_ITERATIONS: int = 100
INTERIOR_TOLERANCE: float = 1e-10
STEP_FRACTION: float = 0.995


@dataclass(frozen=True)
class ConstraintRows:
    """Labelled rows ``lower <= A y <= upper`` (equalities: ``lower == upper``)."""

    matrix: sparse.csr_matrix
    lower: np.ndarray
    upper: np.ndarray
    labels: tuple[str, ...]
    kinds: tuple[str, ...]

    def __post_init__(self) -> None:
        m = self.matrix.shape[0]
        if not (self.lower.size == self.upper.size == len(self.labels) == len(self.kinds) == m):
            raise ValueError("Constraint rows, bounds, labels and kinds differ in length.")

    @classmethod
    def equalities(cls, matrix: sparse.spmatrix, values: np.ndarray, labels: Sequence[str],
                   kinds: Sequence[str]) -> ConstraintRows:
        """Rows ``A y = values``."""
        values = np.asarray(values, dtype=float)
        return cls(sparse.csr_matrix(matrix), values, values, tuple(labels), tuple(kinds))

    @classmethod
    def stack(cls, blocks: Sequence[ConstraintRows]) -> ConstraintRows:
        """Concatenate blocks, keeping their order (the priority order)."""
        return cls(
            sparse.vstack([b.matrix for b in blocks], format="csr"),
            np.concatenate([b.lower for b in blocks]),
            np.concatenate([b.upper for b in blocks]),
            tuple(label for b in blocks for label in b.labels),
            tuple(kind for b in blocks for kind in b.kinds),
        )

    @property
    def is_equality(self) -> np.ndarray:
        """Mask of the equality rows."""
        return np.asarray(self.lower == self.upper)

    def residuals(self, y: np.ndarray) -> np.ndarray:
        """Signed violation per row: zero inside the bounds."""
        value = self.matrix @ y
        return np.where(value > self.upper, value - self.upper,
                        np.where(value < self.lower, value - self.lower, 0.0))

    def tolerances(self, y: np.ndarray) -> np.ndarray:
        """Admissible residual per row, relative to the size of its terms."""
        size = abs(self.matrix) @ np.abs(y)
        for bound in (self.lower, self.upper):
            size = np.maximum(size, np.where(np.isfinite(bound), np.abs(bound), 0.0))
        # Rows whose terms are all (nearly) zero are judged against the system.
        overall = float(np.abs(y).max(initial=0.0))
        return CONSISTENCY_TOLERANCE * size + ROUNDING_TOLERANCE * overall


@dataclass(frozen=True)
class QuadraticSolution:
    """Solution of the adjustment problem.

    Attributes
    ----------
    values : np.ndarray
    redundant : np.ndarray
        Mask of equality rows implied by earlier ones.
    active : np.ndarray
        Mask of inequality rows that hold with equality at the solution.
    iterations : int
        Interior-point iterations (0 if no inequality was binding).
    """

    values: np.ndarray
    redundant: np.ndarray
    active: np.ndarray
    iterations: int = 0


@dataclass
class _Contradiction:
    label: str
    value: float
    implied: float


def independent_equalities(rows: ConstraintRows) -> np.ndarray:
    """Return the mask of independent equality rows, in priority order.

    Raises
    ------
    InfeasibleConstraintError
        If a dependent row contradicts the rows that precede it.
    """
    matrix, values = rows.matrix.tocsr(), rows.lower
    m = matrix.shape[0]
    keep = np.ones(m, dtype=bool)
    if m == 0:
        return keep
    pattern = matrix.copy()
    pattern.data = np.ones_like(pattern.data)
    _, component = connected_components(pattern @ pattern.T, directed=False)
    contradictions: list[_Contradiction] = []
    order = np.argsort(component, kind="stable")
    for members in np.split(order, np.flatnonzero(np.diff(component[order])) + 1):
        block = matrix[members]
        columns = np.unique(block.indices)
        dense = block[:, columns].toarray()
        norms = np.linalg.norm(dense, axis=1)
        basis = np.zeros((min(dense.shape), columns.size))
        rank = 0
        accepted: list[int] = []
        for i, row in enumerate(dense):
            residual = row / norms[i] if norms[i] > 0 else row
            for _ in range(2):  # twice is enough
                residual = residual - (basis[:rank] @ residual) @ basis[:rank]
            size = float(np.linalg.norm(residual))
            if norms[i] > 0 and size > DEPENDENCE_TOLERANCE and rank < basis.shape[0]:
                basis[rank] = residual / size
                rank += 1
                accepted.append(i)
                continue
            keep[members[i]] = False
            value = float(values[members[i]])
            implied, scale = 0.0, abs(value)
            if accepted:
                combination = np.linalg.lstsq(dense[accepted].T, row, rcond=None)[0]
                terms = combination * values[members[accepted]]
                implied = float(terms.sum())
                scale = max(scale, float(np.abs(terms).sum()))
            if abs(implied - value) > CONSISTENCY_TOLERANCE * scale:
                contradictions.append(
                    _Contradiction(rows.labels[members[i]], value, implied))
    if contradictions:
        detail = "; ".join(f"{c.label} is {c.value:.10g} but the others imply {c.implied:.10g}"
                           for c in contradictions[:5])
        more = f" (and {len(contradictions) - 5} more)" if len(contradictions) > 5 else ""
        raise InfeasibleConstraintError(
            f"The constraints contradict each other and do not add up: {detail}{more}.")
    return keep


def solve_adjustment(
    p: np.ndarray,
    penalty: sparse.spmatrix,
    rows: ConstraintRows,
    scale: np.ndarray | None = None,
    null_space: sparse.spmatrix | None = None,
) -> QuadraticSolution:
    """Find the admissible vector closest to ``p`` in the metric ``penalty``.

    Parameters
    ----------
    p : np.ndarray
        Preliminary estimate, shape ``(n,)``.
    penalty : sparse matrix
        Positive semidefinite ``P``, ``(n, n)``.
    rows : ConstraintRows
    scale : np.ndarray, optional
        Positive size of each variable, used only for conditioning.
    null_space : sparse matrix, optional
        Columns spanning the null space of ``P``. The equalities must identify
        it, otherwise the minimiser is not unique.

    Raises
    ------
    InfeasibleConstraintError
        If no vector satisfies all the constraints.
    NumericalError
        If the solution is not unique or fails its residual check.
    """
    size = np.ones(p.size) if scale is None else scale
    equality = rows.is_equality
    eq_index = np.flatnonzero(equality)
    equalities = _subset(rows, eq_index)
    keep = independent_equalities(equalities)
    redundant = np.zeros(len(rows.labels), dtype=bool)
    redundant[eq_index[~keep]] = True

    d_scale = sparse.diags(size)
    hessian = sparse.csc_matrix(d_scale @ penalty @ d_scale)
    mean = float(hessian.diagonal().mean()) if hessian.nnz else 1.0
    hessian = hessian / mean
    a_matrix, a_scale = _scaled(equalities.matrix[keep] @ d_scale)
    # Adjustments are solved for (not levels), so an estimate that already
    # satisfies the constraints is returned unchanged to rounding error.
    a_value = a_scale * (equalities.lower[keep] - equalities.matrix[keep] @ p)
    if null_space is not None and null_space.shape[1]:
        basis, _ = _scaled(sparse.csr_matrix(null_space).T)
        image = (a_matrix @ sparse.diags(1.0 / size) @ basis.T).toarray()
        if np.linalg.matrix_rank(image, tol=1e-9 * max(1.0, np.abs(image).max(initial=0.0))) \
                < null_space.shape[1]:
            raise NumericalError(
                "The constraints do not identify the adjustments: with h=1 the level of every "
                "series needs at least one constraint (a target or a total).")

    step = _solve_kkt(hessian, a_matrix, np.zeros(p.size), a_value)
    values = p + size * step
    active = np.zeros(len(rows.labels), dtype=bool)
    iterations = 0
    ineq_index = np.flatnonzero(~equality)
    if ineq_index.size:
        bounds = _subset(rows, ineq_index)
        if np.any(np.abs(bounds.residuals(values)) > 0):
            step, binding, iterations = _solve_inequalities(
                p, size, hessian, a_matrix, a_value, bounds, step)
            values = p + size * step
            active[ineq_index[binding]] = True
            values = _snap_simple_bounds(values, bounds, binding)

    residual = np.abs(rows.residuals(values))
    if not np.all(np.isfinite(values)) or np.any(residual > rows.tolerances(values)):
        worst = int(np.argmax(np.where(np.isfinite(residual), residual, np.inf)))
        raise NumericalError(
            f"The adjustment left a residual of {residual[worst]:.3g} in '{rows.labels[worst]}'; "
            "the system is numerically singular.")
    return QuadraticSolution(values, redundant, active, iterations)


# ----------------------------------------------------------------------
# Linear algebra
# ----------------------------------------------------------------------
def _subset(rows: ConstraintRows, index: np.ndarray) -> ConstraintRows:
    return ConstraintRows(rows.matrix[index], rows.lower[index], rows.upper[index],
                          tuple(rows.labels[i] for i in index),
                          tuple(rows.kinds[i] for i in index))


def _scaled(matrix: sparse.spmatrix) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Scale rows to unit norm; return the matrix and the factors."""
    csr = sparse.csr_matrix(matrix)
    norms = np.sqrt(np.asarray(csr.multiply(csr).sum(axis=1)).ravel())
    factors = np.divide(1.0, norms, out=np.ones_like(norms), where=norms > 0)
    return sparse.csr_matrix(sparse.diags(factors) @ csr), factors


def _solve_kkt(hessian: sparse.spmatrix, a_matrix: sparse.spmatrix, gradient: np.ndarray,
               a_value: np.ndarray) -> np.ndarray:
    """Minimise ``1/2 x'Hx + gradient'x`` subject to ``A x = a_value``."""
    kkt = sparse.bmat([[hessian, a_matrix.T],
                       [a_matrix, sparse.csr_matrix((a_matrix.shape[0],) * 2)]], format="csc")
    rhs = np.concatenate([-gradient, a_value])
    try:
        factor = splu(kkt)
    except RuntimeError as exc:
        raise NumericalError("The adjustment system is singular.") from exc
    solution = factor.solve(rhs)
    refined = solution + factor.solve(rhs - kkt @ solution)
    return np.asarray(refined[: hessian.shape[0]])


# ----------------------------------------------------------------------
# Inequalities
# ----------------------------------------------------------------------
def _solve_inequalities(
    p: np.ndarray, size: np.ndarray, hessian: sparse.spmatrix, a_matrix: sparse.csr_matrix,
    a_value: np.ndarray, bounds: ConstraintRows, start: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Solve the inequality problem in scaled adjustments ``x`` (``y = p + size x``)."""
    g_rows, g_scale = _scaled(bounds.matrix @ sparse.diags(size))
    centre = bounds.matrix @ p
    has_upper, has_lower = np.isfinite(bounds.upper), np.isfinite(bounds.lower)
    g_matrix = sparse.vstack([g_rows[has_upper], -g_rows[has_lower]], format="csr")
    h = np.concatenate([(g_scale * (bounds.upper - centre))[has_upper],
                        (-g_scale * (bounds.lower - centre))[has_lower]])
    owner = np.concatenate([np.flatnonzero(has_upper), np.flatnonzero(has_lower)])
    unit = max(float(np.abs(start).max(initial=0.0)), float(np.abs(a_value).max(initial=0.0)),
               float(np.maximum(-h, 0.0).max(initial=0.0)))
    _check_feasible(a_matrix, a_value / unit, g_matrix, h / unit, owner, bounds)
    x, z, iterations = _interior_point(hessian, a_matrix, a_value / unit, g_matrix, h / unit,
                                       start / unit)
    slack = h / unit - g_matrix @ x
    x, active = _polish(hessian, a_matrix, a_value / unit, g_matrix, h / unit, x, z > slack)
    binding = np.zeros(len(bounds.labels), dtype=bool)
    binding[owner[active]] = True
    return x * unit, binding, iterations


def _check_feasible(a_matrix: sparse.csr_matrix, a_value: np.ndarray, g_matrix: sparse.csr_matrix,
                    h: np.ndarray, owner: np.ndarray, bounds: ConstraintRows) -> None:
    """Raise if no point satisfies everything, naming the rows in conflict.

    Minimises the total violation of the inequalities under the equalities.
    """
    n, m = g_matrix.shape[1], g_matrix.shape[0]
    outcome = linprog(
        np.concatenate([np.zeros(n), np.ones(m)]),
        A_ub=sparse.hstack([g_matrix, -sparse.eye(m)], format="csr"), b_ub=h,
        A_eq=sparse.hstack([a_matrix, sparse.csr_matrix((a_matrix.shape[0], m))], format="csr")
        if a_matrix.shape[0] else None,
        b_eq=a_value if a_matrix.shape[0] else None,
        bounds=[(None, None)] * n + [(0, None)] * m, method="highs")
    if outcome.status != 0:
        raise NumericalError(f"The feasibility check failed: {outcome.message}")
    violation = outcome.x[n:]
    if violation.sum() > 1e-6:
        worst = np.argsort(-violation)[:5]
        names = ", ".join(dict.fromkeys(bounds.labels[owner[i]] for i in worst
                                        if violation[i] > 1e-7))
        raise InfeasibleConstraintError(
            f"No solution satisfies the equalities and the bounds together: at least {names} "
            "must be violated.")


def _interior_point(hessian: sparse.spmatrix, a_matrix: sparse.csr_matrix, a_value: np.ndarray,
                    g_matrix: sparse.csr_matrix, h: np.ndarray, x: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray, int]:
    """Mehrotra predictor-corrector for ``min 1/2 x'Hx, Ax=a, Gx<=h``."""
    n, me, mi = x.size, a_matrix.shape[0], h.size
    s = np.maximum(h - g_matrix @ x, 1.0)
    z = np.ones(mi)
    nu = np.zeros(me)
    empty = sparse.csr_matrix((me, mi))
    for iteration in range(1, MAX_ITERATIONS + 1):
        r_dual = hessian @ x + a_matrix.T @ nu + g_matrix.T @ z
        r_eq = a_matrix @ x - a_value
        r_in = g_matrix @ x + s - h
        mu = float(s @ z) / mi
        worst = max(np.abs(r_dual).max(initial=0.0), np.abs(r_eq).max(initial=0.0),
                    np.abs(r_in).max(initial=0.0), mu)
        if worst < INTERIOR_TOLERANCE:
            return x, z, iteration - 1
        kkt = sparse.bmat([[hessian + 1e-13 * sparse.eye(n), a_matrix.T, g_matrix.T],
                           [a_matrix, -1e-13 * sparse.eye(me), empty],
                           [g_matrix, empty.T, -sparse.diags(s / z)]], format="csc")
        factor = splu(kkt)

        def direction(complement: np.ndarray, factor=factor, r_dual=r_dual, r_eq=r_eq,
                      r_in=r_in, s=s, z=z) -> tuple[np.ndarray, ...]:
            solution = factor.solve(np.concatenate([-r_dual, -r_eq, -r_in + complement / z]))
            dz = solution[n + me:]
            return solution[:n], solution[n:n + me], -(complement + s * dz) / z, dz

        *_, ds, dz = direction(s * z)
        alpha = min(_step_length(s, ds), _step_length(z, dz))
        centred = float((s + alpha * ds) @ (z + alpha * dz)) / mi
        sigma = (centred / mu) ** 3
        dx, dnu, ds, dz = direction(s * z + ds * dz - sigma * mu)
        alpha = min(1.0, STEP_FRACTION * min(_step_length(s, ds, np.inf),
                                             _step_length(z, dz, np.inf)))
        x, nu, s, z = x + alpha * dx, nu + alpha * dnu, s + alpha * ds, z + alpha * dz
    if worst < 1e-7:  # accurate enough for the polishing step to certify
        return x, z, MAX_ITERATIONS
    raise NumericalError("The interior-point method did not converge.")


def _step_length(value: np.ndarray, change: np.ndarray, limit: float = 1.0) -> float:
    decreasing = change < 0
    if not decreasing.any():
        return limit
    return min(limit, float(np.min(-value[decreasing] / change[decreasing])))


def _polish(hessian: sparse.spmatrix, a_matrix: sparse.csr_matrix, a_value: np.ndarray,
            g_matrix: sparse.csr_matrix, h: np.ndarray, x: np.ndarray, active: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray]:
    """Re-solve exactly on the active set; keep the iterate if that fails its check."""
    index = np.flatnonzero(active)
    if index.size == 0:
        return x, active
    stacked = ConstraintRows.equalities(
        sparse.vstack([a_matrix, g_matrix[index]], format="csr"),
        np.concatenate([a_value, h[index]]), [""] * (a_value.size + index.size),
        [""] * (a_value.size + index.size))
    try:
        keep = independent_equalities(stacked)
        candidate = _solve_kkt(hessian, stacked.matrix[keep], np.zeros(x.size),
                               stacked.lower[keep])
    except (InfeasibleConstraintError, NumericalError):
        return x, active

    def objective(point: np.ndarray) -> float:
        return 0.5 * float(point @ (hessian @ point))

    # The iterate is optimal to INTERIOR_TOLERANCE, so an admissible point that is
    # no worse is optimal too, and it satisfies the active rows exactly.
    admissible = np.all(g_matrix @ candidate - h <= 1e-10)
    if admissible and objective(candidate) <= objective(x) + 1e-9 * (1.0 + objective(x)):
        return candidate, active
    return x, active


def _snap_simple_bounds(values: np.ndarray, bounds: ConstraintRows, binding: np.ndarray
                        ) -> np.ndarray:
    """Place variables exactly on their own active bound (e.g. zero, not -1e-17)."""
    snapped = values.copy()
    matrix = bounds.matrix
    single = np.flatnonzero(np.diff(matrix.indptr) == 1)
    for row in single:
        column, weight = matrix.indices[matrix.indptr[row]], matrix.data[matrix.indptr[row]]
        value = weight * snapped[column]
        if binding[row] or value < bounds.lower[row] or value > bounds.upper[row]:
            nearest = min((bounds.lower[row], bounds.upper[row]), key=lambda b: abs(value - b))
            snapped[column] = nearest / weight
    return snapped
