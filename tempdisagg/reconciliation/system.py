"""Reconciliation of a system of series under linear links, bounds and benchmarks.

Problem
-------
``S`` series have been disaggregated individually. Their preliminary estimates
``p_s`` must be adjusted to satisfy, at the same time,

* the constraints of every fit, ``C_s y_s = a_s`` (benchmarks with their own
  weights, intermediate benchmarks, known values);
* *links* between series in each period, ``lower_t <= sum_s w_{s,t} y_{s,t} <=
  upper_t``: a national total, a hierarchy of several levels, crossed
  groupings, or a component that cannot exceed another;
* *inequalities* over the periods of one series, and bounds on single values.

The adjusted system is the closest one in the Denton metric,

    minimise  sum_s || D_h W_s (y_s - p_s) ||^2,

``W_s = I`` (additive) or ``diag(1/p_s)`` (proportional); ``D_h`` the identity
(``h = 0``) or the first difference (``h = 1``, movement preservation). All
constraints are imposed simultaneously: adjusting one level or one bound at a
time would break the others. See :mod:`tempdisagg.core.system` for the solver.

Rows of fitted models
---------------------
:meth:`SystemReconciler.reconcile_results` takes ``C_s`` and ``a_s`` from each fit,
exactly as used in the estimation. No row is rebuilt from the conversion rule,
and the series may have different rules. Artificial padding targets are not
information and are left out (status ``"excluded"``).

The variables of a series are its output periods plus the completed periods
that a retained row refers to; links and bounds also apply in such periods.
All periods of the system are returned in ``full_values``.

Reference: Di Fonzo, T. and Marini, M. (2011). Simultaneous and two-step
reconciliation of systems of time series: methodological and practical issues.
Journal of the Royal Statistical Society C, 60(2), 143-164.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TypeAlias

import numpy as np
import pandas as pd
from scipy import sparse

from tempdisagg.core.data import RowKind
from tempdisagg.core.system import ConstraintRows, QuadraticSolution, solve_adjustment
from tempdisagg.exceptions import InputValidationError
from tempdisagg.results import DisaggregationResult

#: ``kind`` of the rows that link series.
LINK_KIND: str = "link"
#: ``kind`` of inequalities over the periods of one series and of simple bounds.
INEQUALITY_KIND: str = "inequality"
BOUND_KIND: str = "bound"

#: A number for every period, or a series by period (missing: not constrained).
PeriodValues: TypeAlias = "float | pd.Series"


class AdjustmentCriterion(str, Enum):
    """Scale in which adjustments are penalised."""

    ADDITIVE = "additive"
    PROPORTIONAL = "proportional"


@dataclass(frozen=True)
class SystemResult:
    """Reconciled system.

    Attributes
    ----------
    values : pd.DataFrame
        Reconciled high-frequency series (columns: series).
    preliminary : pd.DataFrame
        Step-one estimates.
    temporal_error : float
        Largest violation of the series' own constraints (targets, known values
        and other rows of the fits).
    contemporaneous_error : float
        Largest violation of the links between series.
    redundant_rows : int
        Rows removed because they are implied by the others.
    constraints : pd.DataFrame
        One row per constraint: ``series``, ``label``, ``kind`` (``target``,
        ``constraint``, ``padding``, ``link``, ``inequality`` or ``bound``),
        ``lower``, ``upper``, ``residual`` (violation computed with the original
        coefficients) and ``status`` (``retained`` or ``redundant`` for
        equalities, ``active`` or ``inactive`` for inequalities, ``excluded``).
    iterations : int
        Interior-point iterations; 0 if no inequality was binding.
    full_values : pd.DataFrame
        ``values`` plus the completed periods that take part in a constraint
        (NaN where a series has no such period).
    """

    values: pd.DataFrame
    preliminary: pd.DataFrame
    temporal_error: float
    contemporaneous_error: float
    redundant_rows: int
    constraints: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)
    full_values: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)
    iterations: int = 0

    @property
    def adjustments(self) -> pd.DataFrame:
        """``values - preliminary``."""
        return self.values - self.preliminary

    def adjustment_summary(self) -> pd.DataFrame:
        """Size and distribution of the adjustments of each series.

        ``mean_abs``, ``max_abs`` and quantiles of ``|adjustment|``, the mean
        absolute adjustment in % of the mean absolute preliminary value, and
        ``share``, the part of the total absolute adjustment that falls on the
        series.
        """
        size = self.adjustments.abs()
        level = self.preliminary.abs().mean()
        return pd.DataFrame({
            "mean_abs": size.mean(), "median_abs": size.median(),
            "p90_abs": size.quantile(0.9), "max_abs": size.max(),
            "mean_abs_%": 100 * size.mean() / level.where(level > 0),
            "share": size.sum() / size.sum().sum() if size.sum().sum() > 0 else 0.0,
        })


@dataclass(frozen=True)
class SeriesLink:
    """Relation between series in each period: ``lower <= sum_s w_s y_s <= upper``.

    Parameters
    ----------
    weights : mapping of str to float or pd.Series
        Coefficient of each series; a Series gives one per period (e.g. price
        weights). Series not named do not take part.
    value : float or pd.Series, optional
        Exact value of the combination. A Series constrains only its observed
        periods. Exclusive with ``lower`` and ``upper``.
    lower, upper : float or pd.Series, optional
        Bounds of the combination.
    label : str, default "link"

    Examples
    --------
    National total of three regions: ``SeriesLink({"a": 1, "b": 1, "c": 1}, total)``.
    A numerator below its denominator: ``SeriesLink({"num": 1, "den": -1}, upper=0)``.
    """

    weights: Mapping[str, PeriodValues]
    value: PeriodValues | None = None
    lower: PeriodValues | None = None
    upper: PeriodValues | None = None
    label: str = "link"

    def __post_init__(self) -> None:
        if not self.weights:
            raise InputValidationError(f"{self.label}: at least one series is required.")
        if (self.value is None) == (self.lower is None and self.upper is None):
            raise InputValidationError(f"{self.label}: give either value, or lower and/or upper.")


@dataclass(frozen=True)
class SeriesInequality:
    """Bound on a combination of periods: ``lower <= sum_t c_t y_{s,t} <= upper``.

    Parameters
    ----------
    series : str
    coefficients : pd.Series
        Weights by high-frequency label.
    lower, upper : float, optional
    label : str, default "inequality"
    """

    series: str
    coefficients: pd.Series
    lower: float = -np.inf
    upper: float = np.inf
    label: str = "inequality"

    def __post_init__(self) -> None:
        weights = self.coefficients.to_numpy(dtype=float)
        if weights.size == 0 or not np.all(np.isfinite(weights)) or not np.any(weights):
            raise InputValidationError(
                f"{self.label}: coefficients must be finite and not all zero.")
        if np.isnan(self.lower) or np.isnan(self.upper) or self.lower > self.upper \
                or (np.isinf(self.lower) and np.isinf(self.upper)):
            raise InputValidationError(f"{self.label}: needs lower <= upper, at least one finite.")


def hierarchy_links(groups: Mapping[str, Sequence[str]]) -> list[SeriesLink]:
    """Links ``parent = sum of its children`` for hierarchies and crossed groupings.

    ``groups`` maps each aggregate to its components. Aggregates can be
    components of others (several levels), and a series can belong to several
    aggregates (crossed groupings, e.g. region and sector). Every name must be a
    series of the system.

    Examples
    --------
    >>> links = hierarchy_links({"north": ["a", "b"], "country": ["north", "c"]})
    >>> [link.label for link in links]
    ['north', 'country']
    """
    links = []
    for parent, children in groups.items():
        if not children or parent in children or len(set(children)) != len(children):
            raise InputValidationError(
                f"'{parent}' needs a non-empty list of distinct components other than itself.")
        links.append(SeriesLink({parent: -1.0, **dict.fromkeys(children, 1.0)}, value=0.0,
                                label=parent))
    return links


@dataclass(frozen=True)
class _SeriesBlock:
    """One series of the system: its variables and its own constraint rows."""

    name: object
    grid: pd.Index
    preliminary: np.ndarray
    matrix: np.ndarray
    values: np.ndarray
    labels: tuple[str, ...]
    kinds: tuple[str, ...]
    excluded: tuple[tuple[str, float], ...] = ()


class SystemReconciler:
    """Adjust a system of series to satisfy all their constraints at once.

    Parameters
    ----------
    criterion : {"proportional", "additive"}, default "proportional"
        Proportional adjustments need non-zero preliminary estimates.
    h : {0, 1}, default 1
        0 minimises the size of the adjustments; 1 preserves their movement.
    """

    def __init__(self, criterion: AdjustmentCriterion | str = AdjustmentCriterion.PROPORTIONAL,
                 h: int = 1) -> None:
        try:
            self.criterion = AdjustmentCriterion(criterion)
        except ValueError as exc:
            raise InputValidationError(str(exc)) from exc
        if h not in (0, 1) or isinstance(h, bool):
            raise InputValidationError("h must be 0 or 1.")
        self.h = int(h)

    def reconcile_results(
        self,
        results: Mapping[str, DisaggregationResult],
        links: Sequence[SeriesLink] = (),
        inequalities: Sequence[SeriesInequality] = (),
        lower: PeriodValues | Mapping[str, PeriodValues] | None = None,
        upper: PeriodValues | Mapping[str, PeriodValues] | None = None,
    ) -> SystemResult:
        """Reconcile fitted models.

        Parameters
        ----------
        results : mapping of str to DisaggregationResult
            All results must return the same high-frequency periods. Their
            observed targets and additional constraints are preserved.
        links : sequence of SeriesLink
            Relations between series (see :func:`hierarchy_links`).
        inequalities : sequence of SeriesInequality
            Bounds on combinations of periods of one series.
        lower, upper : float, pd.Series or mapping by series, optional
            Bounds on every value, e.g. ``lower=0``.

        Raises
        ------
        InfeasibleConstraintError
            If the constraints contradict each other; the message names them.
        """
        if not results:
            raise InputValidationError("At least one result is required.")
        output = self._common_output(results)
        blocks = [self._block_from_result(name, result) for name, result in results.items()]
        return self._solve(blocks, output, links, inequalities, lower, upper)

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    @staticmethod
    def _common_output(results: Mapping[str, DisaggregationResult]) -> pd.Index:
        """High-frequency periods returned by every result."""
        reference_name, reference = next(iter(results.items()))
        output = reference.values.index
        for name, result in results.items():
            different = output.symmetric_difference(result.values.index)
            if len(different):
                raise InputValidationError(
                    "All results must return the same high-frequency periods; "
                    f"'{reference_name}' and '{name}' differ in {len(different)}, e.g. "
                    f"{', '.join(str(x) for x in different[:5])}. Fit them on a common sample.")
        return output

    @staticmethod
    def _block_from_result(name: str, result: DisaggregationResult) -> _SeriesBlock:
        """Take the rows of the fit, restricted to the periods they involve."""
        data = result.data
        kept = np.asarray(data.row_kind != RowKind.PADDING.value)
        involved = ~data.artificial_high | np.any(data.aggregation_matrix[kept] != 0, axis=0)
        first, last = np.flatnonzero(involved)[[0, -1]]
        window = slice(first, last + 1)  # contiguous, as differences require
        labels = [str(label) for label in data.low_index]
        return _SeriesBlock(
            name=name,
            grid=data.high_index[window],
            preliminary=result.full_values.to_numpy(dtype=float)[window],
            matrix=data.aggregation_matrix[kept][:, window],
            values=data.y_low[kept],
            labels=tuple(label for label, k in zip(labels, kept, strict=True) if k),
            kinds=tuple(str(kind) for kind in data.row_kind[kept]),
            excluded=tuple((labels[i], float(data.y_low[i])) for i in np.flatnonzero(~kept)),
        )

    # ------------------------------------------------------------------
    # System
    # ------------------------------------------------------------------
    def _solve(
        self, blocks: Sequence[_SeriesBlock], output: pd.Index, links: Sequence[SeriesLink],
        inequalities: Sequence[SeriesInequality] = (),
        lower: PeriodValues | Mapping[str, PeriodValues] | None = None,
        upper: PeriodValues | Mapping[str, PeriodValues] | None = None,
    ) -> SystemResult:
        offsets = np.concatenate([[0], np.cumsum([len(b.grid) for b in blocks])])
        p = np.concatenate([b.preliminary for b in blocks])
        rows = ConstraintRows.stack([
            *(self._link_rows(blocks, offsets, link) for link in links),
            self._own_rows(blocks),
            *(self._inequality_row(blocks, offsets, item) for item in inequalities),
            self._bound_rows(blocks, lower, upper)])
        operator = sparse.block_diag([self._difference(b.preliminary) for b in blocks],
                                     format="csr")
        solution = solve_adjustment(
            p, operator.T @ operator, rows,
            scale=np.abs(p) if self.criterion is AdjustmentCriterion.PROPORTIONAL else None,
            null_space=self._null_space(blocks))

        def frame(vector: np.ndarray) -> pd.DataFrame:
            return pd.DataFrame({
                b.name: pd.Series(vector[offsets[s]:offsets[s + 1]], index=b.grid)
                for s, b in enumerate(blocks)})

        full = frame(solution.values)
        table = self._constraint_table(blocks, rows, solution)
        errors = table["residual"].abs()

        def largest(kinds: tuple[str, ...]) -> float:
            chosen = errors[table["kind"].isin(kinds)]
            return float(chosen.max()) if len(chosen) else 0.0

        return SystemResult(
            values=full.reindex(output),
            preliminary=frame(p).reindex(output),
            temporal_error=largest((RowKind.TARGET.value, RowKind.CONSTRAINT.value,
                                    INEQUALITY_KIND)),
            contemporaneous_error=largest((LINK_KIND,)),
            redundant_rows=int(solution.redundant.sum()),
            constraints=table, full_values=full, iterations=solution.iterations)

    def _difference(self, p: np.ndarray) -> sparse.csr_matrix:
        """``D_h W`` for one series."""
        n = p.size
        operator = sparse.eye(n, format="csr")
        if self.h == 1:
            operator = (sparse.eye(n, format="csr") - sparse.eye(n, k=-1, format="csr"))[1:]
        if self.criterion is AdjustmentCriterion.PROPORTIONAL:
            if np.any(p == 0):
                raise InputValidationError(
                    "The proportional criterion requires non-zero preliminary estimates; "
                    "use criterion='additive'.")
            operator = operator @ sparse.diags(1.0 / p)
        return sparse.csr_matrix(operator)

    def _null_space(self, blocks: Sequence[_SeriesBlock]) -> sparse.spmatrix | None:
        """Return the adjustments not penalised: one level per series if h=1."""
        if self.h == 0:
            return None
        proportional = self.criterion is AdjustmentCriterion.PROPORTIONAL
        return sparse.block_diag([
            sparse.csr_matrix((b.preliminary if proportional
                               else np.ones(b.preliminary.size)).reshape(-1, 1))
            for b in blocks], format="csr")

    # ------------------------------------------------------------------
    # Rows
    # ------------------------------------------------------------------
    @staticmethod
    def _link_rows(blocks: Sequence[_SeriesBlock], offsets: np.ndarray, link: SeriesLink
                   ) -> ConstraintRows:
        """One row per period that all the linked series have."""
        names = {b.name: s for s, b in enumerate(blocks)}
        unknown = [name for name in link.weights if name not in names]
        if unknown:
            raise InputValidationError(f"{link.label}: unknown series {unknown}.")
        members = [names[name] for name in link.weights]
        periods = blocks[members[0]].grid
        for s in members[1:]:
            periods = periods[periods.isin(blocks[s].grid)]
        if link.value is not None:
            low = high = _by_period(link.value, periods, f"{link.label}: value", np.nan)
            used = ~np.isnan(low)
        else:
            low = _by_period(link.lower, periods, f"{link.label}: lower", -np.inf)
            high = _by_period(link.upper, periods, f"{link.label}: upper", np.inf)
            used = np.isfinite(low) | np.isfinite(high)
        weights = np.vstack([_by_period(w, periods, f"{link.label}: weights", np.nan)
                             for w in link.weights.values()])
        if np.isnan(weights[:, used]).any():
            raise InputValidationError(f"{link.label}: weights are missing in some periods.")
        if np.any(low[used] > high[used]):
            raise InputValidationError(f"{link.label}: lower exceeds upper.")
        columns = np.vstack([offsets[s] + blocks[s].grid.get_indexer(periods) for s in members])
        m = int(used.sum())
        matrix = sparse.csr_matrix(
            (weights[:, used].T.ravel(), columns[:, used].T.ravel(),
             np.arange(m + 1) * len(members)), shape=(m, offsets[-1]))
        return ConstraintRows(matrix, low[used], high[used],
                              tuple(f"{link.label}[{x}]" for x in periods[used]),
                              (LINK_KIND,) * m)

    @staticmethod
    def _own_rows(blocks: Sequence[_SeriesBlock]) -> ConstraintRows:
        """Block-diagonal rows ``C_s y_s = a_s``."""
        return ConstraintRows.equalities(
            sparse.block_diag([sparse.csr_matrix(b.matrix) for b in blocks], format="csr"),
            np.concatenate([b.values for b in blocks]),
            [f"{b.name}: {label}" for b in blocks for label in b.labels],
            [kind for b in blocks for kind in b.kinds])

    @staticmethod
    def _inequality_row(blocks: Sequence[_SeriesBlock], offsets: np.ndarray,
                        item: SeriesInequality) -> ConstraintRows:
        position = {b.name: s for s, b in enumerate(blocks)}
        if item.series not in position:
            raise InputValidationError(f"{item.label}: unknown series '{item.series}'.")
        s = position[item.series]
        columns = blocks[s].grid.get_indexer(item.coefficients.index)
        if np.any(columns < 0):
            missing = item.coefficients.index[columns < 0]
            raise InputValidationError(
                f"{item.label}: {missing[0]} is not a high-frequency period of '{item.series}'.")
        weights = item.coefficients.to_numpy(dtype=float)
        matrix = sparse.csr_matrix(
            (weights, (np.zeros(weights.size, dtype=int), offsets[s] + columns)),
            shape=(1, offsets[-1]))
        return ConstraintRows(matrix, np.array([float(item.lower)]),
                              np.array([float(item.upper)]),
                              (f"{item.series}: {item.label}",), (INEQUALITY_KIND,))

    @staticmethod
    def _bound_rows(blocks: Sequence[_SeriesBlock],
                    lower: PeriodValues | Mapping[str, PeriodValues] | None,
                    upper: PeriodValues | Mapping[str, PeriodValues] | None) -> ConstraintRows:
        """Bounds on single values, one row per bounded variable."""
        names = [b.name for b in blocks]
        for bound in (lower, upper):
            if isinstance(bound, Mapping) and set(bound) - set(names):
                raise InputValidationError(
                    f"Bounds for unknown series {sorted(set(bound) - set(names))}.")

        def side(bound: object, name: object, grid: pd.Index, default: float) -> np.ndarray:
            chosen = bound.get(name) if isinstance(bound, Mapping) else bound
            return _by_period(chosen, grid, f"bound of {name}", default)

        low = np.concatenate([side(lower, b.name, b.grid, -np.inf) for b in blocks])
        high = np.concatenate([side(upper, b.name, b.grid, np.inf) for b in blocks])
        if np.any(low > high):
            raise InputValidationError("A lower bound exceeds its upper bound.")
        used = np.flatnonzero(np.isfinite(low) | np.isfinite(high))
        labels = [f"{b.name}: bound[{x}]" for b in blocks for x in b.grid] if used.size else []
        return ConstraintRows(sparse.eye(low.size, format="csr")[used], low[used], high[used],
                              tuple(labels[i] for i in used), (BOUND_KIND,) * used.size)

    @staticmethod
    def _constraint_table(blocks: Sequence[_SeriesBlock], rows: ConstraintRows,
                          solution: QuadraticSolution) -> pd.DataFrame:
        own = [b.name for b in blocks for _ in b.labels]
        first_own = next((i for i, kind in enumerate(rows.kinds) if kind != LINK_KIND),
                         len(rows.kinds))
        series: list[object] = [None] * first_own + own
        series += [next(b.name for b in blocks if label.startswith(f"{b.name}: "))
                   for label in rows.labels[len(series):]]
        equality = rows.is_equality
        status = np.where(equality, np.where(solution.redundant, "redundant", "retained"),
                          np.where(solution.active, "active", "inactive"))
        table = pd.DataFrame({
            "series": pd.Series(series, dtype=object), "label": rows.labels, "kind": rows.kinds,
            "lower": rows.lower, "upper": rows.upper,
            "residual": rows.residuals(solution.values), "status": status})
        excluded = [
            {"series": b.name, "label": f"{b.name}: {label}", "kind": RowKind.PADDING.value,
             "lower": value, "upper": value, "residual": np.nan, "status": "excluded"}
            for b in blocks for label, value in b.excluded]
        if excluded:
            table = pd.concat([table, pd.DataFrame(excluded)], ignore_index=True)
        return table


def _by_period(value: object, periods: pd.Index, name: str, default: float) -> np.ndarray:
    """Expand a scalar or align a Series; missing periods take ``default``."""
    if value is None:
        return np.full(len(periods), default)
    if isinstance(value, pd.Series):
        if not value.index.is_unique:
            raise InputValidationError(f"{name} must have unique labels.")
        aligned = value.astype(float).reindex(periods).to_numpy(dtype=float)
        return np.where(np.isnan(aligned), default, aligned)
    number = float(value)  # type: ignore[arg-type]
    if np.isnan(number):
        raise InputValidationError(f"{name} is NaN.")
    return np.full(len(periods), number)
