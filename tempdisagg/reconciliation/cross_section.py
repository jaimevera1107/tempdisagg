"""Cross-sectional reconciliation of a system of disaggregated series.

Problem
-------
``S`` series (e.g. departments) have been disaggregated individually and
satisfy their own temporal constraints ``C_s y_s = a_s``. A high-frequency
total ``z`` (e.g. the national series) must also hold:
``sum_s y_{s,t} = z_t`` for every period. Individually consistent estimates
generally violate it.

Method (two-step reconciliation; Di Fonzo and Marini, 2011)
-----------------------------------------------------------
Keep the preliminary estimates ``p_s`` from step one and find the closest
system satisfying **both** sets of constraints:

    minimise  sum_s || D_h W_s (y_s - p_s) ||^2
    subject to  C_s y_s = a_s  (all s),   sum_s y_s = z,

with ``W_s = I`` (additive) or ``diag(1/p_s)`` (proportional, preserves
relative movements and keeps zero estimates fixed), and ``D_h`` the identity
(``h = 0``, minimal adjustments) or the first difference without initial
condition (``h = 1``, movement preservation, multivariate Denton-Cholette).

Constraints of fitted models
----------------------------
:meth:`CrossSectionalReconciler.reconcile_results` takes the rows ``C_s`` and
values ``a_s`` from each fit, exactly as they were used in the estimation:
aggregation weights, partial periods, benchmarks at intermediate frequencies
and known values included. No row is rebuilt from the conversion rule, and the
series may have different rules. Artificial padding targets are not information
and are left out (status ``"excluded"``).

The variables of a series are its output periods plus the completed periods
that a retained row refers to; a total observed in such a period also applies.
All periods of the system are returned in ``full_values``.

Consistency
-----------
The two constraint sets overlap: for an additive system in which all series
have a target for period ``g``, ``sum_s a_s(g)`` must equal ``C_g z``. Such
dependencies are not assumed but found numerically on the stacked rows
(:mod:`tempdisagg.core.system`). Consistent dependent rows are dropped before
solving; a contradiction raises
:class:`~tempdisagg.exceptions.InfeasibleConstraintError` with its label and
both values. Residuals are reported for every original row.

Reference: Di Fonzo, T. and Marini, M. (2011). Simultaneous and two-step
reconciliation of systems of time series: methodological and practical issues.
Journal of the Royal Statistical Society C, 60(2), 143-164.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd
from scipy import sparse

from tempdisagg.core.aggregation import Conversion, _group_weights
from tempdisagg.core.data import RowKind
from tempdisagg.core.system import ConstraintRows, solve_adjustment
from tempdisagg.exceptions import InputValidationError
from tempdisagg.results import DisaggregationResult

#: ``kind`` of the rows ``sum_s y_s = z``.
TOTAL_KIND: str = "total"


class AdjustmentCriterion(str, Enum):
    """Scale in which adjustments are penalised."""

    ADDITIVE = "additive"
    PROPORTIONAL = "proportional"


@dataclass(frozen=True)
class CrossSectionalResult:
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
        Largest violation of ``sum_s y_s = z``.
    redundant_rows : int
        Rows removed because they are implied by the others.
    constraints : pd.DataFrame
        One row per constraint: ``series``, ``label``, ``kind`` (``target``,
        ``constraint``, ``padding`` or ``total``), ``value``, ``residual``
        (computed with the original coefficients) and ``status`` (``retained``,
        ``redundant`` or ``excluded``).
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

    @property
    def adjustments(self) -> pd.DataFrame:
        """``values - preliminary``."""
        return self.values - self.preliminary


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


class CrossSectionalReconciler:
    """Reconcile disaggregated series with a high-frequency total.

    Parameters
    ----------
    criterion : {"proportional", "additive"}, default "proportional"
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

    # ------------------------------------------------------------------
    # Entry points
    # ------------------------------------------------------------------
    def reconcile_results(
        self, results: Mapping[str, DisaggregationResult], total: pd.Series
    ) -> CrossSectionalResult:
        """Reconcile fitted models with a high-frequency total.

        Uses each result's estimate as preliminary series and keeps the
        constraints it was fitted with: observed targets with their own weights
        and conversion, and additional constraints such as known values.

        Parameters
        ----------
        results : mapping of str to DisaggregationResult
            All results must return the same high-frequency periods.
        total : pd.Series
            High-frequency total, matched by label; missing periods are not
            constrained.
        """
        if not results:
            raise InputValidationError("At least one result is required.")
        output = self._common_output(results)
        blocks = [self._block_from_result(name, result) for name, result in results.items()]
        return self._solve(blocks, output, total)

    def reconcile(
        self,
        preliminary: pd.DataFrame,
        low_targets: pd.DataFrame,
        total: pd.Series,
        conversion: Conversion | str = Conversion.SUM,
    ) -> CrossSectionalResult:
        """Reconcile preliminary estimates with targets that follow a common rule.

        For estimates fitted by this package prefer :meth:`reconcile_results`,
        which also keeps weights and additional constraints.

        Parameters
        ----------
        preliminary : pd.DataFrame
            High-frequency estimates, PeriodIndex, one column per series.
        low_targets : pd.DataFrame
            Low-frequency targets, PeriodIndex, same columns (NaN allowed).
        total : pd.Series
            High-frequency total (PeriodIndex); NaN periods are not constrained.
        conversion : Conversion or str
            Temporal aggregation rule of the targets.
        """
        rule = Conversion.parse(conversion)
        prelim, targets = self._validate(preliminary, low_targets, total)
        parents = prelim.index.asfreq(targets.index.freq)
        n = len(prelim)
        operator, periods = [], []
        for period in targets.index:
            members = np.flatnonzero(parents == period)
            if members.size:
                row = np.zeros(n)
                row[members] = _group_weights(members.size, rule)
                operator.append(row)
                periods.append(period)
        matrix = np.vstack(operator) if operator else np.empty((0, n))
        blocks = []
        for name in prelim.columns:
            values = targets.loc[periods, name].to_numpy(dtype=float)
            known = ~np.isnan(values)
            labels = tuple(str(p) for p, k in zip(periods, known, strict=True) if k)
            blocks.append(_SeriesBlock(name, prelim.index, prelim[name].to_numpy(),
                                       matrix[known], values[known], labels,
                                       (RowKind.TARGET.value,) * len(labels)))
        return self._solve(blocks, prelim.index, total)

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    @staticmethod
    def _validate(preliminary: pd.DataFrame, low_targets: pd.DataFrame, total: pd.Series
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
        for name, obj in (("preliminary", preliminary), ("low_targets", low_targets),
                          ("total", total)):
            if not isinstance(obj.index, pd.PeriodIndex):
                raise InputValidationError(f"{name} must have a PeriodIndex.")
        if list(preliminary.columns) != list(low_targets.columns):
            raise InputValidationError("preliminary and low_targets must have the same columns.")
        prelim = preliminary.astype(float)
        if not np.all(np.isfinite(prelim.to_numpy())):
            raise InputValidationError("preliminary estimates must be finite.")
        return prelim, low_targets.astype(float)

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
    def _solve(self, blocks: Sequence[_SeriesBlock], output: pd.Index, total: pd.Series
               ) -> CrossSectionalResult:
        offsets = np.concatenate([[0], np.cumsum([len(b.grid) for b in blocks])])
        p = np.concatenate([b.preliminary for b in blocks])
        rows = ConstraintRows.stack([
            self._total_rows(blocks, offsets, total), self._own_rows(blocks)])
        operators = [self._difference(b.preliminary) for b in blocks]
        operator = sparse.block_diag(operators, format="csr")
        solution = solve_adjustment(
            p, operator.T @ operator, rows,
            scale=np.abs(p) if self.criterion is AdjustmentCriterion.PROPORTIONAL else None,
            null_space=self._null_space(blocks))

        def frame(vector: np.ndarray) -> pd.DataFrame:
            return pd.DataFrame({
                b.name: pd.Series(vector[offsets[s]:offsets[s + 1]], index=b.grid)
                for s, b in enumerate(blocks)})

        full = frame(solution.values)
        table = self._constraint_table(blocks, rows, solution.values, solution.redundant)
        errors = table["residual"].abs()
        is_total = table["kind"] == TOTAL_KIND
        return CrossSectionalResult(
            values=full.reindex(output),
            preliminary=frame(p).reindex(output),
            temporal_error=float(errors[~is_total & (table["status"] != "excluded")].max())
            if (~is_total).any() else 0.0,
            contemporaneous_error=float(errors[is_total].max()) if is_total.any() else 0.0,
            redundant_rows=int(solution.redundant.sum()),
            constraints=table,
            full_values=full,
        )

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
            (b.preliminary if proportional else np.ones(b.preliminary.size)).reshape(-1, 1)
            for b in blocks], format="csr")

    @staticmethod
    def _total_rows(blocks: Sequence[_SeriesBlock], offsets: np.ndarray, total: pd.Series
                    ) -> ConstraintRows:
        """Build ``sum_s y_s = z`` for observed totals in periods all series have."""
        observed = total.astype(float).dropna()
        if not observed.index.is_unique:
            raise InputValidationError("total must have unique labels.")
        if not np.all(np.isfinite(observed.to_numpy())):
            raise InputValidationError("total contains infinite values.")
        positions = np.vstack([b.grid.get_indexer(observed.index) for b in blocks])
        shared = np.all(positions >= 0, axis=0)
        columns = (positions[:, shared] + offsets[:-1, None]).T
        m = columns.shape[0]
        matrix = sparse.csr_matrix(
            (np.ones(columns.size), columns.ravel(),
             np.arange(m + 1) * len(blocks)), shape=(m, offsets[-1]))
        labels = [f"total[{label}]" for label in observed.index[shared]]
        return ConstraintRows.equalities(matrix, observed.to_numpy()[shared], labels,
                                         [TOTAL_KIND] * m)

    @staticmethod
    def _own_rows(blocks: Sequence[_SeriesBlock]) -> ConstraintRows:
        """Block-diagonal rows ``C_s y_s = a_s``."""
        return ConstraintRows.equalities(
            sparse.block_diag([sparse.csr_matrix(b.matrix) for b in blocks], format="csr"),
            np.concatenate([b.values for b in blocks]),
            [f"{b.name}: {label}" for b in blocks for label in b.labels],
            [kind for b in blocks for kind in b.kinds])

    @staticmethod
    def _constraint_table(blocks: Sequence[_SeriesBlock], rows: ConstraintRows, y: np.ndarray,
                          redundant: np.ndarray) -> pd.DataFrame:
        n_total = rows.kinds.count(TOTAL_KIND)
        series = [None] * n_total + [b.name for b in blocks for _ in b.labels]
        table = pd.DataFrame({
            "series": pd.Series(series, dtype=object), "label": rows.labels, "kind": rows.kinds,
            "value": rows.lower, "residual": rows.residuals(y),
            "status": np.where(redundant, "redundant", "retained")})
        excluded = [
            {"series": b.name, "label": f"{b.name}: {label}", "kind": RowKind.PADDING.value,
             "value": value, "residual": np.nan, "status": "excluded"}
            for b in blocks for label, value in b.excluded]
        if excluded:
            table = pd.concat([table, pd.DataFrame(excluded)], ignore_index=True)
        return table
