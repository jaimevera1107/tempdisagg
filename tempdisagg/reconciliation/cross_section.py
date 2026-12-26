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

The system is solved by :class:`~tempdisagg.reconciliation.system.SystemReconciler`,
which also handles hierarchies, several totals and bounds.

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

import numpy as np
import pandas as pd

from tempdisagg.core.aggregation import Conversion, _group_weights
from tempdisagg.core.data import RowKind
from tempdisagg.exceptions import InputValidationError
from tempdisagg.reconciliation.system import (
    AdjustmentCriterion,
    SeriesLink,
    SystemReconciler,
    SystemResult,
    _SeriesBlock,
)
from tempdisagg.results import DisaggregationResult

#: Result of the reconciliation (kept under its original name).
CrossSectionalResult = SystemResult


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
        self._system = SystemReconciler(criterion, h)
        self.criterion = self._system.criterion
        self.h = self._system.h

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
        return self._system.reconcile_results(results, [self._link(list(results), total)])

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
        return self._system._solve(blocks, prelim.index,
                                   [self._link(list(prelim.columns), total)])

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    @staticmethod
    def _link(names: Sequence[str], total: pd.Series) -> SeriesLink:
        observed = total.astype(float)
        if np.isinf(observed.to_numpy()).any():
            raise InputValidationError("total contains infinite values.")
        return SeriesLink(dict.fromkeys(names, 1.0), value=observed, label="total")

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
