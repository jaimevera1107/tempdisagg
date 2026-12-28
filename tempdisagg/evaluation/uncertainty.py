"""Uncertainty of an estimate including the estimation of ``rho``.

``result.prediction_se`` treats ``rho`` as known. The parametric bootstrap
re-estimates everything the method estimates:

1. simulate a complete high-frequency series from the fitted model,
   ``y* = X b_hat + u*``, ``u* ~ N(0, s^2 Sigma(rho_hat))``;
2. aggregate it with the same constraint rows, ``C y*``;
3. refit the same specification and record the error ``y_hat* - y*``.

The interval uses the studentised errors ``(y_hat* - y*) / se*``, so with a
fixed ``rho`` it reproduces the Student-t interval of
:meth:`~tempdisagg.results.DisaggregationResult.prediction_interval`.

It is conditional on the model being right: it measures parameter and residual
uncertainty, not that of the choice of method or indicator. An estimated
``rho`` is biased in short samples, and so is a bootstrap that starts from it.
The interval is not necessarily wider than the conditional one: the standard
errors of the refits also move with ``rho``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from tempdisagg.core.data import RowKind
from tempdisagg.estimation.regression import RegressionDisaggregator
from tempdisagg.exceptions import InputValidationError, TempDisaggError
from tempdisagg.reconciliation.system import SeriesInequality, SeriesLink, SystemReconciler
from tempdisagg.results import DisaggregationResult

#: Smallest number of draws accepted by the bootstrap.
MIN_DRAWS: int = 20
#: Relative size below which a standard error is zero (period fixed by a constraint).
ZERO_SE: float = 1e-9


def _check_draws(n_draws: int) -> None:
    if isinstance(n_draws, bool) or not isinstance(n_draws, int) or n_draws < MIN_DRAWS:
        raise InputValidationError(f"n_draws must be an integer of at least {MIN_DRAWS}.")


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise InputValidationError("level must lie strictly between 0 and 1.")


@dataclass(frozen=True)
class BootstrapResult:
    """Outcome of :func:`parametric_bootstrap`.

    Attributes
    ----------
    estimate : pd.Series
        Estimate of the original fit.
    conditional_se : pd.Series
        Its standard errors, conditional on ``rho``.
    errors : pd.DataFrame
        ``y_hat* - y*`` (rows: draws, columns: periods).
    studentised : pd.DataFrame
        Errors divided by the standard error of each refit (0 where a
        constraint fixes the period).
    rho : pd.Series
        ``rho`` of each refit (empty if the method has none).
    failures : tuple of str
        Messages of the draws that could not be refitted.
    """

    estimate: pd.Series
    conditional_se: pd.Series
    errors: pd.DataFrame = field(repr=False)
    studentised: pd.DataFrame = field(repr=False)
    rho: pd.Series = field(repr=False)
    failures: tuple[str, ...] = ()

    @property
    def std_error(self) -> pd.Series:
        """Root mean squared bootstrap error per period."""
        return np.sqrt((self.errors ** 2).mean()).rename("std_error")

    def interval(self, level: float = 0.95) -> pd.DataFrame:
        """Pointwise symmetric interval from the studentised errors."""
        _check_level(level)
        half = self.studentised.abs().quantile(level) * self.conditional_se
        return pd.DataFrame({"estimate": self.estimate, "lower": self.estimate - half,
                             "upper": self.estimate + half})

    def draws(self) -> pd.DataFrame:
        """Series compatible with the data and the model: ``estimate - error``.

        Every draw satisfies the constraints of the fit.
        """
        return -self.errors + self.estimate


def parametric_bootstrap(result: DisaggregationResult, n_draws: int = 499,
                         seed: int | np.random.Generator = 0) -> BootstrapResult:
    """Bootstrap the prediction error of a regression-based fit.

    Parameters
    ----------
    result : DisaggregationResult
        Fit of a method with a regression (Chow-Lin, Fernandez, Litterman,
        dynamic, Proietti or OLS). Its specification is refitted on each draw.
    n_draws : int, default 499
    seed : int or numpy Generator, default 0

    Raises
    ------
    InputValidationError
        Methods without a probability model, exact fits, or padding targets
        (artificial data have no sampling distribution).
    """
    _check_draws(n_draws)
    estimator = result.method.build()
    if not isinstance(estimator, RegressionDisaggregator) or result.regression is None \
            or result.prediction_se is None:
        raise InputValidationError(
            f"'{result.method_name}' has no probability model to simulate from; use a "
            "regression-based method.")
    if result.diagnostics.exact_fit:
        raise InputValidationError(
            "The regression fits exactly: there is no residual to simulate.")
    data = result.data
    if np.any(data.row_kind == RowKind.PADDING.value):
        raise InputValidationError("The bootstrap does not support padding targets.")

    structure = estimator.reporting_structure
    rho = result.rho.value if result.rho is not None else 0.0
    regressors, _ = estimator._design(data)
    mean = structure.transform_regressors(regressors, rho) @ \
        result.regression.coefficients.to_numpy()
    factor = structure.factor(rho, data.n_high)
    sigma = float(np.sqrt(result.regression.sigma2_gls))
    returned = ~data.artificial_high
    rng = np.random.default_rng(seed)

    errors, studentised, rhos, failures = [], [], [], []
    for draw in range(n_draws):
        truth = mean + factor.apply(sigma * rng.standard_normal((data.n_high, 1)))[:, 0]
        problem = replace(data, y_low=data.aggregation_matrix @ truth)
        try:
            output = estimator.disaggregate(problem)
        except TempDisaggError as exc:
            failures.append(f"draw {draw}: {exc}")
            continue
        variance = output.prediction_variance
        assert variance is not None  # regression methods always report it
        error = output.values - truth
        se = np.sqrt(variance)
        fixed = se <= ZERO_SE * sigma
        errors.append(error[returned])
        studentised.append(np.divide(error, se, out=np.zeros_like(se), where=~fixed)[returned])
        if output.rho is not None:
            rhos.append(output.rho.value)
    if len(errors) < MIN_DRAWS:
        raise InputValidationError(
            f"Only {len(errors)} of {n_draws} draws could be refitted; first problem: "
            f"{failures[0]}")
    if failures:
        warnings.warn(f"{len(failures)} of {n_draws} bootstrap draws failed and were left out.",
                      RuntimeWarning, stacklevel=2)
    periods = result.values.index
    return BootstrapResult(
        estimate=result.values, conditional_se=result.prediction_se,
        errors=pd.DataFrame(np.array(errors), columns=periods),
        studentised=pd.DataFrame(np.array(studentised), columns=periods),
        rho=pd.Series(rhos, name="rho", dtype=float), failures=tuple(failures))


def reconcile_draws(
    reconciler: SystemReconciler, results: Mapping[str, DisaggregationResult],
    draws: Mapping[str, pd.DataFrame], links: Sequence[SeriesLink] = (),
    inequalities: Sequence[SeriesInequality] = (), **bounds: Any,
) -> dict[str, pd.DataFrame]:
    """Carry the uncertainty of each series through the reconciliation.

    Draw ``d`` of every series is reconciled as a system, so the spread of the
    output is the uncertainty after imposing the links. Series are treated as
    independent before reconciliation unless the draws of the same row are
    already dependent.

    Parameters
    ----------
    reconciler : SystemReconciler
    results : mapping of str to DisaggregationResult
        The fits passed to :meth:`SystemReconciler.reconcile_results`.
    draws : mapping of str to pd.DataFrame
        For each series, draws by period, e.g. ``BootstrapResult.draws()`` or
        posterior paths. Same number of draws for all.
    links, inequalities, **bounds
        As in :meth:`SystemReconciler.reconcile_results`.

    Returns
    -------
    dict of str to pd.DataFrame
        Reconciled draws of each series.
    """
    if set(draws) != set(results):
        raise InputValidationError("draws and results must name the same series.")
    counts = {len(frame) for frame in draws.values()}
    if len(counts) != 1 or 0 in counts:
        raise InputValidationError("Every series needs the same, positive, number of draws.")
    for name, result in results.items():
        if result.data.artificial_high.any():
            raise InputValidationError(
                f"'{name}' has periods added to complete the grid; reconcile_draws needs "
                "complete low-frequency periods.")
        if not draws[name].columns.equals(result.values.index):
            raise InputValidationError(f"The draws of '{name}' do not cover its periods.")
    output: dict[str, list[np.ndarray]] = {name: [] for name in results}
    for d in range(counts.pop()):
        system = {name: replace(result, full_values=pd.Series(
            draws[name].iloc[d].to_numpy(dtype=float), index=result.full_values.index))
            for name, result in results.items()}
        values = reconciler.reconcile_results(system, links, inequalities,
                                              **bounds).values
        for name in results:
            output[name].append(values[name].to_numpy())
    return {name: pd.DataFrame(np.array(rows), columns=results[name].values.index)
            for name, rows in output.items()}
