"""Penalised regression and kernel models trained on aggregates.

Both models write the high-frequency series as ``y = f(X) + u`` with AR(1)
residuals ``u``, estimate ``f`` from the low-frequency values only, and then
distribute the low-frequency residual with the Chow-Lin matrix
``D = Sigma C' V^-1``. Since ``C D = I`` the result is coherent whatever ``f`` is.

:class:`RegularizedRegression`
    Linear ``f`` with a ridge, lasso or elastic-net penalty on the standardised
    coefficients (intercept not penalised),

        min_b  1/(2 n_l) || R^-1 (y_l - C X b) ||^2
               + lambda ( l1_ratio |b|_1 + (1 - l1_ratio)/2 |b|_2^2 ),

    ``V = R R'``. It can be used with more indicators than low-frequency values.
    This is the sparse temporal disaggregation of Mosley, Eckley and Gibberd
    (2022) with the tuning parameters chosen out of sample. ``lambda -> 0`` gives
    Chow-Lin.

:class:`KernelHybrid`
    Non-linear ``f``: a Gaussian-kernel ridge regression. No high-frequency label
    is needed because aggregation is linear: with ``f = sum_i a_i k(x_i, .)``, the
    aggregated prediction is ``C K a`` and the loss is evaluated on it. The
    representer theorem gives ``f = K C' w`` with
    ``(C K C' + lambda V) w = y_l - b0 C 1``.

Selection of the hyperparameters
--------------------------------
In-sample fit cannot choose a penalty and the aggregate error of a coherent
estimate is zero by construction. Every candidate is therefore evaluated by
rolling origin: the model is estimated with the first ``m`` low-frequency
values (standardisation included), extrapolates the next period and is compared
with its value. No later information enters any step.

References
----------
Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. JRSS B
58(1), 267-288.
Osborne, M. R., Presnell, B. and Turlach, B. A. (2000). A new approach to variable
selection in least squares problems. IMA J. Numerical Analysis 20(3), 389-403.
Mosley, L., Eckley, I. A. and Gibberd, A. (2022). Sparse temporal
disaggregation. JRSS A 185(4), 2203-2233.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tempdisagg.advanced._common import (
    Distribution,
    align,
    output_series,
    require_indicators,
    rolling_origin_errors,
)
from tempdisagg.core.aggregation import Conversion
from tempdisagg.core.constraints import LinearConstraint
from tempdisagg.core.data import DisaggregationData
from tempdisagg.exceptions import InputValidationError, NumericalError

#: Maximum number of changes of support along the lasso path.
MAX_STEPS: int = 5000


@dataclass(frozen=True)
class PenalizedResult:
    """Coherent estimate of a penalised or kernel model.

    Attributes
    ----------
    values : pd.Series
        High-frequency estimate; aggregates exactly to the targets.
    signal : pd.Series
        ``f(X)`` before the residual is distributed.
    coefficients : pd.Series or None
        In the units of the indicators (linear models).
    hyperparameters : dict
        Settings used in the final fit.
    selection : pd.DataFrame or None
        Rolling-origin errors of the aggregate: one row per candidate, one
        column per origin. None if every hyperparameter was fixed.
    data : DisaggregationData
    """

    values: pd.Series
    signal: pd.Series
    coefficients: pd.Series | None
    hyperparameters: dict[str, float]
    selection: pd.DataFrame | None
    data: DisaggregationData = field(repr=False)

    @property
    def selected(self) -> list[str]:
        """Indicators with a non-zero coefficient."""
        if self.coefficients is None:
            return list(self.data.indicator_names)
        return [n for n in self.data.indicator_names if self.coefficients[n] != 0.0]

    def selection_summary(self) -> pd.DataFrame:
        """RMSE and MAE of every candidate, best first."""
        if self.selection is None:
            raise InputValidationError("The hyperparameters were fixed; nothing was selected.")
        return pd.DataFrame({"RMSE": np.sqrt((self.selection ** 2).mean(axis=1)),
                             "MAE": self.selection.abs().mean(axis=1)}).sort_values("RMSE")


def _as_grid(value: float | Sequence[float] | None, default: Sequence[float], name: str,
             valid) -> tuple[float, ...]:
    if value is None:
        grid = tuple(default)
    elif isinstance(value, (int, float, np.integer, np.floating)):
        grid = (float(value),)
    else:
        grid = tuple(float(v) for v in value)
    if not grid or not all(np.isfinite(v) and valid(v) for v in grid):
        raise InputValidationError(f"Invalid {name}: {value!r}.")
    return grid


class _PenalizedModel:
    """Fit/selection logic shared by the linear and kernel models."""

    conversion: Conversion
    min_train: int | None

    def fit(
        self, y_low: pd.Series, indicators: pd.Series | pd.DataFrame,
        high_freq: str | None = None, constraints: Sequence[LinearConstraint] = (),
        aggregation_weights: pd.Series | None = None,
    ) -> PenalizedResult:
        """Select the hyperparameters, estimate and disaggregate.

        Parameters
        ----------
        y_low : pd.Series
            Low-frequency targets (PeriodIndex).
        indicators : pd.Series or pd.DataFrame
            High-frequency predictors.
        high_freq : str, optional
            Ignored (the indicators give the frequency); it keeps the signature
            of ``TemporalDisaggregator.fit``, so the model works in ``backtest``.
        constraints, aggregation_weights : optional
            As in ``TemporalDisaggregator.fit``. Additional constraints require
            fixed hyperparameters.
        """
        data = align(y_low, indicators, self.conversion, None, constraints, aggregation_weights)
        require_indicators(data, type(self).__name__)
        candidates = self._candidates()
        distributions: dict[float, Distribution] = {}

        def estimate(rows: int, candidate: tuple) -> tuple[np.ndarray, np.ndarray, object]:
            rho = candidate[-1]
            if rho not in distributions:
                distributions[rho] = Distribution.build(data.aggregation_matrix, rho)
            distribution = distributions[rho]
            signal, detail = self._signal(data, distribution, rows, candidate)
            residual = data.y_low - data.aggregation_matrix @ signal
            return signal + distribution.distribute(residual, rows), signal, detail

        selection = None
        best = candidates[0]
        if len(candidates) > 1:
            min_train = self.min_train or max(5, data.n_low // 2)
            selection = rolling_origin_errors(
                data, candidates, lambda rows, c: estimate(rows, c)[0], min_train)
            selection.index.names = list(self._names())
            best = candidates[int(np.argmin((selection.to_numpy() ** 2).mean(axis=1)))]
        values, signal, detail = estimate(data.n_low, best)
        return PenalizedResult(
            values=output_series(values, data), signal=output_series(signal, data, "signal"),
            coefficients=detail if isinstance(detail, pd.Series) else None,
            hyperparameters=dict(zip(self._names(), best, strict=True)),
            selection=selection, data=data)

    def _names(self) -> tuple[str, ...]:
        raise NotImplementedError

    def _candidates(self) -> list[tuple]:
        raise NotImplementedError

    def _signal(self, data: DisaggregationData, distribution: Distribution, rows: int,
                candidate: tuple) -> tuple[np.ndarray, object]:
        raise NotImplementedError


def _standardisation(data: DisaggregationData, rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and scale of the indicators over the training periods only."""
    covered = np.any(data.aggregation_matrix[:rows] != 0, axis=0)
    last = int(np.flatnonzero(covered)[-1]) + 1
    sample = data.indicators[:last]
    scale = sample.std(axis=0)
    return sample.mean(axis=0), np.where(scale > 0, scale, 1.0)


class RegularizedRegression(_PenalizedModel):
    """Temporal disaggregation with a ridge, lasso or elastic-net penalty.

    Parameters
    ----------
    conversion : str, default "sum"
    l1_ratio : float or sequence, default 1.0
        1 is the lasso, 0 ridge, in between elastic net.
    penalty : float or sequence, optional
        ``lambda`` relative to ``lambda_max``, the smallest lasso penalty that
        sets every coefficient to zero (for ridge the same scale is used). A
        sequence is selected by rolling origin; default: 12 values from 1 to
        1e-4.
    rho : float or sequence, default (0, 0.5, 0.9)
        AR(1) parameter of the residuals.
    min_train : int, optional
        Low-frequency values in the first training window (default: half).
    """

    def __init__(self, conversion: Conversion | str = Conversion.SUM,
                 l1_ratio: float | Sequence[float] = 1.0,
                 penalty: float | Sequence[float] | None = None,
                 rho: float | Sequence[float] = (0.0, 0.5, 0.9),
                 min_train: int | None = None) -> None:
        self.conversion = Conversion.parse(conversion)
        self.l1_ratio = _as_grid(l1_ratio, (), "l1_ratio", lambda v: 0 <= v <= 1)
        self.penalty = _as_grid(penalty, tuple(np.logspace(0, -4, 12)), "penalty",
                                lambda v: v >= 0)
        self.rho = _as_grid(rho, (), "rho", lambda v: -1 < v < 1)
        self.min_train = min_train

    def _names(self) -> tuple[str, ...]:
        return ("l1_ratio", "penalty", "rho")

    def _candidates(self) -> list[tuple]:
        return [(a, p, r) for a in self.l1_ratio for r in self.rho
                for p in sorted(self.penalty, reverse=True)]

    def _signal(self, data: DisaggregationData, distribution: Distribution, rows: int,
                candidate: tuple) -> tuple[np.ndarray, object]:
        l1_ratio, relative, _ = candidate
        centre, scale = _standardisation(data, rows)
        z = (data.indicators - centre) / scale
        design = distribution.whiten(data.aggregation_matrix[:rows] @ z, rows)
        constant = distribution.whiten(data.aggregation_matrix[:rows].sum(axis=1), rows)
        target = distribution.whiten(data.y_low, rows)
        # Partial out the unpenalised intercept.
        norm = float(constant @ constant)
        design_c = design - np.outer(constant, constant @ design) / norm
        target_c = target - constant * float(constant @ target) / norm
        largest = float(np.abs(design_c.T @ target_c).max()) / rows
        beta = elastic_net(design_c, target_c, relative * largest, l1_ratio)
        intercept = float(constant @ (target - design @ beta)) / norm
        coefficients = beta / scale
        level = intercept - float(centre @ coefficients)
        named = pd.Series([level, *coefficients], index=["(Intercept)", *data.indicator_names])
        return level + data.indicators @ coefficients, named


def elastic_net(design: np.ndarray, target: np.ndarray, penalty: float, l1_ratio: float
                ) -> np.ndarray:
    """Minimise ``1/(2n) ||y - Xb||^2 + penalty (l1 |b|_1 + (1 - l1)/2 |b|_2^2)``.

    Ridge is solved in closed form (through the smaller Gram matrix); otherwise
    by following the exact path of the lasso (no iterative tolerance).
    """
    n, k = design.shape
    l1, l2 = penalty * l1_ratio, penalty * (1.0 - l1_ratio)
    if l1 == 0.0:
        if l2 == 0.0 and np.linalg.matrix_rank(design) < k:
            raise NumericalError(
                "Without a penalty the coefficients are not identified (more indicators than "
                "independent low-frequency observations).")
        if k <= n:
            return np.asarray(np.linalg.solve(design.T @ design + n * l2 * np.eye(k),
                                              design.T @ target))
        return np.asarray(design.T @ np.linalg.solve(design @ design.T + n * l2 * np.eye(n),
                                                     target))
    gram, moment = design.T @ design / n, design.T @ target / n
    hessian = gram + l2 * np.eye(k)
    beta = _homotopy(hessian, moment, l1)
    # Subgradient conditions, sufficient for a minimum of a convex problem.
    gradient = moment - hessian @ beta
    slack = 1e-8 * max(float(np.abs(moment).max()), 1e-300)
    on = beta != 0
    if np.any(np.abs(gradient) > l1 + slack) \
            or np.any(np.abs(gradient[on] - l1 * np.sign(beta[on])) > slack):
        raise NumericalError("The penalised regression is numerically singular; "
                             "use a larger penalty or l1_ratio < 1.")
    return beta


def _homotopy(hessian: np.ndarray, moment: np.ndarray, l1: float) -> np.ndarray:
    """Follow the exact piecewise-linear lasso path from ``max|m|`` down to ``l1``.

    With support ``A`` and signs ``s`` the solution is ``b_A = H_AA^-1 (m_A - l s)``.
    It is linear in ``l`` until a coefficient reaches zero (leaves) or another
    gradient reaches ``l`` (enters); see Osborne, Presnell and Turlach (2000).
    """
    k = moment.size
    level = float(np.abs(moment).max(initial=0.0))
    beta = np.zeros(k)
    if level <= l1:
        return beta
    first = int(np.argmax(np.abs(moment)))
    support, signs = [first], [float(np.sign(moment[first]))]
    left = -1
    for _ in range(MAX_STEPS):
        block = hessian[np.ix_(support, support)]
        try:
            solved = np.linalg.solve(block, np.column_stack([moment[support], signs]))
        except np.linalg.LinAlgError as exc:
            raise NumericalError("Collinear indicators: use l1_ratio < 1.") from exc
        base, slope = solved[:, 0], solved[:, 1]          # b(l) = base - l slope
        offset = moment - hessian[:, support] @ base      # g(l) = offset + l rate
        rate = hessian[:, support] @ slope
        event, kind, index = l1, "stop", -1
        for i, (value, change) in enumerate(zip(base, slope, strict=True)):
            if change != 0.0:
                zero = value / change
                if event < zero < level * (1 - 1e-12) and (value - level * change) * signs[i] > 0:
                    event, kind, index = zero, "leave", i
        for j in range(k):
            if j in support:
                continue
            for sign in (1.0, -1.0):
                gap = sign - rate[j]                      # sign l = offset + l rate
                if gap == 0.0:
                    continue
                hit = offset[j] / gap
                if event < hit <= level * (1 + 1e-12) and not (
                        j == left and hit > level * (1 - 1e-9)):
                    event, kind, index = min(hit, level), f"enter{sign:+.0f}", j
        level = event
        if kind == "stop":
            beta[support] = base - level * slope
            return beta
        if kind == "leave":
            left = support.pop(index)
            signs.pop(index)
            if not support:
                return beta
        else:
            left = -1
            support.append(index)
            signs.append(1.0 if kind == "enter+1" else -1.0)
    raise NumericalError("The lasso path did not finish; use a larger penalty.")


class KernelHybrid(_PenalizedModel):
    """Non-linear indicator model with coherent projection.

    Parameters
    ----------
    conversion : str, default "sum"
    length_scale : float or sequence, default (0.5, 1, 2, 4)
        Width of the Gaussian kernel on standardised indicators, multiplied by
        ``sqrt(number of indicators)``.
    penalty : float or sequence, default (1e-3, 1e-2, 1e-1, 1)
        Ridge penalty relative to the mean variance of the aggregated kernel.
    rho : float or sequence, default (0, 0.5, 0.9)
    min_train : int, optional

    Notes
    -----
    A Gaussian kernel reverts to the mean far from the training sample, so the
    model does not extrapolate trends. Use stationary or detrended predictors
    (growth rates), or compare with linear models by backtest.
    """

    def __init__(self, conversion: Conversion | str = Conversion.SUM,
                 length_scale: float | Sequence[float] = (0.5, 1.0, 2.0, 4.0),
                 penalty: float | Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0),
                 rho: float | Sequence[float] = (0.0, 0.5, 0.9),
                 min_train: int | None = None) -> None:
        self.conversion = Conversion.parse(conversion)
        self.length_scale = _as_grid(length_scale, (), "length_scale", lambda v: v > 0)
        self.penalty = _as_grid(penalty, (), "penalty", lambda v: v > 0)
        self.rho = _as_grid(rho, (), "rho", lambda v: -1 < v < 1)
        self.min_train = min_train

    def _names(self) -> tuple[str, ...]:
        return ("length_scale", "penalty", "rho")

    def _candidates(self) -> list[tuple]:
        return [(s, p, r) for s in self.length_scale for p in self.penalty for r in self.rho]

    def _signal(self, data: DisaggregationData, distribution: Distribution, rows: int,
                candidate: tuple) -> tuple[np.ndarray, object]:
        length, relative, _ = candidate
        centre, scale = _standardisation(data, rows)
        z = (data.indicators - centre) / scale
        c_matrix = data.aggregation_matrix[:rows]
        squared = np.sum(z ** 2, axis=1)
        distance = np.maximum(squared[:, None] + squared[None, :] - 2 * z @ z.T, 0.0)
        kernel = np.exp(-0.5 * distance / (length ** 2 * z.shape[1]))
        cross = kernel @ c_matrix.T
        variance = distribution.root[:rows, :rows] @ distribution.root[:rows, :rows].T
        gram = c_matrix @ cross
        system = gram + relative * np.trace(gram) / np.trace(variance) * variance
        constant = c_matrix.sum(axis=1)
        solved = np.linalg.solve(system, np.column_stack([data.y_low[:rows], constant]))
        level = float(constant @ solved[:, 0]) / float(constant @ solved[:, 1])
        return level + cross @ (solved[:, 0] - level * solved[:, 1]), None
