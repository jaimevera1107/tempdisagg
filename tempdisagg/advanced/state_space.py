"""Structural time-series model for temporal disaggregation (Kalman filter).

Model
-----
    y_t  = mu_t + x_t' b + e_t,           e_t ~ N(0, s_irregular)
    mu_t = mu_{t-1} + nu_{t-1} + h_t,     h_t ~ N(0, s_level)
    nu_t = nu_{t-1} + z_t,                z_t ~ N(0, s_slope)      (trend="linear")

with ``nu = 0`` for the local level (``trend="level"``). The low-frequency values
and any additional information are observations of ``y``,

    b_i = sum_t C_{it} y_t + v_i,         v_i ~ N(0, r_i),

with ``r_i = 0`` for exact benchmarks and ``r_i > 0`` for noisy ones.

Aggregation in the state
------------------------
``y_t`` and one *cumulator* per track are part of the state (Harvey, 1989, section
6.3): ``c_t = C_{it} y_t`` at the first period of row ``i`` and
``c_t = c_{t-1} + C_{it} y_t`` afterwards; at its last period the row observes ``c_t``.
Rows whose spans overlap (a quarter inside a year, a known month) use different
tracks, so every row of ``C`` is represented exactly, whatever its weights. A
period without observation only runs the prediction step, which is how missing
benchmarks and extrapolation are handled.

Unknown initial level, slope and coefficients
---------------------------------------------
They are fixed effects ``d`` with a diffuse prior. Following de Jong (1991), the
filter runs on the data and on the columns of their design at once; the
innovations give the GLS estimate of ``d`` and the diffuse likelihood. The
smoother then returns ``E[y | data]`` and ``Var[y | data]``, including the
uncertainty of ``d``, without inverting state covariances (which are singular under
exact benchmarks).

The variances are estimated by maximum diffuse likelihood or fixed. With only
aggregated data the irregular and level variances are weakly identified when the
frequency ratio is large; ``result.log_likelihood`` allows a comparison, and
``variances`` fixes them.

References
----------
Harvey, A. C. (1989). Forecasting, structural time series models and the Kalman
filter. Cambridge University Press.
de Jong, P. (1991). The diffuse Kalman filter. Annals of Statistics 19(2), 1073-1083.
Durbin, J. and Koopman, S. J. (2012). Time series analysis by state space methods.
Oxford University Press.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from tempdisagg.advanced._common import align, output_series
from tempdisagg.core.aggregation import Conversion
from tempdisagg.core.constraints import LinearConstraint
from tempdisagg.core.data import DisaggregationData
from tempdisagg.exceptions import InputValidationError, NumericalError

#: Innovation variances below this fraction of their row scale mean that the
#: row is already determined by earlier ones.
DEGENERATE_VARIANCE: float = 1e-12
COMPONENTS: tuple[str, ...] = ("level", "slope", "irregular")


@dataclass(frozen=True)
class StateSpaceResult:
    """Smoothed and filtered estimates.

    Attributes
    ----------
    values, standard_errors : pd.Series
        Smoothed estimate ``E[y_t | all data]`` and its standard error
        (conditional on the variances).
    filtered : pd.Series
        ``E[y_t | observations up to t]``: what the model said in real time, given
        the variances. NaN while the initial effects are not identified.
    level : pd.Series
        Smoothed trend ``mu_t``.
    effects : pd.DataFrame
        Coefficients of the indicators and initial effects, with standard errors.
    variances : dict
        Variance of each component.
    log_likelihood : float
        Maximised diffuse log-likelihood. Comparable between models with the same
        fixed effects.
    benchmark_residuals : pd.Series
        Observed minus smoothed aggregate (zero for exact benchmarks).
    converged : bool
    """

    values: pd.Series
    standard_errors: pd.Series
    filtered: pd.Series
    level: pd.Series
    effects: pd.DataFrame
    variances: dict[str, float]
    log_likelihood: float
    benchmark_residuals: pd.Series
    converged: bool
    data: DisaggregationData = field(repr=False)

    def interval(self, level: float = 0.95) -> pd.DataFrame:
        """Pointwise Gaussian interval, conditional on the variances."""
        if not 0 < level < 1:
            raise InputValidationError("level must lie in (0, 1).")
        half = norm.ppf(0.5 * (1 + level)) * self.standard_errors
        return pd.DataFrame({"estimate": self.values, "lower": self.values - half,
                             "upper": self.values + half})


class StateSpaceDisaggregator:
    """Disaggregate with a local level or local linear trend and regressors.

    Parameters
    ----------
    conversion : str, default "sum"
    trend : {"level", "linear"}, default "level"
    variances : mapping, optional
        Fixed variances among ``"level"``, ``"slope"``, ``"irregular"``. The others
        are estimated.
    irregular : bool, default True
        Whether the model has an irregular component.
    benchmark_variance : float or pd.Series, default 0.0
        Variance ``r`` of the error of the low-frequency values: a number for all, or
        a Series by low-frequency period (missing: exact). Additional constraints
        are always exact.
    """

    def __init__(self, conversion: Conversion | str = Conversion.SUM, trend: str = "level",
                 variances: Mapping[str, float] | None = None, irregular: bool = True,
                 benchmark_variance: float | pd.Series = 0.0) -> None:
        if trend not in ("level", "linear"):
            raise InputValidationError("trend must be 'level' or 'linear'.")
        fixed = dict(variances or {})
        if set(fixed) - set(COMPONENTS) or any(not np.isfinite(v) or v < 0
                                               for v in fixed.values()):
            raise InputValidationError(f"variances must be non-negative, among {COMPONENTS}.")
        if trend == "level":
            fixed["slope"] = 0.0
        if not irregular:
            fixed["irregular"] = 0.0
        self.conversion = Conversion.parse(conversion)
        self.trend = trend
        self.fixed = fixed
        self.benchmark_variance = benchmark_variance

    def fit(
        self, y_low: pd.Series, indicators: pd.Series | pd.DataFrame | None = None,
        high_freq: str | None = None, constraints: Sequence[LinearConstraint] = (),
        aggregation_weights: pd.Series | None = None,
    ) -> StateSpaceResult:
        """Estimate the variances and smooth (arguments as ``TemporalDisaggregator.fit``)."""
        data = align(y_low, indicators, self.conversion, high_freq, constraints,
                     aggregation_weights)
        system = _System.build(data, self.trend, self._noise(data))
        variances, converged = self._estimate(system)
        run = system.filter(variances)
        smooth = system.smooth(run)
        effects, covariance = run.effects()
        mean = smooth.mean[:, 0] - smooth.mean[:, 1:] @ effects
        spread = smooth.mean[:, 1:]
        variance = smooth.variance + np.einsum("ij,jk,ik->i", spread, covariance, spread)
        trend = smooth.level[:, 0] - smooth.level[:, 1:] @ effects
        fitted = data.aggregation_matrix @ mean
        return StateSpaceResult(
            values=output_series(mean, data),
            standard_errors=output_series(np.sqrt(np.maximum(variance, 0.0)), data, "se"),
            filtered=output_series(run.filtered(), data, "filtered"),
            level=output_series(trend, data, "level"),
            effects=pd.DataFrame({"estimate": effects,
                                  "std_error": np.sqrt(np.diag(covariance))},
                                 index=list(system.effect_names)),
            variances=dict(zip(COMPONENTS, map(float, variances), strict=True)),
            log_likelihood=run.log_likelihood(),
            benchmark_residuals=pd.Series(data.y_low - fitted, index=data.low_index),
            converged=converged, data=data)

    def _noise(self, data: DisaggregationData) -> np.ndarray:
        noise = np.zeros(data.n_low)
        targets = np.flatnonzero(data.target_rows)
        if isinstance(self.benchmark_variance, pd.Series):
            aligned = self.benchmark_variance.reindex(data.low_index[targets]).fillna(0.0)
            noise[targets] = aligned.to_numpy(dtype=float)
        else:
            noise[targets] = float(self.benchmark_variance)
        if not np.all(np.isfinite(noise)) or np.any(noise < 0):
            raise InputValidationError("benchmark_variance must be finite and non-negative.")
        return noise

    def _estimate(self, system: _System) -> tuple[np.ndarray, bool]:
        """Maximise the diffuse likelihood over the free variances (log scale)."""
        free = [i for i, name in enumerate(COMPONENTS) if name not in self.fixed]
        base = np.array([self.fixed.get(name, 0.0) for name in COMPONENTS])
        if not free:
            return base, True
        reference = system.reference_variance()

        def variances(theta: np.ndarray) -> np.ndarray:
            out = base.copy()
            out[free] = reference * np.exp(np.clip(theta, -30.0, 30.0))
            return out

        def loss(theta: np.ndarray) -> float:
            try:
                value = -system.filter(variances(theta), store=False).log_likelihood()
            except NumericalError:
                return 1e12
            return value if np.isfinite(value) else 1e12

        best = None
        for start in ([0.0, -4.0, -1.0], [-3.0, -8.0, 0.0], [0.0, -1.0, -6.0]):
            theta = np.array(start)[free]
            result = minimize(loss, theta, method="Nelder-Mead",
                              options={"xatol": 1e-5, "fatol": 1e-9, "maxiter": 600})
            if best is None or result.fun < best.fun - 1e-10:
                best = result
        assert best is not None
        if best.fun >= 1e12:
            raise NumericalError("The likelihood could not be evaluated at any starting value.")
        return variances(best.x), bool(best.success)


# ----------------------------------------------------------------------
# Filter and smoother
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class _System:
    """State layout ``(mu, nu, y, c_1..c_K)`` with fixed effects handled as columns."""

    n: int
    weights: np.ndarray      # (n, K): contribution of y_t to each track
    restart: np.ndarray      # (n, K): the track starts a new row at t
    observed: list[list[tuple[int, float, int]]]  # per period: (track, noise, row)
    columns: np.ndarray      # (n_low, 1 + d): data and aggregated design
    regressors: np.ndarray   # (n, d): design of the fixed effects
    effect_names: tuple[str, ...]

    @classmethod
    def build(cls, data: DisaggregationData, trend: str, noise: np.ndarray) -> _System:
        matrix, n = data.aggregation_matrix, data.n_high
        spans = [(int(np.flatnonzero(row)[0]), int(np.flatnonzero(row)[-1])) for row in matrix]
        track_end: list[int] = []
        track = np.empty(len(spans), dtype=int)
        for i in sorted(range(len(spans)), key=lambda i: spans[i]):
            first, last = spans[i]
            free = next((k for k, end in enumerate(track_end) if end < first), None)
            if free is None:
                free = len(track_end)
                track_end.append(last)
            track_end[free] = last
            track[i] = free
        n_tracks = len(track_end)
        weights, restart = np.zeros((n, n_tracks)), np.zeros((n, n_tracks), dtype=bool)
        observed: list[list[tuple[int, float, int]]] = [[] for _ in range(n)]
        for i, (first, last) in enumerate(spans):
            weights[first:last + 1, track[i]] = matrix[i, first:last + 1]
            restart[first, track[i]] = True
            observed[last].append((int(track[i]), float(noise[i]), i))
        design = [np.ones(n)]
        names = ["initial level"]
        if trend == "linear":
            design.append(np.arange(n, dtype=float))
            names.append("initial slope")
        regressors = np.column_stack([*design, data.indicators])
        aggregated = matrix @ regressors
        scaled = aggregated / np.maximum(np.linalg.norm(aggregated, axis=0), 1e-300)
        if np.linalg.matrix_rank(scaled) < regressors.shape[1]:
            raise InputValidationError(
                "The initial effects and coefficients are not identified: collinear indicators, "
                "or fewer low-frequency values than effects.")
        return cls(n, weights, restart, observed,
                   np.column_stack([data.y_low, aggregated]), regressors,
                   (*names, *data.indicator_names))

    def reference_variance(self) -> float:
        """Order of magnitude of the high-frequency innovations."""
        target, design = self.columns[:, 0], self.columns[:, 1:]
        residual = target - design @ np.linalg.lstsq(design, target, rcond=None)[0]
        size = max(float(np.sum(self.weights ** 2)) / len(target), 1e-300)
        value = float(np.mean(residual ** 2)) / size
        return value if value > 0 else 1e-12 * max(float(np.mean(target ** 2)), 1e-300)

    def _transition(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """``T_t`` and the loadings ``R_t`` of (level, slope, irregular)."""
        k = self.weights.shape[1]
        base = np.array([1.0, 1.0] + [0.0] * (k + 1))
        transition = np.zeros((k + 3, k + 3))
        loading = np.zeros((k + 3, 3))
        transition[0] = transition[2] = base
        transition[1, 1] = 1.0
        loading[0, 0] = loading[1, 1] = loading[2, 0] = loading[2, 2] = 1.0
        w = self.weights[t]
        transition[3:, :2] = w[:, None]
        transition[3:, 3:] = np.diag(np.where(self.restart[t], 0.0, 1.0))
        loading[3:, 0] = loading[3:, 2] = w
        return transition, loading

    def filter(self, variances: np.ndarray, store: bool = True) -> _FilterRun:
        """Kalman filter on the data and on the design columns simultaneously.

        The deviations from the fixed effects start at zero with zero variance;
        the design enters through ``columns`` (observation) and ``regressors``.
        """
        size, width = self.weights.shape[1] + 3, self.columns.shape[1]
        state, cov = np.zeros((size, width)), np.zeros((size, size))
        run = _FilterRun(self, [], [], [])
        for t in range(self.n):
            transition, loading = self._transition(t)
            state = transition @ state
            cov = transition @ cov @ transition.T + (loading * variances) @ loading.T
            updates = []
            for track, noise, row in self.observed[t]:
                gain = cov[:, 3 + track].copy()
                f = float(gain[3 + track]) + noise
                scale = float(variances.sum()) * max(float(np.sum(self.weights[:, track] ** 2))
                                                     / self.n, 1e-300)
                if f <= DEGENERATE_VARIANCE * scale:
                    raise NumericalError(
                        "An observation has no variance under the model: its value is implied by "
                        "the others, or all variances are zero.")
                innovation = self.columns[row] - state[3 + track]
                if store:
                    updates.append((track, f, gain, innovation))
                run.scales.append(f)
                run.innovations.append(innovation)
                state = state + np.outer(gain / f, innovation)
                cov = cov - np.outer(gain, gain) / f
                cov = 0.5 * (cov + cov.T)
            if store:
                run.steps.append(_Step(transition, updates, state, cov, len(run.scales)))
        return run

    def smooth(self, run: _FilterRun) -> _Smoothed:
        """Backward recursion (Durbin and Koopman, 2012, section 6.4)."""
        size, width = self.weights.shape[1] + 3, self.columns.shape[1]
        r, big_n = np.zeros((size, width)), np.zeros((size, size))
        mean, level = np.empty((self.n, width)), np.empty((self.n, width))
        variance = np.empty(self.n)
        for t in range(self.n - 1, -1, -1):
            step = run.steps[t]
            state = step.state + step.cov @ r  # r, N refer to periods after t
            cov = step.cov - step.cov @ big_n @ step.cov
            mean[t], level[t], variance[t] = state[2], state[0], cov[2, 2]
            for track, f, gain, innovation in reversed(step.updates):
                z = np.zeros(size)
                z[3 + track] = 1.0
                shrink = np.eye(size) - np.outer(gain, z) / f
                r = np.outer(z, innovation) / f + shrink.T @ r
                big_n = np.outer(z, z) / f + shrink.T @ big_n @ shrink
            r = step.transition.T @ r
            big_n = step.transition.T @ big_n @ step.transition
        # Deviations are for y - Z d; put the design back (the sign of the columns
        # is that of "data minus design times effects").
        mean[:, 1:] -= self.regressors
        level[:, 1:] -= self._level_design()
        return _Smoothed(mean, level, variance)

    def _level_design(self) -> np.ndarray:
        design = self.regressors.copy()
        first = 2 if "initial slope" in self.effect_names else 1
        design[:, first:] = 0.0
        return design


@dataclass(frozen=True)
class _Step:
    transition: np.ndarray
    updates: list
    state: np.ndarray
    cov: np.ndarray
    n_observed: int


@dataclass
class _FilterRun:
    system: _System
    scales: list[float]
    innovations: list[np.ndarray]
    steps: list[_Step]

    def _moments(self, count: int | None = None) -> tuple[np.ndarray, np.ndarray, float]:
        v = np.asarray(self.innovations[:count])
        f = np.asarray(self.scales[:count])[:, None]
        design = v[:, 1:] / np.sqrt(f)
        target = v[:, 0] / np.sqrt(f[:, 0])
        return design, target, float(np.log(f).sum())

    def effects(self) -> tuple[np.ndarray, np.ndarray]:
        """GLS estimate of the fixed effects and its covariance."""
        design, target, _ = self._moments()
        q, r = np.linalg.qr(design)
        inverse = np.linalg.inv(r)
        return inverse @ (q.T @ target), inverse @ inverse.T

    def log_likelihood(self) -> float:
        """Diffuse log-likelihood (the effects integrated with a flat prior)."""
        design, target, log_f = self._moments()
        q, r = np.linalg.qr(design)
        residual = target - q @ (q.T @ target)
        count = target.size - design.shape[1]
        return float(-0.5 * (count * np.log(2 * np.pi) + log_f + residual @ residual)
                     - np.log(np.abs(np.diag(r))).sum())

    def filtered(self) -> np.ndarray:
        """``E[y_t | observations up to t]`` with effects estimated up to ``t``."""
        width = self.system.regressors.shape[1]
        out = np.full(self.system.n, np.nan)
        effects, previous = None, -1
        for t, step in enumerate(self.steps):
            if step.n_observed != previous:
                previous = step.n_observed
                if previous >= width:
                    design, target, _ = self._moments(previous)
                    norms = np.maximum(np.linalg.norm(design, axis=0), 1e-300)
                    if np.linalg.matrix_rank(design / norms, tol=1e-9) == width:
                        effects = np.linalg.lstsq(design, target, rcond=None)[0]
            if effects is not None:
                out[t] = step.state[2, 0] + (self.system.regressors[t] - step.state[2, 1:]) \
                    @ effects
        return out


@dataclass(frozen=True)
class _Smoothed:
    mean: np.ndarray
    level: np.ndarray
    variance: np.ndarray
