"""Bayesian temporal disaggregation with a hierarchical Gaussian model.

Model
-----
    y = X b + u,   u ~ N(0, s2 Sigma(rho))              high frequency
    y_l = C y + v, v ~ N(0, s2 kappa I)                 benchmarks (kappa = 0: exact)
    b_0 ~ flat (intercept),  b_j | s2, tau ~ N(0, s2 tau^2 / m_j)   shrinkage
    p(s2) ~ 1/s2,  rho ~ prior,  tau ~ half-Cauchy,  kappa ~ prior

``m_j`` is the variance of indicator ``j``, so that the prior does not depend on
units: ``tau`` is the typical effect of one standard deviation of an indicator,
in residual standard deviations. It is unknown and shared by the coefficients
(the hierarchical level), so the data decide how much to shrink.

Computation
-----------
Given ``theta = (rho, tau, kappa)`` everything is conjugate: ``b`` and ``s2`` are
integrated analytically and the marginal likelihood ``p(y_l | theta)`` has a
closed form. The posterior of ``theta`` is evaluated on a grid and draws are
*independent*:

1. ``theta`` from its (discretised) posterior;
2. ``s2 | theta`` inverse gamma, ``b | s2, theta`` normal;
3. the path ``y | b, s2, theta, y_l`` by conditional simulation (draw from the
   prior, then correct with the Kalman-type gain).

There is no Markov chain and hence no burn-in or autocorrelation. What must be
checked instead is the grid: :meth:`BayesResult.diagnostics` reports the posterior
mass on its edges and the Monte Carlo error of the summaries.

With exact benchmarks every draw satisfies ``C y = y_l``.

References
----------
Chow and Lin (1971); Gelman, A. (2006). Prior distributions for variance parameters in
hierarchical models. Bayesian Analysis 1(3), 515-534.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.special import gammaln, logsumexp

from tempdisagg.advanced._common import align
from tempdisagg.core.aggregation import Conversion
from tempdisagg.core.constraints import LinearConstraint
from tempdisagg.core.data import DisaggregationData
from tempdisagg.core.linalg import cholesky_lower
from tempdisagg.covariance import AR1Covariance
from tempdisagg.exceptions import InputValidationError


@dataclass(frozen=True)
class PriorSettings:
    """Priors of the hyperparameters, on the grids where they are evaluated.

    Parameters
    ----------
    rho_grid : sequence, default 0 to 0.98
        Support of ``rho``.
    rho_prior : (a, b), default (1, 1)
        Beta prior on ``(rho - min) / (max - min)`` of (-1, 1) mapped to (0, 1).
    tau_grid : sequence, default 0.03 to 300 (logarithmic)
        Support of the global scale of the coefficients.
    tau_scale : float, default 5.0
        Scale of the half-Cauchy prior of ``tau``.
    noise_grid : sequence, default (0,)
        Support of ``kappa``, the variance of the benchmark error relative to
        ``s2``. ``(0,)`` means exact benchmarks; several positive values with
        equal prior weight make the benchmarks noisy.
    """

    rho_grid: Sequence[float] = tuple(np.round(np.linspace(0.0, 0.98, 25), 4))
    rho_prior: tuple[float, float] = (1.0, 1.0)
    tau_grid: Sequence[float] = tuple(np.logspace(np.log10(0.03), np.log10(300), 25))
    tau_scale: float = 5.0
    noise_grid: Sequence[float] = (0.0,)

    def __post_init__(self) -> None:
        if not all(-1 < r < 1 for r in self.rho_grid) or not len(self.rho_grid):
            raise InputValidationError("rho_grid must lie inside (-1, 1).")
        if not all(t > 0 for t in self.tau_grid) or not len(self.tau_grid) or self.tau_scale <= 0:
            raise InputValidationError("tau_grid and tau_scale must be positive.")
        if not all(k >= 0 for k in self.noise_grid) or not len(self.noise_grid):
            raise InputValidationError("noise_grid must be non-negative.")
        if min(self.rho_prior) <= 0:
            raise InputValidationError("rho_prior parameters must be positive.")

    def log_prior(self, rho: float, tau: float) -> float:
        """Log prior density up to a constant (``tau`` on the log scale of its grid)."""
        a, b = self.rho_prior
        unit = 0.5 * (rho + 1.0)
        return float((a - 1) * np.log(unit) + (b - 1) * np.log1p(-unit)
                     - np.log1p((tau / self.tau_scale) ** 2) + np.log(tau))


@dataclass(frozen=True)
class BayesResult:
    """Posterior of the high-frequency series.

    Attributes
    ----------
    draws : pd.DataFrame
        Trajectories: one row per high-frequency period, one column per draw.
    parameters : pd.DataFrame
        Draws of ``rho``, ``tau``, ``kappa``, ``sigma2`` and the coefficients.
    grid_posterior : pd.DataFrame
        Posterior probability of every grid point.
    data : DisaggregationData
    """

    draws: pd.DataFrame
    parameters: pd.DataFrame
    grid_posterior: pd.DataFrame
    data: DisaggregationData = field(repr=False)
    _low_draws: np.ndarray = field(repr=False, default_factory=lambda: np.empty(0))

    @property
    def values(self) -> pd.Series:
        """Posterior mean."""
        return self.draws.mean(axis=1).rename("estimate")

    def interval(self, level: float = 0.95) -> pd.DataFrame:
        """Pointwise equal-tailed credible interval."""
        if not 0 < level < 1:
            raise InputValidationError("level must lie in (0, 1).")
        tail = 0.5 * (1 - level)
        q = self.draws.quantile([tail, 1 - tail], axis=1).T
        return pd.DataFrame({"estimate": self.values, "lower": q.iloc[:, 0],
                             "upper": q.iloc[:, 1]})

    def summarize(self, statistic: Callable[[pd.Series], float], level: float = 0.95
                  ) -> pd.Series:
        """Posterior of any function of the path, e.g. a growth rate or a maximum."""
        sample = np.array([statistic(self.draws[c]) for c in self.draws], dtype=float)
        tail = 0.5 * (1 - level)
        return pd.Series({"mean": sample.mean(), "sd": sample.std(ddof=1),
                          "lower": np.quantile(sample, tail),
                          "upper": np.quantile(sample, 1 - tail)})

    def diagnostics(self) -> pd.Series:
        """Quality of the computation.

        ``*_low_edge`` / ``*_high_edge``: posterior mass on the ends of each grid
        (large values: widen it, unless the end is a natural limit such as
        ``rho = 0``). ``monte_carlo_error``: largest standard error of the
        posterior means relative to the posterior standard deviation.
        ``coherence_error``: largest deviation of any draw from the benchmarks.
        """
        out = {}
        for name in ("rho", "tau", "kappa"):
            marginal = self.grid_posterior.groupby(name)["probability"].sum()
            if len(marginal) > 1:
                out[f"{name}_low_edge"] = float(marginal.iloc[0])
                out[f"{name}_high_edge"] = float(marginal.iloc[-1])
        out["n_draws"] = float(self.draws.shape[1])
        out["monte_carlo_error"] = 1.0 / np.sqrt(self.draws.shape[1])
        out["coherence_error"] = float(np.max(np.abs(self._low_draws
                                                     - self.data.y_low[:, None])))
        return pd.Series(out)


class BayesianDisaggregator:
    """Sample the posterior of the hierarchical Gaussian model.

    Parameters
    ----------
    conversion : str, default "sum"
    prior : PriorSettings, optional
    n_draws : int, default 2000
    seed : int, default 0
    """

    def __init__(self, conversion: Conversion | str = Conversion.SUM,
                 prior: PriorSettings | None = None, n_draws: int = 2000, seed: int = 0) -> None:
        if n_draws < 2:
            raise InputValidationError("n_draws must be at least 2.")
        self.conversion = Conversion.parse(conversion)
        self.prior = prior or PriorSettings()
        self.n_draws = int(n_draws)
        self.seed = seed

    def fit(
        self, y_low: pd.Series, indicators: pd.Series | pd.DataFrame | None = None,
        high_freq: str | None = None, constraints: Sequence[LinearConstraint] = (),
        aggregation_weights: pd.Series | None = None,
    ) -> BayesResult:
        """Return posterior draws (arguments as in ``TemporalDisaggregator.fit``)."""
        data = align(y_low, indicators, self.conversion, high_freq, constraints,
                     aggregation_weights)
        if data.n_low < 3:
            raise InputValidationError("At least three low-frequency values are required.")
        rng = np.random.default_rng(self.seed)
        points = self._grid_posterior(data)
        weights = np.exp([p.log_weight for p in points])
        weights = weights / weights.sum()
        counts = rng.multinomial(self.n_draws, weights)
        paths, parameters = [], []
        for point, count in zip(points, counts, strict=True):
            if count:
                path, parameter = point.sample(data, int(count), rng)
                paths.append(path)
                parameters.append(parameter)
        path = np.hstack(paths)
        real = ~data.artificial_high
        grid = pd.DataFrame({"rho": [p.rho for p in points], "tau": [p.tau for p in points],
                             "kappa": [p.kappa for p in points], "probability": weights})
        # Draws are grouped by grid point; shuffle so that any subset is a sample.
        order = rng.permutation(self.n_draws)
        return BayesResult(
            draws=pd.DataFrame(path[real][:, order], index=data.high_index[real]),
            parameters=pd.concat(parameters, ignore_index=True).iloc[order]
            .reset_index(drop=True),
            grid_posterior=grid, data=data,
            _low_draws=data.aggregation_matrix @ path)

    def _grid_posterior(self, data: DisaggregationData) -> list[_GridPoint]:
        prior, points = self.prior, []
        taus = prior.tau_grid if data.has_indicators else (1.0,)
        spread = data.indicators.var(axis=0)
        if np.any(spread == 0):
            raise InputValidationError("Constant indicators are not allowed: the model already "
                                       "has an intercept.")
        centred = data.indicators - data.indicators.mean(axis=0)
        design = np.column_stack([np.ones(data.n_high), centred])
        for rho in prior.rho_grid:
            factor = AR1Covariance().factor(rho, data.n_high)
            cross = factor.apply(factor.apply_transpose(data.aggregation_matrix.T))
            variance = data.aggregation_matrix @ cross
            variance = 0.5 * (variance + variance.T)
            for tau, kappa in itertools.product(taus, prior.noise_grid):
                points.append(_GridPoint.build(
                    data, design, spread, rho, tau, kappa, cross, variance,
                    prior.log_prior(rho, tau) if data.has_indicators
                    else prior.log_prior(rho, 1.0)))
        top = logsumexp([p.log_weight for p in points])
        for point in points:
            point.log_weight -= top
        return points


@dataclass
class _GridPoint:
    """Conjugate posterior of ``(b, s2)`` for one ``theta``."""

    rho: float
    tau: float
    kappa: float
    cross: np.ndarray
    root: np.ndarray          # Cholesky of C Sigma C' + kappa I
    design: np.ndarray
    mean: np.ndarray          # posterior mean of b
    precision_root: np.ndarray
    shape: float
    rate: float
    log_weight: float

    @classmethod
    def build(cls, data: DisaggregationData, design: np.ndarray, spread: np.ndarray, rho: float,
              tau: float, kappa: float, cross: np.ndarray, variance: np.ndarray,
              log_prior: float) -> _GridPoint:
        n_low = data.n_low
        root = cholesky_lower(variance + kappa * np.eye(n_low), "V")
        z = linalg.solve_triangular(root, data.aggregation_matrix @ design, lower=True)
        w = linalg.solve_triangular(root, data.y_low, lower=True)
        prior_precision = np.concatenate([[0.0], spread / tau ** 2])
        precision_root = cholesky_lower(z.T @ z + np.diag(prior_precision), "Posterior precision")
        mean = linalg.cho_solve((precision_root, True), z.T @ w)
        # b has a proper prior except for the intercept (flat): n_l - 1 effective.
        shape = 0.5 * (n_low - 1)
        rate = 0.5 * float(np.sum((w - z @ mean) ** 2) + mean @ (prior_precision * mean))
        log_weight = (
            log_prior - np.log(np.diag(root)).sum() - np.log(np.diag(precision_root)).sum()
            + 0.5 * np.log(prior_precision[1:]).sum() - shape * np.log(rate) + gammaln(shape))
        return cls(rho, tau, kappa, cross, root, design, mean, precision_root, shape, rate,
                   float(log_weight))

    def sample(self, data: DisaggregationData, count: int, rng: np.random.Generator
               ) -> tuple[np.ndarray, pd.DataFrame]:
        """Draw ``count`` paths and parameters."""
        sigma2 = self.rate / rng.gamma(self.shape, 1.0, count)
        sigma = np.sqrt(sigma2)
        noise = rng.normal(size=(self.mean.size, count))
        beta = self.mean[:, None] + sigma * linalg.solve_triangular(
            self.precision_root, noise, lower=True, trans="T")
        factor = AR1Covariance().factor(self.rho, data.n_high)
        prior_path = self.design @ beta + sigma * factor.apply(rng.normal(size=(data.n_high,
                                                                               count)))
        low = data.aggregation_matrix @ prior_path
        if self.kappa > 0:
            low = low + sigma * np.sqrt(self.kappa) * rng.normal(size=low.shape)
        gain = linalg.cho_solve((self.root, True), data.y_low[:, None] - low)
        path = prior_path + self.cross @ gain
        centre = data.indicators.mean(axis=0)
        frame = pd.DataFrame({"rho": self.rho, "tau": self.tau, "kappa": self.kappa,
                              "sigma2": sigma2, "(Intercept)": beta[0] - centre @ beta[1:]})
        for j, name in enumerate(data.indicator_names):
            frame[name] = beta[j + 1]
        return path, frame
