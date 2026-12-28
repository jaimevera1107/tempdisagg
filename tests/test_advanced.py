"""State space, Bayesian, regularised and kernel models against independent references."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from tempdisagg import TemporalDisaggregator, aggregate_constraints, known_values
from tempdisagg.advanced import (
    BayesianDisaggregator,
    KernelHybrid,
    PriorSettings,
    RegularizedRegression,
    StateSpaceDisaggregator,
)
from tempdisagg.advanced.regularized import elastic_net
from tempdisagg.exceptions import InputValidationError, NumericalError


def _sample(seed: int = 0, years: int = 12, k: int = 1, m: int = 4):
    rng = np.random.default_rng(seed)
    n, freq = years * m, "Q" if m == 4 else "M"
    index = pd.period_range("2005-01", periods=n, freq=freq)
    x = pd.DataFrame(rng.normal(0, 1, (n, k)).cumsum(axis=0) * 0.5 + 10, index,
                     [f"x{j}" for j in range(k)])
    y = 20 + 1.5 * x["x0"] + rng.normal(0, 0.5, n).cumsum() + rng.normal(0, 0.3, n)
    low = y.groupby(index.asfreq("Y")).sum()
    low.index = pd.PeriodIndex(low.index, freq="Y")
    return low, x, y


def _dense_structural(data, variances, noise, linear=False):
    """Gaussian conditioning with GLS fixed effects, from the definition of the model."""
    n = data.n_high
    lower = np.tril(np.ones((n, n)))
    s_level, s_slope, s_irregular = variances
    slope = np.tril(lower @ lower, 0) - lower  # slope shock at t moves the level from t + 1
    sigma = s_level * lower @ lower.T + s_slope * slope @ slope.T + s_irregular * np.eye(n)
    design = np.column_stack([np.ones(n), *([np.arange(n)] if linear else []), data.indicators])
    c = data.aggregation_matrix
    v = c @ sigma @ c.T + np.diag(noise)
    vi = np.linalg.inv(v)
    xl = c @ design
    cov_d = np.linalg.inv(xl.T @ vi @ xl)
    d = cov_d @ xl.T @ vi @ data.y_low
    gain = sigma @ c.T @ vi
    mean = design @ d + gain @ (data.y_low - xl @ d)
    q = design - gain @ xl
    variance = np.diag(sigma - gain @ c @ sigma + q @ cov_d @ q.T)
    residual = data.y_low - xl @ d
    loglik = -0.5 * ((data.n_low - design.shape[1]) * np.log(2 * np.pi)
                     + np.linalg.slogdet(v)[1] + np.linalg.slogdet(xl.T @ vi @ xl)[1]
                     + residual @ vi @ residual)
    return mean, np.sqrt(np.maximum(variance, 0)), loglik, d


# ----------------------------------------------------------------------
# State space
# ----------------------------------------------------------------------
@pytest.mark.parametrize("trend", ["level", "linear"])
@pytest.mark.parametrize("noisy", [False, True])
@pytest.mark.parametrize("extra", [False, True])
def test_smoother_equals_gaussian_conditioning(trend: str, noisy: bool, extra: bool) -> None:
    low, x, y = _sample(1, years=7, m=12)
    low.iloc[3] = np.nan  # a missing benchmark
    constraints = []
    if extra:  # rows that overlap the annual ones
        quarter = pd.period_range("2006Q2", periods=2, freq="Q")
        constraints = [
            *aggregate_constraints(pd.Series([y[p.asfreq("M", "start"):p.asfreq("M", "end")].sum()
                                              for p in quarter], index=quarter), "M"),
            *known_values(y.iloc[[40, 77]])]
    weights = pd.Series(np.random.default_rng(5).uniform(0.5, 2, len(x)), index=x.index)
    fixed = {"level": 0.4, "slope": 0.02, "irregular": 0.2}
    if trend == "level":
        del fixed["slope"]
    result = StateSpaceDisaggregator(trend=trend, variances=fixed,
                                     benchmark_variance=2.0 if noisy else 0.0).fit(
        low, x, constraints=constraints, aggregation_weights=weights)
    noise = np.where(result.data.target_rows, 2.0 if noisy else 0.0, 0.0)
    mean, se, loglik, d = _dense_structural(
        result.data, (0.4, fixed.get("slope", 0.0), 0.2), noise, trend == "linear")
    np.testing.assert_allclose(result.values, mean, rtol=1e-8)
    # Variances, not standard errors: where a period is known the dense formula leaves
    # rounding of about 1e-9, whose square root would depend on the processor.
    np.testing.assert_allclose(result.standard_errors ** 2, se ** 2, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(result.effects["estimate"], d, rtol=1e-6)
    assert result.log_likelihood == pytest.approx(loglik, rel=1e-8)
    exact = result.benchmark_residuals[noise == 0]
    assert exact.abs().max() < 1e-7 if len(exact) else True
    if noisy:
        assert result.benchmark_residuals[noise > 0].abs().max() > 1e-3


def test_filter_uses_only_past_observations() -> None:
    low, x, _ = _sample(2)
    model = StateSpaceDisaggregator(variances={"level": 0.3, "irregular": 0.1})
    full = model.fit(low, x)
    for cut in (6, 9):
        partial = low.copy()
        partial.iloc[cut:] = np.nan
        real_time = model.fit(partial, x)
        end = 4 * cut
        np.testing.assert_allclose(full.filtered.iloc[:end], real_time.filtered.iloc[:end],
                                   equal_nan=True)
        assert full.filtered.iloc[end - 1] == pytest.approx(real_time.values.iloc[end - 1])
    assert np.isnan(full.filtered.iloc[0])


def test_random_walk_special_case_is_fernandez() -> None:
    low, x, _ = _sample(3)
    ours = StateSpaceDisaggregator(irregular=False, variances={"level": 1.0}).fit(low, x)
    reference = TemporalDisaggregator("fernandez").fit(low, x)
    np.testing.assert_allclose(ours.values, reference.values, rtol=1e-7)


def test_estimated_variances_maximise_the_likelihood() -> None:
    low, x, _ = _sample(4, years=30)
    best = StateSpaceDisaggregator().fit(low, x)
    for factor in (0.5, 2.0):
        for name in ("level", "irregular"):
            other = {k: v for k, v in best.variances.items() if k != "slope"}
            other[name] *= factor
            assert StateSpaceDisaggregator(variances=other).fit(low, x).log_likelihood \
                <= best.log_likelihood + 1e-7
    scaled = StateSpaceDisaggregator().fit(1e6 * low, x)
    np.testing.assert_allclose(scaled.values, 1e6 * best.values, rtol=1e-4)


def test_noisy_benchmarks_converge_to_exact_ones() -> None:
    low, x, _ = _sample(5)
    fixed = {"level": 0.3, "irregular": 0.1}
    exact = StateSpaceDisaggregator(variances=fixed).fit(low, x)
    close = StateSpaceDisaggregator(variances=fixed, benchmark_variance=1e-8).fit(low, x)
    np.testing.assert_allclose(close.values, exact.values, rtol=1e-6)
    one = pd.Series([4.0], index=low.index[[5]])
    mixed = StateSpaceDisaggregator(variances=fixed, benchmark_variance=one).fit(low, x)
    residual = mixed.benchmark_residuals.abs()
    assert residual.iloc[5] > 1e-3 and residual.drop(low.index[5]).max() < 1e-7


def test_state_space_rejects_unidentified_effects() -> None:
    low, x, _ = _sample(6)
    with pytest.raises(InputValidationError, match="identified"):
        StateSpaceDisaggregator().fit(low, x.assign(copy=2 * x["x0"]))
    with pytest.raises(NumericalError, match="no variance"):
        StateSpaceDisaggregator(variances={"level": 0.0, "irregular": 0.0}).fit(low, x)


# ----------------------------------------------------------------------
# Bayes
# ----------------------------------------------------------------------
def test_posterior_matches_the_analytical_solution() -> None:
    """Fixed rho and tau: compare with textbook conjugate formulas."""
    low, x, _ = _sample(7)
    prior = PriorSettings(rho_grid=(0.7,), tau_grid=(1.3,))
    result = BayesianDisaggregator(prior=prior, n_draws=40000, seed=1).fit(low, x)
    data = result.data
    n, c = data.n_high, data.aggregation_matrix
    sigma = 0.7 ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    z = np.column_stack([np.ones(n), data.indicators])
    vi = np.linalg.inv(c @ sigma @ c.T)
    zl = c @ z
    # The prior is on the slope; with a flat intercept, centring is immaterial.
    precision = zl.T @ vi @ zl + np.diag([0.0, data.indicators.var() / 1.3 ** 2])
    cov = np.linalg.inv(precision)
    b = cov @ zl.T @ vi @ data.y_low
    quadratic = data.y_low @ vi @ data.y_low - b @ precision @ b
    nu = data.n_low - 1
    gain = sigma @ c.T @ vi
    mean = z @ b + gain @ (data.y_low - zl @ b)
    q = z - gain @ zl
    scale = np.diag(sigma - gain @ c @ sigma + q @ cov @ q.T) * quadratic / nu
    sd = np.sqrt(scale * nu / (nu - 2))
    np.testing.assert_allclose(result.values, mean, atol=5 * sd.max() / np.sqrt(40000))
    np.testing.assert_allclose(result.draws.std(axis=1), sd, rtol=0.03)
    assert result.parameters["sigma2"].mean() == pytest.approx(quadratic / (nu - 2), rel=0.03)
    assert result.parameters["x0"].mean() == pytest.approx(b[1], rel=0.02)


def test_every_draw_meets_exact_benchmarks_and_noisy_ones_do_not() -> None:
    low, x, y = _sample(8)
    known = known_values(y.iloc[[2]])
    exact = BayesianDisaggregator(n_draws=300).fit(low, x, constraints=known)
    assert exact.diagnostics()["coherence_error"] < 1e-7
    np.testing.assert_allclose(exact.draws.iloc[2], y.iloc[2], rtol=1e-8)
    noisy = BayesianDisaggregator(prior=PriorSettings(noise_grid=(0.1, 1.0, 10.0)),
                                  n_draws=300).fit(low, x)
    assert noisy.diagnostics()["coherence_error"] > 1e-3
    assert set(noisy.parameters["kappa"]) <= {0.1, 1.0, 10.0}


def test_grid_posterior_is_the_marginal_likelihood() -> None:
    """Ratios of grid probabilities equal ratios of multivariate-t densities x prior."""
    low, x, _ = _sample(9, years=8)
    prior = PriorSettings(rho_grid=(0.2, 0.8), tau_grid=(0.5, 5.0))
    result = BayesianDisaggregator(prior=prior, n_draws=10).fit(low, x)
    data = result.data
    n, c = data.n_high, data.aggregation_matrix
    logs = []
    for rho, tau in result.grid_posterior[["rho", "tau"]].to_numpy():
        sigma = rho ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        slope_var = tau ** 2 / data.indicators.var()
        centred = data.indicators[:, 0] - data.indicators.mean()
        v = c @ (sigma + slope_var * np.outer(centred, centred)) @ c.T
        one = c.sum(axis=1)
        vi = np.linalg.inv(v)
        a = one @ vi @ one
        rss = data.y_low @ vi @ data.y_low - (one @ vi @ data.y_low) ** 2 / a
        logs.append(-0.5 * np.linalg.slogdet(v)[1] - 0.5 * np.log(a)
                    - 0.5 * (data.n_low - 1) * np.log(rss) + prior.log_prior(rho, tau))
    expected = np.exp(np.array(logs) - np.max(logs))
    np.testing.assert_allclose(result.grid_posterior["probability"],
                               expected / expected.sum(), rtol=1e-8)


def test_credible_intervals_cover_and_parameters_adapt() -> None:
    hits = total = 0
    for seed in range(40):
        rng = np.random.default_rng(1000 + seed)
        index = pd.period_range("2000Q1", periods=80, freq="Q")
        x = pd.Series(rng.normal(size=80).cumsum(), index=index, name="x")
        u = np.zeros(80)
        u[0] = rng.normal() / 0.8
        for t in range(1, 80):
            u[t] = 0.6 * u[t - 1] + rng.normal()
        y = 5 + 1.0 * x + u
        low = y.groupby(index.asfreq("Y")).sum()
        band = BayesianDisaggregator(n_draws=400, seed=seed).fit(low, x).interval(0.9)
        hits += int(((band["lower"] <= y) & (y <= band["upper"])).sum())
        total += 80
    assert 0.86 < hits / total < 0.95


def test_bayes_without_indicator_and_functionals() -> None:
    low, _, _ = _sample(10)
    result = BayesianDisaggregator(n_draws=200).fit(low, high_freq="Q")
    growth = result.summarize(lambda path: 100 * (path.iloc[-1] / path.iloc[-2] - 1))
    assert growth["lower"] < growth["mean"] < growth["upper"]
    again = BayesianDisaggregator(n_draws=200).fit(low, high_freq="Q")
    pd.testing.assert_frame_equal(result.draws, again.draws)


# ----------------------------------------------------------------------
# Regularisation
# ----------------------------------------------------------------------
@pytest.mark.parametrize("l1_ratio", [0.0, 1.0])
def test_vanishing_penalty_is_chow_lin(l1_ratio: float) -> None:
    low, x, _ = _sample(11, years=20, k=3)
    result = RegularizedRegression(l1_ratio=l1_ratio, penalty=1e-9, rho=0.6).fit(low, x)
    reference = TemporalDisaggregator("chow-lin-fixed", fixed_rho=0.6).fit(low, x)
    np.testing.assert_allclose(result.values, reference.values, rtol=1e-6)
    np.testing.assert_allclose(result.coefficients[1:], reference.coefficients[1:], rtol=1e-4)


@pytest.mark.parametrize("l1_ratio", [0.3, 1.0])
def test_elastic_net_satisfies_the_subgradient_conditions(l1_ratio: float) -> None:
    rng = np.random.default_rng(12)
    design, target = rng.normal(size=(15, 40)), rng.normal(size=15)
    penalty = 0.15
    beta = elastic_net(design, target, penalty, l1_ratio)
    gradient = design.T @ (target - design @ beta) / 15 - penalty * (1 - l1_ratio) * beta
    on = beta != 0
    np.testing.assert_allclose(gradient[on], penalty * l1_ratio * np.sign(beta[on]), atol=1e-8)
    assert np.all(np.abs(gradient[~on]) <= penalty * l1_ratio + 1e-8) and 0 < on.sum() < 40


def test_lasso_path_against_a_reference_solver() -> None:
    """Same optimum as bounded least squares on the split b = u - v, u, v >= 0."""
    from scipy.optimize import minimize
    for seed in range(25):
        rng = np.random.default_rng(100 + seed)
        n, k = 12, 20
        design = rng.normal(size=(n, k)) + rng.normal(size=(n, 1))  # correlated
        target = rng.normal(size=n)
        penalty = 10 ** rng.uniform(-3, -0.5)

        def loss(b, design=design, target=target, penalty=penalty, n=n):
            return np.sum((target - design @ b) ** 2) / (2 * n) + penalty * np.abs(b).sum()

        def split(z, k=k, design=design, target=target, penalty=penalty, n=n):
            b = z[:k] - z[k:]
            r = design @ b - target
            g = design.T @ r / n
            return r @ r / (2 * n) + penalty * z.sum(), np.r_[g + penalty, -g + penalty]

        reference = minimize(split, np.zeros(2 * k), jac=True, bounds=[(0, None)] * (2 * k),
                             method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-10,
                                                         "maxiter": 50000, "maxfun": 100000})
        ours = loss(elastic_net(design, target, penalty, 1.0))
        assert ours <= reference.fun + 1e-9


def test_ridge_dual_and_primal_agree() -> None:
    rng = np.random.default_rng(13)
    design, target = rng.normal(size=(12, 30)), rng.normal(size=12)
    direct = np.linalg.solve(design.T @ design + 12 * 0.2 * np.eye(30), design.T @ target)
    np.testing.assert_allclose(elastic_net(design, target, 0.2, 0.0), direct)


def test_sparse_selection_with_more_indicators_than_targets() -> None:
    rng = np.random.default_rng(14)
    index = pd.period_range("1990Q1", periods=120, freq="Q")
    x = pd.DataFrame(rng.normal(size=(120, 60)), index, [f"v{j}" for j in range(60)])
    y = 10 + 3 * x["v3"] - 2 * x["v17"] + rng.normal(0, 0.3, 120)
    low = y.groupby(index.asfreq("Y")).sum()
    result = RegularizedRegression(rho=0.0).fit(low, x)
    assert {"v3", "v17"} <= set(result.selected) and len(result.selected) < 25
    error = float(np.sqrt(np.mean((result.values - y) ** 2)))
    uniform = float(np.sqrt(np.mean((y - low.to_numpy().repeat(4) / 4) ** 2)))
    assert error < 0.35 * uniform
    np.testing.assert_allclose(result.values.groupby(index.asfreq("Y")).sum(), low)
    with pytest.raises(NumericalError, match="not identified"):
        RegularizedRegression(penalty=0.0, l1_ratio=0.0, rho=0.0).fit(low, x)


@pytest.mark.parametrize("model", [RegularizedRegression(rho=(0.0, 0.5)), KernelHybrid()])
def test_selection_never_uses_later_information(model) -> None:
    """Errors at an origin do not change when everything after it changes."""
    low, x, _ = _sample(15, years=14, k=2)
    base = model.fit(low, x).selection
    changed_low, changed_x = low.copy(), x.copy()
    changed_low.iloc[-3:] *= 5
    changed_x.iloc[-12:] += 40
    other = model.fit(changed_low, changed_x).selection
    unaffected = list(base.columns[:-3])
    assert len(unaffected) == 4
    np.testing.assert_allclose(base[unaffected], other[unaffected], rtol=1e-6, atol=1e-7)
    assert not np.allclose(base[base.columns[-1]], other[other.columns[-1]])


# ----------------------------------------------------------------------
# Kernel hybrid
# ----------------------------------------------------------------------
def _non_linear(seed: int = 16):
    rng = np.random.default_rng(seed)
    index = pd.period_range("1980Q1", periods=200, freq="Q")
    x = pd.Series(rng.uniform(-2, 2, 200), index=index, name="x")
    y = 20 + 4 * x ** 2 + rng.normal(0, 0.3, 200)
    low = y.groupby(index.asfreq("Y")).sum()
    low.index = pd.PeriodIndex(low.index, freq="Y")
    return low, x, y


def test_kernel_recovers_a_non_linear_relation_from_aggregates() -> None:
    low, x, y = _non_linear()

    def rmse(estimate: pd.Series) -> float:
        return float(np.sqrt(np.mean((estimate - y) ** 2)))

    hybrid = KernelHybrid().fit(low, x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        linear = TemporalDisaggregator("chow-lin-maxlog").fit(low, x)
    uniform = TemporalDisaggregator("uniform").fit(low, high_freq="Q")
    assert rmse(hybrid.values) < 0.35 * min(rmse(linear.values), rmse(uniform.values))
    np.testing.assert_allclose(hybrid.values.groupby(x.index.asfreq("Y")).sum(), low)
    # Ablation: the projection makes the signal coherent and does not worsen it.
    assert np.abs(hybrid.signal.groupby(x.index.asfreq("Y")).sum() - low).max() > 1e-3
    assert rmse(hybrid.values) <= rmse(hybrid.signal) * 1.02


def test_kernel_dual_solves_the_primal_problem() -> None:
    """Perturbing the fitted function never lowers the penalised aggregate loss."""
    low, x, _ = _non_linear(17)
    low, x = low.iloc[:15], x.iloc[:60]
    result = KernelHybrid(length_scale=1.0, penalty=0.1, rho=0.5).fit(low, x)
    data = result.data
    z = (data.indicators - data.indicators.mean(axis=0)) / data.indicators.std(axis=0)
    kernel = np.exp(-0.5 * (z - z.T) ** 2)
    c = data.aggregation_matrix
    v = c @ 0.5 ** np.abs(np.subtract.outer(np.arange(60), np.arange(60))) @ c.T
    lam = 0.1 * np.trace(c @ kernel @ c.T) / np.trace(v)
    vi = np.linalg.inv(v)

    def loss(level: float, a: np.ndarray) -> float:
        r = data.y_low - c @ (level + kernel @ a)
        return float(r @ vi @ r + lam * a @ kernel @ a)

    one = c.sum(axis=1)
    si = np.linalg.inv(c @ kernel @ c.T + lam * v)
    level = one @ si @ data.y_low / (one @ si @ one)
    a = c.T @ si @ (data.y_low - level * one)
    np.testing.assert_allclose(result.signal, level + kernel @ a, rtol=1e-8)
    rng = np.random.default_rng(0)
    for _ in range(30):
        assert loss(level + 1e-3 * rng.normal(), a + 1e-3 * rng.normal(size=60)) \
            >= loss(level, a) - 1e-9
