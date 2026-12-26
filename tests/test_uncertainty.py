"""Parametric bootstrap, reconciled draws, real-time vintages and selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tempdisagg import (
    Candidate,
    Fernandez,
    InputValidationError,
    RealTimeCandidate,
    SelectionRule,
    SystemReconciler,
    TemporalDisaggregator,
    VintageSeries,
    backtest,
    hierarchy_links,
    parametric_bootstrap,
    real_time_evaluation,
    reconcile_draws,
)
from tests.conftest import make_quarterly_problem, quiet_fit

DRAWS = 1500


# ----------------------------------------------------------------------
# Bootstrap
# ----------------------------------------------------------------------
@pytest.mark.parametrize("model", [
    TemporalDisaggregator("chow-lin-fixed", fixed_rho=0.7),
    TemporalDisaggregator(Fernandez()), TemporalDisaggregator("ols", "average")])
def test_with_known_rho_the_bootstrap_gives_the_analytic_answer(
        model: TemporalDisaggregator) -> None:
    annual, x, _ = make_quarterly_problem(n_years=15)
    result = quiet_fit(model, annual, x)
    boot = parametric_bootstrap(result, DRAWS, seed=1)
    # Standard error of a standard deviation: 1 / sqrt(2 draws) = 1.8%.
    np.testing.assert_allclose(boot.std_error, result.prediction_se, rtol=0.10)
    quantile = stats.t.ppf(0.975, result.regression.df_resid)
    ratio = boot.studentised.abs().quantile(0.95) / quantile
    assert ratio.mean() == pytest.approx(1.0, abs=0.03)
    aggregate = boot.errors.to_numpy() @ result.data.aggregation_matrix.T
    assert np.abs(aggregate).max() < 1e-7


def test_rho_is_estimated_again_in_every_draw() -> None:
    annual, x, _ = make_quarterly_problem(n_years=15)
    model = TemporalDisaggregator("chow-lin-maxlog", truncated_rho=-1)
    result = quiet_fit(model, annual, x)
    boot = parametric_bootstrap(result, 100, seed=5)
    assert boot.rho.nunique() > 60
    # The estimate changes little with rho, so both errors have a similar size.
    np.testing.assert_allclose((boot.std_error / result.prediction_se).mean(), 1.0, atol=0.15)


def test_periods_fixed_by_the_data_have_no_error() -> None:
    annual, x, truth = make_quarterly_problem(n_years=12)
    last = truth.groupby(truth.index.asfreq("Y")).last()
    last.index = pd.PeriodIndex(last.index, freq="Y")
    result = quiet_fit(TemporalDisaggregator("fernandez", "last"), last, x)
    band = parametric_bootstrap(result, 30).interval()
    fourth = band.index.quarter == 4
    np.testing.assert_allclose(band["upper"][fourth], band["lower"][fourth], rtol=1e-6)
    assert (band["upper"] > band["lower"])[~fourth].all()


def test_bootstrap_is_reproducible_and_rejects_unsuitable_fits() -> None:
    annual, x, _ = make_quarterly_problem(n_years=12)
    result = quiet_fit(TemporalDisaggregator("chow-lin-maxlog"), annual, x)
    first, second = (parametric_bootstrap(result, 25, seed=3) for _ in range(2))
    pd.testing.assert_frame_equal(first.errors, second.errors)
    assert len(first.rho) == 25
    denton = quiet_fit(TemporalDisaggregator("denton-cholette"), annual, x.iloc[:, 0])
    padded = quiet_fit(TemporalDisaggregator("fernandez", padding=1), annual, x)
    for fit in (denton, padded):
        with pytest.raises(InputValidationError):
            parametric_bootstrap(fit, 25)
    with pytest.raises(InputValidationError):
        parametric_bootstrap(result, 3)
    with pytest.raises(InputValidationError):
        first.interval(1.0)


def test_reconciliation_carries_the_uncertainty() -> None:
    annual, x, _ = make_quarterly_problem(n_years=12)
    model = TemporalDisaggregator("fernandez")
    results = {"a": quiet_fit(model, annual, x), "b": quiet_fit(model, 2 * annual + 50, x)}
    results["total"] = quiet_fit(model, 3 * annual + 50, x)
    draws = {name: parametric_bootstrap(fit, 60, seed=i).draws()
             for i, (name, fit) in enumerate(results.items())}
    links = hierarchy_links({"total": ["a", "b"]})
    output = reconcile_draws(SystemReconciler("additive"), results, draws, links)
    np.testing.assert_allclose(output["a"] + output["b"], output["total"], rtol=1e-8)
    for name, fit in results.items():
        aggregate = output[name].to_numpy() @ fit.data.aggregation_matrix.T
        np.testing.assert_allclose(aggregate, np.tile(fit.data.y_low, (60, 1)), rtol=1e-8)
    # The total has its own information plus that of its parts.
    assert output["total"].std().mean() < draws["total"].std().mean()
    with pytest.raises(InputValidationError):
        reconcile_draws(SystemReconciler(), results, {"a": draws["a"]}, links)


# ----------------------------------------------------------------------
# Vintages
# ----------------------------------------------------------------------
def _vintages() -> tuple[VintageSeries, VintageSeries, pd.Series]:
    """Annual target published in March; quarterly indicator 45 days after the quarter."""
    annual, x, _ = make_quarterly_problem(n_years=12)
    return (VintageSeries.from_final(annual, 75), VintageSeries.from_final(x.iloc[:, 0], 45),
            annual)


def test_as_of_returns_only_what_was_published() -> None:
    periods = pd.period_range("2020", periods=3, freq="Y")
    table = pd.DataFrame({"2023-03-01": [1.2, 2.1, 3.0], "2021-03-01": [1.0, np.nan, np.nan],
                          "2022-03-01": [1.1, 2.0, np.nan]}, index=periods)
    series = VintageSeries(table)
    assert series.releases.is_monotonic_increasing
    assert series.as_of("2021-02-28").empty
    assert series.as_of("2022-12-31").tolist() == [1.1, 2.0]
    assert series.first_release().tolist() == [1.0, 2.0, 3.0]
    assert series.latest().tolist() == [1.2, 2.1, 3.0]


def test_estimates_do_not_depend_on_figures_published_later() -> None:
    target, indicator, _ = _vintages()
    last = target.releases[-1]
    origins = [target.releases[-4], target.releases[-3], target.releases[-2]]
    candidates = {"m": RealTimeCandidate(TemporalDisaggregator("fernandez"), {"x": indicator})}
    base = real_time_evaluation(target, candidates, origins)
    changed = target.table.copy()
    changed.loc[:, last] = changed.loc[:, last] * 7
    other = real_time_evaluation(VintageSeries(changed), candidates, origins)
    pd.testing.assert_frame_equal(base.estimates["m"], other.estimates["m"])
    assert base.pseudo and base.samples["n_targets"].tolist() == [9, 10, 11]


def test_revision_is_split_between_revised_inputs_and_news() -> None:
    target, indicator, _ = _vintages()
    first, second = target.releases[-3], target.releases[-2]
    candidates = {"m": RealTimeCandidate(TemporalDisaggregator("fernandez"), {"x": indicator})}
    pure_news = real_time_evaluation(target, candidates, [first, second]).revisions
    np.testing.assert_allclose(pure_news["inputs"], 0.0, atol=1e-8)
    assert pure_news["news"].abs().max() > 1e-6

    # A release that only revises an old year: everything is an input revision.
    middle = first + pd.Timedelta(days=5)
    table = target.table.copy()
    table[middle] = table[first] * np.where(np.arange(len(table)) == 3, 1.02, 1.0)
    frozen = VintageSeries(table)
    only_inputs = real_time_evaluation(frozen, candidates, [first, middle]).revisions
    np.testing.assert_allclose(only_inputs["news"], 0.0, atol=1e-8)
    assert only_inputs["inputs"].abs().max() > 0
    np.testing.assert_allclose(only_inputs["total"],
                               only_inputs["inputs"] + only_inputs["news"], atol=1e-9)


def test_real_time_predictions_delays_and_failures() -> None:
    target, indicator, annual = _vintages()
    late = VintageSeries.from_final(indicator.latest(), 5000)
    release = target.releases[-2]
    origin = target.releases[-1] - pd.Timedelta(days=1)  # year known for the indicator only
    result = real_time_evaluation(target, {
        "ok": RealTimeCandidate(TemporalDisaggregator("fernandez"), {"x": indicator}),
        "late": RealTimeCandidate(TemporalDisaggregator("fernandez"), {"x": late}),
        "none": RealTimeCandidate(TemporalDisaggregator("denton-cholette"))},
        [release, origin], high_freq="Q")
    ahead = result.predictions
    row = ahead[(ahead["candidate"] == "ok") & (ahead["origin"] == origin)].iloc[0]
    assert row["period"] == annual.index[-1] and row["latest"] == annual.iloc[-1]
    expected = backtest(annual, {"ok": Candidate(TemporalDisaggregator("fernandez"),
                                                 indicator.latest().rename("x"))}, holdout=1)
    assert row["prediction"] == pytest.approx(expected.predictions["ok"].iloc[0])
    assert len(result.failures["late"]) == 2
    assert result.summary().loc["none", "n_predictions"] == 0


def test_vintage_inputs_are_validated() -> None:
    index = pd.period_range("2020", periods=2, freq="Y")
    for bad in (pd.DataFrame({"x": [1, 2]}, index=index), pd.DataFrame(index=index),
                pd.DataFrame({"2021-01-01": [1.0, 2.0]})):
        with pytest.raises(InputValidationError):
            VintageSeries(bad)
    target, indicator, _ = _vintages()
    candidate = {"m": RealTimeCandidate(TemporalDisaggregator("fernandez"), {"x": indicator})}
    for origins in ([], ["2022-01-01", "2021-01-01"]):
        with pytest.raises(InputValidationError):
            real_time_evaluation(target, candidate, origins)


# ----------------------------------------------------------------------
# Selection
# ----------------------------------------------------------------------
def test_the_rule_keeps_the_preferred_method_unless_another_is_clearly_better() -> None:
    annual, x, _ = make_quarterly_problem(n_years=20)
    result = backtest(annual, {
        "rw": Candidate(TemporalDisaggregator("fernandez"), x),
        "ar1": Candidate(TemporalDisaggregator("chow-lin-maxlog"), x)}, holdout=5)
    metric = result.summary()["RMSE"]
    worst, best = metric.idxmax(), metric.idxmin()
    gap = metric.max() / metric.min() - 1
    assert SelectionRule([worst, best], tolerance=gap * 1.01).select(result).chosen == worst
    strict = SelectionRule([worst, best], tolerance=0.0).select(result)
    assert strict.chosen == best and "lowest" in strict.reason
    for bad in ({"preference": ["rw"]}, {"preference": ["rw", "ar1"], "min_origins": 6}):
        with pytest.raises(InputValidationError):
            SelectionRule(**bad).select(result)
    with pytest.raises(InputValidationError):
        SelectionRule(["rw", "ar1"], metric="R2")
