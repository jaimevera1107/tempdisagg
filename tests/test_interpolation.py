"""Interpolation without indicators, aggregation table and fiscal calendars."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tempdisagg import (
    InputValidationError,
    Interpolation,
    TemporalDisaggregator,
    known_values,
)
from tests.conftest import quiet_fit

CURVES = ("linear", "pchip", "cubic")
RULES = ("sum", "average", "first", "last")


def _aggregate(series: pd.Series, freq: str, rule: str) -> pd.Series:
    how = {"average": "mean"}.get(rule, rule)
    low = series.groupby(series.index.asfreq(freq)).agg(how)
    return low.set_axis(pd.PeriodIndex(low.index, freq=freq))


@pytest.mark.parametrize("curve", CURVES)
@pytest.mark.parametrize("correction", ["smooth", "uniform"])
@pytest.mark.parametrize("rule", RULES)
def test_a_straight_line_is_recovered_exactly(curve: str, correction: str, rule: str) -> None:
    truth = pd.Series(10.0 + 0.7 * np.arange(24),
                      index=pd.period_range("2015Q1", periods=24, freq="Q"))
    model = TemporalDisaggregator(Interpolation(curve, correction), rule)
    result = model.fit(_aggregate(truth, "Y", rule), high_freq="Q")
    np.testing.assert_allclose(result.values, truth, atol=1e-10)


@pytest.mark.parametrize("curve", CURVES)
def test_end_of_period_stock_passes_through_the_data(curve: str) -> None:
    stock = pd.Series([100.0, 130.0, 120.0, 160.0],
                      index=pd.period_range("2019", periods=4, freq="Y"))
    values = TemporalDisaggregator("interpolation", "last", curve=curve).fit(
        stock, high_freq="M").values
    np.testing.assert_allclose(values[values.index.month == 12], stock)
    if curve == "linear":
        expected = np.interp(6, [0, 12], [100, 130])
        assert values[pd.Period("2020-06", "M")] == pytest.approx(expected)
    if curve == "pchip":  # monotone between points: no overshooting
        assert values.loc["2019-12":"2020-12"].between(100 - 1e-9, 130 + 1e-9).all()


def test_flow_with_uniform_correction_matches_the_hand_computation() -> None:
    low = pd.Series([4.0, 12.0], index=pd.period_range("2020", periods=2, freq="Y"))
    result = TemporalDisaggregator(
        "interpolation", correction="uniform", edge="hold").fit(low, high_freq="Q")
    # Points (1.5, 1) and (5.5, 3); held at the edges.
    profile = np.array([1, 1, 1.25, 1.75, 2.25, 2.75, 3, 3])
    np.testing.assert_allclose(result.fitted_low, [5.0, 11.0])
    np.testing.assert_allclose(result.values, profile + np.repeat([-0.25, 0.25], 4))


def test_smooth_correction_leaves_smaller_steps_than_uniform() -> None:
    low = pd.Series([10.0, 30.0, 12.0, 40.0, 20.0],
                    index=pd.period_range("2016", periods=5, freq="Y"))
    roughness = {c: float((TemporalDisaggregator("interpolation", correction=c).fit(
        low, high_freq="M").values.diff() ** 2).sum()) for c in ("smooth", "uniform")}
    assert roughness["smooth"] < roughness["uniform"]


def test_interpolation_respects_known_values_and_weights() -> None:
    low = pd.Series([12.0, 24.0, 30.0], index=pd.period_range("2018", periods=3, freq="Y"))
    fixed = pd.Series([5.0], index=pd.PeriodIndex(["2019Q2"], freq="Q"))
    weights = pd.Series(np.linspace(1, 2, 12), index=pd.period_range("2018Q1", periods=12,
                                                                     freq="Q"))
    for correction in ("smooth", "uniform"):
        result = TemporalDisaggregator("interpolation", correction=correction).fit(
            low, high_freq="Q", constraints=known_values(fixed), aggregation_weights=weights)
        assert result.values["2019Q2"] == pytest.approx(5.0)
        weighted = result.values * weights
        np.testing.assert_allclose(weighted.groupby(weighted.index.year).sum(), low)


def test_one_target_gives_a_constant_and_bad_options_fail() -> None:
    low = pd.Series([12.0], index=pd.PeriodIndex(["2020"], freq="Y"))
    values = TemporalDisaggregator("interpolation").fit(low, high_freq="Q").values
    np.testing.assert_allclose(values, 3.0)
    with pytest.raises(InputValidationError):
        Interpolation(curve="spline")


@pytest.mark.parametrize(("low_freq", "first", "size"), [
    ("Y-JUN", "2017-07", 12), ("Y-MAR", "2017-04", 12), ("Q-NOV", "2017-03", 3)])
@pytest.mark.parametrize("method", ["interpolation", "denton-cholette", "chow-lin-maxlog"])
def test_fiscal_calendars(low_freq: str, first: str, size: int, method: str) -> None:
    months = pd.period_range(first, periods=size * 8, freq="M")
    rng = np.random.default_rng(4)
    x = pd.Series(50 + rng.normal(size=len(months)).cumsum(), index=months, name="x")
    y = 3 + 2 * x + rng.normal(size=len(months))
    low = _aggregate(y, low_freq, "sum")
    assert len(low) == 8 and low.index[0].asfreq("M", "start") == months[0]
    result = quiet_fit(TemporalDisaggregator(method), low,
                       None if method == "interpolation" else x, high_freq="M")
    assert result.values.index.equals(months)
    np.testing.assert_allclose(result.values.to_numpy().reshape(8, size).sum(axis=1), low)
    table = result.data.aggregation_table()
    assert (table.groupby("row")["period"].count() == size).all()
    assert table["period"].map(lambda m: m.asfreq(low_freq)).equals(table["row"])


def test_daily_aggregation_follows_the_calendar_length() -> None:
    low = pd.Series([29.0, 31.0], index=pd.period_range("2020-02", periods=2, freq="M"))
    result = TemporalDisaggregator("uniform", "average").fit(low, high_freq="D")
    table = result.data.aggregation_table()
    assert table.groupby("row")["period"].count().tolist() == [29, 31]
    np.testing.assert_allclose(table.groupby("row")["weight"].sum(), 1.0)


def test_aggregation_table_describes_every_cell_of_the_matrix() -> None:
    low = pd.Series([10.0, np.nan, 14.0], index=pd.period_range("2018", periods=3, freq="Y"))
    x = pd.Series(np.arange(1.0, 11.0), index=pd.period_range("2018Q2", periods=10, freq="Q"))
    fixed = pd.Series([2.0], index=pd.PeriodIndex(["2019Q3"], freq="Q"))
    result = quiet_fit(TemporalDisaggregator("denton-cholette", padding=(0, 1)), low, x,
                       constraints=known_values(fixed))
    data, table = result.data, result.data.aggregation_table()
    rebuilt = np.zeros_like(data.aggregation_matrix)
    codes = pd.factorize(table["row"])[0]
    rebuilt[codes, table["position"]] = table["weight"]
    np.testing.assert_array_equal(rebuilt, data.aggregation_matrix)
    assert set(table["kind"]) == {"target", "padding", "constraint"}
    assert not table.loc[table["kind"] == "padding", "observed"].any()
    assert table.loc[table["period"] == pd.Period("2018Q1", "Q"), "returned"].tolist() == [False]


def test_three_years_and_twelve_quarters_matrix() -> None:
    low = pd.Series([1.0, 2.0, 3.0], index=pd.period_range("2020", periods=3, freq="Y"))
    data = TemporalDisaggregator("uniform").fit(low, high_freq="Q").data
    np.testing.assert_array_equal(data.aggregation_matrix, np.kron(np.eye(3), np.ones((1, 4))))
