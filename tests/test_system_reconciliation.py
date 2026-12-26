"""Reconciliation of fitted systems keeps the constraints of every fit.

``reconcile_results`` must use the rows each model was fitted with (weights,
known values, intermediate benchmarks, partial periods), never rows rebuilt from
the conversion rule. Optima are checked against dense null-space solutions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import linalg

from tempdisagg import (
    CrossSectionalReconciler,
    InfeasibleConstraintError,
    InputValidationError,
    LinearConstraint,
    TemporalDisaggregator,
    aggregate_constraints,
    known_values,
)

QUARTERS = pd.period_range("2024Q1", periods=4, freq="Q")
YEARS = pd.period_range("2024", periods=1, freq="Y")
EXACT = 1e-9


def _fit(total: float = 100.0, constraints=()):
    model = TemporalDisaggregator("denton-cholette", criterion="additive")
    return model.fit(pd.Series([total], index=YEARS), high_freq="Q", constraints=constraints)


def _known_quarter(value: float = 10.0, position: int = 0):
    return known_values(pd.Series([value], index=QUARTERS[position:position + 1]))


def _dense_optimum(p: np.ndarray, penalty: np.ndarray, rows: np.ndarray,
                   values: np.ndarray) -> np.ndarray:
    """Independent solution: particular solution plus null-space minimisation."""
    particular = linalg.lstsq(rows, values)[0]
    basis = linalg.null_space(rows)
    reduced = basis.T @ penalty @ basis
    step = linalg.solve(reduced, basis.T @ penalty @ (p - particular), assume_a="pos")
    return particular + basis @ step


# ----------------------------------------------------------------------
# Regressions of 0.6.6
# ----------------------------------------------------------------------
def test_known_value_of_a_fit_survives_reconciliation() -> None:
    results = {"a": _fit(constraints=_known_quarter()), "b": _fit()}
    total = pd.Series([60.0, 40.0, 50.0, 50.0], index=QUARTERS)
    out = CrossSectionalReconciler("additive", h=0).reconcile_results(results, total)
    assert out.values["a"].iloc[0] == pytest.approx(10.0, abs=EXACT)
    np.testing.assert_allclose(out.values.sum(), [100.0, 100.0], atol=EXACT)
    np.testing.assert_allclose(out.values.sum(axis=1), total, atol=EXACT)


def test_aggregation_weights_of_a_fit_survive_reconciliation() -> None:
    weights = pd.Series([1.0, 2.0, 3.0, 4.0], index=QUARTERS)
    indicator = pd.Series([5.0, 10.0, 15.0, 20.0], index=QUARTERS)
    fit = TemporalDisaggregator("denton-cholette", conversion="average").fit(
        pd.Series([15.0], index=YEARS), indicator, aggregation_weights=weights)
    total = 2 * indicator
    out = CrossSectionalReconciler("additive", h=0).reconcile_results({"a": fit, "b": fit}, total)
    np.testing.assert_allclose(np.average(out.values, axis=0, weights=weights), [15.0, 15.0],
                               atol=EXACT)
    np.testing.assert_allclose(out.values.sum(axis=1), total, atol=EXACT)
    assert out.temporal_error < EXACT


# ----------------------------------------------------------------------
# Optimality, redundancy and contradictions
# ----------------------------------------------------------------------
@pytest.mark.parametrize("h", [0, 1])
def test_optimum_matches_an_independent_solution(h: int) -> None:
    results = {"a": _fit(constraints=_known_quarter()), "b": _fit(120.0), "c": _fit(80.0)}
    total = pd.Series([70.0, 60.0, 90.0, 80.0], index=QUARTERS)
    out = CrossSectionalReconciler("additive", h=h).reconcile_results(results, total)
    p = out.preliminary.to_numpy().T.ravel()
    difference = np.eye(4) if h == 0 else np.diff(np.eye(4), axis=0)
    penalty = np.kron(np.eye(3), difference.T @ difference)
    rows = np.vstack([np.kron(np.eye(3), np.ones(4)), np.eye(12)[:1],
                      np.kron(np.ones(3), np.eye(4))])
    expected = _dense_optimum(p, penalty, rows, np.r_[100.0, 120.0, 80.0, 10.0, total])
    np.testing.assert_allclose(out.values.to_numpy().T.ravel(), expected, atol=1e-8)


def test_redundant_known_value_is_reported_and_harmless() -> None:
    # b's first quarter is implied by the total and a's known quarter.
    results = {"a": _fit(constraints=_known_quarter()),
               "b": _fit(constraints=_known_quarter(50.0))}
    total = pd.Series([60.0, 40.0, 50.0, 50.0], index=QUARTERS)
    out = CrossSectionalReconciler("additive", h=0).reconcile_results(results, total)
    np.testing.assert_allclose(out.values.iloc[0], [10.0, 50.0], atol=EXACT)
    np.testing.assert_allclose(out.values.sum(), [100.0, 100.0], atol=EXACT)
    assert out.redundant_rows == 2
    assert (out.constraints["status"] == "redundant").sum() == 2
    assert out.constraints["residual"].abs().max() < EXACT


def test_contradictory_known_values_are_named() -> None:
    results = {"a": _fit(constraints=_known_quarter()),
               "b": _fit(constraints=_known_quarter(45.0))}
    total = pd.Series([60.0, 40.0, 50.0, 50.0], index=QUARTERS)
    with pytest.raises(InfeasibleConstraintError, match=r"b: known\[2024Q1\]"):
        CrossSectionalReconciler("additive", h=0).reconcile_results(results, total)


def test_contradiction_is_detected_whatever_the_units() -> None:
    scale = 1e-9
    results = {"a": _fit(100 * scale), "b": _fit(100 * scale)}
    total = pd.Series([60.0, 40.0, 50.0, 51.0], index=QUARTERS) * scale
    with pytest.raises(InfeasibleConstraintError, match="2024"):
        CrossSectionalReconciler("additive", h=0).reconcile_results(results, total)


# ----------------------------------------------------------------------
# Operators and grids of each series
# ----------------------------------------------------------------------
def test_each_series_keeps_its_own_operator() -> None:
    """Different weights and conversions coexist; no common rule is assumed."""
    quarters = pd.period_range("2020Q1", periods=16, freq="Q")
    years = pd.period_range("2020", periods=4, freq="Y")
    rng = np.random.default_rng(3)
    a, b = 50 + rng.normal(size=16).cumsum(), 80 + rng.normal(size=16).cumsum()
    w = rng.uniform(1, 3, 16)
    low_a = [np.average(a[i:i + 4], weights=w[i:i + 4]) for i in range(0, 16, 4)]
    fit_a = TemporalDisaggregator("denton-cholette", "average").fit(
        pd.Series(low_a, index=years), high_freq="Q",
        aggregation_weights=pd.Series(w, index=quarters))
    fit_b = TemporalDisaggregator("denton-cholette", "sum").fit(
        pd.Series(b.reshape(4, 4).sum(axis=1), index=years), high_freq="Q")
    total = pd.Series(a + b, index=quarters)
    out = CrossSectionalReconciler("proportional", h=1).reconcile_results(
        {"a": fit_a, "b": fit_b}, total)
    got = out.values.to_numpy()
    np.testing.assert_allclose(
        [np.average(got[i:i + 4, 0], weights=w[i:i + 4]) for i in range(0, 16, 4)], low_a)
    np.testing.assert_allclose(got[:, 1].reshape(4, 4).sum(axis=1), b.reshape(4, 4).sum(axis=1))
    np.testing.assert_allclose(got.sum(axis=1), total)


def test_intermediate_benchmark_survives() -> None:
    months = pd.period_range("2024-01", periods=12, freq="M")
    quarter = aggregate_constraints(pd.Series([20.0], index=QUARTERS[:1]), "M")
    model = TemporalDisaggregator("denton-cholette", criterion="additive")
    annual = pd.Series([120.0], index=YEARS)
    results = {"a": model.fit(annual, high_freq="M", constraints=quarter),
               "b": model.fit(annual, high_freq="M")}
    total = pd.Series(20.0 + np.arange(12) - 5.5, index=months)
    out = CrossSectionalReconciler("additive").reconcile_results(results, total)
    assert out.values["a"].iloc[:3].sum() == pytest.approx(20.0)
    np.testing.assert_allclose(out.values.sum(), 120.0)
    np.testing.assert_allclose(out.values.sum(axis=1), total)


def test_completed_periods_take_part_in_the_constraints() -> None:
    """The annual row covers a quarter that the output does not show."""
    indicator = pd.Series(np.arange(10.0, 17.0), index=pd.period_range("2023Q1", periods=7,
                                                                       freq="Q"))
    annual = pd.Series([100.0, 120.0], index=pd.period_range("2023", periods=2, freq="Y"))
    fit = TemporalDisaggregator("denton-cholette").fit(annual, indicator)
    total = pd.Series(2 * fit.values + [1, -1, 1, -1, 1, 1, 1.0], index=fit.values.index)
    out = CrossSectionalReconciler("additive").reconcile_results({"a": fit, "b": fit}, total)
    assert list(out.values.index) == list(fit.values.index)
    rows = out.constraints[out.constraints["kind"] == "target"]
    assert len(rows) == 4 and rows["residual"].abs().max() < EXACT
    np.testing.assert_allclose(out.full_values["a"].loc["2024"].sum(), 120.0)
    # A total that also covers the completed quarter can contradict the targets.
    wrong = pd.Series(np.full(8, 50.0), index=pd.period_range("2023Q1", periods=8, freq="Q"))
    with pytest.raises(InfeasibleConstraintError, match="2024"):
        CrossSectionalReconciler("additive").reconcile_results({"a": fit, "b": fit}, wrong)


def test_padding_anchors_are_not_imposed() -> None:
    quarters = pd.period_range("2022Q1", periods=12, freq="Q")
    annual = pd.Series([100.0, 110.0, 120.0], index=pd.period_range("2022", periods=3, freq="Y"))
    fit = TemporalDisaggregator("denton-cholette", padding=1).fit(annual, high_freq="Q")
    total = pd.Series(2 * fit.values.to_numpy() + np.tile([1, -1], 6), index=quarters)
    out = CrossSectionalReconciler("additive").reconcile_results({"a": fit, "b": fit}, total)
    np.testing.assert_allclose(out.values["a"].to_numpy().reshape(3, 4).sum(axis=1), annual)
    excluded = out.constraints[out.constraints["status"] == "excluded"]
    assert set(excluded["kind"]) == {"padding"} and len(excluded) == 4


def test_misaligned_outputs_get_a_specific_diagnostic() -> None:
    model = TemporalDisaggregator("denton-cholette")
    short = model.fit(pd.Series([100.0], index=YEARS), high_freq="Q")
    longer = model.fit(pd.Series([100.0, 90.0], index=pd.period_range("2023", periods=2,
                                                                       freq="Y")), high_freq="Q")
    with pytest.raises(InputValidationError, match="same high-frequency periods.*2023Q1"):
        CrossSectionalReconciler().reconcile_results(
            {"a": short, "b": longer}, pd.Series(50.0, index=QUARTERS))


def test_series_without_identification_is_rejected() -> None:
    """With h=1 the level of an adjustment needs at least one constraint."""
    prelim = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [4.0, 3, 2, 1]}, index=QUARTERS)
    targets = pd.DataFrame({"a": [np.nan], "b": [np.nan]}, index=YEARS)
    from tempdisagg import NumericalError
    with pytest.raises(NumericalError, match="identify"):
        CrossSectionalReconciler("additive", h=1).reconcile(
            prelim, targets, pd.Series(6.0, index=QUARTERS))


def test_general_linear_constraint_survives() -> None:
    relation = LinearConstraint(pd.Series([1.0, -1.0], index=QUARTERS[[0, 3]]), 5.0, "gap")
    results = {"a": _fit(constraints=[relation]), "b": _fit()}
    total = pd.Series([60.0, 40.0, 50.0, 50.0], index=QUARTERS)
    out = CrossSectionalReconciler("additive", h=0).reconcile_results(results, total)
    assert out.values["a"].iloc[0] - out.values["a"].iloc[3] == pytest.approx(5.0)
    assert "a: gap" in set(out.constraints["label"])


def test_partial_total_that_covers_the_only_weighted_period() -> None:
    """0.6.6 called this feasible system singular: the ``last`` rows depend on
    the total although the total misses other quarters of the year."""
    prelim = pd.DataFrame({"a": [10.0, 11, 12, 13], "b": [20.0, 21, 22, 23]}, index=QUARTERS)
    targets = pd.DataFrame({"a": [14.0], "b": [24.0]}, index=YEARS)
    total = pd.Series([np.nan, 33.0, 35.0, 38.0], index=QUARTERS)
    out = CrossSectionalReconciler("additive", h=0).reconcile(prelim, targets, total, "last")
    np.testing.assert_allclose(out.values.iloc[-1], [14.0, 24.0])
    np.testing.assert_allclose(out.values.iloc[0], [10.0, 20.0])
    assert out.redundant_rows == 1
