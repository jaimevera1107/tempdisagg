"""General systems: inequalities, bounds, hierarchies, joint ratios.

Optima are certified against references that share no code with the engine:
enumeration of every active set (small problems) and SLSQP.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.optimize import minimize

from tempdisagg import (
    InfeasibleConstraintError,
    InputValidationError,
    NonNegativeReconciler,
    SeriesInequality,
    SeriesLink,
    SystemReconciler,
    TemporalDisaggregator,
    aggregate_constraints,
    disaggregate_ratio,
    hierarchy_links,
    known_values,
)
from tempdisagg.core.system import ConstraintRows, solve_adjustment

QUARTERS = pd.period_range("2024Q1", periods=4, freq="Q")
YEARS = pd.period_range("2024", periods=1, freq="Y")
ADDITIVE = TemporalDisaggregator("denton-cholette", criterion="additive")


def _enumerate(p, penalty, a, b, g, h):
    """Exact optimum of ``min (y-p)'P(y-p), Ay=b, Gy<=h`` over all active sets."""
    best, best_value = None, np.inf
    n = p.size
    for size in range(min(n - a.shape[0], g.shape[0]) + 1):
        for active in itertools.combinations(range(g.shape[0]), size):
            rows = np.vstack([a, g[list(active)]])
            if np.linalg.matrix_rank(rows) < rows.shape[0]:
                continue
            m = rows.shape[0]
            kkt = np.block([[penalty, rows.T], [rows, np.zeros((m, m))]])
            y = np.linalg.solve(kkt, np.r_[penalty @ p, b, h[list(active)]])[:n]
            value = (y - p) @ penalty @ (y - p)
            if np.all(g @ y <= h + 1e-10) and value < best_value:
                best, best_value = y, value
    return best


# ----------------------------------------------------------------------
# Quadratic programme
# ----------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(40))
def test_quadratic_programme_matches_enumeration(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 6
    root = rng.normal(size=(n, n))
    penalty = root.T @ root + 0.1 * np.eye(n)
    a, g = rng.normal(size=(2, n)), rng.normal(size=(5, n))
    inside = rng.normal(size=n)  # guarantees feasibility
    b, h = a @ inside, g @ inside + rng.exponential(0.3, 5)
    p = inside + rng.normal(0, 3, n)
    expected = _enumerate(p, penalty, a, b, g, h)
    rows = ConstraintRows.stack([
        ConstraintRows.equalities(a, b, ["e1", "e2"], ["e"] * 2),
        ConstraintRows(sparse.csr_matrix(g), np.full(5, -np.inf), h, tuple("vwxyz"), ("i",) * 5)])
    solution = solve_adjustment(p, sparse.csr_matrix(penalty), rows)
    np.testing.assert_allclose(solution.values, expected, atol=1e-8)
    np.testing.assert_array_equal(solution.active[2:], h - g @ expected < 1e-9)


@pytest.mark.parametrize("units", [1e-6, 1.0, 1e9])
def test_solution_scales_with_the_units(units: int) -> None:
    fit = {name: ADDITIVE.fit(pd.Series([v * units], index=YEARS), high_freq="Q")
           for name, v in (("a", 100.0), ("b", 40.0))}
    total = pd.Series([60.0, 5.0, 40.0, 35.0], index=QUARTERS) * units
    out = SystemReconciler("additive", h=0).reconcile_results(
        fit, [SeriesLink({"a": 1, "b": 1}, total)], lower=0, upper={"b": 13.0 * units})
    base = SystemReconciler("additive", h=0).reconcile_results(
        {name: ADDITIVE.fit(pd.Series([v], index=YEARS), high_freq="Q")
         for name, v in (("a", 100.0), ("b", 40.0))},
        [SeriesLink({"a": 1, "b": 1}, total / units)], lower=0, upper={"b": 13.0})
    np.testing.assert_allclose(out.values / units, base.values, rtol=1e-8, atol=1e-8)
    assert out.values["b"].max() <= 13.0 * units and out.values.min().min() >= 0


def test_agrees_with_the_non_negative_projection() -> None:
    rng = np.random.default_rng(4)
    years = pd.period_range("2015", periods=6, freq="Y")
    low = pd.Series(rng.uniform(1, 5, 6), index=years)
    x = pd.Series(rng.normal(0, 30, 24), index=pd.period_range("2015Q1", periods=24, freq="Q"))
    fit = ADDITIVE.fit(low, x)
    assert fit.values.min() < 0
    out = SystemReconciler("additive", h=0).reconcile_results({"y": fit}, lower=0)
    np.testing.assert_allclose(out.values["y"], NonNegativeReconciler().reconcile(fit), atol=1e-7)
    assert out.values["y"].min() == 0.0
    status = out.constraints.loc[out.constraints["kind"] == "bound", "status"]
    assert set(status) == {"active", "inactive"}


def test_bounds_that_leave_a_single_point() -> None:
    """No interior: a zero benchmark with non-negativity pins the whole year."""
    years = pd.period_range("2023", periods=2, freq="Y")
    fit = ADDITIVE.fit(pd.Series([0.0, 40.0], index=years), high_freq="Q")
    out = SystemReconciler("additive").reconcile_results({"y": fit}, lower=0)
    np.testing.assert_allclose(out.values["y"].iloc[:4], 0.0, atol=1e-8)
    assert out.values["y"].iloc[4:].sum() == pytest.approx(40.0)
    assert out.values["y"].min() >= 0


def test_infeasible_bounds_are_named() -> None:
    fit = {"a": ADDITIVE.fit(pd.Series([100.0], index=YEARS), high_freq="Q")}
    with pytest.raises(InfeasibleConstraintError, match="a: bound"):
        SystemReconciler("additive").reconcile_results(fit, upper=20)
    with pytest.raises(InfeasibleConstraintError, match="a: first half"):
        SystemReconciler("additive").reconcile_results(
            fit, inequalities=[SeriesInequality("a", pd.Series(1.0, index=QUARTERS), lower=101,
                                                label="first half")])


def test_inequality_over_periods() -> None:
    fit = {"a": ADDITIVE.fit(pd.Series([100.0], index=YEARS), high_freq="Q")}
    growth = SeriesInequality("a", pd.Series([-1.0, 1.0], index=QUARTERS[[0, 3]]), lower=8,
                              label="growth")
    out = SystemReconciler("additive", h=0).reconcile_results(fit, inequalities=[growth])
    np.testing.assert_allclose(out.values["a"], [21, 25, 25, 29], atol=1e-8)


# ----------------------------------------------------------------------
# Hierarchies
# ----------------------------------------------------------------------
def _hierarchy(seed: int = 7):
    rng = np.random.default_rng(seed)
    quarters = pd.period_range("2018Q1", periods=20, freq="Q")
    leaves = ["r1s1", "r1s2", "r2s1", "r2s2"]
    truth = pd.DataFrame(40 + rng.normal(0, 1, (20, 4)).cumsum(axis=0), quarters, leaves)
    groups = {"r1": ["r1s1", "r1s2"], "r2": ["r2s1", "r2s2"], "s1": ["r1s1", "r2s1"],
              "s2": ["r1s2", "r2s2"], "all": ["r1", "r2"]}
    for parent, children in groups.items():
        truth[parent] = truth[children].sum(axis=1)
    results = {}
    for name in truth:
        noisy = truth[name] + rng.normal(0, 2, 20)
        low = truth[name].groupby(quarters.asfreq("Y")).sum()
        results[name] = TemporalDisaggregator("denton-cholette").fit(low, noisy)
    return results, groups, truth


@pytest.mark.parametrize("criterion, h", [("additive", 0), ("proportional", 1)])
def test_multilevel_and_crossed_hierarchy(criterion: str, h: int) -> None:
    results, groups, truth = _hierarchy()
    links = [*hierarchy_links(groups), SeriesLink({"all": 1.0}, truth["all"], label="national")]
    out = SystemReconciler(criterion, h).reconcile_results(results, links)
    for parent, children in groups.items():
        np.testing.assert_allclose(out.values[parent], out.values[children].sum(axis=1))
    np.testing.assert_allclose(out.values["all"], truth["all"])
    annual = out.values.groupby(out.values.index.asfreq("Y")).sum()
    np.testing.assert_allclose(annual, truth.groupby(truth.index.asfreq("Y")).sum())
    assert out.redundant_rows > 0 and out.constraints["residual"].abs().max() < 1e-9
    summary = out.adjustment_summary()
    assert summary["share"].sum() == pytest.approx(1.0)
    assert (summary["max_abs"] >= summary["p90_abs"]).all()


def test_hierarchy_optimum_matches_projection_formula() -> None:
    results, groups, _ = _hierarchy()
    out = SystemReconciler("additive", h=0).reconcile_results(results, hierarchy_links(groups))
    names = list(results)
    n, k = 20, len(names)
    eye = np.eye(n)
    rows = [np.kron(np.array([-1.0 if c == parent else float(c in children) for c in names]), eye)
            for parent, children in groups.items()]
    rows.append(np.kron(np.eye(k), results["r1"].data.aggregation_matrix))
    a = np.vstack(rows)
    b = np.r_[np.zeros(n * len(groups)), np.concatenate([results[c].data.y_low for c in names])]
    p = out.preliminary.to_numpy().T.ravel()
    expected = p + np.linalg.pinv(a, rcond=1e-10) @ (b - a @ p)
    np.testing.assert_allclose(out.values.to_numpy().T.ravel(), expected, atol=1e-8)


def test_incompatible_level_is_named() -> None:
    results, groups, truth = _hierarchy()
    links = [*hierarchy_links(groups),
             SeriesLink({"all": 1.0}, truth["all"] * 1.02, label="national")]
    with pytest.raises(InfeasibleConstraintError, match="contradict"):
        SystemReconciler().reconcile_results(results, links)


def test_time_varying_weights_link() -> None:
    fits = {n: ADDITIVE.fit(pd.Series([v], index=YEARS), high_freq="Q")
            for n, v in (("a", 100.0), ("b", 60.0))}
    price = pd.Series([1.0, 1.1, 1.2, 1.3], index=QUARTERS)
    value = pd.Series([45.0, 40.0, np.nan, 50.0], index=QUARTERS)
    out = SystemReconciler("additive", h=0).reconcile_results(
        fits, [SeriesLink({"a": price, "b": 1.0}, value)])
    combined = price * out.values["a"] + out.values["b"]
    np.testing.assert_allclose(combined.iloc[[0, 1, 3]], [45.0, 40.0, 50.0])


# ----------------------------------------------------------------------
# Composite case and ratios
# ----------------------------------------------------------------------
def _composite():
    """Weights + intermediate benchmark + known value + total + bounds."""
    months = pd.period_range("2023-01", periods=24, freq="M")
    years = pd.period_range("2023", periods=2, freq="Y")
    rng = np.random.default_rng(12)
    weights = pd.Series(rng.uniform(1, 3, 24), index=months)
    rate = pd.DataFrame(np.clip(5 + rng.normal(0, 1.2, (24, 3)).cumsum(axis=0) * 0.6, 0.4, 9.6),
                        months, ["a", "b", "c"])
    year = months.asfreq("Y")

    def annual(column: str) -> pd.Series:
        num = (rate[column] * weights).groupby(year).sum()
        return (num / weights.groupby(year).sum()).set_axis(years)

    quarter = pd.period_range("2023Q2", periods=1, freq="Q")
    members = months[3:6]
    intermediate = aggregate_constraints(
        pd.Series([rate.loc[members, "a"].mean()], index=quarter), "M", "average")
    point = known_values(rate.loc[months[[10]], "b"])
    model = TemporalDisaggregator("denton-cholette", "average", criterion="additive")
    fits = {
        "a": model.fit(annual("a"), high_freq="M", aggregation_weights=weights,
                       constraints=intermediate),
        "b": model.fit(annual("b"), high_freq="M", aggregation_weights=weights,
                       constraints=point),
        "c": model.fit(annual("c"), high_freq="M", aggregation_weights=weights),
    }
    links = [*hierarchy_links({"ab": ["a", "b"]}),
             SeriesLink({"ab": 1.0, "c": 1.0}, rate.sum(axis=1), label="total")]
    fits["ab"] = model.fit(annual("a") + annual("b"), high_freq="M", aggregation_weights=weights)
    return fits, links, rate, weights


@pytest.mark.parametrize("h", [0, 1])
def test_composite_case_against_a_reference_solver(h: int) -> None:
    fits, links, rate, weights = _composite()
    lower = {name: float(rate[name].min()) for name in ("a", "b", "c")}
    upper = {name: float(rate[name].max()) for name in ("a", "b", "c")}
    out = SystemReconciler("additive", h=h).reconcile_results(fits, links, lower=lower,
                                                              upper=upper)
    y = out.values
    # Every original constraint, evaluated from scratch.
    year = y.index.asfreq("Y")
    for name in ("a", "b", "c"):
        got = (y[name] * weights).groupby(year).sum()
        np.testing.assert_allclose(got, (rate[name] * weights).groupby(year).sum())
        assert lower[name] - 1e-9 <= y[name].min() and y[name].max() <= upper[name] + 1e-9
    assert y["a"].iloc[3:6].mean() == pytest.approx(rate["a"].iloc[3:6].mean())
    assert y["b"].iloc[10] == pytest.approx(rate["b"].iloc[10])
    np.testing.assert_allclose(y["a"] + y["b"], y["ab"])
    np.testing.assert_allclose(y["ab"] + y["c"], rate.sum(axis=1))
    assert (out.constraints["status"] == "active").any() and out.iterations > 0

    # Optimality against SLSQP on the reduced problem (null space of equalities).
    p = out.preliminary.to_numpy().T.ravel()
    d = np.eye(24) if h == 0 else np.diff(np.eye(24), axis=0)
    root = np.kron(np.eye(4), d)
    names = list(fits)
    eq = [np.kron(np.eye(4)[k], row) for k, name in enumerate(names)
          for row in fits[name].data.aggregation_matrix]
    eq += list(np.kron([1.0, 1.0, 0.0, -1.0], np.eye(24)))
    eq += list(np.kron([0.0, 0.0, 1.0, 1.0], np.eye(24)))
    eq = np.asarray(eq)
    _, singular, vt = np.linalg.svd(eq)
    basis = vt[int((singular > 1e-9).sum()):].T
    base = rate.assign(ab=rate["a"] + rate["b"])[names].to_numpy().T.ravel()
    high = np.concatenate([np.full(24, upper.get(name, np.inf)) for name in names])
    low = np.concatenate([np.full(24, lower.get(name, -np.inf)) for name in names])
    limited = np.isfinite(high)
    g = np.vstack([basis[limited], -basis[limited]])
    h_vec = np.r_[(base - low)[limited], (high - base)[limited]]
    m_root = root @ basis
    offset = root @ (base - p)
    reference = minimize(
        lambda z: 0.5 * np.sum((m_root @ z + offset) ** 2), np.zeros(basis.shape[1]),
        jac=lambda z: m_root.T @ (m_root @ z + offset), method="SLSQP",
        constraints={"type": "ineq", "fun": lambda z: g @ z + h_vec, "jac": lambda z: g},
        options={"maxiter": 1000, "ftol": 1e-14})
    assert reference.success
    achieved = 0.5 * np.sum((root @ (y.to_numpy().T.ravel() - p)) ** 2)
    assert achieved == pytest.approx(reference.fun, rel=1e-6)


def test_joint_ratio_stays_inside_its_range() -> None:
    quarters = pd.period_range("2020Q1", periods=12, freq="Q")
    years = pd.period_range("2020", periods=3, freq="Y")
    num = pd.Series([380.0, 200.0, 390.0], index=years)
    den = pd.Series([400.0, 400.0, 400.0], index=years)
    shape = pd.Series(np.tile([80.0, 120.0, 110.0, 90.0], 3), index=quarters)
    flat = pd.Series(100.0, index=quarters)
    model = TemporalDisaggregator("denton-cholette")
    free = disaggregate_ratio(num, den, model, model, shape, flat)
    assert free.ratio.max() > 1
    joint = disaggregate_ratio(num, den, model, model, shape, flat, bounds=(0, 1))
    assert joint.ratio.max() <= 1 + 1e-9 and joint.ratio.min() >= 0
    assert joint.low_frequency_error < 1e-9
    annual = joint.components.groupby(quarters.asfreq("Y")).sum()
    np.testing.assert_allclose(annual, np.column_stack([num, den]))


def test_zero_denominator_is_explicit() -> None:
    years = pd.period_range("2023", periods=2, freq="Y")
    num, den = pd.Series([0.0, 30.0], index=years), pd.Series([0.0, 40.0], index=years)
    model = TemporalDisaggregator("uniform")
    kwargs = dict(numerator_model=model, denominator_model=model, high_freq="Q")
    with pytest.raises(InputValidationError, match="undefined"):
        disaggregate_ratio(num, den, **kwargs)
    out = disaggregate_ratio(num, den, **kwargs, allow_zero_denominator=True)
    assert out.ratio.iloc[:4].isna().all()
    np.testing.assert_allclose(out.ratio.iloc[4:], 0.75)


def test_invalid_specifications_are_rejected() -> None:
    fit = {"a": ADDITIVE.fit(pd.Series([100.0], index=YEARS), high_freq="Q")}
    system = SystemReconciler("additive")
    with pytest.raises(InputValidationError, match="either value"):
        SeriesLink({"a": 1.0})
    with pytest.raises(InputValidationError, match="unknown series"):
        system.reconcile_results(fit, [SeriesLink({"z": 1.0}, 3.0)])
    with pytest.raises(InputValidationError, match="unknown series"):
        system.reconcile_results(fit, lower={"z": 0.0})
    with pytest.raises(InputValidationError, match="exceeds"):
        system.reconcile_results(fit, lower=3, upper=2)
    with pytest.raises(InputValidationError, match="distinct components"):
        hierarchy_links({"a": ["a", "b"]})
