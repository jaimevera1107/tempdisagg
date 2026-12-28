# Changelog

Versioning: the library stays below 1.0 until it is complete and validated
against R. Every major change increases the minor version by 0.1.

## Unreleased

## 0.7.0 — 2026-12-27

### Fixed
- `CrossSectionalReconciler.reconcile_results` rebuilt the temporal constraints
  from the conversion rule. It rejected feasible systems whose fits had
  additional constraints (`known_values`, `aggregate_constraints`) and replaced
  aggregation weights by simple averages. It now uses the rows of each fit.
- `CrossSectionalReconciler` called some feasible systems singular when the total
  was observed only in the periods that a `first`/`last` target weights.
- Contradictions between targets and total are detected relative to the size of
  the data; with values far below 1 they could pass unnoticed.

### Added
- `interpolation` method: linear, monotone or cubic curve through the targets
  with an aggregation correction, for stocks and flows without indicators.
- `DisaggregationData.aggregation_table()`: every cell of the aggregation matrix
  with its target, period, weight and origin.
- `VintageSeries` and `real_time_evaluation`: estimates with the data published by
  each date; revisions split into revised inputs and new observations.
- `parametric_bootstrap` (prediction error with ρ re-estimated), `reconcile_draws`
  (uncertainty after reconciliation) and `SelectionRule`.
- `tempdisagg.advanced`: `StateSpaceDisaggregator` (Kalman filter and smoother,
  exact or noisy benchmarks), `BayesianDisaggregator` (hierarchical model,
  coherent posterior trajectories), `RegularizedRegression` (ridge, lasso,
  elastic net) and `KernelHybrid` (non-linear, coherent projection).
- `SystemReconciler`: simultaneous reconciliation with hierarchies of several
  levels, crossed groupings, several totals, time-varying weights, linear
  inequalities and bounds (`SeriesLink`, `SeriesInequality`, `hierarchy_links`).
- `disaggregate_ratio(bounds=...)`: joint adjustment of numerator and
  denominator that keeps the ratio in its logical range, and
  `allow_zero_denominator`.
- `CrossSectionalResult.constraints` (every constraint with its bounds,
  residual and status), `full_values` and `adjustment_summary()`.

### Changed
- `reconcile_results` accepts fits with different conversion rules, since every
  row carries its own coefficients. Results that return different
  high-frequency periods raise an error that lists the differences.

## 0.6.6 — 2026-11-18

### Fixed
- `scripts/release.ps1` waited for CI with a command that needs an interactive
  choice and returned at once, so the release stopped while the tests were
  still running. It now polls the `tests` run of the release commit until it
  completes (`-CiTimeoutMinutes`, default 45).
- `scripts/release.ps1 -DryRun` left the version and the CHANGELOG modified,
  which blocked the real run. The dry run restores them, and a run resumed
  after a failure accepts the bump it had already made.
- `pyproject.toml` declares the license as the SPDX expression `MIT` with
  `license-files`, replacing the table form that setuptools stops supporting
  in February 2027 (build requirement raised to setuptools 77).
- README: the Swiss example has twelve retropolated and two extrapolated
  quarters, not eight extrapolated ones.

### Added
- `examples/reproduce_paper.py` regenerates every table, figure and number of
  the paper describing the package (agreement with R, recovery of known
  quarterly series, Monte Carlo coverage, common-factor test, timings).

### Changed
- `docs/methodology.md`: size and power of the common-factor test from the
  500-replication experiment of the paper.

## 0.6.5 — 2026-11-16

### Added
- `Proietti` method (`proietti-maxlog`, `-minrss`, `-fixed`): the ADL(1,1)
  model of Proietti (2006), `y_t = ρ y_{t-1} + x_t'β₀ + x_{t-1}'β₁ + e_t`,
  which nests Chow-Lin under the common-factor restriction `β₁ = −ρ β₀`.
  Experimental; it is not in the R package, so it is validated against a dense
  textbook implementation instead (`tests/test_proietti.py`).
- `common_factor_test(result)`: Wald test of `β₁ = −ρ β₀` on a Proietti fit,
  reported as `F(q, n_l − k)` conditional on `ρ̂`. Monte Carlo size close to
  the nominal 5 %, power 1.0 against ADL alternatives.
- `conformity(result)`: Quilis (2018) Table 4 diagnostics — correlation in
  levels and changes between estimate and indicators, standard deviation of
  changes and volatility ratio.
- `revision_analysis(y_low, candidates, n_vintages)`: Quilis (2018) Table 5
  real-time revisions, re-estimating as each low-frequency period arrives, in
  levels (% of the previous vintage) and in changes; `extrapolation=True`
  measures the revision of the first estimate made with the indicator only.
- `plot_rho_profile(result)`: the profile of the estimation criterion in `ρ`,
  with the optimum, the truncation value and competing optima.
- Padding `target_method="ratio"` and `"ratio_linear"`: artificial targets
  equal the aggregated indicator times the projected benchmark-to-indicator
  ratio (IMF Quarterly National Accounts Manual, ch. 6), instead of a trend of
  the targets.

### Changed
- `ExperimentalMethodWarning` states per method why it is experimental.

## 0.6.4 — 2026-11-06

### Fixed
- `DatetimeIndex` inputs with start-anchored frequencies (`pd.date_range(freq="QS")`,
  `"MS"`, `"YS"`) raised `AttributeError` inside pandas; they are now converted
  through `to_period()` after fixing the index frequency.
- `tempdisagg.datasets` used a two-argument `Traversable.joinpath`, which only
  exists on Python 3.12+ for zipped packages.

### Changed
- The package type-checks cleanly (`mypy tempdisagg`) and `ruff check .` covers
  the whole repository; both run in CI. The package already shipped `py.typed`.
- README rewritten around the workflow: fit, read a result, choose a method,
  constraints and reconciliation, backtesting, R validation.
- `scripts/release.ps1` releases in one command: bump, CHANGELOG section,
  reinstall, tests, lint, types, checklist, commit, push, wait for CI, and
  create the GitHub Release. It stops at the first failure and resumes on
  re-run; `-DryRun` checks everything without committing. Approving the
  `pypi` environment stays manual, because a published version can never be
  replaced.
- Release tooling: the version lives only in `tempdisagg/_version.py`
  (`pyproject.toml` reads it dynamically); `tools/bump_version.py`,
  `tools/check_release.py`, `scripts/publish_release.ps1` and
  `scripts/verify_pypi.ps1` drive the release from a local checkout.

## 0.6.3 — 2026-10-31

### Changed
- Synchronize the PyPI distribution with the latest validated GitHub source.
- Incorporate code quality, linting and documentation refinements.
- Preserve the statistical methods and public API introduced in v0.6.2.

## 0.6.2 — 2026-10-31

Documentation release.

### Added
- `tempdisagg.datasets`: `load_swisspharma()` (real data used for the R parity)
  and `load_denton1971()`, installed with the package.
- `examples/tempdisagg_examples.ipynb`: every method and tool with real data,
  executed, with figures.
- `docs/images/`: comparison with R (`r_parity_summary.png`,
  `r_parity_series.png`, `r_parity_statistics.png`) and `hero.png`, built by
  `docs/make_figures.py`.
- New README.
- `tests/test_datasets.py`; the parity case table moved to
  `tests/reference/r_cases.py` (shared with the figure script).

### Changed
- `data_example/datatempdisagg.csv` moved to `examples/data/legacy_long_format.csv`.

## 0.6.1 — 2026-10-31

R parity executed against R 4.5.3 / tempdisagg 1.2.0 (29 cases + vignette).
Predictions, coefficients, standard errors, rho and the log-likelihood already
agreed; three reporting conventions were aligned with R:

### Changed
- **Scale of sigma^2, RSS and TSS for Chow-Lin** now follows the stationary
  covariance `rho^|i-j| / (1 - rho^2)` (R), independently of the form used to
  estimate rho. Estimates, standard errors and likelihood are unchanged.
- **TSS** is always centred on the aggregated constant `L^{-1} C 1`, also
  without intercept and in the dynamic model; **adjusted R-squared** always
  uses `(n - 1) / (n - k)`.
- **`aic` / `bic`** follow R: `log(s2_ml) + 2k/n` and `log(s2_ml) + k log(n)/n`.
  The likelihood-based criteria are kept as `aic_loglik` / `bic_loglik`
  (comparable across residual structures).

### Added
- R reference files committed in `tests/reference/`, so the parity tests run
  in every `pytest` call.
- Stricter parity tests: 1e-8 for fixed/absent rho; for estimated rho, the
  Python optimum must be at least as good as R's on the estimation criterion
  and agree to 1e-8 after re-fitting at R's rho.
- `generate_r_reference.R` is robust: writes next to itself, logs versions
  (`r_session.txt`), continues past failing cases (`r_errors.csv`).

## 0.6.0 — 2026-10-30

### Added
- **Partial periods**: `CompletionSettings(partial_periods="complete" | "partial" |
  "error")` states what the target of an incompletely observed period covers.
- **Additional exact constraints** (`LinearConstraint`, `known_values`,
  `aggregate_constraints`): known high-frequency values, intermediate-frequency
  totals or any linear relation, used directly by every estimator (one-step).
  The stacked system is checked: contradictions raise
  `InfeasibleConstraintError`, redundancies are dropped with
  `RedundantConstraintWarning`. Supported for pandas, NumPy and long-format
  inputs.
- **Aggregation weights** (`aggregation_weights=`, `weights_col=`): weighted
  sums/averages, e.g. rates weighted by their denominator.
- **`disaggregate_ratio`**: ratios of totals through numerator and denominator.
- **`level_shift`, `impulse`**: dummies for structural breaks and events.
- **`backtest`** (`Candidate`, `BacktestResult`): rolling one-step-ahead
  holdout of the low-frequency aggregate to compare models and indicators.
- **`CrossSectionalReconciler`**: two-step reconciliation of several series
  with a high-frequency total (Di Fonzo and Marini, 2011), additive or
  proportional, h = 0 or 1, with consistency checks.
- **General non-negative projection** for overlapping constraints (Dykstra
  iterations with an exact, KKT-certified polish).
- Tests: `test_constraints.py`, `test_evaluation.py`, partial-period tests; the
  randomised contract also draws known-value constraints.

### Fixed
- The example-data test no longer depends on the working directory.

### Not yet done
- The R parity suite has still not been executed against R (no R available in
  the development environment); run `tests/reference/generate_r_reference.R`.

## 0.5.0 — 2026-10-30

### Added
- **Completion of the time grid (default).** Missing sub-periods of
  constrained periods, interior gaps and missing indicator values are filled
  (linear interpolation inside, linear or constant extension at the edges) by
  `GridBuilder`, identically for pandas, NumPy and long-format inputs.
  Targets are never invented. Artificial values are recorded in
  `result.preprocessing`, flagged in `to_frame()`, reported with
  `ArtificialDataWarning` and removed from `result.values`
  (`result.full_values` keeps them). `completion=False` gives strict mode.
- **Padding** (`padding=` int, `(before, after)` or `PaddingSettings`):
  artificial low-frequency periods around the observed targets, with linear or
  constant indicator extension and `"linear"`, `"repeat"` or `"none"` targets.
  Regression statistics report `n_artificial_obs`.
- **Methods without indicators**: no indicator column is required by
  `fit`, `fit_arrays`, `fit_long_format` (`x_cols` optional) or the legacy
  wrapper (`X_col=None`) for uniform, Denton and regressions on a constant.
  `uniform` warns if indicators are passed.
- Tests: `test_preprocessing.py`; the randomised contract now also draws
  missing indicator values and padding.

### Changed
- `fit_long_format(..., x_cols=None)`; `allow_unequal_groups` removed
  (incomplete groups are completed; use period-indexed input for true
  unequal sizes such as days per month).

## 0.4.0 — 2026-10-30

### Added
- **Per-method configuration.** Every method is a frozen specification class
  (`ChowLin`, `Litterman`, `Fernandez`, `DynamicChowLin`, `OLS`, `Denton`,
  `Uniform`) whose fields are its settings: intercept, ρ criterion, fixed ρ,
  truncation, covariance form, truncation remainder, Denton variant /
  criterion / h, and the numerical ρ search (`RhoOptimizerSettings`). R names
  are presets; any field can be overridden (`TemporalDisaggregator("fernandez",
  include_intercept=False)`). Unknown settings raise an error listing the valid
  ones; ineffective settings warn. `describe()` lists every setting with its R
  equivalent.
- **Two-level API.** `disaggregate()` returns only the series (automation);
  `TemporalDisaggregator.fit()` returns the full record.
- **Statistical record.** `RegressionStatistics` (coefficients, covariance,
  t/p, confidence intervals, σ² ML and GLS, RSS, TSS, R², adjusted R²,
  log-likelihood, AIC, BIC, whitened residuals and their autocorrelation),
  `RhoEstimate` (profile, boundary, identification, local optima, untruncated
  value), `BenchmarkStatistics`, `NumericalDiagnostics` (aggregation error,
  condition numbers, warnings).
- **Prediction standard errors and intervals** for regression methods
  (Goldberger BLUP variance, conditional on ρ), validated by Monte Carlo coverage.
- **Typed statistical warnings**: boundary ρ, unidentified ρ, competing optima,
  exact fit, collinearity / ill-conditioning, sign changes in proportional
  Denton, ineffective parameters, experimental methods.
- **Scalability.** Covariances handled through structured factors and
  recursive filters (O(n·n_l²) per evaluation); Denton solved by sparse LU.
  Ten years of daily data from monthly totals take seconds.
- **Tests**: dense textbook reference implementation and cross-checks,
  Monte Carlo validity tests, robustness tests for degenerate and malformed
  data, a 300-case randomised contract test, R parity against the published
  vignette values and 29 generated R cases; CI workflows for Python and R.
- **Documentation**: `docs/methodology.md`, `docs/statistics.md`,
  `docs/configuration.md`, `docs/architecture.md`, `docs/testing.md`.

### Fixed
- Rank and collinearity checks are now scale-invariant (an intercept next to
  an indicator measured in billions was wrongly flagged as collinear).
- Denton-Cholette identification is checked explicitly (rank condition) instead
  of relying on the factorisation failing.

### Changed
- `result.rho` is now a `RhoEstimate` object (`result.rho.value`).
- Regression statistics moved to `result.regression`.
- `rho_bounds` moved to `RhoOptimizerSettings(bounds=...)`.
- Denton variant values are `"cholette"` / `"original"`.

## 0.3.0 — 2026-10-30

Complete rewrite of 0.2.13 (see MIGRATION.md for the 18 corrected defects):
R-compatible methods and names, multiple indicators, extrapolation,
calendar-aware alignment, exact Denton (issue #4), unit-invariant ρ, no silent
imputation or fallback, `SeriesSplicer`, `NonNegativeReconciler`,
`temporal_aggregate`, removal of the ensemble. 0.2.x interfaces kept as
deprecated wrappers, to be removed in 1.0.
