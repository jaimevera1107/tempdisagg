# Methodology

This document derives every estimator implemented in `tempdisagg`, with the
notation used in the code. References are listed at the end.

## 1. Notation and the aggregation constraint

| Symbol | Meaning | Code |
|---|---|---|
| `n_l` | observed low-frequency values | `data.n_low` |
| `n` | high-frequency periods (including extrapolated ones) | `data.n_high` |
| `y_l` | low-frequency target, `n_l × 1` | `data.y_low` |
| `y` | unknown high-frequency series, `n × 1` | `result.values` |
| `X` | high-frequency regressors (constant and/or indicators), `n × k` | `_design()` |
| `C` | aggregation matrix, `n_l × n` | `data.aggregation_matrix` |

Every method returns an estimate satisfying **`C ŷ = y_l` exactly**. Row `g`
of `C` holds the weights of low-frequency period `g`:

| conversion | weights within the period |
|---|---|
| `sum` | 1, 1, …, 1 |
| `average` | 1/m, …, 1/m (m = number of sub-periods, may vary: days per month) |
| `first` | 1, 0, …, 0 |
| `last` | 0, …, 0, 1 |

High-frequency periods outside every observed low-frequency period have a zero
column in `C`; they are **extrapolated** (or retropolated) by the same model
(Wei, 1994). A low-frequency period with a missing target simply has no row, so
its sub-periods are estimated without a constraint. Nothing is imputed.

## 1b. Preprocessing: completion and padding

**Completion (default).** The residual models and the Denton difference
operators assume a regular grid of consecutive periods, and the constraint of
a low-frequency period needs all its sub-periods. `GridBuilder`
(`preprocessing/grid.py`) therefore builds the grid from the first to the last
observed or required high-frequency period, including

* missing sub-periods of every period with a target (the target is assumed to
  cover the whole period, as in 0.2.x);
* interior gaps.

Missing indicator values are filled by linear interpolation inside the sample
and by `edge_method` (`"linear"`: OLS trend over the last `fit_window`
low-frequency periods; `"constant"`) at the edges. A low-frequency period
without a target is **never** given an invented target: it stays unconstrained
and the model estimates it. Partial edge periods without a target are not
padded out. All artificial values are recorded (`result.preprocessing`) and
removed from `result.values`. `completion=False` turns all of this into errors.

**Partial periods.** A target whose period is not fully observed (e.g. the
first year starts in April) is ambiguous: the value may cover the whole year
or only the observed months. `CompletionSettings(partial_periods=...)` makes
the choice explicit:

| policy | constraint | grid |
|---|---|---|
| `"complete"` (default) | whole period (missing sub-periods added, indicator extended) | completed |
| `"partial"` | observed sub-periods only, with the conversion rule applied to them | interior gaps added, left unconstrained |
| `"error"` | — | error |

For `first`/`last` conversions a partial constraint needs the first/last
sub-period itself to be observed.

**Padding (optional).** `PaddingSettings(before, after, ...)` adds
low-frequency periods before the first and after the last observed target,
with indicators extended (`indicator_method`) and artificial targets
(`target_method`: `"linear"` trend of the last `fit_window` targets,
`"repeat"` the edge target — the behaviour of 0.2.x, whose completer
forward/backward-filled the target — `"ratio"`, `"ratio_linear"` or `"none"`).

**Benchmark-to-indicator ratio.** With `"ratio"` the artificial target of a
padded period whose indicator is observed is `r̂ · C_l x`, where `r_l = y_l /
C_l x` is the benchmark-to-indicator (BI) ratio of each observed period and
`r̂` its projection: the ratio of the edge period (`"ratio"`) or a linear trend
of the last `fit_window` ratios (`"ratio_linear"`). This is the extrapolation
recommended by the IMF Quarterly National Accounts Manual (Bloem et al., 2001,
ch. 6): the indicator carries the movement and only the ratio, which is
usually more stable than the level, is projected. Projecting a trend of the
ratio is riskier and the manual warns against it. Requires exactly one
indicator. The choice is data dependent: extrapolating 2010 exports from
imports with Denton-Cholette and targets up to 2009, the quarterly RMSE is
1159 without padding, 888 with `"linear"`, 986 with `"ratio"` and 2627 with
`"ratio_linear"`. Compare the options with `backtest` before adopting one.

Why artificial targets are needed: for Chow-Lin (stationary AR(1)),
Litterman/Fernández with an intercept, and Denton-Cholette, adding
*unconstrained* periods outside the sample leaves the in-sample estimate
unchanged (the in-sample block of `Σ` and the constrained optimum do not
depend on free periods; for random-walk models the shifted initial condition
is a constant absorbed by the intercept). `tests/test_preprocessing.py`
verifies this numerically. Only the original Denton reacts, because its
initial condition moves. Padding therefore acts through the artificial
constraints, which anchor the ends of the sample.

Padding is a heuristic, not an estimator: the artificial targets are an
assumption about the continuation of the series, and regression statistics
computed with them count artificial observations as data
(`regression.n_artificial_obs`, `ArtificialDataWarning`).

## 1c. Additional constraints and aggregation weights

**Additional exact constraints.** Information beyond the target — known
high-frequency values, totals at an intermediate frequency, any linear relation
`a' y = b` — is appended as rows of `C`. The estimators then use it directly:

* GLS methods treat each row as one more exact observation of `C y`; the BLUE
  formula, the likelihood and the prediction variance are unchanged in form
  (`tests/test_constraints.py` checks the result against the textbook formula
  with the stacked `C`);
* Denton methods add the rows to the KKT system.

This one-step approach keeps the estimators optimal; estimating first and
reconciling afterwards does not. Before estimation the stacked system is
checked row by row with modified Gram-Schmidt (targets first): a row that is a
linear combination of earlier rows must carry the implied value — otherwise
the system is contradictory (`InfeasibleConstraintError`, with the conflicting
values); if it does, it is redundant and dropped (`RedundantConstraintWarning`),
because redundant rows make `V = CΣC'` singular. Constraints must refer to
periods of the output grid: they never extend it.

**Aggregation weights.** With weights `w_t`, a `sum` target is `Σ w_t y_t` and an
`average` target is `Σ w_t y_t / Σ w_t`. The main use is rates: if the annual
rate is the ratio of annual totals, `r_year = Σ N_t r_t / Σ N_t` with the
denominator `N_t` (e.g. labour force), i.e. a weighted average.

**Ratios through their components.** When both annual totals are known,
`disaggregate_ratio` disaggregates numerator and denominator (each with its own
model) and divides; with `sum` conversion, `Σ num / Σ den` reproduces the
official annual ratio exactly.

**Structural breaks.** A step dummy (`level_shift`) or impulse dummy
(`impulse`) added to the indicators lets regression methods represent a level
change; its coefficient is estimated from the low-frequency data, so the break
must be visible there (low-frequency observations on both sides).

## 2. Regression-based methods (Chow-Lin family)

### 2.1 Model

    y = X b + u,        Var(u) = σ² Σ(ρ)
    y_l = C y = X_l b + u_l,   X_l = C X,   Var(u_l) = σ² V,   V = C Σ C'

### 2.2 Estimator (Chow and Lin, 1971)

GLS on the low-frequency equation and BLUE distribution of the residuals:

    b̂ = (X_l' V⁻¹ X_l)⁻¹ X_l' V⁻¹ y_l
    û_l = y_l − X_l b̂
    ŷ = X b̂ + Σ C' V⁻¹ û_l

Sax and Steiner (2013) write `ŷ = p + D û_l` with the *preliminary series*
`p = X b̂` and the *distribution matrix* `D = Σ C' V⁻¹`. Since `C D = I`,
`C ŷ = C p + û_l = y_l`.

### 2.3 Residual structures

| Method | Process for `u_t` | `Σ` | Factor `T` (`Σ = T T'`) |
|---|---|---|---|
| `ols` | `e_t` | `I` | `I` |
| `chow-lin-*` | `ρ u_{t−1} + e_t`, stationary start | `ρ^|i−j| / (1−ρ²)` (covariance) or `ρ^|i−j|` (correlation) | `(I − ρL)⁻¹ S` |
| `litterman-*` | `(1−L)(1−ρL) u_t = e_t`, zero start | `(Δ' H' H Δ)⁻¹` | `(I − L)⁻¹ (I − ρL)⁻¹` |
| `fernandez` | `u_{t−1} + e_t` (Litterman, ρ = 0) | `(Δ' Δ)⁻¹` | `(I − L)⁻¹` |
| `dynamic-*` | see 2.6 | `H⁻¹ H⁻ᵀ` | `(I − ρL)⁻¹` |

with `H = I − ρL`, `Δ = I − L` and `S = diag(1/√(1−ρ²), 1, …, 1)` for the
covariance form (`S = diag(1, √(1−ρ²), …)` for the correlation form).

**Implementation.** Products with `T` and `T'` are first-order recursive
filters (`scipy.signal.lfilter`, run backwards for `T'`). The code computes
`W = C T` (`n_l × n`), so `V = W W'`, and the distribution term is
`Σ C' V⁻¹ û_l = T (W' V⁻¹ û_l)`. One likelihood evaluation costs
`O(n n_l²)` instead of `O(n² n_l)`, which makes monthly → daily problems fast.
`tests/reference_implementation.py` builds `Σ` densely and the test-suite checks
that both routes agree to ~1e-8.

### 2.4 Whitening and inference

With `V = L L'` (Cholesky), `ỹ = L⁻¹ y_l`, `X̃ = L⁻¹ X_l`, the problem becomes
OLS with `Var(e) = σ² I`. It is solved by QR after scaling each column of `X̃`
to unit length (so rank and conditioning do not depend on units).
See `docs/statistics.md` for every reported statistic.

### 2.5 Estimating ρ

* **maxlog** — maximise the concentrated Gaussian log-likelihood

      ℓ(ρ) = −n_l/2 [log(2π) + 1 + log(rss(ρ)/n_l)] − ½ log|V(ρ)|,
      rss(ρ) = û_l' V(ρ)⁻¹ û_l.

  `σ²` is concentrated out, so `ℓ` is invariant to rescaling `y_l` or `V`:
  the estimate does not depend on units, and the correlation and covariance
  forms of the AR(1) give identical results.

* **minrss** — minimise `rss(ρ)`. Because `V` is not normalised, the result
  depends on the scaling of `Σ(ρ)`: the correlation form gives
  `chow-lin-minrss-ecotrim`, the covariance form `chow-lin-minrss-quilis`
  (Quilis multiplies the correlation matrix by `1/(1−ρ²)`).

* **fixed** — `ρ` supplied by the user (`fixed_rho`).

**Search.** The criterion is evaluated on a grid over `(−0.999, 0.999)`
(199 points by default), then refined by a bounded Brent search between the
neighbours of the best grid point. This avoids stopping at a local optimum.
The full profile is returned in `result.rho.profile`.

**Truncation.** An estimate below `truncated_rho` (default 0) is replaced by
it, as in R (`truncated.rho`); `-1` disables truncation. The untruncated value
is kept in `result.rho.unconstrained_value`.

**Identification checks.** Collinearity and exact fit do not depend on `ρ`
(`V` is non-singular), so they are checked once before the search:

* collinear regressors → `SingularDesignError`;
* exact fit (`û_l = 0`) → `ŷ = X b̂` for every `ρ`; `ρ` is reported as not
  identified (`nan`) with an `ExactFitWarning`.

After the search the library reports a flat criterion
(`RhoNotIdentifiedWarning`), an optimum on the boundary
(`RhoBoundaryWarning`) and competing local optima (`MultipleOptimaWarning`):
admissible optima within `χ²₁(0.95)/2 ≈ 1.92` log-likelihood units of the global
one (5 % in RSS for `minrss`), i.e. not distinguishable by a likelihood-ratio
test.

### 2.5b Uncertainty when ρ is estimated

The standard errors of §2.7 are conditional on ρ. `parametric_bootstrap`
simulates complete series from the fitted model, aggregates them, refits the
same specification (ρ included) and records the error against the simulated
truth. Intervals use studentised errors, so with a fixed ρ they equal the
Student-t intervals. If the estimate of ρ is truncated at zero, most draws are
too, and the bootstrap understates its variability. In a pilot
(60 replications, 20 years of quarters, true residual AR(1) with ρ = 0.6) the
95 % conditional interval of Litterman covered 81 % and the bootstrap 94 %; for
Chow–Lin both were close to 95 %. `reconcile_draws` carries
the draws of several series through a reconciliation.

### 2.6 Dynamic Chow-Lin (Santos Silva and Cardoso, 2001) — experimental

    y_t = ρ y_{t−1} + x_t' b + e_t,   e_t white noise.

Solving the recursion: `y = H⁻¹ X b + H⁻¹ e₁ (ρ y₀) + H⁻¹ e`. Hence the
regressors are filtered by `H⁻¹`, the vector `ρ^t` (the *truncation remainder*,
coefficient `y₀`) is appended when `ρ ≠ 0`, and `Σ = H⁻¹ H⁻ᵀ`. The method is
marked experimental, as in R, until full parity is established.

### 2.6b ADL(1,1) (Proietti, 2006) — experimental

    y_t = ρ y_{t−1} + x_t' β₀ + x_{t−1}' β₁ + e_t,   e_t white noise.

The same recursion applies with regressors `[X, L X]`, where `L X` lags every
non-constant column (`x₀` is backcast as `x₁`; constants are not lagged
because their lag is collinear). Under `β₁ = −ρ β₀` (the common-factor
restriction) the model reduces to Chow-Lin: `(1 − ρL)(y_t − x_t'β₀) = e_t`.
`common_factor_test` computes the Wald statistic of the `q` restrictions
`g(β) = β₁ + ρ̂ β₀ = 0` with Jacobian `[ρ̂ I, I]`, conditional on `ρ̂`, and
reports `W/q ~ F(q, n_l − k)`. Monte Carlo (Chow-Lin data, 5 % level, 500
replications, `examples/reproduce_paper.py`): rejection rates 7.0 %, 6.6 % and
5.6 % with 20, 40 and 80 low-frequency observations, and 100 % against ADL
data; the test conditions on `ρ̂`, so it is slightly liberal in small
samples. Rejecting the restriction says the dynamics of the indicator do not
transmit one to one to the target; it is not by itself a reason to prefer the
ADL estimate, whose volatility can be higher (see conformity below).

**Intercept and identification of ρ.** Quilis (2018) observes that removing
the intercept sharpens the likelihood in `ρ`: with an intercept the constant
and a persistent AR(1) compete to explain the level. In the swisspharma data
the maxlog profile of Chow-Lin is flat and truncated at 0 with an intercept,
and has a clear maximum at `ρ̂ = 0.862` without it. `plot_rho_profile`
displays the profile; drop the intercept only when the indicator already
carries the level of the target.

### 2.7 Prediction variance

The BLUP error covariance (Goldberger, 1962), conditional on `ρ`:

    Var(ŷ − y) = σ² (Σ − G V⁻¹ G') + Q Var(b̂) Q',
    G = Σ C',   Q = X − G V⁻¹ X_l,   Var(b̂) = σ² (X_l' V⁻¹ X_l)⁻¹.

Only the diagonal is computed (`O(n n_l²)`). Properties verified by the tests:
`C Var(ŷ − y) C' = 0` (aggregates are known exactly), zero variance for the
constrained sub-period under `first`/`last`, growth with the extrapolation
horizon for random-walk models, and nominal coverage of 95 % intervals in Monte
Carlo simulations when `ρ` is known. Intervals ignore the sampling uncertainty
of an estimated `ρ`, so they are conditional.

## 3. Denton benchmarking

Given one indicator `x` (a constant if none), find `y` closest to `x` in
movement subject to `C y = y_l`:

    additive:      min ‖D (y − x)‖²
    proportional:  min ‖D diag(1/x) (y − x)‖²

`D` is the `h`-th difference operator (`h = 0` levels, 1 changes, 2
curvature). The **original Denton** (1971) keeps the first `h` rows of `D`,
which embed the initial condition `y₀ = x₀` and distort the start of the
series. **Denton-Cholette** (Dagum and Cholette, 2006) drops them.

With `A = D'D`, the optimum solves the KKT system

    [ A   C' ] [ y ]   [ A x ]
    [ C   0  ] [ λ ] = [ y_l ].

No regulariser is added (issue #4 of 0.2.13 added `I` to `A`, which changed the
objective). For Denton-Cholette, `A` is singular on the polynomials of degree
`< h` (times `x` if proportional); the system is non-singular iff `C N` has full
column rank, where `N` spans that null space. The code checks this rank
condition explicitly and raises `NumericalError` with an explanation otherwise.
The system is sparse and solved by sparse LU; its condition number is estimated
with Higham's 1-norm estimator.

**Without an indicator** Denton uses a constant `x = 1`; proportional and
additive criteria then coincide, and Denton-Cholette with `h = 1` (`h = 2`)
is the minimum first (second) difference interpolation of Boot, Feibes and
Lisman (1967): the smoothest series compatible with the totals.

**Uniform** distributes `y_l` evenly: `ŷ = C'(CC')⁻¹ y_l`, defined for `sum`
and `average` only and never extrapolated.

### 3a. Interpolation without indicators

`interpolation` turns each target into a point: its level per sub-period at the
centre of the periods it covers. A curve through the points (linear, monotone
cubic or natural spline) gives a preliminary profile. Stocks (`first`, `last`)
already match. For flows and averages the discrepancy is removed with additive
Denton–Cholette on the profile (`correction="smooth"`) or by spreading it evenly
(`"uniform"`). A straight line is recovered exactly under every rule.

`result.data.aggregation_table()` lists every cell of `C`: target, kind of row,
period, weight and whether the period was observed or added.

## 3b. Model-based alternatives (`tempdisagg.advanced`)

None of these models is in the R package; each is validated against an
independent reference in `tests/test_advanced.py`. Module docstrings give the
full formulation.

* **State space** (`StateSpaceDisaggregator`): local level or local linear trend,
  regressors and irregular. The low-frequency values observe cumulators that are
  part of the state; overlapping rows use separate cumulators, so weights,
  intermediate benchmarks and known values are exact. Benchmarks can be exact or
  noisy (`benchmark_variance`). Initial effects and coefficients are diffuse. With
  no irregular component the local level is Fernández.
* **Bayes** (`BayesianDisaggregator`): AR(1) residuals, coefficients shrunk by a
  common unknown scale, exact or noisy benchmarks. The hyperparameters are
  integrated on a grid and draws are independent, so there is no chain to
  diagnose; `diagnostics()` reports the mass on the edges of the grid. With exact
  benchmarks every trajectory is coherent.
* **Regularisation** (`RegularizedRegression`): ridge, lasso or elastic net on the
  aggregated design, usable with more indicators than benchmarks. The lasso path
  is computed exactly. A vanishing penalty gives Chow-Lin.
* **Kernel hybrid** (`KernelHybrid`): non-linear function of the indicators trained
  on the aggregate loss, plus the coherent distribution of the residual. It
  reverts to the mean outside the training range: do not use it to extrapolate
  trends.

Penalties, kernel widths and `rho` are chosen by rolling origin; nothing dated
after an origin, standardisation included, enters its prediction.

## 4. Non-negative reconciliation

*Separable case* — see below. *General case* (overlapping constraint rows,
such as quarters inside years or known values): Dykstra's alternating
projections between `{C y = b}` and the orthant converge to the exact
projection onto their intersection; the iterate is then polished on its active
set in closed form and accepted only if the KKT conditions hold
(`y_F ≥ 0`, multipliers of the zero set `≥ 0`). Non-convergence means the
constraints admit no non-negative solution (`InfeasibleConstraintError`).

### 4.1 Separable case

    min ‖y − ŷ‖²   s.t.   C y = y_l,   y ≥ 0.

Each period belongs to at most one group, so the problem separates. For a
group with weights `c_i > 0`, the KKT conditions give
`y_i = max(0, ŷ_i + λ c_i)`, and `Σ c_i y_i(λ)` is non-decreasing in `λ`; `λ` is
bracketed by bisection and computed in closed form on the identified active set.
Periods outside every group are clipped at zero. A negative `y_l` makes the
problem infeasible (`InfeasibleConstraintError`).

## 4b. Cross-sectional reconciliation

`S` series disaggregated separately satisfy `C_s y_s = a_s` but not, in
general, a high-frequency total `Σ_s y_s = z`. Following the two-step approach
of Di Fonzo and Marini (2011), the reconciled system solves

    min Σ_s ‖D_h W_s (y_s − p_s)‖²   s.t.   C_s y_s = a_s (all s),   Σ_s y_s = z,

with `p_s` the step-one estimates, `W_s = I` (additive) or `diag(1/p_s)`
(proportional) and `D_h = I` (`h = 0`, minimal adjustments) or the first
difference without initial condition (`h = 1`, movement preservation).

**Rows of the fits.** `reconcile_results` takes `C_s` and `a_s` from each fit as
they were used in the estimation: aggregation weights, partial periods,
intermediate benchmarks and known values. No row is rebuilt from the conversion
rule, and series may follow different rules. Padding targets are artificial and
are left out. The variables of a series are its output periods plus the
completed periods its rows refer to; a total observed in a completed period
applies there too, and `full_values` returns those periods.

**Redundancy and contradictions.** The constraint sets overlap. With equal
operators and targets for all series, `Σ_s a_s(g)` must equal `C_g z`; with
weights or known values the dependency takes other forms. It is therefore found
numerically on the stacked rows, by Gram-Schmidt with reorthogonalisation
within each connected component of the constraint graph (totals first). A
dependent row must carry the implied value, up to `1e-8` relative to the size
of its terms (so the test does not depend on units); otherwise
`InfeasibleConstraintError` names the row and both values. The remaining sparse
KKT system is solved by LU for the adjustments `y − p`, and residuals are
computed with all the original rows, dropped ones included
(`result.constraints`).

### Hierarchies, several totals, inequalities and bounds

`SystemReconciler` solves the general problem, of which a single total is one
case:

    min Σ_s ‖D_h W_s (y_s − p_s)‖²
    s.t. C_s y_s = a_s,   l_t ≤ Σ_s w_{s,t} y_{s,t} ≤ u_t,   l ≤ g' y_s ≤ u,   l ≤ y ≤ u.

*Links* `Σ_s w_{s,t} y_{s,t}` cover totals, hierarchies of several levels, crossed
groupings (`hierarchy_links`) and relations such as numerator ≤ denominator;
their weights can vary over time. Everything is imposed simultaneously, since
adjusting levels one after another breaks the previous ones.

If the solution under the equalities already satisfies the inequalities, it is
the optimum. Otherwise a linear programme (HiGHS) first looks for the point that
violates them least; a positive violation means that the system has no solution
and the bounds involved are named. The quadratic programme is solved by a
primal-dual interior-point method (Mehrotra, 1992) and re-solved exactly on the
active set, so active bounds hold exactly. `tests/test_inequalities.py` compares
the optimum with the enumeration of every active set and with SLSQP.

**Joint ratios.** `disaggregate_ratio(..., bounds=(l, u))` adjusts numerator and
denominator together so that `l·N_t ≤ n_t ≤ u·N_t` and `N_t ≥ 0`, keeping both
benchmarks. Where `N_t = 0` the ratio is undefined: an error by default, NaN with
`allow_zero_denominator=True`.

## 4c. Backtesting

Constrained methods reproduce the targets exactly, so in-sample fit cannot rank
them. `backtest` holds out each of the last `holdout` observed periods in turn,
fits with the earlier targets only, aggregates the extrapolated estimate over
the held-out period and compares it with the actual target (rolling origin,
one step ahead). It measures extrapolation of the aggregate, not the shape
within periods, which is unobservable without a high-frequency benchmark.

## 4d. Conformity and revisions (Quilis, 2018)

**Conformity.** `conformity(result)` compares the estimate `ŷ` with each
indicator `x`: correlation of levels, correlation of changes, standard
deviation of the changes of both, and the volatility ratio `sd(Δŷ)/sd(Δx)`.
Changes are growth rates in % when both series are strictly positive and first
differences otherwise. Good disaggregations track the short-term movement of
the indicator (high correlation of changes) without adding volatility it does
not have (ratio close to the one implied by the regression).

**Revisions.** `revision_analysis` emulates real-time production: it fits each
candidate with the targets up to `T − n_vintages + v` for `v = 0, …,
n_vintages` and compares consecutive vintages on their common periods.
Revisions are measured in levels (% of the previous vintage) and in changes
(percentage points of growth, or differences); `summary()` reports mean
absolute revisions over all common periods and over the latest benchmark
period. Periods outside the observed targets (retropolation) are excluded by
default because their revisions are driven by the edge of the sample, not by
the new information. With `extrapolation=True` each vintage also includes the
indicator of the next period, so the revision of the first (extrapolated)
estimate is measured. On swisspharma, Denton revises least, Chow-Lin,
Fernández and Litterman are intermediate and the dynamic models revise most,
as in Quilis' Table 5.

### Dated vintages

`revision_analysis` cuts one final series. `real_time_evaluation` uses the
figures published by each date (`VintageSeries`) and splits every revision with
an intermediate fit: *inputs* (the earlier periods with their revised figures)
and *news* (the periods published since). It also records the prediction of the
aggregates that were unpublished at each origin, against their first and latest
value. `VintageSeries.from_final` applies a publication lag to a final series;
its results are flagged `pseudo=True`, since they contain no input revisions.

`SelectionRule` fixes the choice before seeing the errors: the first candidate
in order of preference whose metric is within a tolerance of the best.

## 5. Splicing

Legacy series `o_t`, current series `c_t`, overlap `O`:

| method | link | spliced value where `c_t` is missing |
|---|---|---|
| level | `d = mean_O(c − o)` | `o_t + d` |
| ratio | `k = Σ_O c / Σ_O o` | `k o_t` |
| affine | OLS of `c` on `o` over `O` | `a + b o_t` |
| interpolated | ratio `r` (or shift) at the first overlap period `T`, neutral at anchor `t₀` | `o_t [1 + (r − 1)(t − t₀)/(T − t₀)]` |

The interpolated method (de la Fuente, 2014) assumes the methodological
discrepancy built up gradually since `t₀`, where the legacy series is taken as
correct. Observed values of the current series are never modified.

## References

* Bloem, A. M., Dippelsman, R. J. and Mæhle, N. Ø. (2001). *Quarterly National Accounts Manual: Concepts, Data Sources, and Compilation*. IMF.
* Boot, J. C. G., Feibes, W. and Lisman, J. H. C. (1967). Further methods of derivation of quarterly figures from annual data. *Applied Statistics* 16(1), 65–75.
* Chow, G. C. and Lin, A. (1971). Best linear unbiased interpolation, distribution, and extrapolation of time series by related series. *Review of Economics and Statistics* 53(4), 372–375.
* Dagum, E. B. and Cholette, P. A. (2006). *Benchmarking, Temporal Distribution, and Reconciliation Methods for Time Series*. Springer.
* de la Fuente Moreno, A. (2014). A "mixed" splicing procedure for economic time series. *Estadística Española* 56(183), 107–121.
* Denton, F. T. (1971). Adjustment of monthly or quarterly series to annual totals. *JASA* 66(333), 99–102.
* Di Fonzo, T. and Marini, M. (2011). Simultaneous and two-step reconciliation of systems of time series: methodological and practical issues. *JRSS C* 60(2), 143–164.
* Fernández, R. B. (1981). A methodological note on the estimation of time series. *Review of Economics and Statistics* 63(3), 471–476.
* Goldberger, A. S. (1962). Best linear unbiased prediction in the generalized linear regression model. *JASA* 57(298), 369–375.
* Litterman, R. B. (1983). A random walk, Markov model for the distribution of time series. *JBES* 1(2), 169–173.
* Mehrotra, S. (1992). On the implementation of a primal-dual interior point method. *SIAM Journal on Optimization* 2(4), 575–601.
* Proietti, T. (2006). Temporal disaggregation by state space methods: dynamic regression methods revisited. *Econometrics Journal* 9, 357–372.
* Quilis, E. M. (2018). Temporal disaggregation of economic time series: the view from the trenches. *Statistica Neerlandica* 72(4), 447–470.
* Quilis, E. M. (2009). Temporal disaggregation using Matlab (technical note).
* Santos Silva, J. M. C. and Cardoso, F. N. (2001). The Chow-Lin method using dynamic models. *Economic Modelling* 18, 269–280.
* Sax, C. and Steiner, P. (2013). Temporal disaggregation of time series. *The R Journal* 5(2), 80–88.
* Wei, W. W. S. (1994). *Time Series Analysis*. Addison-Wesley.
