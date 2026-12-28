"""Real-time evaluation with dated vintages.

:func:`~tempdisagg.evaluation.revision_analysis` cuts one final series. Here
every input is a :class:`VintageSeries`: the figures as they stood on each
release date. At each origin (a date) the models see only what had been
published by then.

Between two origins an estimate changes for two reasons, separated by an
intermediate fit:

* **revised inputs**: the earlier periods, with their figures as revised by the
  later origin;
* **new observations**: the periods published in between.

``total = inputs + news`` holds exactly. The order matters (revisions first);
the reverse order would give slightly different parts.

When releases are not available, :meth:`VintageSeries.from_final` applies a
publication lag to a final series. The result is marked as pseudo real time:
it contains no input revisions and must not be reported as real-time evidence.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from tempdisagg.evaluation.backtest import _aggregate
from tempdisagg.exceptions import InputValidationError, TempDisaggError


@dataclass(frozen=True)
class VintageSeries:
    """A series as published on each release date.

    Attributes
    ----------
    table : pd.DataFrame
        Rows: reference periods (PeriodIndex). Columns: release dates, sorted.
        Each column is the complete series of that release; NaN = not
        published yet.
    pseudo : bool
        True if the table was built from a single final series.
    """

    table: pd.DataFrame
    pseudo: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.table, pd.DataFrame) or self.table.empty:
            raise InputValidationError("A vintage table needs at least one release.")
        if not isinstance(self.table.index, pd.PeriodIndex):
            raise InputValidationError("Reference periods must be a PeriodIndex.")
        try:
            columns = pd.DatetimeIndex(self.table.columns)
        except (ValueError, TypeError) as exc:
            raise InputValidationError(f"Release dates are not valid: {exc}") from exc
        if columns.hasnans or not columns.is_unique:
            raise InputValidationError("Release dates must be known and unique.")
        if not self.table.index.is_unique:
            raise InputValidationError("Reference periods must be unique.")
        table = self.table.astype(float).set_axis(columns, axis=1).sort_index(axis=1).sort_index()
        if np.isinf(table.to_numpy()).any():
            raise InputValidationError("The vintage table contains infinite values.")
        object.__setattr__(self, "table", table)

    @classmethod
    def from_final(cls, series: pd.Series, lag_days: int) -> VintageSeries:
        """Pseudo vintages: each period is published ``lag_days`` after it ends."""
        if not isinstance(series.index, pd.PeriodIndex):
            raise InputValidationError("from_final requires a PeriodIndex.")
        if isinstance(lag_days, bool) or not isinstance(lag_days, int) or lag_days < 0:
            raise InputValidationError("lag_days must be a non-negative integer.")
        observed = series.dropna().sort_index()
        dates = observed.index.end_time.normalize() + pd.Timedelta(days=lag_days)
        table = pd.DataFrame({date: observed.where(dates <= date) for date in dates})
        return cls(table, pseudo=True)

    @property
    def releases(self) -> pd.DatetimeIndex:
        """Release dates."""
        return pd.DatetimeIndex(self.table.columns)

    def as_of(self, date: pd.Timestamp | str) -> pd.Series:
        """Latest release available on ``date`` (empty if there was none)."""
        available = self.releases[self.releases <= pd.Timestamp(date)]
        if not len(available):
            return pd.Series(dtype=float, index=self.table.index[:0])
        return self.table[available[-1]].dropna()

    def first_release(self) -> pd.Series:
        """First published figure of each period."""
        return self.table.bfill(axis=1).iloc[:, 0].dropna()

    def latest(self) -> pd.Series:
        """Figures of the last release."""
        return self.table.iloc[:, -1].dropna()


@dataclass(frozen=True)
class RealTimeCandidate:
    """A model and the vintages of its indicators (``None`` without indicators).

    ``model`` is any object with ``fit(y_low, indicators, high_freq)`` whose
    result has ``values``, such as :class:`~tempdisagg.TemporalDisaggregator`.
    """

    model: Any
    indicators: Mapping[str, VintageSeries] | None = None


@dataclass(frozen=True)
class RealTimeResult:
    """Outcome of :func:`real_time_evaluation`.

    Attributes
    ----------
    estimates : dict of str to pd.DataFrame
        Candidate -> estimates (rows: periods, columns: origins).
    revisions : pd.DataFrame
        Long table: ``candidate``, ``origin``, ``period``, ``previous``,
        ``current``, ``inputs``, ``news`` and ``total``.
    predictions : pd.DataFrame
        Aggregates not yet published at each origin: ``candidate``,
        ``origin``, ``period``, ``prediction``, ``first_release``, ``latest``.
    samples : pd.DataFrame
        Data used at each origin: ``candidate``, ``origin``, ``n_targets``,
        ``last_target``, ``last_indicator``, ``warnings``.
    failures : dict
        Candidate -> messages.
    pseudo : bool
        True if any input is pseudo real time.
    """

    estimates: dict[str, pd.DataFrame] = field(repr=False)
    revisions: pd.DataFrame = field(repr=False)
    predictions: pd.DataFrame = field(repr=False)
    samples: pd.DataFrame = field(repr=False)
    failures: dict[str, list[str]] = field(default_factory=dict)
    pseudo: bool = False

    def summary(self) -> pd.DataFrame:
        """Mean absolute revisions (percent of the previous level) and errors.

        ``RMSE_first`` and ``RMSE_latest`` compare the predicted aggregates
        with their first and their last published value.
        """
        rows = {}
        for name in self.estimates:
            block = self.revisions[self.revisions["candidate"] == name]
            level = block["previous"].abs()
            row = {f"MAR_{part}": float((100.0 * block[part].abs() / level).mean())
                   for part in ("total", "inputs", "news")}
            ahead = self.predictions[self.predictions["candidate"] == name]
            for reference in ("first", "latest"):
                actual = ahead["first_release" if reference == "first" else "latest"]
                error = (ahead["prediction"] - actual).dropna()
                row[f"RMSE_{reference}"] = float(np.sqrt((error ** 2).mean()))
            row["n_predictions"] = int(ahead["first_release"].notna().sum())
            rows[name] = row
        return pd.DataFrame.from_dict(rows, orient="index")


def _snapshot(candidate: RealTimeCandidate, date: pd.Timestamp) -> pd.DataFrame | None:
    """Return the indicators known on ``date``, on the periods available for all of them."""
    if candidate.indicators is None:
        return None
    frame = pd.DataFrame({name: vintages.as_of(date)
                          for name, vintages in candidate.indicators.items()}).dropna()
    if frame.empty:
        raise InputValidationError("no indicator had been published")
    return frame


def real_time_evaluation(
    target: VintageSeries, candidates: Mapping[str, RealTimeCandidate],
    origins: Sequence[pd.Timestamp | str], high_freq: str | None = None,
) -> RealTimeResult:
    """Estimate at each origin with the information published by that date.

    Parameters
    ----------
    target : VintageSeries
        Low-frequency target.
    candidates : mapping of str to RealTimeCandidate
    origins : sequence of dates
        Increasing. An indicator that is delayed at an origin shortens the
        sample of the candidates that use it (see ``samples``).
    high_freq : str, optional
        Output frequency of candidates without indicators.
    """
    if not isinstance(target, VintageSeries):
        raise InputValidationError("target must be a VintageSeries.")
    if not candidates:
        raise InputValidationError("At least one candidate is required.")
    dates = pd.DatetimeIndex(origins)
    if not len(dates) or not dates.is_monotonic_increasing or not dates.is_unique:
        raise InputValidationError("origins must be increasing, distinct dates.")

    first_release, latest = target.first_release(), target.latest()
    estimates: dict[str, pd.DataFrame] = {}
    failures: dict[str, list[str]] = {name: [] for name in candidates}
    revisions, predictions, samples = [], [], []

    def fit(model: Any, y_low: pd.Series, x: pd.DataFrame | None) -> tuple[pd.Series, int]:
        if y_low.empty:
            raise InputValidationError("no target had been published")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            values = model.fit(y_low, x, high_freq).values
        return values, len(caught)

    for name, candidate in candidates.items():
        fitted: dict[pd.Timestamp, pd.Series] = {}
        used: dict[pd.Timestamp, tuple[pd.Series, pd.DataFrame | None]] = {}
        for date in dates:
            try:
                y_low, x = target.as_of(date), _snapshot(candidate, date)
                values, n_warnings = fit(candidate.model, y_low, x)
            except TempDisaggError as exc:
                failures[name].append(f"{date.date()}: {exc}")
                continue
            previous = next(reversed(fitted), None)
            fitted[date], used[date] = values, (y_low, x)
            samples.append({
                "candidate": name, "origin": date, "n_targets": len(y_low),
                "last_target": y_low.index[-1],
                "last_indicator": x.index[-1] if x is not None else None,
                "warnings": n_warnings})
            predictions += _predictions(name, candidate.model, date, values, y_low,
                                        first_release, latest)
            if previous is not None:
                old_y, old_x = used[previous]
                try:
                    middle, _ = fit(
                        candidate.model, y_low.reindex(old_y.index).dropna(),
                        None if x is None or old_x is None else x.reindex(old_x.index).dropna())
                except TempDisaggError as exc:
                    failures[name].append(f"{date.date()} (revised inputs): {exc}")
                    continue
                frame = pd.concat([fitted[previous], middle, values], axis=1, join="inner")
                frame.columns = pd.Index(["previous", "middle", "current"])
                revisions.append(pd.DataFrame({
                    "candidate": name, "origin": date, "period": frame.index,
                    "previous": frame["previous"].to_numpy(),
                    "current": frame["current"].to_numpy(),
                    "inputs": (frame["middle"] - frame["previous"]).to_numpy(),
                    "news": (frame["current"] - frame["middle"]).to_numpy(),
                    "total": (frame["current"] - frame["previous"]).to_numpy()}))
        estimates[name] = pd.DataFrame(fitted)

    columns = {"revisions": ["candidate", "origin", "period", "previous", "current", "inputs",
                             "news", "total"],
               "predictions": ["candidate", "origin", "period", "prediction", "first_release",
                               "latest"]}
    inputs = [target] + [v for c in candidates.values() for v in (c.indicators or {}).values()]
    return RealTimeResult(
        estimates=estimates,
        revisions=(pd.concat(revisions, ignore_index=True) if revisions
                   else pd.DataFrame(columns=columns["revisions"])),
        predictions=pd.DataFrame(predictions, columns=columns["predictions"]),
        samples=pd.DataFrame(samples),
        failures={k: v for k, v in failures.items() if v},
        pseudo=any(v.pseudo for v in inputs))


def _predictions(name: str, model: Any, date: pd.Timestamp, values: pd.Series,
                 y_low: pd.Series, first_release: pd.Series, latest: pd.Series
                 ) -> list[dict[str, object]]:
    """Return the aggregates of the complete periods beyond the last published target."""
    rows: list[dict[str, object]] = []
    period = y_low.index[-1] + 1
    while True:
        try:
            prediction = _aggregate(values, period, model.conversion)
        except KeyError:
            return rows
        rows.append({"candidate": name, "origin": date, "period": period,
                     "prediction": prediction,
                     "first_release": float(first_release.get(period, np.nan)),
                     "latest": float(latest.get(period, np.nan))})
        period = period + 1
