"""Pre-specified choice of a method from a backtest.

The rule is fixed before looking at the errors: among the candidates evaluated
at every origin, take the first in ``preference`` whose metric is within
``tolerance`` of the best one. With few origins the ranking is noisy, so a
simpler method is kept unless another is clearly better.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tempdisagg.evaluation.backtest import BacktestResult
from tempdisagg.exceptions import InputValidationError

#: Metrics where smaller is better.
METRICS: tuple[str, ...] = ("RMSE", "MAE", "MAPE_%")


@dataclass(frozen=True)
class Selection:
    """Chosen candidate, the evidence and the reason."""

    chosen: str
    reason: str
    table: pd.DataFrame = field(repr=False)


@dataclass(frozen=True)
class SelectionRule:
    """Prefer the first candidate that is close enough to the best.

    Parameters
    ----------
    preference : sequence of str
        Candidates from most to least preferred (usually simplest first).
    metric : {"RMSE", "MAE", "MAPE_%"}, default "RMSE"
    tolerance : float, default 0.05
        Accepted relative distance to the best metric; 0 takes the best.
    min_origins : int, default 3
        Origins required for the comparison.
    """

    preference: Sequence[str]
    metric: str = "RMSE"
    tolerance: float = 0.05
    min_origins: int = 3

    def __post_init__(self) -> None:
        if not self.preference or len(set(self.preference)) != len(self.preference):
            raise InputValidationError("preference must list distinct candidates.")
        if self.metric not in METRICS:
            raise InputValidationError(f"metric must be one of {METRICS}.")
        if not np.isfinite(self.tolerance) or self.tolerance < 0:
            raise InputValidationError("tolerance must be a non-negative number.")
        if self.min_origins < 1:
            raise InputValidationError("min_origins must be positive.")

    def select(self, result: BacktestResult) -> Selection:
        """Apply the rule; candidates with a missing origin are not eligible."""
        table = result.summary()
        if set(self.preference) != set(table.index):
            raise InputValidationError(
                "preference must name exactly the candidates of the backtest: "
                f"{sorted(table.index)}.")
        n_origins = len(result.actual)
        if n_origins < self.min_origins:
            raise InputValidationError(
                f"The backtest has {n_origins} origins; the rule requires {self.min_origins}.")
        table = table.loc[list(self.preference)]
        table["eligible"] = (table["n_origins"] == n_origins) & np.isfinite(table[self.metric])
        if not table["eligible"].any():
            raise InputValidationError("No candidate could be evaluated at every origin.")
        eligible = table.loc[table["eligible"], self.metric]
        best = str(eligible.idxmin())
        table["ratio_to_best"] = np.where(table["eligible"],
                                          _ratio(table[self.metric], eligible[best]), np.nan)
        chosen = str(table.index[table["ratio_to_best"] <= 1.0 + self.tolerance][0])
        reason = (f"'{chosen}' has the lowest {self.metric} ({eligible[best]:.4g})."
                  if chosen == best else
                  f"'{chosen}' is preferred to '{best}': its {self.metric} is within "
                  f"{self.tolerance:.0%} of the best.")
        return Selection(chosen, reason, table)


def _ratio(values: pd.Series, best: float) -> np.ndarray:
    """Ratio to the best value (1 for exact ties at zero)."""
    array = values.to_numpy(dtype=float)
    if best == 0.0:
        return np.where(array == 0.0, 1.0, np.inf)
    return array / best
