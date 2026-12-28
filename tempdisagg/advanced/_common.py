"""Pieces shared by the advanced models: data access and rolling-origin selection."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import linalg

from tempdisagg.core.aggregation import Conversion
from tempdisagg.core.constraints import LinearConstraint
from tempdisagg.core.data import DataAligner, DisaggregationData
from tempdisagg.core.linalg import cholesky_lower
from tempdisagg.covariance import AR1Covariance
from tempdisagg.exceptions import InputValidationError


def align(
    y_low: pd.Series, indicators: pd.Series | pd.DataFrame | None, conversion: Conversion | str,
    high_freq: str | None = None, constraints: Sequence[LinearConstraint] = (),
    weights: pd.Series | None = None,
) -> DisaggregationData:
    """Build the aligned problem with the same rules as ``TemporalDisaggregator``."""
    return DataAligner(conversion).from_series(y_low, indicators, high_freq, constraints, weights)


def require_indicators(data: DisaggregationData, model: str) -> None:
    """Raise if the model has no indicators to work with."""
    if not data.has_indicators:
        raise InputValidationError(f"{model} needs at least one indicator.")


def output_series(vector: np.ndarray, data: DisaggregationData, name: str = "estimate"
                  ) -> pd.Series:
    """Return the vector over the grid without completed periods."""
    return pd.Series(vector, index=data.high_index, name=name)[~data.artificial_high]


@dataclass(frozen=True)
class Distribution:
    """AR(1) distribution of low-frequency residuals for one ``rho``.

    ``D u_l`` with ``D = Sigma C' V^-1`` satisfies ``C D = I``: adding it to any
    preliminary series makes it coherent.
    """

    cross: np.ndarray  # Sigma C'
    root: np.ndarray   # lower Cholesky factor of V

    @classmethod
    def build(cls, matrix: np.ndarray, rho: float) -> Distribution:
        """Compute ``Sigma C'`` and the factor of ``V = C Sigma C'``."""
        factor = AR1Covariance().factor(rho, matrix.shape[1])
        cross = factor.apply(factor.apply_transpose(matrix.T))
        variance = matrix @ cross
        return cls(cross, cholesky_lower(0.5 * (variance + variance.T), "V = C Sigma C'"))

    def whiten(self, value: np.ndarray, rows: int | None = None) -> np.ndarray:
        """Return ``R^-1 value`` for the first ``rows`` rows."""
        root = self.root if rows is None else self.root[:rows, :rows]
        return np.asarray(linalg.solve_triangular(root, value[:root.shape[0]], lower=True))

    def distribute(self, residual: np.ndarray, rows: int | None = None) -> np.ndarray:
        """Return ``Sigma C' V^-1 residual`` using the first ``rows`` rows."""
        size = self.root.shape[0] if rows is None else rows
        weights = linalg.cho_solve((self.root[:size, :size], True), residual[:size])
        return np.asarray(self.cross[:, :size] @ weights)


def rolling_origin_errors(
    data: DisaggregationData, candidates: Iterable[tuple],
    predict: Callable[[int, tuple], np.ndarray], min_train: int,
) -> pd.DataFrame:
    """One-step-ahead errors of the aggregate for every candidate setting.

    ``predict(origin, candidate)`` must return the high-frequency estimate that
    uses only the first ``origin`` low-frequency values (and nothing estimated
    from later ones); it is aggregated over the next period and compared with
    its value. Rows: candidates; columns: origins.
    """
    n_low = data.n_low
    if not np.all(data.target_rows):
        raise InputValidationError(
            "Selection by rolling origin supports low-frequency targets only; fix the "
            "hyperparameters to combine them with additional constraints.")
    if n_low - min_train < 2:
        raise InputValidationError(
            f"Rolling-origin selection needs at least {min_train + 2} low-frequency values; "
            f"got {n_low}. Fix the hyperparameters or reduce min_train.")
    origins = range(min_train, n_low)
    table = {
        candidate: [float(data.aggregation_matrix[origin] @ predict(origin, candidate)
                          - data.y_low[origin]) for origin in origins]
        for candidate in candidates}
    frame = pd.DataFrame.from_dict(table, orient="index", columns=list(data.low_index[min_train:]))
    frame.index = pd.MultiIndex.from_tuples(list(table))
    return frame
