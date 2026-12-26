"""Interpolation without indicators, exact on the low-frequency data.

Two steps, valid for stocks and flows:

1. **Preliminary profile.** Each target becomes one point: its level per
   sub-period (``b / sum c_t``) placed at the centre of the periods it covers
   (``sum c_t t / sum c_t``). A stock observed at the end of the year is a point
   at the last sub-period; an annual flow, one at mid-year. A curve through
   those points gives the profile ``p``. Beyond them it is extended with the
   slope between the two nearest points (``edge="linear"``) or kept constant.
2. **Aggregation correction.** Stocks already match. For flows and averages the
   profile does not add up in general (``C p != b``), so the discrepancy is
   removed either by spreading it evenly (``correction="uniform"``, which leaves
   steps between low-frequency periods) or smoothly
   (``correction="smooth"``: least change in the first differences, i.e.
   additive Denton-Cholette on ``p``).

A straight line is recovered exactly. Nothing here uses economic information:
the shape inside each period comes from the curve, not from data.
"""

from __future__ import annotations

from dataclasses import replace
from enum import Enum

import numpy as np
from scipy import linalg
from scipy.interpolate import CubicSpline, PchipInterpolator

from tempdisagg.benchmarking.denton import DentonBenchmarker
from tempdisagg.core.data import DisaggregationData, RowKind
from tempdisagg.estimation.base import MethodOutput
from tempdisagg.estimation.diagnostics import DiagnosticLog
from tempdisagg.exceptions import InputValidationError


class InterpolationCurve(str, Enum):
    """Curve through the low-frequency points."""

    LINEAR = "linear"
    PCHIP = "pchip"    # monotone cubic: no overshooting between points
    CUBIC = "cubic"    # natural cubic spline


class InterpolationCorrection(str, Enum):
    """How the aggregation discrepancy of the profile is removed."""

    SMOOTH = "smooth"
    UNIFORM = "uniform"


class InterpolationEdge(str, Enum):
    """Behaviour of the profile beyond the first and the last point."""

    LINEAR = "linear"
    HOLD = "hold"


class Interpolator:
    """Interpolate the low-frequency points and restore the aggregation constraint."""

    def __init__(
        self, curve: InterpolationCurve | str = InterpolationCurve.LINEAR,
        correction: InterpolationCorrection | str = InterpolationCorrection.SMOOTH,
        edge: InterpolationEdge | str = InterpolationEdge.LINEAR,
    ) -> None:
        try:
            self.curve = InterpolationCurve(curve)
            self.correction = InterpolationCorrection(correction)
            self.edge = InterpolationEdge(edge)
        except ValueError as exc:
            raise InputValidationError(str(exc)) from exc

    def disaggregate(self, data: DisaggregationData) -> MethodOutput:
        """Return the corrected profile."""
        profile = self.profile(data)
        matrix = data.aggregation_matrix
        gap = data.y_low - matrix @ profile
        tolerance = 1e-12 * max(1.0, float(np.max(np.abs(data.y_low))))
        if float(np.max(np.abs(gap))) <= tolerance:
            values = profile
        elif self.correction is InterpolationCorrection.UNIFORM:
            values = profile + matrix.T @ linalg.solve(matrix @ matrix.T, gap, assume_a="pos")
        else:
            problem = replace(data, indicators=profile[:, None], indicator_names=("profile",),
                              completed_indicators=np.zeros((data.n_high, 1), dtype=bool))
            values = DentonBenchmarker("cholette", "additive", 1).disaggregate(problem).values
        return MethodOutput(values=values, fitted_low=matrix @ profile,
                            diagnostics=DiagnosticLog())

    def profile(self, data: DisaggregationData) -> np.ndarray:
        """Preliminary profile: the curve before the aggregation correction."""
        rows = data.row_kind != RowKind.CONSTRAINT.value
        weights = data.aggregation_matrix[rows]
        size = weights.sum(axis=1)
        position = weights @ np.arange(data.n_high) / size
        level = data.y_low[rows] / size
        grid = np.arange(data.n_high, dtype=float)
        if position.size == 1:
            return np.full(data.n_high, level[0])
        inside = np.clip(grid, position[0], position[-1])
        if self.curve is InterpolationCurve.LINEAR or position.size == 2:
            values = np.interp(inside, position, level)
        elif self.curve is InterpolationCurve.PCHIP:
            values = PchipInterpolator(position, level)(inside)
        else:
            values = CubicSpline(position, level, bc_type="natural")(inside)
        if self.edge is InterpolationEdge.LINEAR:
            slopes = np.diff(level)[[0, -1]] / np.diff(position)[[0, -1]]
            values = values + slopes[0] * np.minimum(grid - position[0], 0.0)
            values = values + slopes[1] * np.maximum(grid - position[-1], 0.0)
        return np.asarray(values, dtype=float)
