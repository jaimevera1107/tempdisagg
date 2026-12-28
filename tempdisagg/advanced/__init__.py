"""Model-based alternatives to the classical estimators.

=====================================  =============================================
Class                                  Model
=====================================  =============================================
:class:`StateSpaceDisaggregator`       structural model, Kalman filter and smoother
:class:`BayesianDisaggregator`         hierarchical Gaussian model, posterior paths
:class:`RegularizedRegression`         ridge, lasso and elastic net on aggregates
:class:`KernelHybrid`                  non-linear indicator model, coherent projection
=====================================  =============================================

They accept the same pandas inputs, conversion rules, constraints and weights as
:class:`~tempdisagg.model.TemporalDisaggregator`. None of them is in the R package.
"""

from tempdisagg.advanced.bayes import BayesianDisaggregator, BayesResult, PriorSettings
from tempdisagg.advanced.regularized import (
    KernelHybrid,
    PenalizedResult,
    RegularizedRegression,
)
from tempdisagg.advanced.state_space import StateSpaceDisaggregator, StateSpaceResult

__all__ = [
    "BayesResult",
    "BayesianDisaggregator",
    "KernelHybrid",
    "PenalizedResult",
    "PriorSettings",
    "RegularizedRegression",
    "StateSpaceDisaggregator",
    "StateSpaceResult",
]
