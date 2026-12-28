"""tempdisagg: temporal disaggregation of time series.

Methods follow the R package ``tempdisagg`` (Sax and Steiner, 2013):
Chow-Lin, Fernandez, Litterman, dynamic Chow-Lin, Denton, Denton-Cholette,
uniform and OLS, with any number of high-frequency indicators. Every method
is configurable through its specification class (:mod:`tempdisagg.methods`).

Quick use::

    from tempdisagg import disaggregate, TemporalDisaggregator
    series = disaggregate(y_annual, indicators)                 # automation
    result = TemporalDisaggregator("fernandez", include_intercept=False).fit(
        y_annual, indicators)                                    # analysis
"""

from tempdisagg._version import __version__ as __version__
from tempdisagg.core.aggregation import Conversion, temporal_aggregate
from tempdisagg.core.constraints import LinearConstraint, aggregate_constraints, known_values
from tempdisagg.core.data import DataAligner, DisaggregationData
from tempdisagg.estimation.rho import RhoOptimizerSettings
from tempdisagg.evaluation import (
    BacktestResult,
    BootstrapResult,
    Candidate,
    CommonFactorTest,
    RealTimeCandidate,
    RealTimeResult,
    RevisionResult,
    Selection,
    SelectionRule,
    VintageSeries,
    backtest,
    common_factor_test,
    conformity,
    parametric_bootstrap,
    real_time_evaluation,
    reconcile_draws,
    revision_analysis,
)
from tempdisagg.exceptions import (
    ArtificialDataWarning,
    ExactFitWarning,
    ExperimentalMethodWarning,
    IllConditionedWarning,
    IndicatorSignWarning,
    IneffectiveParameterWarning,
    InfeasibleConstraintError,
    InputValidationError,
    MissingTargetWarning,
    MultipleOptimaWarning,
    NumericalError,
    RedundantConstraintWarning,
    RhoBoundaryWarning,
    RhoNotIdentifiedWarning,
    SingularDesignError,
    TempDisaggError,
    TempDisaggWarning,
)
from tempdisagg.indicators import impulse, level_shift
from tempdisagg.legacy import Retropolarizer, TempDisaggModel
from tempdisagg.methods import (
    OLS,
    ChowLin,
    Denton,
    DynamicChowLin,
    Fernandez,
    Interpolation,
    Litterman,
    Proietti,
    Uniform,
    available_methods,
    make_method,
)
from tempdisagg.model import TemporalDisaggregator, disaggregate
from tempdisagg.preprocessing.settings import CompletionSettings, PaddingSettings
from tempdisagg.ratios import RatioResult, disaggregate_ratio
from tempdisagg.reconciliation.cross_section import (
    CrossSectionalReconciler,
    CrossSectionalResult,
)
from tempdisagg.reconciliation.non_negative import NonNegativeReconciler
from tempdisagg.reconciliation.system import (
    SeriesInequality,
    SeriesLink,
    SystemReconciler,
    SystemResult,
    hierarchy_links,
)
from tempdisagg.results import DisaggregationResult
from tempdisagg.splicing.series_splicer import SeriesSplicer, SplicingMethod, SplicingResult

__all__ = [
    "Interpolation",
    "BootstrapResult",
    "RealTimeCandidate",
    "RealTimeResult",
    "Selection",
    "SelectionRule",
    "VintageSeries",
    "parametric_bootstrap",
    "real_time_evaluation",
    "reconcile_draws",
    "OLS",
    "ArtificialDataWarning",
    "BacktestResult",
    "Candidate",
    "ChowLin",
    "CommonFactorTest",
    "CompletionSettings",
    "CrossSectionalReconciler",
    "CrossSectionalResult",
    "Conversion",
    "DataAligner",
    "Denton",
    "DisaggregationData",
    "DisaggregationResult",
    "DynamicChowLin",
    "ExactFitWarning",
    "ExperimentalMethodWarning",
    "Fernandez",
    "IllConditionedWarning",
    "IndicatorSignWarning",
    "IneffectiveParameterWarning",
    "InfeasibleConstraintError",
    "InputValidationError",
    "LinearConstraint",
    "Litterman",
    "MissingTargetWarning",
    "MultipleOptimaWarning",
    "NonNegativeReconciler",
    "NumericalError",
    "PaddingSettings",
    "Proietti",
    "RatioResult",
    "RedundantConstraintWarning",
    "RevisionResult",
    "Retropolarizer",
    "RhoBoundaryWarning",
    "RhoNotIdentifiedWarning",
    "RhoOptimizerSettings",
    "SeriesInequality",
    "SeriesLink",
    "SeriesSplicer",
    "SystemReconciler",
    "SystemResult",
    "hierarchy_links",
    "SingularDesignError",
    "SplicingMethod",
    "SplicingResult",
    "TempDisaggError",
    "TempDisaggModel",
    "TempDisaggWarning",
    "TemporalDisaggregator",
    "Uniform",
    "aggregate_constraints",
    "available_methods",
    "backtest",
    "common_factor_test",
    "conformity",
    "disaggregate",
    "disaggregate_ratio",
    "impulse",
    "known_values",
    "level_shift",
    "make_method",
    "revision_analysis",
    "temporal_aggregate",
]
