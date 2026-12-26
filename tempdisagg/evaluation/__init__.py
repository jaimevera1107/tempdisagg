"""Empirical evaluation of disaggregation models.

``backtest``             out-of-sample extrapolation of the low-frequency aggregate
``revision_analysis``    revisions caused by the arrival of new periods
``conformity``           co-movement of the estimate with its indicators
``common_factor_test``   Chow-Lin restriction inside the ADL(1,1) model
``real_time_evaluation`` estimates and revisions with dated vintages of the inputs
``parametric_bootstrap`` prediction error with every parameter re-estimated
``reconcile_draws``      uncertainty after reconciling several series
``SelectionRule``        choice of a method fixed before seeing the errors
"""

from tempdisagg.evaluation.backtest import BacktestResult, Candidate, backtest
from tempdisagg.evaluation.conformity import conformity
from tempdisagg.evaluation.revisions import RevisionResult, revision_analysis
from tempdisagg.evaluation.selection import Selection, SelectionRule
from tempdisagg.evaluation.specification import CommonFactorTest, common_factor_test
from tempdisagg.evaluation.uncertainty import (
    BootstrapResult,
    parametric_bootstrap,
    reconcile_draws,
)
from tempdisagg.evaluation.vintages import (
    RealTimeCandidate,
    RealTimeResult,
    VintageSeries,
    real_time_evaluation,
)

__all__ = [
    "BootstrapResult",
    "RealTimeCandidate",
    "RealTimeResult",
    "Selection",
    "SelectionRule",
    "VintageSeries",
    "parametric_bootstrap",
    "real_time_evaluation",
    "reconcile_draws",
    "BacktestResult",
    "Candidate",
    "CommonFactorTest",
    "RevisionResult",
    "backtest",
    "common_factor_test",
    "conformity",
    "revision_analysis",
]
