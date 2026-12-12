"""Evaluation metrics and publication-quality plotting utilities."""

from semantic_vlm.evaluation.metrics import (
    CalibrationBin,
    MethodEvalReport,
    RobustnessFlipReport,
    compute_object_multilabel_f1,
    compute_robustness_flip_metrics,
    evaluate_predictions,
    expected_calibration_error,
)
from semantic_vlm.evaluation.plots import (
    plot_method_comparison,
    plot_pr_curves,
    plot_reliability_diagrams,
    plot_robustness_heatmap,
)

__all__ = [
    "CalibrationBin",
    "MethodEvalReport",
    "RobustnessFlipReport",
    "compute_object_multilabel_f1",
    "compute_robustness_flip_metrics",
    "evaluate_predictions",
    "expected_calibration_error",
    "plot_method_comparison",
    "plot_pr_curves",
    "plot_reliability_diagrams",
    "plot_robustness_heatmap",
]
