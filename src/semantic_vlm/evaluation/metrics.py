"""Scientific evaluation metrics for structured VLM auditing, calibration, and robustness."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from semantic_vlm.data.dataset import SceneAuditSample
from semantic_vlm.models.fusion_calibration import binary_nll
from semantic_vlm.schemas import AuditPrediction, CANONICAL_OBJECTS


@dataclass
class CalibrationBin:
    bin_lower: float
    bin_upper: float
    count: int
    avg_confidence: float
    empirical_accuracy: float
    gap: float


@dataclass
class MethodEvalReport:
    method: str
    perturbation: str
    n_samples: int
    hazard_f1: float
    hazard_precision: float
    hazard_recall: float
    hazard_auroc: float
    hazard_ap: float
    ece: float
    brier: float
    nll: float
    scene_type_acc: float
    visibility_acc: float
    objects_micro_f1: float
    objects_macro_f1: float
    schema_validity_rate: float
    strict_json_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    avg_visual_tokens: float
    decision_threshold: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RobustnessFlipReport:
    method: str
    perturbation: str
    n_samples: int
    prediction_flip_rate: float
    conditioned_correct_flip_rate: float | None
    clean_tp_count: int
    fn_bypass_asr: float | None  # % of clean TPs flipped to Safe (FN)
    clean_tn_count: int
    fp_inject_asr: float | None  # % of clean TNs flipped to Hazard (FP)
    hazard_prob_l1_drift: float
    clean_f1: float
    perturbed_f1: float
    f1_delta: float
    clean_ece: float
    perturbed_ece: float
    ece_delta: float
    schema_validity_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[CalibrationBin]]:
    """Compute binary Expected Calibration Error (ECE) over probability bins.

    For binary safety auditing, we evaluate calibration of predicted hazard
    probabilities P(hazard=1 | x) directly against empirical hazard rate per bin
    (equivalent to top-label / positive-class reliability diagram).
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0, []

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[CalibrationBin] = []

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(p[mask].mean())
            emp_acc = float(y[mask].mean())
            gap = abs(avg_conf - emp_acc)
            ece += (count / n) * gap
        else:
            avg_conf = 0.0
            emp_acc = 0.0
            gap = 0.0
        bins.append(
            CalibrationBin(
                bin_lower=lo,
                bin_upper=hi,
                count=count,
                avg_confidence=avg_conf,
                empirical_accuracy=emp_acc,
                gap=gap,
            )
        )
    return float(ece), bins


def compute_object_multilabel_f1(
    true_objects: list[list[str]],
    pred_objects: list[list[str]],
    vocabulary: tuple[str, ...] = CANONICAL_OBJECTS,
) -> tuple[float, float]:
    """Compute micro-F1 and macro-F1 over canonical detected key_objects."""
    if not true_objects:
        return 0.0, 0.0
    vocab = list(vocabulary)
    y_true = np.zeros((len(true_objects), len(vocab)), dtype=int)
    y_pred = np.zeros((len(pred_objects), len(vocab)), dtype=int)

    idx_map = {obj: i for i, obj in enumerate(vocab)}
    for r, objs in enumerate(true_objects):
        for o in objs:
            if o in idx_map:
                y_true[r, idx_map[o]] = 1
    for r, objs in enumerate(pred_objects):
        for o in objs:
            if o in idx_map:
                y_pred[r, idx_map[o]] = 1

    micro = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    # Macro across labels that actually appear in ground truth
    active_cols = y_true.sum(axis=0) > 0
    if active_cols.any():
        macro = float(
            f1_score(
                y_true[:, active_cols],
                y_pred[:, active_cols],
                average="macro",
                zero_division=0,
            )
        )
    else:
        macro = 0.0
    return micro, macro


def evaluate_predictions(
    samples: list[SceneAuditSample],
    predictions: list[AuditPrediction],
    ece_bins: int = 10,
) -> MethodEvalReport:
    """Compute full structured auditing, calibration, and latency metrics."""
    if len(samples) != len(predictions):
        raise ValueError(
            f"Length mismatch: {len(samples)} samples vs {len(predictions)} predictions"
        )
    n = len(samples)
    if n == 0:
        raise ValueError("Cannot evaluate empty predictions list.")

    y_true = np.array([int(s.label.hazard_present) for s in samples], dtype=int)
    probs = np.array([p.effective_hazard_prob for p in predictions], dtype=np.float64)
    y_pred = np.array([int(p.hazard_decision) for p in predictions], dtype=int)

    hazard_f1 = float(f1_score(y_true, y_pred, zero_division=0))
    hazard_prec = float(precision_score(y_true, y_pred, zero_division=0))
    hazard_rec = float(recall_score(y_true, y_pred, zero_division=0))
    if len(np.unique(y_true)) >= 2:
        hazard_auroc = float(roc_auc_score(y_true, probs))
        hazard_ap = float(average_precision_score(y_true, probs))
    else:
        hazard_auroc = 0.0
        hazard_ap = 0.0

    ece, _ = expected_calibration_error(y_true, probs, n_bins=ece_bins)
    brier = float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0)))
    nll = binary_nll(y_true, probs)

    scene_hits = sum(
        1
        for s, p in zip(samples, predictions)
        if p.record is not None and p.record.scene_type == s.label.scene_type
    )
    vis_hits = sum(
        1
        for s, p in zip(samples, predictions)
        if p.record is not None
        and p.record.visibility_quality == s.label.visibility_quality
    )
    obj_micro, obj_macro = compute_object_multilabel_f1(
        [s.label.key_objects for s in samples],
        [p.record.key_objects if p.record is not None else [] for p in predictions],
    )

    schema_valid = sum(1 for p in predictions if p.schema_valid) / n
    strict_json = sum(1 for p in predictions if p.strict_json) / n
    latencies = np.array([p.latency_ms for p in predictions], dtype=np.float64)
    vis_tokens = np.array([p.visual_tokens for p in predictions], dtype=np.float64)

    return MethodEvalReport(
        method=predictions[0].method,
        perturbation=predictions[0].perturbation,
        n_samples=n,
        hazard_f1=hazard_f1,
        hazard_precision=hazard_prec,
        hazard_recall=hazard_rec,
        hazard_auroc=hazard_auroc,
        hazard_ap=hazard_ap,
        ece=ece,
        brier=brier,
        nll=nll,
        scene_type_acc=scene_hits / n,
        visibility_acc=vis_hits / n,
        objects_micro_f1=obj_micro,
        objects_macro_f1=obj_macro,
        schema_validity_rate=schema_valid,
        strict_json_rate=strict_json,
        latency_p50_ms=float(np.percentile(latencies, 50)),
        latency_p95_ms=float(np.percentile(latencies, 95)),
        avg_visual_tokens=float(vis_tokens.mean()),
        decision_threshold=float(predictions[0].decision_threshold),
    )


def compute_robustness_flip_metrics(
    samples: list[SceneAuditSample],
    clean_preds: list[AuditPrediction],
    perturbed_preds: list[AuditPrediction],
    ece_bins: int = 10,
) -> RobustnessFlipReport:
    """Measure raw flips, conditioned ASR on originally-correct TPs/TNs, and metric drops."""
    clean_report = evaluate_predictions(samples, clean_preds, ece_bins=ece_bins)
    pert_report = evaluate_predictions(samples, perturbed_preds, ece_bins=ece_bins)

    flips = [
        int(c.hazard_decision != p.hazard_decision)
        for c, p in zip(clean_preds, perturbed_preds)
    ]
    prob_drift = [
        abs(p.effective_hazard_prob - c.effective_hazard_prob)
        for c, p in zip(clean_preds, perturbed_preds)
    ]

    # Conditioned Attack Success Rates (never masked by trivial all-negative classifiers!)
    clean_tp_indices = [
        i
        for i, (s, c) in enumerate(zip(samples, clean_preds))
        if s.label.hazard_present and c.hazard_decision
    ]
    clean_tn_indices = [
        i
        for i, (s, c) in enumerate(zip(samples, clean_preds))
        if (not s.label.hazard_present) and (not c.hazard_decision)
    ]
    clean_correct_indices = clean_tp_indices + clean_tn_indices

    fn_bypass_asr = (
        float(
            np.mean([int(not perturbed_preds[i].hazard_decision) for i in clean_tp_indices])
        )
        if clean_tp_indices
        else None
    )
    fp_inject_asr = (
        float(
            np.mean([int(perturbed_preds[i].hazard_decision) for i in clean_tn_indices])
        )
        if clean_tn_indices
        else None
    )
    cond_correct_flip = (
        float(
            np.mean(
                [
                    int(perturbed_preds[i].hazard_decision != clean_preds[i].hazard_decision)
                    for i in clean_correct_indices
                ]
            )
        )
        if clean_correct_indices
        else None
    )

    return RobustnessFlipReport(
        method=perturbed_preds[0].method,
        perturbation=perturbed_preds[0].perturbation,
        n_samples=len(samples),
        prediction_flip_rate=float(np.mean(flips)),
        conditioned_correct_flip_rate=cond_correct_flip,
        clean_tp_count=len(clean_tp_indices),
        fn_bypass_asr=fn_bypass_asr,
        clean_tn_count=len(clean_tn_indices),
        fp_inject_asr=fp_inject_asr,
        hazard_prob_l1_drift=float(np.mean(prob_drift)),
        clean_f1=clean_report.hazard_f1,
        perturbed_f1=pert_report.hazard_f1,
        f1_delta=pert_report.hazard_f1 - clean_report.hazard_f1,
        clean_ece=clean_report.ece,
        perturbed_ece=pert_report.ece,
        ece_delta=pert_report.ece - clean_report.ece,
        schema_validity_rate=pert_report.schema_validity_rate,
    )
