"""Publication-ready scientific plots for PR curves, calibration, and robustness."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from semantic_vlm.evaluation.metrics import (
    MethodEvalReport,
    RobustnessFlipReport,
    expected_calibration_error,
)


def plot_pr_curves(
    y_true: np.ndarray,
    method_probs: dict[str, np.ndarray],
    method_thresholds: dict[str, float],
    output_path: str | Path,
) -> Path:
    """Plot Precision-Recall curves across methods with chosen operating thresholds."""
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150)
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]

    for idx, (name, probs) in enumerate(method_probs.items()):
        color = colors[idx % len(colors)]
        prec, rec, thrs = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        ax.plot(rec, prec, lw=2.2, color=color, label=f"{name} (AP={ap:.3f})")

        # Mark chosen operating threshold
        thr = method_thresholds.get(name, 0.5)
        if len(thrs) > 0:
            nearest = int(np.argmin(np.abs(thrs - thr)))
            ax.scatter(
                [rec[nearest]],
                [prec[nearest]],
                s=75,
                color=color,
                edgecolors="black",
                zorder=5,
            )

    baseline = float(np.mean(y_true))
    ax.axhline(baseline, ls="--", color="gray", lw=1.2, label=f"No-Skill ({baseline:.2f})")
    ax.set_xlabel("Recall (Hazard Detection Sensitivity)", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title("Precision-Recall Curves & Tuned Operating Points", fontsize=12, fontweight="bold")
    ax.set_xlim(-0.02, 1.03)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_reliability_diagrams(
    y_true: np.ndarray,
    method_probs: dict[str, np.ndarray],
    output_path: str | Path,
    n_bins: int = 10,
) -> Path:
    """Plot side-by-side calibration reliability diagrams with ECE annotations."""
    methods = list(method_probs.items())
    ncols = len(methods)
    fig, axes = plt.subplots(1, ncols, figsize=(4.3 * ncols, 4.2), dpi=150, squeeze=False)

    for idx, (name, probs) in enumerate(methods):
        ax = axes[0, idx]
        ece, bins = expected_calibration_error(y_true, probs, n_bins=n_bins)
        centers = [(b.bin_lower + b.bin_upper) / 2.0 for b in bins]
        width = 1.0 / n_bins
        emp_accs = [b.empirical_accuracy if b.count > 0 else 0.0 for b in bins]
        avg_confs = [b.avg_confidence if b.count > 0 else 0.0 for b in bins]

        ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1.2, label="Perfect Calibration")
        ax.bar(
            centers,
            emp_accs,
            width=width * 0.85,
            alpha=0.75,
            color="#4C72B0",
            edgecolor="black",
            label="Empirical Rate",
        )
        # Highlight calibration gap
        for c, acc, conf, b in zip(centers, emp_accs, avg_confs, bins):
            if b.count > 0:
                ax.bar(
                    c,
                    conf - acc,
                    bottom=acc,
                    width=width * 0.85,
                    alpha=0.35,
                    color="#C44E52",
                    edgecolor="#C44E52",
                    hatch="//",
                )

        ax.set_title(f"{name}\nECE = {ece:.3f}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Predicted Hazard Prob.")
        if idx == 0:
            ax.set_ylabel("Empirical Hazard Frequency")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.25)

    fig.suptitle("Calibration Reliability Diagrams (Lower ECE = Better Calibrated)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_robustness_heatmap(
    flip_reports: list[RobustnessFlipReport],
    output_path: str | Path,
) -> Path:
    """Plot Perturbation x Method heatmap of Prediction Flip Rates."""
    methods = list(dict.fromkeys(r.method for r in flip_reports))
    perturbations = list(dict.fromkeys(r.perturbation for r in flip_reports))
    matrix = np.zeros((len(methods), len(perturbations)), dtype=np.float64)

    lookup = {(r.method, r.perturbation): r.prediction_flip_rate for r in flip_reports}
    for i, m in enumerate(methods):
        for j, p in enumerate(perturbations):
            matrix[i, j] = lookup.get((m, p), 0.0) * 100.0  # percent

    fig, ax = plt.subplots(figsize=(max(7.0, 1.5 * len(perturbations)), 3.8 + 0.6 * len(methods)), dpi=150)
    im = ax.imshow(matrix, cmap="YlOrRd", vmin=0.0, vmax=max(35.0, float(matrix.max()) + 2.0), aspect="auto")

    ax.set_xticks(range(len(perturbations)))
    ax.set_xticklabels(perturbations, rotation=20, ha="right", fontsize=10)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=10)

    for i in range(len(methods)):
        for j in range(len(perturbations)):
            val = matrix[i, j]
            txt_color = "white" if val > 22.0 else "black"
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_color, fontweight="bold", fontsize=10)

    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label("Hazard Decision Flip Rate (%)", fontsize=10)
    ax.set_title("Robustness Stress Test: Prediction Flip Rate Under Image Perturbations", fontsize=12, fontweight="bold")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_method_comparison(
    reports: list[MethodEvalReport],
    output_path: str | Path,
) -> Path:
    """Plot clean-split summary bar chart across progressive methods."""
    metrics = [
        ("Hazard F1", [r.hazard_f1 for r in reports]),
        ("Schema Valid", [r.schema_validity_rate for r in reports]),
        ("1 - ECE (Calib.)", [max(0.0, 1.0 - r.ece) for r in reports]),
        ("Objects Micro-F1", [r.objects_micro_f1 for r in reports]),
    ]
    methods = [r.method for r in reports]
    x = np.arange(len(metrics))
    width = 0.78 / max(1, len(methods))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#8172B3"]

    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)
    for m_idx, method_name in enumerate(methods):
        vals = [vals_list[m_idx] for _, vals_list in metrics]
        offset = (m_idx - (len(methods) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=method_name, color=colors[m_idx % len(colors)])
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=10.5)
    ax.set_ylim(0.0, 1.13)
    ax.set_ylabel("Score (Higher is Better)")
    ax.set_title("Progressive Method Comparison on Clean Test Split", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
