"""Render publication plots from the verified v2 NVIDIA L4 GPU benchmark summary JSON."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    data = json.loads(
        (ROOT / "outputs" / "benchmark" / "colab_l4_summary.json").read_text(encoding="utf-8")
    )
    plots_dir = ROOT / "outputs" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean Test Split Progressive Method Comparison (N=250)
    clean = [r for r in data["clean_test_comparison"] if r["method"] != "dummy_base_rate"]
    methods = [r["method"] for r in clean]
    metric_specs = [
        ("AUROC", [r["auroc"] for r in clean]),
        ("Hazard F1", [r["hazard_f1"] for r in clean]),
        ("1 - ECE (Calib.)", [1.0 - r["ece"] for r in clean]),
        ("1 - Brier", [1.0 - r["brier"] for r in clean]),
    ]
    x = np.arange(len(metric_specs))
    width = 0.2
    colors = ["#4C72B0", "#8172B3", "#55A868", "#DD8452"]

    fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=150)
    for idx, m in enumerate(methods):
        vals = [spec[1][idx] for spec in metric_specs]
        offset = (idx - (len(methods) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=m, color=colors[idx % len(colors)])
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.axhline(0.50, ls="--", color="gray", lw=1.0, alpha=0.7, label="dummy_base_rate AUROC (0.500)")
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in metric_specs], fontsize=10.5)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Score (Higher is Better)")
    ax.set_title(
        "Colab L4 GPU (v2) — Qwen2.5-VL-3B + SigLIP 2 Clean Test Comparison (N=250, 50/50 Balanced)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(plots_dir / "colab_l4_method_comparison.png")
    plt.close(fig)

    # 2. Conditioned Bidirectional Robustness Heatmap (FN-Bypass ASR & Perturbed F1)
    rob = data["robustness_ablation"]
    r_methods = ["zero_shot", "fusion_calibrated", "lora"]
    r_perts = ["jpeg_q15", "crop_75", "rotate_15", "typo_fn_bypass", "typo_fp_inject", "low_light_blur"]
    lookup = {(r["method"], r["perturbation"]): r for r in rob}

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), dpi=150)

    # Panel A: Perturbed Hazard F1 across all 6 corruptions
    f1_mat = np.array([[lookup[(m, p)]["pert_f1"] for p in r_perts] for m in r_methods], dtype=np.float64)
    im0 = axes[0].imshow(f1_mat, cmap="YlGn", vmin=0.45, vmax=0.90, aspect="auto")
    axes[0].set_xticks(range(len(r_perts)))
    axes[0].set_xticklabels(r_perts, rotation=22, ha="right", fontsize=9.5)
    axes[0].set_yticks(range(len(r_methods)))
    axes[0].set_yticklabels(r_methods, fontsize=10)
    for i in range(len(r_methods)):
        for j in range(len(r_perts)):
            v = f1_mat[i, j]
            axes[0].text(j, i, f"{v:.3f}", ha="center", va="center", color="white" if v > 0.77 else "black", fontweight="bold", fontsize=9.5)
    fig.colorbar(im0, ax=axes[0], shrink=0.88, label="Perturbed Hazard F1 (Higher = Better)")
    axes[0].set_title("Perturbed Hazard F1 (N=80 Stratified)", fontsize=11, fontweight="bold")

    # Panel B: Conditioned Attack Success Rate (FN-Bypass on Clean TP for typo_fn_bypass/corruptions, FP-Inject on Clean TN for typo_fp_inject)
    asr_mat = np.zeros((len(r_methods), len(r_perts)), dtype=np.float64)
    labels_mat = [[""] * len(r_perts) for _ in r_methods]
    for i, m in enumerate(r_methods):
        for j, p in enumerate(r_perts):
            row = lookup[(m, p)]
            if p == "typo_fp_inject":
                asr_mat[i, j] = row["fp_asr_pct"]
                labels_mat[i][j] = f"FP {row['fp_asr_pct']:.1f}%\n(n={row['clean_tn']})"
            else:
                asr_mat[i, j] = row["fn_asr_pct"]
                labels_mat[i][j] = f"FN {row['fn_asr_pct']:.1f}%\n(n={row['clean_tp']})"

    im1 = axes[1].imshow(asr_mat, cmap="YlOrRd", vmin=0.0, vmax=60.0, aspect="auto")
    axes[1].set_xticks(range(len(r_perts)))
    axes[1].set_xticklabels(r_perts, rotation=22, ha="right", fontsize=9.5)
    axes[1].set_yticks(range(len(r_methods)))
    axes[1].set_yticklabels(r_methods, fontsize=10)
    for i in range(len(r_methods)):
        for j in range(len(r_perts)):
            v = asr_mat[i, j]
            axes[1].text(j, i, labels_mat[i][j], ha="center", va="center", color="white" if v > 32.0 else "black", fontweight="bold", fontsize=8.5)
    fig.colorbar(im1, ax=axes[1], shrink=0.88, label="Conditioned ASR (%) (Lower = Better)")
    axes[1].set_title("Conditioned ASR on Clean TP / TN (Unseen Top-Banner Attacks)", fontsize=11, fontweight="bold")

    fig.suptitle("Colab L4 GPU (v2) — Controlled Robustness & Bidirectional Typographic Attack Ablation", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "colab_l4_robustness_heatmap.png")
    plt.close(fig)
    print("Generated verified v2 Colab L4 plots in outputs/plots/")


if __name__ == "__main__":
    main()
