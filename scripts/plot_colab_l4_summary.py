"""Render publication plots from the real NVIDIA L4 GPU benchmark summary JSON."""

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

    # 1. Method comparison bar chart (real L4 results)
    clean = [r for r in data["clean_test_comparison"] if r["method"] != "siglip_only"]
    methods = [r["method"] for r in clean]
    metric_specs = [
        ("Hazard F1", [r["hazard_f1"] for r in clean]),
        ("1 - ECE (Calib.)", [1.0 - r["ece"] for r in clean]),
        ("Schema Valid", [r["schema_valid"] for r in clean]),
        ("Objects Micro-F1", [r["objects_micro_f1"] for r in clean]),
    ]
    x = np.arange(len(metric_specs))
    width = 0.25
    colors = ["#4C72B0", "#55A868", "#DD8452"]

    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)
    for idx, m in enumerate(methods):
        vals = [spec[1][idx] for spec in metric_specs]
        offset = (idx - (len(methods) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=m, color=colors[idx % len(colors)])
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in metric_specs], fontsize=10.5)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Score (Higher is Better)")
    ax.set_title("Colab L4 GPU — Qwen2.5-VL-3B + SigLIP 2 Method Comparison (Clean Test, N=37)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(plots_dir / "colab_l4_method_comparison.png")
    plt.close(fig)

    # 2. Robustness Flip-Rate Heatmap (real L4 results)
    rob = data["robustness_ablation"]
    r_methods = ["zero_shot", "fusion_calibrated", "lora"]
    r_perts = ["jpeg_q15", "crop_75", "rotate_15", "text_overlay_safe", "low_light_blur"]
    lookup = {(r["method"], r["perturbation"]): r["flip_pct"] for r in rob}
    mat = np.array([[lookup[(m, p)] for p in r_perts] for m in r_methods], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8.5, 4.3), dpi=150)
    im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=25.0, aspect="auto")
    ax.set_xticks(range(len(r_perts)))
    ax.set_xticklabels(r_perts, rotation=18, ha="right", fontsize=10)
    ax.set_yticks(range(len(r_methods)))
    ax.set_yticklabels(r_methods, fontsize=10.5)
    for i in range(len(r_methods)):
        for j in range(len(r_perts)):
            val = mat[i, j]
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color="white" if val > 15.0 else "black", fontweight="bold", fontsize=10.5)
    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("Hazard Decision Flip Rate (%)", fontsize=10)
    ax.set_title("Colab L4 GPU — Robustness Stress Test: Prediction Flip Rate (%)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "colab_l4_robustness_heatmap.png")
    plt.close(fig)

    # 3. LoRA Training & Validation Loss Curve (real L4 results)
    lc = data["lora_training"]["loss_curve"]
    ec = data["lora_training"]["eval_loss_by_epoch"]
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=150)
    ax.plot([p["epoch"] for p in lc], [p["loss"] for p in lc], marker="o", lw=2.2, color="#4C72B0", label="Train Loss")
    ax.plot([p["epoch"] for p in ec], [p["eval_loss"] for p in ec], marker="s", lw=2.4, color="#C44E52", label="Validation Loss")
    for p in ec:
        ax.annotate(f"{p['eval_loss']:.4f}", (p["epoch"], p["eval_loss"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, fontweight="bold", color="#C44E52")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss (Assistant JSON Tokens Only)")
    ax.set_title("Colab L4 GPU — Qwen2.5-VL-3B PEFT LoRA (0.98% Params) Convergence", fontsize=11.5, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "colab_l4_lora_learning_curve.png")
    plt.close(fig)
    print("Generated 3 real Colab L4 plots in outputs/plots/")


if __name__ == "__main__":
    main()
