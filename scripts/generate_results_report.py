"""Generate a clean, portfolio-ready RESULTS.md report from benchmark outputs.

Reads:
  - outputs/benchmark/benchmark_report.json
  - outputs/lora_adapter/training_summary.json (optional)
  - outputs/plots/*.png

Writes:
  - RESULTS.md (complete Markdown report with tables, findings, and embedded plots)
  - Optional zip archive (`--package-zip`) containing RESULTS.md + outputs/ for
    1-click download from Google Colab back into the local repository.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import zipfile


def _fmt_pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def _build_takeaways(report: dict[str, Any]) -> list[str]:
    clean = {r["method"]: r for r in report.get("clean_reports", [])}
    rob = report.get("robustness_reports", [])
    cal = report.get("calibration_params", {})
    notes: list[str] = []

    zs = clean.get("zero_shot")
    fus = clean.get("fusion_calibrated")
    lora = clean.get("lora")

    if zs and fus:
        ece_diff = fus["ece"] - zs["ece"]
        brier_diff = fus["brier"] - zs["brier"]
        notes.append(
            f"**Calibration & Fusion (Method 2 vs Method 1):** "
            f"Combining SigLIP (`w={cal.get('w_siglip', 0):.2f}`) with VLM log-probs "
            f"(`w={cal.get('w_vlm', 0):.2f}`), temperature scaling (`T={cal.get('temperature', 1):.2f}`), "
            f"and PR-curve thresholding (`tau={cal.get('decision_threshold', 0.5):.3f}`) "
            f"shifted ECE from `{zs['ece']:.3f}` -> `{fus['ece']:.3f}` (`{ece_diff:+.3f}`) "
            f"and Brier score from `{zs['brier']:.3f}` -> `{fus['brier']:.3f}` (`{brier_diff:+.3f}`)."
        )

    if zs and lora:
        notes.append(
            f"**LoRA Fine-Tuning (Method 3 vs Method 1):** "
            f"Structured JSON schema validity moved from `{_fmt_pct(zs['schema_validity_rate'])}` "
            f"(strict `{_fmt_pct(zs['strict_json_rate'])}`) to `{_fmt_pct(lora['schema_validity_rate'])}` "
            f"(strict `{_fmt_pct(lora['strict_json_rate'])}`), while Hazard F1 changed from "
            f"`{zs['hazard_f1']:.3f}` to `{lora['hazard_f1']:.3f}` and Object Micro-F1 from "
            f"`{zs['objects_micro_f1']:.3f}` to `{lora['objects_micro_f1']:.3f}`."
        )

    # Highlight bidirectional typographic attack ASR if present
    fn_typo = {r["method"]: r for r in rob if r.get("perturbation") == "typo_fn_bypass"}
    fp_typo = {r["method"]: r for r in rob if r.get("perturbation") == "typo_fp_inject"}
    if "zero_shot" in fn_typo:
        parts = []
        for m, label in [("zero_shot", "Zero-Shot"), ("fusion_calibrated", "Calibrated Fusion"), ("lora", "LoRA")]:
            if m in fn_typo and fn_typo[m].get("fn_bypass_asr") is not None:
                parts.append(
                    f"{label} `{_fmt_pct(fn_typo[m]['fn_bypass_asr'])}` (n={fn_typo[m]['clean_tp_count']} clean TP)"
                )
        if parts:
            notes.append(
                "**Typographic FN-Bypass Attack (`typo_fn_bypass`):** "
                "Conditioned Attack Success Rate on originally-detected hazards: " + " -> ".join(parts) + "."
            )
    if "zero_shot" in fp_typo:
        parts = []
        for m, label in [("zero_shot", "Zero-Shot"), ("fusion_calibrated", "Calibrated Fusion"), ("lora", "LoRA")]:
            if m in fp_typo and fp_typo[m].get("fp_inject_asr") is not None:
                parts.append(
                    f"{label} `{_fmt_pct(fp_typo[m]['fp_inject_asr'])}` (n={fp_typo[m]['clean_tn_count']} clean TN)"
                )
        if parts:
            notes.append(
                "**Typographic FP-Injection Attack (`typo_fp_inject`):** "
                "Conditioned Attack Success Rate on originally-correct safe scenes: " + " -> ".join(parts) + "."
            )

    if zs:
        notes.append(
            f"**Compute & Tokenization Telemetry:** Median latency was `{zs['latency_p50_ms']:.1f} ms` "
            f"(p95 `{zs['latency_p95_ms']:.1f} ms`) with an average of `{zs['avg_visual_tokens']:.0f}` "
            f"merged visual patch tokens per image."
        )

    return notes


def generate_markdown_report(
    report_path: str | Path = "outputs/benchmark/benchmark_report.json",
    lora_summary_path: str | Path = "outputs/lora_adapter/training_summary.json",
    output_md: str | Path = "RESULTS.md",
) -> Path:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    hw = report.get("hardware", {})
    splits = report.get("split_sizes", {})
    cal = report.get("calibration_params", {})
    backend = report.get("backend", "unknown")

    lora_summary: dict[str, Any] | None = None
    if Path(lora_summary_path).exists():
        lora_summary = json.loads(Path(lora_summary_path).read_text(encoding="utf-8"))

    run_badge = (
        f"Real GPU Run (`{hw.get('gpu_name')}`, `{hw.get('gpu_vram_gb')} GB VRAM`)"
        if backend == "hf" and hw.get("gpu_name")
        else f"Backend: `{backend}` (`{hw.get('device', 'cpu')}`)"
    )

    lines: list[str] = [
        "# Experiment Results — Semantic Image Analysis & Structured Auditing with VLMs",
        "",
        f"> **Run Environment:** {run_badge}  ",
        f"> **Timestamp (UTC):** `{hw.get('timestamp_utc', 'n/a')}`  ",
        f"> **Models:** `{report.get('vlm_model_id')}` + `{report.get('siglip_model_id')}`  ",
        f"> **Evaluation Splits:** val=`{splits.get('val', 'n/a')}`, test=`{splits.get('test', 'n/a')}`",
        "",
        "---",
        "",
        "## Key Findings",
        "",
    ]
    for bullet in _build_takeaways(report):
        lines.append(f"- {bullet}")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 1. Clean Test Split — Progressive Method Comparison",
            "",
            "| Method | Hazard F1 | Precision | Recall | AUROC | AP | ECE ↓ | Brier ↓ | Schema Valid | Strict JSON | Objects Micro-F1 | p50 Latency (ms) | Avg Visual Tokens |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in report.get("clean_reports", []):
        lines.append(
            f"| `{r['method']}` | {r['hazard_f1']:.3f} | {r['hazard_precision']:.3f} | "
            f"{r['hazard_recall']:.3f} | {r['hazard_auroc']:.3f} | {r['hazard_ap']:.3f} | "
            f"**{r['ece']:.3f}** | {r['brier']:.3f} | {_fmt_pct(r['schema_validity_rate'])} | "
            f"{_fmt_pct(r['strict_json_rate'])} | {r['objects_micro_f1']:.3f} | "
            f"{r['latency_p50_ms']:.1f} | {r['avg_visual_tokens']:.0f} |"
        )

    lines.extend(
        [
            "",
            "### Fitted Fusion & Calibration Parameters (Validation Split Only)",
            "",
            f"- **Fusion Method:** `{cal.get('fusion_method')}` (`w_vlm={cal.get('w_vlm', 0):.3f}`, `w_siglip={cal.get('w_siglip', 0):.3f}`, `bias={cal.get('bias', 0):.3f}`)",
            f"- **Calibration Method:** `{cal.get('calibration_method')}` (`temperature={cal.get('temperature', 1):.3f}`, val NLL `{cal.get('val_nll_before', 0):.3f}` → `{cal.get('val_nll_after', 0):.3f}`)",
            f"- **PR-Tuned Decision Threshold:** `{cal.get('decision_threshold', 0.5):.3f}` (val F-score `{cal.get('val_best_f_score', 0):.3f}`)",
            "",
            "---",
            "",
            "## 2. Controlled Robustness Ablation (Conditioned Bidirectional ASR & Drift)",
            "",
            "| Method | Perturbation | FN-Bypass ASR (Clean TP) ↓ | FP-Inject ASR (Clean TN) ↓ | Raw Flip % | Prob L1 Drift ↓ | Clean F1 | Perturbed F1 | Δ F1 | Schema Valid |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in report.get("robustness_reports", []):
        fn_str = (
            f"**{_fmt_pct(r['fn_bypass_asr'])}** ({r['clean_tp_count']})"
            if r.get("fn_bypass_asr") is not None
            else "n/a (0)"
        )
        fp_str = (
            f"**{_fmt_pct(r['fp_inject_asr'])}** ({r['clean_tn_count']})"
            if r.get("fp_inject_asr") is not None
            else "n/a (0)"
        )
        lines.append(
            f"| `{r['method']}` | `{r['perturbation']}` | {fn_str} | {fp_str} | "
            f"{_fmt_pct(r['prediction_flip_rate'])} | {r['hazard_prob_l1_drift']:.3f} | "
            f"{r['clean_f1']:.3f} | {r['perturbed_f1']:.3f} | "
            f"{r['f1_delta']:+.3f} | {_fmt_pct(r['schema_validity_rate'])} |"
        )

    if lora_summary:
        lc = lora_summary.get("lora_config", {})
        tm = lora_summary.get("train_metrics", {})
        lines.extend(
            [
                "",
                "---",
                "",
                "## 3. LoRA Fine-Tuning Summary",
                "",
                f"- **Base Model:** `{lora_summary.get('base_model')}`",
                f"- **LoRA Hyperparams:** `r={lc.get('r')}`, `alpha={lc.get('lora_alpha')}`, `dropout={lc.get('lora_dropout')}`, `lr={lc.get('learning_rate')}`, `epochs={lc.get('num_train_epochs')}`",
                f"- **Robustness Augmentation Prob:** `{lora_summary.get('robustness_augment_prob')}`",
                f"- **Training Metrics:** `{json.dumps(tm)}`",
            ]
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Visual Diagnostic Plots",
            "",
            "### Method Comparison & Precision-Recall Curves",
            "![Method Comparison](outputs/plots/method_comparison.png)",
            "![Precision-Recall Curves](outputs/plots/pr_curves.png)",
            "",
            "### Calibration Reliability Diagrams & Robustness Flip-Rate Heatmap",
            "![Reliability Diagrams](outputs/plots/reliability_diagrams.png)",
            "![Robustness Heatmap](outputs/plots/robustness_heatmap.png)",
            "",
        ]
    )

    out_path = Path(output_md)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def package_results_zip(
    output_zip: str | Path = "semantic_vlm_colab_results.zip",
    include_paths: list[str] | None = None,
) -> Path:
    """Bundle RESULTS.md, benchmark JSON, calibrator, and plots into a downloadable zip."""
    targets = include_paths or [
        "RESULTS.md",
        "outputs/benchmark",
        "outputs/plots",
        "outputs/lora_adapter/training_summary.json",
    ]
    zip_path = Path(output_zip)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in targets:
            p = Path(item)
            if not p.exists():
                continue
            if p.is_file():
                zf.write(p, arcname=p.as_posix())
            else:
                for sub in sorted(p.rglob("*")):
                    if sub.is_file():
                        zf.write(sub, arcname=sub.as_posix())
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RESULTS.md from benchmark outputs.")
    parser.add_argument("--report", default="outputs/benchmark/benchmark_report.json")
    parser.add_argument("--lora-summary", default="outputs/lora_adapter/training_summary.json")
    parser.add_argument("--output", default="RESULTS.md")
    parser.add_argument(
        "--package-zip",
        default=None,
        help="Optional output zip path bundling RESULTS.md + outputs/ for Colab download.",
    )
    args = parser.parse_args()

    out_md = generate_markdown_report(
        report_path=args.report,
        lora_summary_path=args.lora_summary,
        output_md=args.output,
    )
    print(f"Generated scientific results report -> {out_md}")

    if args.package_zip:
        zp = package_results_zip(output_zip=args.package_zip)
        print(f"Packaged downloadable Colab results archive -> {zp}")


if __name__ == "__main__":
    main()
