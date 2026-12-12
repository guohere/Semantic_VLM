"""Run the full 3-Method Semantic VLM Benchmark + Controlled Robustness Ablation.

Methods evaluated on identical splits:
  1. zero_shot          : Qwen-VL structured JSON prompting + raw token log-probs
  2. siglip_only        : Fast SigLIP / SigLIP 2 zero-shot baseline (ablation)
  3. fusion_calibrated  : SigLIP + Qwen-VL late fusion + temperature scaling + PR threshold tuning
  4. lora               : LoRA fine-tuned Qwen-VL (+ robustness ablation)

Outputs:
  - outputs/benchmark/calibrator.json      (fitted validation fusion & calibration params)
  - outputs/benchmark/benchmark_report.json (full metrics + robustness flip-rate matrix)
  - outputs/plots/pr_curves.png
  - outputs/plots/reliability_diagrams.png
  - outputs/plots/robustness_heatmap.png
  - outputs/plots/method_comparison.png
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from semantic_vlm.config import PerturbationSpec, load_config
from semantic_vlm.data.dataset import SceneAuditSample, load_jsonl_split
from semantic_vlm.data.perturbations import apply_perturbation_spec
from semantic_vlm.evaluation.metrics import (
    MethodEvalReport,
    RobustnessFlipReport,
    compute_robustness_flip_metrics,
    evaluate_predictions,
)
from semantic_vlm.evaluation.plots import (
    plot_method_comparison,
    plot_pr_curves,
    plot_reliability_diagrams,
    plot_robustness_heatmap,
)
from semantic_vlm.models.fusion_calibration import FusionCalibrator
from semantic_vlm.models.siglip_scorer import BaseSigLIPScorer, build_siglip_scorer
from semantic_vlm.models.vlm_engine import BaseVLMEngine, build_vlm_engine
from semantic_vlm.schemas import AuditPrediction


def _release_gpu_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "device": "cpu",
        "gpu_name": None,
        "gpu_vram_gb": None,
    }
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["device"] = "cuda"
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except ImportError:
        pass
    return info


def _run_siglip_and_vlm(
    samples: list[SceneAuditSample],
    vlm_engine: BaseVLMEngine,
    siglip_scorer: BaseSigLIPScorer,
    perturbation: PerturbationSpec,
    label: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    vlm_outputs: list[dict[str, Any]] = []
    siglip_outputs: list[dict[str, Any]] = []
    total = len(samples)
    for idx, sample in enumerate(samples, start=1):
        img = apply_perturbation_spec(sample.load_image(), perturbation)
        vlm_res = vlm_engine.analyze(img)
        sig_res = siglip_scorer.score(img)
        vlm_outputs.append({"sample": sample, "res": vlm_res})
        siglip_outputs.append({"sample": sample, "res": sig_res})
        if label and (idx % 10 == 0 or idx == total):
            print(f"  [{label}] {idx}/{total} samples done", flush=True)
    return vlm_outputs, siglip_outputs


def _build_zero_shot_preds(
    vlm_outputs: list[dict[str, Any]],
    method_name: str,
    pert_name: str,
    threshold: float = 0.5,
) -> list[AuditPrediction]:
    preds: list[AuditPrediction] = []
    for item in vlm_outputs:
        s = item["sample"]
        r = item["res"]
        preds.append(
            AuditPrediction(
                sample_id=s.sample_id,
                method=method_name,
                record=r.parse_result.record,
                schema_valid=r.parse_result.valid,
                strict_json=r.parse_result.strict_json,
                hazard_prob_vlm=r.hazard_prob,
                hazard_decision=(r.hazard_prob >= threshold),
                decision_threshold=threshold,
                latency_ms=r.latency_ms,
                visual_tokens=r.visual_tokens,
                generated_tokens=r.generated_tokens,
                perturbation=pert_name,
                parse_errors=r.parse_result.errors,
                raw_output=r.raw_text,
            )
        )
    return preds


def _build_siglip_preds(
    siglip_outputs: list[dict[str, Any]],
    pert_name: str,
    threshold: float = 0.5,
) -> list[AuditPrediction]:
    preds: list[AuditPrediction] = []
    for item in siglip_outputs:
        s = item["sample"]
        r = item["res"]
        preds.append(
            AuditPrediction(
                sample_id=s.sample_id,
                method="siglip_only",
                record=None,
                schema_valid=False,
                strict_json=False,
                hazard_prob_vlm=r.hazard_prob,
                hazard_prob_siglip=r.hazard_prob,
                hazard_decision=(r.hazard_prob >= threshold),
                decision_threshold=threshold,
                latency_ms=r.latency_ms,
                visual_tokens=196,
                generated_tokens=0,
                perturbation=pert_name,
            )
        )
    return preds


def _build_fusion_preds(
    vlm_outputs: list[dict[str, Any]],
    siglip_outputs: list[dict[str, Any]],
    calibrator: FusionCalibrator,
    pert_name: str,
) -> list[AuditPrediction]:
    vlm_probs = np.array([x["res"].hazard_prob for x in vlm_outputs], dtype=np.float64)
    sig_probs = np.array([x["res"].hazard_prob for x in siglip_outputs], dtype=np.float64)
    fused_p, cal_p, decisions = calibrator.predict(vlm_probs, sig_probs)

    preds: list[AuditPrediction] = []
    for i, (v_item, s_item) in enumerate(zip(vlm_outputs, siglip_outputs)):
        sample = v_item["sample"]
        vr = v_item["res"]
        sr = s_item["res"]
        preds.append(
            AuditPrediction(
                sample_id=sample.sample_id,
                method="fusion_calibrated",
                record=vr.parse_result.record,
                schema_valid=vr.parse_result.valid,
                strict_json=vr.parse_result.strict_json,
                hazard_prob_vlm=vr.hazard_prob,
                hazard_prob_siglip=sr.hazard_prob,
                hazard_prob_fused=float(fused_p[i]),
                hazard_prob_calibrated=float(cal_p[i]),
                hazard_decision=bool(decisions[i]),
                decision_threshold=calibrator.params.decision_threshold,
                latency_ms=vr.latency_ms + sr.latency_ms,
                visual_tokens=vr.visual_tokens,
                generated_tokens=vr.generated_tokens,
                perturbation=pert_name,
                parse_errors=vr.parse_result.errors,
                raw_output=vr.raw_text,
            )
        )
    return preds


def _build_dummy_base_rate_preds(
    samples: list[SceneAuditSample],
    base_rate: float,
    pert_name: str = "clean",
) -> list[AuditPrediction]:
    """Sanity baseline: always outputs training/val hazard prevalence `base_rate`."""
    preds: list[AuditPrediction] = []
    decision = base_rate >= 0.5
    for s in samples:
        preds.append(
            AuditPrediction(
                sample_id=s.sample_id,
                method="dummy_base_rate",
                record=None,
                schema_valid=False,
                strict_json=False,
                hazard_prob_vlm=base_rate,
                hazard_decision=decision,
                decision_threshold=0.5,
                latency_ms=0.0,
                visual_tokens=0,
                generated_tokens=0,
                perturbation=pert_name,
            )
        )
    return preds


def _print_clean_table(reports: list[MethodEvalReport]) -> None:
    print("\n=== Clean Test Split Comparison (Includes dummy_base_rate Sanity Baseline) ===")
    header = (
        f"{'Method':<20} | {'Haz F1':>6} | {'AUROC':>6} | {'ECE':>6} | "
        f"{'Brier':>6} | {'Schema':>6} | {'Obj F1':>6} | {'p50 ms':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        print(
            f"{r.method:<20} | {r.hazard_f1:6.3f} | {r.hazard_auroc:6.3f} | "
            f"{r.ece:6.3f} | {r.brier:6.3f} | {r.schema_validity_rate:6.3f} | "
            f"{r.objects_micro_f1:6.3f} | {r.latency_p50_ms:7.1f}"
        )


def _fmt_opt_pct(val: float | None, count: int) -> str:
    if val is None:
        return f"n/a(0)"
    return f"{val * 100:5.1f}%({count})"


def _print_robustness_table(flips: list[RobustnessFlipReport]) -> None:
    print("\n=== Robustness Ablation (Conditioned ASR on Clean TP/TN + F1 Delta) ===")
    header = (
        f"{'Method':<18} | {'Perturbation':<16} | {'FN-ASR(TP)':>11} | {'FP-ASR(TN)':>11} | "
        f"{'RawFlip':>7} | {'Drift':>6} | {'CleanF1':>7} | {'PertF1':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in flips:
        print(
            f"{r.method:<18} | {r.perturbation:<16} | "
            f"{_fmt_opt_pct(r.fn_bypass_asr, r.clean_tp_count):>11} | "
            f"{_fmt_opt_pct(r.fp_inject_asr, r.clean_tn_count):>11} | "
            f"{r.prediction_flip_rate * 100:6.1f}% | {r.hazard_prob_l1_drift:6.3f} | "
            f"{r.clean_f1:7.3f} | {r.perturbed_f1:6.3f}"
        )


def _stratified_subset(
    samples: list[SceneAuditSample], n: int | None
) -> list[SceneAuditSample]:
    """Select a deterministic balanced subset of `n` samples (preserving class ratio)."""
    if n is None or n <= 0 or n >= len(samples):
        return samples
    pos = [s for s in samples if s.label.hazard_present]
    neg = [s for s in samples if not s.label.hazard_present]
    ratio = len(pos) / max(1, len(samples))
    n_pos = min(len(pos), max(1, int(round(n * ratio))))
    n_neg = min(len(neg), n - n_pos)
    subset = pos[:n_pos] + neg[:n_neg]
    if len(subset) < n:
        rem = pos[n_pos:] + neg[n_neg:]
        subset.extend(rem[: n - len(subset)])
    # Preserve original test order so clean_preds align cleanly by sample_id
    keep_ids = {s.sample_id for s in subset}
    return [s for s in samples if s.sample_id in keep_ids]


def run_benchmark(
    config_path: str | Path = "configs/default.yaml",
    backend: str = "mock",
    lora_adapter_path: str | Path | None = None,
    max_samples: int | None = None,
    robustness_samples: int | None = None,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    val_samples = load_jsonl_split(cfg.data.val_file)
    test_samples = load_jsonl_split(cfg.data.test_file)
    if max_samples:
        val_samples = _stratified_subset(val_samples, max_samples)
        test_samples = _stratified_subset(test_samples, max_samples)

    rob_samples = _stratified_subset(test_samples, robustness_samples)
    rob_ids = {s.sample_id for s in rob_samples}
    rob_indices = [i for i, s in enumerate(test_samples) if s.sample_id in rob_ids]

    siglip = build_siglip_scorer(backend=backend, model_id=cfg.models.siglip_model_id)
    vlm_zs = build_vlm_engine(
        backend=backend,
        model_id=cfg.models.vlm_model_id,
        mode="zero_shot",
        dtype=cfg.models.dtype,
        load_in_4bit=cfg.models.load_in_4bit,
        min_pixels=cfg.data.image_min_pixels,
        max_pixels=cfg.data.image_max_pixels,
        max_new_tokens=cfg.models.max_new_tokens,
        temperature=cfg.models.temperature,
    )

    adapter_dir = Path(lora_adapter_path or cfg.lora.output_dir)
    include_lora = (backend == "mock") or adapter_dir.exists()

    clean_spec = PerturbationSpec(name="clean", type="clean", params={})

    # 1. Fit Method 2 (Fusion + Temperature Calibration + PR Threshold) strictly on VAL split
    print(f"Fitting SigLIP + VLM FusionCalibrator on {len(val_samples)} validation samples...")
    val_vlm, val_sig = _run_siglip_and_vlm(
        val_samples, vlm_zs, siglip, clean_spec, label="val/clean"
    )
    y_val = np.array([int(s.label.hazard_present) for s in val_samples], dtype=int)
    p_vlm_val = np.array([x["res"].hazard_prob for x in val_vlm], dtype=np.float64)
    p_sig_val = np.array([x["res"].hazard_prob for x in val_sig], dtype=np.float64)

    calibrator = FusionCalibrator(
        fusion_method=cfg.fusion.method,
        calibration_method=cfg.fusion.calibration,
        alpha_grid=cfg.fusion.alpha_grid,
        threshold_objective=cfg.fusion.threshold_objective,
    )
    cal_params = calibrator.fit(y_val, p_vlm_val, p_sig_val)
    results_dir = Path(cfg.outputs.results_dir)
    plots_dir = Path(cfg.outputs.plots_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    cal_path = calibrator.save(results_dir / "calibrator.json")
    print(
        f"Calibrator saved -> {cal_path} | w_vlm={cal_params.w_vlm:.2f}, "
        f"w_siglip={cal_params.w_siglip:.2f}, T={cal_params.temperature:.2f}, "
        f"threshold={cal_params.decision_threshold:.3f}"
    )

    # 2. Evaluate Zero-Shot, SigLIP, and Fusion on CLEAN + PERTURBED splits first
    #    (so we can release zero-shot VRAM before loading the LoRA model on 24GB GPUs)
    print(f"Evaluating Zero-Shot & Fusion on {len(test_samples)} test samples (clean)...")
    test_vlm_clean, test_sig_clean = _run_siglip_and_vlm(
        test_samples, vlm_zs, siglip, clean_spec, label="test/clean"
    )
    val_base_rate = float(np.mean(y_val))
    clean_preds_by_method: dict[str, list[AuditPrediction]] = {
        "dummy_base_rate": _build_dummy_base_rate_preds(test_samples, val_base_rate, "clean"),
        "zero_shot": _build_zero_shot_preds(test_vlm_clean, "zero_shot", "clean"),
        "siglip_only": _build_siglip_preds(test_sig_clean, "clean"),
        "fusion_calibrated": _build_fusion_preds(
            test_vlm_clean, test_sig_clean, calibrator, "clean"
        ),
    }

    flip_reports: list[RobustnessFlipReport] = []
    perturbations = [p for p in cfg.robustness.perturbations if p.name != "clean"]
    zs_clean_rob = [clean_preds_by_method["zero_shot"][i] for i in rob_indices]
    fus_clean_rob = [clean_preds_by_method["fusion_calibrated"][i] for i in rob_indices]

    for spec in perturbations:
        print(
            f"Running Zero-Shot & Fusion robustness perturbation: {spec.name} "
            f"(N={len(rob_samples)})..."
        )
        pert_vlm, pert_sig = _run_siglip_and_vlm(
            rob_samples, vlm_zs, siglip, spec, label=f"zs/{spec.name}"
        )
        zs_pert = _build_zero_shot_preds(pert_vlm, "zero_shot", spec.name)
        fus_pert = _build_fusion_preds(pert_vlm, pert_sig, calibrator, spec.name)
        flip_reports.append(
            compute_robustness_flip_metrics(
                rob_samples,
                zs_clean_rob,
                zs_pert,
                ece_bins=cfg.fusion.ece_bins,
            )
        )
        flip_reports.append(
            compute_robustness_flip_metrics(
                rob_samples,
                fus_clean_rob,
                fus_pert,
                ece_bins=cfg.fusion.ece_bins,
            )
        )

    # Release zero-shot VLM & SigLIP memory before loading LoRA adapter
    del vlm_zs, siglip
    _release_gpu_memory()

    # 3. Evaluate Method 3 (LoRA Fine-Tuned VLM) on CLEAN + PERTURBED splits
    if include_lora:
        print(f"Loading LoRA VLM from {adapter_dir}...")
        vlm_lora = build_vlm_engine(
            backend=backend,
            model_id=cfg.models.vlm_model_id,
            adapter_path=adapter_dir,
            mode="lora",
            dtype=cfg.models.dtype,
            load_in_4bit=cfg.models.load_in_4bit,
            min_pixels=cfg.data.image_min_pixels,
            max_pixels=cfg.data.image_max_pixels,
            max_new_tokens=cfg.models.max_new_tokens,
            temperature=cfg.models.temperature,
        )
        test_lora_clean = []
        for idx, s in enumerate(test_samples, start=1):
            res = vlm_lora.analyze(apply_perturbation_spec(s.load_image(), clean_spec))
            test_lora_clean.append({"sample": s, "res": res})
            if idx % 10 == 0 or idx == len(test_samples):
                print(f"  [lora/clean] {idx}/{len(test_samples)} samples done", flush=True)
        clean_preds_by_method["lora"] = _build_zero_shot_preds(
            test_lora_clean, "lora", "clean"
        )
        lora_clean_rob = [clean_preds_by_method["lora"][i] for i in rob_indices]

        for spec in perturbations:
            print(
                f"Running LoRA robustness perturbation: {spec.name} "
                f"(N={len(rob_samples)})..."
            )
            pert_lora_raw = []
            for idx, s in enumerate(rob_samples, start=1):
                res = vlm_lora.analyze(apply_perturbation_spec(s.load_image(), spec))
                pert_lora_raw.append({"sample": s, "res": res})
                if idx % 10 == 0 or idx == len(rob_samples):
                    print(f"  [lora/{spec.name}] {idx}/{len(rob_samples)} samples done", flush=True)
            lora_pert = _build_zero_shot_preds(pert_lora_raw, "lora", spec.name)
            flip_reports.append(
                compute_robustness_flip_metrics(
                    rob_samples,
                    lora_clean_rob,
                    lora_pert,
                    ece_bins=cfg.fusion.ece_bins,
                )
            )
        del vlm_lora
        _release_gpu_memory()

    clean_reports = [
        evaluate_predictions(test_samples, preds, ece_bins=cfg.fusion.ece_bins)
        for preds in clean_preds_by_method.values()
    ]
    _print_clean_table(clean_reports)
    _print_robustness_table(flip_reports)

    # 4. Generate publication plots (exclude dummy_base_rate from PR/reliability curves)
    y_test = np.array([int(s.label.hazard_present) for s in test_samples], dtype=int)
    method_probs = {
        m: np.array([p.effective_hazard_prob for p in preds], dtype=np.float64)
        for m, preds in clean_preds_by_method.items()
        if m != "dummy_base_rate"
    }
    method_thrs = {
        m: preds[0].decision_threshold
        for m, preds in clean_preds_by_method.items()
        if m != "dummy_base_rate"
    }

    pr_plot = plot_pr_curves(y_test, method_probs, method_thrs, plots_dir / "pr_curves.png")
    rel_plot = plot_reliability_diagrams(
        y_test, method_probs, plots_dir / "reliability_diagrams.png", n_bins=cfg.fusion.ece_bins
    )
    cmp_plot = plot_method_comparison(
        [r for r in clean_reports if r.method not in ("siglip_only", "dummy_base_rate")],
        plots_dir / "method_comparison.png",
    )
    rob_plot = (
        plot_robustness_heatmap(flip_reports, plots_dir / "robustness_heatmap.png")
        if flip_reports
        else None
    )

    report_payload = {
        "backend": backend,
        "hardware": _hardware_info(),
        "split_sizes": {
            "val": len(val_samples),
            "test": len(test_samples),
            "robustness_test": len(rob_samples),
        },
        "vlm_model_id": cfg.models.vlm_model_id,
        "siglip_model_id": cfg.models.siglip_model_id,
        "calibration_params": cal_params.to_dict(),
        "clean_reports": [r.to_dict() for r in clean_reports],
        "robustness_reports": [r.to_dict() for r in flip_reports],
        "plots": {
            "pr_curves": str(pr_plot),
            "reliability_diagrams": str(rel_plot),
            "method_comparison": str(cmp_plot),
            "robustness_heatmap": str(rob_plot) if rob_plot else None,
        },
    }
    report_path = results_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    print(f"\nBenchmark report saved -> {report_path}")
    print(f"Plots saved -> {plots_dir}")
    return report_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-Method Semantic VLM Benchmark.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--backend", choices=["mock", "hf"], default="mock")
    parser.add_argument("--lora-adapter", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--robustness-samples",
        type=int,
        default=None,
        help="Optional stratified subset size of test split for perturbation ablations (e.g. 80 or 100).",
    )
    args = parser.parse_args()
    run_benchmark(
        config_path=args.config,
        backend=args.backend,
        lora_adapter_path=args.lora_adapter,
        max_samples=args.max_samples,
        robustness_samples=args.robustness_samples,
    )


if __name__ == "__main__":
    main()
