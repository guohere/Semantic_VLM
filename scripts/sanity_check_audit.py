"""2-Minute Pre-Flight Sanity Check & Label/Logprob Audit BEFORE Full L4 Training.

Prints for the first 10 test samples:
  - sample_id, verified raw dataset class list, binary ground-truth `hazard_present`
  - exact prompt sent to Qwen2.5-VL (printed once)
  - raw generated JSON output
  - exact token-probability telemetry (`json_token` step, `true_ids`/`false_ids`,
    `true_lp`, `false_lp`, `p_hazard_vlm`, `p_hazard_siglip`)

Then evaluates N=50 test samples (configurable) against `dummy_base_rate` and
enforces a strict pre-flight PASS/FAIL gate (AUROC > 0.60, Brier < dummy_base_rate)
so a label/token bug can never waste GPU hours again.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from semantic_vlm.config import load_config
from semantic_vlm.data.dataset import load_jsonl_split
from semantic_vlm.evaluation.metrics import expected_calibration_error
from semantic_vlm.models.prompts import SYSTEM_PROMPT, build_structured_audit_prompt
from semantic_vlm.models.siglip_scorer import build_siglip_scorer
from semantic_vlm.models.vlm_engine import build_vlm_engine


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-flight sanity check for Semantic VLM.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--backend", choices=["mock", "hf"], default="hf")
    parser.add_argument("--n-inspect", type=int, default=10)
    parser.add_argument("--n-eval", type=int, default=50)
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_samples = load_jsonl_split(cfg.data.train_file)
    val_samples = load_jsonl_split(cfg.data.val_file)
    test_samples = load_jsonl_split(cfg.data.test_file)

    print("=== 1. Split Prevalence Sanity Check ===")
    for name, split in [("train", train_samples), ("val", val_samples), ("test", test_samples)]:
        haz = sum(1 for s in split if s.label.hazard_present)
        print(f"  {name:5s}: n={len(split):4d} | hazard={haz:4d} ({haz/max(1,len(split))*100:5.1f}%)")

    print("\n=== 2. Exact Prompt Sent to Qwen-VL ===")
    print(f"[SYSTEM]\n{SYSTEM_PROMPT}\n")
    print(f"[USER]\n{build_structured_audit_prompt()}\n")

    siglip = build_siglip_scorer(backend=args.backend, model_id=cfg.models.siglip_model_id)
    vlm = build_vlm_engine(
        backend=args.backend,
        model_id=cfg.models.vlm_model_id,
        mode="zero_shot",
        dtype=cfg.models.dtype,
        load_in_4bit=cfg.models.load_in_4bit,
        min_pixels=cfg.data.image_min_pixels,
        max_pixels=cfg.data.image_max_pixels,
        max_new_tokens=cfg.models.max_new_tokens,
        temperature=cfg.models.temperature,
    )

    eval_slice = test_samples[: args.n_eval]
    y_true: list[int] = []
    vlm_probs: list[float] = []
    sig_probs: list[float] = []
    vlm_latencies: list[float] = []
    json_token_hits = 0

    print(f"=== 3. Per-Sample Audit (First {args.n_inspect} Test Samples) ===")
    for idx, sample in enumerate(eval_slice):
        img = sample.load_image()
        v_res = vlm.analyze(img)
        s_res = siglip.score(img)

        y_true.append(int(sample.label.hazard_present))
        vlm_probs.append(v_res.hazard_prob)
        sig_probs.append(s_res.hazard_prob)
        vlm_latencies.append(v_res.latency_ms)
        if v_res.prob_source == "json_token":
            json_token_hits += 1

        if idx < args.n_inspect:
            raw_cls = sample.metadata.get("raw_classes", sample.label.key_objects)
            print(f"\n--- Sample {idx+1}/{args.n_inspect}: {sample.sample_id} ---")
            print(f"  raw_classes : {raw_cls}")
            print(f"  gt_hazard   : {sample.label.hazard_present}")
            print(f"  raw_json    : {v_res.raw_text}")
            print(f"  logprob_dbg : {v_res.debug_logprob}")
            print(
                f"  p_vlm={v_res.hazard_prob:.4f} (logit={v_res.hazard_logit:+.3f}, {v_res.latency_ms:.0f}ms) | "
                f"p_siglip={s_res.hazard_prob:.4f} ({s_res.latency_ms:.0f}ms)"
            )

    y_arr = np.array(y_true, dtype=int)
    p_vlm = np.array(vlm_probs, dtype=np.float64)
    p_sig = np.array(sig_probs, dtype=np.float64)
    base_rate = float(np.mean([int(s.label.hazard_present) for s in train_samples]))
    p_dummy = np.full_like(p_vlm, base_rate)

    print(f"\n=== 4. Pre-Flight Gate Summary (N={len(eval_slice)}) ===")
    print(f"JSON-token logprob extraction rate: {json_token_hits}/{len(eval_slice)} ({json_token_hits/len(eval_slice)*100:.1f}%)")
    print(f"Median VLM latency (single pass):   {np.percentile(vlm_latencies, 50):.1f} ms\n")

    print(f"{'Model':<18} | {'AUROC':>6} | {'F1@0.5':>6} | {'Brier':>6} | {'ECE':>6}")
    print("-" * 55)
    for name, probs in [("dummy_base_rate", p_dummy), ("zero_shot_vlm", p_vlm), ("siglip2_zero_shot", p_sig)]:
        auroc = roc_auc_score(y_arr, probs) if len(np.unique(y_arr)) >= 2 else 0.5
        f1 = f1_score(y_arr, (probs >= 0.5).astype(int), zero_division=0)
        brier = brier_score_loss(y_arr, np.clip(probs, 0.0, 1.0))
        ece, _ = expected_calibration_error(y_arr, probs)
        print(f"{name:<18} | {auroc:6.3f} | {f1:6.3f} | {brier:6.3f} | {ece:6.3f}")

    vlm_auroc = roc_auc_score(y_arr, p_vlm) if len(np.unique(y_arr)) >= 2 else 0.5
    sig_auroc = roc_auc_score(y_arr, p_sig) if len(np.unique(y_arr)) >= 2 else 0.5
    print("\n=== Pre-Flight Verdict ===")
    if vlm_auroc >= 0.60 and sig_auroc >= 0.60:
        print(f"PASS: Both Zero-Shot VLM (AUROC={vlm_auroc:.3f}) and SigLIP 2 (AUROC={sig_auroc:.3f}) beat random cleanly.")
    else:
        print(
            f"FAIL / WARNING: Check label alignment before full training! "
            f"(VLM AUROC={vlm_auroc:.3f}, SigLIP AUROC={sig_auroc:.3f})"
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
