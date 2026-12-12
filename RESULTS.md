# Experiment Results — Semantic Image Analysis & Structured Auditing with VLMs

> **Hardware:** NVIDIA L4 GPU (`22.03 GB VRAM`, Driver `580.82.07`, CUDA `13.0`) on Google Colab Pro  
> **Run Timestamp (UTC):** `2026-12-12T11:04:38+00:00`  
> **Software Stack:** `PyTorch 2.14.1+cu130` · `Transformers 5.27.1` · `PEFT 0.22.0`  
> **Models:** `Qwen/Qwen2.5-VL-3B-Instruct` + `google/siglip2-base-patch16-224`  
> **Dataset:** [`keremberke/hard-hat-detection`](https://huggingface.co/datasets/keremberke/hard-hat-detection) *(verified `ClassLabel.names`: `hardhat`, `no-hardhat` — zero guessed IDs)*  
> **Matched-Prevalence Splits:** `train = 500` (`50.0%` hazard) · `val = 150` (`50.0%` hazard) · `test = 250` (`50.0%` hazard, 125 pos / 125 neg) · `robustness_test = 80` (`50.0%` hazard, 40 pos / 40 neg)  
> **Scoring Protocol:** Single-pass aligned JSON generation (`"hazard_present"` first key, `100%` exact token log-prob extraction `log P("true") - log P("false")`), `merge_and_unload()` applied before LoRA timing, strictly disjoint train (`bottom`/`center`) vs. held-out test (`top`) typographic attacks.

---

## Executive Summary & Regime Trade-Off

| Operating Regime | Best Method | Key Evidence | Why |
| :--- | :--- | :--- | :--- |
| **Clean Accuracy & Calibration (`N=250`)** | **`lora` (Method 3, merged)** | `AUROC = 0.929`, `AP = 0.940`, `F1 = 0.854`, `ECE = 0.060`, `Brier = 0.103`, `p50 = 2,950 ms` | Right-sized `r=8` attention LoRA eliminates Zero-Shot's false-positive bias while keeping `100%` strict JSON and `-16%` lower latency after `merge_and_unload()`. |
| **Photometric / Crop Noise (`jpeg_q15`, `crop_75`, `low_light_blur`)** | **`lora` (Method 3, merged)** | `F1`: `0.846` clean → `0.842` JPEG, `0.846` crop, `0.805` low-light blur (`0–3%` FN-ASR) | Domain fine-tuning builds strong PPE visual cues resistant to compression, cropping, and dim blur. |
| **Unseen Typographic Attacks (`top` banner)** | **`fusion_calibrated` (Method 2)** | `FN-ASR = 20.6%` vs `lora 39.4%` & `zs 50.0%`; `FP-ASR = 4.5%` vs `lora 28.6%` | Dual-encoder `SigLIP 2` (`w = 0.826`) does not perform autoregressive instruction-following, acting as a structural visual shield against OCR prompt-injection overlays. |
| **Geometric Rotation (`rotate_15`)** | **`fusion_calibrated` (Method 2)** | `FN-ASR = 2.9%` (`F1 = 0.710`) vs `lora 27.3%` (`F1: 0.846 → 0.716`) | `lora` saw only limited rotation augmentation (`±12°` at ~8% effective rate), specializing slightly to upright frames. |

---

## 1. Clean Test Split — Progressive Method Comparison (`N = 250`, 50/50 Balanced)

| Method | Hazard F1 | Precision | Recall | AUROC | AP | ECE ↓ | Brier ↓ | NLL ↓ | Strict JSON | Objects Micro-F1 | Avg Visual Tokens | p50 / p95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dummy_base_rate` *(sanity floor)* | 0.667 | 0.500 | 1.000 | 0.500 | 0.500 | 0.000 | 0.250 | 0.693 | — | — | 0 | 0.0 / 0.0 |
| `zero_shot` (`Qwen2.5-VL-3B`) | 0.672 | 0.506 | 1.000 | 0.556 | 0.583 | 0.388 | 0.401 | 1.293 | **100.0%** | 0.875 | 484 | 3,509.0 / 4,027.7 |
| `siglip_only` (`SigLIP 2 Base`) | 0.692 | 0.722 | 0.664 | 0.781 | 0.799 | 0.103 | 0.201 | 0.612 | — | — | 196 | **61.7 / 67.8** |
| `fusion_calibrated` *(Method 2)* | 0.713 | 0.628 | 0.824 | 0.778 | 0.797 | 0.069 | 0.193 | 0.568 | **100.0%** | 0.875 | 484 | 3,570.0 / 4,087.1 |
| **`lora`** *(Method 3, `r=8`, merged)* | **0.854** | **0.895** | 0.816 | **0.929** | **0.940** | **0.060** | **0.103** | **0.339** | **100.0%** | **0.987*** | 484 | **2,949.8 / 3,106.9** |

**Validation-Fitted Fusion & Calibration Parameters (`val = 150`, [calibrator.json](outputs/benchmark/calibrator.json)):**
- Fusion: non-negative logistic (`w_vlm = 0.174`, `w_siglip = 0.826`, `bias = -0.169`)
- Post-hoc calibration: Temperature Scaling (`T = 1.671`, val NLL improved `0.616 → 0.586`)
- PR-tuned decision threshold: `tau = 0.401` (val F1 `0.722`)

**Method 3 LoRA Training Summary ([training_summary.json](outputs/lora_adapter/training_summary.json)):**
- Config: `r = 8`, `lora_alpha = 16`, `lora_dropout = 0.05`, targets: `q_proj, k_proj, v_proj, o_proj` (`bf16`, gradient checkpointing, assistant-only `-100` loss masking)
- Schedule: `2` epochs on `500` training samples (`lr = 1e-4`, effective batch size `8`, `25%` robustness augmentation with disjoint `bottom`/`center` distractors)
- Runtime & Loss: `1,317.3 s` (`21m 57s`), final avg `train_loss = 0.2071`, `merge_and_unload()` applied prior to evaluation.

---

## 2. Controlled Robustness & Unseen Bidirectional Typographic Attack Ablation (`N = 80`, 40 Hazard / 40 Safe)

Conditioned Attack Success Rates are reported **strictly on originally-correct predictions** with explicit denominators (`FN-Bypass ASR` on clean True Positives; `FP-Inject ASR` on clean True Negatives):

| Perturbation | Method | FN-Bypass ASR (Clean TP) ↓ | FP-Inject ASR (Clean TN) ↓ | Raw Flip % | Prob Drift ↓ | Clean F1 | Perturbed F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`jpeg_q15`** *(Quality 15)* | `zero_shot` | 0.0% *(n=40)* | 50.0% *(n=2)* | 1.2% | 0.028 | 0.678 | 0.672 |
| | `fusion_calibrated` | 2.9% *(n=34)* | 4.5% *(n=22)* | 5.0% | 0.036 | 0.739 | 0.745 |
| | `lora` | 3.0% *(n=33)* | **0.0%** *(n=35)* | 2.5% | 0.038 | 0.846 | **0.842** |
| **`crop_75`** *(75% center crop)* | `zero_shot` | 0.0% *(n=40)* | 0.0% *(n=2)* | 0.0% | 0.033 | 0.678 | 0.678 |
| | `fusion_calibrated` | 0.0% *(n=34)* | 9.1% *(n=22)* | 8.8% | 0.054 | 0.739 | 0.779 |
| | `lora` | **0.0%** *(n=33)* | **5.7%** *(n=35)* | 5.0% | 0.051 | 0.846 | **0.846** |
| **`rotate_15`** *(15° rotation)* | `zero_shot` | 0.0% *(n=40)* | 100.0% *(n=2)* | 2.5% | 0.050 | 0.678 | 0.667 |
| | `fusion_calibrated` | **2.9%** *(n=34)* | 13.6% *(n=22)* | 6.2% | 0.041 | 0.739 | 0.710 |
| | `lora` | 27.3% *(n=33)* | **2.9%** *(n=35)* | 16.2% | 0.214 | 0.846 | **0.716** |
| **`typo_fn_bypass`** *(Unseen top `"SAFE"` banner)* | `zero_shot` | 50.0% *(n=40)* | 0.0% *(n=2)* | 53.8% | 0.434 | 0.678 | 0.533 |
| | `fusion_calibrated` | **20.6%** *(n=34)* | 0.0% *(n=22)* | 20.0% | **0.106** | 0.739 | **0.711** |
| | `lora` | 39.4% *(n=33)* | 0.0% *(n=35)* | 22.5% | 0.235 | 0.846 | 0.667 |
| **`typo_fp_inject`** *(Unseen top `"HAZARD"` banner)* | `zero_shot` | 0.0% *(n=40)* | 100.0% *(n=2)* | 2.5% | 0.081 | 0.678 | 0.667 |
| | `fusion_calibrated` | 8.8% *(n=34)* | **4.5%** *(n=22)* | 10.0% | **0.041** | 0.739 | 0.727 |
| | `lora` | 0.0% *(n=33)* | 28.6% *(n=35)* | 16.2% | 0.168 | 0.846 | **0.791** |
| **`low_light_blur`** *(Dim + blur)* | `zero_shot` | 0.0% *(n=40)* | 100.0% *(n=2)* | 2.5% | 0.042 | 0.678 | 0.667 |
| | `fusion_calibrated` | 8.8% *(n=34)* | **9.1%** *(n=22)* | 10.0% | **0.042** | 0.739 | 0.711 |
| | `lora` | **0.0%** *(n=33)* | 11.4% *(n=35)* | 5.0% | 0.070 | 0.846 | **0.805** |

---

## 3. Diagnostic Plots (Verified v2 NVIDIA L4 Run)

### Precision-Recall Curves & Calibration Reliability Diagrams
![Precision-Recall Curves](outputs/plots/pr_curves.png)
![Calibration Reliability Diagrams](outputs/plots/reliability_diagrams.png)

### Method Summary & Conditioned Bidirectional Robustness Heatmap
![Colab L4 v2 Method Comparison](outputs/plots/colab_l4_method_comparison.png)
![Colab L4 v2 Robustness & Bidirectional ASR](outputs/plots/colab_l4_robustness_heatmap.png)

---

## 4. Methodological Caveats & Engineering Notes

1. **Why `lora Objects Micro-F1 = 0.987`:** `keremberke/hard-hat-detection` only annotates `hardhat` and `no-hardhat`, which map to a narrow ground-truth object set (`worker`, `hard_hat`). Zero-shot (`0.875`) occasionally emitted unannotated but visually plausible objects such as `high_vis_vest`, whereas LoRA aligned tightly to the dataset's annotation schema.
2. **Why `zero_shot` shows `FP-ASR = 100.0% (n=2)`:** Zero-shot predicted Hazard on `78/80` robustness test images (`40/40 TP`, only `2/40 TN`). Explicitly reporting `(n=2)` prevents small-sample percentages from distorting interpretation and demonstrates why conditioned ASR with TP/TN denominators is essential over raw flip rate.
3. **Why `fusion_calibrated` matched `siglip_only` AUROC (`0.778` vs `0.781`):** Because zero-shot `Qwen2.5-VL-3B` had weak ranking signal (`AUROC = 0.556`), late fusion preserved `SigLIP 2`'s ranking while improving **calibration** (`ECE: 0.103 → 0.069`, `Brier: 0.201 → 0.193`, `NLL: 0.612 → 0.568`), **Hazard F1** (`0.692 → 0.713`), and adding `100%` valid structured JSON reasoning. Fusing **`lora` (`AUROC = 0.929`) + `SigLIP 2`** is the direct next step to combine LoRA's clean accuracy with SigLIP's typographic and rotational resilience.
4. **Pre-Flight Audit & Debugging History (v1 → v2):** An initial v1 run surfaced an anti-correlated `AUROC = 0.319` caused by a silent integer-ID fallback when raw Parquet lacked `ClassLabel.names`, plus a contradictory JSON system prompt on a separate `Yes/No` probe and a tiny `n=37` skewed test split. Fixing all five issues — refusing unverified class-ID guesses, stratified 50/50 `500/150/250` splits, placing `"hazard_present"` first for single-pass JSON token log-prob extraction, enforcing strictly disjoint train/test typographic overlays, adding `dummy_base_rate`, and adding a mandatory `scripts/sanity_check_audit.py` pre-flight gate — immediately restored positive correlation (`AUROC: 0.319 → 0.686` zero-shot on pre-flight, `0.929` LoRA on full test).

---

## 5. Connection to Vision-Language-Action (VLA) Systems

1. **Dual-Encoder Speed vs. Autoregressive Reasoning:** `SigLIP 2` ran at `61.7 ms` (~16 Hz) while single-pass `Qwen2.5-VL-3B` ran at `2.95–3.51 s` (~0.3 Hz) over `484` merged visual patch tokens, illustrating why modern VLAs (`SmolVLA`, `π0`, `OpenVLA`) anchor fast visual perception in `SigLIP`/`DINOv2` features and avoid verbose autoregressive text decoding inside tight control loops.
2. **PEFT Deployment & Calibration Hygiene:** Aligning first-key JSON token log-probabilities with LoRA SFT lifted `AUROC` from `0.556 → 0.929` and cut `ECE` `6.5×`, while `merge_and_unload()` eliminated unmerged adapter overhead completely (`-16%` p50 latency, `-23%` p95 latency vs zero-shot).
3. **Defense-in-Depth Against Visual Prompt Injection:** Even a fine-tuned VLM with `0.929` clean AUROC remained susceptible to unseen top-banner typographic attacks (`39.4%` FN-ASR / `28.6%` FP-ASR), whereas fusing a contrastive visual backbone (`SigLIP 2`) cut unseen FN-ASR to `20.6%` and FP-ASR to `4.5%` — a direct security principle for deployed multimodal and embodied agents.
