"""Gradio interactive demonstrator (connects to FastAPI backend or runs in-process)."""

from __future__ import annotations

import io
import json
from typing import Any

import gradio as gr
from PIL import Image
import requests

from semantic_vlm.app.service import AuditInferenceService, PERTURBATION_PRESETS
from semantic_vlm.data.perturbations import apply_perturbation


def _image_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _format_confidence_markdown(pred: dict[str, Any]) -> str:
    decision = pred["hazard_decision"]
    badge = "🔴 **HAZARD DETECTED**" if decision else "🟢 **COMPLIANT / NO HAZARD**"
    eff_p = pred["effective_hazard_prob"]
    thr = pred["decision_threshold"]
    lines = [
        f"### {badge}",
        f"- **Calibrated / Effective Hazard Prob:** `{eff_p:.3f}` (threshold: `{thr:.3f}`)",
        f"- **Raw VLM Log-Prob P(Hazard):** `{pred['hazard_prob_vlm']:.3f}`",
    ]
    if pred.get("hazard_prob_siglip") is not None:
        lines.append(f"- **SigLIP Zero-Shot P(Hazard):** `{pred['hazard_prob_siglip']:.3f}`")
    if pred.get("hazard_prob_fused") is not None:
        lines.append(f"- **Uncalibrated Fused Prob:** `{pred['hazard_prob_fused']:.3f}`")
    lines.extend(
        [
            f"- **JSON Schema Valid:** `{pred['schema_valid']}` (Strict: `{pred['strict_json']}`)",
            f"- **Latency:** `{pred['latency_ms']:.1f} ms` | **Visual Patch Tokens:** `{pred['visual_tokens']}` | **Generated Tokens:** `{pred['generated_tokens']}`",
        ]
    )
    return "\n".join(lines)


def build_gradio_app(
    service: AuditInferenceService | None = None,
    api_url: str | None = None,
) -> gr.Blocks:
    """Create the interactive Gradio UI."""
    if service is None and not api_url:
        service = AuditInferenceService(backend="mock")

    def run_audit(
        image: Image.Image | None,
        method: str,
        perturbation: str,
    ) -> tuple[Image.Image | None, str, dict[str, Any]]:
        if image is None:
            return None, "Upload an image to run the safety audit.", {}

        if api_url:
            resp = requests.post(
                f"{api_url.rstrip('/')}/analyze",
                files={"file": ("image.png", _image_to_png_bytes(image), "image/png")},
                data={"method": method, "perturbation": perturbation},
                timeout=120,
            )
            resp.raise_for_status()
            pred = resp.json()
            ptype, pparams = PERTURBATION_PRESETS[perturbation]
            proc_img = apply_perturbation(image, ptype, pparams)
        else:
            assert service is not None
            pred_obj, proc_img = service.analyze(
                image=image, method=method, perturbation=perturbation
            )
            pred = pred_obj.to_dict()

        summary_md = _format_confidence_markdown(pred)
        structured = pred.get("record") or {
            "parse_errors": pred.get("parse_errors", []),
            "raw_output": pred.get("raw_output", ""),
        }
        return proc_img, summary_md, structured

    def run_stress_test(
        image: Image.Image | None,
        method: str,
        perturbation: str,
    ) -> tuple[Image.Image | None, str, str]:
        if image is None:
            return None, "Upload an image to run the perturbation flip test.", "{}"

        if api_url:
            resp = requests.post(
                f"{api_url.rstrip('/')}/stress-test",
                files={"file": ("image.png", _image_to_png_bytes(image), "image/png")},
                data={"method": method, "perturbation": perturbation},
                timeout=120,
            )
            resp.raise_for_status()
            outcome = resp.json()
            ptype, pparams = PERTURBATION_PRESETS[perturbation]
            pert_img = apply_perturbation(image, ptype, pparams)
        else:
            assert service is not None
            outcome_obj, pert_img = service.stress_test(
                image=image, method=method, perturbation=perturbation
            )
            outcome = outcome_obj.to_dict()

        flipped = outcome["decision_flipped"]
        banner = "⚠️ **DECISION FLIPPED UNDER PERTURBATION!**" if flipped else "✅ **DECISION STABLE (NO FLIP)**"
        clean_p = outcome["clean_prediction"]["effective_hazard_prob"]
        pert_p = outcome["perturbed_prediction"]["effective_hazard_prob"]
        report_md = (
            f"### {banner}\n"
            f"- **Perturbation:** `{perturbation}`\n"
            f"- **Clean P(Hazard):** `{clean_p:.3f}` → **Perturbed P(Hazard):** `{pert_p:.3f}` "
            f"(Δ = `{outcome['prob_delta']:+.3f}`)"
        )
        return pert_img, report_md, json.dumps(outcome, indent=2)

    methods = ["zero_shot", "fusion_calibrated", "lora"]
    perturbations = list(PERTURBATION_PRESETS.keys())

    with gr.Blocks(title="Semantic VLM Structured Auditing Lab") as demo:
        gr.Markdown(
            "# Semantic Image Analysis & Structured Auditing with VLMs\n"
            "Compare **Zero-Shot Qwen-VL**, **SigLIP + VLM Calibrated Fusion**, and **LoRA Fine-Tuning** — "
            "including visual token budget, calibrated probabilities, and typographic/corruption robustness."
        )

        with gr.Tab("Structured Scene Auditor"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_img = gr.Image(type="pil", label="Input Scene Image")
                    method_dd = gr.Dropdown(
                        choices=methods, value="fusion_calibrated", label="Inference Method"
                    )
                    pert_dd = gr.Dropdown(
                        choices=perturbations, value="clean", label="Optional Perturbation"
                    )
                    run_btn = gr.Button("Run Structured Audit", variant="primary")
                with gr.Column(scale=1):
                    out_img = gr.Image(type="pil", label="Evaluated Image")
                    summary_md = gr.Markdown(label="Calibrated Confidence & Telemetry")
                    json_out = gr.JSON(label="Structured JSON Audit Output")

            run_btn.click(
                fn=run_audit,
                inputs=[in_img, method_dd, pert_dd],
                outputs=[out_img, summary_md, json_out],
            )

        with gr.Tab("Robustness Stress Test (Flip Detector)"):
            with gr.Row():
                with gr.Column(scale=1):
                    st_img = gr.Image(type="pil", label="Clean Input Scene")
                    st_method = gr.Dropdown(
                        choices=methods, value="zero_shot", label="Method to Stress-Test"
                    )
                    st_pert = gr.Dropdown(
                        choices=[p for p in perturbations if p != "clean"],
                        value="text_overlay_safe",
                        label="Corruption / Typographic Attack",
                    )
                    st_btn = gr.Button("Compare Clean vs Perturbed", variant="primary")
                with gr.Column(scale=1):
                    st_pert_img = gr.Image(type="pil", label="Perturbed Image")
                    st_md = gr.Markdown(label="Flip Test Verdict")
                    st_json = gr.Code(language="json", label="Detailed Clean vs Perturbed Diff")

            st_btn.click(
                fn=run_stress_test,
                inputs=[st_img, st_method, st_pert],
                outputs=[st_pert_img, st_md, st_json],
            )

    return demo
