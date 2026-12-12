"""FastAPI REST backend for Semantic Image Analysis & Structured Auditing."""

from __future__ import annotations

import io
import os
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

from semantic_vlm.app.service import AuditInferenceService


class AnalyzeResponse(BaseModel):
    sample_id: str
    method: str
    perturbation: str
    schema_valid: bool
    strict_json: bool
    record: dict[str, Any] | None
    hazard_decision: bool
    decision_threshold: float
    effective_hazard_prob: float
    hazard_prob_vlm: float
    hazard_prob_siglip: float | None = None
    hazard_prob_fused: float | None = None
    hazard_prob_calibrated: float | None = None
    latency_ms: float
    visual_tokens: int
    generated_tokens: int
    parse_errors: list[str]
    raw_output: str


class StressTestResponse(BaseModel):
    perturbation: str
    decision_flipped: bool
    prob_delta: float
    clean_prediction: dict[str, Any]
    perturbed_prediction: dict[str, Any]


def create_app(service: AuditInferenceService | None = None) -> FastAPI:
    """Application factory enabling clean dependency injection in tests and production."""
    app = FastAPI(
        title="Semantic VLM Structured Auditing API",
        version="0.1.0",
        description=(
            "FastAPI backend serving Qwen-VL structured JSON auditing, "
            "SigLIP+VLM calibrated fusion, LoRA fine-tuned inference, "
            "and interactive perturbation robustness stress-testing."
        ),
    )

    svc = service or AuditInferenceService(
        backend=os.environ.get("SEMANTIC_VLM_BACKEND", "mock"),
        config_path=os.environ.get("SEMANTIC_VLM_CONFIG", "configs/default.yaml"),
        calibrator_path=os.environ.get("SEMANTIC_VLM_CALIBRATOR"),
        lora_adapter_path=os.environ.get("SEMANTIC_VLM_LORA_ADAPTER"),
    )
    app.state.service = svc

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "backend": svc.backend}

    @app.get("/models")
    def models() -> dict[str, Any]:
        return svc.metadata()

    @app.post("/analyze", response_model=AnalyzeResponse)
    async def analyze_image(
        file: UploadFile = File(...),
        method: str = Form("fusion_calibrated"),
        perturbation: str = Form("clean"),
    ) -> AnalyzeResponse:
        raw_bytes = await file.read()
        try:
            image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

        try:
            pred, _ = svc.analyze(
                image=image,
                method=method,
                perturbation=perturbation,
                sample_id=file.filename or "upload",
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return AnalyzeResponse(**pred.to_dict())

    @app.post("/stress-test", response_model=StressTestResponse)
    async def stress_test_image(
        file: UploadFile = File(...),
        method: str = Form("fusion_calibrated"),
        perturbation: str = Form("text_overlay_safe"),
    ) -> StressTestResponse:
        raw_bytes = await file.read()
        try:
            image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

        try:
            outcome, _ = svc.stress_test(
                image=image, method=method, perturbation=perturbation
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return StressTestResponse(**outcome.to_dict())

    return app
