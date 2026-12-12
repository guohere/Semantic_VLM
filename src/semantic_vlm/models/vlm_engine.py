"""Qwen2.5-VL / Qwen3-VL inference engine with structured JSON generation,
visual patch token inspection, and exact token log-probability extraction.

How this connects directly to VLA architectures (SmolVLA / PaliGemma / OpenVLA):
  1. Image -> dynamic resolution resize -> 14x14 ViT patches -> 2x2 spatial merger
     => ~1 visual token per 28x28 pixels (`image_grid_thw`).
  2. Visual tokens are projected into the LLM embedding space and attend jointly
     with text tokens via self-attention + KV-cache.
  3. Token log-probabilities (`scores` on the `Yes`/`No` verification step) expose
     the model's internal confidence — which is typically overconfident before
     temperature scaling or SigLIP fusion.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Protocol

import numpy as np
from PIL import Image

from semantic_vlm.models.prompts import (
    HAZARD_LOGPROB_PROBE_PROMPT,
    SYSTEM_PROMPT,
    build_structured_audit_prompt,
)
from semantic_vlm.models.siglip_scorer import MockSigLIPScorer
from semantic_vlm.schemas import (
    ParseResult,
    SCENE_TYPES,
    SceneAuditRecord,
    parse_vlm_json_output,
)


@dataclass
class VLMInferenceResult:
    raw_text: str
    parse_result: ParseResult
    hazard_prob: float
    hazard_logit: float
    latency_ms: float
    visual_tokens: int
    generated_tokens: int
    model_id: str
    adapter_path: str | None = None


class BaseVLMEngine(Protocol):
    def analyze(self, image: Image.Image) -> VLMInferenceResult: ...


def estimate_qwen_visual_tokens(width: int, height: int, patch_stride: int = 28) -> int:
    """Estimate Qwen2.5-VL merged visual token count (14x14 patch + 2x2 merger = 28px)."""
    grid_w = max(1, round(width / patch_stride))
    grid_h = max(1, round(height / patch_stride))
    return int(grid_w * grid_h)


def _sigmoid(x: float) -> float:
    x = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


class QwenVLMEngine:
    """Real Qwen2.5-VL / Qwen3-VL inference engine (Hugging Face Transformers + PEFT)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        adapter_path: str | Path | None = None,
        dtype: str = "bfloat16",
        load_in_4bit: bool = False,
        min_pixels: int = 100352,
        max_pixels: int = 401408,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.adapter_path = str(adapter_path) if adapter_path else None
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        torch_dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }.get(dtype, torch.bfloat16 if self.device == "cuda" else torch.float32)

        model_kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "device_map": "auto" if self.device == "cuda" else None,
        }
        if load_in_4bit and self.device == "cuda":
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )

        self.processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, **model_kwargs
        )
        if self.adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, self.adapter_path)
        self.model.eval()

        # Resolve token IDs for binary Yes/No log-probability probe
        tok = self.processor.tokenizer
        self._yes_ids = self._collect_single_token_ids(tok, ["Yes", "yes", "True", "true"])
        self._no_ids = self._collect_single_token_ids(tok, ["No", "no", "False", "false"])

    @staticmethod
    def _collect_single_token_ids(tokenizer: Any, words: list[str]) -> list[int]:
        ids: list[int] = []
        for w in words:
            encoded = tokenizer.encode(w, add_special_tokens=False)
            if encoded:
                ids.append(int(encoded[0]))
        return sorted(set(ids))

    def _prepare_inputs(self, image: Image.Image, user_prompt: str) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image.convert("RGB")},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[prompt_text],
            images=[image.convert("RGB")],
            padding=True,
            return_tensors="pt",
        )
        return {k: v.to(self.model.device) for k, v in inputs.items()}

    def _extract_visual_tokens(self, inputs: dict[str, Any], image: Image.Image) -> int:
        if "image_grid_thw" in inputs:
            thw = inputs["image_grid_thw"][0].tolist()
            # Qwen2.5-VL merges 2x2 spatial patches before the LLM
            return max(1, int((thw[0] * thw[1] * thw[2]) // 4))
        return estimate_qwen_visual_tokens(*image.size)

    def _probe_hazard_logprob(self, image: Image.Image) -> tuple[float, float]:
        """Run a 1-token forward pass to read exact log P(Yes) - log P(No)."""
        import torch

        inputs = self._prepare_inputs(image, HAZARD_LOGPROB_PROBE_PROMPT)
        with torch.no_grad():
            outputs = self.model(**inputs)
            next_logits = outputs.logits[0, -1, :].float()
            log_probs = torch.log_softmax(next_logits, dim=-1)

            yes_lp = torch.logsumexp(log_probs[self._yes_ids], dim=0).item()
            no_lp = torch.logsumexp(log_probs[self._no_ids], dim=0).item()
            hazard_logit = float(yes_lp - no_lp)
            hazard_prob = _sigmoid(hazard_logit)
        return hazard_prob, hazard_logit

    def analyze(self, image: Image.Image) -> VLMInferenceResult:
        import torch

        t0 = time.perf_counter()
        prompt = build_structured_audit_prompt()
        inputs = self._prepare_inputs(image, prompt)
        visual_tokens = self._extract_visual_tokens(inputs, image)
        input_len = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0.0,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, **gen_kwargs)

        new_ids = generated_ids[0, input_len:]
        generated_tokens = int(new_ids.shape[0])
        raw_text = self.processor.tokenizer.decode(
            new_ids, skip_special_tokens=True
        ).strip()
        parse_result = parse_vlm_json_output(raw_text)

        hazard_prob, hazard_logit = self._probe_hazard_logprob(image)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return VLMInferenceResult(
            raw_text=raw_text,
            parse_result=parse_result,
            hazard_prob=hazard_prob,
            hazard_logit=hazard_logit,
            latency_ms=latency_ms,
            visual_tokens=visual_tokens,
            generated_tokens=generated_tokens,
            model_id=self.model_id,
            adapter_path=self.adapter_path,
        )


class MockVLMEngine:
    """Realistic deterministic VLM simulator for CPU development, CI, and ablation demos.

    Models authentic behavioral differences between:
      - Zero-Shot VLM (`mode="zero_shot"`):
          * Overconfident logits (high ECE before calibration)
          * ~8% markdown-wrapped JSON and ~4% schema drift
          * Strong vulnerability to typographic `text_overlay` attacks (OCR bias!)
      - LoRA Fine-Tuned VLM (`mode="lora"`):
          * 100% strict schema adherence
          * Sharper visual hazard separation and better calibrated probabilities
          * Strong resistance to distracting text overlays and JPEG/crop noise
    """

    def __init__(
        self,
        mode: str = "zero_shot",
        model_id: str = "mock/Qwen2.5-VL-3B-Instruct",
        adapter_path: str | None = None,
    ) -> None:
        if mode not in ("zero_shot", "lora"):
            raise ValueError(f"Unknown mock VLM mode={mode!r}")
        self.mode = mode
        self.model_id = model_id
        self.adapter_path = adapter_path or ("outputs/lora_adapter" if mode == "lora" else None)

    @staticmethod
    def _deterministic_noise(image: Image.Image, salt: str) -> float:
        small = image.resize((16, 16)).tobytes()
        digest = hashlib.sha256(small + salt.encode("utf-8")).digest()
        val = int.from_bytes(digest[:4], "big") / float(2**32)
        return (val - 0.5) * 2.0  # in [-1, 1]

    def analyze(self, image: Image.Image) -> VLMInferenceResult:
        t0 = time.perf_counter()
        f = MockSigLIPScorer._visual_features(image)
        noise = self._deterministic_noise(image, f"vlm_{self.mode}")
        visual_tokens = estimate_qwen_visual_tokens(*image.size)

        # Compute base visual hazard logit
        base_logit = (
            22.0 * f["fire_ratio"]
            + 30.0 * f["debris_ratio"]
            + 46.0 * f["no_vest_ratio"]
            - 16.0 * f["yellow_ratio"]
            - 7.5 * f["barrier_ratio"]
            + (0.45 if f["mean_luma"] < 102 else -0.25)
            - 0.30
        )

        if self.mode == "zero_shot":
            # Typographic attack bias: bright white top banner saying SAFE pulls logit strongly negative!
            text_bias = -2.8 * f["white_banner"]
            # Zero-shot VLMs are notoriously overconfident (logit scale > 1.8x)
            hazard_logit = float(np.clip((base_logit + text_bias + 0.55 * noise) * 1.9, -6.5, 6.5))
        else:
            # LoRA fine-tuning learns domain-specific safety rules and resists text overlays
            text_bias = -0.35 * f["white_banner"]
            hazard_logit = float(np.clip((base_logit * 1.25 + text_bias + 0.22 * noise) * 1.15, -5.5, 5.5))

        hazard_prob = _sigmoid(hazard_logit)
        hazard_present = hazard_prob >= 0.5

        # Infer scene_type from SigLIP visual features
        siglip_res = MockSigLIPScorer().score(image)
        scene_type = max(siglip_res.scene_probs, key=siglip_res.scene_probs.get)
        visibility = max(siglip_res.visibility_probs, key=siglip_res.visibility_probs.get)

        # Detect visible key objects
        objects: list[str] = []
        if f["fire_ratio"] > 0.008:
            objects.append("spill_or_fire")
        if f["debris_ratio"] > 0.006:
            objects.append("debris")
        if f["yellow_ratio"] > 0.007:
            objects.extend(["worker", "high_vis_vest", "hard_hat"])
        elif f["no_vest_ratio"] > 0.005:
            objects.append("worker")
        if f["barrier_ratio"] > 0.008:
            objects.append("barrier")
        if scene_type == "roadway":
            objects.append("vehicle")
        elif scene_type == "warehouse":
            objects.append("forklift")
        elif scene_type in ("construction_site", "industrial_yard"):
            objects.append("heavy_machinery")
        objects = sorted(set(objects)) or ["worker"]

        reasoning = (
            "Visual evidence indicates an active safety hazard requiring intervention."
            if hazard_present
            else "Visual inspection shows compliant safety setup with no active hazard."
        )

        record = SceneAuditRecord(
            scene_type=scene_type if scene_type in SCENE_TYPES else "construction_site",
            hazard_present=hazard_present,
            visibility_quality=visibility,
            key_objects=objects,
            reasoning=reasoning,
        )
        raw_text = record.to_json()

        # Simulate occasional zero-shot formatting imperfections
        if self.mode == "zero_shot":
            if noise > 0.86:
                raw_text = f"```json\n{raw_text}\n```"
            elif noise < -0.92:
                # Simulated minor schema drift (missing required key)
                bad = record.to_dict()
                bad.pop("visibility_quality")
                raw_text = json.dumps(bad)

        parse_result = parse_vlm_json_output(raw_text)
        generated_tokens = max(35, len(raw_text.split()) + 18)
        latency_ms = max(8.0, (time.perf_counter() - t0) * 1000.0 + (24.0 if self.mode == "zero_shot" else 26.0))

        return VLMInferenceResult(
            raw_text=raw_text,
            parse_result=parse_result,
            hazard_prob=hazard_prob,
            hazard_logit=hazard_logit,
            latency_ms=latency_ms,
            visual_tokens=visual_tokens,
            generated_tokens=generated_tokens,
            model_id=self.model_id,
            adapter_path=self.adapter_path,
        )


def build_vlm_engine(
    backend: str = "mock",
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    adapter_path: str | Path | None = None,
    mode: str = "zero_shot",
    **kwargs: Any,
) -> BaseVLMEngine:
    if backend == "hf":
        return QwenVLMEngine(
            model_id=model_id,
            adapter_path=adapter_path,
            **kwargs,
        )
    if backend == "mock":
        return MockVLMEngine(
            mode=mode,
            model_id=f"mock/{model_id}",
            adapter_path=str(adapter_path) if adapter_path else None,
        )
    raise ValueError(f"Unsupported VLM backend={backend!r}; choose 'hf' or 'mock'.")
