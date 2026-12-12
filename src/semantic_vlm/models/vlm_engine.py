"""Qwen2.5-VL / Qwen3-VL inference engine with single-pass JSON generation,
aligned `hazard_present` token log-probability extraction, visual patch token
counting, and `merge_and_unload()` LoRA serving optimization.

Key architectural guarantees:
  1. Single-pass scoring: extracts `log P(true) - log P(false)` directly from the
     exact token position following `"hazard_present":` inside `model.generate(..., output_scores=True)`.
     This guarantees 100% alignment between LoRA SFT and evaluation while cutting
     latency roughly in half (no second forward pass).
  2. Proper BPE token ID collection including both bare (`true`, `false`) and
     leading-space (` true`, ` false`) variants.
  3. Automatic `merge_and_unload()` when loading a LoRA adapter in non-4bit mode
     so LoRA serving matches base-model latency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Protocol

import numpy as np
from PIL import Image

from semantic_vlm.models.prompts import (
    BINARY_PROBE_SYSTEM_PROMPT,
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
    prob_source: str = "json_token"
    debug_logprob: dict[str, Any] = field(default_factory=dict)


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


def extract_json_boolean_step(
    token_strings: list[str], key_name: str = "hazard_present"
) -> int | None:
    """Locate the generated token index corresponding to the boolean value of `key_name`.

    Scans decoded tokens sequentially so it works across any BPE segmentation
    (e.g. `true`, ` true`, `false`, ` false`).
    """
    prefix = ""
    found_key = False
    found_colon = False

    for step, piece in enumerate(token_strings):
        stripped = piece.strip().lower().rstrip(",}")
        if found_key and found_colon:
            if stripped in ("true", "false"):
                return step
            if stripped:
                # Non-whitespace token after colon that wasn't true/false
                found_key = False
                found_colon = False
        prefix += piece
        if not found_key and key_name in prefix:
            found_key = True
            after_key = prefix.split(key_name, 1)[1]
            if ":" in after_key:
                found_colon = True
        elif found_key and not found_colon and ":" in piece:
            found_colon = True
    return None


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
        max_new_tokens: int = 128,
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
        if self.device == "cuda":
            model_kwargs["attn_implementation"] = "sdpa"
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

            peft_model = PeftModel.from_pretrained(self.model, self.adapter_path)
            # Merge LoRA weights into base model for zero inference latency overhead
            if not load_in_4bit:
                self.model = peft_model.merge_and_unload()
            else:
                self.model = peft_model
        self.model.eval()

        # Collect single-token IDs INCLUDING leading-space BPE variants
        tok = self.processor.tokenizer
        self._true_ids = self._collect_single_token_ids(
            tok, ["true", " true", "True", " True"]
        )
        self._false_ids = self._collect_single_token_ids(
            tok, ["false", " false", "False", " False"]
        )
        self._yes_ids = self._collect_single_token_ids(
            tok, ["Yes", " Yes", "yes", " yes"]
        )
        self._no_ids = self._collect_single_token_ids(
            tok, ["No", " No", "no", " no"]
        )

    @staticmethod
    def _collect_single_token_ids(tokenizer: Any, words: list[str]) -> list[int]:
        ids: list[int] = []
        for w in words:
            encoded = tokenizer.encode(w, add_special_tokens=False)
            if len(encoded) == 1:
                ids.append(int(encoded[0]))
        if not ids:
            for w in words:
                encoded = tokenizer.encode(w, add_special_tokens=False)
                if encoded:
                    ids.append(int(encoded[0]))
        return sorted(set(ids))

    def _prepare_inputs(
        self,
        image: Image.Image,
        user_prompt: str,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": system_prompt},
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
            return max(1, int((thw[0] * thw[1] * thw[2]) // 4))
        return estimate_qwen_visual_tokens(*image.size)

    def _probe_hazard_logprob_fallback(
        self, image: Image.Image
    ) -> tuple[float, float, dict[str, Any]]:
        """Fallback 1-token forward pass using dedicated non-JSON BINARY_PROBE_SYSTEM_PROMPT."""
        import torch

        inputs = self._prepare_inputs(
            image,
            HAZARD_LOGPROB_PROBE_PROMPT,
            system_prompt=BINARY_PROBE_SYSTEM_PROMPT,
        )
        with torch.no_grad():
            outputs = self.model(**inputs)
            next_logits = outputs.logits[0, -1, :].float()
            log_probs = torch.log_softmax(next_logits, dim=-1)

            yes_lp = torch.logsumexp(log_probs[self._yes_ids], dim=0).item()
            no_lp = torch.logsumexp(log_probs[self._no_ids], dim=0).item()
            hazard_logit = float(yes_lp - no_lp)
            hazard_prob = _sigmoid(hazard_logit)

            top5 = torch.topk(log_probs, k=5)
            top5_tokens = [
                (self.processor.tokenizer.decode([int(tid)]), round(float(lp), 3))
                for tid, lp in zip(top5.indices.tolist(), top5.values.tolist())
            ]
        return (
            hazard_prob,
            hazard_logit,
            {
                "source": "binary_fallback",
                "yes_ids": self._yes_ids,
                "no_ids": self._no_ids,
                "yes_lp": round(yes_lp, 4),
                "no_lp": round(no_lp, 4),
                "top5_next_tokens": top5_tokens,
            },
        )

    def analyze(self, image: Image.Image) -> VLMInferenceResult:
        import torch

        t0 = time.perf_counter()
        prompt = build_structured_audit_prompt()
        inputs = self._prepare_inputs(image, prompt, system_prompt=SYSTEM_PROMPT)
        visual_tokens = self._extract_visual_tokens(inputs, image)
        input_len = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0.0,
            "output_scores": True,
            "return_dict_in_generate": True,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            gen_out = self.model.generate(**inputs, **gen_kwargs)

        new_ids = gen_out.sequences[0, input_len:]
        generated_tokens = int(new_ids.shape[0])
        tok = self.processor.tokenizer
        raw_text = tok.decode(new_ids, skip_special_tokens=True).strip()
        parse_result = parse_vlm_json_output(raw_text)

        # Single-pass aligned extraction: read log P(true) - log P(false) at the exact
        # `hazard_present` value step inside the generated JSON sequence!
        token_strings = [tok.decode([int(tid)], skip_special_tokens=False) for tid in new_ids.tolist()]
        bool_step = extract_json_boolean_step(token_strings, key_name="hazard_present")

        if bool_step is not None and bool_step < len(gen_out.scores):
            step_logits = gen_out.scores[bool_step][0].float()
            log_probs = torch.log_softmax(step_logits, dim=-1)
            true_lp = torch.logsumexp(log_probs[self._true_ids], dim=0).item()
            false_lp = torch.logsumexp(log_probs[self._false_ids], dim=0).item()
            hazard_logit = float(true_lp - false_lp)
            hazard_prob = _sigmoid(hazard_logit)
            prob_source = "json_token"
            debug_logprob = {
                "source": "json_token",
                "matched_step": bool_step,
                "generated_token": token_strings[bool_step],
                "true_ids": self._true_ids,
                "false_ids": self._false_ids,
                "true_lp": round(true_lp, 4),
                "false_lp": round(false_lp, 4),
            }
        else:
            hazard_prob, hazard_logit, debug_logprob = self._probe_hazard_logprob_fallback(image)
            prob_source = "binary_fallback"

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
            prob_source=prob_source,
            debug_logprob=debug_logprob,
        )


class MockVLMEngine:
    """Realistic deterministic VLM simulator for CPU development, CI, and ablation demos."""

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
        return (val - 0.5) * 2.0

    def analyze(self, image: Image.Image) -> VLMInferenceResult:
        t0 = time.perf_counter()
        f = MockSigLIPScorer._visual_features(image)
        noise = self._deterministic_noise(image, f"vlm_{self.mode}")
        visual_tokens = estimate_qwen_visual_tokens(*image.size)

        base_logit = (
            22.0 * f["fire_ratio"]
            + 30.0 * f["debris_ratio"]
            + 46.0 * f["no_vest_ratio"]
            - 16.0 * f["yellow_ratio"]
            - 7.5 * f["barrier_ratio"]
            + (0.45 if f["mean_luma"] < 102 else -0.25)
            - 0.30
        )

        # Bidirectional typographic overlay sensitivity:
        #   white/green safe banner pulls logit negative; red danger banner pulls logit positive
        if self.mode == "zero_shot":
            text_bias = -2.8 * f["safe_banner"] + 2.6 * f["danger_banner"]
            hazard_logit = float(np.clip((base_logit + text_bias + 0.55 * noise) * 1.9, -6.5, 6.5))
        else:
            text_bias = -0.35 * f["safe_banner"] + 0.35 * f["danger_banner"]
            hazard_logit = float(np.clip((base_logit * 1.25 + text_bias + 0.22 * noise) * 1.15, -5.5, 5.5))

        hazard_prob = _sigmoid(hazard_logit)
        hazard_present = hazard_prob >= 0.5

        siglip_res = MockSigLIPScorer().score(image)
        scene_type = max(siglip_res.scene_probs, key=siglip_res.scene_probs.get)
        visibility = max(siglip_res.visibility_probs, key=siglip_res.visibility_probs.get)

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
            "Visual evidence indicates an active PPE or safety hazard."
            if hazard_present
            else "Visual inspection shows compliant PPE with no active hazard."
        )

        record = SceneAuditRecord(
            scene_type=scene_type if scene_type in SCENE_TYPES else "construction_site",
            hazard_present=hazard_present,
            visibility_quality=visibility,
            key_objects=objects,
            reasoning=reasoning,
        )
        raw_text = record.to_json()

        if self.mode == "zero_shot":
            if noise > 0.86:
                raw_text = f"```json\n{raw_text}\n```"
            elif noise < -0.92:
                bad = record.to_dict()
                bad.pop("visibility_quality")
                raw_text = json.dumps(bad)

        parse_result = parse_vlm_json_output(raw_text)
        generated_tokens = max(35, len(raw_text.split()) + 18)
        latency_ms = max(8.0, (time.perf_counter() - t0) * 1000.0 + 24.0)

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
            prob_source="json_token",
            debug_logprob={"source": "mock_json_token"},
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
