"""Typed configuration loader for Semantic VLM experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    data_dir: str = "data/processed"
    train_file: str = "data/processed/train.jsonl"
    val_file: str = "data/processed/val.jsonl"
    test_file: str = "data/processed/test.jsonl"
    image_max_pixels: int = 401408
    image_min_pixels: int = 100352


@dataclass
class ModelConfig:
    vlm_model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    siglip_model_id: str = "google/siglip2-base-patch16-224"
    dtype: str = "bfloat16"
    load_in_4bit: bool = False
    max_new_tokens: int = 256
    temperature: float = 0.0


@dataclass
class FusionConfig:
    method: str = "logistic"
    alpha_grid: list[float] = field(
        default_factory=lambda: [round(i * 0.1, 1) for i in range(11)]
    )
    calibration: str = "temperature"
    ece_bins: int = 10
    threshold_objective: str = "f1"


@dataclass
class LoRAConfig:
    output_dir: str = "outputs/lora_adapter"
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    learning_rate: float = 1.5e-4
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    logging_steps: int = 5
    save_strategy: str = "epoch"
    bf16: bool = True
    gradient_checkpointing: bool = True


@dataclass
class PerturbationSpec:
    name: str
    type: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class RobustnessConfig:
    perturbations: list[PerturbationSpec] = field(default_factory=list)


@dataclass
class OutputConfig:
    results_dir: str = "outputs/benchmark"
    plots_dir: str = "outputs/plots"


@dataclass
class ExperimentConfig:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    robustness: RobustnessConfig = field(default_factory=RobustnessConfig)
    outputs: OutputConfig = field(default_factory=OutputConfig)


def load_config(path: str | Path = "configs/default.yaml") -> ExperimentConfig:
    """Load YAML configuration into typed dataclasses."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    robust_raw = raw.get("robustness", {})
    perturbations = [
        PerturbationSpec(**p) for p in robust_raw.get("perturbations", [])
    ]
    return ExperimentConfig(
        seed=int(raw.get("seed", 42)),
        data=DataConfig(**raw.get("data", {})),
        models=ModelConfig(**raw.get("models", {})),
        fusion=FusionConfig(**raw.get("fusion", {})),
        lora=LoRAConfig(**raw.get("lora", {})),
        robustness=RobustnessConfig(perturbations=perturbations),
        outputs=OutputConfig(**raw.get("outputs", {})),
    )
