"""Dataset loaders, builders, and controlled image perturbations."""

from semantic_vlm.data.dataset import (
    SceneAuditSample,
    build_hf_coco_or_safety_dataset,
    build_synthetic_audit_dataset,
    load_jsonl_split,
    save_jsonl_split,
)
from semantic_vlm.data.perturbations import (
    apply_perturbation,
    apply_perturbation_spec,
)

__all__ = [
    "SceneAuditSample",
    "build_hf_coco_or_safety_dataset",
    "build_synthetic_audit_dataset",
    "load_jsonl_split",
    "save_jsonl_split",
    "apply_perturbation",
    "apply_perturbation_spec",
]
