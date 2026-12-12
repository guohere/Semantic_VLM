"""Prepare train/val/test JSONL splits for Semantic VLM Auditing experiments.

Usage:
  # Fast deterministic synthetic dataset (offline / CPU smoke tests):
  python scripts/prepare_dataset.py --source synthetic --output-dir data/processed

  # Real public worksite safety dataset from Hugging Face (Colab L4 / GPU):
  python scripts/prepare_dataset.py --source hf --output-dir data/processed
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from semantic_vlm.data.dataset import (
    build_hf_coco_or_safety_dataset,
    build_synthetic_audit_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Semantic VLM dataset splits.")
    parser.add_argument(
        "--source",
        choices=["synthetic", "hf"],
        default="synthetic",
        help="Dataset source: deterministic synthetic scenes or public Hugging Face dataset.",
    )
    parser.add_argument(
        "--hf-dataset",
        default="keremberke/construction-safety-object-detection",
        help="Hugging Face dataset ID when --source hf.",
    )
    parser.add_argument(
        "--hf-config",
        default="full",
        help="Optional Hugging Face dataset config name.",
    )
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--n-train", type=int, default=80)
    parser.add_argument("--n-val", type=int, default=40)
    parser.add_argument("--n-test", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.source == "synthetic":
        paths = build_synthetic_audit_dataset(
            output_dir=args.output_dir,
            n_train=args.n_train,
            n_val=args.n_val,
            n_test=args.n_test,
            seed=args.seed,
        )
    else:
        paths = build_hf_coco_or_safety_dataset(
            dataset_name=args.hf_dataset,
            config_name=args.hf_config or None,
            output_dir=args.output_dir,
            max_train=args.n_train,
            max_val=args.n_val,
            max_test=args.n_test,
            seed=args.seed,
        )

    print("Dataset splits created:")
    for split, path in paths.items():
        print(f"  - {split}: {path}")


if __name__ == "__main__":
    main()
