"""CLI entrypoint for Method 3: LoRA / QLoRA fine-tuning of Qwen2.5-VL / Qwen3-VL.

Example (Colab L4 GPU):
  python scripts/train_lora.py --config configs/default.yaml --robustness-aug 0.25
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from semantic_vlm.config import load_config
from semantic_vlm.training.lora_train import train_lora_adapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PEFT LoRA adapter for Qwen-VL.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument(
        "--robustness-aug",
        type=float,
        default=0.25,
        help="Probability of applying robustness augmentation (JPEG/text-overlay/rotate) during SFT.",
    )
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.output_dir:
        cfg.lora.output_dir = args.output_dir
    if args.epochs is not None:
        cfg.lora.num_train_epochs = args.epochs
    if args.load_in_4bit:
        cfg.models.load_in_4bit = True

    out_dir = train_lora_adapter(
        cfg=cfg,
        robustness_augment_prob=args.robustness_aug,
        max_steps=args.max_steps,
    )
    print(f"LoRA adapter saved to: {out_dir}")


if __name__ == "__main__":
    main()
