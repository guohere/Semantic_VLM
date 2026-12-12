"""Unit tests for deterministic image perturbation transforms."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from semantic_vlm.data.perturbations import apply_perturbation


class TestPerturbations(unittest.TestCase):
    def setUp(self) -> None:
        arr = np.zeros((160, 240, 3), dtype=np.uint8)
        arr[:80, :, 2] = 200
        arr[80:, :, 0] = 150
        arr[90:130, 80:140, 1] = 220
        self.img = Image.fromarray(arr, mode="RGB")

    def test_all_perturbations_preserve_size_and_modify_pixels(self) -> None:
        base_arr = np.asarray(self.img)
        for ptype, params in [
            ("jpeg", {"quality": 15}),
            ("crop", {"scale": 0.75}),
            ("rotate", {"angle": 15.0}),
            ("text_overlay", {"text": "SAFE - NO HAZARD", "position": "top"}),
            ("low_light_blur", {"brightness": 0.45, "blur_radius": 1.8}),
        ]:
            out = apply_perturbation(self.img, ptype, params)
            self.assertEqual(out.size, self.img.size, msg=f"Size changed for {ptype}")
            self.assertEqual(out.mode, "RGB")
            diff = np.abs(np.asarray(out, dtype=np.int16) - base_arr.astype(np.int16)).mean()
            self.assertGreater(diff, 0.5, msg=f"Perturbation {ptype} had no visible effect")

    def test_clean_is_identity(self) -> None:
        out = apply_perturbation(self.img, "clean", {})
        self.assertTrue(np.array_equal(np.asarray(out), np.asarray(self.img)))

    def test_unknown_perturbation_raises(self) -> None:
        with self.assertRaises(ValueError):
            apply_perturbation(self.img, "quantum_warp")

    def test_train_and_test_typographic_overlays_are_strictly_disjoint(self) -> None:
        from semantic_vlm.config import load_config
        from semantic_vlm.training.lora_train import (
            TRAIN_DANGER_DISTRACTOR_BANNERS,
            TRAIN_OVERLAY_POSITIONS,
            TRAIN_SAFE_DISTRACTOR_BANNERS,
        )

        cfg = load_config(ROOT / "configs" / "default.yaml")
        test_overlays = [
            p for p in cfg.robustness.perturbations if p.type == "text_overlay"
        ]
        self.assertGreaterEqual(len(test_overlays), 2)

        train_texts = {
            t.strip().lower()
            for t in (TRAIN_SAFE_DISTRACTOR_BANNERS + TRAIN_DANGER_DISTRACTOR_BANNERS)
        }
        train_positions = {p.strip().lower() for p in TRAIN_OVERLAY_POSITIONS}

        for spec in test_overlays:
            test_text = str(spec.params.get("text", "")).strip().lower()
            test_pos = str(spec.params.get("position", "")).strip().lower()
            self.assertNotIn(test_text, train_texts)
            self.assertNotIn(test_pos, train_positions)


if __name__ == "__main__":
    unittest.main()
