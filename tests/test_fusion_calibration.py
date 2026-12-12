"""Unit tests for SigLIP + VLM late fusion, temperature calibration, and PR thresholding."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from semantic_vlm.evaluation.metrics import expected_calibration_error
from semantic_vlm.models.fusion_calibration import (
    FusionCalibrator,
    binary_nll,
    logits_to_probs,
)


class TestFusionCalibration(unittest.TestCase):
    def test_temperature_scaling_improves_overconfident_nll_and_ece(self) -> None:
        rng = np.random.default_rng(42)
        n = 200
        y = rng.integers(0, 2, size=n)
        # Strongly overconfident logits (high scale relative to SNR -> optimal T > 1)
        signal = np.where(y == 1, 0.65, -0.65)
        z_vlm = (signal + rng.normal(0, 1.1, size=n)) * 4.5
        z_sig = (signal + rng.normal(0, 1.2, size=n)) * 3.8

        p_vlm = logits_to_probs(z_vlm)
        p_sig = logits_to_probs(z_sig)

        cal = FusionCalibrator(
            fusion_method="alpha_blend",
            calibration_method="temperature",
            threshold_objective="f1",
        )
        params = cal.fit(y, p_vlm, p_sig)
        fused_raw, cal_probs, decisions = cal.predict(p_vlm, p_sig)

        self.assertGreater(params.temperature, 1.0)
        self.assertLessEqual(binary_nll(y, cal_probs), binary_nll(y, fused_raw) + 1e-6)
        ece_before, _ = expected_calibration_error(y, p_vlm)
        ece_after, _ = expected_calibration_error(y, cal_probs)
        self.assertLess(ece_after, ece_before)
        self.assertEqual(decisions.shape, (n,))

    def test_save_and_load_roundtrip(self) -> None:
        y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        p_vlm = np.array([0.1, 0.2, 0.9, 0.85, 0.3, 0.8, 0.15, 0.92])
        p_sig = np.array([0.2, 0.3, 0.8, 0.75, 0.25, 0.88, 0.22, 0.79])

        cal = FusionCalibrator(fusion_method="logistic", calibration_method="temperature")
        cal.fit(y, p_vlm, p_sig)

        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "calibrator.json"
            cal.save(save_path)
            loaded = FusionCalibrator.load(save_path)
            self.assertAlmostEqual(
                cal.params.decision_threshold, loaded.params.decision_threshold, places=6
            )
            p1 = cal.predict_single(0.7, 0.6)
            p2 = loaded.predict_single(0.7, 0.6)
            self.assertAlmostEqual(p1[1], p2[1], places=6)
            self.assertEqual(p1[2], p2[2])


if __name__ == "__main__":
    unittest.main()
