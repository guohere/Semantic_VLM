"""Unit tests for strict JSON schema parsing and evaluation metrics."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from semantic_vlm.evaluation.metrics import (
    compute_object_multilabel_f1,
    expected_calibration_error,
)
from semantic_vlm.schemas import parse_vlm_json_output


class TestSchemasAndMetrics(unittest.TestCase):
    def test_parse_strict_json_success(self) -> None:
        raw = (
            '{"scene_type": "construction_site", "hazard_present": true, '
            '"visibility_quality": "clear", "key_objects": ["worker", "helmet", "cone"], '
            '"reasoning": "Worker visible near crane without safety vest."}'
        )
        res = parse_vlm_json_output(raw)
        self.assertTrue(res.valid)
        self.assertTrue(res.strict_json)
        self.assertIsNotNone(res.record)
        assert res.record is not None
        self.assertEqual(res.record.scene_type, "construction_site")
        self.assertTrue(res.record.hazard_present)
        self.assertEqual(res.record.key_objects, ["worker", "hard_hat", "safety_cone"])

    def test_parse_fenced_json_is_valid_but_not_strict(self) -> None:
        raw = (
            'Here is the audit:\n```json\n'
            '{"scene_type": "roadway", "hazard_present": false, '
            '"visibility_quality": "moderate", "key_objects": ["vehicle"], '
            '"reasoning": "Normal traffic flow with clear lane markings."}\n```'
        )
        res = parse_vlm_json_output(raw)
        self.assertTrue(res.valid)
        self.assertFalse(res.strict_json)
        self.assertIsNotNone(res.record)

    def test_parse_invalid_schema_reports_errors(self) -> None:
        raw = '{"scene_type": "moon_base", "hazard_present": "yes", "key_objects": "worker"}'
        res = parse_vlm_json_output(raw)
        self.assertFalse(res.valid)
        self.assertIsNone(res.record)
        self.assertGreaterEqual(len(res.errors), 3)

    def test_expected_calibration_error_bounds(self) -> None:
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        perfect_probs = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        ece_perfect, _ = expected_calibration_error(y_true, perfect_probs, n_bins=5)
        self.assertAlmostEqual(ece_perfect, 0.0, places=6)

        bad_probs = np.array([0.95, 0.95, 0.95, 0.95, 0.05, 0.05, 0.05, 0.05])
        ece_bad, _ = expected_calibration_error(y_true, bad_probs, n_bins=5)
        self.assertGreater(ece_bad, 0.85)

    def test_multilabel_object_f1(self) -> None:
        true_objs = [["worker", "hard_hat"], ["vehicle", "debris"]]
        pred_objs = [["worker", "hard_hat"], ["vehicle"]]
        micro, macro = compute_object_multilabel_f1(true_objs, pred_objs)
        self.assertAlmostEqual(micro, 6.0 / 7.0, places=4)
        self.assertGreater(macro, 0.7)


if __name__ == "__main__":
    unittest.main()
