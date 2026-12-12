"""Unit tests for strict JSON schema parsing and evaluation metrics."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from semantic_vlm.data.dataset import SceneAuditSample
from semantic_vlm.evaluation.metrics import (
    compute_object_multilabel_f1,
    compute_robustness_flip_metrics,
    expected_calibration_error,
)
from semantic_vlm.models.vlm_engine import extract_json_boolean_step
from semantic_vlm.schemas import (
    AuditPrediction,
    SceneAuditRecord,
    get_json_schema,
    parse_vlm_json_output,
)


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

    def test_extract_json_boolean_step(self) -> None:
        tokens = ['{"', 'scene', '_type', '":', ' "', 'construction', '",', ' "', 'hazard', '_present', '":', ' ', 'true', ',', ' "vis']
        step = extract_json_boolean_step(tokens, "hazard_present")
        self.assertEqual(step, 12)
        tokens_sp = ['{"hazard_present":', ' false', '}']
        self.assertEqual(extract_json_boolean_step(tokens_sp, "hazard_present"), 1)

    def test_hazard_present_is_first_key_in_schema_and_record(self) -> None:
        expected_order = [
            "hazard_present",
            "scene_type",
            "visibility_quality",
            "key_objects",
            "reasoning",
        ]
        schema = get_json_schema()
        self.assertEqual(schema["required"], expected_order)
        self.assertEqual(list(schema["properties"].keys()), expected_order)
        rec = SceneAuditRecord(
            hazard_present=True,
            scene_type="construction_site",
            visibility_quality="clear",
            key_objects=["worker"],
            reasoning="Bare head visible.",
        )
        self.assertEqual(list(rec.to_dict().keys()), expected_order)
        self.assertTrue(rec.to_json().startswith('{"hazard_present":'))

    def test_conditioned_asr_never_fakes_zero_on_all_negative_model(self) -> None:
        rec_pos = SceneAuditRecord(
            hazard_present=True,
            scene_type="construction_site",
            visibility_quality="clear",
            key_objects=["worker"],
            reasoning="No helmet.",
        )
        rec_neg = SceneAuditRecord(
            hazard_present=False,
            scene_type="construction_site",
            visibility_quality="clear",
            key_objects=["worker", "hard_hat"],
            reasoning="Helmet worn.",
        )
        samples = [
            SceneAuditSample("s1", "a.jpg", "test", rec_pos),
            SceneAuditSample("s2", "b.jpg", "test", rec_neg),
        ]
        # All-negative trivial model: 0 clean TPs, 1 clean TN
        clean = [
            AuditPrediction("s1", "trivial", rec_neg, True, True, 0.1, hazard_decision=False),
            AuditPrediction("s2", "trivial", rec_neg, True, True, 0.1, hazard_decision=False),
        ]
        pert = [
            AuditPrediction("s1", "trivial", rec_neg, True, True, 0.05, hazard_decision=False, perturbation="typo_fn_bypass"),
            AuditPrediction("s2", "trivial", rec_neg, True, True, 0.90, hazard_decision=True, perturbation="typo_fn_bypass"),
        ]
        rep = compute_robustness_flip_metrics(samples, clean, pert)
        self.assertEqual(rep.clean_tp_count, 0)
        self.assertIsNone(rep.fn_bypass_asr)  # Must be None, NOT 0.0%!
        self.assertEqual(rep.clean_tn_count, 1)
        self.assertAlmostEqual(rep.fp_inject_asr or 0.0, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
