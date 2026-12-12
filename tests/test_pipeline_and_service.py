"""End-to-end smoke tests for dataset generation, benchmark runner, inference service, and optional FastAPI."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from semantic_vlm.app.service import AuditInferenceService
from semantic_vlm.data.dataset import build_synthetic_audit_dataset, load_jsonl_split


class TestEndToEndPipeline(unittest.TestCase):
    def test_synthetic_dataset_and_benchmark_and_service(self) -> None:
        from run_benchmark import run_benchmark

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            splits = build_synthetic_audit_dataset(
                output_dir=data_dir, n_train=16, n_val=16, n_test=20, seed=7
            )
            self.assertEqual(len(load_jsonl_split(splits["test"])), 20)

            cfg_data = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
            cfg_data["data"]["train_file"] = str(splits["train"])
            cfg_data["data"]["val_file"] = str(splits["val"])
            cfg_data["data"]["test_file"] = str(splits["test"])
            cfg_data["outputs"]["results_dir"] = str(tmp_path / "results")
            cfg_data["outputs"]["plots_dir"] = str(tmp_path / "plots")
            cfg_path = tmp_path / "cfg.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

            report = run_benchmark(config_path=cfg_path, backend="mock")
            # dummy_base_rate + zero_shot + siglip_only + fusion_calibrated + lora = 5
            self.assertEqual(len(report["clean_reports"]), 5)
            methods = [r["method"] for r in report["clean_reports"]]
            self.assertIn("dummy_base_rate", methods)
            self.assertGreater(len(report["robustness_reports"]), 0)
            for plot_path in report["plots"].values():
                if plot_path:
                    self.assertTrue(Path(plot_path).exists())

            # Test shared inference service across all 3 methods + bidirectional stress test
            svc = AuditInferenceService(
                backend="mock",
                config_path=cfg_path,
                calibrator_path=tmp_path / "results" / "calibrator.json",
            )
            sample = load_jsonl_split(splits["test"])[0]
            img = sample.load_image()
            for method in ("zero_shot", "fusion_calibrated", "lora"):
                pred, proc_img = svc.analyze(img, method=method, perturbation="clean")
                self.assertEqual(proc_img.size, img.size)
                self.assertGreaterEqual(pred.effective_hazard_prob, 0.0)
                self.assertLessEqual(pred.effective_hazard_prob, 1.0)

            for attack in ("typo_fn_bypass", "typo_fp_inject"):
                outcome, pert_img = svc.stress_test(
                    img, method="zero_shot", perturbation=attack
                )
                self.assertEqual(pert_img.size, img.size)
                self.assertEqual(outcome.perturbation, attack)

            # Optional FastAPI test when fastapi + httpx are installed
            if importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"):
                from fastapi.testclient import TestClient
                from semantic_vlm.app.api import create_app

                app = create_app(service=svc)
                client = TestClient(app)
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get("/models").status_code, 200)


if __name__ == "__main__":
    unittest.main()
