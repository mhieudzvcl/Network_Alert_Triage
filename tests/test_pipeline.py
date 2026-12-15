# -*- coding: utf-8 -*-
"""
Unit & Integration Tests for Project B3 (Alert Clustering & Prioritization).
Kiểm thử tự động toàn bộ các module cốt lõi trước khi báo cáo Checkpoint.
"""

import sys
import unittest
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data_generator.alert_generator import AlertGenerator
from src.data_generator.fault_scenarios import get_all_scenario_names
from src.pipeline import AlertPipeline, PipelineConfig


class TestAlertPipelineB3(unittest.TestCase):
    """Kiểm thử end-to-end cho hệ thống B3."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.generator = AlertGenerator(seed=42, noise_ratio=0.15)
        cls.sample_df = cls.generator.generate_single_scenario(get_all_scenario_names()[0])
        cls.benchmark_df = cls.generator.generate_full_benchmark()

    def test_scenarios_available(self) -> None:
        names = get_all_scenario_names()
        self.assertGreaterEqual(len(names), 10)

    def test_single_scenario_generation(self) -> None:
        self.assertGreater(len(self.sample_df), 20)
        self.assertIn("ground_truth_incident_id", self.sample_df.columns)
        self.assertEqual(int(self.sample_df["is_root_cause"].sum()), 1)

    def test_full_comparison_pipeline(self) -> None:
        # Use TF-IDF fallback inside offline test if HF cache is unreachable,
        # or full SentenceTransformer when available.
        config = PipelineConfig(llm_provider="mock", alpha=0.40)
        pipeline = AlertPipeline(config)
        # Force TF-IDF if running in offline sandbox without HF cache
        try:
            report = pipeline.run_full_comparison(self.sample_df)
        except OSError:
            pipeline.preprocessor.use_sentence_transformer = False
            report = pipeline.run_full_comparison(self.sample_df)

        self.assertIn("proposed_system", report)
        self.assertIn("baseline_rulebased", report)
        self.assertIn("baseline_tfidf", report)

        prop_metrics = report["proposed_system"]["clustering_metrics"]
        self.assertIsNotNone(prop_metrics)
        self.assertGreater(prop_metrics["alert_reduction_rate"], 50.0)
        self.assertGreaterEqual(prop_metrics["incident_recall"], 0.8)

        # Verify LLM mock generated incident analyses
        incidents = report["proposed_system"]["incidents"]
        self.assertGreater(len(incidents), 0)
        self.assertIn(incidents[0]["priority"], ["P1", "P2", "P3", "P4"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
