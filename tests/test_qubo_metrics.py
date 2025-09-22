from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from selex_rbm.analysis.qubo_metrics import (
    QuboMetricsConfig,
    QuboMetricsOutput,
    load_qubo_metrics_config,
    run_from_config,
    run_qubo_metrics_analysis,
)


class QuboMetricsPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

        # Prepare synthetic dataset CSV (single round)
        self.data_dir = self.base / "counts"
        self.data_dir.mkdir()
        csv_path = self.data_dir / "toy_1R.csv"
        rows = [
            ("sequence", "Aptamer_sequence"),
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Aptamer_sequence", "read_counts"])
            writer.writerow(["ACGU", 10])
            writer.writerow(["UGCA", 7])
            writer.writerow(["CCCC", 5])
            writer.writerow(["AAAA", 3])

        # Minimal checkpoint (SingleBetaRBM)
        self.ckpt_dir = self.base / "checkpoints"
        self.ckpt_dir.mkdir()
        checkpoint_path = self.ckpt_dir / "checkpoint_epoch_1.pth"
        weights = torch.zeros((4, 4, 2), dtype=torch.float32)
        weights[0, 0, 0] = 0.5
        weights[1, 1, 0] = -0.3
        weights[2, 2, 1] = 0.7
        weights[3, 3, 1] = -0.2
        visible_bias = torch.zeros((4, 4), dtype=torch.float32)
        hidden_bias = torch.tensor([0.1, -0.2], dtype=torch.float32)
        torch.save(
            {
                "model_state_dict": {
                    "rbm.W": weights,
                    "rbm.b_v": visible_bias,
                    "rbm.b_h": hidden_bias,
                }
            },
            checkpoint_path,
        )

        # Minimal QUBO solutions CSV
        qubo_csv = self.base / "qubo_solutions.csv"
        with qubo_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["", "1", "2", "3"])
            writer.writerow(["objective", -0.6, -0.5, -0.4])
            writer.writerow(["sequence", "ACGU", "UGCA", "CCCC"])
        self.qubo_csv = qubo_csv

    def test_pipeline_outputs(self) -> None:
        cfg = QuboMetricsConfig(
            csv_file_path=self.qubo_csv,
            checkpoint_path=self.ckpt_dir / "checkpoint_epoch_1.pth",
            data_dir=self.data_dir,
            seq_length=4,
            initial_round=1,
            final_round=1,
            output_dir=self.base / "metrics",
            num_random_seqs=5,
            batch_size=2,
            max_dataset_sequences=4,
        )

        result = run_from_config(cfg)
        self.assertIsInstance(result, QuboMetricsOutput)
        self.assertTrue(result.output_dir.is_dir())
        self.assertTrue(result.metrics_csv.exists())
        self.assertTrue(result.summary_json.exists())
        self.assertTrue(result.top_sequences_csv.exists())
        self.assertTrue(result.top_sequences_tex.exists())
        self.assertGreater(len(result.figure_paths), 0)
        for path in result.figure_paths.values():
            self.assertTrue(path.exists())

        df = pd.read_csv(result.metrics_csv)
        self.assertIn("energy", df.columns)
        self.assertIn("category", df.columns)

    def test_legacy_runner_returns_path(self) -> None:
        cfg = QuboMetricsConfig(
            csv_file_path=self.qubo_csv,
            checkpoint_path=self.ckpt_dir / "checkpoint_epoch_1.pth",
            data_dir=self.data_dir,
            seq_length=4,
            initial_round=1,
            final_round=1,
        )
        out_dir = run_qubo_metrics_analysis(cfg)
        self.assertTrue(Path(out_dir).exists())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
