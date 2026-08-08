from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from selex_rbm.analysis.hidden_units import (
    HiddenUnitDiagnostics,
    HiddenUnitPlotConfig,
    run_from_config,
    run_hidden_unit_plots,
)


class HiddenUnitDiagnosticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

        self.data_dir = self.base / "counts"
        self.data_dir.mkdir()
        csv_path = self.data_dir / "toy_1R.csv"
        rows = [
            ("ACGU", 10),
            ("UGCA", 7),
            ("AAAA", 4),
            ("CCCC", 2),
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Aptamer_sequence", "read_counts"])
            writer.writerows(rows)

        self.ckpt_dir = self.base / "checkpoints"
        self.ckpt_dir.mkdir()
        checkpoint_path = self.ckpt_dir / "checkpoint_epoch_3.pth"

        weights = torch.zeros((4, 4, 2), dtype=torch.float32)
        weights[0, 0, 0] = 0.8
        weights[1, 1, 0] = -0.6
        weights[2, 2, 1] = 1.1
        weights[3, 3, 1] = -0.3
        visible_bias = torch.zeros((4, 4), dtype=torch.float32)
        hidden_bias = torch.tensor([0.2, -0.4], dtype=torch.float32)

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

    def test_hidden_unit_diagnostics_outputs_expected_files(self) -> None:
        cfg = HiddenUnitPlotConfig(
            data_dir=self.data_dir,
            checkpoint_dir=self.ckpt_dir,
            epoch=3,
            beta_index=0,
            output_dir=self.base / "diagnostics",
            max_units=2,
        )

        diagnostics = run_from_config(cfg)
        self.assertIsInstance(diagnostics, HiddenUnitDiagnostics)
        self.assertTrue(diagnostics.output_dir.is_dir())
        self.assertTrue(diagnostics.stats_csv.exists())
        self.assertTrue(diagnostics.summary_json.exists())
        self.assertEqual(len(diagnostics.figure_paths), 2)
        for path in diagnostics.figure_paths:
            self.assertTrue(path.exists())

        df = pd.read_csv(diagnostics.stats_csv)
        self.assertListEqual(
            sorted(df.columns.tolist()),
            sorted(
                [
                    "unit_index",
                    "beta_index",
                    "weight_norm",
                    "weight_mean",
                    "weight_std",
                    "bias",
                    "mean_activation",
                    "delta_energy",
                    "information_content",
                ]
            ),
        )
        self.assertEqual(diagnostics.stats_csv.parent, diagnostics.output_dir)

    def test_legacy_shim_returns_path(self) -> None:
        cfg = HiddenUnitPlotConfig(
            data_dir=self.data_dir,
            checkpoint_dir=self.ckpt_dir,
            epoch=3,
            output_dir=self.base / "shim",
            max_units=1,
        )
        out_dir = run_hidden_unit_plots(cfg)
        self.assertIsInstance(out_dir, Path)
        self.assertTrue(out_dir.exists())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
