from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from selex_rbm.analysis.contribution import (
    ContributionAnalyzer,
    QuboContributionConfig,
)


class ContributionAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.base_path = Path(self.tmpdir.name)

        self.ckpt_dir = self.base_path / "checkpoints"
        self.ckpt_dir.mkdir()
        self.checkpoint_path = self.ckpt_dir / "checkpoint_epoch_7.pth"

        weights = torch.zeros((3, 4, 2), dtype=torch.float32)
        weights[0, 0, 0] = 1.2
        weights[1, 1, 0] = 0.8
        weights[2, 2, 0] = -0.5
        weights[0, 3, 1] = 0.4
        weights[2, 3, 1] = 1.1

        visible_bias = torch.zeros((3, 4), dtype=torch.float32)
        hidden_bias = torch.tensor([0.1, -0.2], dtype=torch.float32)

        torch.save(
            {
                "model_state_dict": {
                    "rbm.W": weights,
                    "rbm.b_v": visible_bias,
                    "rbm.b_h": hidden_bias,
                }
            },
            self.checkpoint_path,
        )

    def _base_config(
        self, sequences: list[str], output_dir: Path | None = None
    ) -> QuboContributionConfig:
        return QuboContributionConfig(
            data_dir=self.base_path,
            checkpoint_dir=self.ckpt_dir,
            epoch=7,
            sequences=sequences,
            output_dir=output_dir,
            csv_encoding="utf-8",
            plot_dpi=72,
            normalise_t_to_u=True,
        )

    def test_analysis_generates_csv_and_logos(self) -> None:
        out_dir = self.base_path / "analysis_out"
        cfg = self._base_config(["ACG", "uuu", "NNN"], output_dir=out_dir)
        analyzer = ContributionAnalyzer(cfg)

        result = analyzer.run()

        self.assertEqual(result.output_dir, out_dir)
        self.assertTrue(result.output_dir.is_dir())
        self.assertTrue(result.csv_path.is_file())
        self.assertTrue(result.logo_dir.is_dir())
        self.assertEqual(len(result.records), 2)
        self.assertEqual(result.records[0].sequence, "ACG")
        self.assertEqual(result.records[1].sequence, "UUU")

        df = pd.read_csv(result.csv_path)
        self.assertIn("sequence", df.columns)
        self.assertIn("unit_idx", df.columns)
        self.assertSetEqual(set(df["sequence"]), {"ACG", "UUU"})

        logos = sorted(p.name for p in result.logo_dir.glob("*.png"))
        expected_logos = []
        for seq_idx, record in enumerate(result.records, start=1):
            for unit_idx, contrib in enumerate(record.contributions):
                if contrib > 0:
                    expected_logos.append(f"seq{seq_idx}_unit{unit_idx:03d}.png")
        self.assertListEqual(logos, sorted(expected_logos))

    def test_invalid_sequences_raise(self) -> None:
        cfg = self._base_config(["NNN", "XXX"], output_dir=self.base_path / "bad_out")
        analyzer = ContributionAnalyzer(cfg)
        with self.assertRaises(ValueError):
            analyzer.run()


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
