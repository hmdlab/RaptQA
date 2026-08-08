from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from selex_rbm.analysis.energy_vs_enrichment import (
    DEFAULT_FORWARD,
    EnergyVsEnrichmentConfig,
    EnergyVsEnrichmentResult,
    _trim_sequence,
    run_from_config,
)


def _write_fastq(path: Path, forward: str, reverse: str, motifs: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for idx, motif in enumerate(motifs):
            dna_seq = f"{forward}{motif}{reverse}".replace("U", "T")
            fh.write(f"@seq{idx}\n")
            fh.write(f"{dna_seq}\n")
            fh.write("+\n")
            fh.write("I" * len(dna_seq) + "\n")


class EnergyVsEnrichmentPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.fastq_dir = self.base / "fastq"
        self.checkpoint_dir = self.base / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _create_checkpoint(self, epoch: int, seq_length: int) -> None:
        weights = torch.zeros((seq_length, 4, 2), dtype=torch.float32)
        weights[0, 0, 0] = 1.0  # position 0, base A
        weights[1, 2, 0] = 0.5  # position 1, base G
        weights[2, 1, 1] = 1.0  # position 2, base C
        weights[3, 3, 1] = -0.8  # position 3, base U

        visible_bias = torch.zeros((seq_length, 4), dtype=torch.float32)
        hidden_bias = torch.tensor([0.2, 0.1], dtype=torch.float32)

        checkpoint = {
            "model_state_dict": {
                "rbm.W": weights,
                "rbm.b_v": visible_bias,
                "rbm.b_h": hidden_bias,
            }
        }
        ckpt_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pth"
        torch.save(checkpoint, ckpt_path)

    def test_default_forward_anchor_is_canonical_36_nt_substring(self) -> None:
        anchor = "AAUACGACUCACUAUAGGGAGAACUUCGACCAGAAG"

        self.assertEqual(DEFAULT_FORWARD, anchor)
        self.assertEqual(len(DEFAULT_FORWARD), 36)
        self.assertEqual(
            _trim_sequence(
                "G" + anchor + "ACGU" + "UAUGUGCGCAUACAUGGAUCCUC",
                DEFAULT_FORWARD,
                "UAUGUGCGCAUACAUGGAUCCUC",
                4,
            ),
            "ACGU",
        )

    def test_pipeline_generates_expected_outputs(self) -> None:
        forward = "AAA"
        reverse = "GGG"
        seq_length = 4
        epoch = 5

        motifs_prev = ["ACGU", "UGCA", "UGCA"]
        motifs_final = ["ACGU", "ACGU", "UGCA", "UGCA"]
        _write_fastq(self.fastq_dir / "7R.fastq", forward, reverse, motifs_prev)
        _write_fastq(self.fastq_dir / "8R.fastq", forward, reverse, motifs_final)

        split_path = self.base / "split_info.json"
        split_payload = {"train_seqs": ["ACGU"], "test_seqs": ["UGCA"]}
        split_path.write_text(json.dumps(split_payload), encoding="utf-8")

        self._create_checkpoint(epoch=epoch, seq_length=seq_length)

        cfg = EnergyVsEnrichmentConfig(
            data_dir=self.base,
            checkpoint_dir=self.checkpoint_dir,
            epoch=epoch,
            final_round=8,
            prev_round=7,
            split_json=split_path,
            fastq_dir=self.fastq_dir,
            seq_length=seq_length,
            forward_primer=forward,
            reverse_primer=reverse,
            batch_size=4,
            min_read_count_prev=1,
            min_read_count_final=1,
            output_dir=self.base / "energy_outputs",
            csv_encoding="utf-8",
        )

        result = run_from_config(cfg)
        self.assertIsInstance(result, EnergyVsEnrichmentResult)
        self.assertTrue(result.output_dir.is_dir())
        self.assertTrue(result.merged_csv.exists())
        self.assertTrue(result.stats_csv.exists())
        for path in result.plot_paths.values():
            self.assertTrue(path.exists())

        df = pd.read_csv(result.merged_csv)
        self.assertSetEqual(set(df["split"]), {"Train", "Test"})
        self.assertIn("log10_readcount", df.columns)
        self.assertIn("log10_enrichment", df.columns)

        stats_df = pd.read_csv(result.stats_csv)
        self.assertIn("split", stats_df.columns)
        self.assertIn("target", stats_df.columns)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
