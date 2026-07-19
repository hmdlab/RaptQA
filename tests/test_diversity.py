from __future__ import annotations

import csv
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from selex_rbm.analysis.diversity import (
    SequenceDiversityConfig,
    SequenceDiversityResult,
    load_diversity_config,
    run_diversity_analysis,
    run_from_config,
)


class DiversityAnalyticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.csv_path = self.base / "qubo_solutions.csv"
        with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["", "1", "2", "3"])
            writer.writerow(["objective", -0.5, -0.4, -0.3])
            writer.writerow(["sequence", "ACGU", "UGCA", "CCCC"])

    def _run_config(self) -> SequenceDiversityResult:
        cfg = SequenceDiversityConfig(
            input_csv_path=self.csv_path,
            output_dir=self.base / "diversity",
            max_sequences=3,
        )
        return run_from_config(cfg)

    def test_run_from_config_produces_outputs(self) -> None:
        result = self._run_config()
        self.assertIsInstance(result, SequenceDiversityResult)
        self.assertTrue(result.output_dir.is_dir())
        self.assertTrue(result.summary_json.exists())
        self.assertTrue(result.pairwise_csv.exists())
        for path in result.figure_paths.values():
            self.assertTrue(path.exists())
        self.assertEqual(len(result.sequences), 3)
        self.assertEqual(result.distance_matrix.shape, (3, 3))
        self.assertTrue(np.allclose(result.distance_matrix.diagonal(), 0.0))

    def test_pairwise_csv_preserves_sequences_distances_and_energies(self) -> None:
        result = self._run_config()

        with result.pairwise_csv.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))

        self.assertEqual(
            rows,
            [
                {
                    "seq_a": "ACGU",
                    "seq_b": "UGCA",
                    "distance": "4.0",
                    "energy_a": "-0.5",
                    "energy_b": "-0.4",
                },
                {
                    "seq_a": "ACGU",
                    "seq_b": "CCCC",
                    "distance": "3.0",
                    "energy_a": "-0.5",
                    "energy_b": "-0.3",
                },
                {
                    "seq_a": "UGCA",
                    "seq_b": "CCCC",
                    "distance": "3.0",
                    "energy_a": "-0.4",
                    "energy_b": "-0.3",
                },
            ],
        )

    def test_cli_helper_returns_path(self) -> None:
        cfg = SequenceDiversityConfig(input_csv_path=self.csv_path)
        out_path = run_diversity_analysis(cfg)
        self.assertTrue(Path(out_path).exists())

    def test_clustered_heatmap_does_not_emit_cluster_warning(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self._run_config()
        cluster_warnings = [w for w in caught if w.category.__name__ == "ClusterWarning"]
        self.assertFalse(cluster_warnings)

    def test_config_loader(self) -> None:
        toml_path = self.base / "diversity.toml"
        toml_path.write_text(
            """
input_csv_path = "qubo_solutions.csv"
output_file_prefix = "foo"
max_sequences = 2
copy_csv_to_output = false
""",
            encoding="utf-8",
        )
        cfg = load_diversity_config(toml_path)
        self.assertEqual(cfg.input_csv_path, Path("qubo_solutions.csv"))
        self.assertEqual(cfg.output_file_prefix, "foo")
        self.assertFalse(cfg.copy_csv_to_output)
        self.assertEqual(cfg.max_sequences, 2)

    def test_run_from_config_handles_missing_sequences(self) -> None:
        csv_path = self.base / "missing_sequences.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["", "1", "2", "3"])
            writer.writerow(["objective", -0.5, -0.4, -0.3])
            writer.writerow(["sequence", "ACGU", "", "UGCA"])

        cfg = SequenceDiversityConfig(
            input_csv_path=csv_path,
            output_dir=self.base / "diversity_missing",
            max_sequences=3,
        )

        result = run_from_config(cfg)

        self.assertEqual(result.sequences, ["ACGU", "UGCA"])
        self.assertEqual(len(result.energies), 2)
        self.assertEqual(result.distance_matrix.shape, (2, 2))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
