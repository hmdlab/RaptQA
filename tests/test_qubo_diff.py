from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from selex_rbm.analysis.qubo_diff import compare_qubo_runs


def _write_qubo_csv(path: Path, rows: list[list[str]]) -> None:
    lines = [",".join(row) for row in rows]
    path.write_text("\n".join(lines))


class QuboDiffComparisonTest(unittest.TestCase):
    def test_compare_qubo_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            baseline_csv = tmp_path / "baseline.csv"
            candidate_csv = tmp_path / "candidate.csv"

            _write_qubo_csv(
                baseline_csv,
                [
                    ["", "1", "2", "3"],
                    ["objective", "-7", "-6", "-5"],
                    ["sequence", "AAAA", "AAAC", "AAAG"],
                    ["dist1", "0", "1", "2"],
                    ["dist2", "0", "2", "3"],
                    ["orig_rank1", "10", "20", "30"],
                    ["orig_rank2", "100", "200", "300"],
                ],
            )

            _write_qubo_csv(
                candidate_csv,
                [
                    ["", "1", "2", "3", "4"],
                    ["objective", "-10", "-9", "-8", "-7"],
                    ["sequence", "AAAA", "CCCC", "GGGG", "AAAT"],
                    ["dist1", "0", "4", "5", "6"],
                    ["dist2", "1", "4", "5", "6"],
                    ["orig_rank1", "15", "25", "35", "45"],
                    ["orig_rank2", "105", "205", "305", "405"],
                ],
            )

            result = compare_qubo_runs(
                baseline_csv,
                candidate_csv,
                top_thresholds=(1, 2, 3),
                hamming_top=2,
            )

            self.assertEqual(result.baseline.solution_count, 3)
            self.assertEqual(result.candidate.solution_count, 4)
            self.assertEqual(result.baseline.objective.median, -6.0)
            self.assertEqual(result.candidate.objective.min, -10.0)
            self.assertEqual(result.overlaps[0].overlap_count, 1)
            self.assertEqual(result.overlaps[1].overlap_count, 1)

            baseline_to_candidate = result.hamming[0]
            self.assertEqual(baseline_to_candidate.top_n, 2)
            self.assertEqual(baseline_to_candidate.min_distance, 0)
            self.assertTrue(np.isclose(baseline_to_candidate.median_distance, 0.5))
            self.assertEqual(baseline_to_candidate.max_distance, 1)

            candidate_to_baseline = result.hamming[1]
            self.assertEqual(candidate_to_baseline.top_n, 2)
            self.assertEqual(candidate_to_baseline.min_distance, 0)
            self.assertTrue(np.isclose(candidate_to_baseline.median_distance, 1.5))
            self.assertEqual(candidate_to_baseline.max_distance, 3)

            payload = result.to_dict()
            json.dumps(payload, ensure_ascii=False)
            self.assertEqual(payload["objective_delta"]["median"], -2.5)
