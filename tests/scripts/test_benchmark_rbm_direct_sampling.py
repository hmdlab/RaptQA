"""Characterization and provenance tests for direct RBM sampling."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "analysis" / "benchmark_rbm_direct_sampling.py"
ANNEALING_MODULE = ROOT / "selex_rbm" / "sampling" / "annealing.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("benchmark_rbm_direct_sampling", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_tracker_and_scoring_legacy_semantics_are_characterized() -> None:
    script = _load_script()
    params = SimpleNamespace(
        sequence_length=2,
        visible_bias=np.asarray([[1.0, 0.0, -1.0, 0.5], [0.0, 2.0, 0.5, -0.5]]),
        hidden_bias=np.asarray([-0.25, 0.5]),
        weights=np.asarray(
            [
                [[0.5, -0.5], [0.0, 0.0], [1.0, 0.5], [-1.0, 1.0]],
                [[0.0, 0.5], [1.0, -1.0], [-0.5, 0.0], [0.25, 0.25]],
            ]
        ),
    )
    indices = np.asarray([0, 1])
    samples = np.eye(4, dtype=np.float64)[np.asarray([[0, 1], [2, 3]])]
    assert script._score_indices(params, indices) == pytest.approx(-4.25)
    assert script._score_batch_vectorized(params, samples).tolist() == pytest.approx([-4.25, -0.75])

    tracker = script.TopKTracker(k=2)
    tracker.update(samples, params)
    tracker.update(samples[:1], params)
    assert tracker.total_seen == 3
    assert tracker.ranked() == [("AC", -4.25), ("GU", -0.75)]
    assert tracker.metrics() == {
        "n_unique": 2,
        "total_seen": 3,
        "E@1": -4.25,
        "E@10": None,
        "E@200": None,
        "mean_top200": -2.5,
    }


def _args(parser: argparse.ArgumentParser, checkpoint: Path, output_dir: Path):
    return parser.parse_args(
        [
            "--checkpoint",
            str(checkpoint),
            "--dataset",
            "RAPT3",
            "--method",
            "sa",
            "--beta-mult",
            "10",
            "--wall-seconds",
            "10000",
            "--device",
            "cuda:0",
            "--output-dir",
            str(output_dir),
        ]
    )


def test_seeded_cli_is_backward_compatible_and_repeatable(tmp_path: Path) -> None:
    script = _load_script()
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"checkpoint")
    parser = script._build_parser()
    args = _args(parser, checkpoint, tmp_path / "run")
    assert args.seed == 20260220

    script.seed_everything(args.seed)
    first_numpy = np.random.random(4)
    first_torch = torch.rand(4)
    script.seed_everything(args.seed)
    assert np.random.random(4) == pytest.approx(first_numpy)
    assert torch.rand(4) == pytest.approx(first_torch)

    explicit = parser.parse_args(
        [
            "--checkpoint",
            str(checkpoint),
            "--dataset",
            "RAPT4",
            "--method",
            "pt",
            "--beta-mult",
            "1",
            "--seed",
            "7",
            "--output-dir",
            str(tmp_path / "explicit"),
        ]
    )
    assert explicit.seed == 7

    tg2 = parser.parse_args(
        [
            "--checkpoint",
            str(checkpoint),
            "--dataset",
            "RAPT1",
            "--method",
            "sa",
            "--beta-mult",
            "10",
            "--output-dir",
            str(tmp_path / "tg2"),
        ]
    )
    assert tg2.dataset == "RAPT1"


def test_manifest_records_inputs_settings_status_and_full_precision_top200(
    tmp_path: Path,
) -> None:
    script = _load_script()
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"checkpoint")
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    args = _args(script._build_parser(), checkpoint, output_dir)

    manifest_path = script.start_run_manifest(
        args=args,
        resolved_device="cuda:0",
        started_at="2026-07-14T00:00:00Z",
    )
    running = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert running["status"] == "running"
    assert running["started_at"] == "2026-07-14T00:00:00Z"
    assert running["completed_at"] is None
    assert running["seed"] == 20260220
    assert running["resolved_device"] == "cuda:0"
    assert running["input_artifacts"]["checkpoint"]["sha256"] == script.sha256_file(checkpoint)
    assert running["input_artifacts"]["script"]["sha256"] == script.sha256_file(SCRIPT)
    assert running["input_artifacts"]["annealing_module"]["sha256"] == script.sha256_file(
        ANNEALING_MODULE
    )
    assert running["settings"]["wall_seconds"] == 10000.0
    assert running["settings"]["method"] == "sa"
    assert running["settings"]["beta_mult"] == 10.0
    assert running["settings"]["temperature_scaling"] == "both_conditionals"

    energies = [-22.6575123456789 + index * 0.001 for index in range(200)]
    top200 = [[f"sequence{index:03d}", energy] for index, energy in enumerate(energies)]
    top_path = output_dir / "top200.json"
    top_path.write_text(json.dumps(top200, indent=2) + "\n", encoding="utf-8")
    result_path = output_dir / "benchmark_result.json"
    result_path.write_text(
        json.dumps(
            {
                "dataset": "RAPT3",
                "method": "sa",
                "beta_mult": 10.0,
                "checkpoint": str(checkpoint),
                "wall_seconds": 10000.0,
                "e_only": True,
                "metrics": {
                    "n_unique": 200,
                    "E@1": energies[0],
                    "E@10": energies[9],
                    "E@200": energies[199],
                    "mean_top200": float(np.mean(energies)),
                    "elapsed_s": 10000.1,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    completed = script.finish_run_manifest(
        manifest_path=manifest_path,
        status="completed",
        completed_at="2026-07-14T03:00:00Z",
        result_path=result_path,
        top200_path=top_path,
    )
    assert completed["status"] == "completed"
    assert completed["completed_at"] == "2026-07-14T03:00:00Z"
    assert completed["validation"]["status"] == "passed"
    assert completed["validation"]["top200_full_precision"] is True
    assert completed["validation"]["top200_sorted_unique"] is True
    assert completed["output_artifacts"]["top200"]["sha256"] == script.sha256_file(top_path)
    assert json.loads(top_path.read_text(encoding="utf-8"))[0][1] == energies[0]
