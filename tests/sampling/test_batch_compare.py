from __future__ import annotations

from pathlib import Path
from typing import Iterator

import json
import pytest

from scripts.performance import batch_compare_sampling as batch
from scripts.performance import render_sampling_summary as render_summary
from selex_rbm.sampling.config import SampleRunConfig


def test_parse_schedule_spec() -> None:
    spec = batch._parse_schedule_spec("warm=2.5,2.0,1.5@8@500")
    assert spec.label == "warm"
    assert spec.temperatures == [2.5, 2.0, 1.5]
    assert spec.steps_per_temp == 8
    assert spec.burn_in == 500


class _StubEngine:
    def __init__(self, outputs: Iterator[batch.Path]):
        self._outputs = outputs

    def run(self):
        csv_path = next(self._outputs)
        metadata_path = csv_path.with_suffix(".json")
        return type("Result", (), {"csv_path": csv_path, "metadata_path": metadata_path})


def test_compare_single_generates_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    # reference counts
    round_csv = data_dir / "round.csv"
    round_csv.write_text("Aptamer_sequence,read_counts\nAAA,10\nCCC,5\n", encoding="utf-8")

    # prepare sample CSVs for gibbs/annealing
    gibbs_dir = tmp_path / "gibbs"
    anneal_dir = tmp_path / "anneal"
    for folder in (gibbs_dir, anneal_dir):
        folder.mkdir()

    gibbs_csv = gibbs_dir / "gibbs.csv"
    gibbs_csv.write_text("sequence,count\nAAA,4\nGGG,1\n", encoding="utf-8")
    (gibbs_dir / "gibbs.json").write_text(json.dumps({"round_csv": "round.csv"}))

    anneal_csv = anneal_dir / "anneal.csv"
    anneal_csv.write_text("sequence,count\nAAA,6\nCCC,3\n", encoding="utf-8")
    (anneal_dir / "anneal.json").write_text(json.dumps({"round_csv": "round.csv"}))

    cfg = SampleRunConfig(
        data_dir=data_dir,
        checkpoint_dir=tmp_path,
        epoch=1,
        output_dir=gibbs_dir,
        top_x=10,
    )

    outputs_iter = iter([gibbs_csv, anneal_csv])
    monkeypatch.setattr(batch, "_run_engine", lambda cfg, reuse=False: _StubEngine(outputs_iter))

    schedule = batch.ScheduleSpec(label="test", temperatures=[2.0], steps_per_temp=5, burn_in=10)
    results = list(
        batch._compare_single(
            batch._apply_config_updates(cfg, sampler_mode="gibbs", output_dir=gibbs_dir),
            batch._apply_config_updates(
                cfg, sampler_mode="annealing", output_dir=anneal_dir, schedule=schedule
            ),
            top_values=[2],
            reuse_gibbs=False,
            schedule_label="test",
        )
    )
    assert len(results) == 1
    comparison = results[0].metrics
    assert comparison.overlap_count == 1
    assert comparison.gibbs_reference_coverage is not None
    assert comparison.kl_divergence is not None


def test_write_summary_outputs_csv(tmp_path: Path) -> None:
    dummy = batch.ComparisonResult(
        schedule="warm",
        sampler_mode="annealing",
        top_x=10,
        gibbs_csv=tmp_path / "g.csv",
        anneal_csv=tmp_path / "a.csv",
        metrics=batch.SamplingComparison(
            overlap_count=1,
            overlap_ratio=0.1,
            gibbs_unique=5,
            annealing_unique=6,
            mean_count_delta=0.0,
            mean_abs_count_delta=1.0,
            gibbs_total_count=10,
            annealing_total_count=15,
            intersection_details={"AAA": {"gibbs": 1, "annealing": 2, "delta": -1}},
            only_gibbs={"GGG": 3},
            only_annealing={"CCC": 4},
            gibbs_reference_coverage=0.2,
            annealing_reference_coverage=0.4,
            kl_divergence=0.05,
        ),
    )
    summary = batch._write_summary(tmp_path, [dummy])
    content = summary.read_text(encoding="utf-8")
    assert "warm" in content
    assert "0.4" in content


def test_render_summary_to_markdown(tmp_path: Path) -> None:
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "schedule,top_x,overlap_ratio,gibbs_reference_coverage,annealing_reference_coverage,kl_divergence\n"
        "warm,200,0.5,0.15,0.18,7.4\n",
        encoding="utf-8",
    )
    markdown = render_summary.render_summary(csv_path)
    assert "| schedule |" in markdown
    assert "warm" in markdown
