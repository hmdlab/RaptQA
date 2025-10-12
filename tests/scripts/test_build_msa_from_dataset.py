from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from scripts.preprocess import build_msa_from_dataset as build_module


@pytest.fixture
def tiny_dataset(tmp_path: Path) -> Path:
    data_dir = tmp_path / "counts"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "1R.csv"
    csv_path.write_text(
        "Aptamer_sequence,read_counts\n"
        "ACGU,10\n"
        "AUGU,8\n",
        encoding="utf-8",
    )
    return data_dir


@pytest.fixture
def large_dataset(tmp_path: Path) -> Path:
    data_dir = tmp_path / "counts_large"
    data_dir.mkdir(parents=True, exist_ok=True)
    lines = ["Aptamer_sequence,read_counts\n"]
    bases = ["ACGU", "AUGC", "AGCU", "AUCG", "ACGA"]
    for idx, seq in enumerate(bases):
        lines.append(f"{seq},{10 + idx}\n")
    (data_dir / "1R.csv").write_text("".join(lines), encoding="utf-8")
    return data_dir


def _run_main(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    full_argv = ["build_msa_from_dataset", *argv]
    monkeypatch.setattr(sys, "argv", full_argv)
    build_module.main()


def test_build_msa_from_dataset_identity_mode(
    tiny_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = tmp_path / "aln"
    log_root = tmp_path / "logs_identity"
    _run_main(
        monkeypatch,
        [
            "--data-dir",
            str(tiny_dataset),
            "--output-root",
            str(output_root),
            "--clusters",
            "2",
            "--max-per-cluster",
            "2",
            "--max-clusters",
            "1",
            "--identity",
            "--threads",
            "1",
            "--log-root",
            str(log_root),
            "--cluster-timeout",
            "60",
        ],
    )

    assert output_root.exists()

    cluster_dirs = list(output_root.rglob("result.aln"))
    assert cluster_dirs, "Expected at least one alignment file"

    for aln_path in cluster_dirs:
        content = aln_path.read_text(encoding="utf-8")
        assert "CLUSTAL" in content
        assert "seq_" in content
        reliability_path = aln_path.parent / "result.bmreliability"
        assert reliability_path.exists()
        rows = reliability_path.read_text(encoding="utf-8").strip().splitlines()
        assert rows, "Reliability file should not be empty"
        first_value = rows[0].split()[1]
        assert float(first_value) == pytest.approx(0.95)

    fasta_files = list(output_root.rglob("cluster.fa"))
    assert fasta_files

    run_dirs = sorted(log_root.iterdir())
    assert run_dirs, "Expected metrics directory"
    metrics_path = run_dirs[-1] / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["identity"] is True
    assert metrics["entries"], "metrics should include per-cluster entries"
    entry = metrics["entries"][0]
    assert entry["status"] == "ok"
    assert entry["tool"] == "identity"
    assert entry["runtime_seconds"] >= 0.0


def test_build_msa_from_dataset_mafft_mode(
    tiny_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = tmp_path / "aln_mafft"
    log_root = tmp_path / "logs_mafft"

    def _fake_mafft(fasta, results_dir, *, threads, mafft, mafft_mode):  # pragma: no cover
        results_dir.mkdir(parents=True, exist_ok=True)
        assert mafft_mode == "--xinsi"
        aln = results_dir / "result.aln"
        aln.write_text(
            "CLUSTAL W (1.83) multiple sequence alignment\n\n"
            "seq_0    ACGU\n"
            "seq_1    ACGU\n\n",
            encoding="utf-8",
        )
        rel = results_dir / "result.bmreliability"
        rel.write_text("1 0.95\n2 0.95\n3 0.95\n4 0.95\n", encoding="utf-8")

    monkeypatch.setattr(
        "scripts.preprocess.build_msa_from_dataset._run_mafft",
        _fake_mafft,
    )

    _run_main(
        monkeypatch,
        [
            "--data-dir",
            str(tiny_dataset),
            "--output-root",
            str(output_root),
            "--clusters",
            "2",
            "--max-per-cluster",
            "2",
            "--max-clusters",
            "1",
            "--threads",
            "1",
            "--mafft",
            str(Path("/usr/bin/mafft")),
            "--mafft-mode=--xinsi",
            "--log-root",
            str(log_root),
            "--cluster-timeout",
            "60",
        ],
    )

    alignment_files = list(output_root.rglob("result.aln"))
    assert alignment_files
    rel_files = list(output_root.rglob("result.bmreliability"))
    assert rel_files

    run_dirs = sorted(log_root.iterdir())
    assert run_dirs
    metrics_path = run_dirs[-1] / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["use_mafft"] is True
    assert metrics["identity"] is False
    entry = metrics["entries"][0]
    assert entry["tool"] == "mafft"
    assert entry["status"] == "ok"
    assert entry["runtime_seconds"] >= 0.0


def test_build_msa_from_dataset_mafft_respects_max_per_cluster(
    large_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = tmp_path / "aln_limit"
    log_root = tmp_path / "logs_limit"

    captured_counts: dict[str, int] = {}

    def _fake_mafft(fasta, results_dir, *, threads, mafft, mafft_mode):  # pragma: no cover
        fasta_text = Path(fasta).read_text(encoding="utf-8")
        captured_counts["count"] = fasta_text.count(">")
        results_dir.mkdir(parents=True, exist_ok=True)
        aln = results_dir / "result.aln"
        aln.write_text(
            "CLUSTAL W (1.83) multiple sequence alignment\n\n"
            "seq_0    ACGU\n"
            "seq_1    ACGU\n"
            "seq_2    ACGU\n\n",
            encoding="utf-8",
        )
        rel = results_dir / "result.bmreliability"
        rel.write_text("1 0.95\n2 0.95\n3 0.95\n4 0.95\n", encoding="utf-8")

    monkeypatch.setattr(
        "scripts.preprocess.build_msa_from_dataset._run_mafft",
        _fake_mafft,
    )

    _run_main(
        monkeypatch,
        [
            "--data-dir",
            str(large_dataset),
            "--output-root",
            str(output_root),
            "--clusters",
            "1",
            "--max-per-cluster",
            "3",
            "--threads",
            "1",
            "--mafft",
            str(Path("/usr/bin/mafft")),
            "--mafft-mode=--xinsi",
            "--log-root",
            str(log_root),
            "--cluster-timeout",
            "60",
        ],
    )

    assert captured_counts["count"] <= 3
    metrics_path = sorted(log_root.iterdir())[-1] / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    entry = metrics["entries"][0]
    assert entry["num_sequences"] <= 3
    assert entry["tool"] == "mafft"
