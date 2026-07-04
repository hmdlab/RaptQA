from __future__ import annotations

from pathlib import Path
from unittest import mock

from selex_rbm.pipeline import ExecutionContext
from selex_rbm.pipeline.sequence_pipeline import SequenceClusteringPipeline
from selex_rbm.pipeline.backends.adapters import ClusterManifest


def test_sequence_pipeline_with_mmseqs(tmp_path: Path) -> None:
    fasta = tmp_path / "input.fa"
    fasta.write_text(">SEQ1\nAAAA\n>SEQ2\nAAAA\n", encoding="utf-8")

    cluster_tsv = tmp_path / "clusters" / "cluster.tsv"

    def fake_run(cmd, check):  # type: ignore[no-untyped-def]
        cluster_tsv.parent.mkdir(parents=True, exist_ok=True)
        cluster_tsv.write_text("SEQ1\tSEQ1\nSEQ2\tSEQ1\n", encoding="utf-8")

    with mock.patch("subprocess.run", side_effect=fake_run):
        pipeline = SequenceClusteringPipeline(backend_id="mmseqs")
        context = ExecutionContext(work_dir=tmp_path)
        manifest = pipeline.run(fasta_path=fasta, context=context)

    assert isinstance(manifest, ClusterManifest)
    assert manifest.clusters == {"SEQ1": "SEQ1", "SEQ2": "SEQ1"}
    assert manifest.backend == "mmseqs"


def test_sequence_pipeline_with_readcount_filter(tmp_path: Path) -> None:
    fasta = tmp_path / "input.fa"
    fasta.write_text(">SEQ1\nAAAA\n>SEQ2\nCCCC\n", encoding="utf-8")

    pipeline = SequenceClusteringPipeline(backend_id="readcount_filter")
    context = ExecutionContext(work_dir=tmp_path)
    sequence_context = {
        "read_counts": {"SEQ1": 500.0, "SEQ2": 200.0},
        "target_unique_sequences": 1,
        "min_read_count": 10.0,
    }

    manifest = pipeline.run(
        fasta_path=fasta,
        context=context,
        sequence_context=sequence_context,
    )

    assert isinstance(manifest, ClusterManifest)
    assert set(manifest.clusters.keys()) == {"SEQ1"}
    assert manifest.clusters["SEQ1"] == "filtered"
    assert manifest.backend == "readcount_filter"
