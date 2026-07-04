from __future__ import annotations

from pathlib import Path
from unittest import mock

from selex_rbm.pipeline import ExecutionContext
from selex_rbm.pipeline.sequence_pipeline import SequenceClusteringPipeline
from selex_rbm.pipeline.structure_pipeline import StructureClusteringPipeline


def _write_cluster_tsv(path: Path, mapping: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for query, target in mapping.items():
            handle.write(f"{query}\t{target}\n")


def _fake_run_factory(
    toy_clusters: dict[str, str], graph_clusters: dict[str, str], rnasc_clusters: dict[str, str]
):
    def _fake_run(cmd, check, stdout=None, env=None):  # type: ignore[no-untyped-def]
        exe = Path(cmd[0]).name
        if exe == "mmseqs":
            cluster_dir = Path(cmd[4])
            _write_cluster_tsv(cluster_dir / "cluster.tsv", toy_clusters)
            return
        if exe == "graphclust2":
            output_dir = Path(cmd[cmd.index("--output") + 1])
            _write_cluster_tsv(output_dir / "clusters.tsv", graph_clusters)
            return
        if exe == "rnascclust":
            output_dir = Path(cmd[cmd.index("--output") + 1])
            _write_cluster_tsv(output_dir / "clusters.tsv", rnasc_clusters)
            return
        raise RuntimeError(f"unexpected command {cmd}")

    return _fake_run


def test_structure_backends_toy_smoke(tmp_path: Path) -> None:
    fasta = tmp_path / "toy.fa"
    sequences = {
        "SEQ1": "AAAA",
        "SEQ2": "CCCC",
        "SEQ3": "GGGG",
    }
    fasta.write_text(
        "\n".join([f">{sid}\n{seq}" for sid, seq in sequences.items()]),
        encoding="utf-8",
    )

    toy_clusters = {"SEQ1": "SEQ1", "SEQ2": "SEQ2", "SEQ3": "SEQ1"}
    graph_clusters = {"SEQ1": "gc0", "SEQ3": "gc0", "SEQ2": "gc1"}
    rnasc_clusters = {"SEQ1": "rn0", "SEQ2": "rn1", "SEQ3": "rn0"}

    fake_run = _fake_run_factory(toy_clusters, graph_clusters, rnasc_clusters)

    seq_pipeline = SequenceClusteringPipeline(backend_id="mmseqs")
    graph_pipeline = StructureClusteringPipeline(backend_id="graphclust2")
    rnas_pipeline = StructureClusteringPipeline(backend_id="rnascclust")

    seq_context = ExecutionContext(work_dir=tmp_path / "seq", threads=1)
    graph_context = ExecutionContext(work_dir=tmp_path / "graph", threads=1)
    rnas_context = ExecutionContext(work_dir=tmp_path / "rnasc", threads=1)

    with mock.patch("subprocess.run", side_effect=fake_run):
        manifest = seq_pipeline.run(fasta_path=fasta, context=seq_context)
        graph_result = graph_pipeline.run(
            sequence_manifest=manifest,
            context=graph_context,
            sequences=sequences,
        )
        rnas_result = rnas_pipeline.run(
            sequence_manifest=manifest,
            context=rnas_context,
            fasta_path=fasta,
        )

    assert manifest.clusters == toy_clusters

    assert graph_result.clusters == {"gc0": ["SEQ1", "SEQ3"], "gc1": ["SEQ2"]}
    assert graph_result.metrics and graph_result.metrics["sequence_count"] == 3

    assert rnas_result.clusters == {"rn0": ["SEQ1", "SEQ3"], "rn1": ["SEQ2"]}
    assert rnas_result.metrics and rnas_result.metrics["sequence_count"] == 3

    # verify FASTA/manifest outputs were written
    graph_dir = graph_context.work_dir / "graphclust2"
    rnas_dir = rnas_context.work_dir / "rnascclust"
    assert (graph_dir / "graphclust_input.fasta").exists()
    assert (graph_dir / "sequence_manifest.tsv").exists()
    assert (rnas_dir / "rnascclust_input.fasta").exists()
    assert (rnas_dir / "sequence_manifest.tsv").exists()
