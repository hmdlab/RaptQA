from __future__ import annotations

from pathlib import Path
from unittest import mock

from selex_rbm.pipeline import ExecutionContext
from selex_rbm.pipeline.sequence_pipeline import SequenceClusteringPipeline
from selex_rbm.pipeline.structure_pipeline import StructureClusteringPipeline
from selex_rbm.pipeline.msa_pipeline import StructureMSAPipeline


def test_full_pipeline_smoke(tmp_path: Path) -> None:
    seq_context = ExecutionContext(work_dir=tmp_path / "seq")
    struct_context = ExecutionContext(work_dir=tmp_path / "struct")
    msa_context = ExecutionContext(work_dir=tmp_path / "msa")

    fasta = tmp_path / "input.fa"
    fasta.write_text(">SEQ1\nAAAA\n", encoding="utf-8")

    def fake_run(cmd, check, stdout=None, env=None):  # type: ignore[no-untyped-def]
        if cmd[0] == "mmseqs":
            cluster_path = seq_context.work_dir / "clusters" / "cluster.tsv"
            cluster_path.parent.mkdir(parents=True, exist_ok=True)
            cluster_path.write_text("SEQ1\tSEQ1\n", encoding="utf-8")
        elif cmd[0] == "graphclust2":
            output_dir = Path(cmd[cmd.index("--output") + 1])
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "clusters.tsv").write_text("SEQ1\tcluster-0\n", encoding="utf-8")
        elif cmd[0] == "locarna":
            alignment_path = msa_context.work_dir / "locarna" / "alignment.sto"
            alignment_path.parent.mkdir(parents=True, exist_ok=True)
            alignment_path.write_text("# STOCKHOLM 1.0\nSEQ1\tAAAA\n//\n", encoding="utf-8")
        else:
            raise RuntimeError(f"unexpected command {cmd}")

    with mock.patch("subprocess.run", side_effect=fake_run):
        seq_pipeline = SequenceClusteringPipeline(backend_id="mmseqs")
        struct_pipeline = StructureClusteringPipeline(backend_id="graphclust2")
        msa_pipeline = StructureMSAPipeline(backend_id="locarna")

        manifest = seq_pipeline.run(fasta_path=fasta, context=seq_context)
        struct = struct_pipeline.run(
            sequence_manifest=manifest,
            context=struct_context,
            sequences={"SEQ1": "AAAA"},
        )
        result = msa_pipeline.run(
            clustering_result=struct,
            context=msa_context,
            sequences={"SEQ1": "AAAA"},
        )

    assert manifest.clusters == {"SEQ1": "SEQ1"}
    assert struct.clusters == {"cluster-0": ["SEQ1"]}
    assert len(result.alignments) >= 1
    any_path = next(iter(result.alignments.values()))
    assert any_path.exists()
