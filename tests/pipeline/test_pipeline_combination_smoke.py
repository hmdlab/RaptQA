from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from selex_rbm.pipeline import (
    ExecutionContext,
    structure_msa_to_feature_records,
)
from selex_rbm.pipeline.sequence_pipeline import SequenceClusteringPipeline
from selex_rbm.pipeline.structure_pipeline import StructureClusteringPipeline
from selex_rbm.pipeline.msa_pipeline import StructureMSAPipeline

_COMBINATIONS = [
    ("readcount_filter", "graphclust2", "locarna"),
    ("mmseqs", "graphclust2", "locarna"),
    ("complet_plus", "rnascclust", "mafft_xinsi"),
    ("mmseqs", "rnascclust", "linearturbo"),
]


@pytest.mark.parametrize("seq_backend, struct_backend, msa_backend", _COMBINATIONS)
def test_pipeline_combination_smoke(
    seq_backend: str, struct_backend: str, msa_backend: str, tmp_path: Path
) -> None:
    sequences = {
        "SEQ1": "AAAA",
        "SEQ2": "CCCC",
    }
    fasta = tmp_path / "input.fa"
    fasta.write_text(
        "\n".join([f">{sid}\n{seq}" for sid, seq in sequences.items()]),
        encoding="utf-8",
    )

    seq_context = ExecutionContext(work_dir=tmp_path / "seq")
    struct_context = ExecutionContext(work_dir=tmp_path / "struct")
    msa_context = ExecutionContext(work_dir=tmp_path / "msa", threads=2)

    cluster_assignments = {sid: "cluster-0" for sid in sequences}

    def fake_run(cmd, check, stdout=None, env=None):  # type: ignore[no-untyped-def]
        exe = Path(cmd[0]).name
        if exe == "mmseqs":
            cluster_path = seq_context.work_dir / "clusters" / "cluster.tsv"
            cluster_path.parent.mkdir(parents=True, exist_ok=True)
            content = "\n".join(f"{sid}\t{cluster_assignments[sid]}" for sid in sequences)
            cluster_path.write_text(content + "\n", encoding="utf-8")
            return
        if exe == "complet":
            cluster_path = seq_context.work_dir / "complet" / "clusters.tsv"
            cluster_path.parent.mkdir(parents=True, exist_ok=True)
            content = "\n".join(f"{sid}\t{cluster_assignments[sid]}" for sid in sequences)
            cluster_path.write_text(content + "\n", encoding="utf-8")
            return
        if exe == "graphclust2":
            out_path = struct_context.work_dir / "graphclust2" / "clusters.tsv"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                "\n".join(f"{sid}\t{cluster_assignments[sid]}" for sid in sequences) + "\n",
                encoding="utf-8",
            )
            return
        if exe == "rnascclust":
            out_path = struct_context.work_dir / "rnascclust" / "clusters.tsv"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                "\n".join(f"{sid}\t{cluster_assignments[sid]}" for sid in sequences) + "\n",
                encoding="utf-8",
            )
            return
        if exe == "locarna":
            alignment_path = msa_context.work_dir / "locarna" / "alignment.sto"
            alignment_path.parent.mkdir(parents=True, exist_ok=True)
            alignment_path.write_text(
                "# STOCKHOLM 1.0\n"
                + "\n".join(f"{sid} {sequences[sid]}" for sid in sequences)
                + "\n//\n",
                encoding="utf-8",
            )
            return
        if exe == "mafft":
            if "--treeout" in cmd:
                alignment = stdout
                if alignment is None:
                    raise AssertionError("mafft tree missing stdout handle")
                alignment.write(">SEQ1\nAAAA\n>SEQ2\nCCCC\n")
                fasta_path = Path(cmd[-1])
                tree_path = Path(str(fasta_path) + ".tree")
                tree_path.write_text("(SEQ1:0.1,SEQ2:0.1);\n", encoding="utf-8")
                return
            if "--xinsi" in cmd:
                if stdout is None:
                    raise AssertionError("mafft --xinsi missing stdout handle")
                stdout.write(">SEQ1\nAAAA\n>SEQ2\nCCCC\n")
                return
        if exe == "linear_turbo":
            if stdout is None:
                raise AssertionError("linear_turbo missing stdout handle")
            stdout.write(">SEQ1\nAAAA\n>SEQ2\nCCCC\n")
            return
        raise RuntimeError(f"Unexpected command: {cmd}")

    sequence_context_payload = None
    if seq_backend == "readcount_filter":
        sequence_context_payload = {
            "read_counts": {sid: 100.0 for sid in sequences},
            "target_unique_sequences": 10,
        }

    with mock.patch("subprocess.run", side_effect=fake_run):
        seq_pipeline = SequenceClusteringPipeline(backend_id=seq_backend)
        struct_pipeline = StructureClusteringPipeline(backend_id=struct_backend)
        msa_pipeline = StructureMSAPipeline(backend_id=msa_backend)

        manifest = seq_pipeline.run(
            fasta_path=fasta,
            context=seq_context,
            sequence_context=sequence_context_payload,
        )
        struct_result = struct_pipeline.run(
            sequence_manifest=manifest,
            context=struct_context,
            sequences=sequences,
        )
        msa_result = msa_pipeline.run(
            clustering_result=struct_result,
            context=msa_context,
            sequences=sequences,
        )

    assert manifest.clusters
    assert struct_result.clusters
    assert msa_result.alignments

    feature_records = structure_msa_to_feature_records(
        clustering=struct_result,
        msa_result=msa_result,
        sequences=sequences,
    )
    assert set(feature_records) == set(sequences)
    for seq_id, record in feature_records.items():
        assert record.msa is not None
        assert record.msa.shape[0] == len(sequences[seq_id])
        assert record.msa_mask is not None
