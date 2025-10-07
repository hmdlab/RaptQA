from __future__ import annotations

from pathlib import Path
from unittest import mock

from selex_rbm.pipeline import ExecutionContext, StructureClusteringResult, get_msa_backend
from selex_rbm.pipeline.backends.linearturbo import LinearTurboFoldBackend
from selex_rbm.pipeline.msa_pipeline import StructureMSAPipeline


def test_linear_turbo_backend_placeholder(tmp_path: Path) -> None:
    backend = get_msa_backend("linearturbo")
    assert isinstance(backend, LinearTurboFoldBackend)

    alignment_path = tmp_path / "linearturbo" / "cluster-0_aln.fa"

    def fake_run(cmd, check, stdout):  # type: ignore[no-untyped-def]
        alignment_path.parent.mkdir(parents=True, exist_ok=True)
        stdout.write(">SEQ1\nAAAA\n")

    with mock.patch("subprocess.run", side_effect=fake_run):
        context = ExecutionContext(work_dir=tmp_path)
        pipeline = StructureMSAPipeline(backend_id="linearturbo")
        clustering = StructureClusteringResult(clusters={"cluster-0": ["SEQ1"]})
        sequences = {"SEQ1": "AAAA"}
        result = pipeline.run(clustering_result=clustering, context=context, sequences=sequences)

    assert "cluster-0" in result.alignments
    assert result.alignments["cluster-0"].exists()
