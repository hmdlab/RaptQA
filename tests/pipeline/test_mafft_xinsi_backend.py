from __future__ import annotations

from pathlib import Path
from unittest import mock

from selex_rbm.pipeline import ExecutionContext, StructureClusteringResult, get_msa_backend
from selex_rbm.pipeline.backends.mafft_xinsi import MafftXinsiBackend
from selex_rbm.pipeline.msa_pipeline import StructureMSAPipeline


def test_mafft_xinsi_backend_placeholder(tmp_path: Path) -> None:
    backend = get_msa_backend("mafft_xinsi")
    assert isinstance(backend, MafftXinsiBackend)

    alignment_path = tmp_path / "mafft_xinsi" / "alignment.fa"

    def fake_run(cmd, check, stdout):  # type: ignore[no-untyped-def]
        alignment_path.parent.mkdir(parents=True, exist_ok=True)
        stdout.write(">SEQ1\nAAAA\n>SEQ2\nAAAU\n")

    with mock.patch("subprocess.run", side_effect=fake_run):
        context = ExecutionContext(work_dir=tmp_path)
        pipeline = StructureMSAPipeline(backend_id="mafft_xinsi")
        clustering = StructureClusteringResult(clusters={"cluster-0": ["SEQ1", "SEQ2"]})
        sequences = {"SEQ1": "AAAA", "SEQ2": "AAAU"}
        result = pipeline.run(clustering_result=clustering, context=context, sequences=sequences)

    assert "cluster-0" in result.alignments
    assert result.alignments["cluster-0"].exists()
