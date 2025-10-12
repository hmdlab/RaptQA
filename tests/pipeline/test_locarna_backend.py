from __future__ import annotations

from pathlib import Path
from unittest import mock

from selex_rbm.pipeline import ExecutionContext, StructureClusteringResult, get_msa_backend
from selex_rbm.pipeline.backends.locarna import LocarnaBackend
from selex_rbm.pipeline.msa_pipeline import StructureMSAPipeline
from selex_rbm.pipeline.backends.base import StructureMSAInput


def test_locarna_backend_placeholder(tmp_path: Path) -> None:
    backend = get_msa_backend("locarna")
    assert isinstance(backend, LocarnaBackend)

    alignment_path = tmp_path / "locarna" / "alignment.sto"

    def fake_run(cmd, check):  # type: ignore[no-untyped-def]
        alignment_path.parent.mkdir(parents=True, exist_ok=True)
        alignment_path.write_text("# STOCKHOLM 1.0\n//\n", encoding="utf-8")

    with mock.patch("subprocess.run", side_effect=fake_run):
        context = ExecutionContext(work_dir=tmp_path)
        pipeline = StructureMSAPipeline(backend_id="locarna")
        clustering = StructureClusteringResult(clusters={"cluster-0": ["SEQ1", "SEQ2"]})
        sequences = {"SEQ1": "AAAA", "SEQ2": "AAAU"}
        result = pipeline.run(clustering_result=clustering, context=context, sequences=sequences)

    assert "default" in result.alignments
    assert result.alignments["default"].exists()
