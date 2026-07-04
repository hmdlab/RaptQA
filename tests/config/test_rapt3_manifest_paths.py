from __future__ import annotations

from pathlib import Path

from selex_rbm.training.config import load_training_config


REFERENCE_MANIFEST = Path("./artifacts/raptr3/mafft_clusters_manifest.json")


def _assert_manifest(cfg_path: str) -> None:
    cfg = load_training_config(cfg_path)
    manifest_path = Path(cfg.runtime.struct_features.msa_tools.manifest)
    if not manifest_path.is_absolute():
        manifest_path = Path.cwd() / manifest_path
    assert manifest_path.exists(), "manifest file should exist on disk"
    assert REFERENCE_MANIFEST.exists(), "reference manifest should exist"
    assert manifest_path.samefile(REFERENCE_MANIFEST.resolve())


def test_reference_manifest_points_to_mafft_clusters() -> None:
    _assert_manifest("config/reference/rapt3_temperature_dependent.toml")


def test_smoke_manifest_points_to_mafft_clusters() -> None:
    _assert_manifest("config/tests/rapt3_struct_msa_smoke.toml")
