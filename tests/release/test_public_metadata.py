from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]


def _public_metadata_files() -> list[Path]:
    model_files = [
        path
        for path in (REPO_ROOT / "paper_results" / "models").rglob("*")
        if path.is_file() and path.suffix in {".json", ".toml"}
    ]
    split_files = list((REPO_ROOT / "selex_data").glob("RAPT*/metadata/*.json"))
    return sorted(model_files + split_files)


@pytest.mark.parametrize(
    "metadata_path",
    _public_metadata_files(),
    ids=lambda path: path.relative_to(REPO_ROOT).as_posix(),
)
def test_public_metadata_does_not_expose_local_absolute_paths(metadata_path: Path) -> None:
    payload = metadata_path.read_text(encoding="utf-8")
    assert "/home/" not in payload
    assert "/Users/" not in payload


def _nested_strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _nested_strings(key)
            yield from _nested_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _nested_strings(item)


@pytest.mark.parametrize(
    "checkpoint_path",
    sorted((REPO_ROOT / "paper_results" / "models").rglob("*.pth")),
    ids=lambda path: path.relative_to(REPO_ROOT).as_posix(),
)
def test_public_checkpoints_do_not_embed_private_paths_or_credentials(
    checkpoint_path: Path,
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    strings = tuple(_nested_strings(checkpoint))

    assert not any("/home/" in value or "/Users/" in value for value in strings)
    assert not any(
        marker in value.upper()
        for value in strings
        for marker in ("AMPLIFY_TOKEN=", "PASSWORD=", "SECRET_KEY=")
    )
