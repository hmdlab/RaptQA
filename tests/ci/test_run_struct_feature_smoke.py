from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.ci.run_struct_feature_smoke import run_smoke
from scripts.performance.struct_feature_benchmark_report import _slugify_tag


@pytest.fixture
def tmp_note(tmp_path: Path) -> Path:
    note = tmp_path / "benchmark.md"
    note.write_text("", encoding="utf-8")
    return note


def test_run_smoke_uses_slugify(tmp_path: Path, monkeypatch, tmp_note: Path) -> None:
    config = tmp_path / "toy.toml"
    config.write_text("[dummy]", encoding="utf-8")
    output_dir = tmp_path / "benchmarks"
    cache_root = tmp_path / "cache"
    cache_root.mkdir()

    created = {}

    def fake_run(cmd, check, capture_output, text):
        assert cmd[0] == "python"
        tag = cmd[cmd.index("--tag") + 1]
        slug = _slugify_tag(tag)
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        summaries = {
            out_dir / f"{slug}_struct_on.json": {"elapsed_seconds": 1.0},
            out_dir / f"{slug}_struct_off.json": {"elapsed_seconds": 0.4},
        }
        for path, payload in summaries.items():
            path.write_text(json.dumps(payload), encoding="utf-8")
        note_path = Path(cmd[cmd.index("--note") + 1])
        note_path.write_text("# note", encoding="utf-8")
        created["slug"] = slug
        return SimpleNamespace(stdout="ok", stderr="", returncode=0)

    monkeypatch.setattr("scripts.ci.run_struct_feature_smoke.run", fake_run)

    run_smoke(
        config=config,
        note=tmp_note,
        output_dir=output_dir,
        cache_root=cache_root,
        struct_features="sequence,per_base,msa",
        parallel_backend="thread",
        parallel_workers=2,
        tag="Struct Feature Smoke – CI",
    )

    slug = created["slug"]
    on_path = output_dir / f"{slug}_struct_on.json"
    off_path = output_dir / f"{slug}_struct_off.json"
    assert on_path.exists()
    assert off_path.exists()
    assert json.loads(on_path.read_text()) == {"elapsed_seconds": 1.0}
    assert json.loads(off_path.read_text()) == {"elapsed_seconds": 0.4}
