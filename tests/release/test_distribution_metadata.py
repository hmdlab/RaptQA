from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
import sys
import tarfile
import tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]


def _constraint_versions() -> dict[str, str]:
    constraints = REPO_ROOT / "constraints" / "paper-recorded.txt"
    parsed: dict[str, str] = {}
    for raw_line in constraints.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name, version = line.split("==", maxsplit=1)
        parsed[name] = version
    return parsed


def test_paper_benchmark_extra_names_imported_distributions_without_fake_pins() -> None:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert project["project"]["optional-dependencies"]["paper-benchmarks"] == [
        "dimod",
        "dwave-neal",
        "ptemcee",
    ]
    assert "Pyfjsvda" not in str(project)


def test_torch_minimum_excludes_weights_only_rce_affected_releases() -> None:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert "torch>=2.6" in project["project"]["dependencies"]
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "GHSA-53q9-r3pm-6pq6" in readme


def test_recorded_constraints_are_backed_by_release_metadata() -> None:
    expected = {
        "numpy": "2.3.2",
        "pandas": "2.3.1",
        "scipy": "1.15.3",
        "torch": "2.7.1+cu126",
    }
    assert _constraint_versions() == expected

    for dataset in ("RAPT1", "RAPT3", "RAPT4"):
        metadata_path = (
            REPO_ROOT / "paper_results" / "models" / dataset / "multi_beta" / "run_metadata.json"
        )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["python_version"].startswith("3.11.3 ")
        assert metadata["torch_version"] == expected["torch"]

    ablation_manifest = json.loads(
        (REPO_ROOT / "paper_results/source_data/ablation/evaluator/manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert {
        name: ablation_manifest["environment"][name]
        for name in ("numpy", "pandas", "scipy", "torch")
    } == expected


def test_third_party_inventory_covers_noncore_imports_and_executables() -> None:
    inventory = (REPO_ROOT / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")

    required_markers = {
        "Pyfjsvda": "not available from the Python Package Index",
        "dimod": "Apache-2.0",
        "dwave-neal": "imported `neal` module",
        "ptemcee": "archived and unmaintained",
        "CapR": "MIT",
        "SRA Toolkit": "NCBI public-domain notice",
        "emf2svg-conv": "GPL-2.0-only",
        "rsvg-convert": "LGPL-2.1-or-later",
    }
    for tool, context in required_markers.items():
        assert tool in inventory
        assert context in inventory


def _sdist_members(tmp_path: Path) -> set[str]:
    subprocess.run(
        [sys.executable, "-m", "build", "--sdist", "--outdir", str(tmp_path)],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    archives = list(tmp_path.glob("raptqa-*.tar.gz"))
    assert len(archives) == 1
    with tarfile.open(archives[0], "r:gz") as archive:
        members = {
            PurePosixPath(member.name).relative_to(PurePosixPath(member.name).parts[0]).as_posix()
            for member in archive.getmembers()
            if member.isfile()
        }
    return members


def test_sdist_contains_documented_quickstart_without_study_data(tmp_path: Path) -> None:
    members = _sdist_members(tmp_path)

    required = {
        "README.md",
        "THIRD_PARTY_LICENSES.md",
        "constraints/README.md",
        "constraints/paper-recorded.txt",
        "docs/README.md",
        "docs/REPRODUCTION.md",
        "config/README.md",
        "config/reference/eval_toy.toml",
        "config/reference/qubo_toy.toml",
        "config/tests/toy_smoke.toml",
        "scripts/download_raw_data.sh",
        "scripts/analysis/compare_sqbm_classical_samplers.py",
        "scripts/manuscript_original/extract_experimental_figures.py",
        "tests/run_smoke_suite.py",
        "selex_data/toy_data_10/metadata/split_info.json",
        "selex_data/toy_data_10/processed/counts/6R.csv",
        "selex_data/toy_data_10/raw/fastq/6R.fastq",
        "selex_data/RAPT1/README.md",
        "selex_data/RAPT3/README.md",
        "selex_data/RAPT4/README.md",
        "paper_results/README.md",
    }
    assert required <= members

    assert not any(member.endswith((".pt", ".pth")) for member in members)
    assert not any(
        member.startswith("paper_results/") and member != "paper_results/README.md"
        for member in members
    )
    for dataset in ("RAPT1", "RAPT3", "RAPT4"):
        assert not any(
            member.startswith(f"selex_data/{dataset}/")
            and member != f"selex_data/{dataset}/README.md"
            for member in members
        )

    markdown_sources = {
        member
        for member in members
        if member == "README.md"
        or member in {"THIRD_PARTY_LICENSES.md", "DATA_LICENSE.md"}
        or member.startswith(("docs/", "constraints/"))
        or member
        in {
            "config/README.md",
            "paper_results/README.md",
            "selex_data/RAPT1/README.md",
            "selex_data/RAPT3/README.md",
            "selex_data/RAPT4/README.md",
        }
    }
    link_pattern = re.compile(r"\[[^]]+\]\(([^)]+)\)")
    for source in sorted(markdown_sources):
        payload = (REPO_ROOT / source).read_text(encoding="utf-8")
        for target in link_pattern.findall(payload):
            target_path = target.split("#", maxsplit=1)[0]
            if not target_path or "://" in target_path or target_path.startswith("mailto:"):
                continue
            resolved = (PurePosixPath(source).parent / target_path).as_posix()
            normalized = posixpath.normpath(resolved)
            assert normalized in members, f"broken sdist link: {source} -> {target}"
