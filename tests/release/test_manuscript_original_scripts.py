from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_ROOT = REPO_ROOT / "scripts" / "manuscript_original"
ARCHIVED_SCRIPTS = (
    "generate_beta_overlay.py",
    "generate_paper_figures.py",
    "generate_rapt1_figures.py",
    "generate_per_sequence_model_scatter.py",
    "generate_model_comparison_figure.py",
    "build_figure_source_audit.py",
    "aggregate_solver_280.py",
    "plot_spr_main_figure.py",
    "extract_experimental_figures.py",
)


def test_minimal_original_manuscript_script_set_is_archived() -> None:
    assert {path.name for path in ARCHIVE_ROOT.glob("*.py") if path.name != "__init__.py"} == set(
        ARCHIVED_SCRIPTS
    )
    readme = (ARCHIVE_ROOT / "README.md").read_text(encoding="utf-8")
    for script in ARCHIVED_SCRIPTS:
        assert f"`{script}`" in readme
    assert "byte-identical" not in readme
    assert "Type-42" in readme
    assert "not self-contained" in readme


@pytest.mark.parametrize("script_name", ARCHIVED_SCRIPTS)
def test_archived_manuscript_script_imports(script_name: str) -> None:
    command = [
        sys.executable,
        "-c",
        (
            "import importlib,sys; "
            f"sys.path.insert(0, {str(ARCHIVE_ROOT)!r}); "
            f"importlib.import_module({Path(script_name).stem!r})"
        ),
    ]
    subprocess.run(command, cwd=REPO_ROOT, check=True)


@pytest.mark.parametrize("script_name", ARCHIVED_SCRIPTS)
def test_archived_manuscript_script_has_nonexecuting_help(script_name: str) -> None:
    result = subprocess.run(
        [sys.executable, str(ARCHIVE_ROOT / script_name), "--help"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "usage:" in result.stdout.lower()


def test_archived_manuscript_scripts_have_no_private_absolute_paths() -> None:
    source_files = [ARCHIVE_ROOT / "README.md", *ARCHIVE_ROOT.glob("*.py")]
    for path in source_files:
        payload = path.read_bytes()
        assert b"/home/" not in payload, path
        assert b"/Users/" not in payload, path
        assert b"C:\\Users\\" not in payload, path


def test_archived_spr_script_renders_current_main_and_supplementary_figures(
    tmp_path: Path,
) -> None:
    subprocess.run(
        [
            sys.executable,
            str(ARCHIVE_ROOT / "plot_spr_main_figure.py"),
            "--source-csv",
            str(REPO_ROOT / "paper_results/source_data/spr/candidate_source_data.csv"),
            "--output-dir",
            str(tmp_path),
        ],
        cwd=REPO_ROOT,
        check=True,
    )

    outputs = {path.name: path.stat().st_size for path in tmp_path.glob("*.pdf")}
    assert set(outputs) == {"fig_spr_main.pdf", "fig_spr_tg2_supp.pdf"}
    assert all(size > 0 for size in outputs.values())
