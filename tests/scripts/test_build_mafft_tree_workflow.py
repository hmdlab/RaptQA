import json
import stat
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_stub_mafft(tmp_path: Path) -> Path:
    stub = tmp_path / "mafft_stub.py"
    stub.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "input_file = args[-1]\n"
        "tree_path = Path(input_file + '.tree')\n"
        "tree_path.write_text('(seq_0:0.1,seq_1:0.1);\\n', encoding='utf-8')\n"
        "with open(input_file, 'r', encoding='utf-8') as handle:\n"
        "    data = handle.read()\n"
        "print(data)\n",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    return stub


def test_build_mafft_tree_workflow(tmp_path: Path) -> None:
    fasta = tmp_path / "input.fa"
    fasta.write_text(
        ">seq_0\nACGU\n>seq_1\nUGCA\n",
        encoding="utf-8",
    )

    output_root = tmp_path / "artifacts"
    summary_path = tmp_path / "summary.json"
    stub = _make_stub_mafft(tmp_path)

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "cluster" / "build_mafft_tree_workflow.py"),
        "--input-fasta",
        str(fasta),
        "--output-root",
        str(output_root),
        "--mafft-bin",
        str(stub),
        "--threads",
        "2",
        "--cluster-k",
        "1",
        "--summary",
        str(summary_path),
    ]
    subprocess.run(cmd, check=True)

    alignment = output_root / "alignment.fasta"
    assert alignment.exists()
    content = alignment.read_text(encoding="utf-8")
    assert ">seq_0" in content and ">seq_1" in content

    tree_path = output_root / "input.fa.tree"
    assert tree_path.exists()

    clusters_dir = output_root / "clusters"
    summary_json = clusters_dir / "summary.json"
    assert summary_json.exists()
    cluster_summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert cluster_summary["k"] == 1
    assert cluster_summary["clusters"][0]["size"] == 2

    workflow_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert workflow_summary["mafft"]["exit_code"] == 0
    assert workflow_summary["cluster"]["exit_code"] == 0
    assert workflow_summary["cluster"]["summary"]["k"] == 1
