import json
import stat
import subprocess
import sys
from pathlib import Path


def _make_stub_mafft(tmp_path: Path) -> Path:
    stub = tmp_path / "mafft_stub.py"
    stub.write_text(
        "#!/usr/bin/env python3\n"
        "import sys, time\n"
        "args = sys.argv[1:]\n"
        "input_file = args[-1]\n"
        "with open(input_file, 'r', encoding='utf-8') as handle:\n"
        "    data = handle.read()\n"
        "time.sleep(0.01)\n"
        "print(data)\n",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    return stub


def test_run_mafft_on_clusters(tmp_path: Path):
    input_root = tmp_path / "input"
    assignment_dir = input_root / "runA"
    assignment_dir.mkdir(parents=True)
    (assignment_dir / "cluster_0.fasta").write_text(
        ">seq_0\nACGU\n>seq_1\nUGCA\n",
        encoding="utf-8",
    )
    (assignment_dir / "cluster_1.fasta").write_text(
        ">seq_2\nGGGG\n",
        encoding="utf-8",
    )

    output_root = tmp_path / "out"
    metadata_root = tmp_path / "meta"
    summary_path = tmp_path / "summary.json"

    stub = _make_stub_mafft(tmp_path)

    cmd = [
        sys.executable,
        str(
            Path(__file__).resolve().parents[2]
            / "scripts"
            / "preprocess"
            / "run_mafft_on_clusters.py"
        ),
        "--input-root",
        str(input_root),
        "--output-root",
        str(output_root),
        "--metadata-root",
        str(metadata_root),
        "--mafft-bin",
        str(stub),
        "--threads",
        "1",
        "--max-workers",
        "1",
        "--summary",
        str(summary_path),
    ]
    subprocess.run(cmd, check=True)

    alignment = output_root / "runA" / "cluster_0" / "alignment.fasta"
    assert alignment.exists()
    content = alignment.read_text(encoding="utf-8")
    assert ">seq_0" in content

    metadata_file = metadata_root / "runA" / "cluster_0.json"
    data = json.loads(metadata_file.read_text(encoding="utf-8"))
    assert data["status"] == "ok"
    sanitized = Path(data["sanitized_input"])
    assert sanitized.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert len(summary["results"]) == 2
