import json
import stat
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_stub_mafft(tmp_path: Path) -> Path:
    stub = tmp_path / "mafft_stub.py"
    stub.write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path

args = sys.argv[1:]
input_path = Path(args[-1]).resolve()
data = input_path.read_text(encoding='utf-8')
sys.stdout.write(data)
sys.stderr.write('stub log\\n')
""",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    return stub


def test_build_msa_from_relation(tmp_path: Path) -> None:
    relation = {
        "1": {
            "representative_id": "cluster_1_size_2",
            "cluster_size": 2,
            "members": [
                {"header": "seq_1", "sequence": "ACGU"},
                {"header": "seq_2", "sequence": "UGCA"},
            ],
        },
        "2": {
            "representative_id": "cluster_2_size_1",
            "cluster_size": 1,
            "members": [
                {"header": "seq_3", "sequence": "GGGG"},
            ],
        },
    }
    relation_path = tmp_path / "relation.json"
    relation_path.write_text(json.dumps(relation), encoding="utf-8")

    stub_mafft = _make_stub_mafft(tmp_path)

    output_root = tmp_path / "output"
    summary_path = tmp_path / "msa_summary.json"
    metadata_root = tmp_path / "metadata"

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "preprocess" / "build_msa_from_relation.py"),
        "--relation-json",
        str(relation_path),
        "--output-root",
        str(output_root),
        "--mafft-bin",
        str(stub_mafft),
        "--threads",
        "1",
        "--max-workers",
        "1",
        "--summary",
        str(summary_path),
        "--metadata-root",
        str(metadata_root),
    ]
    subprocess.run(cmd, check=True)

    cluster_fasta = output_root / "cluster_fastas" / "relation" / "cluster_1.fasta"
    assert cluster_fasta.exists()
    align_path = output_root / "msa" / "relation" / "cluster_1" / "alignment.fasta"
    assert align_path.exists()
    assert "ACGU" in align_path.read_text(encoding="utf-8")

    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["results"]
    metadata_files = list(metadata_root.rglob("*.json"))
    assert metadata_files
