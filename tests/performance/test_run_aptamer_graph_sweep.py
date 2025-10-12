import json
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


@pytest.fixture()
def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _write_stub_runner(tmp_path: Path) -> Path:
    script = tmp_path / "aptamer_runner_stub.py"
    script_lines = [
        "#!/usr/bin/env python3",
        "import argparse",
        "import sys",
        "import time",
        "from pathlib import Path",
        "",
        "def main(argv):",
        "    parser = argparse.ArgumentParser()",
        "    parser.add_argument(\"command\")",
        "    parser.add_argument(\"struct_fasta\")",
        "    parser.add_argument('-t', '--edge-type', required=True)",
        "    parser.add_argument('-e', '--edit', type=int, required=True)",
        "    parser.add_argument('-d', '--tree', type=int, required=True)",
        "    parser.add_argument('-o', '--output', required=True)",
        "    args, _extra = parser.parse_known_args(argv)",
        "",
        "    if args.command != 'create-graph':",
        "        raise SystemExit(2)",
        "",
        "    output = Path(args.output)",
        "    output.parent.mkdir(parents=True, exist_ok=True)",
        "",
        "    node_count = 3 + len(args.edge_type)",
        "    edge_count = args.edit * args.tree",
        "",
        "    time.sleep(0.01)",
        "",
        "    with output.open('w', encoding='utf-8') as handle:",
        "        handle.write('<?xml version=\"1.0\"?>\\n')",
        "        handle.write('<graph xmlns=\"http://www.cs.rpi.edu/XGMML\">\\n')",
        "        for idx in range(node_count):",
        "            handle.write(f'  <node id=\"n{idx}\" label=\"n{idx}\">\\n')",
        "            handle.write('    <att type=\"string\" name=\"sequence\" value=\"ACGU\"/>\\n')",
        "            handle.write('    <att type=\"string\" name=\"structure\" value=\"(((.\"/>\\n')",
        "            handle.write('  </node>\\n')",
        "        for idx in range(edge_count):",
        "            handle.write(f'  <edge source=\"n0\" target=\"n1\" label=\"n0 to n1\">\\n')",
        "            handle.write('    <att type=\"integer\" name=\"editDistance\" value=\"1\"/>\\n')",
        "            handle.write('    <att type=\"integer\" name=\"treeDistance\" value=\"1\"/>\\n')",
        "            handle.write('  </edge>\\n')",
        "        handle.write('</graph>\\n')",
        "",
        "    return 0",
        "",
        "if __name__ == '__main__':",
        "    raise SystemExit(main(sys.argv[1:]))",
        "",
    ]
    script.write_text("\n".join(script_lines), encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_graph_sweep_creates_expected_outputs(tmp_path: Path, repo_root: Path) -> None:
    struct_fasta = tmp_path / "dataset" / "toy.fa.struct.fa"
    struct_fasta.parent.mkdir(parents=True)
    struct_fasta.write_text(
        ">toy\nACGU\n(((\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / "out"
    metrics_path = tmp_path / "metrics" / "summary.json"

    stub_runner = _write_stub_runner(tmp_path)

    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "performance" / "run_aptamer_graph_sweep.py"),
        "--struct-fasta",
        str(struct_fasta),
        "--output-dir",
        str(output_dir),
        "--runner",
        str(stub_runner),
        "--edge-types",
        "both",
        "edit",
        "--edit-dists",
        "2",
        "5",
        "--tree-dists",
        "3",
        "--metrics-output",
        str(metrics_path),
    ]

    subprocess.run(cmd, check=True)

    assert metrics_path.exists()
    data = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert data["struct_fasta"] == str(struct_fasta.resolve())
    results = data["results"]
    assert len(results) == 4

    sample = results[0]
    assert sample["edge_type"] in {"both", "edit"}
    assert sample["node_count"] == 3 + len(sample["edge_type"])
    assert sample["edge_count"] == sample["edit_distance"] * sample["tree_distance"]
    assert set(sample["node_attributes"]) >= {"sequence", "structure"}
    assert set(sample["edge_attributes"]) >= {"editDistance", "treeDistance"}

    for entry in results:
        graph_file = Path(entry["output_path"])
        assert graph_file.exists()
        stdout_log = Path(entry["stdout_log"])
        stderr_log = Path(entry["stderr_log"])
        assert stdout_log.exists()
        assert stderr_log.exists()
        # Stub runner emits no stderr, the log should therefore be empty.
        assert stderr_log.read_text(encoding="utf-8") == ""
