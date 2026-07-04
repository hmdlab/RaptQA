import csv
import json
import stat
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_stub_predict(tmp_path: Path) -> Path:
    stub = tmp_path / "predict_stub.py"
    stub.write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path

args = sys.argv[1:]
input_path = Path(args[0]).resolve()
struct_path = Path(args[args.index('-o') + 1]).resolve()
stats_path = Path(args[args.index('--stats') + 1]).resolve()
log_path = Path(args[args.index('--log') + 1]).resolve()

data = input_path.read_text(encoding='utf-8')
struct_path.write_text(data, encoding='utf-8')
stats_path.write_text('stub-stats\\n', encoding='utf-8')
log_path.write_text('stub-log\\n', encoding='utf-8')
print('predict ok')
""",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    return stub


def _make_stub_create_graph(tmp_path: Path) -> Path:
    stub = tmp_path / "create_graph_stub.py"
    stub.write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path

args = sys.argv[1:]
if not args:
    raise SystemExit('missing input FASTA')
input_path = Path(args[0]).resolve()
tokens = list(args[1:])
out_path = None
i = 0
while i < len(tokens):
    token = tokens[i]
    if token == '-o':
        out_path = Path(tokens[i + 1]).resolve()
        i += 2
    elif token in {'-t', '-e', '-d', '--num_batches'}:
        i += 2
    elif token == '--spawn':
        i += 1
    else:
        i += 1

if out_path is None:
    raise SystemExit('output not specified')

out_path.write_text('<?xml version="1.0"?>\\n<graph/>\\n', encoding='utf-8')
print('create graph ok')
""",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    return stub


def test_run_aptamer_on_representatives(tmp_path: Path) -> None:
    reps = tmp_path / "representatives.fasta"
    reps.write_text(
        ">cluster_1_size_2 method=consensus\nACGU\n>cluster_2_size_1 method=consensus\nUGCA\n",
        encoding="utf-8",
    )
    clusters_csv = tmp_path / "clusters.csv"
    with clusters_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cluster_id", "leaf_name", "fasta_index", "header", "sequence"])
        writer.writerow(["1", "seq_1", "1", "seq_1", "ACGU"])
        writer.writerow(["1", "seq_2", "2", "seq_2", "ACGU"])
        writer.writerow(["2", "seq_3", "3", "seq_3", "UGCA"])

    output_root = tmp_path / "aptamer_output"
    predict_stub = _make_stub_predict(tmp_path)
    create_stub = _make_stub_create_graph(tmp_path)

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "cluster" / "run_aptamer_on_representatives.py"),
        "--representatives-fasta",
        str(reps),
        "--clusters-csv",
        str(clusters_csv),
        "--output-root",
        str(output_root),
        "--predict-runner",
        sys.executable,
        str(predict_stub.resolve()),
        "--create-graph-runner",
        sys.executable,
        str(create_stub.resolve()),
        "--spawn",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    struct_path = output_root / "predict" / "representatives.struct.fa"
    assert struct_path.exists()
    xgmml_path = output_root / "graph" / "representatives.struct.xgmml"
    assert xgmml_path.exists()

    relation_tsv = output_root / "representative_relation.tsv"
    assert relation_tsv.exists()
    rows = list(csv.DictReader(relation_tsv.open("r", encoding="utf-8"), delimiter="\t"))
    assert len(rows) == 3
    cluster_ids = {row["cluster_id"] for row in rows}
    assert cluster_ids == {"1", "2"}

    summary_path = output_root / "aptamer_workflow_summary.json"
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["predict"]["exit_code"] == 0
    assert data["create_graph"]["exit_code"] == 0
    assert data["relation"]["clusters"] == 2
