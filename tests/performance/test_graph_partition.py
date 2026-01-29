import json
import subprocess
import sys
from pathlib import Path

import networkx as nx
import pytest

try:  # pragma: no cover - optional dependency check
    import leidenalg  # type: ignore

    HAS_LEIDEN = True
except ImportError:  # pragma: no cover - skip in environments without leidenalg
    HAS_LEIDEN = False


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.clustering.graph_partition import apply_min_cluster_size, load_xgmml_graph, run_louvain


@pytest.fixture()
def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@pytest.fixture()
def toy_xgmml(tmp_path: Path) -> Path:
    graph = nx.Graph()
    cluster_a = ["seq_0", "seq_1", "seq_2"]
    cluster_b = ["seq_100", "seq_101", "seq_102"]
    graph.add_nodes_from((node, {"label": node}) for node in cluster_a + cluster_b)
    for u, v in zip(cluster_a, cluster_a[1:]):
        graph.add_edge(u, v, editDistance=4, treeDistance=10)
    for u, v in zip(cluster_b, cluster_b[1:]):
        graph.add_edge(u, v, editDistance=4, treeDistance=10)

    xgmml = tmp_path / "toy.xgmml"
    with xgmml.open("w", encoding="utf-8") as handle:
        handle.write('<?xml version="1.0"?>\n')
        handle.write('<graph xmlns="http://www.cs.rpi.edu/XGMML">\n')
        for node, data in graph.nodes(data=True):
            handle.write(f'  <node id="{node}" label="{data.get("label", node)}">\n')
            handle.write('    <att type="integer" name="size" value="1"/>\n')
            handle.write('    <att type="string" name="sequence" value="ACGU"/>\n')
            handle.write('    <att type="string" name="structure" value="(((."/>\n')
            handle.write("  </node>\n")
        for u, v, attrs in graph.edges(data=True):
            handle.write(f'  <edge source="{u}" target="{v}" label="{u} to {v}">\n')
            handle.write(
                f'    <att type="integer" name="editDistance" value="{attrs["editDistance"]}"/>\n'
            )
            handle.write(
                f'    <att type="integer" name="treeDistance" value="{attrs["treeDistance"]}"/>\n'
            )
            handle.write("  </edge>\n")
        handle.write("</graph>\n")
    return xgmml


def test_load_graph_and_louvain_partition(toy_xgmml: Path) -> None:
    graph = load_xgmml_graph(toy_xgmml)
    result = run_louvain(graph, resolution=1.0, seed=42, weight_attr=None)
    assert result.assignments["seq_0"] == result.assignments["seq_2"]
    assert result.assignments["seq_100"] == result.assignments["seq_102"]
    assert result.assignments["seq_0"] != result.assignments["seq_100"]


def test_min_cluster_size_relabels_small_clusters() -> None:
    assignments = {"a": 0, "b": 0, "c": 1}
    remapped = apply_min_cluster_size(assignments, min_size=2)
    assert remapped == {"a": 0, "b": 0, "c": -1}


@pytest.mark.parametrize(
    "algorithm",
    [
        "louvain",
        pytest.param(
            "leiden", marks=pytest.mark.skipif(not HAS_LEIDEN, reason="leidenalg unavailable")
        ),
    ],
)
def test_cli_roundtrip(tmp_path: Path, repo_root: Path, toy_xgmml: Path, algorithm: str) -> None:
    output_tsv = tmp_path / "clusters.tsv"
    summary_json = tmp_path / "summary.json"
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "clustering" / "graph_partition.py"),
        "--xgmml",
        str(toy_xgmml),
        "--output",
        str(output_tsv),
        "--summary",
        str(summary_json),
        "--algorithm",
        algorithm,
        "--seed",
        "42",
    ]
    subprocess.run(cmd, check=True)

    lines = output_tsv.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "node_id\tlabel\tcluster_id"
    assert len(lines) == 7  # header + 6 nodes

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["algorithm"] == algorithm
    assert summary["num_nodes"] == 6
    assert summary["num_edges"] == 4


def test_evaluate_partition_stability_cli(tmp_path: Path, repo_root: Path) -> None:
    assignment_a = tmp_path / "clusters_a.tsv"
    assignment_b = tmp_path / "clusters_b.tsv"

    header = "node_id\tlabel\tcluster_id\n"
    rows_a = [
        "seq_0\tseq_0\t0\n",
        "seq_1\tseq_1\t0\n",
        "seq_2\tseq_2\t1\n",
    ]
    rows_b = [
        "seq_0\tseq_0\t0\n",
        "seq_1\tseq_1\t1\n",
        "seq_2\tseq_2\t1\n",
    ]
    assignment_a.write_text(header + "".join(rows_a), encoding="utf-8")
    assignment_b.write_text(header + "".join(rows_b), encoding="utf-8")

    summary_a = tmp_path / "summary_a.json"
    summary_b = tmp_path / "summary_b.json"
    summary_a.write_text(json.dumps({"modularity": 0.5}), encoding="utf-8")
    summary_b.write_text(json.dumps({"modularity": 0.4}), encoding="utf-8")

    output_json = tmp_path / "evaluation.json"
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "clustering" / "evaluate_partition_stability.py"),
        "--assignment",
        f"A={assignment_a}",
        "--assignment",
        f"B={assignment_b}",
        "--summary",
        f"A={summary_a}",
        "--summary",
        f"B={summary_b}",
        "--output",
        str(output_json),
    ]
    subprocess.run(cmd, check=True)

    data = json.loads(output_json.read_text(encoding="utf-8"))
    assert set(data["assignments"].keys()) == {"A", "B"}
    assert data["assignments"]["A"]["modularity"] == 0.5
    assert any(entry["ari"] < 1.0 for entry in data["pairwise_ari"])
