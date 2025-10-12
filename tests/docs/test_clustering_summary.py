from __future__ import annotations

import json
from pathlib import Path


def test_clustering_summary_schema() -> None:
    path = Path("artifacts/raptr3/benchmarks/clustering_summary.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    assert isinstance(data, dict)
    assert "generated_at" in data
    entries = data.get("entries")
    assert isinstance(entries, list) and entries

    # Collect entries by algorithm/stage for quick lookup
    index = {(entry.get("algorithm"), entry.get("stage")): entry for entry in entries}

    graph_entry = index.get(("aptamer_runner", "create_graph_sweep"))
    assert graph_entry is not None
    metrics = graph_entry.get("metrics")
    assert metrics is not None
    runtime_stats = metrics.get("runtime_seconds")
    assert runtime_stats is not None
    assert set(runtime_stats) == {"min", "max", "mean"}
    configurations = graph_entry.get("configurations")
    assert configurations and all("modularity" in cfg for cfg in configurations)

    rbm_entry = index.get(("rbm", "struct_cluster_checks"))
    assert rbm_entry is not None
    tests = rbm_entry.get("tests")
    assert tests and {test["name"] for test in tests} >= {
        "temperature_struct_cluster_pipeline",
        "singlebeta_struct_cluster_smoke",
    }
    for test in tests:
        assert test["status"] == "passed"
        assert test["visible_dim"] > 0

    fastaptamer_entry = index.get(("fastaptamer", "cluster"))
    assert fastaptamer_entry is not None
    assert fastaptamer_entry.get("metrics", {}).get("cluster_count")
