from pathlib import Path
import json

from scripts.analysis.compare_struct_modes import compare_struct_modes, load_summary

def _write_summary(tmp_path: Path, *, losses, visible_dim, fallback=0):
    payload = {
        "epoch_metrics": [{"loss_estimate": value, "batch_size": 1} for value in losses],
        "struct_features": {
            "visible_dim": visible_dim,
        },
    }
    if fallback:
        payload["struct_features"]["fallback_sequences"] = fallback
    path = tmp_path / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_compare_struct_modes(tmp_path):
    dot_path = _write_summary(tmp_path / "dot", losses=[0.2, 0.4, 0.6], visible_dim=280, fallback=186)
    msa_path = _write_summary(tmp_path / "msa", losses=[0.1, 0.3, 0.5], visible_dim=360)

    dot_data = load_summary(dot_path)
    msa_data = load_summary(msa_path)
    report = compare_struct_modes(dot_data, msa_data)

    assert report["epochs_compared"] == 3
    assert report["dot"]["fallback_sequences"] == 186
    assert report["final_loss_delta"] == pytest.approx(0.6 - 0.5)
    assert report["visible_dim_delta"] == -80


import pytest
