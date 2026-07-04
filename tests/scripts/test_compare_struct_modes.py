from pathlib import Path
import json

import pytest

from scripts.analysis.compare_struct_modes import (
    compare_struct_modes,
    load_sample_counts,
    load_summary,
)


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


def _write_sample_csv(tmp_path: Path, *, rows):
    path = tmp_path / "samples.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["sequence,count"]
    for seq, count in rows:
        lines.append(f"{seq},{count}")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_compare_struct_modes_without_samples(tmp_path):
    dot_path = _write_summary(
        tmp_path / "dot", losses=[0.2, 0.4, 0.6], visible_dim=280, fallback=186
    )
    msa_path = _write_summary(tmp_path / "msa", losses=[0.1, 0.3, 0.5], visible_dim=360)

    dot_data = load_summary(dot_path)
    msa_data = load_summary(msa_path)
    report = compare_struct_modes(dot_data, msa_data)

    assert report["epochs_compared"] == 3
    assert report["dot"]["fallback_sequences"] == 186
    assert report["final_loss_delta"] == pytest.approx(0.6 - 0.5)
    assert report["visible_dim_delta"] == -80


def test_compare_struct_modes_with_samples(tmp_path):
    dot_path = _write_summary(
        tmp_path / "dot", losses=[0.2, 0.4, 0.6], visible_dim=280, fallback=186
    )
    msa_path = _write_summary(tmp_path / "msa", losses=[0.1, 0.3, 0.5], visible_dim=360)

    dot_samples_path = _write_sample_csv(
        tmp_path / "dot_samples",
        rows=[("AAAA", 30), ("CCCC", 10)],
    )
    msa_samples_path = _write_sample_csv(
        tmp_path / "msa_samples",
        rows=[("AAAA", 20), ("CCCC", 20)],
    )

    dot_data = load_summary(dot_path)
    msa_data = load_summary(msa_path)
    dot_samples = load_sample_counts(dot_samples_path)
    msa_samples = load_sample_counts(msa_samples_path)

    report = compare_struct_modes(
        dot_data,
        msa_data,
        dot_sample_counts=dot_samples,
        msa_sample_counts=msa_samples,
    )

    assert "samples" in report
    assert report["samples"]["dot"]["total_count"] == 40
    assert report["samples"]["dot"]["unique_sequences"] == 2
    assert report["samples"]["msa"]["total_count"] == 40
    assert report["samples"]["msa"]["unique_sequences"] == 2
    assert report["samples"]["kl_divergence"]["dot_vs_msa"] == pytest.approx(0.1308120359, rel=1e-6)
    assert report["samples"]["kl_divergence"]["msa_vs_dot"] == pytest.approx(0.1438410362, rel=1e-6)
    assert report["samples"]["kl_divergence"]["symmetric"] == pytest.approx(0.1373265360, rel=1e-6)
    assert report["samples"]["top_sequences"]["overlap_count"] == 2
