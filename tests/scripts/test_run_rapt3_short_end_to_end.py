from __future__ import annotations

from pathlib import Path

from scripts.pipeline.run_rapt3_short_end_to_end import main as pipeline_main


def test_dry_run_lists_commands(tmp_path: Path) -> None:
    dot_train = tmp_path / "dot_train.toml"
    msa_train = tmp_path / "msa_train.toml"
    dot_sample = tmp_path / "dot_sample.toml"
    msa_sample = tmp_path / "msa_sample.toml"
    alignment_root = tmp_path / "alignment"
    auto_dot_root = tmp_path / "dot"
    auto_msa_root = tmp_path / "msa"
    auto_output = tmp_path / "summary.json"

    for path in [dot_train, msa_train, dot_sample, msa_sample]:
        path.write_text("", encoding="utf-8")
    for root in [
        alignment_root,
        auto_dot_root / "reports",
        auto_dot_root / "samples",
        auto_msa_root / "reports",
        auto_msa_root / "samples",
    ]:
        root.mkdir(parents=True, exist_ok=True)
    (auto_dot_root / "reports" / "summary.json").write_text("{}", encoding="utf-8")
    (auto_msa_root / "reports" / "summary.json").write_text("{}", encoding="utf-8")
    (auto_dot_root / "samples" / "example.csv").write_text(
        "sequence,count\nA,1\n", encoding="utf-8"
    )
    (auto_msa_root / "samples" / "example.csv").write_text(
        "sequence,count\nA,1\n", encoding="utf-8"
    )

    args = [
        "--dot-train-config",
        str(dot_train),
        "--msa-train-config",
        str(msa_train),
        "--dot-sample-config",
        str(dot_sample),
        "--msa-sample-config",
        str(msa_sample),
        "--alignment-root",
        str(alignment_root),
        "--manifest-output",
        str(tmp_path / "manifest.json"),
        "--auto-dot-root",
        str(auto_dot_root),
        "--auto-msa-root",
        str(auto_msa_root),
        "--auto-output",
        str(auto_output),
        "--dry-run",
    ]

    assert pipeline_main(args) == 0
