from __future__ import annotations

import bz2
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from selex_rbm.baselines.potts_dca import MultiBetaPottsDCA, PottsDCASpec

SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "analysis"
    / "eval_potts_pcd_partial_correlation.py"
)
SPEC = importlib.util.spec_from_file_location("eval_potts_pcd_partial_correlation", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
partial = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = partial
SPEC.loader.exec_module(partial)


def _write_counts(path: Path, rows: list[tuple[str, int]]) -> None:
    pd.DataFrame(rows, columns=["Aptamer_sequence", "read_counts"]).to_csv(path, index=False)


def _write_fastq_bz2(path: Path, sequences: list[str]) -> None:
    with bz2.open(path, "wt") as handle:
        for index, sequence in enumerate(sequences):
            handle.write(f"@read{index}\n{sequence}\n+\n{'I' * len(sequence)}\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _paper_cli_args(
    *,
    previous_fastq: Path,
    final_fastq: Path,
    split_json: Path,
    training_data_dir: Path,
    checkpoints: list[Path],
    output_dir: Path,
) -> list[str]:
    args = [
        str(SCRIPT_PATH),
        "--previous-fastq",
        str(previous_fastq),
        "--final-fastq",
        str(final_fastq),
        "--forward-primer",
        partial.CANONICAL_FORWARD_PRIMER,
        "--reverse-primer",
        partial.CANONICAL_REVERSE_PRIMER,
        "--split-json",
        str(split_json),
        "--training-data-dir",
        str(training_data_dir),
        "--dataset",
        "RAPT3",
        "--output-dir",
        str(output_dir),
        "--sequence-length",
        "40",
        "--previous-round",
        "5",
        "--final-round",
        "6",
        "--rc-threshold",
        "5",
        "--expected-n",
        "61",
    ]
    for checkpoint in checkpoints:
        args.extend(["--checkpoint", str(checkpoint)])
    return args


def test_load_enrichment_uses_fixed_length_test_intersection_and_both_thresholds(
    tmp_path: Path,
) -> None:
    counts = tmp_path / "counts"
    counts.mkdir()
    _write_counts(
        counts / "RAPT3-5R_Result_Counts.csv",
        [
            ("AAAA", 10),
            ("ACGT", 5),
            ("CCCC", 4),
            ("GGGG", 20),
            ("AAAAA", 1_000),  # excluded from totals: wrong model length
        ],
    )
    _write_counts(
        counts / "RAPT3-6R_Result_Counts.csv",
        [
            ("AAAA", 20),
            ("ACGU", 10),
            ("CCCC", 9),
            ("UUUU", 50),
            ("AAAAA", 2_000),  # excluded from totals: wrong model length
        ],
    )
    split = tmp_path / "split.json"
    split.write_text(
        json.dumps({"test_seqs": ["AAAA", "ACGU", "CCCC", "GGGG"]}),
        encoding="utf-8",
    )

    frame, metadata = partial.load_enrichment_frame(
        data_dir=counts,
        split_json=split,
        sequence_length=4,
        previous_round=5,
        final_round=6,
        rc_threshold=5,
    )

    # CCCC fails the previous-round threshold; GGGG is absent from the final
    # round. T/U normalisation makes ACGT and ACGU the same sequence.
    assert frame["sequence"].tolist() == ["AAAA", "ACGU"]
    assert metadata["total_reads_previous_fixed_length"] == 39
    assert metadata["total_reads_final_fixed_length"] == 89
    expected_aaaa = (20 / 89) / (10 / 39)
    assert frame.loc[frame.sequence == "AAAA", "enrichment"].item() == pytest.approx(expected_aaaa)


def test_load_enrichment_from_raw_fastq_uses_exact_primers_and_length(
    tmp_path: Path,
) -> None:
    forward = "AAC"
    reverse = "GGT"
    previous = tmp_path / "previous.fastq.bz2"
    final = tmp_path / "final.fastq.bz2"
    _write_fastq_bz2(
        previous,
        [forward + "AAAA" + reverse] * 5
        + [forward + "ACGT" + reverse] * 7
        + [forward + "CCCC" + reverse] * 4
        + [forward + "AAAAA" + reverse] * 100
        + ["TTT" + "AAAA" + reverse] * 100,
    )
    _write_fastq_bz2(
        final,
        [forward + "AAAA" + reverse] * 10
        + [forward + "ACGT" + reverse] * 4
        + [forward + "CCCC" + reverse] * 8,
    )
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"test_seqs": ["AAAA", "ACGU", "CCCC"]}), encoding="utf-8")

    frame, metadata = partial.load_enrichment_frame_from_fastq(
        previous_fastq=previous,
        final_fastq=final,
        split_json=split,
        sequence_length=4,
        previous_round=5,
        final_round=6,
        rc_threshold=5,
        forward_primer=forward,
        reverse_primer=reverse,
    )

    assert frame["sequence"].tolist() == ["AAAA"]
    assert metadata["total_reads_previous_fixed_length"] == 16
    assert metadata["total_reads_final_fixed_length"] == 22
    assert metadata["previous_fastq_raw_reads"] == 216


def test_canonical_forward_anchor_is_36_nt_and_not_read_start_anchored(
    tmp_path: Path,
) -> None:
    anchor = "AATACGACTCACTATAGGGAGAACTTCGACCAGAAG"
    reverse = partial.CANONICAL_REVERSE_PRIMER
    fastq = tmp_path / "reads.fastq.bz2"
    _write_fastq_bz2(
        fastq,
        [
            anchor + "AAAA" + reverse,
            "G" + anchor + "CCCC" + reverse,
            "CTA" + anchor + "GGGG" + reverse,
        ],
    )

    assert partial.CANONICAL_FORWARD_PRIMER == anchor
    assert len(partial.CANONICAL_FORWARD_PRIMER) == 36
    assert partial.CANONICAL_EXPECTED_N == 61

    frame, metadata = partial._collect_fastq_counts(
        fastq,
        forward_primer=partial.CANONICAL_FORWARD_PRIMER,
        reverse_primer=reverse,
        sequence_length=4,
    )

    assert frame.set_index("sequence")["read_count"].to_dict() == {
        "AAAA": 1,
        "CCCC": 1,
        "GGGG": 1,
    }
    assert metadata["filtered_fixed_length_reads"] == 3


def test_canonical_raw_contract_binds_each_round_to_raw_byte_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous = tmp_path / "DRR201872.fastq.bz2"
    final = tmp_path / "DRR201873.fastq.bz2"
    _write_fastq_bz2(previous, ["ACGU"])
    _write_fastq_bz2(final, ["UGCA"])
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"test_seqs": []}), encoding="utf-8")
    monkeypatch.setattr(
        partial,
        "CANONICAL_RAW_FASTQ_SHA256",
        {5: _sha256(previous), 6: _sha256(final)},
    )
    monkeypatch.setattr(partial, "CANONICAL_SPLIT_SHA256", _sha256(split))

    contract = partial._validate_canonical_raw_inputs(
        previous_fastq=previous,
        final_fastq=final,
        split_json=split,
        forward_primer=partial.CANONICAL_FORWARD_PRIMER,
        reverse_primer=partial.CANONICAL_REVERSE_PRIMER,
    )

    assert contract["raw_fastq"]["previous"]["round"] == 5
    assert contract["raw_fastq"]["previous"]["sha256"] == _sha256(previous)
    assert contract["raw_fastq"]["final"]["round"] == 6
    assert contract["raw_fastq"]["final"]["sha256"] == _sha256(final)
    with pytest.raises(ValueError, match="round 5.*SHA-256"):
        partial._validate_canonical_raw_inputs(
            previous_fastq=final,
            final_fastq=previous,
            split_json=split,
            forward_primer=partial.CANONICAL_FORWARD_PRIMER,
            reverse_primer=partial.CANONICAL_REVERSE_PRIMER,
        )
    with pytest.raises(ValueError, match="Non-canonical RAPT3 primers"):
        partial._validate_canonical_raw_inputs(
            previous_fastq=previous,
            final_fastq=final,
            split_json=split,
            # Dropping another base changes the exact 36-nt canonical anchor.
            forward_primer=partial.CANONICAL_FORWARD_PRIMER[1:],
            reverse_primer=partial.CANONICAL_REVERSE_PRIMER,
        )

    noncanonical_split = tmp_path / "other_split.json"
    noncanonical_split.write_text(json.dumps({"test_seqs": ["ACGU"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="split SHA-256 is not canonical"):
        partial._validate_canonical_raw_inputs(
            previous_fastq=previous,
            final_fastq=final,
            split_json=noncanonical_split,
            forward_primer=partial.CANONICAL_FORWARD_PRIMER,
            reverse_primer=partial.CANONICAL_REVERSE_PRIMER,
        )


def test_paper_cli_rejects_processed_count_tables_as_raw_substitute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"test_seqs": []}), encoding="utf-8")
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--data-dir",
            str(tmp_path / "counts"),
            "--split-json",
            str(split),
            "--training-data-dir",
            str(tmp_path / "counts"),
            "--dataset",
            "RAPT3",
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(tmp_path / "out"),
            "--sequence-length",
            "40",
            "--previous-round",
            "5",
            "--final-round",
            "6",
            "--expected-n",
            "61",
        ],
    )

    with pytest.raises(ValueError, match="canonical raw FASTQ.*processed"):
        partial.main()


def test_paper_output_records_frozen_raw_code_and_environment_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous = tmp_path / "DRR201872.fastq.bz2"
    final = tmp_path / "DRR201873.fastq.bz2"
    _write_fastq_bz2(previous, ["ACGU"])
    _write_fastq_bz2(final, ["UGCA"])
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"test_seqs": []}), encoding="utf-8")
    training_data = tmp_path / "training_counts"
    training_data.mkdir()
    checkpoints = []
    for seed in partial.PAPER_TRAINING_SEEDS:
        checkpoint = tmp_path / f"seed_{seed}.pth"
        checkpoint.write_bytes(f"checkpoint {seed}".encode())
        checkpoints.append(checkpoint)
    output_dir = tmp_path / "out"

    monkeypatch.setattr(
        partial,
        "CANONICAL_RAW_FASTQ_SHA256",
        {5: _sha256(previous), 6: _sha256(final)},
    )
    monkeypatch.setattr(partial, "CANONICAL_SPLIT_SHA256", _sha256(split))
    enrichment = pd.DataFrame(
        {
            "sequence": [f"{'A' * 38}{index:02d}" for index in range(61)],
            "log10_enrichment": np.linspace(-1.0, 1.0, 61),
            "gc_fraction": np.linspace(0.1, 0.9, 61),
        }
    )
    enrichment_metadata = {"source_type": "public_raw_fastq"}
    monkeypatch.setattr(
        partial,
        "load_enrichment_frame_from_fastq",
        lambda **_kwargs: (enrichment, enrichment_metadata),
    )
    per_seed = pd.DataFrame(
        {
            "training_seed": partial.PAPER_TRAINING_SEEDS,
            "checkpoint": [str(path) for path in checkpoints],
            "checkpoint_sha256": [_sha256(path) for path in checkpoints],
            "n_sequences": [61] * 10,
            "gc_partial_pearson_r": np.linspace(-0.52, -0.50, 10),
        }
    )
    source_data = pd.DataFrame({"training_seed": partial.PAPER_TRAINING_SEEDS})
    monkeypatch.setattr(
        partial,
        "evaluate_checkpoints",
        lambda **_kwargs: (per_seed, source_data),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        _paper_cli_args(
            previous_fastq=previous,
            final_fastq=final,
            split_json=split,
            training_data_dir=training_data,
            checkpoints=checkpoints,
            output_dir=output_dir,
        ),
    )

    partial.main()

    summary = json.loads((output_dir / "partial_correlation_summary.json").read_text())
    provenance = summary["run_provenance"]
    assert provenance["raw_fastq"]["previous"]["sha256"] == _sha256(previous)
    assert provenance["raw_fastq"]["final"]["sha256"] == _sha256(final)
    assert provenance["canonical_contract"]["primers"] == {
        "forward": partial._normalise_sequence(partial.CANONICAL_FORWARD_PRIMER),
        "reverse": partial._normalise_sequence(partial.CANONICAL_REVERSE_PRIMER),
    }
    dependency_paths = {record["path"] for record in provenance["analysis_dependencies"]}
    assert str(SCRIPT_PATH.resolve()) in dependency_paths
    assert all(record["sha256"] for record in provenance["analysis_dependencies"])
    assert provenance["environment"]["python"]
    assert provenance["environment"]["torch"] == str(torch.__version__)


def test_paper_run_rejects_input_changed_during_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous = tmp_path / "DRR201872.fastq.bz2"
    final = tmp_path / "DRR201873.fastq.bz2"
    _write_fastq_bz2(previous, ["ACGU"])
    _write_fastq_bz2(final, ["UGCA"])
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"test_seqs": []}), encoding="utf-8")
    training_data = tmp_path / "training_counts"
    training_data.mkdir()
    checkpoints = []
    for seed in partial.PAPER_TRAINING_SEEDS:
        checkpoint = tmp_path / f"seed_{seed}.pth"
        checkpoint.write_bytes(f"checkpoint {seed}".encode())
        checkpoints.append(checkpoint)
    monkeypatch.setattr(
        partial,
        "CANONICAL_RAW_FASTQ_SHA256",
        {5: _sha256(previous), 6: _sha256(final)},
    )
    monkeypatch.setattr(partial, "CANONICAL_SPLIT_SHA256", _sha256(split))
    enrichment = pd.DataFrame(
        {
            "sequence": ["A" * 40] * 61,
            "log10_enrichment": np.linspace(-1.0, 1.0, 61),
            "gc_fraction": np.linspace(0.1, 0.9, 61),
        }
    )
    monkeypatch.setattr(
        partial,
        "load_enrichment_frame_from_fastq",
        lambda **_kwargs: (enrichment, {"source_type": "public_raw_fastq"}),
    )

    def mutate_raw_during_evaluation(**_kwargs):
        previous.write_bytes(previous.read_bytes() + b"changed")
        return (
            pd.DataFrame(
                {
                    "training_seed": partial.PAPER_TRAINING_SEEDS,
                    "checkpoint": [str(path) for path in checkpoints],
                    "checkpoint_sha256": [_sha256(path) for path in checkpoints],
                    "n_sequences": [61] * 10,
                    "gc_partial_pearson_r": np.linspace(-0.52, -0.50, 10),
                }
            ),
            pd.DataFrame({"training_seed": partial.PAPER_TRAINING_SEEDS}),
        )

    monkeypatch.setattr(partial, "evaluate_checkpoints", mutate_raw_during_evaluation)
    monkeypatch.setattr(
        sys,
        "argv",
        _paper_cli_args(
            previous_fastq=previous,
            final_fastq=final,
            split_json=split,
            training_data_dir=training_data,
            checkpoints=checkpoints,
            output_dir=tmp_path / "out",
        ),
    )

    with pytest.raises(RuntimeError, match="changed during partial-correlation evaluation"):
        partial.main()


def test_fitness_energy_uses_only_e_fields_and_symmetric_e_couplings() -> None:
    spec = PottsDCASpec(
        D=2,
        Q=2,
        num_betas=2,
        include_g_fields=True,
        include_g_couplings=True,
    )
    model = MultiBetaPottsDCA(spec)
    with torch.no_grad():
        model.h_E.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        model.h_G.fill_(100.0)
        model.J_E.zero_()
        model.J_G.fill_(100.0)
        # Coupling between state (position 0, A) and (position 1, C).  The
        # asymmetric raw parameter is symmetrised by the model energy.
        model.J_E[0, 3] = 6.0

    sequences = torch.tensor(
        [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0, 0.0],
        ]
    )

    energy = partial.compute_fitness_energy(model, sequences).numpy()

    # First sequence: -(h0 + h3 + 0.5 * v' J_sym v) = -(1 + 4 + 3).
    # G-side terms must not affect the reported fitness energy E(s).
    np.testing.assert_allclose(energy, [-8.0, -5.0], rtol=0, atol=1e-7)


def test_partial_pearson_reports_n_minus_three_test() -> None:
    x = np.array([0.2, 1.0, 0.4, 1.8, 1.1, 2.5, 1.7, 3.0])
    y = np.array([1.1, 0.7, 1.5, 0.2, 0.9, -0.1, 0.4, -0.5])
    z = np.array([0.1, 0.5, 0.2, 0.8, 0.4, 0.9, 0.7, 1.0])

    result = partial.partial_pearson(x, y, z)

    assert result.n == 8
    assert result.degrees_of_freedom == 5
    assert -1.0 <= result.r <= 1.0
    assert 0.0 <= result.p_value <= 1.0


def test_load_paper_checkpoint_reuses_strict_evaluation_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = PottsDCASpec(
        D=2,
        Q=4,
        num_betas=3,
        include_g_fields=True,
        include_g_couplings=True,
    )
    model = MultiBetaPottsDCA(spec)
    checkpoint_path = tmp_path / "checkpoint_epoch_19999.pth"
    torch.save(
        {
            "spec": {
                "D": 2,
                "Q": 4,
                "num_betas": 3,
                "include_g_fields": True,
                "include_g_couplings": True,
            },
            "model_state_dict": model.state_dict(),
            "config": {"seed": 123},
        },
        checkpoint_path,
    )
    calls: list[str] = []

    def validate_round_contract(_records, *, dataset: str) -> None:
        assert dataset == "RAPT3"
        calls.append("rounds")

    def validate_training_contract(
        checkpoint, *, dataset: str, training_seed: int, data_dir: Path, split_json: Path
    ):
        assert checkpoint["config"]["seed"] == training_seed == 123
        assert dataset == "RAPT3"
        assert data_dir == tmp_path / "counts"
        assert split_json == tmp_path / "split.json"
        calls.append("training")
        return checkpoint["config"]

    def validate_provenance(_checkpoint, **_kwargs):
        calls.append("provenance")
        return {}

    def validate_model_contract(checkpoint, *, dataset: str):
        assert dataset == "RAPT3"
        calls.append("model")
        return spec, checkpoint["model_state_dict"]

    def validate_betas(_betas: torch.Tensor) -> None:
        calls.append("betas")

    monkeypatch.setattr(
        partial.paper_eval, "_discover_round_files", lambda *_args: [(3, Path("r3.csv"))]
    )
    monkeypatch.setattr(partial.paper_eval, "validate_round_contract", validate_round_contract)
    monkeypatch.setattr(
        partial.paper_eval, "validate_training_contract", validate_training_contract
    )
    monkeypatch.setattr(partial.paper_eval, "validate_checkpoint_provenance", validate_provenance)
    monkeypatch.setattr(partial.paper_eval, "validate_model_contract", validate_model_contract)
    monkeypatch.setattr(partial.paper_eval, "validate_beta_schedule", validate_betas)

    loaded_model, checkpoint, seed = partial._load_paper_checkpoint(
        checkpoint_path,
        dataset="RAPT3",
        training_data_dir=tmp_path / "counts",
        split_json=tmp_path / "split.json",
    )

    assert isinstance(loaded_model, MultiBetaPottsDCA)
    assert checkpoint["config"]["seed"] == seed == 123
    assert calls == ["rounds", "training", "provenance", "model", "betas"]
