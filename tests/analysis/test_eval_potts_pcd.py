from __future__ import annotations

import importlib.util
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from selex_rbm.baselines.potts_dca import MultiBetaPottsDCA, PottsDCASpec


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "analysis" / "eval_potts_pcd.py"
SPEC = importlib.util.spec_from_file_location("eval_potts_pcd", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
eval_potts_pcd = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = eval_potts_pcd
SPEC.loader.exec_module(eval_potts_pcd)


def _write_round(path: Path, rows: list[tuple[str, int]]) -> None:
    pd.DataFrame(rows, columns=["Aptamer_sequence", "read_counts"]).to_csv(path, index=False)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sequence_from_index(index: int, length: int = 40) -> str:
    alphabet = "ACGU"
    suffix: list[str] = []
    value = index
    for _ in range(8):
        suffix.append(alphabet[value % 4])
        value //= 4
    return "A" * (length - 8) + "".join(reversed(suffix))


def test_split_sequence_sha256_ignores_metadata_but_preserves_order(
    tmp_path: Path,
) -> None:
    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"
    reordered_path = tmp_path / "reordered.json"
    first_path.write_text(
        json.dumps(
            {
                "train_seqs": ["AAAA", "CCCC"],
                "test_seqs": ["GGGG", "UUUU"],
                "metadata": {"dataset_dir": "/private/source"},
            }
        ),
        encoding="utf-8",
    )
    second_path.write_text(
        json.dumps(
            {
                "metadata": {"dataset_dir": "selex_data/RAPT1/processed/counts"},
                "test_seqs": ["GGGG", "UUUU"],
                "train_seqs": ["AAAA", "CCCC"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    reordered_path.write_text(
        json.dumps(
            {
                "train_seqs": ["CCCC", "AAAA"],
                "test_seqs": ["GGGG", "UUUU"],
            }
        ),
        encoding="utf-8",
    )

    first = eval_potts_pcd.split_sequence_sha256(first_path)
    second = eval_potts_pcd.split_sequence_sha256(second_path)
    reordered = eval_potts_pcd.split_sequence_sha256(reordered_path)

    assert first == second
    assert reordered["train_seqs"] != first["train_seqs"]
    assert reordered["test_seqs"] == first["test_seqs"]


def test_validate_split_provenance_accepts_metadata_only_sanitisation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split_path = tmp_path / "split_info.json"
    legacy_payload = {
        "train_seqs": ["AAAA", "CCCC"],
        "test_seqs": ["GGGG", "UUUU"],
        "metadata": {"dataset_dir": "/private/source"},
    }
    split_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
    legacy_sha = _sha256(split_path)
    legacy_size = split_path.stat().st_size
    split_path.write_text(
        json.dumps(
            {
                **legacy_payload,
                "metadata": {"dataset_dir": "selex_data/RAPT1/processed/counts"},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    current_sha = _sha256(split_path)
    expected_sequences = eval_potts_pcd.split_sequence_sha256(split_path)
    monkeypatch.setitem(
        eval_potts_pcd.CANONICAL_SPLIT_FILE_SHA256,
        "RAPT1",
        frozenset({legacy_sha, current_sha}),
    )
    monkeypatch.setitem(
        eval_potts_pcd.CANONICAL_SPLIT_SEQUENCE_SHA256,
        "RAPT1",
        expected_sequences,
    )

    validated = eval_potts_pcd.validate_split_provenance(
        {
            "path": str(split_path.resolve()),
            "size_bytes": legacy_size,
            "sha256": legacy_sha,
        },
        expected_path=split_path,
        dataset="RAPT1",
    )

    assert validated["checkpoint_sha256"] == legacy_sha
    assert validated["sha256"] == current_sha
    assert validated["sequence_sha256"] == expected_sequences


@pytest.mark.parametrize("dataset", ["RAPT1", "RAPT3", "RAPT4"])
def test_public_split_sequence_digests_are_canonical(dataset: str) -> None:
    split_path = SCRIPT_PATH.parents[2] / "selex_data" / dataset / "metadata" / "split_info.json"

    assert eval_potts_pcd.split_sequence_sha256(split_path) == (
        eval_potts_pcd.CANONICAL_SPLIT_SEQUENCE_SHA256[dataset]
    )


def test_load_rc5_test_data_selects_last_round_and_normalises_t_to_u(tmp_path: Path) -> None:
    data_dir = tmp_path / "RAPT3" / "processed" / "counts"
    data_dir.mkdir(parents=True)
    _write_round(data_dir / "RAPT3-3R.csv", [("AAAA", 100)])
    _write_round(
        data_dir / "RAPT3-6R.csv",
        [("ACGT", 5), ("UUUU", 4), ("CCCC", 7)],
    )
    split_path = tmp_path / "split_info.json"
    split_path.write_text(json.dumps({"test_seqs": ["ACGU", "UUUU"]}))

    onehot, integer, beta_idx, n_sequences = eval_potts_pcd.load_rc5_test_data(
        str(data_dir), str(split_path), D=4
    )

    assert n_sequences == 1
    assert integer.tolist() == [[0, 1, 2, 3]]
    assert onehot.shape == (1, 16)
    assert beta_idx.tolist() == [1]


class _FixedReconModel:
    def __init__(self, reconstructed: torch.Tensor) -> None:
        self.reconstructed = reconstructed

    def eval(self) -> None:
        return None

    def gibbs_step(self, _onehot: torch.Tensor, _beta_idx: torch.Tensor) -> torch.Tensor:
        return self.reconstructed.clone()


def test_legacy_onehot_mse_is_half_hamming_per_nt_for_q4() -> None:
    original_int = torch.tensor([[0, 1], [2, 3]])
    reconstructed_int = torch.tensor([[0, 2], [2, 3]])
    original = F.one_hot(original_int, num_classes=4).float().view(2, 8)
    reconstructed = F.one_hot(reconstructed_int, num_classes=4).float().view(2, 8)
    beta_idx = torch.zeros(2, dtype=torch.long)

    legacy_mse = eval_potts_pcd.compute_recon_mse(
        _FixedReconModel(reconstructed), original, beta_idx, D=2, Q=4, n_samples=2
    )
    hamming_per_nt = float((original_int != reconstructed_int).float().mean().item())

    assert legacy_mse == pytest.approx(0.125)
    assert hamming_per_nt == pytest.approx(2.0 * legacy_mse)


def test_load_evaluation_data_uses_explicit_round_threshold_and_expected_n(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "counts"
    data_dir.mkdir()
    _write_round(data_dir / "RAPT3-3R.csv", [("AAAA", 100)])
    _write_round(
        data_dir / "RAPT3-6R.csv",
        [("ACGT", 7), ("UUUU", 6), ("CCCC", 10)],
    )
    split_path = tmp_path / "split_info.json"
    split_path.write_text(json.dumps({"test_seqs": ["ACGU", "UUUU"]}))

    selected = eval_potts_pcd.load_evaluation_data(
        data_dir=data_dir,
        split_json=split_path,
        D=4,
        dataset="RAPT3",
        final_round=6,
        rc_threshold=7,
        num_betas=2,
        expected_n=1,
    )

    assert selected.sequences == ["ACGU"]
    assert selected.read_counts.tolist() == [7.0]
    assert selected.final_round == 6
    assert selected.final_beta_idx == 1
    assert selected.round_csv.name == "RAPT3-6R.csv"

    with pytest.raises(ValueError, match="Expected 2 evaluation sequences, found 1"):
        eval_potts_pcd.load_evaluation_data(
            data_dir=data_dir,
            split_json=split_path,
            D=4,
            dataset="RAPT3",
            final_round=6,
            rc_threshold=7,
            num_betas=2,
            expected_n=2,
        )


def test_load_reconstruction_data_selects_exact_top_n_with_deterministic_ties(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "counts"
    data_dir.mkdir()
    _write_round(data_dir / "RAPT3-3R.csv", [("AAAA", 100)])
    _write_round(
        data_dir / "RAPT3-6R.csv",
        [("GGGG", 8), ("CCCC", 9), ("ACGT", 9), ("UUUU", 100)],
    )
    split_path = tmp_path / "split_info.json"
    split_path.write_text(json.dumps({"test_seqs": ["GGGG", "ACGU", "CCCC"]}), encoding="utf-8")

    selected = eval_potts_pcd.load_reconstruction_data(
        data_dir=data_dir,
        split_json=split_path,
        D=4,
        dataset="RAPT3",
        final_round=6,
        num_betas=2,
        top_n=2,
    )

    assert selected.sequences == ["CCCC", "ACGU"]
    assert selected.read_counts.tolist() == [9.0, 9.0]
    assert selected.final_beta_idx == 1

    with pytest.raises(ValueError, match="requires exactly 4 test sequences, found 3"):
        eval_potts_pcd.load_reconstruction_data(
            data_dir=data_dir,
            split_json=split_path,
            D=4,
            dataset="RAPT3",
            final_round=6,
            num_betas=2,
            top_n=4,
        )


def test_compute_reconstruction_metrics_saves_per_sequence_hamming_and_mse() -> None:
    original_int = torch.tensor([[0, 1], [2, 3]])
    reconstructed_int = torch.tensor([[0, 2], [1, 3]])
    original = F.one_hot(original_int, num_classes=4).float().view(2, 8)
    reconstructed = F.one_hot(reconstructed_int, num_classes=4).float().view(2, 8)
    beta_idx = torch.zeros(2, dtype=torch.long)

    metrics = eval_potts_pcd.compute_reconstruction_metrics(
        _FixedReconModel(reconstructed), original, beta_idx, D=2, Q=4, n_samples=3
    )

    assert metrics.hamming_per_nt.tolist() == pytest.approx([0.5, 0.5])
    assert metrics.legacy_onehot_mse.tolist() == pytest.approx([0.25, 0.25])
    assert metrics.hamming_per_nt_mean == pytest.approx(0.5)
    assert metrics.legacy_onehot_mse_mean == pytest.approx(0.25)


def test_resolve_device_rejects_silent_cuda_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA device requested"):
        eval_potts_pcd.resolve_device("cuda")

    assert eval_potts_pcd.resolve_device("cpu") == torch.device("cpu")


def test_fixed_contract_rejects_wrong_rounds_and_nonincreasing_betas(tmp_path: Path) -> None:
    data_dir = tmp_path / "counts"
    data_dir.mkdir()
    for round_number in (2, 4, 5, 6):
        _write_round(data_dir / f"RAPT3-{round_number}R.csv", [("A" * 40, 5)])

    with pytest.raises(ValueError, match="canonical rounds"):
        eval_potts_pcd.validate_round_contract(
            eval_potts_pcd._discover_round_files(data_dir, "RAPT3"), dataset="RAPT3"
        )

    eval_potts_pcd.validate_beta_schedule(torch.tensor([0.0, 1.0, 1.5, 2.0]))
    with pytest.raises(ValueError, match="strictly increasing"):
        eval_potts_pcd.validate_beta_schedule(torch.tensor([0.0, 1.0, 1.0, 2.0]))
    with pytest.raises(ValueError, match="finite"):
        eval_potts_pcd.validate_beta_schedule(torch.tensor([0.0, 1.0, float("nan"), 2.0]))


def test_code_provenance_requires_exact_dependency_set_hashes_and_combined_digest() -> None:
    training_code = eval_potts_pcd.build_code_provenance(eval_potts_pcd.TRAINING_CODE_DEPENDENCIES)
    validated = eval_potts_pcd.validate_code_provenance(
        training_code,
        expected_dependencies=eval_potts_pcd.TRAINING_CODE_DEPENDENCIES,
        context="checkpoint provenance.code",
    )
    assert validated == training_code

    missing = json.loads(json.dumps(training_code))
    missing["files"].pop()
    with pytest.raises(ValueError, match="exact dependency set"):
        eval_potts_pcd.validate_code_provenance(
            missing,
            expected_dependencies=eval_potts_pcd.TRAINING_CODE_DEPENDENCIES,
            context="checkpoint provenance.code",
        )

    tampered = json.loads(json.dumps(training_code))
    tampered["files"][1]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        eval_potts_pcd.validate_code_provenance(
            tampered,
            expected_dependencies=eval_potts_pcd.TRAINING_CODE_DEPENDENCIES,
            context="checkpoint provenance.code",
        )

    bad_combined = json.loads(json.dumps(training_code))
    bad_combined["combined_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="combined SHA-256 mismatch"):
        eval_potts_pcd.validate_code_provenance(
            bad_combined,
            expected_dependencies=eval_potts_pcd.TRAINING_CODE_DEPENDENCIES,
            context="checkpoint provenance.code",
        )


def test_evaluation_code_snapshot_change_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = eval_potts_pcd.build_code_provenance(eval_potts_pcd.EVALUATION_CODE_DEPENDENCIES)
    changed = json.loads(json.dumps(snapshot))
    changed["combined_sha256"] = "0" * 64
    monkeypatch.setattr(eval_potts_pcd, "build_code_provenance", lambda _paths: changed)

    with pytest.raises(RuntimeError, match="changed while the evaluation was running"):
        eval_potts_pcd.assert_code_provenance_unchanged(
            snapshot,
            expected_dependencies=eval_potts_pcd.EVALUATION_CODE_DEPENDENCIES,
        )


class _ZeroEnergyModel:
    def free_energy(self, onehot: torch.Tensor, _beta_idx: torch.Tensor) -> torch.Tensor:
        return torch.zeros(onehot.size(0), device=onehot.device)


def test_evaluate_model_reseeds_immediately_before_reconstruction_and_ais(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_seeds: list[int] = []

    def fake_reconstruction(*_args, **_kwargs):
        seen_seeds.append(torch.initial_seed())
        return eval_potts_pcd.ReconstructionMetrics(
            hamming_per_nt=torch.tensor([0.0]),
            legacy_onehot_mse=torch.tensor([0.0]),
            hamming_per_nt_mean=0.0,
            hamming_per_nt_std=0.0,
            legacy_onehot_mse_mean=0.0,
            legacy_onehot_mse_std=0.0,
        )

    def fake_ais(*_args, **_kwargs):
        seen_seeds.append(torch.initial_seed())
        return torch.tensor([2.0]), torch.tensor(0.2)

    monkeypatch.setattr(eval_potts_pcd, "compute_reconstruction_metrics", fake_reconstruction)
    monkeypatch.setattr(eval_potts_pcd, "compute_potts_dca_ais_nll", fake_ais)

    eval_potts_pcd.evaluate_model(
        model=_ZeroEnergyModel(),
        onehot=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        beta_idx=torch.tensor([0]),
        D=1,
        Q=4,
        device=torch.device("cpu"),
        eval_seed=777,
        recon_samples=1,
        ais_chains=2,
        ais_intermediates=3,
        ais_gibbs=1,
        ais_alpha=4.0,
    )

    assert seen_seeds == [777, 777]


def test_validate_evaluation_numerics_rejects_nonfinite_and_nll_identity_errors() -> None:
    valid = eval_potts_pcd.ModelEvaluation(
        reconstruction=eval_potts_pcd.ReconstructionMetrics(
            hamming_per_nt=torch.tensor([0.25]),
            legacy_onehot_mse=torch.tensor([0.125]),
            hamming_per_nt_mean=0.25,
            hamming_per_nt_std=0.0,
            legacy_onehot_mse_mean=0.125,
            legacy_onehot_mse_std=0.0,
        ),
        energy=torch.tensor([1.0]),
        log_z=2.0,
        nll=torch.tensor([3.0]),
        nll_per_nt=torch.tensor([0.75]),
        nll_per_nt_mean=0.75,
        nll_per_nt_std=0.0,
        sem_log_z=0.1,
    )
    eval_potts_pcd.validate_evaluation_numerics(valid, D=4)

    invalid_identity = eval_potts_pcd.ModelEvaluation(
        reconstruction=valid.reconstruction,
        energy=valid.energy,
        log_z=valid.log_z,
        nll=torch.tensor([4.0]),
        nll_per_nt=torch.tensor([1.0]),
        nll_per_nt_mean=1.0,
        nll_per_nt_std=0.0,
        sem_log_z=0.1,
    )
    with pytest.raises(RuntimeError, match=r"NLL != energy \+ logZ"):
        eval_potts_pcd.validate_evaluation_numerics(invalid_identity, D=4)

    nonfinite = eval_potts_pcd.ModelEvaluation(
        reconstruction=valid.reconstruction,
        energy=valid.energy,
        log_z=float("nan"),
        nll=valid.nll,
        nll_per_nt=valid.nll_per_nt,
        nll_per_nt_mean=valid.nll_per_nt_mean,
        nll_per_nt_std=valid.nll_per_nt_std,
        sem_log_z=valid.sem_log_z,
    )
    with pytest.raises(RuntimeError, match="non-finite"):
        eval_potts_pcd.validate_evaluation_numerics(nonfinite, D=4)


def test_write_distinct_source_csvs_have_training_seed_rank_and_checksums(
    tmp_path: Path,
) -> None:
    nll_selected = eval_potts_pcd.EvaluationData(
        onehot=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        integer=torch.tensor([[0]]),
        beta_idx=torch.tensor([0]),
        sequences=["A"],
        read_counts=torch.tensor([9.0]),
        round_csv=tmp_path / "RAPT3-6R.csv",
        round_files=(tmp_path / "RAPT3-6R.csv",),
        final_round=6,
        final_beta_idx=0,
    )
    reconstruction_selected = eval_potts_pcd.EvaluationData(
        onehot=torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
        integer=torch.tensor([[0], [1]]),
        beta_idx=torch.tensor([0, 0]),
        sequences=["A", "C"],
        read_counts=torch.tensor([9.0, 8.0]),
        round_csv=tmp_path / "RAPT3-6R.csv",
        round_files=(tmp_path / "RAPT3-6R.csv",),
        final_round=6,
        final_beta_idx=0,
    )
    evaluation = eval_potts_pcd.ModelEvaluation(
        reconstruction=eval_potts_pcd.ReconstructionMetrics(
            hamming_per_nt=torch.tensor([0.25, 0.5]),
            legacy_onehot_mse=torch.tensor([0.125, 0.25]),
            hamming_per_nt_mean=0.375,
            hamming_per_nt_std=0.125,
            legacy_onehot_mse_mean=0.1875,
            legacy_onehot_mse_std=0.0625,
        ),
        energy=torch.tensor([1.0]),
        log_z=2.0,
        nll=torch.tensor([3.0]),
        nll_per_nt=torch.tensor([3.0]),
        nll_per_nt_mean=3.0,
        nll_per_nt_std=0.0,
        sem_log_z=0.1,
    )
    nll_output = tmp_path / "nll_per_sequence.csv"
    reconstruction_output = tmp_path / "reconstruction_per_sequence.csv"

    nll_digest = eval_potts_pcd.write_nll_per_sequence_csv(
        nll_output,
        target="Integrin",
        dataset="RAPT3",
        training_seed=123,
        data=nll_selected,
        evaluation=evaluation,
    )
    reconstruction_digest = eval_potts_pcd.write_reconstruction_per_sequence_csv(
        reconstruction_output,
        target="Integrin",
        dataset="RAPT3",
        training_seed=123,
        data=reconstruction_selected,
        reconstruction=evaluation.reconstruction,
    )

    nll_written = pd.read_csv(nll_output)
    assert nll_written.columns.tolist() == [
        "target",
        "dataset",
        "training_seed",
        "sequence",
        "read_count",
        "energy",
        "log_z",
        "nll",
        "nll_per_nt",
    ]
    reconstruction_written = pd.read_csv(reconstruction_output)
    assert reconstruction_written.columns.tolist() == [
        "target",
        "dataset",
        "training_seed",
        "reconstruction_rank",
        "sequence",
        "read_count",
        "recon_hamming_per_nt",
        "recon_onehot_mse",
    ]
    assert nll_written.loc[0, "sequence"] == "A"
    assert nll_written.loc[0, "log_z"] == pytest.approx(2.0)
    assert reconstruction_written["reconstruction_rank"].tolist() == [1, 2]
    assert nll_digest == eval_potts_pcd.sha256_file(nll_output)
    assert reconstruction_digest == eval_potts_pcd.sha256_file(reconstruction_output)


def test_main_writes_fail_closed_aggregation_contract_without_running_ais(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "counts"
    data_dir.mkdir()
    sequences = [_sequence_from_index(index) for index in range(200)]
    for round_number in (3, 4, 5):
        _write_round(data_dir / f"RAPT3-{round_number}R.csv", [(sequences[0], 20)])
    _write_round(
        data_dir / "RAPT3-6R.csv",
        [(sequence, 9 if index < 69 else 1) for index, sequence in enumerate(sequences)],
    )
    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps({"train_seqs": ["C" * 40], "test_seqs": sequences}),
        encoding="utf-8",
    )

    model = MultiBetaPottsDCA(
        PottsDCASpec(
            D=40,
            Q=4,
            num_betas=4,
            include_g_fields=True,
            include_g_couplings=True,
        )
    )
    train_script = SCRIPT_PATH.with_name("train_potts_pcd.py")
    file_records = []
    combined = hashlib.sha256()
    for path in sorted(data_dir.glob("*.csv")):
        digest = _sha256(path)
        file_records.append(
            {"path": str(path.resolve()), "size_bytes": path.stat().st_size, "sha256": digest}
        )
        combined.update(path.name.encode("utf-8"))
        combined.update(b"\0")
        combined.update(digest.encode("ascii"))
        combined.update(b"\n")
    config = {
        "dataset": "RAPT3",
        "data_dir": str(data_dir.resolve()),
        "split_json": str(split_path.resolve()),
        "seed": 123,
        "device": "cuda:0",
        "include_g_fields": True,
        "include_g_couplings": True,
        "sampling_strategy": "count_weighted",
        "epochs": 20000,
        "batch_size": 65536,
        "lr": 1e-4,
        "cd_steps": 2,
        "l2_lambda": 1e-3,
        "log_interval": 500,
        "checkpoint_interval": 5000,
        "output_dir": str(tmp_path),
    }
    provenance = {
        "dataset": "RAPT3",
        "data": {
            "directory": str(data_dir.resolve()),
            "combined_sha256": combined.hexdigest(),
            "files": file_records,
        },
        "split": {
            "path": str(split_path.resolve()),
            "size_bytes": split_path.stat().st_size,
            "sha256": _sha256(split_path),
        },
        "script": {"path": str(train_script.resolve()), "sha256": _sha256(train_script)},
        "code": eval_potts_pcd.build_code_provenance(eval_potts_pcd.TRAINING_CODE_DEPENDENCIES),
    }
    checkpoint_path = tmp_path / "checkpoint.pth"
    torch.save(
        {
            "epoch": 19999,
            "model_state_dict": model.state_dict(),
            "spec": {
                "D": 40,
                "Q": 4,
                "num_betas": 4,
                "include_g_fields": True,
                "include_g_couplings": True,
            },
            "config": config,
            "provenance": provenance,
        },
        checkpoint_path,
    )

    fixed_evaluation = eval_potts_pcd.ModelEvaluation(
        reconstruction=eval_potts_pcd.ReconstructionMetrics(
            hamming_per_nt=torch.full((200,), 0.25),
            legacy_onehot_mse=torch.full((200,), 0.125),
            hamming_per_nt_mean=0.25,
            hamming_per_nt_std=0.0,
            legacy_onehot_mse_mean=0.125,
            legacy_onehot_mse_std=0.0,
        ),
        energy=torch.ones(69),
        log_z=2.0,
        nll=torch.full((69,), 3.0),
        nll_per_nt=torch.full((69,), 0.075),
        nll_per_nt_mean=0.075,
        nll_per_nt_std=0.0,
        sem_log_z=0.1,
    )
    monkeypatch.setattr(eval_potts_pcd, "evaluate_model", lambda **_kwargs: fixed_evaluation)
    monkeypatch.setitem(
        eval_potts_pcd.CANONICAL_SPLIT_FILE_SHA256,
        "RAPT3",
        frozenset({_sha256(split_path)}),
    )
    monkeypatch.setitem(
        eval_potts_pcd.CANONICAL_SPLIT_SEQUENCE_SHA256,
        "RAPT3",
        eval_potts_pcd.split_sequence_sha256(split_path),
    )

    result_path = tmp_path / "eval_result.json"
    nll_source_path = tmp_path / "nll_per_sequence.csv"
    reconstruction_source_path = tmp_path / "reconstruction_per_sequence.csv"
    exit_code = eval_potts_pcd.main(
        [
            "--target",
            "Integrin",
            "--dataset",
            "RAPT3",
            "--training-seed",
            "123",
            "--data-dir",
            str(data_dir),
            "--split-json",
            str(split_path),
            "--checkpoint",
            str(checkpoint_path),
            "--output",
            str(result_path),
            "--nll-per-sequence-output",
            str(nll_source_path),
            "--reconstruction-per-sequence-output",
            str(reconstruction_source_path),
            "--device",
            "cpu",
            "--final-round",
            "6",
            "--expected-n",
            "69",
        ]
    )

    assert exit_code == 0
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["schema_version"] == 2
    assert result["evaluation_seed"] == {"reconstruction": 1234, "ais": 1234}
    assert result["nll"]["sem_log_z"] == pytest.approx(0.1)
    assert result["nll"]["n_sequences"] == 69
    assert result["reconstruction"]["n_sequences"] == 200
    assert result["reconstruction"]["sort"] == "read_count_desc_final_csv_order"
    assert result["model"]["checkpoint_config"]["seed"] == 123
    assert result["provenance"]["training_code"] == provenance["code"]
    assert result["provenance"]["evaluation_code"] == eval_potts_pcd.build_code_provenance(
        eval_potts_pcd.EVALUATION_CODE_DEPENDENCIES
    )
    environment = result["provenance"]["environment"]
    assert environment["python"] == sys.version
    assert environment["numpy"]
    assert environment["pandas"]
    assert environment["torch"]
    assert environment["device"]["type"] == "cpu"
    nll_record = result["provenance"]["nll_per_sequence_csv"]
    reconstruction_record = result["provenance"]["reconstruction_per_sequence_csv"]
    assert nll_record["sha256"] == eval_potts_pcd.sha256_file(nll_source_path)
    assert nll_record["size"] == nll_source_path.stat().st_size
    assert reconstruction_record["sha256"] == eval_potts_pcd.sha256_file(reconstruction_source_path)
    assert reconstruction_record["size"] == reconstruction_source_path.stat().st_size
    assert len(pd.read_csv(nll_source_path)) == 69
    assert len(pd.read_csv(reconstruction_source_path)) == 200


def test_main_rejects_noncanonical_training_config_before_evaluation(tmp_path: Path) -> None:
    checkpoint = {
        "epoch": 19999,
        "config": {
            "dataset": "RAPT3",
            "data_dir": str(tmp_path),
            "split_json": str(tmp_path / "split.json"),
            "seed": 123,
            "include_g_fields": True,
            "include_g_couplings": True,
            "sampling_strategy": "legacy_uniform",
            "epochs": 20000,
            "batch_size": 65536,
            "lr": 1e-4,
            "cd_steps": 2,
            "l2_lambda": 1e-3,
        },
    }

    with pytest.raises(ValueError, match="sampling_strategy"):
        eval_potts_pcd.validate_training_contract(
            checkpoint,
            dataset="RAPT3",
            training_seed=123,
            data_dir=tmp_path,
            split_json=tmp_path / "split.json",
        )


def test_model_contract_requires_jg_and_finite_state() -> None:
    spec = {
        "D": 40,
        "Q": 4,
        "num_betas": 4,
        "include_g_fields": True,
        "include_g_couplings": True,
    }
    model = MultiBetaPottsDCA(PottsDCASpec(**spec))
    missing_jg = {"spec": spec, "model_state_dict": dict(model.state_dict())}
    missing_jg["model_state_dict"].pop("J_G")
    with pytest.raises(ValueError, match="missing required J_G"):
        eval_potts_pcd.validate_model_contract(missing_jg, dataset="RAPT3")

    nonfinite_state = dict(model.state_dict())
    nonfinite_state["J_G"] = nonfinite_state["J_G"].clone()
    nonfinite_state["J_G"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        eval_potts_pcd.validate_model_contract(
            {"spec": spec, "model_state_dict": nonfinite_state}, dataset="RAPT3"
        )
