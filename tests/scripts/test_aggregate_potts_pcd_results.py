from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.analysis import aggregate_potts_pcd_results as aggregate


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAINING_CODE_DEPENDENCIES = (
    "scripts/analysis/train_potts_pcd.py",
    "selex_rbm/baselines/potts_dca.py",
    "selex_rbm/models.py",
    "selex_rbm/data/__init__.py",
    "selex_rbm/data/shared.py",
    "selex_rbm/utils.py",
)
EVALUATION_CODE_DEPENDENCIES = (
    "scripts/analysis/eval_potts_pcd.py",
    "selex_rbm/baselines/potts_dca.py",
    "selex_rbm/baselines/potts_dca_ais.py",
    "selex_rbm/models.py",
    "selex_rbm/utils.py",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hashed_record(path: Path) -> dict[str, object]:
    return {"path": str(path), "sha256": _sha256(path), "size": path.stat().st_size}


def _code_provenance(dependencies: tuple[str, ...]) -> dict[str, object]:
    files = []
    combined = hashlib.sha256()
    for relative_path in dependencies:
        digest = _sha256(PROJECT_ROOT / relative_path)
        files.append({"path": relative_path, "sha256": digest})
        combined.update(relative_path.encode("utf-8"))
        combined.update(b"\0")
        combined.update(digest.encode("ascii"))
        combined.update(b"\n")
    return {"combined_sha256": combined.hexdigest(), "files": files}


def _environment_provenance() -> dict[str, object]:
    return {
        "python": "3.11.test",
        "platform": "Linux-test",
        "numpy": str(np.__version__),
        "pandas": "2.test",
        "torch": "2.test",
        "torch_cuda": "12.test",
        "device": {
            "type": "cuda",
            "name": "Tesla V100-SXM2-32GB",
            "total_memory_bytes": 34_359_738_368,
            "compute_capability": "7.0",
        },
    }


def _sequence(index: int, length: int) -> str:
    alphabet = "ACGU"
    chars = ["A"] * length
    cursor = length - 1
    value = index
    while value:
        value, digit = divmod(value, 4)
        chars[cursor] = alphabet[digit]
        cursor -= 1
    return "".join(chars)


def _write_source_csvs(
    nll_path: Path,
    reconstruction_path: Path,
    *,
    contract: aggregate.TargetContract,
    seed: int,
    seed_index: int,
) -> dict[str, float]:
    nll = 0.8 + seed_index * 0.01
    recon_hamming = 0.2 + seed_index * 0.001
    recon_onehot = 0.1 + seed_index * 0.0005
    nll_total = nll * contract.sequence_length
    energy = -2.0 - seed_index * 0.1
    log_z = nll_total - energy
    nll_path.parent.mkdir(parents=True, exist_ok=True)
    with nll_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=aggregate.NLL_LONG_SOURCE_COLUMNS)
        writer.writeheader()
        for index in range(contract.expected_n_sequences):
            writer.writerow(
                {
                    "target": contract.target,
                    "dataset": contract.dataset,
                    "training_seed": seed,
                    "sequence": _sequence(index, contract.sequence_length),
                    "read_count": 1000 - index,
                    "energy": energy,
                    "log_z": log_z,
                    "nll": nll_total,
                    "nll_per_nt": nll,
                }
            )
    with reconstruction_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=aggregate.RECONSTRUCTION_LONG_SOURCE_COLUMNS)
        writer.writeheader()
        for index in range(contract.expected_reconstruction_n):
            writer.writerow(
                {
                    "target": contract.target,
                    "dataset": contract.dataset,
                    "training_seed": seed,
                    "reconstruction_rank": index + 1,
                    "sequence": _sequence(index, contract.sequence_length),
                    "read_count": 1000 - index,
                    "recon_hamming_per_nt": recon_hamming,
                    "recon_onehot_mse": recon_onehot,
                }
            )
    return {
        "nll": nll,
        "log_z": log_z,
        "recon_hamming": recon_hamming,
        "recon_onehot": recon_onehot,
    }


def _make_complete_fixture(tmp_path: Path, dataset: str = "RAPT3") -> Path:
    contract = aggregate.TARGETS[dataset]
    raw_root = tmp_path / "raw"
    inputs = tmp_path / "inputs" / dataset
    inputs.mkdir(parents=True)

    count_files = []
    for beta_idx in range(contract.num_betas):
        count_path = inputs / f"round_{beta_idx}.csv"
        count_path.write_text(f"round,{beta_idx}\n", encoding="utf-8")
        count_files.append(_hashed_record(count_path))
    split_path = inputs / "split_info.json"
    split_path.write_text('{"seed":1234}\n', encoding="utf-8")
    split = _hashed_record(split_path)
    final_round = count_files[-1]
    training_script_path = PROJECT_ROOT / "scripts/analysis/train_potts_pcd.py"
    evaluation_script_path = PROJECT_ROOT / "scripts/analysis/eval_potts_pcd.py"
    training_code = _code_provenance(TRAINING_CODE_DEPENDENCIES)
    evaluation_code = _code_provenance(EVALUATION_CODE_DEPENDENCIES)
    environment = _environment_provenance()

    for seed_index, seed in enumerate(aggregate.SEEDS):
        run_dir = raw_root / dataset / f"seed_{seed}"
        run_dir.mkdir(parents=True)
        checkpoint = run_dir / "checkpoint_epoch_19999.pth"
        checkpoint.write_bytes(f"checkpoint:{dataset}:{seed}".encode())
        nll_per_sequence = run_dir / "nll_per_sequence.csv"
        reconstruction_per_sequence = run_dir / "reconstruction_per_sequence.csv"
        metrics = _write_source_csvs(
            nll_per_sequence,
            reconstruction_per_sequence,
            contract=contract,
            seed=seed,
            seed_index=seed_index,
        )
        payload = {
            "schema_version": aggregate.SCHEMA_VERSION,
            "target": contract.target,
            "dataset": dataset,
            "training_seed": seed,
            "n_sequences": contract.expected_n_sequences,
            "expected_n_sequences": contract.expected_n_sequences,
            "reconstruction_n_sequences": contract.expected_reconstruction_n,
            "rc_threshold": 5,
            "final_round": contract.final_round,
            "final_beta_idx": contract.final_beta_idx,
            "round_numbers": list(aggregate.EXPECTED_ROUNDS[dataset]),
            "evaluation_seed": {"reconstruction": 1234, "ais": 1234},
            "reconstruction": {
                "selection": "final_round_top_n_test_by_read_count",
                "n_sequences": contract.expected_reconstruction_n,
                "top_n": contract.expected_reconstruction_n,
                "sort": "read_count_desc_final_csv_order",
                "n_samples": 50,
                "hamming_per_nt_mean": metrics["recon_hamming"],
                "hamming_per_nt_std": 0.0,
                "legacy_onehot_mse_mean": metrics["recon_onehot"],
                "legacy_onehot_mse_std": 0.0,
            },
            "nll": {
                "selection": "final_round_test_rc_threshold",
                "n_sequences": contract.expected_n_sequences,
                "rc_threshold": 5,
                "per_nt_mean": metrics["nll"],
                "per_nt_std": 0.0,
                "log_z": metrics["log_z"],
                "sem_log_z": 0.03,
                "sem_nll_per_nt": 0.03 / contract.sequence_length,
                "averaging": "unweighted mean over selected test sequences",
            },
            "ais": dict(aggregate.EXPECTED_AIS),
            "model": {
                "spec": {
                    "D": contract.sequence_length,
                    "Q": 4,
                    "num_betas": contract.num_betas,
                    "include_g_fields": True,
                    "include_g_couplings": True,
                },
                "beta_schedule": list(range(contract.num_betas)),
                "checkpoint_config": {
                    "dataset": dataset,
                    "data_dir": str(inputs),
                    "split_json": str(split_path),
                    "seed": seed,
                    "device": f"cuda:{seed_index % 2}",
                    "include_g_fields": True,
                    "include_g_couplings": True,
                    "sampling_strategy": "count_weighted",
                    "epochs": 20000,
                    "batch_size": 65536,
                    "lr": 0.0001,
                    "cd_steps": 2,
                    "l2_lambda": 0.001,
                    "checkpoint_interval": 5000,
                    "output_dir": str(run_dir),
                },
            },
            "provenance": {
                "checkpoint": _hashed_record(checkpoint),
                "count_files": count_files,
                "split": split,
                "final_round_csv": final_round,
                "training_script": _hashed_record(training_script_path),
                "evaluation_script": _hashed_record(evaluation_script_path),
                "training_code": training_code,
                "evaluation_code": evaluation_code,
                "environment": environment,
                "nll_per_sequence_csv": _hashed_record(nll_per_sequence),
                "reconstruction_per_sequence_csv": _hashed_record(reconstruction_per_sequence),
            },
        }
        (run_dir / "eval_result.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return raw_root


def _rewrite_payload(path: Path, mutate) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _rewrite_source(path: Path, mutate) -> None:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        rows = list(reader)
    mutate(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    eval_path = path.with_name("eval_result.json")
    provenance_key = (
        "nll_per_sequence_csv"
        if path.name == "nll_per_sequence.csv"
        else "reconstruction_per_sequence_csv"
    )
    _rewrite_payload(
        eval_path,
        lambda payload: payload["provenance"].__setitem__(provenance_key, _hashed_record(path)),
    )


def test_characterizes_legacy_sample_standard_deviation() -> None:
    """The historical ``*_std`` calculation remains available as sample SD."""

    values = [0.8 + index * 0.02 for index in range(10)]
    summary = aggregate.summarize_values(values)

    assert summary["sd_sample"] == np.std(values, ddof=1)
    assert summary["sd_population"] == np.std(values, ddof=0)


def test_aggregate_writes_target_scoped_auditable_outputs(tmp_path: Path) -> None:
    raw_root = _make_complete_fixture(tmp_path)

    output_dir = aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")

    assert output_dir == raw_root / "aggregates" / "RAPT3"
    assert {path.name for path in output_dir.iterdir()} == {
        "aggregate.json",
        "seed_summary.csv",
        "nll_source_data_long.csv",
        "reconstruction_source_data_long.csv",
    }
    payload = json.loads((output_dir / "aggregate.json").read_text(encoding="utf-8"))
    expected_nll = [0.8 + index * 0.01 for index in range(10)]
    assert payload["target"] == "Integrin"
    assert payload["dataset"] == "RAPT3"
    assert payload["seeds"] == list(aggregate.SEEDS)
    assert payload["n_seeds"] == 10
    assert payload["metrics"]["nll_per_nt"]["sd_population"] == pytest.approx(
        np.std(expected_nll, ddof=0)
    )
    assert payload["metrics"]["nll_per_nt"]["sd_sample"] == pytest.approx(
        np.std(expected_nll, ddof=1)
    )
    assert payload["nll_per_nt_std"] == payload["metrics"]["nll_per_nt"]["sd_sample"]
    assert "test_recon_mean" not in payload
    assert "test_recon_std" not in payload
    assert payload["legacy_recon_onehot_mse_mean"] == payload["metrics"]["recon_onehot_mse"]["mean"]
    assert (
        payload["legacy_recon_onehot_mse_std_sample"]
        == payload["metrics"]["recon_onehot_mse"]["sd_sample"]
    )
    assert payload["provenance"]["training_code"] == _code_provenance(TRAINING_CODE_DEPENDENCIES)
    assert payload["provenance"]["evaluation_code"] == _code_provenance(
        EVALUATION_CODE_DEPENDENCIES
    )
    assert payload["provenance"]["environment"] == _environment_provenance()
    assert payload["source_data"]["seed_summary_csv"]["sha256"] == _sha256(
        output_dir / "seed_summary.csv"
    )
    assert payload["source_data"]["nll_long_source_csv"]["sha256"] == _sha256(
        output_dir / "nll_source_data_long.csv"
    )
    assert payload["source_data"]["reconstruction_long_source_csv"]["sha256"] == _sha256(
        output_dir / "reconstruction_source_data_long.csv"
    )
    with (output_dir / "nll_source_data_long.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 10 * aggregate.TARGETS["RAPT3"].expected_n_sequences
    assert {int(row["training_seed"]) for row in rows} == set(aggregate.SEEDS)
    with (output_dir / "reconstruction_source_data_long.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        reconstruction_rows = list(csv.DictReader(handle))
    assert len(reconstruction_rows) == 10 * 200


def test_missing_seed_fails_before_output_is_created(tmp_path: Path) -> None:
    raw_root = _make_complete_fixture(tmp_path)
    missing = raw_root / "RAPT3" / f"seed_{aggregate.SEEDS[-1]}" / "eval_result.json"
    missing.unlink()

    with pytest.raises(aggregate.AggregationError, match="missing required seed results"):
        aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")

    assert not (raw_root / "aggregates").exists()


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda payload: payload.__setitem__("target", "TG2"), "target mismatch"),
        (lambda payload: payload.__setitem__("n_sequences", 68), "n mismatch"),
        (
            lambda payload: payload["model"]["spec"].__setitem__("include_g_couplings", False),
            "include_g_couplings mismatch",
        ),
        (lambda payload: payload["ais"].__setitem__("chains", 64), "ais.chains mismatch"),
    ],
)
def test_protocol_mismatch_fails_closed(tmp_path: Path, mutation, message: str) -> None:
    raw_root = _make_complete_fixture(tmp_path)
    eval_path = raw_root / "RAPT3" / f"seed_{aggregate.SEEDS[0]}" / "eval_result.json"
    _rewrite_payload(eval_path, mutation)

    with pytest.raises(aggregate.AggregationError, match=message):
        aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sampling_strategy", "legacy_uniform"),
        ("epochs", 1),
        ("cd_steps", 1),
        ("checkpoint_interval", 2000),
        ("device", "cpu"),
    ],
)
def test_training_protocol_mismatch_fails_closed(tmp_path: Path, field: str, value: object) -> None:
    raw_root = _make_complete_fixture(tmp_path)
    eval_path = raw_root / "RAPT3" / f"seed_{aggregate.SEEDS[0]}" / "eval_result.json"
    _rewrite_payload(
        eval_path,
        lambda payload: payload["model"]["checkpoint_config"].__setitem__(field, value),
    )

    with pytest.raises(aggregate.AggregationError, match=field):
        aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")


def test_evaluation_seed_must_be_exactly_1234(tmp_path: Path) -> None:
    raw_root = _make_complete_fixture(tmp_path)
    for seed in aggregate.SEEDS:
        eval_path = raw_root / "RAPT3" / f"seed_{seed}" / "eval_result.json"
        _rewrite_payload(
            eval_path,
            lambda payload: payload.__setitem__(
                "evaluation_seed", {"reconstruction": 999, "ais": 999}
            ),
        )

    with pytest.raises(aggregate.AggregationError, match="evaluation_seed"):
        aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")


def test_source_read_count_below_threshold_fails_closed(tmp_path: Path) -> None:
    raw_root = _make_complete_fixture(tmp_path)
    source_path = raw_root / "RAPT3" / f"seed_{aggregate.SEEDS[0]}" / "nll_per_sequence.csv"
    _rewrite_source(source_path, lambda rows: rows[0].__setitem__("read_count", "4"))

    with pytest.raises(aggregate.AggregationError, match="read_count.*>= 5"):
        aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")


def test_source_nll_identity_mismatch_fails_closed(tmp_path: Path) -> None:
    raw_root = _make_complete_fixture(tmp_path)
    source_path = raw_root / "RAPT3" / f"seed_{aggregate.SEEDS[0]}" / "nll_per_sequence.csv"
    _rewrite_source(source_path, lambda rows: rows[0].__setitem__("nll", "999"))

    with pytest.raises(aggregate.AggregationError, match=r"nll != energy \+ log_z"):
        aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")


def test_reconstruction_source_is_independent_top_200(tmp_path: Path) -> None:
    raw_root = _make_complete_fixture(tmp_path)
    source_path = (
        raw_root / "RAPT3" / f"seed_{aggregate.SEEDS[0]}" / "reconstruction_per_sequence.csv"
    )
    _rewrite_source(
        source_path,
        lambda rows: rows[0].__setitem__("reconstruction_rank", "2"),
    )

    with pytest.raises(aggregate.AggregationError, match="ranks must be 1..200"):
        aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")


def test_nll_rc5_set_must_be_subset_of_reconstruction_top_200(tmp_path: Path) -> None:
    raw_root = _make_complete_fixture(tmp_path)
    source_path = raw_root / "RAPT3" / f"seed_{aggregate.SEEDS[0]}" / "nll_per_sequence.csv"
    _rewrite_source(
        source_path,
        lambda rows: rows[0].__setitem__(
            "sequence", _sequence(500, aggregate.TARGETS["RAPT3"].sequence_length)
        ),
    )

    with pytest.raises(aggregate.AggregationError, match="not a subset"):
        aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")


def test_reported_standard_deviation_is_recomputed(tmp_path: Path) -> None:
    raw_root = _make_complete_fixture(tmp_path)
    eval_path = raw_root / "RAPT3" / f"seed_{aggregate.SEEDS[0]}" / "eval_result.json"
    _rewrite_payload(
        eval_path,
        lambda payload: payload["nll"].__setitem__("per_nt_std", 0.25),
    )

    with pytest.raises(aggregate.AggregationError, match="std mismatch"):
        aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")


def test_tampered_source_data_hash_fails_closed(tmp_path: Path) -> None:
    raw_root = _make_complete_fixture(tmp_path)
    source_path = raw_root / "RAPT3" / f"seed_{aggregate.SEEDS[0]}" / "nll_per_sequence.csv"
    source_path.write_text(source_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(aggregate.AggregationError, match="SHA-256 mismatch"):
        aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")


@pytest.mark.parametrize("field", ["files", "combined_sha256"])
def test_tampered_training_code_provenance_fails_closed(tmp_path: Path, field: str) -> None:
    raw_root = _make_complete_fixture(tmp_path)
    eval_path = raw_root / "RAPT3" / f"seed_{aggregate.SEEDS[0]}" / "eval_result.json"

    def mutate(payload: dict[str, object]) -> None:
        training_code = payload["provenance"]["training_code"]
        if field == "files":
            training_code["files"][0]["sha256"] = "0" * 64
        else:
            training_code["combined_sha256"] = "0" * 64

    _rewrite_payload(eval_path, mutate)

    with pytest.raises(aggregate.AggregationError, match="training_code.*SHA-256"):
        aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")


def test_evaluation_code_requires_exact_dependency_set(tmp_path: Path) -> None:
    raw_root = _make_complete_fixture(tmp_path)
    eval_path = raw_root / "RAPT3" / f"seed_{aggregate.SEEDS[0]}" / "eval_result.json"
    _rewrite_payload(
        eval_path,
        lambda payload: payload["provenance"]["evaluation_code"]["files"].pop(),
    )

    with pytest.raises(aggregate.AggregationError, match="evaluation_code.*dependency set"):
        aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")


def test_cross_seed_environment_mismatch_fails_closed(tmp_path: Path) -> None:
    raw_root = _make_complete_fixture(tmp_path)
    eval_path = raw_root / "RAPT3" / f"seed_{aggregate.SEEDS[1]}" / "eval_result.json"
    _rewrite_payload(
        eval_path,
        lambda payload: payload["provenance"]["environment"]["device"].__setitem__(
            "name", "different GPU"
        ),
    )

    with pytest.raises(aggregate.AggregationError, match="environment"):
        aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")


def test_cross_seed_split_mismatch_fails_closed(tmp_path: Path) -> None:
    raw_root = _make_complete_fixture(tmp_path)
    eval_path = raw_root / "RAPT3" / f"seed_{aggregate.SEEDS[1]}" / "eval_result.json"
    alternate_split = tmp_path / "alternate_split.json"
    alternate_split.write_text('{"seed":999}\n', encoding="utf-8")
    _rewrite_payload(
        eval_path,
        lambda payload: payload["provenance"].__setitem__("split", _hashed_record(alternate_split)),
    )

    with pytest.raises(aggregate.AggregationError, match="split"):
        aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")


def test_nonempty_target_output_requires_explicit_overwrite(tmp_path: Path) -> None:
    raw_root = _make_complete_fixture(tmp_path)
    output_dir = aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")

    with pytest.raises(aggregate.AggregationError, match="refusing to overwrite"):
        aggregate.aggregate_dataset(raw_root=raw_root, dataset="RAPT3")

    rewritten = aggregate.aggregate_dataset(
        raw_root=raw_root,
        dataset="RAPT3",
        overwrite=True,
    )
    assert rewritten == output_dir
