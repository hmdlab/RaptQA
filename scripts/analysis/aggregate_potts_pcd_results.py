#!/usr/bin/env python3
"""Validate and aggregate the paper Potts-PCD evaluation artifacts.

The paper comparison is a fixed three-target, ten-training-seed protocol.  This
aggregator deliberately fails closed: a missing seed, a mismatched protocol,
or an unverifiable source-data hash aborts the run before any aggregate output
is written.

Expected input layout::

    RAW_ROOT/
      RAPT3/seed_123/eval_result.json
      RAPT3/seed_123/nll_per_sequence.csv
      RAPT3/seed_123/reconstruction_per_sequence.csv
      RAPT3/seed_456/eval_result.json
      ...

Outputs are target-scoped to prevent one target from overwriting another::

    OUTPUT_ROOT/RAPT3/
      aggregate.json
      seed_summary.csv
      nll_source_data_long.csv
      reconstruction_source_data_long.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = 2
SEEDS = (123, 456, 789, 1337, 4242, 9001, 10007, 16180339, 27182818, 31415926)
RC_THRESHOLD = 5
EXPECTED_EVALUATION_SEED = 1234
EXPECTED_AIS = {
    "chains": 128,
    "intermediates": 1000,
    "gibbs_sweeps": 2,
    "alpha": 4.0,
}
EXPECTED_TRAINING_CONFIG = {
    "sampling_strategy": "count_weighted",
    "epochs": 20000,
    "batch_size": 65536,
    "lr": 0.0001,
    "cd_steps": 2,
    "l2_lambda": 0.001,
    "checkpoint_interval": 5000,
    "include_g_fields": True,
    "include_g_couplings": True,
}
EXPECTED_ROUNDS = {
    "RAPT3": (3, 4, 5, 6),
    "RAPT4": (1, 2, 3, 4, 5, 6),
    "RAPT1": (0, 1, 2, 3, 4, 5, 6, 7, 8),
}
REQUIRED_NLL_SOURCE_COLUMNS = (
    "target",
    "dataset",
    "training_seed",
    "sequence",
    "read_count",
    "energy",
    "log_z",
    "nll",
    "nll_per_nt",
)
REQUIRED_RECONSTRUCTION_SOURCE_COLUMNS = (
    "target",
    "dataset",
    "training_seed",
    "reconstruction_rank",
    "sequence",
    "read_count",
    "recon_hamming_per_nt",
    "recon_onehot_mse",
)
NLL_LONG_SOURCE_COLUMNS = (
    "target",
    "dataset",
    "training_seed",
    "sequence",
    "read_count",
    "energy",
    "log_z",
    "nll",
    "nll_per_nt",
)
RECONSTRUCTION_LONG_SOURCE_COLUMNS = (
    "target",
    "dataset",
    "training_seed",
    "reconstruction_rank",
    "sequence",
    "read_count",
    "recon_hamming_per_nt",
    "recon_onehot_mse",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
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


class AggregationError(RuntimeError):
    """Raised when an input artifact violates the fixed paper protocol."""


@dataclass(frozen=True)
class TargetContract:
    dataset: str
    target: str
    sequence_length: int
    num_betas: int
    final_round: int
    final_beta_idx: int
    expected_n_sequences: int
    expected_reconstruction_n: int = 200


TARGETS: dict[str, TargetContract] = {
    "RAPT3": TargetContract("RAPT3", "Integrin", 40, 4, 6, 3, 69),
    "RAPT4": TargetContract("RAPT4", "hFGF9", 35, 6, 6, 5, 79),
    "RAPT1": TargetContract("RAPT1", "TG2", 30, 9, 8, 8, 58),
}


@dataclass(frozen=True)
class ValidatedSeedResult:
    seed: int
    eval_path: Path
    eval_sha256: str
    payload: Mapping[str, Any]
    spec: Mapping[str, Any]
    checkpoint_config: Mapping[str, Any]
    beta_schedule: tuple[float, ...]
    ais: Mapping[str, Any]
    evaluation_seed: Mapping[str, Any]
    checkpoint: Mapping[str, Any]
    training_script: Mapping[str, Any]
    evaluation_script: Mapping[str, Any]
    training_code: Mapping[str, Any]
    evaluation_code: Mapping[str, Any]
    environment: Mapping[str, Any]
    count_files: tuple[Mapping[str, Any], ...]
    split: Mapping[str, Any]
    final_round_csv: Mapping[str, Any]
    nll_source_csv: Path
    nll_source_sha256: str
    nll_source_rows: tuple[Mapping[str, str], ...]
    reconstruction_source_csv: Path
    reconstruction_source_sha256: str
    reconstruction_source_rows: tuple[Mapping[str, str], ...]
    nll_per_nt_mean: float
    nll_per_nt_std: float
    sem_log_z: float
    sem_nll_per_nt: float
    recon_hamming_per_nt_mean: float
    recon_hamming_per_nt_std: float
    recon_onehot_mse_mean: float
    recon_onehot_mse_std: float


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AggregationError(message)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _as_mapping(value: Any, *, context: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{context} must be a JSON object")
    return value


def _finite_float(value: Any, *, context: str, nonnegative: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise AggregationError(f"{context} must be numeric, got {value!r}") from exc
    _require(math.isfinite(result), f"{context} must be finite, got {result!r}")
    if nonnegative:
        _require(result >= 0.0, f"{context} must be non-negative, got {result!r}")
    return result


def _resolve_artifact_path(raw_path: Any, *, relative_to: Path, context: str) -> Path:
    _require(isinstance(raw_path, str) and raw_path.strip(), f"{context}.path is required")
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = relative_to / path
    return path.resolve()


def _validate_hashed_file(
    record: Any,
    *,
    relative_to: Path,
    context: str,
) -> dict[str, Any]:
    obj = _as_mapping(record, context=context)
    path = _resolve_artifact_path(obj.get("path"), relative_to=relative_to, context=context)
    expected_sha = str(obj.get("sha256", "")).lower()
    _require(_SHA256_RE.fullmatch(expected_sha) is not None, f"{context}.sha256 is invalid")
    _require(path.is_file(), f"{context} file is missing: {path}")
    actual_sha = _sha256_file(path)
    _require(
        actual_sha == expected_sha,
        f"{context} SHA-256 mismatch for {path}: expected {expected_sha}, got {actual_sha}",
    )
    size = path.stat().st_size
    if "size" in obj:
        _require(int(obj["size"]) == size, f"{context}.size mismatch for {path}")
    return {"path": str(path), "sha256": actual_sha, "size": size}


def _validate_code_provenance(
    record: Any,
    *,
    expected_dependencies: Sequence[str],
    context: str,
) -> dict[str, Any]:
    obj = _as_mapping(record, context=context)
    _require(
        set(obj) == {"combined_sha256", "files"},
        f"{context} must contain only combined_sha256 and files",
    )
    files = obj.get("files")
    _require(isinstance(files, list), f"{context}.files must be a list")
    expected = tuple(expected_dependencies)
    paths = [item.get("path") if isinstance(item, Mapping) else None for item in files]
    _require(
        all(isinstance(path, str) for path in paths)
        and len(paths) == len(set(paths))
        and tuple(paths) == expected,
        f"{context} must contain the exact dependency set in canonical order",
    )

    combined = hashlib.sha256()
    validated_files: list[dict[str, str]] = []
    for index, (item, relative_path) in enumerate(zip(files, expected)):
        item = _as_mapping(item, context=f"{context}.files[{index}]")
        _require(
            set(item) == {"path", "sha256"},
            f"{context}.files[{index}] must contain only path and sha256",
        )
        stored_digest = item.get("sha256")
        _require(
            isinstance(stored_digest, str) and _SHA256_RE.fullmatch(stored_digest) is not None,
            f"{context}.files[{index}].sha256 is invalid",
        )
        candidate = Path(relative_path)
        _require(not candidate.is_absolute(), f"{context} dependency path must be relative")
        path = (_PROJECT_ROOT / candidate).resolve()
        try:
            path.relative_to(_PROJECT_ROOT)
        except ValueError as exc:
            raise AggregationError(f"{context} dependency escapes the project root") from exc
        _require(path.is_file(), f"{context} dependency is missing: {path}")
        current_digest = _sha256_file(path)
        _require(
            stored_digest == current_digest,
            f"{context} SHA-256 mismatch for {relative_path}: "
            f"expected {stored_digest}, got {current_digest}",
        )
        validated_files.append({"path": relative_path, "sha256": current_digest})
        combined.update(relative_path.encode("utf-8"))
        combined.update(b"\0")
        combined.update(current_digest.encode("ascii"))
        combined.update(b"\n")

    stored_combined = obj.get("combined_sha256")
    _require(
        isinstance(stored_combined, str) and _SHA256_RE.fullmatch(stored_combined) is not None,
        f"{context}.combined_sha256 is invalid",
    )
    _require(
        stored_combined == combined.hexdigest(),
        f"{context} combined SHA-256 mismatch",
    )
    return {"combined_sha256": stored_combined, "files": validated_files}


def _training_seed(payload: Mapping[str, Any], *, context: str) -> int:
    candidates: list[tuple[str, Any]] = []
    for key in ("training_seed", "seed"):
        if key in payload:
            candidates.append((key, payload[key]))
    model = payload.get("model")
    if isinstance(model, Mapping):
        checkpoint_config = model.get("checkpoint_config")
        if isinstance(checkpoint_config, Mapping) and "seed" in checkpoint_config:
            candidates.append(("model.checkpoint_config.seed", checkpoint_config["seed"]))
    _require(bool(candidates), f"{context} does not record the training seed")
    try:
        values = [(name, int(value)) for name, value in candidates]
    except (TypeError, ValueError) as exc:
        raise AggregationError(f"{context} has a non-integer training seed") from exc
    unique = {value for _, value in values}
    _require(len(unique) == 1, f"{context} has conflicting training seeds: {values}")
    return values[0][1]


def _validate_checkpoint_config(
    raw_config: Any,
    *,
    contract: TargetContract,
    expected_seed: int,
    eval_path: Path,
) -> dict[str, Any]:
    """Validate the training settings recorded inside the evaluated checkpoint."""

    context = f"{eval_path}.model.checkpoint_config"
    config = dict(_as_mapping(raw_config, context=context))
    _require(config.get("dataset") == contract.dataset, f"{context}.dataset mismatch")
    try:
        training_seed = int(config.get("seed"))
    except (TypeError, ValueError) as exc:
        raise AggregationError(f"{context}.seed must be an integer") from exc
    _require(training_seed == expected_seed, f"{context}.seed mismatch")

    for key, expected in EXPECTED_TRAINING_CONFIG.items():
        _require(key in config, f"{context}.{key} is required")
        actual = config[key]
        if isinstance(expected, float):
            try:
                matches = float(actual) == expected
            except (TypeError, ValueError):
                matches = False
        elif isinstance(expected, bool):
            matches = isinstance(actual, bool) and actual is expected
        else:
            matches = actual == expected
        _require(matches, f"{context}.{key} mismatch: expected {expected!r}, got {actual!r}")

    device = config.get("device")
    _require(
        isinstance(device, str) and re.fullmatch(r"cuda(?::\d+)?", device) is not None,
        f"{context}.device must be CUDA, got {device!r}",
    )

    output_dir = config.get("output_dir")
    _require(
        isinstance(output_dir, str)
        and Path(output_dir).expanduser().resolve() == eval_path.parent.resolve(),
        f"{context}.output_dir mismatch",
    )
    return config


def _source_artifact_record(payload: Mapping[str, Any], *, key: str) -> Any:
    provenance = _as_mapping(payload.get("provenance"), context="eval result provenance")
    record = _as_mapping(provenance.get(key), context=f"provenance.{key}")
    _require(
        isinstance(record.get("path"), str) and isinstance(record.get("sha256"), str),
        f"provenance.{key} must record both path and SHA-256",
    )
    return record


def _read_nll_source_rows(
    path: Path,
    *,
    contract: TargetContract,
    seed: int,
    expected_n: int,
) -> tuple[Mapping[str, str], ...]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        missing = [column for column in REQUIRED_NLL_SOURCE_COLUMNS if column not in fieldnames]
        _require(not missing, f"{path} is missing NLL source-data columns: {missing}")
        rows = tuple(dict(row) for row in reader)

    _require(len(rows) == expected_n, f"{path} has {len(rows)} rows; expected {expected_n}")
    sequences: list[str] = []
    log_z_values: list[float] = []
    for row_index, row in enumerate(rows, start=2):
        prefix = f"{path}:{row_index}"
        _require(row["target"] == contract.target, f"{prefix} target mismatch")
        _require(row["dataset"] == contract.dataset, f"{prefix} dataset mismatch")
        _require(int(row["training_seed"]) == seed, f"{prefix} training_seed mismatch")
        sequence = row["sequence"].strip().upper().replace("T", "U")
        _require(len(sequence) == contract.sequence_length, f"{prefix} sequence length mismatch")
        _require(set(sequence) <= {"A", "C", "G", "U"}, f"{prefix} has invalid bases")
        sequences.append(sequence)
        read_count = _finite_float(
            row["read_count"], context=f"{prefix} read_count", nonnegative=True
        )
        _require(read_count >= RC_THRESHOLD, f"{prefix} read_count must be >= {RC_THRESHOLD}")
        values = {
            column: _finite_float(row[column], context=f"{prefix} {column}")
            for column in (
                "energy",
                "log_z",
                "nll",
                "nll_per_nt",
            )
        }
        log_z_values.append(values["log_z"])
        _require(
            bool(
                np.isclose(
                    values["nll"],
                    values["energy"] + values["log_z"],
                    rtol=1e-7,
                    atol=1e-8,
                )
            ),
            f"{prefix} nll != energy + log_z",
        )
        _require(
            bool(
                np.isclose(
                    values["nll_per_nt"],
                    values["nll"] / contract.sequence_length,
                    rtol=1e-7,
                    atol=1e-8,
                )
            ),
            f"{prefix} nll_per_nt != nll / sequence_length",
        )
    _require(len(set(sequences)) == len(sequences), f"{path} contains duplicate sequences")
    _require(
        bool(np.allclose(log_z_values, log_z_values[0], rtol=1e-7, atol=1e-8)),
        f"{path} contains sequence-dependent log_z values",
    )
    return rows


def _read_reconstruction_source_rows(
    path: Path,
    *,
    contract: TargetContract,
    seed: int,
) -> tuple[Mapping[str, str], ...]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        missing = [
            column for column in REQUIRED_RECONSTRUCTION_SOURCE_COLUMNS if column not in fieldnames
        ]
        _require(not missing, f"{path} is missing reconstruction source-data columns: {missing}")
        rows = tuple(dict(row) for row in reader)

    expected_n = contract.expected_reconstruction_n
    _require(len(rows) == expected_n, f"{path} has {len(rows)} rows; expected {expected_n}")
    parsed: list[tuple[int, float, str]] = []
    for row_index, row in enumerate(rows, start=2):
        prefix = f"{path}:{row_index}"
        _require(row["target"] == contract.target, f"{prefix} target mismatch")
        _require(row["dataset"] == contract.dataset, f"{prefix} dataset mismatch")
        _require(int(row["training_seed"]) == seed, f"{prefix} training_seed mismatch")
        rank = int(row["reconstruction_rank"])
        sequence = row["sequence"].strip().upper().replace("T", "U")
        _require(len(sequence) == contract.sequence_length, f"{prefix} sequence length mismatch")
        _require(set(sequence) <= {"A", "C", "G", "U"}, f"{prefix} has invalid bases")
        read_count = _finite_float(
            row["read_count"], context=f"{prefix} read_count", nonnegative=True
        )
        hamming = _finite_float(
            row["recon_hamming_per_nt"], context=f"{prefix} recon_hamming_per_nt"
        )
        onehot_mse = _finite_float(row["recon_onehot_mse"], context=f"{prefix} recon_onehot_mse")
        _require(0.0 <= hamming <= 1.0, f"{prefix} recon_hamming_per_nt is outside [0, 1]")
        _require(
            bool(np.isclose(onehot_mse, 0.5 * hamming, rtol=1e-7, atol=1e-8)),
            f"{prefix} recon_onehot_mse != 0.5 * recon_hamming_per_nt",
        )
        parsed.append((rank, read_count, sequence))

    ranks = [rank for rank, _, _ in parsed]
    sequences = [sequence for _, _, sequence in parsed]
    _require(
        sorted(ranks) == list(range(1, expected_n + 1)), f"{path} ranks must be 1..{expected_n}"
    )
    _require(len(set(sequences)) == expected_n, f"{path} contains duplicate sequences")
    rank_order = sorted(parsed, key=lambda item: item[0])
    ranked_counts = [count for _, count, _ in rank_order]
    _require(
        all(left >= right for left, right in zip(ranked_counts, ranked_counts[1:])),
        f"{path} reconstruction ranks are not non-increasing by read count",
    )
    return rows


def _validate_metric_moments(
    rows: Sequence[Mapping[str, str]],
    *,
    column: str,
    reported_mean: float,
    reported_std: float,
    context: str,
) -> None:
    values = np.asarray([float(row[column]) for row in rows], dtype=np.float64)
    actual_mean = float(np.mean(values))
    actual_std = float(np.std(values, ddof=0))
    _require(
        bool(np.isclose(actual_mean, reported_mean, rtol=1e-6, atol=1e-8)),
        f"{context} mean mismatch: JSON={reported_mean:.12g}, CSV={actual_mean:.12g}",
    )
    _require(
        bool(np.isclose(actual_std, reported_std, rtol=1e-6, atol=1e-8)),
        f"{context} std mismatch: JSON={reported_std:.12g}, CSV={actual_std:.12g}",
    )


def _validate_seed_result(
    eval_path: Path,
    *,
    contract: TargetContract,
    expected_seed: int,
) -> ValidatedSeedResult:
    context = str(eval_path)
    _require(eval_path.is_file(), f"missing seed {expected_seed}: {eval_path}")
    try:
        payload = json.loads(eval_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AggregationError(f"cannot read {context}: {exc}") from exc
    payload = _as_mapping(payload, context=context)

    _require(payload.get("schema_version") == SCHEMA_VERSION, f"{context} schema_version mismatch")
    _require(payload.get("target") == contract.target, f"{context} target mismatch")
    _require(payload.get("dataset") == contract.dataset, f"{context} dataset mismatch")
    seed = _training_seed(payload, context=context)
    _require(seed == expected_seed, f"{context} seed={seed}; expected {expected_seed}")

    n_sequences = int(payload.get("n_sequences", -1))
    expected_n = int(payload.get("expected_n_sequences", -1))
    _require(
        n_sequences == contract.expected_n_sequences == expected_n,
        f"{context} n mismatch: observed={n_sequences}, recorded_expected={expected_n}, "
        f"contract={contract.expected_n_sequences}",
    )
    reconstruction_n = int(payload.get("reconstruction_n_sequences", -1))
    _require(
        reconstruction_n == contract.expected_reconstruction_n,
        f"{context} reconstruction_n_sequences mismatch",
    )
    _require(
        int(payload.get("rc_threshold", -1)) == RC_THRESHOLD,
        f"{context} rc_threshold mismatch",
    )
    _require(
        int(payload.get("final_round", -1)) == contract.final_round,
        f"{context} final_round mismatch",
    )
    _require(
        int(payload.get("final_beta_idx", -1)) == contract.final_beta_idx,
        f"{context} final_beta_idx mismatch",
    )
    _require(
        tuple(payload.get("round_numbers", ())) == EXPECTED_ROUNDS[contract.dataset],
        f"{context} round_numbers mismatch",
    )

    evaluation_seed = _as_mapping(
        payload.get("evaluation_seed"), context=f"{context}.evaluation_seed"
    )
    _require(
        set(evaluation_seed) >= {"reconstruction", "ais"},
        f"{context}.evaluation_seed must contain reconstruction and ais",
    )
    evaluation_seed = {
        "reconstruction": int(evaluation_seed["reconstruction"]),
        "ais": int(evaluation_seed["ais"]),
    }
    _require(
        evaluation_seed
        == {
            "reconstruction": EXPECTED_EVALUATION_SEED,
            "ais": EXPECTED_EVALUATION_SEED,
        },
        f"{context}.evaluation_seed must be {EXPECTED_EVALUATION_SEED} for both analyses",
    )

    model = _as_mapping(payload.get("model"), context=f"{context}.model")
    spec = dict(_as_mapping(model.get("spec"), context=f"{context}.model.spec"))
    expected_spec = {
        "D": contract.sequence_length,
        "Q": 4,
        "num_betas": contract.num_betas,
        "include_g_fields": True,
        "include_g_couplings": True,
    }
    for key, expected in expected_spec.items():
        _require(spec.get(key) == expected, f"{context}.model.spec.{key} mismatch")
    try:
        beta_schedule = tuple(float(value) for value in model.get("beta_schedule", ()))
    except (TypeError, ValueError) as exc:
        raise AggregationError(f"{context}.model.beta_schedule must be numeric") from exc
    _require(
        len(beta_schedule) == contract.num_betas
        and all(math.isfinite(value) for value in beta_schedule)
        and all(left < right for left, right in zip(beta_schedule, beta_schedule[1:])),
        f"{context}.model.beta_schedule must be finite and strictly increasing",
    )
    checkpoint_config = _validate_checkpoint_config(
        model.get("checkpoint_config"),
        contract=contract,
        expected_seed=expected_seed,
        eval_path=eval_path,
    )

    ais = dict(_as_mapping(payload.get("ais"), context=f"{context}.ais"))
    for key, expected in EXPECTED_AIS.items():
        actual = ais.get(key)
        if isinstance(expected, float):
            _require(float(actual) == expected, f"{context}.ais.{key} mismatch")
        else:
            _require(int(actual) == expected, f"{context}.ais.{key} mismatch")
    ais = dict(EXPECTED_AIS)
    raw_ais = payload.get("ais")
    if isinstance(raw_ais, Mapping) and "eval_seed" in raw_ais:
        _require(
            int(raw_ais["eval_seed"]) == EXPECTED_EVALUATION_SEED,
            f"{context}.ais.eval_seed mismatch",
        )

    nll = _as_mapping(payload.get("nll"), context=f"{context}.nll")
    reconstruction = _as_mapping(payload.get("reconstruction"), context=f"{context}.reconstruction")
    _require(
        nll.get("selection") == "final_round_test_rc_threshold",
        f"{context}.nll.selection mismatch",
    )
    _require(int(nll.get("n_sequences", -1)) == n_sequences, f"{context}.nll.n_sequences mismatch")
    _require(
        int(nll.get("rc_threshold", -1)) == RC_THRESHOLD,
        f"{context}.nll.rc_threshold mismatch",
    )
    _require(
        nll.get("averaging") == "unweighted mean over selected test sequences",
        f"{context}.nll.averaging mismatch",
    )
    _require(
        reconstruction.get("selection") == "final_round_top_n_test_by_read_count",
        f"{context}.reconstruction.selection mismatch",
    )
    _require(
        int(reconstruction.get("n_sequences", -1)) == contract.expected_reconstruction_n,
        f"{context}.reconstruction.n_sequences mismatch",
    )
    _require(
        int(reconstruction.get("top_n", -1)) == contract.expected_reconstruction_n,
        f"{context}.reconstruction.top_n mismatch",
    )
    _require(
        reconstruction.get("sort") == "read_count_desc_final_csv_order",
        f"{context}.reconstruction.sort mismatch",
    )
    _require(
        int(reconstruction.get("n_samples", -1)) == 50,
        f"{context}.reconstruction.n_samples mismatch",
    )
    nll_mean = _finite_float(nll.get("per_nt_mean"), context=f"{context}.nll.per_nt_mean")
    nll_std = _finite_float(
        nll.get("per_nt_std"), context=f"{context}.nll.per_nt_std", nonnegative=True
    )
    reported_log_z = _finite_float(nll.get("log_z"), context=f"{context}.nll.log_z")
    sem_log_z = _finite_float(
        nll.get("sem_log_z"), context=f"{context}.nll.sem_log_z", nonnegative=True
    )
    sem_nll = _finite_float(
        nll.get("sem_nll_per_nt"), context=f"{context}.nll.sem_nll_per_nt", nonnegative=True
    )
    _require(
        bool(np.isclose(sem_nll, sem_log_z / contract.sequence_length, rtol=1e-7, atol=1e-10)),
        f"{context}.nll.sem_nll_per_nt != sem_log_z / sequence_length",
    )
    recon_hamming_mean = _finite_float(
        reconstruction.get("hamming_per_nt_mean"),
        context=f"{context}.reconstruction.hamming_per_nt_mean",
        nonnegative=True,
    )
    recon_hamming_std = _finite_float(
        reconstruction.get("hamming_per_nt_std"),
        context=f"{context}.reconstruction.hamming_per_nt_std",
        nonnegative=True,
    )
    recon_onehot_mean = _finite_float(
        reconstruction.get("legacy_onehot_mse_mean"),
        context=f"{context}.reconstruction.legacy_onehot_mse_mean",
        nonnegative=True,
    )
    recon_onehot_std = _finite_float(
        reconstruction.get("legacy_onehot_mse_std"),
        context=f"{context}.reconstruction.legacy_onehot_mse_std",
        nonnegative=True,
    )

    provenance = _as_mapping(payload.get("provenance"), context=f"{context}.provenance")
    checkpoint = _validate_hashed_file(
        provenance.get("checkpoint"), relative_to=eval_path.parent, context=f"{context}.checkpoint"
    )
    checkpoint_path = Path(checkpoint["path"])
    _require(
        checkpoint_path.parent == eval_path.parent.resolve(),
        f"{context}.checkpoint must be in the seed directory",
    )
    split = _validate_hashed_file(
        provenance.get("split"), relative_to=eval_path.parent, context=f"{context}.split"
    )
    final_round_csv = _validate_hashed_file(
        provenance.get("final_round_csv"),
        relative_to=eval_path.parent,
        context=f"{context}.final_round_csv",
    )
    training_script = _validate_hashed_file(
        provenance.get("training_script"),
        relative_to=eval_path.parent,
        context=f"{context}.training_script",
    )
    evaluation_script = _validate_hashed_file(
        provenance.get("evaluation_script"),
        relative_to=eval_path.parent,
        context=f"{context}.evaluation_script",
    )
    training_code = _validate_code_provenance(
        provenance.get("training_code"),
        expected_dependencies=TRAINING_CODE_DEPENDENCIES,
        context=f"{context}.training_code",
    )
    evaluation_code = _validate_code_provenance(
        provenance.get("evaluation_code"),
        expected_dependencies=EVALUATION_CODE_DEPENDENCIES,
        context=f"{context}.evaluation_code",
    )
    environment = dict(_as_mapping(provenance.get("environment"), context=f"{context}.environment"))
    _require(
        Path(training_script["path"]).name == "train_potts_pcd.py",
        f"{context}.training_script path mismatch",
    )
    _require(
        Path(evaluation_script["path"]).name == "eval_potts_pcd.py",
        f"{context}.evaluation_script path mismatch",
    )
    count_files_raw = provenance.get("count_files")
    _require(
        isinstance(count_files_raw, list) and count_files_raw, f"{context}.count_files is required"
    )
    count_files = tuple(
        _validate_hashed_file(
            item,
            relative_to=eval_path.parent,
            context=f"{context}.count_files[{index}]",
        )
        for index, item in enumerate(count_files_raw)
    )
    config_data_dir = Path(str(checkpoint_config.get("data_dir", ""))).expanduser().resolve()
    _require(
        all(Path(record["path"]).parent == config_data_dir for record in count_files),
        f"{context}.model.checkpoint_config.data_dir mismatch",
    )
    config_split = Path(str(checkpoint_config.get("split_json", ""))).expanduser().resolve()
    _require(
        config_split == Path(split["path"]),
        f"{context}.model.checkpoint_config.split_json mismatch",
    )

    nll_source_record = _validate_hashed_file(
        _source_artifact_record(payload, key="nll_per_sequence_csv"),
        relative_to=eval_path.parent,
        context=f"{context}.nll_per_sequence_csv",
    )
    nll_source_csv = Path(nll_source_record["path"])
    _require(
        nll_source_csv.parent == eval_path.parent.resolve()
        and nll_source_csv.name == "nll_per_sequence.csv",
        f"{context}.nll_per_sequence_csv path mismatch",
    )
    nll_source_rows = _read_nll_source_rows(
        nll_source_csv,
        contract=contract,
        seed=seed,
        expected_n=n_sequences,
    )
    _require(
        bool(
            np.isclose(
                reported_log_z,
                float(nll_source_rows[0]["log_z"]),
                rtol=1e-7,
                atol=1e-8,
            )
        ),
        f"{context}.nll.log_z mismatch with NLL source data",
    )
    reconstruction_source_record = _validate_hashed_file(
        _source_artifact_record(payload, key="reconstruction_per_sequence_csv"),
        relative_to=eval_path.parent,
        context=f"{context}.reconstruction_per_sequence_csv",
    )
    reconstruction_source_csv = Path(reconstruction_source_record["path"])
    _require(
        reconstruction_source_csv.parent == eval_path.parent.resolve()
        and reconstruction_source_csv.name == "reconstruction_per_sequence.csv",
        f"{context}.reconstruction_per_sequence_csv path mismatch",
    )
    reconstruction_source_rows = _read_reconstruction_source_rows(
        reconstruction_source_csv,
        contract=contract,
        seed=seed,
    )
    nll_sequences = {row["sequence"].strip().upper().replace("T", "U") for row in nll_source_rows}
    reconstruction_sequences = {
        row["sequence"].strip().upper().replace("T", "U") for row in reconstruction_source_rows
    }
    _require(
        nll_sequences <= reconstruction_sequences,
        f"{context} RC>={RC_THRESHOLD} NLL set is not a subset of reconstruction top-200",
    )
    _validate_metric_moments(
        nll_source_rows,
        column="nll_per_nt",
        reported_mean=nll_mean,
        reported_std=nll_std,
        context=f"{context}.nll_per_nt",
    )
    _validate_metric_moments(
        reconstruction_source_rows,
        column="recon_hamming_per_nt",
        reported_mean=recon_hamming_mean,
        reported_std=recon_hamming_std,
        context=f"{context}.recon_hamming_per_nt",
    )
    _validate_metric_moments(
        reconstruction_source_rows,
        column="recon_onehot_mse",
        reported_mean=recon_onehot_mean,
        reported_std=recon_onehot_std,
        context=f"{context}.recon_onehot_mse",
    )

    return ValidatedSeedResult(
        seed=seed,
        eval_path=eval_path.resolve(),
        eval_sha256=_sha256_file(eval_path),
        payload=payload,
        spec=spec,
        checkpoint_config=checkpoint_config,
        beta_schedule=beta_schedule,
        ais=ais,
        evaluation_seed=evaluation_seed,
        checkpoint=checkpoint,
        training_script=training_script,
        evaluation_script=evaluation_script,
        training_code=training_code,
        evaluation_code=evaluation_code,
        environment=environment,
        count_files=count_files,
        split=split,
        final_round_csv=final_round_csv,
        nll_source_csv=nll_source_csv,
        nll_source_sha256=nll_source_record["sha256"],
        nll_source_rows=nll_source_rows,
        reconstruction_source_csv=reconstruction_source_csv,
        reconstruction_source_sha256=reconstruction_source_record["sha256"],
        reconstruction_source_rows=reconstruction_source_rows,
        nll_per_nt_mean=nll_mean,
        nll_per_nt_std=nll_std,
        sem_log_z=sem_log_z,
        sem_nll_per_nt=sem_nll,
        recon_hamming_per_nt_mean=recon_hamming_mean,
        recon_hamming_per_nt_std=recon_hamming_std,
        recon_onehot_mse_mean=recon_onehot_mean,
        recon_onehot_mse_std=recon_onehot_std,
    )


def validate_seed_result(
    eval_path: Path,
    *,
    dataset: str,
    expected_seed: int,
) -> ValidatedSeedResult:
    """Public fail-closed validator used by both the launcher and aggregator."""

    dataset = dataset.upper()
    _require(dataset in TARGETS, f"unsupported dataset: {dataset}")
    return _validate_seed_result(
        Path(eval_path), contract=TARGETS[dataset], expected_seed=int(expected_seed)
    )


def summarize_values(values: Iterable[float]) -> dict[str, float]:
    """Return mean plus population and sample SD.

    ``sd_sample`` preserves the historical aggregate's ``np.std(ddof=1)``
    calculation, while ``sd_population`` matches the convention used by the
    existing paper figure-generation scripts.
    """

    array = np.asarray(list(values), dtype=np.float64)
    _require(array.size > 0, "cannot summarize an empty metric")
    _require(np.all(np.isfinite(array)), "cannot summarize non-finite values")
    return {
        "mean": float(np.mean(array)),
        "sd_population": float(np.std(array, ddof=0)),
        "sd_sample": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
    }


def _cross_seed_validation(
    results: Sequence[ValidatedSeedResult],
    *,
    contract: TargetContract,
) -> None:
    _require(len(results) == len(SEEDS), f"expected {len(SEEDS)} seeds, got {len(results)}")
    _require(tuple(result.seed for result in results) == SEEDS, "seed ordering/set mismatch")

    first = results[0]
    fields = (
        ("model spec", lambda result: result.spec),
        ("AIS protocol", lambda result: result.ais),
        ("evaluation seeds", lambda result: result.evaluation_seed),
        ("count-file hashes", lambda result: result.count_files),
        ("split hash", lambda result: result.split),
        ("final-round CSV hash", lambda result: result.final_round_csv),
        ("training-script hash", lambda result: result.training_script),
        ("evaluation-script hash", lambda result: result.evaluation_script),
        ("training code", lambda result: result.training_code),
        ("evaluation code", lambda result: result.evaluation_code),
        ("environment", lambda result: result.environment),
    )
    for label, getter in fields:
        expected = _canonical_sha256(getter(first))
        for result in results[1:]:
            _require(
                _canonical_sha256(getter(result)) == expected,
                f"{contract.dataset} {label} differs at seed {result.seed}",
            )

    checkpoint_hashes = [str(result.checkpoint["sha256"]) for result in results]
    _require(
        len(set(checkpoint_hashes)) == len(checkpoint_hashes),
        f"{contract.dataset} contains duplicate checkpoint hashes across training seeds",
    )

    expected_nll_counts = {
        row["sequence"].strip().upper().replace("T", "U"): float(row["read_count"])
        for row in first.nll_source_rows
    }
    expected_reconstruction = {
        row["sequence"]
        .strip()
        .upper()
        .replace("T", "U"): (
            int(row["reconstruction_rank"]),
            float(row["read_count"]),
        )
        for row in first.reconstruction_source_rows
    }
    for result in results[1:]:
        nll_counts = {
            row["sequence"].strip().upper().replace("T", "U"): float(row["read_count"])
            for row in result.nll_source_rows
        }
        _require(
            nll_counts == expected_nll_counts,
            f"{contract.dataset} NLL sequence set/counts differ at seed {result.seed}",
        )
        reconstruction = {
            row["sequence"]
            .strip()
            .upper()
            .replace("T", "U"): (
                int(row["reconstruction_rank"]),
                float(row["read_count"]),
            )
            for row in result.reconstruction_source_rows
        }
        _require(
            reconstruction == expected_reconstruction,
            f"{contract.dataset} reconstruction top-200 differs at seed {result.seed}",
        )


def _write_csv(path: Path, *, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _seed_summary_rows(results: Sequence[ValidatedSeedResult]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        rows.append(
            {
                "target": result.payload["target"],
                "dataset": result.payload["dataset"],
                "training_seed": result.seed,
                "nll_n_sequences": result.payload["n_sequences"],
                "reconstruction_n_sequences": result.payload["reconstruction_n_sequences"],
                "nll_per_nt_mean": result.nll_per_nt_mean,
                "nll_per_nt_within_sequence_std": result.nll_per_nt_std,
                "sem_log_z": result.sem_log_z,
                "sem_nll_per_nt": result.sem_nll_per_nt,
                "recon_hamming_per_nt_mean": result.recon_hamming_per_nt_mean,
                "recon_hamming_per_nt_within_sequence_std": result.recon_hamming_per_nt_std,
                "recon_onehot_mse_mean": result.recon_onehot_mse_mean,
                "recon_onehot_mse_within_sequence_std": result.recon_onehot_mse_std,
                "eval_result_path": str(result.eval_path),
                "eval_result_sha256": result.eval_sha256,
                "checkpoint_path": result.checkpoint["path"],
                "checkpoint_sha256": result.checkpoint["sha256"],
                "nll_per_sequence_path": str(result.nll_source_csv),
                "nll_per_sequence_sha256": result.nll_source_sha256,
                "reconstruction_per_sequence_path": str(result.reconstruction_source_csv),
                "reconstruction_per_sequence_sha256": result.reconstruction_source_sha256,
            }
        )
    return rows


def _nll_long_source_rows(results: Sequence[ValidatedSeedResult]) -> Iterable[dict[str, Any]]:
    for result in results:
        for row in result.nll_source_rows:
            yield {
                "target": row["target"],
                "dataset": row["dataset"],
                "training_seed": result.seed,
                "sequence": row["sequence"].strip().upper().replace("T", "U"),
                "read_count": row["read_count"],
                "energy": row["energy"],
                "log_z": row["log_z"],
                "nll": row["nll"],
                "nll_per_nt": row["nll_per_nt"],
            }


def _reconstruction_long_source_rows(
    results: Sequence[ValidatedSeedResult],
) -> Iterable[dict[str, Any]]:
    for result in results:
        for row in result.reconstruction_source_rows:
            yield {
                "target": row["target"],
                "dataset": row["dataset"],
                "training_seed": result.seed,
                "reconstruction_rank": row["reconstruction_rank"],
                "sequence": row["sequence"].strip().upper().replace("T", "U"),
                "read_count": row["read_count"],
                "recon_hamming_per_nt": row["recon_hamming_per_nt"],
                "recon_onehot_mse": row["recon_onehot_mse"],
            }


def aggregate_dataset(
    *,
    raw_root: Path,
    dataset: str,
    output_root: Path | None = None,
    overwrite: bool = False,
) -> Path:
    dataset = dataset.upper()
    _require(dataset in TARGETS, f"unsupported dataset: {dataset}")
    contract = TARGETS[dataset]
    raw_root = raw_root.expanduser().resolve()
    output_root = (output_root or raw_root / "aggregates").expanduser().resolve()

    expected_paths = [raw_root / dataset / f"seed_{seed}" / "eval_result.json" for seed in SEEDS]
    missing = [str(path) for path in expected_paths if not path.is_file()]
    _require(not missing, "missing required seed results:\n  " + "\n  ".join(missing))

    results = tuple(
        validate_seed_result(path, dataset=dataset, expected_seed=seed)
        for seed, path in zip(SEEDS, expected_paths)
    )
    _cross_seed_validation(results, contract=contract)

    output_dir = output_root / dataset
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise AggregationError(
            f"refusing to overwrite non-empty target output: {output_dir}; use --overwrite explicitly"
        )

    output_root.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{dataset}.tmp-", dir=output_root))
    try:
        seed_summary_path = temp_dir / "seed_summary.csv"
        seed_fields = (
            "target",
            "dataset",
            "training_seed",
            "nll_n_sequences",
            "reconstruction_n_sequences",
            "nll_per_nt_mean",
            "nll_per_nt_within_sequence_std",
            "sem_log_z",
            "sem_nll_per_nt",
            "recon_hamming_per_nt_mean",
            "recon_hamming_per_nt_within_sequence_std",
            "recon_onehot_mse_mean",
            "recon_onehot_mse_within_sequence_std",
            "eval_result_path",
            "eval_result_sha256",
            "checkpoint_path",
            "checkpoint_sha256",
            "nll_per_sequence_path",
            "nll_per_sequence_sha256",
            "reconstruction_per_sequence_path",
            "reconstruction_per_sequence_sha256",
        )
        _write_csv(seed_summary_path, fieldnames=seed_fields, rows=_seed_summary_rows(results))

        nll_long_source_path = temp_dir / "nll_source_data_long.csv"
        _write_csv(
            nll_long_source_path,
            fieldnames=NLL_LONG_SOURCE_COLUMNS,
            rows=_nll_long_source_rows(results),
        )
        reconstruction_long_source_path = temp_dir / "reconstruction_source_data_long.csv"
        _write_csv(
            reconstruction_long_source_path,
            fieldnames=RECONSTRUCTION_LONG_SOURCE_COLUMNS,
            rows=_reconstruction_long_source_rows(results),
        )

        metrics = {
            "nll_per_nt": summarize_values(result.nll_per_nt_mean for result in results),
            "recon_hamming_per_nt": summarize_values(
                result.recon_hamming_per_nt_mean for result in results
            ),
            "recon_onehot_mse": summarize_values(
                result.recon_onehot_mse_mean for result in results
            ),
            "sem_log_z": summarize_values(result.sem_log_z for result in results),
            "sem_nll_per_nt": summarize_values(result.sem_nll_per_nt for result in results),
        }
        first = results[0]
        input_records = [
            {
                "seed": result.seed,
                "eval_result_path": str(result.eval_path),
                "eval_result_sha256": result.eval_sha256,
                "checkpoint_sha256": result.checkpoint["sha256"],
                "nll_per_sequence_sha256": result.nll_source_sha256,
                "reconstruction_per_sequence_sha256": result.reconstruction_source_sha256,
            }
            for result in results
        ]
        aggregate = {
            "schema_version": SCHEMA_VERSION,
            "model": "Potts DCA (PCD)",
            "target": contract.target,
            "dataset": contract.dataset,
            "n_seeds": len(results),
            "seeds": list(SEEDS),
            "n_sequences_per_seed": contract.expected_n_sequences,
            "reconstruction_n_sequences_per_seed": contract.expected_reconstruction_n,
            "protocol": {
                "rc_threshold": RC_THRESHOLD,
                "final_round": contract.final_round,
                "final_beta_idx": contract.final_beta_idx,
                "spec": first.spec,
                "ais": first.ais,
                "evaluation_seed": first.evaluation_seed,
                "training": dict(EXPECTED_TRAINING_CONFIG),
                "nll_selection": {
                    "set": "final_round_test_rc_threshold",
                    "rc_threshold": RC_THRESHOLD,
                    "n_sequences": contract.expected_n_sequences,
                },
                "reconstruction_selection": {
                    "set": "final_round_top_n_test_by_read_count",
                    "top_n": contract.expected_reconstruction_n,
                    "sort": "read_count_desc_final_csv_order",
                },
            },
            "provenance": {
                "count_files": list(first.count_files),
                "split": first.split,
                "final_round_csv": first.final_round_csv,
                "training_script": first.training_script,
                "evaluation_script": first.evaluation_script,
                "training_code": first.training_code,
                "evaluation_code": first.evaluation_code,
                "environment": first.environment,
                "input_records": input_records,
                "input_fingerprint_sha256": _canonical_sha256(input_records),
            },
            "metrics": metrics,
            "source_data": {
                "seed_summary_csv": {
                    "path": "seed_summary.csv",
                    "sha256": _sha256_file(seed_summary_path),
                },
                "nll_long_source_csv": {
                    "path": "nll_source_data_long.csv",
                    "sha256": _sha256_file(nll_long_source_path),
                    "n_rows": len(results) * contract.expected_n_sequences,
                },
                "reconstruction_long_source_csv": {
                    "path": "reconstruction_source_data_long.csv",
                    "sha256": _sha256_file(reconstruction_long_source_path),
                    "n_rows": len(results) * contract.expected_reconstruction_n,
                },
            },
            "legacy_recon_onehot_mse_mean": metrics["recon_onehot_mse"]["mean"],
            "legacy_recon_onehot_mse_std_sample": metrics["recon_onehot_mse"]["sd_sample"],
            # Historical NLL ``*_std`` aliases use ddof=1.
            "nll_per_nt_mean": metrics["nll_per_nt"]["mean"],
            "nll_per_nt_std": metrics["nll_per_nt"]["sd_sample"],
        }
        (temp_dir / "aggregate.json").write_text(
            json.dumps(aggregate, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        if output_dir.exists():
            if any(output_dir.iterdir()):
                shutil.rmtree(output_dir)
            else:
                output_dir.rmdir()
        os.replace(temp_dir, output_dir)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--dataset", choices=tuple(TARGETS), required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Default: RAW_ROOT/aggregates",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace an existing aggregate for this target.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        output_dir = aggregate_dataset(
            raw_root=args.raw_root,
            dataset=args.dataset,
            output_root=args.output_root,
            overwrite=bool(args.overwrite),
        )
    except AggregationError as exc:
        parser.exit(2, f"ERROR: {exc}\n")
    print(f"Wrote validated {args.dataset} aggregate: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
