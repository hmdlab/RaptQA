#!/usr/bin/env python3
"""Evaluate the canonical Integrin ablation and L1-sensitivity checkpoint sweep.

The evaluator consumes the deterministic launcher layout

    <training-root>/<condition>/seed_<seed>/
        checkpoint_epoch_19999.pth
        config_resolved.toml

and performs no training.  It computes the GC-controlled partial correlation on
the canonical 36-nt-anchor raw-FASTQ cohort (n=61) and, unless ``--partial-only``
is requested, AIS NLL on the fixed-test final-round RC>=5 cohort (n=69).

Every selected checkpoint and resolved config is validated before any evaluation
starts.  Per-run results are written atomically and bind all scientific inputs by
SHA-256, so an interrupted invocation can resume without silently accepting
changed checkpoints, configs, cohorts, or output rows.
"""

from __future__ import annotations

import argparse
import bz2
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence, TextIO

import numpy as np
import pandas as pd
import scipy
import torch
from scipy.stats import pearsonr, t as student_t


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from selex_rbm.data import RnaSeqBetaDataset  # noqa: E402
from selex_rbm.eval.metrics import (  # noqa: E402
    compute_ais_log_likelihood_temperature_annealing,
)
from selex_rbm.models import MultiTemperatureRBM  # noqa: E402


_LAUNCHER_PATH = Path(__file__).resolve().with_name("launch_integrin_ablation_l1sq_sweep.py")
_LAUNCHER_SPEC = importlib.util.spec_from_file_location(
    "_raptqa_integrin_ablation_launcher_contract",
    _LAUNCHER_PATH,
)
if _LAUNCHER_SPEC is None or _LAUNCHER_SPEC.loader is None:
    raise ImportError(f"Cannot load launcher contract from {_LAUNCHER_PATH}")
launcher = importlib.util.module_from_spec(_LAUNCHER_SPEC)
sys.modules[_LAUNCHER_SPEC.name] = launcher
_LAUNCHER_SPEC.loader.exec_module(launcher)


SCHEMA_VERSION = 1
LAUNCHER_MANIFEST_SCHEMA_VERSION = launcher.MANIFEST_SCHEMA_VERSION
LAUNCHER_JOB_RECORD_SCHEMA_VERSION = launcher.JOB_RECORD_SCHEMA_VERSION
LAUNCHER_MANIFEST_FILENAME = "integrin_ablation_l1sq_manifest.json"
CHECKPOINT_EPOCH = 19999
SEQUENCE_LENGTH = 40
ALPHABET_SIZE = 4
HIDDEN_UNITS_E = 160
HIDDEN_UNITS_G = 160
NUM_BETAS = 4
PREVIOUS_ROUND = 5
FINAL_ROUND = 6
READ_COUNT_THRESHOLD = 5
EXPECTED_PARTIAL_N = 61
EXPECTED_NLL_N = 69
NOMINAL_ALPHA = 0.05

FORWARD_EXTRACTION_ANCHOR_DNA = "AATACGACTCACTATAGGGAGAACTTCGACCAGAAG"
REVERSE_ANCHOR_DNA = "TATGTGCGCATACATGGATCCTC"
CANONICAL_SPLIT_SHA256 = "850865aff805ea8e925bc1109877231e9a322e32d3002108562f3bff90850785"
CANONICAL_PREVIOUS_FASTQ_SHA256 = "ac43efcf2ce1764fd2b7616e4a1301697927ebaeded9dcd93bd72d760a86b84c"
CANONICAL_FINAL_FASTQ_SHA256 = "ea2f56e3b9cfbf9d135b62b442fe950f31bc23fb7df41c993280239cd81f69c3"
CANONICAL_ROUND_STATS = {
    "previous": {
        "round": PREVIOUS_ROUND,
        "filtered_fixed_length_reads": 58809,
        "filtered_fixed_length_unique": 13792,
    },
    "final": {
        "round": FINAL_ROUND,
        "filtered_fixed_length_reads": 35136,
        "filtered_fixed_length_unique": 6181,
    },
}

AIS_CHAINS = 128
AIS_INTERMEDIATES = 1000
AIS_GIBBS_STEPS = 2
AIS_ALPHA = 4.0
EVALUATION_SEED = 1234

PAPER_SEEDS = (
    27182818,
    31415926,
    16180339,
    123,
    456,
    789,
    1337,
    4242,
    9001,
    10007,
)


@dataclass(frozen=True)
class ConditionSpec:
    condition: str
    use_pcd: bool
    freeze_g: bool
    l1_square_lambda: float


CONDITION_SPECS = {
    "reference": ConditionSpec("reference", True, False, 1e-3),
    "freeze_g": ConditionSpec("freeze_g", True, True, 1e-3),
    "cd2": ConditionSpec("cd2", False, False, 1e-3),
    "l1sq_0": ConditionSpec("l1sq_0", True, False, 0.0),
    "l1sq_1e-4": ConditionSpec("l1sq_1e-4", True, False, 1e-4),
    "l1sq_3e-4": ConditionSpec("l1sq_3e-4", True, False, 3e-4),
    "l1sq_3e-3": ConditionSpec("l1sq_3e-3", True, False, 3e-3),
    "l1sq_1e-2": ConditionSpec("l1sq_1e-2", True, False, 1e-2),
}


@dataclass(frozen=True)
class FileRecord:
    path: Path
    sha256: str
    size_bytes: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True)
class RunArtifact:
    condition: str
    seed: int
    run_dir: Path
    checkpoint: FileRecord
    config: FileRecord
    generated_config: FileRecord
    launcher_job_record: FileRecord
    launcher_manifest: FileRecord
    launcher_base_config: FileRecord
    checkpoint_hash_archive: FileRecord | None
    checkpoint_epoch: int
    model_shape: dict[str, int]
    resolved_config: dict[str, Any]


@dataclass(frozen=True)
class PartialPearsonResult:
    r: float
    p_value: float
    n: int
    degrees_of_freedom: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> FileRecord:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return FileRecord(
        path=resolved,
        sha256=sha256_file(resolved),
        size_bytes=resolved.stat().st_size,
    )


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    fieldnames: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _normalise_sequence(value: str) -> str:
    return str(value).strip().upper().replace("T", "U")


def _required_mapping(payload: Mapping[str, Any], key: str, *, location: str) -> Mapping[str, Any]:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"{location}.{key} must be a TOML table")
    return value


def _protocol_value_matches(observed: Any, expected: Any) -> bool:
    if isinstance(expected, float):
        return (
            not isinstance(observed, bool)
            and isinstance(observed, (int, float))
            and math.isclose(
                float(observed),
                expected,
                rel_tol=0.0,
                abs_tol=1e-15,
            )
        )
    return observed == expected


def _validate_expected_protocol_fields(
    *,
    section_name: str,
    section: Mapping[str, Any],
    expected: Mapping[str, Any],
    path: Path,
    semantic_path_fields: frozenset[str] = frozenset(),
) -> None:
    for field, expected_value in expected.items():
        if field not in section:
            raise ValueError(f"{path} lacks required {section_name}.{field}")
        observed = section[field]
        if field in semantic_path_fields:
            if not isinstance(observed, str) or not isinstance(expected_value, str):
                valid = False
            else:
                observed_path = Path(observed).expanduser()
                expected_path = Path(expected_value).expanduser()
                if not observed_path.is_absolute():
                    observed_path = PROJECT_ROOT / observed_path
                if not expected_path.is_absolute():
                    expected_path = PROJECT_ROOT / expected_path
                valid = observed_path.resolve() == expected_path.resolve()
        else:
            valid = _protocol_value_matches(observed, expected_value)
        if not valid:
            raise ValueError(
                f"{path} {section_name}.{field} is {observed!r}, " f"expected {expected_value!r}"
            )


def _load_resolved_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        payload = tomllib.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Resolved config root must be a mapping: {path}")
    return payload


def _validate_config(
    payload: Mapping[str, Any],
    *,
    path: Path,
    condition: ConditionSpec,
    seed: int,
    run_dir: Path | None = None,
    generated_config_path: Path | None = None,
    require_resolved_defaults: bool = False,
) -> None:
    runtime = _required_mapping(payload, "runtime", location=str(path))
    data = _required_mapping(payload, "data", location=str(path))
    pretrain = _required_mapping(payload, "pretrain", location=str(path))
    main = _required_mapping(payload, "main", location=str(path))
    outputs = _required_mapping(payload, "outputs", location=str(path))

    expected_runtime = {
        **launcher.EXPECTED_RUNTIME,
        "seed": seed,
        "device": "cuda:0",
    }
    expected_main = {
        **launcher.EXPECTED_MAIN,
        "use_pcd": condition.use_pcd,
        "freeze_g": condition.freeze_g,
        "l1_square_lambda": condition.l1_square_lambda,
    }
    _validate_expected_protocol_fields(
        section_name="runtime",
        section=runtime,
        expected=expected_runtime,
        path=path,
    )
    _validate_expected_protocol_fields(
        section_name="data",
        section=data,
        expected=launcher.EXPECTED_DATA,
        path=path,
        semantic_path_fields=frozenset({"data_dir", "split_file"}),
    )
    _validate_expected_protocol_fields(
        section_name="pretrain",
        section=pretrain,
        expected=launcher.EXPECTED_PRETRAIN,
        path=path,
    )
    _validate_expected_protocol_fields(
        section_name="main",
        section=main,
        expected=expected_main,
        path=path,
    )

    default_overrides = {
        ("runtime", "device"): "cuda:0",
        ("main", "freeze_g"): condition.freeze_g,
    }
    for (section_name, field), base_expected in launcher.DEFAULTED_PROTOCOL_FIELDS.items():
        expected = default_overrides.get((section_name, field), base_expected)
        section = {
            "runtime": runtime,
            "pretrain": pretrain,
            "main": main,
        }[section_name]
        if require_resolved_defaults and field not in section:
            raise ValueError(
                f"{path} resolved [{section_name}] lacks explicit defaulted field {field}"
            )
        observed = section.get(field, expected)
        if not _protocol_value_matches(observed, expected):
            raise ValueError(
                f"{path} [{section_name}].{field} is {observed!r}, expected {expected!r}"
            )

    if run_dir is not None:
        output_dir = Path(str(outputs.get("output_dir", ""))).expanduser().resolve()
        if output_dir != run_dir:
            raise ValueError(f"{path} [outputs].output_dir is {output_dir}, expected {run_dir}")
    if require_resolved_defaults:
        if generated_config_path is None:
            raise ValueError("generated_config_path is required for resolved-config validation")
        config_path_value = runtime.get("config_path")
        if not isinstance(config_path_value, str):
            raise ValueError(f"{path} resolved [runtime].config_path must be a string")
        resolved_input = Path(config_path_value).expanduser().resolve()
        if resolved_input != generated_config_path:
            raise ValueError(
                f"{path} [runtime].config_path is {resolved_input}, "
                f"expected {generated_config_path}"
            )


def _validate_model_state(
    checkpoint_path: Path,
    *,
    resolved_config: Mapping[str, Any],
    condition: ConditionSpec,
) -> tuple[int, dict[str, int]]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Checkpoint root must be a mapping: {checkpoint_path}")
    try:
        epoch = int(payload["epoch"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Checkpoint lacks a valid epoch: {checkpoint_path}") from exc
    if epoch != CHECKPOINT_EPOCH:
        raise ValueError(
            f"Checkpoint epoch is {epoch}, expected {CHECKPOINT_EPOCH}: {checkpoint_path}"
        )
    state = payload.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise ValueError(f"Checkpoint lacks model_state_dict: {checkpoint_path}")
    optimizer_state_dict = payload.get("optimizer_state_dict")
    if not isinstance(optimizer_state_dict, Mapping):
        raise ValueError(f"Checkpoint lacks optimizer_state_dict: {checkpoint_path}")
    scheduler_state_dict = payload.get("scheduler_state_dict")
    if not isinstance(scheduler_state_dict, Mapping):
        raise ValueError(f"Checkpoint lacks scheduler_state_dict: {checkpoint_path}")
    optimizer_state = optimizer_state_dict.get("state")
    if not isinstance(optimizer_state, Mapping) or not optimizer_state:
        raise ValueError(f"Checkpoint optimizer state is empty: {checkpoint_path}")
    for parameter_id, parameter_state in optimizer_state.items():
        if not isinstance(parameter_state, Mapping):
            raise ValueError(
                f"Checkpoint optimizer state {parameter_id!r} is not a mapping: "
                f"{checkpoint_path}"
            )
        raw_step = parameter_state.get("step")
        if isinstance(raw_step, torch.Tensor):
            if raw_step.numel() != 1 or not torch.isfinite(raw_step).all():
                raise ValueError(
                    f"Checkpoint optimizer step for state {parameter_id!r} is not "
                    f"a finite scalar: {checkpoint_path}"
                )
            step = float(raw_step.item())
        elif isinstance(raw_step, (int, float)) and not isinstance(raw_step, bool):
            step = float(raw_step)
        else:
            raise ValueError(
                f"Checkpoint optimizer step for state {parameter_id!r} is not numeric: "
                f"{checkpoint_path}"
            )
        if not math.isfinite(step) or step <= 0:
            raise ValueError(
                f"Checkpoint optimizer step for state {parameter_id!r} is not positive: "
                f"{checkpoint_path}"
            )
    scheduler_last_epoch = scheduler_state_dict.get("last_epoch")
    if (
        not isinstance(scheduler_last_epoch, int)
        or isinstance(scheduler_last_epoch, bool)
        or scheduler_last_epoch <= 0
    ):
        raise ValueError(
            f"Checkpoint scheduler last_epoch is {scheduler_last_epoch!r}, "
            f"expected a positive integer: {checkpoint_path}"
        )

    required_shapes = {
        "W": (SEQUENCE_LENGTH, ALPHABET_SIZE, HIDDEN_UNITS_E),
        "b_v": (SEQUENCE_LENGTH, ALPHABET_SIZE),
        "b_h": (HIDDEN_UNITS_E,),
        "U": (SEQUENCE_LENGTH, ALPHABET_SIZE, HIDDEN_UNITS_G),
        "c_v": (SEQUENCE_LENGTH, ALPHABET_SIZE),
        "b_ht": (HIDDEN_UNITS_G,),
    }
    for key, expected_shape in required_shapes.items():
        value = state.get(key)
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Checkpoint state lacks tensor {key}: {checkpoint_path}")
        if tuple(value.shape) != expected_shape:
            raise ValueError(
                f"Checkpoint {key} shape is {tuple(value.shape)}, expected {expected_shape}: "
                f"{checkpoint_path}"
            )
        if not torch.isfinite(value).all():
            raise ValueError(
                f"Checkpoint tensor {key} contains non-finite values: {checkpoint_path}"
            )

    main = _required_mapping(resolved_config, "main", location=str(checkpoint_path))
    use_non_negative = bool(main.get("use_non_negative", True))
    if use_non_negative:
        for key in ("W", "U"):
            if not torch.all(state[key] >= 0):
                raise ValueError(
                    f"Checkpoint tensor {key} contains negative values: {checkpoint_path}"
                )
    model = MultiTemperatureRBM(
        SEQUENCE_LENGTH,
        ALPHABET_SIZE,
        HIDDEN_UNITS_E,
        NUM_BETAS,
        HIDDEN_UNITS_G,
        l1_square_lambda=condition.l1_square_lambda,
        beta_reg_lambda=float(main.get("beta_reg_lambda", 0.0)),
        l1_lambda=float(main.get("l1_lambda", 0.0)),
        diversity_lambda=float(main.get("diversity_lambda", 0.0)),
        use_non_negative=use_non_negative,
    )
    try:
        model.load_state_dict(dict(state), strict=True)
    except RuntimeError as exc:
        raise ValueError(
            f"Checkpoint fails strict model-state validation: {checkpoint_path}"
        ) from exc
    beta_schedule = model.beta_schedule().detach().cpu()
    if tuple(beta_schedule.shape) != (NUM_BETAS,) or not torch.isfinite(beta_schedule).all():
        raise ValueError(f"Checkpoint has an invalid beta schedule: {checkpoint_path}")
    if not torch.all(beta_schedule[1:] > beta_schedule[:-1]):
        raise ValueError(f"Checkpoint beta schedule is not strictly increasing: {checkpoint_path}")

    if condition.freeze_g:
        for key in ("U", "c_v", "b_ht"):
            if torch.count_nonzero(state[key]).item() != 0:
                raise ValueError(f"freeze_g checkpoint contains non-zero {key}: {checkpoint_path}")

    return epoch, {
        "sequence_length": SEQUENCE_LENGTH,
        "alphabet_size": ALPHABET_SIZE,
        "hidden_units_e": HIDDEN_UNITS_E,
        "hidden_units_g": HIDDEN_UNITS_G,
        "num_betas": NUM_BETAS,
    }


def _validate_optional_checkpoint_hash_archive(
    run_dir: Path,
    checkpoint: FileRecord,
) -> FileRecord | None:
    candidates = (
        checkpoint.path.with_suffix(checkpoint.path.suffix + ".sha256"),
        run_dir / f"checkpoint_epoch_{CHECKPOINT_EPOCH}.sha256",
        run_dir / "checkpoint.sha256",
    )
    existing = [candidate for candidate in candidates if candidate.is_file()]
    if len(existing) > 1:
        raise ValueError(
            f"Multiple checkpoint SHA-256 archives found for {checkpoint.path}: {existing}"
        )
    if not existing:
        return None
    archive = file_record(existing[0])
    fields = archive.path.read_text(encoding="utf-8").strip().split()
    if not fields or len(fields[0]) != 64:
        raise ValueError(f"Invalid checkpoint SHA-256 archive: {archive.path}")
    try:
        int(fields[0], 16)
    except ValueError as exc:
        raise ValueError(f"Invalid checkpoint SHA-256 archive: {archive.path}") from exc
    if fields[0].lower() != checkpoint.sha256:
        raise ValueError(
            f"Archived checkpoint SHA-256 mismatch for {checkpoint.path}: "
            f"{fields[0].lower()} != {checkpoint.sha256}"
        )
    return archive


def _load_json_mapping(path: Path, *, description: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Cannot parse {description}: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{description} root must be a mapping: {path}")
    return payload


def _validate_archived_file_record(
    payload: Any,
    *,
    description: str,
    archive_path: Path,
) -> FileRecord:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{archive_path} lacks {description} file metadata")
    path = Path(str(payload.get("path", ""))).expanduser().resolve()
    record = file_record(path)
    if payload.get("sha256") != record.sha256:
        raise ValueError(
            f"{description} SHA-256 differs from the launcher archive: "
            f"{payload.get('sha256')!r} != {record.sha256}"
        )
    if payload.get("size_bytes") != record.size_bytes:
        raise ValueError(
            f"{description} size differs from the launcher archive: "
            f"{payload.get('size_bytes')!r} != {record.size_bytes}"
        )
    return record


def _expected_launcher_conditions() -> dict[str, dict[str, Any]]:
    return {
        condition: {
            "condition_id": condition,
            "use_pcd": spec.use_pcd,
            "freeze_g": spec.freeze_g,
            "l1_square_lambda": spec.l1_square_lambda,
        }
        for condition, spec in CONDITION_SPECS.items()
    }


def _validate_launcher_runtime_sources(
    contract: Mapping[str, Any],
    *,
    manifest_path: Path,
) -> tuple[FileRecord, ...]:
    archived_sources = contract.get("runtime_sources")
    if not isinstance(archived_sources, list) or not archived_sources:
        raise ValueError(f"Launcher manifest lacks frozen runtime_sources: {manifest_path}")
    validated = tuple(
        _validate_archived_file_record(
            raw,
            description=f"launcher runtime source {index}",
            archive_path=manifest_path,
        )
        for index, raw in enumerate(archived_sources)
    )
    archived_paths = tuple(record.path for record in validated)
    if len(set(archived_paths)) != len(archived_paths):
        raise ValueError(f"Launcher manifest contains duplicate runtime sources: {manifest_path}")
    if archived_paths != tuple(sorted(archived_paths, key=str)):
        raise ValueError(f"Launcher manifest runtime sources are not sorted: {manifest_path}")

    source_root = Path(str(contract.get("source_root", ""))).expanduser().resolve()
    try:
        expected_paths = launcher.discover_runtime_source_files(source_root)
    except launcher.LaunchPlanError as exc:
        raise ValueError(
            f"Cannot discover current launcher runtime sources: {source_root}"
        ) from exc
    if archived_paths != expected_paths:
        missing = sorted(str(path) for path in set(expected_paths) - set(archived_paths))
        extra = sorted(str(path) for path in set(archived_paths) - set(expected_paths))
        raise ValueError(
            "Launcher manifest runtime-source set differs from current training code "
            f"(missing={missing}, extra={extra}): {manifest_path}"
        )
    return validated


def _validate_launcher_manifest(
    *,
    training_root: Path,
    condition: str,
    seed: int,
    generated_config: FileRecord,
) -> tuple[FileRecord, FileRecord]:
    path = training_root / LAUNCHER_MANIFEST_FILENAME
    record = file_record(path)
    payload = _load_json_mapping(path, description="launcher manifest")
    if payload.get("schema_version") != LAUNCHER_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Launcher manifest schema is {payload.get('schema_version')!r}, "
            f"expected {LAUNCHER_MANIFEST_SCHEMA_VERSION}: {path}"
        )
    contract = payload.get("contract")
    if not isinstance(contract, Mapping):
        raise ValueError(f"Launcher manifest lacks a contract mapping: {path}")
    _validate_launcher_runtime_sources(contract, manifest_path=path)
    archived_root = Path(str(contract.get("training_root", ""))).expanduser().resolve()
    if archived_root != training_root:
        raise ValueError(
            f"Launcher manifest training_root is {archived_root}, expected {training_root}: {path}"
        )
    protocol = contract.get("protocol")
    if not isinstance(protocol, Mapping):
        raise ValueError(f"Launcher manifest lacks contract.protocol: {path}")
    expected_scalars = {
        "dataset": "RAPT3",
        "epochs": CHECKPOINT_EPOCH + 1,
        "final_checkpoint": f"checkpoint_epoch_{CHECKPOINT_EPOCH}.pth",
        "resume": False,
    }
    for key, expected in expected_scalars.items():
        if protocol.get(key) != expected:
            raise ValueError(
                f"Launcher manifest protocol.{key} is {protocol.get(key)!r}, "
                f"expected {expected!r}: {path}"
            )

    raw_seeds = protocol.get("seeds")
    if (
        not isinstance(raw_seeds, list)
        or len(raw_seeds) != len(PAPER_SEEDS)
        or set(raw_seeds) != set(PAPER_SEEDS)
    ):
        raise ValueError(
            f"Launcher manifest seeds do not match the canonical paper seed set: {path}"
        )

    raw_conditions = protocol.get("conditions")
    if not isinstance(raw_conditions, list):
        raise ValueError(f"Launcher manifest protocol.conditions must be a list: {path}")
    indexed_conditions: dict[str, Mapping[str, Any]] = {}
    for raw in raw_conditions:
        if not isinstance(raw, Mapping) or "condition_id" not in raw:
            raise ValueError(f"Launcher manifest contains an invalid condition: {path}")
        condition_id = str(raw["condition_id"])
        if condition_id in indexed_conditions:
            raise ValueError(
                f"Launcher manifest contains duplicate condition {condition_id}: {path}"
            )
        indexed_conditions[condition_id] = raw
    expected_conditions = _expected_launcher_conditions()
    if set(indexed_conditions) != set(expected_conditions):
        raise ValueError(
            f"Launcher manifest condition IDs do not match the canonical sweep: {path}"
        )
    for condition_id, expected in expected_conditions.items():
        observed = indexed_conditions[condition_id]
        for key, expected_value in expected.items():
            observed_value = observed.get(key)
            if isinstance(expected_value, float):
                valid = isinstance(observed_value, (int, float)) and math.isclose(
                    float(observed_value),
                    expected_value,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            else:
                valid = observed_value == expected_value
            if not valid:
                raise ValueError(
                    f"Launcher manifest condition {condition_id}.{key} is "
                    f"{observed_value!r}, expected {expected_value!r}: {path}"
                )

    base_protocol = protocol.get("base_protocol")
    if not isinstance(base_protocol, Mapping):
        raise ValueError(f"Launcher manifest lacks protocol.base_protocol: {path}")
    try:
        launcher.validate_base_protocol(base_protocol)
    except launcher.LaunchPlanError as exc:
        raise ValueError(f"Launcher manifest base protocol is non-canonical: {path}") from exc
    base_config_record = _validate_archived_file_record(
        contract.get("base_config"),
        description="launcher base config",
        archive_path=path,
    )
    ordered_base_protocol = _load_resolved_config(base_config_record.path)
    if ordered_base_protocol != dict(base_protocol):
        raise ValueError(
            f"Launcher base config contents differ from protocol.base_protocol: {path}"
        )

    generated_hashes = protocol.get("generated_config_sha256")
    if not isinstance(generated_hashes, Mapping):
        raise ValueError(f"Launcher manifest lacks protocol.generated_config_sha256: {path}")
    expected_labels = {
        f"{condition_id}/seed_{training_seed}"
        for condition_id in CONDITION_SPECS
        for training_seed in PAPER_SEEDS
    }
    if set(generated_hashes) != expected_labels:
        missing = sorted(expected_labels - set(generated_hashes))
        extra = sorted(set(generated_hashes) - expected_labels)
        raise ValueError(
            "Launcher manifest generated-config grid is not exactly 8 conditions x "
            f"10 seeds (missing={missing}, extra={extra}): {path}"
        )
    invalid_hash_labels = [
        job_label
        for job_label, value in generated_hashes.items()
        if not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ]
    if invalid_hash_labels:
        raise ValueError(
            f"Launcher manifest contains invalid generated-config SHA-256 values for "
            f"{sorted(invalid_hash_labels)}: {path}"
        )
    expected_generated_hashes = {
        job.label: hashlib.sha256(
            launcher.render_training_config(
                launcher.build_job_config(ordered_base_protocol, job)
            ).encode("utf-8")
        ).hexdigest()
        for job in launcher.build_jobs(
            training_root=training_root,
            classify=False,
        )
    }
    hash_mismatches = {
        job_label: {
            "observed": generated_hashes[job_label],
            "expected": expected_sha,
        }
        for job_label, expected_sha in expected_generated_hashes.items()
        if generated_hashes[job_label] != expected_sha
    }
    if hash_mismatches:
        raise ValueError(
            "Launcher manifest generated-config hashes do not match the "
            "deterministically rendered 8 x 10 grid: " + json.dumps(hash_mismatches, sort_keys=True)
        )
    label = f"{condition}/seed_{seed}"
    archived_config_sha = generated_hashes.get(label)
    if archived_config_sha != generated_config.sha256:
        raise ValueError(
            f"Launcher manifest generated-config SHA-256 mismatch for {label}: "
            f"{archived_config_sha!r} != {generated_config.sha256}"
        )
    return record, base_config_record


def _validate_launcher_job_record(
    *,
    training_root: Path,
    condition: str,
    seed: int,
    run_dir: Path,
    checkpoint: FileRecord,
    generated_config: FileRecord,
) -> FileRecord:
    path = training_root / "_job_records" / condition / f"seed_{seed}.json"
    record = file_record(path)
    payload = _load_json_mapping(path, description="launcher job record")
    label = f"{condition}/seed_{seed}"
    expected_scalars = {
        "schema_version": LAUNCHER_JOB_RECORD_SCHEMA_VERSION,
        "status": "complete",
        "job": label,
        "condition": condition,
        "seed": seed,
        "return_code": 0,
    }
    for key, expected in expected_scalars.items():
        if payload.get(key) != expected:
            raise ValueError(
                f"Launcher job record {key} is {payload.get(key)!r}, "
                f"expected {expected!r}: {path}"
            )

    archived_config_path = Path(str(payload.get("config_path", ""))).expanduser().resolve()
    if archived_config_path != generated_config.path:
        raise ValueError(
            f"Launcher job record config_path is {archived_config_path}, "
            f"expected {generated_config.path}: {path}"
        )
    if payload.get("config_sha256") != generated_config.sha256:
        raise ValueError(
            f"Launcher job record config SHA-256 mismatch for {label}: "
            f"{payload.get('config_sha256')!r} != {generated_config.sha256}"
        )
    if payload.get("config_size_bytes") != generated_config.size_bytes:
        raise ValueError(
            f"Launcher job record config size mismatch for {label}: "
            f"{payload.get('config_size_bytes')!r} != {generated_config.size_bytes}"
        )

    final_checkpoint = payload.get("final_checkpoint")
    if not isinstance(final_checkpoint, Mapping):
        raise ValueError(f"Launcher job record lacks final_checkpoint: {path}")
    archived_checkpoint_path = Path(str(final_checkpoint.get("path", ""))).expanduser().resolve()
    if archived_checkpoint_path != checkpoint.path:
        raise ValueError(
            f"Launcher job record checkpoint path is {archived_checkpoint_path}, "
            f"expected {checkpoint.path}: {path}"
        )
    if final_checkpoint.get("sha256") != checkpoint.sha256:
        raise ValueError(
            f"Launcher job record checkpoint SHA-256 mismatch for {label}: "
            f"{final_checkpoint.get('sha256')!r} != {checkpoint.sha256}"
        )
    if final_checkpoint.get("size_bytes") != checkpoint.size_bytes:
        raise ValueError(
            f"Launcher job record checkpoint size mismatch for {label}: "
            f"{final_checkpoint.get('size_bytes')!r} != {checkpoint.size_bytes}"
        )

    expected_run_dir = (training_root / condition / f"seed_{seed}").resolve()
    if run_dir != expected_run_dir:
        raise ValueError(f"Non-deterministic run directory for {label}: {run_dir}")
    return record


def validate_run_artifact(training_root: Path, condition: str, seed: int) -> RunArtifact:
    if condition not in CONDITION_SPECS:
        raise ValueError(f"Unknown condition: {condition}")
    if seed not in PAPER_SEEDS:
        raise ValueError(f"Seed {seed} is not in the canonical paper seed set")

    root = training_root.expanduser().resolve()
    run_dir = (root / condition / f"seed_{seed}").resolve()
    checkpoint_path = run_dir / f"checkpoint_epoch_{CHECKPOINT_EPOCH}.pth"
    config_path = run_dir / "config_resolved.toml"
    generated_config_path = root / "_configs" / condition / f"seed_{seed}.toml"
    checkpoint = file_record(checkpoint_path)
    config = file_record(config_path)
    generated_config = file_record(generated_config_path)
    resolved_config = _load_resolved_config(config.path)
    generated_config_payload = _load_resolved_config(generated_config.path)
    spec = CONDITION_SPECS[condition]
    _validate_config(
        resolved_config,
        path=config.path,
        condition=spec,
        seed=seed,
        run_dir=run_dir,
        generated_config_path=generated_config.path,
        require_resolved_defaults=True,
    )
    _validate_config(
        generated_config_payload,
        path=generated_config.path,
        condition=spec,
        seed=seed,
        run_dir=run_dir,
    )
    epoch, model_shape = _validate_model_state(
        checkpoint.path,
        resolved_config=resolved_config,
        condition=spec,
    )
    launcher_manifest, launcher_base_config = _validate_launcher_manifest(
        training_root=root,
        condition=condition,
        seed=seed,
        generated_config=generated_config,
    )
    launcher_job_record = _validate_launcher_job_record(
        training_root=root,
        condition=condition,
        seed=seed,
        run_dir=run_dir,
        checkpoint=checkpoint,
        generated_config=generated_config,
    )
    checkpoint_hash_archive = _validate_optional_checkpoint_hash_archive(run_dir, checkpoint)
    return RunArtifact(
        condition=condition,
        seed=seed,
        run_dir=run_dir,
        checkpoint=checkpoint,
        config=config,
        generated_config=generated_config,
        launcher_job_record=launcher_job_record,
        launcher_manifest=launcher_manifest,
        launcher_base_config=launcher_base_config,
        checkpoint_hash_archive=checkpoint_hash_archive,
        checkpoint_epoch=epoch,
        model_shape=model_shape,
        resolved_config=resolved_config,
    )


def _open_fastq(path: Path) -> TextIO:
    if path.suffix == ".bz2":
        return bz2.open(path, "rt")
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return path.open("r", encoding="utf-8")


def collect_fastq_counts(
    path: Path,
    *,
    forward_anchor: str,
    reverse_anchor: str,
    sequence_length: int,
) -> tuple[Counter[str], dict[str, int]]:
    forward = _normalise_sequence(forward_anchor)
    reverse = _normalise_sequence(reverse_anchor)
    if not forward or not reverse or set(forward + reverse) - set("ACGU"):
        raise ValueError("Extraction anchors must contain only A/C/G/T/U")

    counts: Counter[str] = Counter()
    raw_reads = 0
    no_forward_anchor = 0
    no_reverse_anchor = 0
    wrong_length_or_invalid = 0
    with _open_fastq(path) as handle:
        for line_index, line in enumerate(handle):
            if line_index % 4 != 1:
                continue
            raw_reads += 1
            sequence = _normalise_sequence(line)
            start = sequence.find(forward)
            if start < 0:
                no_forward_anchor += 1
                continue
            start += len(forward)
            end = sequence.find(reverse, start)
            if end < 0:
                no_reverse_anchor += 1
                continue
            variable = sequence[start:end]
            if len(variable) != sequence_length or set(variable) - set("ACGU"):
                wrong_length_or_invalid += 1
                continue
            counts[variable] += 1

    return counts, {
        "raw_reads": raw_reads,
        "no_forward_anchor": no_forward_anchor,
        "no_reverse_anchor": no_reverse_anchor,
        "wrong_length_or_invalid": wrong_length_or_invalid,
        "filtered_fixed_length_reads": int(sum(counts.values())),
        "filtered_fixed_length_unique": len(counts),
    }


def _load_split_test_sequences(split_json: Path, *, sequence_length: int) -> set[str]:
    payload = json.loads(split_json.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or not isinstance(payload.get("test_seqs"), list):
        raise ValueError(f"Split JSON must contain a test_seqs list: {split_json}")
    test_sequences = {
        _normalise_sequence(sequence)
        for sequence in payload["test_seqs"]
        if len(_normalise_sequence(sequence)) == sequence_length
    }
    if not test_sequences:
        raise ValueError(f"Split contains no {sequence_length}-nt test sequences: {split_json}")
    return test_sequences


def build_partial_cohort(
    *,
    previous_fastq: Path,
    final_fastq: Path,
    split_json: Path,
    sequence_length: int = SEQUENCE_LENGTH,
    read_count_threshold: int = READ_COUNT_THRESHOLD,
    expected_n: int = EXPECTED_PARTIAL_N,
    expected_round_stats: Mapping[str, Mapping[str, int]] | None = CANONICAL_ROUND_STATS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    previous, previous_stats = collect_fastq_counts(
        previous_fastq,
        forward_anchor=FORWARD_EXTRACTION_ANCHOR_DNA,
        reverse_anchor=REVERSE_ANCHOR_DNA,
        sequence_length=sequence_length,
    )
    final, final_stats = collect_fastq_counts(
        final_fastq,
        forward_anchor=FORWARD_EXTRACTION_ANCHOR_DNA,
        reverse_anchor=REVERSE_ANCHOR_DNA,
        sequence_length=sequence_length,
    )
    if expected_round_stats is not None:
        for role, observed in (("previous", previous_stats), ("final", final_stats)):
            expected = expected_round_stats[role]
            for key in ("filtered_fixed_length_reads", "filtered_fixed_length_unique"):
                if observed[key] != int(expected[key]):
                    raise ValueError(
                        f"{role} raw-FASTQ {key} is {observed[key]}, expected {expected[key]}"
                    )

    test_sequences = _load_split_test_sequences(split_json, sequence_length=sequence_length)
    selected = sorted(
        sequence
        for sequence in previous.keys() & final.keys() & test_sequences
        if previous[sequence] >= read_count_threshold and final[sequence] >= read_count_threshold
    )
    if len(selected) != expected_n:
        raise ValueError(
            f"Partial-correlation cohort has {len(selected)} sequences, expected {expected_n}"
        )

    total_previous = int(sum(previous.values()))
    total_final = int(sum(final.values()))
    rows: list[dict[str, Any]] = []
    for sequence in selected:
        frequency_previous = previous[sequence] / total_previous
        frequency_final = final[sequence] / total_final
        enrichment = frequency_final / frequency_previous
        rows.append(
            {
                "sequence": sequence,
                "read_count_previous": previous[sequence],
                "read_count_final": final[sequence],
                "frequency_previous": frequency_previous,
                "frequency_final": frequency_final,
                "enrichment": enrichment,
                "log10_enrichment": math.log10(enrichment),
                "gc_fraction": (sequence.count("G") + sequence.count("C")) / sequence_length,
            }
        )
    frame = pd.DataFrame(rows)
    metadata = {
        "source_type": "canonical_public_raw_fastq",
        "previous_round": PREVIOUS_ROUND,
        "final_round": FINAL_ROUND,
        "read_count_threshold_both_rounds": read_count_threshold,
        "sequence_length": sequence_length,
        "n_selected": len(frame),
        "forward_extraction_anchor_dna": FORWARD_EXTRACTION_ANCHOR_DNA,
        "forward_anchor_match": "exact substring; upstream bases unconstrained",
        "reverse_anchor_dna": REVERSE_ANCHOR_DNA,
        "previous_fastq_filtering": previous_stats,
        "final_fastq_filtering": final_stats,
        "total_previous_fixed_length_reads": total_previous,
        "total_final_fixed_length_reads": total_final,
    }
    return frame, metadata


def partial_pearson(
    x: np.ndarray,
    y: np.ndarray,
    control: np.ndarray,
) -> PartialPearsonResult:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    control = np.asarray(control, dtype=np.float64)
    if not (x.ndim == y.ndim == control.ndim == 1):
        raise ValueError("x, y, and control must be one-dimensional")
    if not (len(x) == len(y) == len(control)):
        raise ValueError("x, y, and control must have equal lengths")
    if len(x) < 4 or not np.isfinite(np.column_stack([x, y, control])).all():
        raise ValueError("Partial Pearson requires at least four finite observations")

    design = np.column_stack([np.ones(len(control)), control])
    residual_x = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    residual_y = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    r = float(pearsonr(residual_x, residual_y).statistic)
    if not math.isfinite(r):
        raise ValueError("Partial Pearson is undefined for constant residuals")
    degrees_of_freedom = len(x) - 3
    if abs(r) >= 1.0:
        p_value = 0.0
    else:
        statistic = r * math.sqrt(degrees_of_freedom / max(1.0 - r * r, np.finfo(float).tiny))
        p_value = float(2.0 * student_t.sf(abs(statistic), df=degrees_of_freedom))
    return PartialPearsonResult(
        r=r,
        p_value=p_value,
        n=len(x),
        degrees_of_freedom=degrees_of_freedom,
    )


def _model_from_artifact(artifact: RunArtifact, device: torch.device) -> MultiTemperatureRBM:
    main = _required_mapping(artifact.resolved_config, "main", location=str(artifact.config.path))
    model = MultiTemperatureRBM(
        SEQUENCE_LENGTH,
        ALPHABET_SIZE,
        HIDDEN_UNITS_E,
        NUM_BETAS,
        HIDDEN_UNITS_G,
        l1_square_lambda=CONDITION_SPECS[artifact.condition].l1_square_lambda,
        beta_reg_lambda=float(main.get("beta_reg_lambda", 0.0)),
        l1_lambda=float(main.get("l1_lambda", 0.0)),
        diversity_lambda=float(main.get("diversity_lambda", 0.0)),
        use_non_negative=bool(main.get("use_non_negative", True)),
    ).to(device)
    payload = torch.load(
        artifact.checkpoint.path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model


def _encode_sequences(sequences: Sequence[str]) -> torch.Tensor:
    mapping = {"A": 0, "C": 1, "G": 2, "U": 3}
    integer = torch.empty((len(sequences), SEQUENCE_LENGTH), dtype=torch.long)
    for row, sequence in enumerate(sequences):
        if len(sequence) != SEQUENCE_LENGTH or set(sequence) - set(mapping):
            raise ValueError(f"Invalid {SEQUENCE_LENGTH}-nt RNA sequence: {sequence!r}")
        integer[row] = torch.tensor([mapping[base] for base in sequence])
    return torch.nn.functional.one_hot(integer, num_classes=ALPHABET_SIZE).float()


@torch.no_grad()
def _compute_design_scores(
    model: MultiTemperatureRBM,
    sequences: Sequence[str],
    *,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    if not sequences:
        return np.asarray([], dtype=np.float64)
    encoded = _encode_sequences(sequences).reshape(len(sequences), -1)
    weights = model.W.reshape(SEQUENCE_LENGTH * ALPHABET_SIZE, HIDDEN_UNITS_E)
    visible_bias = model.b_v.reshape(SEQUENCE_LENGTH * ALPHABET_SIZE)
    scores: list[np.ndarray] = []
    for start in range(0, len(sequences), batch_size):
        visible = encoded[start : start + batch_size].to(
            device=device,
            dtype=model.W.dtype,
        )
        hidden = torch.relu(visible @ weights + model.b_h).sum(dim=1)
        energy = -(visible @ visible_bias + hidden)
        scores.append(energy.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(scores)


def evaluate_partial_correlation(
    *,
    artifact: RunArtifact,
    model: MultiTemperatureRBM,
    cohort: pd.DataFrame,
    device: torch.device,
    batch_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sequences = cohort["sequence"].astype(str).tolist()
    scores = _compute_design_scores(
        model,
        sequences,
        device=device,
        batch_size=batch_size,
    )
    log_enrichment = cohort["log10_enrichment"].to_numpy(dtype=np.float64)
    gc_fraction = cohort["gc_fraction"].to_numpy(dtype=np.float64)
    raw = pearsonr(scores, log_enrichment)
    if not (math.isfinite(float(raw.statistic)) and math.isfinite(float(raw.pvalue))):
        raise ValueError(f"Raw Pearson is undefined for {artifact.condition}/seed_{artifact.seed}")
    adjusted = partial_pearson(scores, log_enrichment, gc_fraction)
    rows: list[dict[str, Any]] = []
    for index, source in cohort.reset_index(drop=True).iterrows():
        rows.append(
            {
                "condition": artifact.condition,
                "seed": artifact.seed,
                "checkpoint_sha256": artifact.checkpoint.sha256,
                **source.to_dict(),
                "design_score_e_zero_temperature": float(scores[index]),
            }
        )
    metrics = {
        "partial_n": adjusted.n,
        "partial_test_degrees_of_freedom": adjusted.degrees_of_freedom,
        "raw_pearson_r": float(raw.statistic),
        "raw_pearson_p": float(raw.pvalue),
        "partial_r": adjusted.r,
        "partial_p": adjusted.p_value,
    }
    return metrics, rows


def build_nll_cohort(
    *,
    data_dir: Path,
    split_json: Path,
    expected_n: int = EXPECTED_NLL_N,
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]], dict[str, Any]]:
    dataset = RnaSeqBetaDataset(str(data_dir))
    if dataset.get_mode_length() != SEQUENCE_LENGTH:
        raise ValueError(
            f"Dataset mode length is {dataset.get_mode_length()}, expected {SEQUENCE_LENGTH}"
        )
    if dataset.get_num_betas() != NUM_BETAS:
        raise ValueError(f"Dataset has {dataset.get_num_betas()} rounds, expected {NUM_BETAS}")
    if dataset.get_rounds_sorted() != [3, 4, 5, 6]:
        raise ValueError(f"Dataset rounds are {dataset.get_rounds_sorted()}, expected [3, 4, 5, 6]")
    test_sequences = _load_split_test_sequences(split_json, sequence_length=SEQUENCE_LENGTH)
    records: list[dict[str, Any]] = []
    onehot: list[torch.Tensor] = []
    beta_indices: list[int] = []
    for dataset_index in range(len(dataset)):
        visible, beta_index, read_count, sequence_id = dataset.get_full_record(dataset_index)
        sequence = dataset.id_to_sequence(sequence_id)
        if (
            beta_index == NUM_BETAS - 1
            and sequence in test_sequences
            and float(read_count) >= READ_COUNT_THRESHOLD
        ):
            records.append(
                {
                    "dataset_index": dataset_index,
                    "sequence_id": int(sequence_id),
                    "sequence": sequence,
                    "final_round_read_count": float(read_count),
                    "beta_index": int(beta_index),
                }
            )
            onehot.append(visible.detach().clone().float())
            beta_indices.append(int(beta_index))
    if len(records) != expected_n:
        raise ValueError(f"NLL cohort has {len(records)} sequences, expected {expected_n}")
    visible_batch = torch.stack(onehot)
    beta_batch = torch.tensor(beta_indices, dtype=torch.long)
    metadata = {
        "cohort": "fixed test, final round, read count >=5",
        "n": len(records),
        "sequence_length": SEQUENCE_LENGTH,
        "round": FINAL_ROUND,
        "beta_index": NUM_BETAS - 1,
        "unweighted_across_sequences": True,
    }
    return visible_batch, beta_batch, records, metadata


def _set_evaluation_seed(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_nll(
    *,
    artifact: RunArtifact,
    model: MultiTemperatureRBM,
    visible_batch: torch.Tensor,
    beta_batch: torch.Tensor,
    cohort_records: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    _set_evaluation_seed(EVALUATION_SEED, device)
    log_likelihood, sem_log_z = compute_ais_log_likelihood_temperature_annealing(
        rbm_model_instance=model,
        v_data_batch_input=visible_batch.to(device),
        b_data_batch_for_potts_model=beta_batch.to(device),
        num_ais_chains=AIS_CHAINS,
        K_intermediate_betas_ais=AIS_INTERMEDIATES,
        S_gibbs_steps_ais=AIS_GIBBS_STEPS,
        ais_beta_exponent_alpha=AIS_ALPHA,
        target_device=device,
    )
    nll = (-log_likelihood.detach().cpu().numpy().astype(np.float64)) / SEQUENCE_LENGTH
    if not np.isfinite(nll).all():
        raise ValueError(
            f"AIS produced non-finite per-sequence NLL values for "
            f"{artifact.condition}/seed_{artifact.seed}"
        )
    rows: list[dict[str, Any]] = []
    for index, source in enumerate(cohort_records):
        rows.append(
            {
                "condition": artifact.condition,
                "seed": artifact.seed,
                "checkpoint_sha256": artifact.checkpoint.sha256,
                **dict(source),
                "nll_nats_per_nt": float(nll[index]),
            }
        )
    sem_log_z_value = float(sem_log_z.detach().cpu().item())
    metrics = {
        "nll_n": len(nll),
        "nll_mean_nats_per_nt": float(nll.mean()),
        "nll_per_sequence_sd_sample_ddof1": (float(nll.std(ddof=1)) if len(nll) > 1 else None),
        "ais_sem_log_z": sem_log_z_value,
        "ais_sem_nll_per_nt": sem_log_z_value / SEQUENCE_LENGTH,
    }
    return metrics, rows


def _sample_sd(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    return float(np.asarray(values, dtype=np.float64).std(ddof=1))


def aggregate_seed_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    aggregates: list[dict[str, Any]] = []
    conditions = [
        condition
        for condition in CONDITION_SPECS
        if any(row.get("condition") == condition for row in rows)
    ]
    for condition in conditions:
        selected = sorted(
            (row for row in rows if row.get("condition") == condition),
            key=lambda row: PAPER_SEEDS.index(int(row["seed"])),
        )
        partial_values = [float(row["partial_r"]) for row in selected]
        partial_p_values = [float(row["partial_p"]) for row in selected]
        partial_ns = {int(row["partial_n"]) for row in selected}
        if len(partial_ns) != 1:
            raise ValueError(
                f"Partial-correlation cohort size varies within {condition}: "
                f"{sorted(partial_ns)}"
            )
        nll_rows = [row for row in selected if row.get("nll_mean_nats_per_nt") is not None]
        nll_values = [float(row["nll_mean_nats_per_nt"]) for row in nll_rows]
        nll_ns = {int(row["nll_n"]) for row in nll_rows}
        if len(nll_ns) > 1:
            raise ValueError(f"NLL cohort size varies within {condition}: {sorted(nll_ns)}")
        aggregates.append(
            {
                "condition": condition,
                "n_seeds": len(selected),
                "seeds": ",".join(str(row["seed"]) for row in selected),
                "partial_n_sequences_per_seed": next(iter(partial_ns)),
                "partial_r_mean": float(np.mean(partial_values)),
                "partial_r_sd_sample_ddof1": _sample_sd(partial_values),
                "partial_nominal_alpha": NOMINAL_ALPHA,
                "partial_nominal_p_lt_0_05_seed_count": sum(
                    value < NOMINAL_ALPHA for value in partial_p_values
                ),
                "partial_nominal_p_ge_0_05_seed_count": sum(
                    value >= NOMINAL_ALPHA for value in partial_p_values
                ),
                "nll_n_sequences_per_seed": (next(iter(nll_ns)) if nll_ns else None),
                "nll_n_seeds": len(nll_rows),
                "nll_mean_nats_per_nt": (float(np.mean(nll_values)) if nll_values else None),
                "nll_sd_sample_ddof1": _sample_sd(nll_values),
            }
        )
    return aggregates


def write_run_result(
    *,
    run_dir: Path,
    contract: Mapping[str, Any],
    metrics: Mapping[str, Any],
    output_paths: Mapping[str, Path],
) -> dict[str, Any]:
    outputs = {name: file_record(path).as_dict() for name, path in sorted(output_paths.items())}
    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "contract": dict(contract),
        "contract_sha256": _canonical_sha256(contract),
        "metrics": dict(metrics),
        "outputs": outputs,
    }
    _atomic_write_json(run_dir / "result.json", payload)
    return payload


def _require_resumable_metric(
    metrics: Mapping[str, Any],
    name: str,
    expected: int | float | None,
    *,
    result_path: Path,
) -> None:
    if name not in metrics:
        raise RuntimeError(f"Resumable result lacks metric {name}: {result_path}")
    observed = metrics[name]
    valid = False
    if expected is None:
        valid = observed is None
    elif isinstance(expected, int):
        valid = (
            isinstance(observed, int) and not isinstance(observed, bool) and observed == expected
        )
    elif isinstance(observed, (int, float)) and not isinstance(observed, bool):
        observed_float = float(observed)
        valid = math.isfinite(observed_float) and math.isclose(
            observed_float,
            expected,
            rel_tol=1.0e-12,
            abs_tol=1.0e-15,
        )
    if not valid:
        raise RuntimeError(
            f"Resumable metric {name} differs from per-sequence CSV: "
            f"{observed!r} != {expected!r}: {result_path}"
        )


def _read_finite_csv_column(
    path: Path,
    column: str,
    *,
    result_path: Path,
) -> np.ndarray:
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise RuntimeError(f"Cannot read resumable per-sequence CSV: {path}") from exc
    if column not in frame.columns:
        raise RuntimeError(f"Resumable per-sequence CSV lacks {column}: {path}")
    try:
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Resumable per-sequence CSV has invalid {column}: {path}") from exc
    if len(values) == 0 or not np.isfinite(values).all():
        raise RuntimeError(
            f"Resumable per-sequence CSV has empty or non-finite {column}: "
            f"{path}; result={result_path}"
        )
    return values


def _validate_resumable_metrics(
    *,
    payload: Mapping[str, Any],
    outputs: Mapping[str, Any],
    result_path: Path,
) -> None:
    metrics = payload.get("metrics")
    if not isinstance(metrics, Mapping):
        raise RuntimeError(f"Existing run result has invalid metrics: {result_path}")

    partial_record = outputs.get("partial_correlation_per_sequence_csv")
    if not isinstance(partial_record, Mapping):
        raise RuntimeError(f"Resumable result lacks partial per-sequence CSV: {result_path}")
    partial_path = Path(str(partial_record.get("path", ""))).expanduser().resolve()
    scores = _read_finite_csv_column(
        partial_path,
        "design_score_e_zero_temperature",
        result_path=result_path,
    )
    response = _read_finite_csv_column(
        partial_path,
        "log10_enrichment",
        result_path=result_path,
    )
    gc_fraction = _read_finite_csv_column(
        partial_path,
        "gc_fraction",
        result_path=result_path,
    )
    if not (len(scores) == len(response) == len(gc_fraction)):
        raise RuntimeError(f"Resumable partial CSV columns have unequal lengths: {partial_path}")
    try:
        raw = pearsonr(scores, response)
        adjusted = partial_pearson(scores, response, gc_fraction)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Cannot recompute resumable partial-correlation metrics: {partial_path}"
        ) from exc
    expected_partial: dict[str, int | float | None] = {
        "partial_n": adjusted.n,
        "partial_test_degrees_of_freedom": adjusted.degrees_of_freedom,
        "raw_pearson_r": float(raw.statistic),
        "raw_pearson_p": float(raw.pvalue),
        "partial_r": adjusted.r,
        "partial_p": adjusted.p_value,
    }
    for name, expected in expected_partial.items():
        _require_resumable_metric(metrics, name, expected, result_path=result_path)

    nll_record = outputs.get("nll_per_sequence_csv")
    if nll_record is None:
        expected_nll: dict[str, int | float | None] = {
            "nll_n": None,
            "nll_mean_nats_per_nt": None,
            "nll_per_sequence_sd_sample_ddof1": None,
        }
    else:
        if not isinstance(nll_record, Mapping):
            raise RuntimeError(f"Invalid resumable NLL output record: {result_path}")
        nll_path = Path(str(nll_record.get("path", ""))).expanduser().resolve()
        nll_values = _read_finite_csv_column(
            nll_path,
            "nll_nats_per_nt",
            result_path=result_path,
        )
        expected_nll = {
            "nll_n": len(nll_values),
            "nll_mean_nats_per_nt": float(nll_values.mean()),
            "nll_per_sequence_sd_sample_ddof1": (
                float(nll_values.std(ddof=1)) if len(nll_values) > 1 else None
            ),
        }
    for name, expected in expected_nll.items():
        _require_resumable_metric(metrics, name, expected, result_path=result_path)


def load_resumable_result(
    *,
    run_dir: Path,
    contract: Mapping[str, Any],
) -> dict[str, Any] | None:
    result_path = run_dir / "result.json"
    if not result_path.is_file():
        return None
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("status") != "complete"
    ):
        raise RuntimeError(f"Existing run result is incomplete: {result_path}")
    expected_contract_sha = _canonical_sha256(contract)
    if payload.get("contract_sha256") != expected_contract_sha:
        raise RuntimeError(
            f"Existing run result contract differs from current inputs: {result_path}"
        )
    if payload.get("contract") != dict(contract):
        raise RuntimeError(f"Existing run result contract payload is inconsistent: {result_path}")
    outputs = payload.get("outputs")
    if not isinstance(outputs, Mapping) or not outputs:
        raise RuntimeError(f"Existing run result has no output records: {result_path}")
    for name, record in outputs.items():
        if not isinstance(record, Mapping):
            raise RuntimeError(f"Invalid output record {name}: {result_path}")
        output_path = Path(str(record.get("path", "")))
        if not output_path.is_file():
            raise RuntimeError(f"Resumable output is missing: {output_path}")
        observed_record = file_record(output_path)
        observed = observed_record.sha256
        expected = str(record.get("sha256", ""))
        if observed != expected:
            raise RuntimeError(
                f"Resumable output SHA-256 mismatch for {output_path}: " f"{observed} != {expected}"
            )
        if record.get("size_bytes") != observed_record.size_bytes:
            raise RuntimeError(
                f"Resumable output size mismatch for {output_path}: "
                f"{record.get('size_bytes')!r} != {observed_record.size_bytes}"
            )
    _validate_resumable_metrics(
        payload=payload,
        outputs=outputs,
        result_path=result_path,
    )
    return dict(payload)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _validate_global_input_hashes(
    *,
    previous_fastq: Path,
    final_fastq: Path,
    split_json: Path,
    data_dir: Path,
    partial_only: bool,
) -> dict[str, Any]:
    previous_record = file_record(previous_fastq)
    final_record = file_record(final_fastq)
    split_record = file_record(split_json)
    expected = {
        "previous_fastq": (
            previous_record.sha256,
            CANONICAL_PREVIOUS_FASTQ_SHA256,
        ),
        "final_fastq": (final_record.sha256, CANONICAL_FINAL_FASTQ_SHA256),
        "split_json": (split_record.sha256, CANONICAL_SPLIT_SHA256),
    }
    mismatches = {
        name: {"observed": observed, "expected": required}
        for name, (observed, required) in expected.items()
        if observed != required
    }
    if mismatches:
        raise ValueError(
            "Canonical Integrin input SHA-256 mismatch: " + json.dumps(mismatches, sort_keys=True)
        )
    data_files: list[dict[str, Any]] = []
    if not partial_only:
        csv_paths = sorted(data_dir.expanduser().resolve().glob("*.csv"))
        if not csv_paths:
            raise FileNotFoundError(f"No count CSV files under {data_dir}")
        data_files = [file_record(path).as_dict() for path in csv_paths]
    return {
        "previous_fastq": previous_record.as_dict(),
        "final_fastq": final_record.as_dict(),
        "split_json": split_record.as_dict(),
        "training_count_csvs": data_files,
    }


def _analysis_dependency_records() -> list[dict[str, Any]]:
    paths = (
        Path(__file__).resolve(),
        PROJECT_ROOT / "scripts/analysis/launch_integrin_ablation_l1sq_sweep.py",
        PROJECT_ROOT / "selex_rbm/models.py",
        PROJECT_ROOT / "selex_rbm/eval/metrics.py",
        PROJECT_ROOT / "selex_rbm/data/__init__.py",
    )
    return [file_record(path).as_dict() for path in paths]


def _launcher_manifest_summary(artifacts: Sequence[RunArtifact]) -> dict[str, Any]:
    if not artifacts:
        raise ValueError("No run artifacts were selected")
    records = {
        (
            artifact.launcher_manifest.path,
            artifact.launcher_manifest.sha256,
            artifact.launcher_manifest.size_bytes,
        )
        for artifact in artifacts
    }
    if len(records) != 1:
        raise ValueError("Selected runs do not share one immutable launcher manifest")
    return {
        **artifacts[0].launcher_manifest.as_dict(),
        "schema_version": LAUNCHER_MANIFEST_SCHEMA_VERSION,
        "full_grid_semantically_validated": True,
        "runtime_sources_current_filesystem_validated": True,
        "selected_generated_config_hashes_validated": len(artifacts),
        "selected_job_record_hashes_validated": len(artifacts),
    }


def _validate_data_inputs_against_launcher_manifest(
    *,
    launcher_manifest: Mapping[str, Any],
    global_inputs: Mapping[str, Any],
    partial_only: bool,
) -> list[dict[str, Any]]:
    manifest_path = Path(str(launcher_manifest["path"]))
    payload = _load_json_mapping(manifest_path, description="launcher manifest")
    contract = payload.get("contract")
    if not isinstance(contract, Mapping):
        raise ValueError(f"Launcher manifest lacks a contract mapping: {manifest_path}")
    archived_inputs = contract.get("data_inputs")
    if not isinstance(archived_inputs, list) or not archived_inputs:
        raise ValueError(f"Launcher manifest lacks frozen data_inputs: {manifest_path}")
    validated = [
        _validate_archived_file_record(
            raw,
            description=f"launcher data input {index}",
            archive_path=manifest_path,
        ).as_dict()
        for index, raw in enumerate(archived_inputs)
    ]

    split_sha = str(global_inputs["split_json"]["sha256"])
    archived_hashes = {str(record["sha256"]) for record in validated}
    if split_sha not in archived_hashes:
        raise ValueError(
            "Evaluation split JSON does not match the split frozen by the training launcher"
        )
    if not partial_only:
        evaluation_hashes = {
            split_sha,
            *(str(record["sha256"]) for record in global_inputs["training_count_csvs"]),
        }
        if evaluation_hashes != archived_hashes:
            raise ValueError(
                "Evaluation count CSVs/split do not match the data inputs frozen by "
                "the training launcher"
            )
    return validated


def _environment_metadata(device: torch.device) -> dict[str, Any]:
    device_metadata: dict[str, Any] = {"requested": str(device), "type": device.type}
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        device_metadata.update(
            {
                "index": index,
                "name": properties.name,
                "total_memory_bytes": int(properties.total_memory),
                "compute_capability": f"{properties.major}.{properties.minor}",
            }
        )
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "device": device_metadata,
    }


def _run_contract(
    *,
    artifact: RunArtifact,
    global_inputs: Mapping[str, Any],
    dependencies: Sequence[Mapping[str, Any]],
    partial_metadata: Mapping[str, Any],
    nll_metadata: Mapping[str, Any] | None,
    partial_only: bool,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis": "integrin_ablation_l1_canonical_36nt",
        "condition": artifact.condition,
        "seed": artifact.seed,
        "checkpoint": artifact.checkpoint.as_dict(),
        "resolved_config": artifact.config.as_dict(),
        "generated_config": artifact.generated_config.as_dict(),
        "launcher_job_record": artifact.launcher_job_record.as_dict(),
        "launcher_manifest": artifact.launcher_manifest.as_dict(),
        "launcher_base_config": artifact.launcher_base_config.as_dict(),
        "checkpoint_hash_archive": (
            artifact.checkpoint_hash_archive.as_dict()
            if artifact.checkpoint_hash_archive is not None
            else None
        ),
        "checkpoint_epoch": artifact.checkpoint_epoch,
        "model_shape": artifact.model_shape,
        "global_inputs": dict(global_inputs),
        "analysis_dependencies": list(dependencies),
        "protocol": {
            "partial_only": partial_only,
            "partial_correlation": {
                **dict(partial_metadata),
                "score": "E-side zero-temperature hidden-minimized design score; G excluded",
                "response": "log10 normalized-frequency enrichment R6/R5",
                "control": "GC fraction",
                "p_value_degrees_of_freedom": "n-3",
            },
            "nll": (
                None
                if nll_metadata is None
                else {
                    **dict(nll_metadata),
                    "ais_chains_M": AIS_CHAINS,
                    "ais_intermediates_K": AIS_INTERMEDIATES,
                    "ais_gibbs_steps_S": AIS_GIBBS_STEPS,
                    "ais_alpha": AIS_ALPHA,
                    "evaluation_seed": EVALUATION_SEED,
                }
            ),
        },
    }


PARTIAL_SOURCE_COLUMNS = (
    "condition",
    "seed",
    "checkpoint_sha256",
    "sequence",
    "read_count_previous",
    "read_count_final",
    "frequency_previous",
    "frequency_final",
    "enrichment",
    "log10_enrichment",
    "gc_fraction",
    "design_score_e_zero_temperature",
)
NLL_SOURCE_COLUMNS = (
    "condition",
    "seed",
    "checkpoint_sha256",
    "dataset_index",
    "sequence_id",
    "sequence",
    "final_round_read_count",
    "beta_index",
    "nll_nats_per_nt",
)
PER_SEED_COLUMNS = (
    "condition",
    "seed",
    "checkpoint_sha256",
    "config_sha256",
    "partial_n",
    "partial_test_degrees_of_freedom",
    "raw_pearson_r",
    "raw_pearson_p",
    "partial_r",
    "partial_p",
    "nll_n",
    "nll_mean_nats_per_nt",
    "nll_per_sequence_sd_sample_ddof1",
    "ais_sem_log_z",
    "ais_sem_nll_per_nt",
)
AGGREGATE_COLUMNS = (
    "condition",
    "n_seeds",
    "seeds",
    "partial_n_sequences_per_seed",
    "partial_r_mean",
    "partial_r_sd_sample_ddof1",
    "partial_nominal_alpha",
    "partial_nominal_p_lt_0_05_seed_count",
    "partial_nominal_p_ge_0_05_seed_count",
    "nll_n_sequences_per_seed",
    "nll_n_seeds",
    "nll_mean_nats_per_nt",
    "nll_sd_sample_ddof1",
)


def _selected_conditions(values: Sequence[str] | None) -> tuple[str, ...]:
    if not values:
        return tuple(CONDITION_SPECS)
    selected = set(values)
    return tuple(condition for condition in CONDITION_SPECS if condition in selected)


def _selected_seeds(values: Sequence[int] | None) -> tuple[int, ...]:
    if not values:
        return PAPER_SEEDS
    invalid = sorted(set(values) - set(PAPER_SEEDS))
    if invalid:
        raise ValueError(f"Non-canonical seed selection: {invalid}")
    selected = set(values)
    return tuple(seed for seed in PAPER_SEEDS if seed in selected)


def _parse_device(value: str) -> torch.device:
    device = torch.device(value)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"CUDA device requested but CUDA is unavailable: {value}")
        index = device.index if device.index is not None else 0
        if index < 0 or index >= torch.cuda.device_count():
            raise ValueError(
                f"CUDA device index {index} is unavailable; "
                f"device_count={torch.cuda.device_count()}"
            )
        torch.cuda.set_device(index)
    return device


def _ensure_input_records_unchanged(records: Sequence[Mapping[str, Any]]) -> None:
    for record in records:
        path = Path(str(record["path"]))
        observed = sha256_file(path)
        if observed != record["sha256"]:
            raise RuntimeError(
                f"Input changed during evaluation: {path} " f"({observed} != {record['sha256']})"
            )


def run(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_grad_enabled(False)
    device = _parse_device(args.device)
    conditions = _selected_conditions(args.condition)
    seeds = _selected_seeds(args.seed)
    training_root = args.training_root.expanduser().resolve()
    output_root = args.output_dir.expanduser().resolve()
    evaluation_root = output_root / "partial_only" if args.partial_only else output_root

    global_inputs = _validate_global_input_hashes(
        previous_fastq=args.previous_fastq,
        final_fastq=args.final_fastq,
        split_json=args.split_json,
        data_dir=args.data_dir,
        partial_only=args.partial_only,
    )
    partial_cohort, partial_metadata = build_partial_cohort(
        previous_fastq=args.previous_fastq,
        final_fastq=args.final_fastq,
        split_json=args.split_json,
    )
    visible_batch: torch.Tensor | None = None
    beta_batch: torch.Tensor | None = None
    nll_records: list[dict[str, Any]] = []
    nll_metadata: dict[str, Any] | None = None
    if not args.partial_only:
        visible_batch, beta_batch, nll_records, nll_metadata = build_nll_cohort(
            data_dir=args.data_dir,
            split_json=args.split_json,
        )

    artifacts = [
        validate_run_artifact(training_root, condition, seed)
        for condition in conditions
        for seed in seeds
    ]
    expected_run_count = len(conditions) * len(seeds)
    if len(artifacts) != expected_run_count:
        raise RuntimeError(
            f"Preflight validated {len(artifacts)} runs, expected {expected_run_count}"
        )
    launcher_manifest = _launcher_manifest_summary(artifacts)
    launcher_data_inputs = _validate_data_inputs_against_launcher_manifest(
        launcher_manifest=launcher_manifest,
        global_inputs=global_inputs,
        partial_only=args.partial_only,
    )
    dependencies = _analysis_dependency_records()
    evaluation_root.mkdir(parents=True, exist_ok=True)

    per_seed_rows: list[dict[str, Any]] = []
    consolidated_partial_rows: list[dict[str, Any]] = []
    consolidated_nll_rows: list[dict[str, Any]] = []
    per_run_result_paths: list[Path] = []
    for artifact in artifacts:
        run_output = evaluation_root / "runs" / artifact.condition / f"seed_{artifact.seed}"
        contract = _run_contract(
            artifact=artifact,
            global_inputs=global_inputs,
            dependencies=dependencies,
            partial_metadata=partial_metadata,
            nll_metadata=nll_metadata,
            partial_only=args.partial_only,
        )
        resumed = None
        if not args.force:
            resumed = load_resumable_result(run_dir=run_output, contract=contract)
        if resumed is None:
            model = _model_from_artifact(artifact, device)
            partial_metrics, partial_rows = evaluate_partial_correlation(
                artifact=artifact,
                model=model,
                cohort=partial_cohort,
                device=device,
                batch_size=args.score_batch_size,
            )
            partial_path = run_output / "partial_correlation_per_sequence.csv"
            _atomic_write_csv(
                partial_path,
                partial_rows,
                fieldnames=PARTIAL_SOURCE_COLUMNS,
            )
            output_paths = {
                "partial_correlation_per_sequence_csv": partial_path,
            }
            metrics: dict[str, Any] = {
                **partial_metrics,
                "nll_n": None,
                "nll_mean_nats_per_nt": None,
                "nll_per_sequence_sd_sample_ddof1": None,
                "ais_sem_log_z": None,
                "ais_sem_nll_per_nt": None,
            }
            if not args.partial_only:
                assert visible_batch is not None
                assert beta_batch is not None
                nll_metrics, per_sequence_nll = evaluate_nll(
                    artifact=artifact,
                    model=model,
                    visible_batch=visible_batch,
                    beta_batch=beta_batch,
                    cohort_records=nll_records,
                    device=device,
                )
                nll_path = run_output / "nll_per_sequence.csv"
                _atomic_write_csv(
                    nll_path,
                    per_sequence_nll,
                    fieldnames=NLL_SOURCE_COLUMNS,
                )
                output_paths["nll_per_sequence_csv"] = nll_path
                metrics.update(nll_metrics)
            if sha256_file(artifact.checkpoint.path) != artifact.checkpoint.sha256:
                raise RuntimeError(
                    f"Checkpoint changed during evaluation: {artifact.checkpoint.path}"
                )
            if sha256_file(artifact.config.path) != artifact.config.sha256:
                raise RuntimeError(
                    f"Resolved config changed during evaluation: {artifact.config.path}"
                )
            resumed = write_run_result(
                run_dir=run_output,
                contract=contract,
                metrics=metrics,
                output_paths=output_paths,
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        result_path = run_output / "result.json"
        per_run_result_paths.append(result_path)
        metrics = dict(resumed["metrics"])
        per_seed_rows.append(
            {
                "condition": artifact.condition,
                "seed": artifact.seed,
                "checkpoint_sha256": artifact.checkpoint.sha256,
                "config_sha256": artifact.config.sha256,
                **metrics,
            }
        )
        output_records = resumed["outputs"]
        partial_path = Path(output_records["partial_correlation_per_sequence_csv"]["path"])
        consolidated_partial_rows.extend(_read_csv_rows(partial_path))
        if not args.partial_only:
            nll_path = Path(output_records["nll_per_sequence_csv"]["path"])
            consolidated_nll_rows.extend(_read_csv_rows(nll_path))

    aggregate_rows = aggregate_seed_rows(per_seed_rows)
    per_seed_path = evaluation_root / "per_seed.csv"
    partial_source_path = evaluation_root / "partial_correlation_per_sequence.csv"
    nll_source_path = evaluation_root / "nll_per_sequence.csv"
    aggregate_csv_path = evaluation_root / "condition_aggregate.csv"
    aggregate_json_path = evaluation_root / "condition_aggregate.json"
    manifest_path = evaluation_root / "manifest.json"
    _atomic_write_csv(per_seed_path, per_seed_rows, fieldnames=PER_SEED_COLUMNS)
    _atomic_write_csv(
        partial_source_path,
        consolidated_partial_rows,
        fieldnames=PARTIAL_SOURCE_COLUMNS,
    )
    if not args.partial_only:
        _atomic_write_csv(
            nll_source_path,
            consolidated_nll_rows,
            fieldnames=NLL_SOURCE_COLUMNS,
        )
    _atomic_write_csv(
        aggregate_csv_path,
        aggregate_rows,
        fieldnames=AGGREGATE_COLUMNS,
    )
    _atomic_write_json(
        aggregate_json_path,
        {
            "schema_version": SCHEMA_VERSION,
            "analysis": "integrin_ablation_l1_canonical_36nt",
            "partial_only": args.partial_only,
            "conditions": aggregate_rows,
        },
    )

    immutable_input_records = [
        global_inputs["previous_fastq"],
        global_inputs["final_fastq"],
        global_inputs["split_json"],
        *global_inputs["training_count_csvs"],
        *launcher_data_inputs,
        *dependencies,
        *(
            item
            for artifact in artifacts
            for item in (
                artifact.checkpoint.as_dict(),
                artifact.config.as_dict(),
                artifact.generated_config.as_dict(),
                artifact.launcher_job_record.as_dict(),
                artifact.launcher_base_config.as_dict(),
            )
        ),
        launcher_manifest,
    ]
    _ensure_input_records_unchanged(immutable_input_records)

    output_paths = [
        per_seed_path,
        partial_source_path,
        aggregate_csv_path,
        aggregate_json_path,
        *per_run_result_paths,
    ]
    if not args.partial_only:
        output_paths.append(nll_source_path)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "analysis": "integrin_ablation_l1_canonical_36nt",
        "status": "complete",
        "evaluation_only": True,
        "training_performed": False,
        "partial_only": args.partial_only,
        "selection": {
            "conditions": list(conditions),
            "seeds": list(seeds),
            "n_runs": len(artifacts),
            "is_full_8_condition_10_seed_sweep": (
                conditions == tuple(CONDITION_SPECS) and seeds == PAPER_SEEDS
            ),
        },
        "protocol": {
            "partial_correlation": partial_metadata,
            "nll": nll_metadata,
            "ais": (
                None
                if args.partial_only
                else {
                    "chains_M": AIS_CHAINS,
                    "intermediates_K": AIS_INTERMEDIATES,
                    "gibbs_steps_S": AIS_GIBBS_STEPS,
                    "alpha": AIS_ALPHA,
                    "evaluation_seed": EVALUATION_SEED,
                }
            ),
            "aggregate_standard_deviation": "sample SD across training seeds, ddof=1",
            "nominal_significance_alpha": NOMINAL_ALPHA,
        },
        "inputs": {
            **global_inputs,
            "launcher_manifest": launcher_manifest,
            "launcher_frozen_data_inputs": launcher_data_inputs,
            "runs": [
                {
                    "condition": artifact.condition,
                    "seed": artifact.seed,
                    "checkpoint": artifact.checkpoint.as_dict(),
                    "resolved_config": artifact.config.as_dict(),
                    "generated_config": artifact.generated_config.as_dict(),
                    "launcher_job_record": artifact.launcher_job_record.as_dict(),
                    "launcher_base_config": artifact.launcher_base_config.as_dict(),
                    "checkpoint_hash_archive": (
                        artifact.checkpoint_hash_archive.as_dict()
                        if artifact.checkpoint_hash_archive is not None
                        else None
                    ),
                }
                for artifact in artifacts
            ],
            "analysis_dependencies": dependencies,
        },
        "outputs": {
            path.relative_to(evaluation_root).as_posix(): file_record(path).as_dict()
            for path in sorted(output_paths)
        },
        "environment": _environment_metadata(device),
        "validation": {
            "status": "passed",
            "all_selected_checkpoints_present_and_strictly_loaded": True,
            "all_selected_resolved_configs_match_condition_and_seed": True,
            "all_selected_generated_configs_match_full_launcher_contract": True,
            "all_selected_checkpoint_and_config_hashes_match_launcher_job_records": True,
            "launcher_runtime_sources_match_current_filesystem": True,
            "evaluation_data_match_launcher_frozen_training_inputs": True,
            "all_inputs_hash_pinned_and_unchanged": True,
            "partial_cohort_n": len(partial_cohort),
            "nll_cohort_n": (None if args.partial_only else len(nll_records)),
            "per_seed_row_count": len(per_seed_rows),
            "partial_per_sequence_row_count": len(consolidated_partial_rows),
            "nll_per_sequence_row_count": (
                None if args.partial_only else len(consolidated_nll_rows)
            ),
        },
    }
    _atomic_write_json(manifest_path, manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-root",
        type=Path,
        required=True,
        help="Root containing <condition>/seed_<seed>/ checkpoint and config files",
    )
    parser.add_argument("--previous-fastq", type=Path, required=True)
    parser.add_argument("--final-fastq", type=Path, required=True)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "selex_data/RAPT3/processed/counts",
    )
    parser.add_argument(
        "--split-json",
        type=Path,
        default=PROJECT_ROOT / "selex_data/RAPT3/metadata/split_info.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--condition",
        action="append",
        choices=tuple(CONDITION_SPECS),
        help="Evaluate only this condition; repeat for multiple conditions",
    )
    parser.add_argument(
        "--seed",
        action="append",
        type=int,
        help="Evaluate only this canonical training seed; repeat for multiple seeds",
    )
    parser.add_argument(
        "--partial-only",
        action="store_true",
        help="Compute only the inexpensive n=61 partial-correlation analysis",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Atomically replace selected per-run results instead of resuming them",
    )
    parser.add_argument("--score-batch-size", type=int, default=1024)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.score_batch_size <= 0:
        raise ValueError("--score-batch-size must be positive")
    manifest = run(args)
    print(
        f"Completed {manifest['selection']['n_runs']} evaluation run(s); "
        f"outputs: {args.output_dir.expanduser().resolve()}"
    )


if __name__ == "__main__":
    main()
