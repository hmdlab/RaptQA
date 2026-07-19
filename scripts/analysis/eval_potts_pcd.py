#!/usr/bin/env python3
"""Evaluate a paper-protocol Potts DCA checkpoint with auditable source data.

NLL uses canonical final-round test sequences with read count at least five;
reconstruction uses the final-round Top-200 canonical test sequences, with
stable final-CSV ordering for read-count ties.  The RNG is reset immediately
before each calculation so reconstruction cannot perturb AIS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.baselines.potts_dca import MultiBetaPottsDCA, PottsDCASpec
from selex_rbm.baselines.potts_dca_ais import compute_potts_dca_ais_nll


TARGET_TO_DATASET = {
    "Integrin": "RAPT3",
    "hFGF9": "RAPT4",
    "TG2": "RAPT1",
}
CANONICAL_ROUNDS = {
    "RAPT3": (3, 4, 5, 6),
    "RAPT4": (1, 2, 3, 4, 5, 6),
    "RAPT1": (0, 1, 2, 3, 4, 5, 6, 7, 8),
}
CANONICAL_SEQUENCE_LENGTH = {"RAPT3": 40, "RAPT4": 35, "RAPT1": 30}
CANONICAL_NLL_N = {"RAPT3": 69, "RAPT4": 79, "RAPT1": 58}
CANONICAL_SPLIT_FILE_SHA256 = {
    "RAPT3": frozenset({"850865aff805ea8e925bc1109877231e9a322e32d3002108562f3bff90850785"}),
    "RAPT4": frozenset({"b6de6b10eff21f3d580031660f99c7540479ce1cb131beb3f577cfef05998efd"}),
    # The first digest is the run-time artifact.  The second is the public copy,
    # whose sequence lists are identical but whose local path metadata was removed.
    "RAPT1": frozenset(
        {
            "23304a64ec172bc9c086b34c61a3e0b1d6f387ab98251901e26a8508ac20eb54",
            "c1d9c439f3378b606d8ce5949d901e0f7b4f1c03d4bcc0913f31a995198f39c7",
        }
    ),
}
CANONICAL_SPLIT_SEQUENCE_SHA256 = {
    "RAPT3": {
        "train_seqs": "93367779451d7b9a8dc30850b0cced6844def8880e69c8825a4bf2acc135c8c9",
        "test_seqs": "f8663062f54ad7c02618a97ab863c4158a6df5ca9c1eee27d398e9191a9c3f7b",
    },
    "RAPT4": {
        "train_seqs": "9db9fc472c98a4f3d933fdbfa2b878ed988cf6e29e5d32f00a45a433b608c7ef",
        "test_seqs": "1840d1c496d58fe033f76f9a94faa17d2d91d15c9d9fca64dcaa761f053da8bf",
    },
    "RAPT1": {
        "train_seqs": "84624a90e6dc38357421b61a4ec2ba969a496b2821a5e4ce9085113d6f2efdcc",
        "test_seqs": "aa240eb6f778238a55bc85b5ad4fa610db7b19535d17e72025c24062fb1ba710",
    },
}
DEFAULT_FINAL_ROUND = {
    "RAPT3": 6,
    "RAPT4": 6,
    "RAPT1": 8,
}

RC_THRESHOLD = 5
AIS_CHAINS = 128
AIS_INTERMEDIATES = 1000
AIS_GIBBS = 2
AIS_ALPHA = 4.0
RECON_SAMPLES = 50
EVAL_SEED = 1234
RECON_TOP_N = 200
SCHEMA_VERSION = 2

FIXED_TRAINING_CONFIG: dict[str, Any] = {
    "include_g_fields": True,
    "include_g_couplings": True,
    "sampling_strategy": "count_weighted",
    "epochs": 20_000,
    "batch_size": 65_536,
    "lr": 1e-4,
    "cd_steps": 2,
    "l2_lambda": 1e-3,
    "checkpoint_interval": 5_000,
}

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
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class EvaluationData:
    """Final-round test records selected for checkpoint evaluation."""

    onehot: torch.Tensor
    integer: torch.Tensor
    beta_idx: torch.Tensor
    sequences: list[str]
    read_counts: torch.Tensor
    round_csv: Path
    round_files: tuple[Path, ...]
    final_round: int
    final_beta_idx: int


@dataclass(frozen=True)
class ReconstructionMetrics:
    """Per-sequence reconstruction metrics, averaged over repeated samples."""

    hamming_per_nt: torch.Tensor
    legacy_onehot_mse: torch.Tensor
    hamming_per_nt_mean: float
    hamming_per_nt_std: float
    legacy_onehot_mse_mean: float
    legacy_onehot_mse_std: float


@dataclass(frozen=True)
class ModelEvaluation:
    """Numerical outputs needed for summary and sequence-level source data."""

    reconstruction: ReconstructionMetrics
    energy: torch.Tensor
    log_z: float
    nll: torch.Tensor
    nll_per_nt: torch.Tensor
    nll_per_nt_mean: float
    nll_per_nt_std: float
    sem_log_z: float


def sha256_file(path: Path | str) -> str:
    """Return a streaming SHA-256 digest for *path*."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_code_dependency(relative_path: str) -> Path:
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("Code dependency paths must be non-empty strings")
    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise ValueError(f"Code dependency path must be project-relative: {relative_path!r}")
    resolved = (_PROJECT_ROOT / candidate).resolve()
    try:
        resolved.relative_to(_PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError(f"Code dependency escapes the project root: {relative_path!r}") from exc
    return resolved


def build_code_provenance(dependencies: Sequence[str]) -> dict[str, Any]:
    """Hash an ordered set of project-relative runtime dependencies."""

    expected = tuple(dependencies)
    if len(expected) != len(set(expected)):
        raise ValueError("Code dependency paths must be unique")
    records: list[dict[str, str]] = []
    combined = hashlib.sha256()
    for relative_path in expected:
        path = _resolve_code_dependency(relative_path)
        if not path.is_file():
            raise FileNotFoundError(f"Code dependency does not exist: {path}")
        digest = sha256_file(path)
        records.append({"path": relative_path, "sha256": digest})
        combined.update(relative_path.encode("utf-8"))
        combined.update(b"\0")
        combined.update(digest.encode("ascii"))
        combined.update(b"\n")
    return {"combined_sha256": combined.hexdigest(), "files": records}


def validate_code_provenance(
    record: Any,
    *,
    expected_dependencies: Sequence[str],
    context: str,
) -> dict[str, Any]:
    """Validate dependency paths and hashes against the current source tree."""

    if not isinstance(record, Mapping):
        raise ValueError(f"{context} must be an object")
    if set(record) != {"combined_sha256", "files"}:
        raise ValueError(f"{context} must contain only combined_sha256 and files")
    files = record.get("files")
    if not isinstance(files, list):
        raise ValueError(f"{context}.files must be a list")
    expected = tuple(expected_dependencies)
    paths = [item.get("path") if isinstance(item, Mapping) else None for item in files]
    if (
        not all(isinstance(path, str) for path in paths)
        or len(paths) != len(set(paths))
        or tuple(paths) != expected
    ):
        raise ValueError(f"{context} must contain the exact dependency set in canonical order")

    combined = hashlib.sha256()
    validated_files: list[dict[str, str]] = []
    for index, (item, relative_path) in enumerate(zip(files, expected)):
        if not isinstance(item, Mapping) or set(item) != {"path", "sha256"}:
            raise ValueError(f"{context}.files[{index}] must contain only path and sha256")
        stored_digest = item.get("sha256")
        if not isinstance(stored_digest, str) or _SHA256_PATTERN.fullmatch(stored_digest) is None:
            raise ValueError(f"{context}.files[{index}].sha256 must be 64 lowercase hex digits")
        path = _resolve_code_dependency(relative_path)
        if not path.is_file():
            raise FileNotFoundError(f"{context} dependency is missing: {path}")
        current_digest = sha256_file(path)
        if stored_digest != current_digest:
            raise ValueError(f"{context} SHA-256 mismatch: {relative_path}")
        validated_files.append({"path": relative_path, "sha256": current_digest})
        combined.update(relative_path.encode("utf-8"))
        combined.update(b"\0")
        combined.update(current_digest.encode("ascii"))
        combined.update(b"\n")

    stored_combined = record.get("combined_sha256")
    if not isinstance(stored_combined, str) or _SHA256_PATTERN.fullmatch(stored_combined) is None:
        raise ValueError(f"{context}.combined_sha256 must be 64 lowercase hex digits")
    if stored_combined != combined.hexdigest():
        raise ValueError(f"{context} combined SHA-256 mismatch")
    return {"combined_sha256": stored_combined, "files": validated_files}


def assert_code_provenance_unchanged(
    snapshot: Mapping[str, Any], *, expected_dependencies: Sequence[str]
) -> None:
    """Fail if evaluation dependencies changed after the initial snapshot."""

    current = build_code_provenance(expected_dependencies)
    if current != snapshot:
        raise RuntimeError("Evaluation code changed while the evaluation was running")


def evaluation_environment(device: torch.device) -> dict[str, Any]:
    """Record the minimal software and hardware environment for evaluation."""

    device_record: dict[str, Any] = {"type": device.type}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        device_record.update(
            {
                "name": properties.name,
                "total_memory_bytes": properties.total_memory,
                "compute_capability": f"{properties.major}.{properties.minor}",
            }
        )
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "device": device_record,
    }


def set_evaluation_seed(seed: int) -> None:
    """Reset all RNGs used by reconstruction and AIS."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    """Resolve a requested device without silently falling back from CUDA."""

    device = torch.device(requested)
    if device.type != "cuda":
        return device
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested ({requested!r}), but CUDA is not available")
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise RuntimeError(
            f"CUDA device requested ({requested!r}), but only "
            f"{torch.cuda.device_count()} CUDA device(s) are visible"
        )
    return device


def _round_number(path: Path, dataset: str) -> int:
    match = re.match(rf"^{re.escape(dataset)}-(\d+)R(?:[^0-9].*)?\.csv$", path.name)
    if match is None:
        raise ValueError(f"Cannot parse SELEX round from {path.name!r} for dataset {dataset}")
    return int(match.group(1))


def _discover_round_files(data_dir: Path, dataset: str) -> list[tuple[int, Path]]:
    discovered = [
        (_round_number(path, dataset), path) for path in data_dir.glob(f"{dataset}-*R*.csv")
    ]
    if not discovered:
        raise FileNotFoundError(f"No CSV files matching {dataset}-*R*.csv in {data_dir}")
    discovered.sort(key=lambda item: (item[0], item[1].name))
    rounds = [round_number for round_number, _ in discovered]
    if len(rounds) != len(set(rounds)):
        raise ValueError(
            f"Multiple count CSV files found for the same round in {data_dir}: {rounds}"
        )
    return discovered


def validate_round_contract(round_records: Sequence[tuple[int, Path]], *, dataset: str) -> None:
    """Require the exact pre-registered SELEX round series for a paper target."""

    observed = tuple(round_number for round_number, _ in round_records)
    expected = CANONICAL_ROUNDS[dataset]
    if observed != expected:
        raise ValueError(
            f"{dataset} canonical rounds are {expected}, but the input contains {observed}"
        )


def validate_beta_schedule(betas: torch.Tensor) -> None:
    """Reject corrupted or non-monotone learned inverse temperatures."""

    values = betas.detach().cpu().to(torch.float64)
    if values.ndim != 1 or values.numel() == 0:
        raise ValueError(
            f"Beta schedule must be a non-empty vector, got shape {tuple(values.shape)}"
        )
    if not torch.isfinite(values).all():
        raise ValueError("Beta schedule must contain only finite values")
    if values.numel() > 1 and not torch.all(values[1:] > values[:-1]):
        raise ValueError(f"Beta schedule must be strictly increasing, got {values.tolist()}")


def _same_path(left: Any, right: Path) -> bool:
    if not isinstance(left, (str, Path)):
        return False
    return Path(left).expanduser().resolve() == right.expanduser().resolve()


def _require_config_value(config: Mapping[str, Any], key: str, expected: Any) -> None:
    if key not in config:
        raise ValueError(f"Checkpoint config is missing {key!r}")
    actual = config[key]
    if isinstance(expected, float):
        try:
            matches = math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-15)
        except (TypeError, ValueError):
            matches = False
    else:
        matches = actual == expected
    if not matches:
        raise ValueError(f"Checkpoint config.{key}={actual!r}; expected {expected!r}")


def validate_training_contract(
    checkpoint: Mapping[str, Any],
    *,
    dataset: str,
    training_seed: int,
    data_dir: Path | str,
    split_json: Path | str,
) -> Mapping[str, Any]:
    """Validate the fixed, Methods-aligned training configuration."""

    if int(checkpoint.get("epoch", -1)) != 19_999:
        raise ValueError(
            f"Checkpoint epoch={checkpoint.get('epoch')!r}; expected final epoch 19999"
        )
    config = checkpoint.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("Checkpoint is missing its training config")
    _require_config_value(config, "dataset", dataset)
    _require_config_value(config, "seed", training_seed)
    for key, expected in FIXED_TRAINING_CONFIG.items():
        _require_config_value(config, key, expected)

    data_path = Path(data_dir).expanduser().resolve()
    split_path = Path(split_json).expanduser().resolve()
    if not _same_path(config.get("data_dir"), data_path):
        raise ValueError(
            f"Checkpoint config.data_dir={config.get('data_dir')!r}; expected {str(data_path)!r}"
        )
    if not _same_path(config.get("split_json"), split_path):
        raise ValueError(
            f"Checkpoint config.split_json={config.get('split_json')!r}; "
            f"expected {str(split_path)!r}"
        )
    return config


def _validate_hashed_record(
    record: Any,
    *,
    expected_path: Path,
    context: str,
    size_key: str = "size_bytes",
) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ValueError(f"Checkpoint provenance {context} must be an object")
    path = expected_path.expanduser().resolve()
    if not _same_path(record.get("path"), path):
        raise ValueError(
            f"Checkpoint provenance {context}.path={record.get('path')!r}; expected {str(path)!r}"
        )
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint provenance {context} file is missing: {path}")
    digest = sha256_file(path)
    if record.get("sha256") != digest:
        raise ValueError(f"Checkpoint provenance {context} SHA-256 mismatch: {path}")
    if size_key in record and int(record[size_key]) != path.stat().st_size:
        raise ValueError(f"Checkpoint provenance {context} size mismatch: {path}")
    return {"path": str(path), "sha256": digest, "size": path.stat().st_size}


def split_sequence_sha256(split_path: Path | str) -> dict[str, str]:
    """Hash ordered split membership independently of incidental JSON metadata."""

    path = Path(split_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read split JSON: {path}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"Split JSON must contain an object: {path}")

    result: dict[str, str] = {}
    for key in ("train_seqs", "test_seqs"):
        sequences = payload.get(key)
        if not isinstance(sequences, list) or not all(
            isinstance(sequence, str) for sequence in sequences
        ):
            raise ValueError(f"Split JSON {key} must be a list of strings: {path}")
        digest = hashlib.sha256()
        for sequence in sequences:
            try:
                digest.update(sequence.encode("ascii"))
            except UnicodeEncodeError as exc:
                raise ValueError(f"Split JSON {key} contains a non-ASCII sequence: {path}") from exc
            digest.update(b"\n")
        result[key] = digest.hexdigest()
    return result


def validate_split_provenance(
    record: Any,
    *,
    expected_path: Path,
    dataset: str,
) -> dict[str, Any]:
    """Validate a canonical split while allowing metadata-only sanitisation."""

    if not isinstance(record, Mapping):
        raise ValueError("Checkpoint provenance split must be an object")
    path = expected_path.expanduser().resolve()
    if not _same_path(record.get("path"), path):
        raise ValueError(
            f"Checkpoint provenance split.path={record.get('path')!r}; expected {str(path)!r}"
        )
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint provenance split file is missing: {path}")

    stored_digest = record.get("sha256")
    if not isinstance(stored_digest, str) or _SHA256_PATTERN.fullmatch(stored_digest) is None:
        raise ValueError("Checkpoint provenance split.sha256 must be 64 lowercase hex digits")
    if stored_digest not in CANONICAL_SPLIT_FILE_SHA256[dataset]:
        raise ValueError(
            f"Checkpoint provenance {dataset} split SHA-256 is not recognised: {stored_digest}"
        )

    current_digest = sha256_file(path)
    sequence_digests = split_sequence_sha256(path)
    expected_sequence_digests = CANONICAL_SPLIT_SEQUENCE_SHA256[dataset]
    if sequence_digests != expected_sequence_digests:
        raise ValueError(f"{dataset} split membership or ordering is not canonical")

    # A size difference is expected when only auxiliary metadata has been
    # sanitised.  For byte-identical files it remains a useful corruption check.
    if (
        stored_digest == current_digest
        and "size_bytes" in record
        and int(record["size_bytes"]) != path.stat().st_size
    ):
        raise ValueError(f"Checkpoint provenance split size mismatch: {path}")
    return {
        "path": str(path),
        "sha256": current_digest,
        "checkpoint_sha256": stored_digest,
        "size": path.stat().st_size,
        "sequence_sha256": sequence_digests,
    }


def validate_checkpoint_provenance(
    checkpoint: Mapping[str, Any],
    *,
    dataset: str,
    data_dir: Path | str,
    split_json: Path | str,
) -> Mapping[str, Any]:
    """Match the checkpoint's training inputs and script to current bytes."""

    provenance = checkpoint.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("Checkpoint is missing training provenance")
    if provenance.get("dataset") != dataset:
        raise ValueError(
            f"Checkpoint provenance dataset={provenance.get('dataset')!r}; expected {dataset!r}"
        )

    data_path = Path(data_dir).expanduser().resolve()
    data_record = provenance.get("data")
    if not isinstance(data_record, Mapping):
        raise ValueError("Checkpoint provenance data must be an object")
    if not _same_path(data_record.get("directory"), data_path):
        raise ValueError("Checkpoint provenance data directory does not match --data-dir")
    stored_files = data_record.get("files")
    if not isinstance(stored_files, list):
        raise ValueError("Checkpoint provenance data.files must be a list")
    current_files = sorted(data_path.glob("*.csv"))
    if not current_files:
        raise FileNotFoundError(f"No CSV files found in {data_path}")
    if len(stored_files) != len(current_files):
        raise ValueError(
            "Checkpoint provenance data file count differs from the current data directory"
        )
    combined = hashlib.sha256()
    for index, (record, path) in enumerate(zip(stored_files, current_files)):
        validated = _validate_hashed_record(
            record,
            expected_path=path,
            context=f"data.files[{index}]",
        )
        combined.update(path.name.encode("utf-8"))
        combined.update(b"\0")
        combined.update(validated["sha256"].encode("ascii"))
        combined.update(b"\n")
    if data_record.get("combined_sha256") != combined.hexdigest():
        raise ValueError("Checkpoint provenance combined data SHA-256 mismatch")

    split_path = Path(split_json).expanduser().resolve()
    split_record = validate_split_provenance(
        provenance.get("split"),
        expected_path=split_path,
        dataset=dataset,
    )

    training_script = _PROJECT_ROOT / "scripts" / "analysis" / "train_potts_pcd.py"
    _validate_hashed_record(
        provenance.get("script"),
        expected_path=training_script,
        context="script",
    )
    validated = dict(provenance)
    validated["split"] = split_record
    validated["code"] = validate_code_provenance(
        provenance.get("code"),
        expected_dependencies=TRAINING_CODE_DEPENDENCIES,
        context="Checkpoint provenance code",
    )
    return validated


def _normalise_sequence(value: str) -> str:
    return str(value).strip().upper().replace("T", "U")


def _evaluation_data_from_frame(
    frame: pd.DataFrame,
    *,
    D: int,
    final_beta_idx: int,
    round_csv: Path,
    round_records: Sequence[tuple[int, Path]],
    final_round: int,
) -> EvaluationData:
    nuc_map = {"A": 0, "C": 1, "G": 2, "U": 3}
    sequences = frame["sequence"].tolist()
    integer = torch.tensor(
        [[nuc_map[base] for base in sequence] for sequence in sequences], dtype=torch.long
    )
    onehot = F.one_hot(integer, num_classes=4).float().view(len(sequences), D * 4)
    beta_idx = torch.full((len(sequences),), final_beta_idx, dtype=torch.long)
    return EvaluationData(
        onehot=onehot,
        integer=integer,
        beta_idx=beta_idx,
        sequences=sequences,
        read_counts=torch.tensor(frame["read_counts"].to_numpy(), dtype=torch.float64),
        round_csv=round_csv,
        round_files=tuple(path for _, path in round_records),
        final_round=final_round,
        final_beta_idx=final_beta_idx,
    )


def _load_final_round_frame(
    *,
    data_dir: Path | str,
    split_json: Path | str,
    D: int,
    dataset: str,
    final_round: int,
    num_betas: int | None,
) -> tuple[pd.DataFrame, list[tuple[int, Path]], int, Path]:
    data_path = Path(data_dir)
    split_path = Path(split_json)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if "test_seqs" not in split or not isinstance(split["test_seqs"], list):
        raise KeyError(f"Split file is missing list-valued 'test_seqs': {split_path}")
    test_seqs = {_normalise_sequence(seq) for seq in split["test_seqs"]}

    round_records = _discover_round_files(data_path, dataset)
    rounds = [round_number for round_number, _ in round_records]
    if num_betas is not None and len(round_records) != num_betas:
        raise ValueError(
            f"Checkpoint expects {num_betas} beta values, but {len(round_records)} "
            f"round CSV files were found for {dataset}: {rounds}"
        )
    if final_round not in rounds:
        raise FileNotFoundError(
            f"Final round {final_round} is not present for {dataset}; available rounds: {rounds}"
        )
    final_beta_idx = rounds.index(final_round)
    round_csv = round_records[final_beta_idx][1]
    frame = pd.read_csv(round_csv)
    required_columns = {"Aptamer_sequence", "read_counts"}
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"{round_csv} is missing required columns: {sorted(missing_columns)}")

    frame = frame.loc[:, ["Aptamer_sequence", "read_counts"]].copy()
    frame["_final_csv_order"] = np.arange(len(frame), dtype=np.int64)
    frame["sequence"] = frame["Aptamer_sequence"].map(_normalise_sequence)
    frame["read_counts"] = pd.to_numeric(frame["read_counts"], errors="raise")
    frame = frame[frame["sequence"].isin(test_seqs) & (frame["sequence"].str.len() == D)].copy()
    if frame.empty:
        raise ValueError(f"No fixed-length {dataset} test sequences found at round {final_round}")
    read_counts = frame["read_counts"].to_numpy(dtype=np.float64)
    if not np.isfinite(read_counts).all() or (read_counts < 0).any():
        raise ValueError(f"{round_csv} contains non-finite or negative selected read counts")
    duplicated = frame["sequence"].duplicated(keep=False)
    if duplicated.any():
        duplicates = sorted(frame.loc[duplicated, "sequence"].unique().tolist())
        raise ValueError(f"Duplicate normalized sequences in {round_csv}: {duplicates[:5]}")
    invalid = frame.loc[~frame["sequence"].str.fullmatch(r"[ACGU]+"), "sequence"].tolist()
    if invalid:
        raise ValueError(f"Invalid nucleotide(s) in selected sequence(s): {invalid[:5]}")
    return frame, round_records, final_beta_idx, round_csv


def load_evaluation_data(
    *,
    data_dir: Path | str,
    split_json: Path | str,
    D: int,
    dataset: str,
    final_round: int,
    rc_threshold: int,
    num_betas: int | None,
    expected_n: int | None = None,
) -> EvaluationData:
    """Load a deterministic final-round, test-only evaluation set."""

    frame, round_records, final_beta_idx, round_csv = _load_final_round_frame(
        data_dir=data_dir,
        split_json=split_json,
        D=D,
        dataset=dataset,
        final_round=final_round,
        num_betas=num_betas,
    )
    frame = frame[frame["read_counts"] >= rc_threshold].copy()
    frame.sort_values("sequence", inplace=True, kind="stable")

    n_sequences = len(frame)
    if expected_n is not None and n_sequences != expected_n:
        raise ValueError(f"Expected {expected_n} evaluation sequences, found {n_sequences}")
    if n_sequences == 0:
        raise ValueError(
            f"No {dataset} test sequences passed read-count threshold {rc_threshold} "
            f"at round {final_round}"
        )
    return _evaluation_data_from_frame(
        frame,
        D=D,
        final_beta_idx=final_beta_idx,
        round_csv=round_csv,
        round_records=round_records,
        final_round=final_round,
    )


def load_reconstruction_data(
    *,
    data_dir: Path | str,
    split_json: Path | str,
    D: int,
    dataset: str,
    final_round: int,
    num_betas: int | None,
    top_n: int = RECON_TOP_N,
) -> EvaluationData:
    """Load exactly the final-round Top-N canonical test sequences for RE."""

    if top_n <= 0:
        raise ValueError("top_n must be positive")
    frame, round_records, final_beta_idx, round_csv = _load_final_round_frame(
        data_dir=data_dir,
        split_json=split_json,
        D=D,
        dataset=dataset,
        final_round=final_round,
        num_betas=num_betas,
    )
    available = len(frame)
    if available < top_n:
        raise ValueError(
            f"Top-{top_n} reconstruction requires exactly {top_n} test sequences, found {available}"
        )
    frame.sort_values(
        ["read_counts", "_final_csv_order"],
        ascending=[False, True],
        inplace=True,
        kind="stable",
    )
    frame = frame.iloc[:top_n].copy()
    return _evaluation_data_from_frame(
        frame,
        D=D,
        final_beta_idx=final_beta_idx,
        round_csv=round_csv,
        round_records=round_records,
        final_round=final_round,
    )


def load_rc5_test_data(data_dir: str, split_json: str, D: int, last_round: int | None = None):
    """Backward-compatible wrapper for the historical RC>=5 selection API."""

    data_path = Path(data_dir)
    dataset = data_path.parent.parent.name
    round_records = _discover_round_files(data_path, dataset)
    selected_round = max(round_number for round_number, _ in round_records)
    if last_round is not None:
        selected_round = last_round
    selected = load_evaluation_data(
        data_dir=data_path,
        split_json=split_json,
        D=D,
        dataset=dataset,
        final_round=selected_round,
        rc_threshold=RC_THRESHOLD,
        num_betas=None,
    )
    return selected.onehot, selected.integer, selected.beta_idx, len(selected.sequences)


def compute_reconstruction_metrics(
    model: MultiBetaPottsDCA,
    onehot: torch.Tensor,
    beta_idx: torch.Tensor,
    D: int,
    Q: int,
    *,
    n_samples: int = RECON_SAMPLES,
) -> ReconstructionMetrics:
    """Compute categorical Hamming/nt and the legacy one-hot MSE separately."""

    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    model.eval()
    original_integer = onehot.view(onehot.size(0), D, Q).argmax(dim=2)
    hamming_sum = torch.zeros(onehot.size(0), dtype=torch.float64, device=onehot.device)
    mse_sum = torch.zeros(onehot.size(0), dtype=torch.float64, device=onehot.device)

    with torch.no_grad():
        for _ in range(n_samples):
            reconstructed = model.gibbs_step(onehot, beta_idx)
            reconstructed_integer = reconstructed.view(reconstructed.size(0), D, Q).argmax(dim=2)
            hamming_sum += (original_integer != reconstructed_integer).float().mean(dim=1)
            mse_sum += ((onehot - reconstructed) ** 2).mean(dim=1)

    hamming = (hamming_sum / n_samples).cpu()
    legacy_mse = (mse_sum / n_samples).cpu()
    return ReconstructionMetrics(
        hamming_per_nt=hamming,
        legacy_onehot_mse=legacy_mse,
        hamming_per_nt_mean=float(hamming.mean().item()),
        hamming_per_nt_std=float(hamming.std(unbiased=False).item()),
        legacy_onehot_mse_mean=float(legacy_mse.mean().item()),
        legacy_onehot_mse_std=float(legacy_mse.std(unbiased=False).item()),
    )


def compute_recon_mse(
    model: MultiBetaPottsDCA,
    v_oh: torch.Tensor,
    beta_idx: torch.Tensor,
    D: int,
    Q: int,
    n_samples: int = RECON_SAMPLES,
) -> float:
    """Return the historical global one-hot MSE for characterization compatibility."""

    metrics = compute_reconstruction_metrics(model, v_oh, beta_idx, D, Q, n_samples=n_samples)
    return metrics.legacy_onehot_mse_mean


def evaluate_model(
    *,
    model: MultiBetaPottsDCA,
    onehot: torch.Tensor,
    beta_idx: torch.Tensor,
    D: int,
    Q: int,
    device: torch.device,
    eval_seed: int,
    recon_samples: int,
    ais_chains: int,
    ais_intermediates: int,
    ais_gibbs: int,
    ais_alpha: float,
    reconstruction_onehot: torch.Tensor | None = None,
    reconstruction_beta_idx: torch.Tensor | None = None,
) -> ModelEvaluation:
    """Evaluate one checkpoint after independent deterministic RNG resets."""

    onehot_device = onehot.to(device)
    beta_idx_device = beta_idx.to(device)
    recon_onehot_device = (
        reconstruction_onehot.to(device) if reconstruction_onehot is not None else onehot_device
    )
    recon_beta_idx_device = (
        reconstruction_beta_idx.to(device)
        if reconstruction_beta_idx is not None
        else beta_idx_device
    )
    if (reconstruction_onehot is None) != (reconstruction_beta_idx is None):
        raise ValueError(
            "reconstruction_onehot and reconstruction_beta_idx must be provided together"
        )

    set_evaluation_seed(eval_seed)
    reconstruction = compute_reconstruction_metrics(
        model,
        recon_onehot_device,
        recon_beta_idx_device,
        D,
        Q,
        n_samples=recon_samples,
    )

    set_evaluation_seed(eval_seed)
    nll_device, sem_log_z_tensor = compute_potts_dca_ais_nll(
        model,
        onehot_device,
        int(beta_idx_device[0].item()),
        num_chains=ais_chains,
        num_intermediate_steps=ais_intermediates,
        num_gibbs_sweeps=ais_gibbs,
        schedule_exponent=ais_alpha,
        device=device,
        log_fn=lambda message: print(f"  {message}"),
    )
    with torch.no_grad():
        energy_device = model.free_energy(onehot_device, beta_idx_device)

    nll = nll_device.detach().cpu().to(torch.float64)
    energy = energy_device.detach().cpu().to(torch.float64)
    log_z_per_sequence = nll - energy
    log_z = float(log_z_per_sequence.mean().item())
    log_z_drift = float((log_z_per_sequence - log_z).abs().max().item())
    if log_z_drift > 1e-4:
        raise RuntimeError(
            f"Derived logZ is not constant across sequences (max drift={log_z_drift:.3g})"
        )

    # The AIS routine returns float32 ``energy + logZ``.  Recompose in float64
    # from the independently checked energy and shared logZ so the persisted
    # source rows satisfy the probability identity without float32 cancellation
    # noise that can vary slightly with sequence energy.
    nll = energy + log_z
    nll_per_nt = nll / D
    result = ModelEvaluation(
        reconstruction=reconstruction,
        energy=energy,
        log_z=log_z,
        nll=nll,
        nll_per_nt=nll_per_nt,
        nll_per_nt_mean=float(nll_per_nt.mean().item()),
        nll_per_nt_std=float(nll_per_nt.std(unbiased=False).item()),
        sem_log_z=float(sem_log_z_tensor.item()),
    )
    validate_evaluation_numerics(result, D=D)
    return result


def validate_evaluation_numerics(evaluation: ModelEvaluation, *, D: int) -> None:
    """Fail closed on non-finite metrics or broken probability identities."""

    if D <= 0:
        raise ValueError("D must be positive")
    tensors = {
        "energy": evaluation.energy,
        "nll": evaluation.nll,
        "nll_per_nt": evaluation.nll_per_nt,
        "recon_hamming_per_nt": evaluation.reconstruction.hamming_per_nt,
        "recon_onehot_mse": evaluation.reconstruction.legacy_onehot_mse,
    }
    for name, tensor in tensors.items():
        if tensor.ndim != 1 or tensor.numel() == 0:
            raise RuntimeError(f"{name} must be a non-empty vector")
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"{name} contains non-finite values")
    scalars = {
        "log_z": evaluation.log_z,
        "nll_per_nt_mean": evaluation.nll_per_nt_mean,
        "nll_per_nt_std": evaluation.nll_per_nt_std,
        "sem_log_z": evaluation.sem_log_z,
        "recon_hamming_per_nt_mean": evaluation.reconstruction.hamming_per_nt_mean,
        "recon_hamming_per_nt_std": evaluation.reconstruction.hamming_per_nt_std,
        "legacy_onehot_mse_mean": evaluation.reconstruction.legacy_onehot_mse_mean,
        "legacy_onehot_mse_std": evaluation.reconstruction.legacy_onehot_mse_std,
    }
    for name, value in scalars.items():
        if not math.isfinite(float(value)):
            raise RuntimeError(f"{name} is non-finite")
    if evaluation.sem_log_z < 0:
        raise RuntimeError("sem_log_z must be non-negative")
    if not (evaluation.energy.shape == evaluation.nll.shape == evaluation.nll_per_nt.shape):
        raise RuntimeError("NLL, energy, and NLL/nt vectors must have identical shapes")
    expected_nll = evaluation.energy + evaluation.log_z
    if not torch.allclose(evaluation.nll, expected_nll, rtol=1e-6, atol=1e-5):
        raise RuntimeError("NLL != energy + logZ")
    if not torch.allclose(evaluation.nll_per_nt, evaluation.nll / D, rtol=1e-7, atol=1e-8):
        raise RuntimeError("NLL/nt != NLL / sequence length")
    if not math.isclose(
        evaluation.nll_per_nt_mean,
        float(evaluation.nll_per_nt.mean().item()),
        rel_tol=1e-7,
        abs_tol=1e-8,
    ):
        raise RuntimeError("NLL/nt mean does not match per-sequence values")
    expected_nll_std = float(evaluation.nll_per_nt.std(unbiased=False).item())
    if not math.isclose(
        evaluation.nll_per_nt_std,
        expected_nll_std,
        rel_tol=1e-7,
        abs_tol=1e-8,
    ):
        raise RuntimeError("NLL/nt SD does not match per-sequence values")

    reconstruction = evaluation.reconstruction
    if reconstruction.hamming_per_nt.shape != reconstruction.legacy_onehot_mse.shape:
        raise RuntimeError("Reconstruction vectors must have identical shapes")
    if bool(((reconstruction.hamming_per_nt < 0) | (reconstruction.hamming_per_nt > 1)).any()):
        raise RuntimeError("Reconstruction Hamming/nt must lie in [0, 1]")
    if not torch.allclose(
        reconstruction.legacy_onehot_mse,
        reconstruction.hamming_per_nt / 2.0,
        rtol=1e-6,
        atol=1e-7,
    ):
        raise RuntimeError("Q=4 one-hot MSE must equal Hamming/nt divided by two")
    expected_recon_mean = float(reconstruction.hamming_per_nt.mean().item())
    if not math.isclose(
        reconstruction.hamming_per_nt_mean,
        expected_recon_mean,
        rel_tol=1e-7,
        abs_tol=1e-8,
    ):
        raise RuntimeError("Reconstruction mean does not match per-sequence values")
    expected_hamming_std = float(reconstruction.hamming_per_nt.std(unbiased=False).item())
    expected_mse_mean = float(reconstruction.legacy_onehot_mse.mean().item())
    expected_mse_std = float(reconstruction.legacy_onehot_mse.std(unbiased=False).item())
    checks = (
        (
            "Reconstruction Hamming/nt SD",
            reconstruction.hamming_per_nt_std,
            expected_hamming_std,
        ),
        (
            "Reconstruction one-hot MSE mean",
            reconstruction.legacy_onehot_mse_mean,
            expected_mse_mean,
        ),
        ("Reconstruction one-hot MSE SD", reconstruction.legacy_onehot_mse_std, expected_mse_std),
    )
    for label, observed, expected in checks:
        if not math.isclose(observed, expected, rel_tol=1e-7, abs_tol=1e-8):
            raise RuntimeError(f"{label} does not match per-sequence values")


def write_nll_per_sequence_csv(
    path: Path | str,
    *,
    target: str,
    dataset: str,
    training_seed: int,
    data: EvaluationData,
    evaluation: ModelEvaluation,
) -> str:
    """Write RC-threshold NLL source data and return its SHA-256 digest."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "target": target,
            "dataset": dataset,
            "training_seed": training_seed,
            "sequence": data.sequences,
            "read_count": data.read_counts.numpy(),
            "energy": evaluation.energy.numpy(),
            "log_z": np.full(len(data.sequences), evaluation.log_z),
            "nll": evaluation.nll.numpy(),
            "nll_per_nt": evaluation.nll_per_nt.numpy(),
        }
    )
    frame.to_csv(output, index=False)
    return sha256_file(output)


def write_reconstruction_per_sequence_csv(
    path: Path | str,
    *,
    target: str,
    dataset: str,
    training_seed: int,
    data: EvaluationData,
    reconstruction: ReconstructionMetrics,
) -> str:
    """Write Top-N reconstruction source data and return its SHA-256 digest."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "target": target,
            "dataset": dataset,
            "training_seed": training_seed,
            "reconstruction_rank": np.arange(1, len(data.sequences) + 1),
            "sequence": data.sequences,
            "read_count": data.read_counts.numpy(),
            "recon_hamming_per_nt": reconstruction.hamming_per_nt.numpy(),
            "recon_onehot_mse": reconstruction.legacy_onehot_mse.numpy(),
        }
    )
    frame.to_csv(output, index=False)
    return sha256_file(output)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=tuple(TARGET_TO_DATASET))
    parser.add_argument("--dataset", required=True, choices=tuple(DEFAULT_FINAL_ROUND))
    parser.add_argument("--training-seed", required=True, type=int)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split-json", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--nll-per-sequence-output")
    parser.add_argument("--reconstruction-per-sequence-output")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--final-round", type=int)
    parser.add_argument("--rc-threshold", type=int, default=RC_THRESHOLD)
    parser.add_argument("--expected-n", required=True, type=int)
    parser.add_argument("--eval-seed", type=int, default=EVAL_SEED)
    parser.add_argument("--recon-samples", type=int, default=RECON_SAMPLES)
    parser.add_argument("--ais-chains", type=int, default=AIS_CHAINS)
    parser.add_argument("--ais-intermediates", type=int, default=AIS_INTERMEDIATES)
    parser.add_argument("--ais-gibbs", type=int, default=AIS_GIBBS)
    parser.add_argument("--ais-alpha", type=float, default=AIS_ALPHA)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    expected_dataset = TARGET_TO_DATASET[args.target]
    if args.dataset != expected_dataset:
        raise ValueError(
            f"Target {args.target!r} requires dataset {expected_dataset}, got {args.dataset}"
        )
    if args.training_seed < 0:
        raise ValueError("--training-seed must be non-negative")
    for name in ("recon_samples", "ais_chains", "ais_intermediates", "ais_gibbs"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.ais_alpha <= 0:
        raise ValueError("--ais-alpha must be positive")
    if args.rc_threshold < 0:
        raise ValueError("--rc-threshold must be non-negative")
    if args.expected_n <= 0:
        raise ValueError("--expected-n must be positive")
    canonical_n = CANONICAL_NLL_N[args.dataset]
    if args.expected_n != canonical_n:
        raise ValueError(
            f"--expected-n={args.expected_n} does not match canonical {args.dataset} n={canonical_n}"
        )
    canonical_final_round = DEFAULT_FINAL_ROUND[args.dataset]
    if args.final_round is not None and args.final_round != canonical_final_round:
        raise ValueError(
            f"--final-round={args.final_round} does not match canonical "
            f"{args.dataset} final round {canonical_final_round}"
        )
    if args.rc_threshold != RC_THRESHOLD:
        raise ValueError(f"--rc-threshold must be {RC_THRESHOLD} for the paper evaluation")
    if args.eval_seed < 0:
        raise ValueError("--eval-seed must be non-negative")


def validate_model_contract(
    checkpoint: Mapping[str, Any], *, dataset: str
) -> tuple[PottsDCASpec, Mapping[str, Any]]:
    """Validate target dimensions, JG inclusion, and finite checkpoint tensors."""

    spec_dict = checkpoint.get("spec")
    if not isinstance(spec_dict, Mapping):
        raise ValueError("Checkpoint is missing its model spec")
    expected_spec = {
        "D": CANONICAL_SEQUENCE_LENGTH[dataset],
        "Q": 4,
        "num_betas": len(CANONICAL_ROUNDS[dataset]),
        "include_g_fields": True,
        "include_g_couplings": True,
    }
    for key, expected in expected_spec.items():
        if spec_dict.get(key) != expected:
            raise ValueError(f"Checkpoint spec.{key}={spec_dict.get(key)!r}; expected {expected!r}")
    spec = PottsDCASpec(**dict(spec_dict))
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint is missing model_state_dict")
    if "J_G" not in state:
        raise ValueError("Checkpoint model_state_dict is missing required J_G couplings")
    for key, value in state.items():
        if torch.is_tensor(value) and not torch.isfinite(value).all():
            raise ValueError(f"Checkpoint model tensor {key!r} contains non-finite values")
    return spec, state


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    _validate_args(args)
    device = resolve_device(args.device)
    evaluation_script = Path(__file__).resolve()
    evaluation_script_sha = sha256_file(evaluation_script)
    evaluation_code = build_code_provenance(EVALUATION_CODE_DEPENDENCIES)
    environment = evaluation_environment(device)

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    checkpoint_sha = sha256_file(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint root must be a mapping")
    data_path = Path(args.data_dir).expanduser().resolve()
    split_path = Path(args.split_json).expanduser().resolve()
    round_records = _discover_round_files(data_path, args.dataset)
    validate_round_contract(round_records, dataset=args.dataset)
    checkpoint_config = validate_training_contract(
        checkpoint,
        dataset=args.dataset,
        training_seed=args.training_seed,
        data_dir=data_path,
        split_json=split_path,
    )
    checkpoint_provenance = validate_checkpoint_provenance(
        checkpoint,
        dataset=args.dataset,
        data_dir=data_path,
        split_json=split_path,
    )
    spec, state = validate_model_contract(checkpoint, dataset=args.dataset)

    model = MultiBetaPottsDCA(spec).to(device)
    model.load_state_dict(state)
    model.eval()
    beta_schedule = model.betas(device=device).detach()
    validate_beta_schedule(beta_schedule)
    print(
        f"Model loaded: target={args.target}, dataset={args.dataset}, "
        f"D={spec.D}, Q={spec.Q}, betas={spec.num_betas}, device={device}"
    )

    final_round = (
        args.final_round if args.final_round is not None else DEFAULT_FINAL_ROUND[args.dataset]
    )
    nll_selected = load_evaluation_data(
        data_dir=data_path,
        split_json=split_path,
        D=spec.D,
        dataset=args.dataset,
        final_round=final_round,
        rc_threshold=args.rc_threshold,
        num_betas=spec.num_betas,
        expected_n=args.expected_n,
    )
    reconstruction_selected = load_reconstruction_data(
        data_dir=data_path,
        split_json=split_path,
        D=spec.D,
        dataset=args.dataset,
        final_round=final_round,
        num_betas=spec.num_betas,
        top_n=RECON_TOP_N,
    )
    print(
        f"Selected NLL n={len(nll_selected.sequences)} at RC>={args.rc_threshold}; "
        f"reconstruction Top-{len(reconstruction_selected.sequences)} from "
        f"{nll_selected.round_csv.name}"
    )

    t0 = time.time()
    evaluation = evaluate_model(
        model=model,
        onehot=nll_selected.onehot,
        beta_idx=nll_selected.beta_idx,
        D=spec.D,
        Q=spec.Q,
        device=device,
        eval_seed=args.eval_seed,
        recon_samples=args.recon_samples,
        ais_chains=args.ais_chains,
        ais_intermediates=args.ais_intermediates,
        ais_gibbs=args.ais_gibbs,
        ais_alpha=args.ais_alpha,
        reconstruction_onehot=reconstruction_selected.onehot,
        reconstruction_beta_idx=reconstruction_selected.beta_idx,
    )
    validate_evaluation_numerics(evaluation, D=spec.D)
    if evaluation.nll.numel() != len(nll_selected.sequences):
        raise RuntimeError(
            f"NLL output has {evaluation.nll.numel()} rows; expected {len(nll_selected.sequences)}"
        )
    if evaluation.reconstruction.hamming_per_nt.numel() != len(reconstruction_selected.sequences):
        raise RuntimeError("Reconstruction output row count does not match the Top-200 selection")
    elapsed = time.time() - t0

    output_path = Path(args.output).expanduser().resolve()
    nll_per_sequence_path = (
        Path(args.nll_per_sequence_output).expanduser().resolve()
        if args.nll_per_sequence_output
        else output_path.with_name("nll_per_sequence.csv")
    )
    reconstruction_per_sequence_path = (
        Path(args.reconstruction_per_sequence_output).expanduser().resolve()
        if args.reconstruction_per_sequence_output
        else output_path.with_name("reconstruction_per_sequence.csv")
    )
    output_paths = {
        output_path,
        nll_per_sequence_path,
        reconstruction_per_sequence_path,
    }
    if len(output_paths) != 3:
        raise ValueError("Result, NLL source, and reconstruction source paths must be distinct")
    nll_per_sequence_sha = write_nll_per_sequence_csv(
        nll_per_sequence_path,
        target=args.target,
        dataset=args.dataset,
        training_seed=args.training_seed,
        data=nll_selected,
        evaluation=evaluation,
    )
    reconstruction_per_sequence_sha = write_reconstruction_per_sequence_csv(
        reconstruction_per_sequence_path,
        target=args.target,
        dataset=args.dataset,
        training_seed=args.training_seed,
        data=reconstruction_selected,
        reconstruction=evaluation.reconstruction,
    )

    count_file_provenance = [
        {"path": str(path.resolve()), "sha256": sha256_file(path)}
        for path in nll_selected.round_files
    ]
    assert_code_provenance_unchanged(
        evaluation_code,
        expected_dependencies=EVALUATION_CODE_DEPENDENCIES,
    )
    result = {
        "schema_version": SCHEMA_VERSION,
        "target": args.target,
        "dataset": args.dataset,
        "training_seed": args.training_seed,
        "eval_seed": args.eval_seed,
        "evaluation_seed": {
            "reconstruction": args.eval_seed,
            "ais": args.eval_seed,
        },
        "n_sequences": len(nll_selected.sequences),
        "expected_n_sequences": args.expected_n,
        "reconstruction_n_sequences": len(reconstruction_selected.sequences),
        "rc_threshold": args.rc_threshold,
        "final_round": nll_selected.final_round,
        "final_beta_idx": nll_selected.final_beta_idx,
        "round_numbers": list(CANONICAL_ROUNDS[args.dataset]),
        "recon_hamming_per_nt_mean": evaluation.reconstruction.hamming_per_nt_mean,
        "recon_hamming_per_nt_std": evaluation.reconstruction.hamming_per_nt_std,
        "legacy_recon_onehot_mse_mean": evaluation.reconstruction.legacy_onehot_mse_mean,
        "legacy_recon_onehot_mse_std": evaluation.reconstruction.legacy_onehot_mse_std,
        "nll_per_nt_mean": evaluation.nll_per_nt_mean,
        "nll_per_nt_std": evaluation.nll_per_nt_std,
        "logZ": evaluation.log_z,
        "sem_logZ": evaluation.sem_log_z,
        "sem_nll_per_nt": evaluation.sem_log_z / spec.D,
        "recon_samples": args.recon_samples,
        "ais_chains": args.ais_chains,
        "ais_intermediates": args.ais_intermediates,
        "ais_gibbs": args.ais_gibbs,
        "ais_alpha": args.ais_alpha,
        "checkpoint": str(checkpoint_path),
        "nll_per_sequence_csv": str(nll_per_sequence_path),
        "reconstruction_per_sequence_csv": str(reconstruction_per_sequence_path),
        "reconstruction": {
            "selection": "final_round_top_n_test_by_read_count",
            "n_sequences": len(reconstruction_selected.sequences),
            "top_n": RECON_TOP_N,
            "sort": "read_count_desc_final_csv_order",
            "metric": "categorical Hamming distance per nucleotide",
            "hamming_per_nt_mean": evaluation.reconstruction.hamming_per_nt_mean,
            "hamming_per_nt_std": evaluation.reconstruction.hamming_per_nt_std,
            "legacy_metric": "one-hot mean squared error",
            "legacy_onehot_mse_mean": evaluation.reconstruction.legacy_onehot_mse_mean,
            "legacy_onehot_mse_std": evaluation.reconstruction.legacy_onehot_mse_std,
            "n_samples": args.recon_samples,
        },
        "nll": {
            "selection": "final_round_test_rc_threshold",
            "n_sequences": len(nll_selected.sequences),
            "rc_threshold": args.rc_threshold,
            "per_nt_mean": evaluation.nll_per_nt_mean,
            "per_nt_std": evaluation.nll_per_nt_std,
            "log_z": evaluation.log_z,
            "sem_log_z": evaluation.sem_log_z,
            "sem_nll_per_nt": evaluation.sem_log_z / spec.D,
            "averaging": "unweighted mean over selected test sequences",
        },
        "ais": {
            "chains": args.ais_chains,
            "intermediates": args.ais_intermediates,
            "gibbs_sweeps": args.ais_gibbs,
            "alpha": args.ais_alpha,
            "eval_seed": args.eval_seed,
        },
        "model": {
            "spec": asdict(spec),
            "checkpoint_config": _json_safe(checkpoint_config),
            "beta_schedule": beta_schedule.cpu().tolist(),
        },
        "provenance": {
            "checkpoint": {
                "path": str(checkpoint_path),
                "sha256": checkpoint_sha,
            },
            "data_dir": str(data_path),
            "count_files": count_file_provenance,
            "final_round_csv": {
                "path": str(nll_selected.round_csv.resolve()),
                "sha256": sha256_file(nll_selected.round_csv),
            },
            "split": {
                "path": str(split_path),
                "sha256": sha256_file(split_path),
            },
            "training_script": {
                "path": str((_PROJECT_ROOT / "scripts/analysis/train_potts_pcd.py").resolve()),
                "sha256": sha256_file(_PROJECT_ROOT / "scripts/analysis/train_potts_pcd.py"),
            },
            "evaluation_script": {
                "path": str(evaluation_script),
                "sha256": evaluation_script_sha,
            },
            "training_code": checkpoint_provenance["code"],
            "evaluation_code": evaluation_code,
            "environment": environment,
            "nll_per_sequence_csv": {
                "path": str(nll_per_sequence_path),
                "sha256": nll_per_sequence_sha,
                "size": nll_per_sequence_path.stat().st_size,
            },
            "reconstruction_per_sequence_csv": {
                "path": str(reconstruction_per_sequence_path),
                "sha256": reconstruction_per_sequence_sha,
                "size": reconstruction_per_sequence_path.stat().st_size,
            },
        },
        "elapsed_seconds": elapsed,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"Reconstruction Hamming/nt={evaluation.reconstruction.hamming_per_nt_mean:.6f}; "
        f"legacy one-hot MSE={evaluation.reconstruction.legacy_onehot_mse_mean:.6f}"
    )
    print(
        f"NLL/nt={evaluation.nll_per_nt_mean:.6f} +/- "
        f"{evaluation.nll_per_nt_std:.6f}; SEM(logZ)={evaluation.sem_log_z:.6f}"
    )
    print(f"Results written to {output_path}")
    print(f"NLL source data written to {nll_per_sequence_path}")
    print(f"Reconstruction source data written to {reconstruction_per_sequence_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
