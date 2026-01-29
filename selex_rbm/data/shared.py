"""Shared data utilities for split management and Top-N extraction."""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    List,
    Tuple,
    Mapping,
    MutableMapping,
    NamedTuple,
    Sequence,
)

import torch

from selex_rbm.data import (
    SplitMetadata,
    SplitManager,
    build_data_counts_map_gpu,
    prepare_train_test_split,
)

if TYPE_CHECKING:
    from selex_rbm.data import RnaSeqBetaDataset


@dataclass(slots=True)
class ValidationReport:
    """Summary of split metadata validation results."""

    passed: bool
    warnings: List[str]
    summary: MutableMapping[str, Any]
    checked_at: dt.datetime | None = None

    def __post_init__(self) -> None:
        if self.checked_at is None:
            self.checked_at = dt.datetime.now(tz=dt.timezone.utc)
        elif self.checked_at.tzinfo is None:
            self.checked_at = self.checked_at.replace(tzinfo=dt.timezone.utc)


@dataclass(slots=True)
class SplitLoadResult:
    """Container bundling split indices, metadata, and validation report."""

    train_indices: List[int]
    test_indices: List[int]
    metadata: SplitMetadata
    report: ValidationReport


class TopNEntry(NamedTuple):
    """Single row in a Top-N ranking output."""

    sequence: str
    weight: float
    source: str
    rank: int
    metadata: Mapping[str, Any]


@dataclass(slots=True)
class CountsTensorBundle:
    """Tensor payload returned by shared weighting helpers."""

    counts: torch.Tensor
    index_map: Dict[int, int]
    metadata: MutableMapping[str, Any]


class SharedDataUtilityError(RuntimeError):
    """Base exception for shared data utility issues."""


class SharedSplitError(SharedDataUtilityError):
    """Raised when split loading or preparation fails."""


class CountsTensorError(SharedDataUtilityError):
    """Raised when constructing the counts tensor fails."""


def metadata_to_payload(metadata: SplitMetadata) -> Dict[str, Any]:
    """Convert SplitMetadata into its JSON-serialisable dict form."""

    return {
        "seed": metadata.seed,
        "created_at": metadata.created_at,
        "dataset_dir": metadata.dataset_dir,
        "dataset_files": list(metadata.dataset_files),
        "num_train": metadata.num_train,
        "num_test": metadata.num_test,
        "split_fraction": metadata.split_fraction,
        "version": metadata.version,
    }


def metadata_from_payload(payload: Mapping[str, Any]) -> SplitMetadata:
    """Reconstruct SplitMetadata from a dictionary payload."""

    return SplitMetadata(
        seed=int(payload.get("seed", 0)),
        created_at=str(payload.get("created_at", "")),
        dataset_dir=str(payload.get("dataset_dir", "")),
        dataset_files=list(payload.get("dataset_files", [])),
        num_train=int(payload.get("num_train", 0)),
        num_test=int(payload.get("num_test", 0)),
        split_fraction=float(payload.get("split_fraction", 0.0)),
        version=int(payload.get("version", 1)),
    )


def _sorted_sequences(items: Iterable[str]) -> List[str]:
    return sorted(items)


def build_split_payload(
    train_sequences: Iterable[str],
    test_sequences: Iterable[str],
    metadata: SplitMetadata,
) -> Dict[str, Any]:
    """Assemble the JSON payload to persist split information."""

    return {
        "train_seqs": _sorted_sequences(train_sequences),
        "test_seqs": _sorted_sequences(test_sequences),
        "metadata": metadata_to_payload(metadata),
    }


def write_split_payload(path: Path, payload: Mapping[str, Any]) -> None:
    """Persist a split payload to disk using UTF-8 JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)


def _coerce_logger(logger: logging.Logger | None) -> logging.Logger:
    return logger or logging.getLogger(__name__)


def validate_split_metadata(
    dataset: "RnaSeqBetaDataset",
    metadata: SplitMetadata | None,
    *,
    train_sequences: Iterable[str],
    test_sequences: Iterable[str],
    logger: logging.Logger | None = None,
) -> ValidationReport:
    """Validate metadata payload against the dataset and sequence assignment."""

    log = _coerce_logger(logger)
    train_list = list(train_sequences)
    test_list = list(test_sequences)
    warnings: List[str] = []
    summary: MutableMapping[str, Any] = {
        "dataset_dir": str(Path(dataset.data_dir).resolve()),
        "metadata_dataset_dir": metadata.dataset_dir if metadata else None,
        "train_seq_count": len(train_list),
        "test_seq_count": len(test_list),
        "metadata_num_train": metadata.num_train if metadata else None,
        "metadata_num_test": metadata.num_test if metadata else None,
    }

    if metadata is None:
        warnings.append("split metadata missing; constructed fallback values")
        log.warning("[shared] Split metadata missing from payload; using fallback values")
        metadata = SplitMetadata(
            seed=0,
            created_at="",
            dataset_dir=summary["dataset_dir"],
            dataset_files=[Path(p).name for p in dataset.get_source_files()],
            num_train=len(train_list),
            num_test=len(test_list),
            split_fraction=0.0,
        )
        summary["metadata_dataset_dir"] = metadata.dataset_dir
        summary["metadata_num_train"] = metadata.num_train
        summary["metadata_num_test"] = metadata.num_test

    dataset_files = sorted(Path(p).name for p in dataset.get_source_files())
    metadata_files = sorted(Path(p).name for p in metadata.dataset_files)
    if dataset_files != metadata_files:
        warnings.append(
            "dataset_files mismatch between metadata and dataset: "
            f"expected {dataset_files}, got {metadata_files}"
        )
        log.warning(
            "[shared] dataset_files mismatch: expected %s, got %s", dataset_files, metadata_files
        )

    if metadata.dataset_dir and Path(metadata.dataset_dir).name != Path(dataset.data_dir).name:
        warnings.append(
            "dataset_dir mismatch between metadata and dataset: "
            f"metadata={metadata.dataset_dir}, dataset={dataset.data_dir}"
        )
        log.warning(
            "[shared] dataset_dir mismatch: metadata=%s dataset=%s",
            metadata.dataset_dir,
            dataset.data_dir,
        )

    if metadata.num_train != len(train_list):
        warnings.append(
            f"metadata.num_train ({metadata.num_train}) != train sequences ({len(train_list)})"
        )
        log.warning(
            "[shared] metadata.num_train=%s differs from train sequences=%s",
            metadata.num_train,
            len(train_list),
        )

    if metadata.num_test != len(test_list):
        warnings.append(
            f"metadata.num_test ({metadata.num_test}) != test sequences ({len(test_list)})"
        )
        log.warning(
            "[shared] metadata.num_test=%s differs from test sequences=%s",
            metadata.num_test,
            len(test_list),
        )

    summary["warnings"] = len(warnings)
    return ValidationReport(passed=not warnings, warnings=warnings, summary=summary)


def load_or_prepare_split(
    dataset: "RnaSeqBetaDataset",
    split_path: Path | str,
    *,
    test_fraction: float,
    random_seed: int,
    logger: logging.Logger | None = None,
) -> SplitLoadResult:
    """Load or create a split file and return dataset indices with validation info."""

    log = _coerce_logger(logger)
    path = Path(split_path)
    if not 0.0 <= test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 (inclusive) and 1 (exclusive)")
    manager = SplitManager(path)

    additional_warnings: List[str] = []

    if manager.exists():
        log.info("[shared] Loading existing split from %s", path)
        try:
            train_seqs, test_seqs, metadata = manager.load()
        except Exception as exc:  # pragma: no cover - defensive
            raise SharedSplitError(f"failed to load split file {path}") from exc
    else:
        log.info("[shared] Creating new split at %s", path)
        try:
            train_seqs, test_seqs, metadata = prepare_train_test_split(
                dataset,
                str(path),
                test_fraction=test_fraction,
                random_seed=random_seed,
            )
        except Exception as exc:  # pragma: no cover - defensive
            raise SharedSplitError(f"failed to prepare split at {path}") from exc

    if metadata is None:
        msg = "split metadata missing in payload; synthesised fallback metadata"
        log.warning("[shared] %s", msg)
        additional_warnings.append(msg)
        # Ensure metadata always present for downstream consumers.
        metadata = SplitMetadata(
            seed=random_seed,
            created_at=dt.datetime.now(tz=dt.timezone.utc).isoformat(),
            dataset_dir=str(Path(dataset.data_dir).resolve()),
            dataset_files=[Path(p).name for p in dataset.get_source_files()],
            num_train=len(train_seqs),
            num_test=len(test_seqs),
            split_fraction=test_fraction,
        )

    # Build mapping from sequence string to dataset indices
    sequence_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx in range(len(dataset)):
        _, _, _, seq_id = dataset.get_full_record(idx)
        seq = dataset.id_to_sequence(seq_id)
        sequence_to_indices[seq].append(idx)

    def _collect_indices(sequence_set: Iterable[str]) -> List[int]:
        indices: List[int] = []
        missing: List[str] = []
        for seq in sequence_set:
            seq_indices = sequence_to_indices.get(seq)
            if seq_indices:
                indices.extend(seq_indices)
            else:
                missing.append(seq)
        if missing:
            log.warning(
                "[shared] %d sequences listed in split file not present in dataset", len(missing)
            )
        return sorted(indices)

    train_indices = _collect_indices(train_seqs)
    test_indices = _collect_indices(test_seqs)

    unknown_sequences = {
        seq for seq in sequence_to_indices.keys() if seq not in train_seqs and seq not in test_seqs
    }
    if unknown_sequences:
        msg = (
            "split file missing %d dataset sequences; they will be treated as train by default"
            % len(unknown_sequences)
        )
        additional_warnings.append(msg)
        log.warning("[shared] %s", msg)
        # Default behaviour: assign remaining sequences to training indices
        for seq in unknown_sequences:
            train_indices.extend(sequence_to_indices[seq])
        train_indices.sort()

    report = validate_split_metadata(
        dataset,
        metadata,
        train_sequences=train_seqs,
        test_sequences=test_seqs,
        logger=log,
    )
    if additional_warnings:
        report.warnings.extend(additional_warnings)
        report.passed = False

    return SplitLoadResult(
        train_indices=train_indices,
        test_indices=test_indices,
        metadata=metadata,
        report=report,
    )


def _to_sequence(onehot: torch.Tensor, dataset: "RnaSeqBetaDataset") -> str:
    from selex_rbm.models import onehot_to_rna_seq

    if onehot.dim() == 1:
        D_len = dataset.get_mode_length()
        Q_alpha = onehot.numel() // (D_len or 1)
        onehot = onehot.view(D_len, Q_alpha)
    return onehot_to_rna_seq(onehot)


def top_n_sequences(
    dataset: "RnaSeqBetaDataset",
    data_indices: Sequence[int],
    *,
    n_top: int,
    source: str,
    weights: str = "read_count",
    tie_break: str = "stable",
) -> List[TopNEntry]:
    """Return Top-N sequences sorted by weight with stable ordering for ties."""

    if n_top <= 0:
        return []

    candidates: List[Tuple[int, float, str, int]] = []
    for order, idx in enumerate(data_indices):
        onehot, _, rc, _ = dataset.get_full_record(idx)
        weight = float(rc)
        if weights != "read_count":
            raise ValueError(f"Unsupported weight source: {weights}")
        seq_str = _to_sequence(onehot, dataset)
        candidates.append((idx, weight, seq_str, order))

    if tie_break == "stable":
        candidates.sort(key=lambda item: (-item[1], item[3]))
    elif tie_break == "alphabetical":
        candidates.sort(key=lambda item: (-item[1], item[2]))
    else:
        raise ValueError(f"Unsupported tie_break strategy: {tie_break}")

    result: List[TopNEntry] = []
    for rank, (idx, weight, seq, _) in enumerate(candidates[:n_top], start=1):
        result.append(
            TopNEntry(
                sequence=seq,
                weight=weight,
                source=source,
                rank=rank,
                metadata={"dataset_index": idx, "read_count": weight},
            )
        )
    return result


def counts_tensor(
    dataset: "RnaSeqBetaDataset",
    indices: Sequence[int],
    *,
    device: torch.device,
    logger: logging.Logger | None = None,
) -> CountsTensorBundle:
    """Build the round × sequence count tensor for the provided indices."""

    try:
        counts = build_data_counts_map_gpu(
            dataset=dataset,
            round_list=dataset.get_rounds_sorted(),
            indices=list(indices),
            device=device,
        )
    except Exception as exc:  # pragma: no cover - defensive
        raise CountsTensorError("failed to build counts tensor") from exc
    index_map = {idx: position for position, idx in enumerate(indices)}
    metadata: MutableMapping[str, Any] = {
        "device": str(device),
        "num_indices": len(indices),
        "rounds": list(dataset.get_rounds_sorted()),
    }
    log = _coerce_logger(logger)
    log.debug(
        "[shared] counts_tensor constructed: device=%s, indices=%d",
        metadata["device"],
        len(indices),
    )
    return CountsTensorBundle(counts=counts, index_map=index_map, metadata=metadata)


def sequence_weight_vector(
    dataset: "RnaSeqBetaDataset",
    indices: Sequence[int],
    *,
    log_space: bool,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return read-count weights for the given dataset indices."""

    weights: List[float] = []
    for idx in indices:
        _, _, rc, _ = dataset.get_full_record(idx)
        value = float(rc)
        if log_space:
            if not math.isfinite(value):
                weights.append(0.0)
            else:
                weights.append(math.pow(10.0, value))
        else:
            weights.append(max(value, 0.0))
    target_device = device or torch.device("cpu")
    return torch.tensor(weights, dtype=dtype, device=target_device)
