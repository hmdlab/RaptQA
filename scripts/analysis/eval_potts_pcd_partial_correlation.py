#!/usr/bin/env python3
"""Evaluate Potts-DCA fitness energy against round-to-round enrichment.

The reported fitness energy contains only the adaptive ``E`` fields and
couplings.  Background ``G`` terms are intentionally excluded, matching the
definition of :math:`E(s)` used in the manuscript.  Enrichment is computed on
fixed-length, valid sequences reconstructed from the canonical public raw
FASTQ artifacts, after requiring the canonical test split and the read-count
threshold in both rounds.  Processed count tables remain available only to
diagnostic library callers and cannot substitute for raw paper mode.
"""

from __future__ import annotations

import argparse
import bz2
from collections import Counter
import gzip
import hashlib
import json
import math
import platform
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence, TextIO

import numpy as np
import pandas as pd
import scipy
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, t as student_t

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.baselines.potts_dca import MultiBetaPottsDCA, PottsDCASpec
from scripts.analysis import eval_potts_pcd as paper_eval

SEQUENCE_COLUMN = "Aptamer_sequence"
COUNT_COLUMN = "read_counts"
_ROUND_RE = re.compile(r"-(\d+)R(?:_|\.|-)", re.IGNORECASE)
PAPER_TRAINING_SEEDS = (
    123,
    456,
    789,
    1337,
    4242,
    9001,
    10007,
    16180339,
    27182818,
    31415926,
)
CANONICAL_DATASET = "RAPT3"
CANONICAL_STUDY_ACCESSION = "DRA009384"
CANONICAL_PREVIOUS_ROUND = 5
CANONICAL_FINAL_ROUND = 6
CANONICAL_SEQUENCE_LENGTH = 40
CANONICAL_RC_THRESHOLD = 5
CANONICAL_EXPECTED_N = 61
# Operational model-input extraction anchor.  It is searched as an exact
# substring and is not required to start at the first base of the read.
CANONICAL_FORWARD_PRIMER = "AATACGACTCACTATAGGGAGAACTTCGACCAGAAG"
CANONICAL_REVERSE_PRIMER = "TATGTGCGCATACATGGATCCTC"
CANONICAL_SPLIT_SHA256 = "850865aff805ea8e925bc1109877231e9a322e32d3002108562f3bff90850785"
CANONICAL_RAW_RUN_ACCESSION = {
    CANONICAL_PREVIOUS_ROUND: "DRR201872",
    CANONICAL_FINAL_ROUND: "DRR201873",
}
# SHA-256 of the public compressed FASTQ bytes as stored, not of a
# decompressed/reformatted FASTQ stream.  This binds each biological round to
# one exact public artifact even when filenames are renamed locally.
CANONICAL_RAW_FASTQ_SHA256 = {
    CANONICAL_PREVIOUS_ROUND: "ac43efcf2ce1764fd2b7616e4a1301697927ebaeded9dcd93bd72d760a86b84c",
    CANONICAL_FINAL_ROUND: "ea2f56e3b9cfbf9d135b62b442fe950f31bc23fb7df41c993280239cd81f69c3",
}
_ANALYSIS_DEPENDENCIES = (
    Path(__file__).resolve(),
    _PROJECT_ROOT / "scripts/analysis/eval_potts_pcd.py",
    _PROJECT_ROOT / "scripts/analysis/train_potts_pcd.py",
    _PROJECT_ROOT / "selex_rbm/baselines/potts_dca.py",
    _PROJECT_ROOT / "selex_rbm/models.py",
)


@dataclass(frozen=True)
class PartialPearsonResult:
    r: float
    p_value: float
    n: int
    degrees_of_freedom: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_sequence(value: Any) -> str:
    return str(value).strip().upper().replace("T", "U")


def _file_record(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _validate_canonical_raw_inputs(
    *,
    previous_fastq: Path,
    final_fastq: Path,
    split_json: Path,
    forward_primer: str,
    reverse_primer: str,
) -> dict[str, Any]:
    """Bind paper round labels to exact public compressed FASTQ artifacts."""

    observed_primers = {
        "forward": _normalise_sequence(forward_primer),
        "reverse": _normalise_sequence(reverse_primer),
    }
    expected_primers = {
        "forward": _normalise_sequence(CANONICAL_FORWARD_PRIMER),
        "reverse": _normalise_sequence(CANONICAL_REVERSE_PRIMER),
    }
    if observed_primers != expected_primers:
        raise ValueError(
            "Non-canonical RAPT3 primers: "
            + json.dumps(
                {"observed": observed_primers, "expected": expected_primers},
                sort_keys=True,
            )
        )

    split_record = _file_record(split_json)
    if split_record["sha256"] != CANONICAL_SPLIT_SHA256:
        raise ValueError(
            "RAPT3 split SHA-256 is not canonical: "
            f"{split_record['sha256']} (expected {CANONICAL_SPLIT_SHA256})"
        )

    raw_fastq: dict[str, dict[str, Any]] = {}
    for role, round_number, path in (
        ("previous", CANONICAL_PREVIOUS_ROUND, previous_fastq),
        ("final", CANONICAL_FINAL_ROUND, final_fastq),
    ):
        record = _file_record(path)
        expected_sha = CANONICAL_RAW_FASTQ_SHA256[round_number]
        if record["sha256"] != expected_sha:
            raise ValueError(
                f"Canonical round {round_number} raw FASTQ SHA-256 mismatch: "
                f"{record['sha256']} (expected {expected_sha})"
            )
        raw_fastq[role] = {
            **record,
            "round": round_number,
            "run_accession": CANONICAL_RAW_RUN_ACCESSION[round_number],
            "hash_scope": "compressed raw file bytes as stored",
        }

    return {
        "dataset": CANONICAL_DATASET,
        "study_accession": CANONICAL_STUDY_ACCESSION,
        "raw_fastq": raw_fastq,
        "split": split_record,
        "primers": expected_primers,
    }


def _environment_metadata() -> dict[str, Any]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
    }


def _build_run_provenance(
    *,
    raw_contract: Mapping[str, Any],
    checkpoints: Sequence[Path],
    training_data_dir: Path,
) -> dict[str, Any]:
    dependencies = [_file_record(path) for path in _ANALYSIS_DEPENDENCIES]
    checkpoint_records = [_file_record(path) for path in checkpoints]
    training_path = training_data_dir.expanduser().resolve()
    training_files = [_file_record(path) for path in sorted(training_path.glob("*.csv"))]
    return {
        "schema_version": 1,
        "canonical_contract": {
            "dataset": CANONICAL_DATASET,
            "study_accession": CANONICAL_STUDY_ACCESSION,
            "previous_round": CANONICAL_PREVIOUS_ROUND,
            "final_round": CANONICAL_FINAL_ROUND,
            "sequence_length": CANONICAL_SEQUENCE_LENGTH,
            "rc_threshold_both_rounds": CANONICAL_RC_THRESHOLD,
            "expected_n": CANONICAL_EXPECTED_N,
            "training_seeds": list(PAPER_TRAINING_SEEDS),
            "primers": dict(raw_contract["primers"]),
            "split_sha256": CANONICAL_SPLIT_SHA256,
        },
        "raw_fastq": dict(raw_contract["raw_fastq"]),
        "split": dict(raw_contract["split"]),
        "checkpoints": checkpoint_records,
        "training_data_dir": str(training_path),
        "training_data_files": training_files,
        "analysis_dependencies": dependencies,
        "environment": _environment_metadata(),
    }


def _frozen_file_records(run_provenance: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    raw_fastq = run_provenance["raw_fastq"]
    return [
        raw_fastq["previous"],
        raw_fastq["final"],
        run_provenance["split"],
        *run_provenance["checkpoints"],
        *run_provenance["training_data_files"],
        *run_provenance["analysis_dependencies"],
    ]


def _assert_run_inputs_unchanged(run_provenance: Mapping[str, Any]) -> None:
    for initial in _frozen_file_records(run_provenance):
        path = Path(str(initial["path"]))
        try:
            current = _file_record(path)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Input changed during partial-correlation evaluation: {path} was removed"
            ) from exc
        if current["size_bytes"] != initial["size_bytes"] or current["sha256"] != initial["sha256"]:
            raise RuntimeError(f"Input changed during partial-correlation evaluation: {path}")


def _find_round_csv(data_dir: Path, round_number: int) -> Path:
    matches: list[Path] = []
    for path in sorted(data_dir.glob("*.csv")):
        match = _ROUND_RE.search(path.name)
        if match and int(match.group(1)) == round_number:
            matches.append(path)
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one round-{round_number} count CSV under "
            f"{data_dir}, found {len(matches)}: {[p.name for p in matches]}"
        )
    return matches[0]


def _read_fixed_length_counts(path: Path, sequence_length: int) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=[SEQUENCE_COLUMN, COUNT_COLUMN])
    frame["sequence"] = frame[SEQUENCE_COLUMN].map(_normalise_sequence)
    counts = pd.to_numeric(frame[COUNT_COLUMN], errors="raise")
    valid = (
        frame["sequence"].str.len().eq(sequence_length)
        & frame["sequence"].str.fullmatch(r"[ACGU]+")
        & counts.notna()
        & counts.ge(0)
    )
    frame = pd.DataFrame(
        {
            "sequence": frame.loc[valid, "sequence"],
            "read_count": counts.loc[valid].astype(np.int64),
        }
    )
    # Summing makes the contract robust to a count table containing duplicate
    # rows, while preserving the total number of valid fixed-length reads.
    return (
        frame.groupby("sequence", as_index=False, sort=True)["read_count"]
        .sum()
        .sort_values("sequence", kind="stable")
        .reset_index(drop=True)
    )


def _open_fastq(path: Path) -> TextIO:
    if path.suffix == ".bz2":
        return bz2.open(path, "rt")
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return path.open("r", encoding="utf-8")


def _collect_fastq_counts(
    path: Path,
    *,
    forward_primer: str,
    reverse_primer: str,
    sequence_length: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    forward = _normalise_sequence(forward_primer)
    reverse = _normalise_sequence(reverse_primer)
    if not forward or not reverse or set(forward + reverse) - set("ACGU"):
        raise ValueError("Primers must be non-empty A/C/G/T/U sequences")

    counts: Counter[str] = Counter()
    raw_reads = 0
    reads_with_both_primers = 0
    wrong_length = 0
    with _open_fastq(path) as handle:
        for line_index, line in enumerate(handle):
            if line_index % 4 != 1:
                continue
            raw_reads += 1
            sequence = _normalise_sequence(line)
            start = sequence.find(forward)
            if start < 0:
                continue
            start += len(forward)
            end = sequence.find(reverse, start)
            if end < 0:
                continue
            reads_with_both_primers += 1
            variable = sequence[start:end]
            if len(variable) != sequence_length or set(variable) - set("ACGU"):
                wrong_length += 1
                continue
            counts[variable] += 1

    frame = pd.DataFrame(sorted(counts.items()), columns=["sequence", "read_count"])
    return frame, {
        "raw_reads": raw_reads,
        "reads_with_both_primers": reads_with_both_primers,
        "wrong_length_or_invalid": wrong_length,
        "filtered_fixed_length_reads": int(sum(counts.values())),
        "filtered_fixed_length_unique": len(counts),
    }


def _select_enrichment(
    *,
    previous: pd.DataFrame,
    final: pd.DataFrame,
    split_json: Path,
    sequence_length: int,
    rc_threshold: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    previous = previous.rename(columns={"read_count": "read_count_previous"})
    final = final.rename(columns={"read_count": "read_count_final"})
    total_previous = int(previous["read_count_previous"].sum())
    total_final = int(final["read_count_final"].sum())
    if total_previous <= 0 or total_final <= 0:
        raise ValueError("Both fixed-length round totals must be positive")

    split_payload = json.loads(split_json.read_text(encoding="utf-8"))
    if "test_seqs" not in split_payload:
        raise ValueError(f"Split JSON lacks test_seqs: {split_json}")
    test_sequences = {
        _normalise_sequence(seq)
        for seq in split_payload["test_seqs"]
        if len(_normalise_sequence(seq)) == sequence_length
    }

    merged = previous.merge(final, on="sequence", how="inner", validate="one_to_one")
    selected = merged[
        merged["sequence"].isin(test_sequences)
        & merged["read_count_previous"].ge(rc_threshold)
        & merged["read_count_final"].ge(rc_threshold)
    ].copy()
    selected["frequency_previous"] = selected["read_count_previous"] / total_previous
    selected["frequency_final"] = selected["read_count_final"] / total_final
    selected["enrichment"] = selected["frequency_final"] / selected["frequency_previous"]
    selected["log10_enrichment"] = np.log10(selected["enrichment"])
    selected["gc_fraction"] = selected["sequence"].map(
        lambda seq: (seq.count("G") + seq.count("C")) / sequence_length
    )
    selected = selected.sort_values("sequence", kind="stable").reset_index(drop=True)
    selection_metadata = {
        "unique_sequences_previous_fixed_length": int(len(previous)),
        "unique_sequences_final_fixed_length": int(len(final)),
        "total_reads_previous_fixed_length": total_previous,
        "total_reads_final_fixed_length": total_final,
        "n_test_sequences_both_rounds_at_threshold": int(len(selected)),
    }
    return selected, selection_metadata


def load_enrichment_frame(
    *,
    data_dir: Path,
    split_json: Path,
    sequence_length: int,
    previous_round: int,
    final_round: int,
    rc_threshold: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return the canonical test-set enrichment frame and provenance."""
    if previous_round >= final_round:
        raise ValueError("previous_round must be smaller than final_round")
    if sequence_length <= 0 or rc_threshold < 0:
        raise ValueError("sequence_length must be positive and rc_threshold non-negative")

    previous_path = _find_round_csv(data_dir, previous_round)
    final_path = _find_round_csv(data_dir, final_round)
    previous = _read_fixed_length_counts(previous_path, sequence_length)
    final = _read_fixed_length_counts(final_path, sequence_length)
    selected, selection_metadata = _select_enrichment(
        previous=previous,
        final=final,
        split_json=split_json,
        sequence_length=sequence_length,
        rc_threshold=rc_threshold,
    )

    metadata = {
        "data_dir": str(data_dir.resolve()),
        "split_json": str(split_json.resolve()),
        "split_json_sha256": _sha256(split_json),
        "previous_round": previous_round,
        "final_round": final_round,
        "rc_threshold_both_rounds": rc_threshold,
        "sequence_length": sequence_length,
        "previous_count_csv": str(previous_path.resolve()),
        "previous_count_csv_sha256": _sha256(previous_path),
        "final_count_csv": str(final_path.resolve()),
        "final_count_csv_sha256": _sha256(final_path),
        **selection_metadata,
    }
    return selected, metadata


def load_enrichment_frame_from_fastq(
    *,
    previous_fastq: Path,
    final_fastq: Path,
    split_json: Path,
    sequence_length: int,
    previous_round: int,
    final_round: int,
    rc_threshold: int,
    forward_primer: str,
    reverse_primer: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reconstruct the manuscript enrichment set directly from public FASTQ."""
    if previous_round >= final_round:
        raise ValueError("previous_round must be smaller than final_round")
    if sequence_length <= 0 or rc_threshold < 0:
        raise ValueError("sequence_length must be positive and rc_threshold non-negative")
    for path in (previous_fastq, final_fastq, split_json):
        if not path.is_file():
            raise FileNotFoundError(path)

    previous, previous_stats = _collect_fastq_counts(
        previous_fastq,
        forward_primer=forward_primer,
        reverse_primer=reverse_primer,
        sequence_length=sequence_length,
    )
    final, final_stats = _collect_fastq_counts(
        final_fastq,
        forward_primer=forward_primer,
        reverse_primer=reverse_primer,
        sequence_length=sequence_length,
    )
    selected, selection_metadata = _select_enrichment(
        previous=previous,
        final=final,
        split_json=split_json,
        sequence_length=sequence_length,
        rc_threshold=rc_threshold,
    )
    metadata = {
        "source_type": "public_raw_fastq",
        "split_json": str(split_json.resolve()),
        "split_json_sha256": _sha256(split_json),
        "previous_round": previous_round,
        "final_round": final_round,
        "rc_threshold_both_rounds": rc_threshold,
        "sequence_length": sequence_length,
        "forward_primer": _normalise_sequence(forward_primer),
        "reverse_primer": _normalise_sequence(reverse_primer),
        "previous_fastq": str(previous_fastq.resolve()),
        "previous_fastq_sha256": _sha256(previous_fastq),
        "final_fastq": str(final_fastq.resolve()),
        "final_fastq_sha256": _sha256(final_fastq),
        **{f"previous_fastq_{key}": value for key, value in previous_stats.items()},
        **{f"final_fastq_{key}": value for key, value in final_stats.items()},
        **selection_metadata,
    }
    return selected, metadata


def _encode_sequences(sequences: Sequence[str], sequence_length: int) -> torch.Tensor:
    mapping = {"A": 0, "C": 1, "G": 2, "U": 3}
    integer = torch.empty((len(sequences), sequence_length), dtype=torch.long)
    for row, sequence in enumerate(sequences):
        if len(sequence) != sequence_length or any(base not in mapping for base in sequence):
            raise ValueError(f"Invalid {sequence_length}-nt RNA sequence: {sequence!r}")
        integer[row] = torch.tensor([mapping[base] for base in sequence])
    return F.one_hot(integer, num_classes=4).float().reshape(len(sequences), -1)


@torch.no_grad()
def compute_fitness_energy(model: MultiBetaPottsDCA, onehot_flat: torch.Tensor) -> torch.Tensor:
    """Compute adaptive Potts energy ``E(s)`` while excluding all G terms."""
    if onehot_flat.ndim != 2 or onehot_flat.shape[1] != model.D * model.Q:
        raise ValueError("onehot_flat must have shape (N, D*Q)")
    onehot_flat = onehot_flat.to(device=model.h_E.device, dtype=model.h_E.dtype)
    coupling_mask = model._coupling_mask.to(model.J_E.device)  # model's exact mask
    coupling = model.J_E * coupling_mask
    symmetric = 0.5 * (coupling + coupling.T)
    field_term = onehot_flat @ model.h_E
    coupling_term = 0.5 * (onehot_flat @ symmetric * onehot_flat).sum(dim=1)
    return -(field_term + coupling_term).detach().cpu()


def partial_pearson(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> PartialPearsonResult:
    """Pearson correlation after linear control, with the correct n-3 test."""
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
    df = len(x) - 3
    if abs(r) >= 1.0:
        p_value = 0.0
    else:
        statistic = r * math.sqrt(df / max(1.0 - r * r, np.finfo(float).tiny))
        p_value = float(2.0 * student_t.sf(abs(statistic), df=df))
    return PartialPearsonResult(r=r, p_value=p_value, n=len(x), degrees_of_freedom=df)


def _load_checkpoint(path: Path) -> tuple[MultiBetaPottsDCA, dict[str, Any], int]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "spec" not in checkpoint:
        raise ValueError(f"Checkpoint lacks a Potts spec: {path}")
    spec = PottsDCASpec(**checkpoint["spec"])
    model = MultiBetaPottsDCA(spec)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    model.eval()
    config = checkpoint.get("config", {})
    seed = int(config.get("seed", checkpoint.get("seed", -1)))
    if seed < 0:
        raise ValueError(f"Checkpoint lacks its training seed: {path}")
    return model, checkpoint, seed


def _load_paper_checkpoint(
    path: Path,
    *,
    dataset: str,
    training_data_dir: Path,
    split_json: Path,
) -> tuple[MultiBetaPottsDCA, Mapping[str, Any], int]:
    """Load one checkpoint only after the shared paper contract passes."""

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Checkpoint root must be a mapping: {path}")
    config = checkpoint.get("config")
    if not isinstance(config, Mapping) or "seed" not in config:
        raise ValueError(f"Checkpoint lacks config.seed: {path}")
    try:
        seed = int(config["seed"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Checkpoint has an invalid config.seed: {path}") from exc

    round_records = paper_eval._discover_round_files(training_data_dir, dataset)
    paper_eval.validate_round_contract(round_records, dataset=dataset)
    paper_eval.validate_training_contract(
        checkpoint,
        dataset=dataset,
        training_seed=seed,
        data_dir=training_data_dir,
        split_json=split_json,
    )
    paper_eval.validate_checkpoint_provenance(
        checkpoint,
        dataset=dataset,
        data_dir=training_data_dir,
        split_json=split_json,
    )
    spec, state = paper_eval.validate_model_contract(checkpoint, dataset=dataset)
    model = MultiBetaPottsDCA(spec)
    model.load_state_dict(state, strict=True)
    model.eval()
    paper_eval.validate_beta_schedule(model.betas())
    return model, checkpoint, seed


def evaluate_checkpoints(
    *,
    checkpoints: Sequence[Path],
    enrichment_frame: pd.DataFrame,
    expected_sequence_length: int,
    dataset: str,
    training_data_dir: Path,
    split_json: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not checkpoints:
        raise ValueError("At least one checkpoint is required")
    sequences = enrichment_frame["sequence"].tolist()
    encoded = _encode_sequences(sequences, expected_sequence_length)
    per_seed_rows: list[dict[str, Any]] = []
    source_frames: list[pd.DataFrame] = []

    for checkpoint_path in checkpoints:
        model, _checkpoint, seed = _load_paper_checkpoint(
            checkpoint_path,
            dataset=dataset,
            training_data_dir=training_data_dir,
            split_json=split_json,
        )
        if model.D != expected_sequence_length or model.Q != 4:
            raise ValueError(
                f"Checkpoint {checkpoint_path} has D={model.D}, Q={model.Q}; "
                f"expected D={expected_sequence_length}, Q=4"
            )
        energy = compute_fitness_energy(model, encoded).numpy()
        log_enrichment = enrichment_frame["log10_enrichment"].to_numpy()
        gc_fraction = enrichment_frame["gc_fraction"].to_numpy()
        raw = pearsonr(energy, log_enrichment)
        adjusted = partial_pearson(energy, log_enrichment, gc_fraction)

        per_seed_rows.append(
            {
                "training_seed": seed,
                "checkpoint": str(checkpoint_path.resolve()),
                "checkpoint_sha256": _sha256(checkpoint_path),
                "n_sequences": adjusted.n,
                "raw_pearson_r": float(raw.statistic),
                "raw_pearson_p": float(raw.pvalue),
                "gc_partial_pearson_r": adjusted.r,
                "gc_partial_pearson_p_df_n_minus_3": adjusted.p_value,
                "partial_test_degrees_of_freedom": adjusted.degrees_of_freedom,
            }
        )
        source = enrichment_frame.copy()
        source.insert(0, "training_seed", seed)
        source.insert(1, "checkpoint_sha256", _sha256(checkpoint_path))
        source["fitness_energy_E"] = energy
        source_frames.append(source)

    per_seed = pd.DataFrame(per_seed_rows).sort_values("training_seed", kind="stable")
    if per_seed["training_seed"].duplicated().any():
        duplicates = per_seed.loc[per_seed["training_seed"].duplicated(), "training_seed"].tolist()
        raise ValueError(f"Duplicate training seeds: {duplicates}")
    source_data = pd.concat(source_frames, ignore_index=True).sort_values(
        ["training_seed", "sequence"], kind="stable"
    )
    return per_seed.reset_index(drop=True), source_data.reset_index(drop=True)


def _summary(
    per_seed: pd.DataFrame,
    metadata: dict[str, Any],
    *,
    run_provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    values = per_seed["gc_partial_pearson_r"].to_numpy(dtype=np.float64)
    summary = {
        "analysis": "Potts-DCA E(s) vs log10 enrichment, controlling for GC fraction",
        "n_training_seeds": int(len(per_seed)),
        "training_seeds": per_seed["training_seed"].astype(int).tolist(),
        "n_sequences_per_seed": int(per_seed["n_sequences"].iloc[0]),
        "gc_partial_pearson_r_mean": float(values.mean()),
        "gc_partial_pearson_r_sd_population_ddof0": float(values.std(ddof=0)),
        "gc_partial_pearson_r_sd_sample_ddof1": (
            float(values.std(ddof=1)) if len(values) > 1 else None
        ),
        "energy_definition": "-(v dot h_E + 0.5 * v.T dot sym(J_E_masked) dot v)",
        "background_G_terms_included": False,
        "enrichment_metadata": metadata,
        "per_seed": per_seed.to_dict(orient="records"),
    }
    if run_provenance is not None:
        summary["run_provenance"] = dict(run_provenance)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--data-dir",
        type=Path,
        help="Diagnostic processed count-table mode (not accepted for the paper analysis)",
    )
    source.add_argument("--previous-fastq", type=Path, help="Previous-round raw FASTQ(.gz/.bz2)")
    parser.add_argument("--final-fastq", type=Path)
    parser.add_argument("--forward-primer")
    parser.add_argument("--reverse-primer")
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--training-data-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=["RAPT3"], required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequence-length", type=int, required=True)
    parser.add_argument("--previous-round", type=int, required=True)
    parser.add_argument("--final-round", type=int, required=True)
    parser.add_argument("--rc-threshold", type=int, default=5)
    parser.add_argument("--expected-n", type=int, required=True)
    parser.add_argument(
        "--expected-seeds",
        default=",".join(str(seed) for seed in PAPER_TRAINING_SEEDS),
        help="Comma-separated training seeds; paper runs require the canonical 10 seeds",
    )
    args = parser.parse_args()

    if args.dataset != CANONICAL_DATASET:
        raise ValueError(
            f"The paper partial-correlation analysis is defined for {CANONICAL_DATASET}"
        )
    canonical_arguments = {
        "sequence_length": (args.sequence_length, CANONICAL_SEQUENCE_LENGTH),
        "previous_round": (args.previous_round, CANONICAL_PREVIOUS_ROUND),
        "final_round": (args.final_round, CANONICAL_FINAL_ROUND),
        "rc_threshold": (args.rc_threshold, CANONICAL_RC_THRESHOLD),
        "expected_n": (args.expected_n, CANONICAL_EXPECTED_N),
    }
    mismatches = {
        key: {"observed": observed, "expected": expected}
        for key, (observed, expected) in canonical_arguments.items()
        if observed != expected
    }
    if mismatches:
        raise ValueError(
            "Non-canonical RAPT3 partial-correlation arguments: "
            + json.dumps(mismatches, sort_keys=True)
        )
    expected_seeds = sorted(int(seed) for seed in args.expected_seeds.split(","))
    if expected_seeds != sorted(PAPER_TRAINING_SEEDS):
        raise ValueError(
            f"Expected seeds must be the canonical paper set: {list(PAPER_TRAINING_SEEDS)}"
        )

    if args.data_dir is not None:
        raise ValueError(
            "The paper analysis requires the canonical raw FASTQ artifacts; "
            "processed count tables cannot substitute for raw paper mode"
        )
    if len(args.checkpoint) != len(PAPER_TRAINING_SEEDS):
        raise ValueError(
            f"Paper analysis requires exactly {len(PAPER_TRAINING_SEEDS)} checkpoints, "
            f"found {len(args.checkpoint)}"
        )

    if args.final_fastq is None or not args.forward_primer or not args.reverse_primer:
        parser.error(
            "--previous-fastq requires --final-fastq, --forward-primer, and --reverse-primer"
        )
    raw_contract = _validate_canonical_raw_inputs(
        previous_fastq=args.previous_fastq,
        final_fastq=args.final_fastq,
        split_json=args.split_json,
        forward_primer=args.forward_primer,
        reverse_primer=args.reverse_primer,
    )
    run_provenance = _build_run_provenance(
        raw_contract=raw_contract,
        checkpoints=args.checkpoint,
        training_data_dir=args.training_data_dir,
    )
    enrichment, metadata = load_enrichment_frame_from_fastq(
        previous_fastq=args.previous_fastq,
        final_fastq=args.final_fastq,
        split_json=args.split_json,
        sequence_length=args.sequence_length,
        previous_round=args.previous_round,
        final_round=args.final_round,
        rc_threshold=args.rc_threshold,
        forward_primer=args.forward_primer,
        reverse_primer=args.reverse_primer,
    )
    if len(enrichment) != args.expected_n:
        raise ValueError(f"Enrichment-set size is {len(enrichment)}, expected {args.expected_n}")

    per_seed, source_data = evaluate_checkpoints(
        checkpoints=args.checkpoint,
        enrichment_frame=enrichment,
        expected_sequence_length=args.sequence_length,
        dataset=args.dataset,
        training_data_dir=args.training_data_dir.expanduser().resolve(),
        split_json=args.split_json.expanduser().resolve(),
    )
    observed = sorted(per_seed["training_seed"].astype(int).tolist())
    if observed != expected_seeds:
        raise ValueError(f"Training-seed mismatch: observed={observed}, expected={expected_seeds}")

    _assert_run_inputs_unchanged(run_provenance)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.output_dir / "partial_correlation_per_seed.csv", index=False)
    source_data.to_csv(args.output_dir / "partial_correlation_source_data.csv", index=False)
    (args.output_dir / "partial_correlation_summary.json").write_text(
        json.dumps(
            _summary(per_seed, metadata, run_provenance=run_provenance),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _assert_run_inputs_unchanged(run_provenance)
    print(f"Wrote {len(per_seed)} seeds x {len(enrichment)} sequences to {args.output_dir}")


if __name__ == "__main__":
    main()
