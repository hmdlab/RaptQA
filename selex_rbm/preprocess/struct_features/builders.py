"""Concrete structural feature builders using dataset metadata and CLI tools."""

from __future__ import annotations

import tempfile
import shutil
import uuid
from pathlib import Path
from typing import Dict, Iterable

import torch

from selex_rbm.data.struct_features import FeatureRecord
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext


class CompositionSequenceBuilder:
    """Construct simple sequence-level attributes from raw nucleotide counts."""

    def __init__(self, dataset) -> None:  # dataset: RnaSeqBetaDataset
        self._dataset = dataset

    @staticmethod
    def _normalise_sequence(seq: str) -> str:
        return seq.strip().upper().replace("T", "U")

    def build(
        self,
        seq_ids: Iterable[int],
        *,
        context: StructFeatureBuildContext | None = None,
    ) -> Dict[int, FeatureRecord]:
        results: Dict[int, FeatureRecord] = {}
        for seq_id in seq_ids:
            raw_seq = self._dataset.id_to_sequence(seq_id)
            seq = self._normalise_sequence(raw_seq)
            length = max(len(seq), 1)
            counts = {base: 0 for base in "ACGU"}
            for char in seq:
                if char in counts:
                    counts[char] += 1
            composition = [counts[base] / length for base in "ACGU"]
            gc_content = (counts["G"] + counts["C"]) / length
            vector = torch.tensor([*composition, gc_content], dtype=torch.float32)
            results[int(seq_id)] = FeatureRecord(sequence_attrs=vector)
        return results


class RNAfoldPerBaseBuilder:
    """Use RNAfold to estimate per-base pairing state probabilities."""

    def __init__(self, dataset, work_root: Path | None = None) -> None:
        self._dataset = dataset
        self._work_root = Path(work_root) if work_root is not None else Path(tempfile.gettempdir())
        self._work_root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _normalise_sequence(seq: str) -> str:
        return seq.strip().upper().replace("T", "U")

    def _run_rnafold(self, context: StructFeatureBuildContext, fasta_path: Path) -> str:
        result = context.command_runner.run(
            label="rnafold",
            command=["RNAfold", "--noPS", fasta_path.name],
            cwd=str(fasta_path.parent),
        )
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if len(lines) < 2:
            raise RuntimeError("RNAfold output did not contain structure line")
        structure = lines[1].split()[0]
        return structure

    def build(
        self,
        seq_ids: Iterable[int],
        *,
        context: StructFeatureBuildContext,
    ) -> Dict[int, FeatureRecord]:
        results: Dict[int, FeatureRecord] = {}
        work_dir = self._work_root / f"rnafold_{uuid.uuid4().hex}"
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            for seq_id in seq_ids:
                seq = self._normalise_sequence(self._dataset.id_to_sequence(seq_id))
                fasta_path = work_dir / f"seq_{seq_id}.fa"
                with fasta_path.open("w", encoding="utf-8") as handle:
                    handle.write(f">seq_{seq_id}\n{seq}\n")
                structure = self._run_rnafold(context, fasta_path)
                fasta_path.unlink(missing_ok=True)
                if len(structure) != len(seq):
                    raise ValueError(
                        f"RNAfold structure length mismatch for seq {seq_id}: {len(structure)} vs {len(seq)}"
                    )
                per_base = torch.zeros((len(seq), 2), dtype=torch.float32)
                for idx, char in enumerate(structure):
                    if char in "()":
                        per_base[idx, 1] = 1.0  # paired
                    else:
                        per_base[idx, 0] = 1.0  # unpaired
                mask = torch.zeros(len(seq), dtype=torch.float32)
                results[int(seq_id)] = FeatureRecord(per_base=per_base, per_base_mask=mask)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
        return results


__all__ = ["CompositionSequenceBuilder", "RNAfoldPerBaseBuilder"]
