"""Dataset and split management for SELEX RBM."""

from __future__ import annotations

import glob
import json
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, cast

import pandas as pd
import torch
from torch.utils.data import Dataset, Subset

from selex_rbm.data.augmented_dataset import FeatureAwareDataset
from selex_rbm.serialization import load_tensor_payload

_CACHE_VERSION = 1
_CACHE_THRESHOLD = 1000


def _cache_path(data_dir: str) -> Path:
    return Path(data_dir) / f".rna_seq_beta_cache_v{_CACHE_VERSION}.pt"


def _file_summary(paths: Sequence[str]) -> List[Tuple[str, int, int]]:
    summary: List[Tuple[str, int, int]] = []
    for path in sorted(paths):
        stat = os.stat(path)
        summary.append((os.path.basename(path), stat.st_size, int(stat.st_mtime)))
    return summary


DatasetItem = Tuple[torch.Tensor, int, float, int]


class RnaSeqBetaDataset(Dataset[DatasetItem]):
    """Dataset wrapping multiple SELEX rounds with one-hot representations."""

    def __init__(self, data_dir: str):
        super().__init__()
        self.data_dir = data_dir

        csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
        self.data_files = csv_files
        if not csv_files:
            raise FileNotFoundError(f"No CSV files in '{data_dir}'")

        self._gpu_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        cache_path = _cache_path(data_dir)
        summary = _file_summary(csv_files)
        if cache_path.exists():
            try:
                payload = load_tensor_payload(cache_path, map_location="cpu")
                metadata = payload.get("metadata")
                if (
                    metadata
                    and metadata.get("version") == _CACHE_VERSION
                    and metadata.get("files") == summary
                ):
                    state = payload.get("state")
                    if state:
                        self._load_cached_state(state)
                        self.cache_hit = True
                        print(f"[INFO] RnaSeqBetaDataset cache hit -> {cache_path}")
                        return
            except Exception:
                cache_path.unlink(missing_ok=True)
        self.cache_hit = False

        round_data_map: Dict[int, List[Tuple[str, float]]] = defaultdict(list)
        length_counter: Counter[int] = Counter()

        for csv_path in csv_files:
            fname = os.path.basename(csv_path)
            round_num = self._extract_round(fname)
            if round_num is None:
                continue
            df = pd.read_csv(
                csv_path,
                usecols=["Aptamer_sequence", "read_counts"],
                dtype={"Aptamer_sequence": str, "read_counts": float},
            )
            if not {"Aptamer_sequence", "read_counts"}.issubset(df.columns):
                raise ValueError(f"CSV {fname} missing required columns.")

            seqs = df["Aptamer_sequence"].str.upper().str.strip().str.replace("T", "U", regex=False)
            rcs = df["read_counts"].values
            for seq_, rc_ in zip(seqs, rcs):
                length_counter[len(seq_)] += rc_
                round_data_map[round_num].append((seq_, float(rc_)))

        if not round_data_map:
            raise ValueError("No valid SELEX data found in CSV files.")

        self.mode_length = length_counter.most_common(1)[0][0]
        self.rounds_sorted = sorted(round_data_map.keys())
        self.round_to_idx = {r: i for i, r in enumerate(self.rounds_sorted)}
        self.num_betas = len(self.rounds_sorted)

        data_list_raw: List[Tuple[int, str, float]] = []
        for rnum in self.rounds_sorted:
            bidx = self.round_to_idx[rnum]
            for seq_str, rc in round_data_map[rnum]:
                if len(seq_str) == self.mode_length:
                    data_list_raw.append((bidx, seq_str, rc))

        self.seq_to_id: Dict[str, int] = {}
        self.id_to_seq: List[str] = []
        for _, seq_str, _ in data_list_raw:
            if seq_str not in self.seq_to_id:
                self.seq_to_id[seq_str] = len(self.id_to_seq)
                self.id_to_seq.append(seq_str)

        self.num_seqs = len(self.id_to_seq)

        self.data_list: List[Tuple[int, int, float]] = []
        for bidx, seq_str, rc in data_list_raw:
            seq_id = self.seq_to_id[seq_str]
            self.data_list.append((seq_id, bidx, rc))

        self._length = len(self.data_list)
        self.D = self.mode_length
        self.Q = 4

        onehot_list = []
        bidx_list = []
        seq_id_list = []
        weights_list = []
        for seq_id, bidx, rc in self.data_list:
            seq_str = self.id_to_seq[seq_id]
            oh = self._seq_to_onehot_tensor(seq_str)
            onehot_list.append(oh)
            bidx_list.append(bidx)
            seq_id_list.append(seq_id)
            weights_list.append(rc)
        self.onehot_cpu = torch.stack(onehot_list, dim=0)
        self.bidx_cpu = torch.tensor(bidx_list, dtype=torch.long)
        self.seq_id_cpu = torch.tensor(seq_id_list, dtype=torch.long)
        self.weights_cpu = torch.tensor(weights_list, dtype=torch.float32)

        if len(self.data_list) >= _CACHE_THRESHOLD:
            try:
                state = {
                    "mode_length": self.mode_length,
                    "rounds_sorted": self.rounds_sorted,
                    "id_to_seq": self.id_to_seq,
                    "data_list": self.data_list,
                    "weights": self.weights_cpu,
                    "onehot": self.onehot_cpu,
                    "bidx": self.bidx_cpu,
                    "seq_id": self.seq_id_cpu,
                }
                payload = {
                    "metadata": {"version": _CACHE_VERSION, "files": summary},
                    "state": state,
                }
                torch.save(payload, cache_path)
                print(f"[INFO] RnaSeqBetaDataset cache stored -> {cache_path}")
            except Exception:
                cache_path.unlink(missing_ok=True)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, float, int]:
        seq_id, bidx, rc = self.data_list[idx]
        oh = self.onehot_cpu[idx]
        return oh, bidx, rc, seq_id

    def get_weights(self) -> List[float]:
        return cast(List[float], self.weights_cpu.tolist())

    def get_num_betas(self) -> int:
        return self.num_betas

    def get_mode_length(self) -> int:
        return self.mode_length

    def get_rounds_sorted(self) -> List[int]:
        return self.rounds_sorted

    def get_full_record(self, idx: int) -> Tuple[torch.Tensor, int, float, int]:
        seq_id, bidx, rc = self.data_list[idx]
        oh = self.onehot_cpu[idx]
        return oh, bidx, rc, seq_id

    def id_to_sequence(self, seq_id: int) -> str:
        return self.id_to_seq[seq_id]

    @staticmethod
    def _extract_round(fname: str) -> Optional[int]:
        m = re.search(r"(\d+)R", fname)
        return int(m.group(1)) if m else None

    @staticmethod
    def _seq_to_onehot_tensor(seq: str) -> torch.Tensor:
        D = len(seq)
        oh = torch.zeros(D * 4, dtype=torch.float32)
        mapping = {"A": 0, "C": 1, "G": 2, "U": 3}
        for i, base in enumerate(seq):
            idx = mapping.get(base)
            if idx is not None:
                oh[i * 4 + idx] = 1.0
        return oh

    def to_gpu_tensors(
        self, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = str(device)
        cached = self._gpu_cache.get(key)
        if cached is not None:
            return cached

        onehot_gpu = self.onehot_cpu.to(device, non_blocking=True)
        bidx_gpu = self.bidx_cpu.to(device, non_blocking=True)
        seq_id_gpu = self.seq_id_cpu.to(device, non_blocking=True)
        tensors = (onehot_gpu, bidx_gpu, seq_id_gpu)
        if device.type == "cuda":
            self._gpu_cache[key] = tensors
        return tensors

    def clear_gpu_cache(self) -> None:
        self._gpu_cache.clear()

    def get_source_files(self) -> List[str]:
        return list(self.data_files)

    def _load_cached_state(self, state: Dict[str, object]) -> None:
        self.mode_length = int(cast(int, state["mode_length"]))
        self.rounds_sorted = list(cast(Sequence[int], state["rounds_sorted"]))
        self.round_to_idx = {r: i for i, r in enumerate(self.rounds_sorted)}
        self.num_betas = len(self.rounds_sorted)
        self.id_to_seq = list(cast(Sequence[str], state["id_to_seq"]))
        self.seq_to_id = {seq: idx for idx, seq in enumerate(self.id_to_seq)}
        self.num_seqs = len(self.id_to_seq)
        cached_data = cast(Sequence[Sequence[int | float]], state["data_list"])
        self.data_list = cast(List[Tuple[int, int, float]], [tuple(item) for item in cached_data])
        self._length = len(self.data_list)
        self.D = self.mode_length
        self.Q = 4
        self.onehot_cpu = cast(torch.Tensor, state["onehot"]).clone().contiguous()
        self.bidx_cpu = cast(torch.Tensor, state["bidx"]).clone().contiguous()
        self.seq_id_cpu = cast(torch.Tensor, state["seq_id"]).clone().contiguous()
        self.weights_cpu = cast(torch.Tensor, state["weights"]).clone().contiguous()
        self._gpu_cache = {}


class SeqSubset(Subset[DatasetItem]):
    def __getattr__(self, item: str) -> Any:
        return getattr(self.dataset, item)


@dataclass
class SplitMetadata:
    seed: int
    created_at: str
    dataset_dir: str
    dataset_files: List[str]
    num_train: int
    num_test: int
    split_fraction: float
    version: int = 1


class SplitManager:
    def __init__(self, split_path: Path) -> None:
        self.path = split_path

    def exists(self) -> bool:
        return self.path.is_file()

    def load(self) -> Tuple[Set[str], Set[str], Optional[SplitMetadata]]:
        if not self.exists():
            raise FileNotFoundError(self.path)
        with open(self.path, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
        train_seqs = set(payload.get("train_seqs", []))
        test_seqs = set(payload.get("test_seqs", []))
        meta_payload = payload.get("metadata")
        metadata = None
        if meta_payload:
            from . import shared as shared_utils

            metadata = shared_utils.metadata_from_payload(meta_payload)
        return train_seqs, test_seqs, metadata

    def save(
        self,
        train_seqs: Set[str],
        test_seqs: Set[str],
        metadata: SplitMetadata,
    ) -> None:
        from . import shared as shared_utils

        payload = shared_utils.build_split_payload(train_seqs, test_seqs, metadata)
        shared_utils.write_split_payload(self.path, payload)


def build_data_counts_map_gpu(
    dataset: RnaSeqBetaDataset,
    round_list: List[int],
    indices: List[int],
    device: torch.device,
) -> torch.Tensor:
    """Aggregate read counts into a (num_betas, num_seqs) tensor on the target device."""
    num_betas = len(round_list)
    M_all = dataset.num_seqs
    idx_list: List[int] = []
    bidx_list: List[int] = []
    rc_list: List[float] = []
    for i in indices:
        _, bidx, rc, seq_id = dataset.get_full_record(i)
        idx_list.append(seq_id)
        bidx_list.append(bidx)
        rc_list.append(rc)
    if not idx_list:
        return torch.zeros((num_betas, M_all), device=device, dtype=torch.float32)

    seqid_t = torch.tensor(idx_list, dtype=torch.long, device=device)
    bidx_t = torch.tensor(bidx_list, dtype=torch.long, device=device)
    rc_t = torch.tensor(rc_list, dtype=torch.float32, device=device)
    data_counts_map = torch.zeros((num_betas, M_all), device=device, dtype=torch.float32)
    data_counts_map.index_put_((bidx_t, seqid_t), rc_t, accumulate=True)
    return data_counts_map


def prepare_train_test_split(
    dataset: RnaSeqBetaDataset,
    split_file: str,
    test_fraction: float = 0.1,
    random_seed: int = 1234,
) -> Tuple[Set[str], Set[str], Optional[SplitMetadata]]:
    manager = SplitManager(Path(split_file))
    if manager.exists():
        print(f"[INFO] Found existing split file: {split_file}. Loading...")
        train_set, test_set, metadata = manager.load()
        print(
            f"[INFO] Loaded train_size={len(train_set)}, test_size={len(test_set)} from {split_file}"
        )
        return train_set, test_set, metadata

    print("[INFO] No split file found. Creating a new split...")
    random.seed(random_seed)
    all_sequences: Set[str] = set()
    for i in range(len(dataset)):
        _, _, _, seq_id = dataset.get_full_record(i)
        seq_str = dataset.id_to_sequence(seq_id)
        all_sequences.add(seq_str)

    all_sequences_list = list(all_sequences)
    random.shuffle(all_sequences_list)

    n_total = len(all_sequences_list)
    n_test = int(n_total * test_fraction)
    test_seqs = set(all_sequences_list[:n_test])
    train_seqs = set(all_sequences_list[n_test:])

    metadata = SplitMetadata(
        seed=random_seed,
        created_at=datetime.now(timezone.utc).isoformat(),
        dataset_dir=str(Path(dataset.data_dir).resolve()),
        dataset_files=[str(Path(p).name) for p in dataset.get_source_files()],
        num_train=len(train_seqs),
        num_test=len(test_seqs),
        split_fraction=test_fraction,
    )
    manager.save(train_seqs, test_seqs, metadata)
    print(f"[INFO] New split created: train_size={len(train_seqs)}, test_size={len(test_seqs)}")
    print(f"[INFO] Saved to {split_file}")

    return train_seqs, test_seqs, metadata


__all__ = [
    "RnaSeqBetaDataset",
    "SeqSubset",
    "SplitMetadata",
    "SplitManager",
    "build_data_counts_map_gpu",
    "prepare_train_test_split",
    "FeatureAwareDataset",
]


from . import shared as shared_utils  # noqa: E402

SplitLoadResult = shared_utils.SplitLoadResult
ValidationReport = shared_utils.ValidationReport
TopNEntry = shared_utils.TopNEntry
CountsTensorBundle = shared_utils.CountsTensorBundle
SharedSplitError = shared_utils.SharedSplitError
CountsTensorError = shared_utils.CountsTensorError
load_or_prepare_split = shared_utils.load_or_prepare_split
metadata_to_payload = shared_utils.metadata_to_payload
metadata_from_payload = shared_utils.metadata_from_payload
build_split_payload = shared_utils.build_split_payload
write_split_payload = shared_utils.write_split_payload
top_n_sequences = shared_utils.top_n_sequences
counts_tensor = shared_utils.counts_tensor
sequence_weight_vector = shared_utils.sequence_weight_vector

__all__.extend(
    [
        "SplitLoadResult",
        "ValidationReport",
        "TopNEntry",
        "CountsTensorBundle",
        "SharedSplitError",
        "CountsTensorError",
        "load_or_prepare_split",
        "metadata_to_payload",
        "metadata_from_payload",
        "build_split_payload",
        "write_split_payload",
        "top_n_sequences",
        "counts_tensor",
        "sequence_weight_vector",
        "shared_utils",
    ]
)
