import torch
import pytest

from selex_rbm.training.sampling import prepare_sampling_resources
from selex_rbm.training.heuristics import MemoryDecision


class TinyDataset:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        # Two sequences, beta indices 0 and 1.
        onehot_a = torch.zeros(4, 4)
        onehot_a[0, 0] = 1
        onehot_a[1, 1] = 1
        onehot_a[2, 2] = 1
        onehot_a[3, 3] = 1
        onehot_b = 1 - onehot_a
        self.records = [
            (onehot_a, torch.tensor(0, dtype=torch.long), 1.0, 0),
            (onehot_b, torch.tensor(1, dtype=torch.long), 2.0, 1),
        ]
        self.id_to_seq = {0: "ACGU", 1: "UGCA"}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        return self.records[idx]

    def get_full_record(self, idx: int):
        return self.records[idx]

    def to_gpu_tensors(self, device: torch.device):
        onehots = torch.stack([rec[0] for rec in self.records]).to(device)
        bidx = torch.stack([rec[1] for rec in self.records]).to(device)
        seq_ids = torch.tensor([rec[3] for rec in self.records], device=device)
        return onehots, bidx, seq_ids

    def clear_gpu_cache(self) -> None:
        """Mirror the dataset API used by GPU sampling fallbacks."""
        return None


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def test_prepare_sampling_resources_recycle():
    device = _device()
    dataset = TinyDataset(device)
    sampling = prepare_sampling_resources(
        dataset,
        train_indices=[0],
        test_indices=[1],
        batch_size=1,
        use_gpu_sampling=True,
        device=device,
        recycle_subsets=True,
        recycle_buffer_shards=False,
    )
    assert sampling.gpu is not None
    gpu = sampling.gpu
    assert gpu.recycle_subsets is True
    assert gpu.train_onehot is None
    # Materialise on demand
    train_onehot, train_bidx = gpu.materialise_train()
    assert train_onehot.size(0) == 1
    assert train_bidx.shape == torch.Size([1])
    gpu.drop_subset_caches()
    assert gpu.train_onehot is None


def test_prepare_sampling_resources_default_keeps_cache():
    device = _device()
    dataset = TinyDataset(device)
    sampling = prepare_sampling_resources(
        dataset,
        train_indices=[0],
        test_indices=[1],
        batch_size=1,
        use_gpu_sampling=True,
        device=device,
        recycle_buffer_shards=False,
    )
    assert sampling.gpu is not None
    gpu = sampling.gpu
    assert gpu.recycle_subsets is False
    assert gpu.train_onehot is not None
    assert gpu.test_onehot is not None


def test_buffer_shard_manager_reuses_storage():
    device = _device()
    dataset = TinyDataset(device)
    sampling = prepare_sampling_resources(
        dataset,
        train_indices=[0],
        test_indices=[1],
        batch_size=1,
        use_gpu_sampling=True,
        device=device,
        recycle_subsets=True,
        recycle_buffer_shards=True,
    )
    assert sampling.gpu is not None
    gpu = sampling.gpu
    assert gpu.shard_manager is not None
    train_onehot_first, _ = gpu.materialise_train()
    ptr_first = train_onehot_first.data_ptr()
    gpu.drop_subset_caches()
    train_onehot_second, _ = gpu.materialise_train()
    assert train_onehot_second.data_ptr() == ptr_first


def test_prepare_sampling_resources_fallback_to_cpu():
    device = _device()
    dataset = TinyDataset(device)
    from selex_rbm.training import sampling as sampling_mod

    original_should = sampling_mod._should_fallback_due_to_memory
    try:
        sampling_mod._should_fallback_due_to_memory = lambda *args, **kwargs: MemoryDecision(
            should_fallback=True,
            required_bytes=10,
            free_bytes=5,
            safety_margin=2,
            reason="Forced test fallback",
        )
        sampling = prepare_sampling_resources(
            dataset,
            train_indices=[0],
            test_indices=[1],
            batch_size=1,
            use_gpu_sampling=True,
            device=device,
            recycle_buffer_shards=False,
        )
    finally:
        sampling_mod._should_fallback_due_to_memory = original_should

    assert sampling.gpu is None
    assert sampling.train_loader is not None
    assert sampling.test_loader is not None
    assert sampling.fallback_reason is not None
    assert "Forced test fallback" in sampling.fallback_reason


def test_prepare_sampling_resources_low_memory_gpu(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for low-memory GPU sampling resource test")

    class _Dataset(TinyDataset):
        def to_gpu_tensors(self, device):  # type: ignore[override]
            onehots = torch.stack([rec[0] for rec in self.records])
            bidx = torch.stack([rec[1] for rec in self.records])
            seq_ids = torch.tensor([rec[3] for rec in self.records])
            return onehots, bidx, seq_ids

    dataset = _Dataset(torch.device("cpu"))

    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (8 * 1024 * 1024, 16 * 1024 * 1024)
    )

    sampling = prepare_sampling_resources(
        dataset,
        train_indices=[0],
        test_indices=[1],
        batch_size=1,
        use_gpu_sampling=True,
        device=torch.device("cuda:0"),
        recycle_buffer_shards=False,
    )

    assert sampling.gpu is None
    assert sampling.fallback_reason is not None
    assert "policy" in sampling.fallback_reason
