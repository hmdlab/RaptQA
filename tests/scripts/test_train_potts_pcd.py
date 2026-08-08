from __future__ import annotations

import copy
import importlib.util
import json
import random
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import (
    DataLoader,
    Dataset,
    RandomSampler,
    SequentialSampler,
    Subset,
    WeightedRandomSampler,
)

_MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts/analysis/train_potts_pcd.py"
_MODULE_SPEC = importlib.util.spec_from_file_location("raptqa_test_train_potts_pcd", _MODULE_PATH)
assert _MODULE_SPEC is not None and _MODULE_SPEC.loader is not None
train_module = importlib.util.module_from_spec(_MODULE_SPEC)
sys.modules[_MODULE_SPEC.name] = train_module
_MODULE_SPEC.loader.exec_module(train_module)


class _TinyDataset(Dataset):
    def __init__(self, size: int = 8, *, D: int = 2, Q: int = 4, num_betas: int = 2):
        self.size = size
        self.D = D
        self.Q = Q
        self.num_betas = num_betas

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int):
        onehot = torch.zeros(self.D, self.Q, dtype=torch.float32)
        onehot[:, index % self.Q] = 1.0
        return onehot.flatten(), index % self.num_betas, float(index + 1), index

    def get_full_record(self, index: int):
        return self[index]


def _provenance() -> dict[str, object]:
    return {
        "data": {"combined_sha256": "data"},
        "split": {"sha256": "split"},
        "script": {"sha256": "script"},
        "code": {"combined_sha256": "code", "files": []},
        "git": {"revision": "revision"},
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "torch_cuda": torch.version.cuda,
            "device": {"name": None, "compute_capability": None},
        },
    }


def _assert_nested_equal(actual: Any, expected: Any) -> None:
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert isinstance(actual, type(expected))
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            _assert_nested_equal(actual_item, expected_item)
    else:
        assert actual == expected


def _one_hot_categories(categories: list[list[int]], *, Q: int = 4) -> torch.Tensor:
    values = torch.tensor(categories, dtype=torch.long)
    return F.one_hot(values, num_classes=Q).float().view(values.size(0), -1)


def _legacy_per_beta_pcd_loss(
    model: train_module.MultiBetaPottsDCA,
    onehot: torch.Tensor,
    beta_idx: torch.Tensor,
    persistent: dict[int, torch.Tensor],
    *,
    cd_steps: int,
) -> torch.Tensor:
    """Frozen reference for the production per-beta PCD update."""
    total_loss = torch.tensor(0.0, device=onehot.device)
    for beta in beta_idx.unique():
        beta_int = int(beta.item())
        v_data = onehot[beta_idx == beta]
        n_sub = v_data.size(0)
        if n_sub == 0:
            continue

        buffer = persistent[beta_int]
        n_chain = min(n_sub, buffer.size(0))
        buffer_subset = buffer[:n_chain].clone()
        chain_beta_idx = torch.full((n_chain,), beta_int, device=onehot.device, dtype=torch.long)
        for _ in range(cd_steps):
            buffer_subset = model.gibbs_step(buffer_subset, chain_beta_idx)
        persistent[beta_int][:n_chain] = buffer_subset

        data_beta_idx = torch.full((n_sub,), beta_int, device=onehot.device, dtype=torch.long)
        free_energy_data = model.free_energy(v_data[:n_chain], data_beta_idx[:n_chain])
        free_energy_model = model.free_energy(buffer_subset.detach(), chain_beta_idx)
        total_loss = total_loss + ((free_energy_data - free_energy_model).mean() * float(n_chain))

    return total_loss / float(onehot.size(0))


def test_config_defaults_characterize_legacy_protocol() -> None:
    cfg = train_module.PottsPCDConfig()

    assert cfg.device == "cuda"
    assert cfg.include_g_fields is True
    assert cfg.include_g_couplings is False
    assert cfg.epochs == 20_000
    assert cfg.batch_size == 65_536
    assert cfg.lr == 1e-4
    assert cfg.cd_steps == 2
    assert cfg.l2_lambda == 1e-3


def test_mixed_beta_pcd_matches_legacy_objective_gradients_and_state(monkeypatch) -> None:
    """Characterize the old per-beta update before consolidating Gibbs calls."""
    spec = train_module.PottsDCASpec(
        D=3,
        Q=4,
        num_betas=3,
        include_g_fields=True,
        include_g_couplings=True,
    )
    reference_model = train_module.MultiBetaPottsDCA(spec)
    torch.manual_seed(1729)
    with torch.no_grad():
        for parameter in reference_model.parameters():
            parameter.normal_(mean=0.0, std=0.2)
    mixed_model = copy.deepcopy(reference_model)

    # Deliberately imbalanced, with beta 1 absent: n(beta 0)=5, n(beta 2)=2.
    beta_idx = torch.tensor([2, 0, 0, 2, 0, 0, 0], dtype=torch.long)
    onehot = _one_hot_categories(
        [
            [0, 1, 2],
            [1, 2, 3],
            [2, 3, 0],
            [3, 0, 1],
            [1, 1, 1],
            [2, 2, 2],
            [0, 3, 1],
        ]
    )
    initial_persistent = {
        beta: _one_hot_categories(
            [
                [beta % 4, (beta + 1) % 4, (beta + 2) % 4],
                [(beta + 1) % 4, (beta + 2) % 4, (beta + 3) % 4],
                [3, 2, 1],
                [0, 0, 0],
                [1, 2, 0],
                [2, 1, 3],
                [3, 0, 2],
                [0, 2, 1],
            ]
        )
        for beta in range(spec.num_betas)
    }
    reference_persistent = {beta: buffer.clone() for beta, buffer in initial_persistent.items()}
    mixed_persistent = {beta: buffer.clone() for beta, buffer in initial_persistent.items()}

    # Remove RNG-order effects so this test compares the transition and objective
    # semantics. Production mixed batching intentionally changes RNG trajectories.
    monkeypatch.setattr(
        torch,
        "multinomial",
        lambda probabilities, num_samples: probabilities.argmax(dim=-1, keepdim=True),
    )
    reference_loss = _legacy_per_beta_pcd_loss(
        reference_model,
        onehot,
        beta_idx,
        reference_persistent,
        cd_steps=2,
    )

    gibbs_beta_indices: list[torch.Tensor] = []
    original_gibbs_step = mixed_model.gibbs_step

    def tracked_gibbs_step(buffer: torch.Tensor, chain_beta_idx: torch.Tensor) -> torch.Tensor:
        gibbs_beta_indices.append(chain_beta_idx.clone())
        return original_gibbs_step(buffer, chain_beta_idx)

    monkeypatch.setattr(mixed_model, "gibbs_step", tracked_gibbs_step)
    mixed_loss = train_module._mixed_beta_pcd_loss(
        mixed_model,
        onehot,
        beta_idx,
        mixed_persistent,
        cd_steps=2,
    )

    reference_loss.backward()
    mixed_loss.backward()

    torch.testing.assert_close(mixed_loss, reference_loss, rtol=1e-6, atol=1e-6)
    for beta in initial_persistent:
        torch.testing.assert_close(
            mixed_persistent[beta], reference_persistent[beta], rtol=0, atol=0
        )

    # Only the used prefix is advanced; missing beta 1 and every unused suffix
    # retain their exact initial states.
    used_prefix = {0: 5, 1: 0, 2: 2}
    for beta, prefix_size in used_prefix.items():
        torch.testing.assert_close(
            mixed_persistent[beta][prefix_size:],
            initial_persistent[beta][prefix_size:],
            rtol=0,
            atol=0,
        )

    reference_parameters = dict(reference_model.named_parameters())
    mixed_parameters = dict(mixed_model.named_parameters())
    assert reference_parameters.keys() == mixed_parameters.keys()
    for name, reference_parameter in reference_parameters.items():
        assert reference_parameter.grad is not None, name
        assert mixed_parameters[name].grad is not None, name
        torch.testing.assert_close(
            mixed_parameters[name].grad,
            reference_parameter.grad,
            rtol=1e-6,
            atol=1e-6,
        )

    assert len(gibbs_beta_indices) == 2
    for observed in gibbs_beta_indices:
        assert observed.tolist() == [0, 0, 0, 0, 0, 2, 2]


def test_set_seeds_reproduces_python_numpy_and_torch() -> None:
    train_module.set_seeds(27182818)
    first = (random.random(), np.random.random(), torch.rand(3))

    train_module.set_seeds(27182818)
    second = (random.random(), np.random.random(), torch.rand(3))

    assert first[0] == second[0]
    assert first[1] == second[1]
    torch.testing.assert_close(first[2], second[2], rtol=0, atol=0)


def test_load_data_characterizes_uniform_shuffle_and_drop_last(monkeypatch) -> None:
    dataset = _TinyDataset(size=8)
    split = SimpleNamespace(train_indices=[0, 1, 2, 3, 4, 5], test_indices=[6, 7])
    monkeypatch.setattr(train_module, "RnaSeqBetaDataset", lambda _path: dataset)
    monkeypatch.setattr(train_module, "load_or_prepare_split", lambda *_args, **_kwargs: split)

    cfg = train_module.PottsPCDConfig(
        data_dir="counts",
        split_json="split.json",
        batch_size=4,
    )
    train_loader, test_loader, D, Q, num_betas = train_module.load_data(cfg)

    assert (D, Q, num_betas) == (2, 4, 2)
    assert isinstance(train_loader, DataLoader)
    assert train_loader.drop_last is True
    assert test_loader.drop_last is False
    assert isinstance(train_loader.sampler, RandomSampler)
    assert isinstance(test_loader.sampler, SequentialSampler)


def test_count_weighted_sampling_matches_production_batch_convention(monkeypatch) -> None:
    dataset = _TinyDataset(size=8)
    split = SimpleNamespace(train_indices=[0, 1, 2, 3, 4, 5], test_indices=[6, 7])
    monkeypatch.setattr(train_module, "RnaSeqBetaDataset", lambda _path: dataset)
    monkeypatch.setattr(train_module, "load_or_prepare_split", lambda *_args, **_kwargs: split)

    cfg = train_module.PottsPCDConfig(
        data_dir="counts",
        split_json="split.json",
        batch_size=4,
        sampling_strategy="count_weighted",
    )
    train_loader, _test_loader, *_ = train_module.load_data(cfg)

    assert isinstance(train_loader, train_module._TensorizedWeightedBatcher)
    # Mirror selex_rbm.training.sampling: always round up by one full batch,
    # including when the split size is an exact multiple of batch size.
    assert train_loader.num_samples == 8
    assert len(train_loader) == 2
    torch.testing.assert_close(
        train_loader.weights,
        torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.float64),
    )


def test_tensorized_weighted_batches_match_legacy_dataloader_rng_and_positions(
    monkeypatch,
) -> None:
    dataset = _TinyDataset(size=8, D=3, num_betas=3)
    train_indices = [5, 0, 4, 1, 3, 2]
    split = SimpleNamespace(train_indices=train_indices, test_indices=[6, 7])
    monkeypatch.setattr(train_module, "RnaSeqBetaDataset", lambda _path: dataset)
    monkeypatch.setattr(train_module, "load_or_prepare_split", lambda *_args, **_kwargs: split)

    cfg = train_module.PottsPCDConfig(
        data_dir="counts",
        split_json="split.json",
        batch_size=4,
        sampling_strategy="count_weighted",
    )
    actual_loader, _test_loader, *_ = train_module.load_data(cfg)

    subset = Subset(dataset, train_indices)
    weights = torch.tensor(
        [float(dataset.get_full_record(index)[2]) for index in train_indices],
        dtype=torch.float64,
    )
    reference_loader = DataLoader(
        subset,
        batch_size=cfg.batch_size,
        sampler=WeightedRandomSampler(weights, num_samples=8, replacement=True),
        drop_last=True,
        num_workers=0,
    )

    # DataLoader draws one otherwise-unused base seed before invoking its
    # sampler.  Compare the subset-position draw directly after accounting for
    # that value, then compare the gathered batch tensors end to end.
    torch.manual_seed(16180339)
    torch.empty((), dtype=torch.int64).random_(generator=None).item()
    expected_positions = torch.tensor(list(reference_loader.sampler), dtype=torch.long)
    expected_rng_state = torch.get_rng_state()

    torch.manual_seed(16180339)
    actual_positions = actual_loader._draw_subset_positions()
    actual_rng_state = torch.get_rng_state()

    torch.testing.assert_close(actual_positions, expected_positions, rtol=0, atol=0)
    assert [batch.tolist() for batch in actual_positions.split(cfg.batch_size)] == [
        batch.tolist() for batch in expected_positions.split(cfg.batch_size)
    ]
    torch.testing.assert_close(actual_rng_state, expected_rng_state, rtol=0, atol=0)

    torch.manual_seed(16180339)
    expected_batches = list(reference_loader)
    expected_rng_state = torch.get_rng_state()
    torch.manual_seed(16180339)
    actual_batches = list(actual_loader)
    actual_rng_state = torch.get_rng_state()
    assert len(actual_batches) == len(expected_batches) == 2
    for actual, expected in zip(actual_batches, expected_batches, strict=True):
        assert len(actual) == 2
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    torch.testing.assert_close(actual_rng_state, expected_rng_state, rtol=0, atol=0)


def test_tensorized_weighted_batches_return_exact_indexed_records(monkeypatch) -> None:
    dataset = _TinyDataset(size=7, D=3, num_betas=3)
    dataset.onehot_cpu = torch.stack([dataset[index][0] for index in range(len(dataset))])
    dataset.bidx_cpu = torch.tensor(
        [dataset[index][1] for index in range(len(dataset))], dtype=torch.long
    )
    train_indices = [6, 1, 5, 0, 3]
    split = SimpleNamespace(train_indices=train_indices, test_indices=[2, 4])
    monkeypatch.setattr(train_module, "RnaSeqBetaDataset", lambda _path: dataset)
    monkeypatch.setattr(train_module, "load_or_prepare_split", lambda *_args, **_kwargs: split)

    cfg = train_module.PottsPCDConfig(
        data_dir="counts",
        split_json="split.json",
        batch_size=3,
        sampling_strategy="count_weighted",
    )
    train_loader, _test_loader, *_ = train_module.load_data(cfg)
    sampled_positions = torch.tensor([3, 0, 4, 1, 2, 2], dtype=torch.long)

    def fixed_multinomial(weights, num_samples, replacement, *, generator=None):
        assert weights.dtype == torch.float64
        assert num_samples == sampled_positions.numel()
        assert replacement is True
        assert generator is None
        return sampled_positions.clone()

    monkeypatch.setattr(torch, "multinomial", fixed_multinomial)
    batches = list(train_loader)

    for batch_index, batch in enumerate(batches):
        positions = sampled_positions[
            batch_index * cfg.batch_size : (batch_index + 1) * cfg.batch_size
        ]
        records = [dataset.get_full_record(train_indices[int(position)]) for position in positions]
        expected_onehot = torch.stack([record[0] for record in records])
        expected_beta = torch.tensor([record[1] for record in records], dtype=torch.long)
        assert isinstance(batch, tuple)
        assert len(batch) == 2
        assert batch[0].shape == (cfg.batch_size, dataset.D * dataset.Q)
        assert batch[1].shape == (cfg.batch_size,)
        torch.testing.assert_close(batch[0], expected_onehot, rtol=0, atol=0)
        torch.testing.assert_close(batch[1], expected_beta, rtol=0, atol=0)


def test_cuda_request_never_silently_falls_back(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA.*unavailable"):
        train_module.resolve_device("cuda:0")
    assert train_module.resolve_device("cpu") == torch.device("cpu")


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"epochs": 0}, "epochs"),
        ({"batch_size": 0}, "batch_size"),
        ({"cd_steps": 0}, "cd_steps"),
        ({"lr": 0.0}, "lr"),
        ({"lr": float("nan")}, "lr"),
        ({"l2_lambda": -1.0}, "l2_lambda"),
        ({"log_interval": 0}, "log_interval"),
        ({"checkpoint_interval": 0}, "checkpoint_interval"),
    ],
)
def test_invalid_training_parameters_are_rejected(changes, match) -> None:
    cfg = replace(train_module.PottsPCDConfig(), **changes)
    with pytest.raises(ValueError, match=match):
        train_module._validate_config(cfg)


def test_run_lock_is_exclusive_and_recoverable_after_release(tmp_path) -> None:
    with train_module._exclusive_run_lock(tmp_path):
        with pytest.raises(RuntimeError, match="already locked"):
            with train_module._exclusive_run_lock(tmp_path):
                pass

    # The lock file is deliberately persistent, while the kernel lock is not.
    assert (tmp_path / ".train.lock").is_file()
    with train_module._exclusive_run_lock(tmp_path):
        pass


def test_cli_requires_explicit_sampling_and_g_coupling_choices() -> None:
    parser = train_module._build_parser()
    required = [
        "--data-dir",
        "counts",
        "--split-json",
        "split.json",
        "--output-dir",
        "run",
    ]
    with pytest.raises(SystemExit):
        parser.parse_args(required)

    args = parser.parse_args(
        required
        + [
            "--sampling-strategy",
            "count_weighted",
            "--include-g-couplings",
            "--resume",
        ]
    )
    assert args.sampling_strategy == "count_weighted"
    assert args.include_g_couplings is True
    assert args.resume is True


def test_existing_config_mismatch_is_rejected(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    cfg = train_module.PottsPCDConfig(output_dir=str(tmp_path))
    config_path.write_text(json.dumps(asdict(cfg)), encoding="utf-8")
    train_module._assert_config_matches(config_path, cfg)

    with pytest.raises(RuntimeError, match="configuration does not match"):
        train_module._assert_config_matches(config_path, replace(cfg, lr=2e-4))


def test_unknown_file_still_blocks_fresh_output_directory(tmp_path) -> None:
    (tmp_path / "unexpected.bin").write_bytes(b"do not overwrite")
    cfg = train_module.PottsPCDConfig(
        data_dir="counts",
        split_json="split.json",
        device="cpu",
        output_dir=str(tmp_path),
    )

    with pytest.raises(RuntimeError, match="non-empty but has no config.json"):
        train_module.train(cfg)


def test_dependency_hash_change_blocks_resume() -> None:
    stored = _provenance()
    current = _provenance()
    current["code"]["combined_sha256"] = "changed"
    with pytest.raises(RuntimeError, match="code.combined_sha256"):
        train_module._assert_resume_provenance_matches(stored, current)


def test_one_epoch_checkpoint_contains_legacy_payload(monkeypatch, tmp_path) -> None:
    dataset = _TinyDataset(size=4)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, drop_last=True)
    monkeypatch.setattr(
        train_module,
        "load_data",
        lambda _cfg: (loader, loader, dataset.D, dataset.Q, dataset.num_betas),
    )
    monkeypatch.setattr(train_module, "_build_provenance", lambda *_args: _provenance())

    cfg = train_module.PottsPCDConfig(
        dataset="TINY",
        data_dir="counts",
        split_json="split.json",
        seed=123,
        device="cpu",
        epochs=1,
        batch_size=4,
        log_interval=1,
        checkpoint_interval=1,
        output_dir=str(tmp_path),
    )
    # The production launcher opens its append-only log before the child
    # process starts.  That launcher-owned file must not make a fresh run look
    # like an unsafe, unexplained non-empty directory.
    (tmp_path / "train.log").write_text("launcher command\n", encoding="utf-8")
    train_module.train(cfg)

    assert (tmp_path / "train.log").read_text(encoding="utf-8") == "launcher command\n"
    checkpoint = torch.load(
        tmp_path / "checkpoint_epoch_0.pth", map_location="cpu", weights_only=True
    )
    assert checkpoint["epoch"] == 0
    assert "model_state_dict" in checkpoint
    assert "optimizer_state_dict" in checkpoint
    assert "persistent_state" in checkpoint
    assert all(tensor.dtype == torch.uint8 for tensor in checkpoint["persistent_state"].values())
    assert "rng_state" in checkpoint
    assert "provenance" in checkpoint
    assert checkpoint["spec"]["include_g_fields"] is True
    assert checkpoint["spec"]["include_g_couplings"] is False
    assert checkpoint["config"]["dataset"] == "TINY"
    assert (tmp_path / "result.json").exists()
    metrics = [
        json.loads(line)
        for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["epoch"] for record in metrics] == [0]
    assert metrics[0]["loss_mean"] == checkpoint["last_loss"]

    # A process interruption after the final atomic checkpoint but before the
    # result manifest must be recoverable without another optimiser update.
    original_model_state = checkpoint["model_state_dict"]
    (tmp_path / "result.json").unlink()
    train_module.train(cfg, resume=True)
    recovered = torch.load(
        tmp_path / "checkpoint_epoch_0.pth", map_location="cpu", weights_only=True
    )
    for name, expected in original_model_state.items():
        torch.testing.assert_close(recovered["model_state_dict"][name], expected, rtol=0, atol=0)
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result["recovered_from_final_checkpoint"] is True
    train_module._assert_completed_result_valid(tmp_path / "result.json", cfg, _provenance())
    result["checkpoint_sha256"] = "0" * 64
    (tmp_path / "result.json").write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(RuntimeError, match="checkpoint checksum mismatch"):
        train_module._assert_completed_result_valid(tmp_path / "result.json", cfg, _provenance())


def test_persistent_serialisation_rejects_non_one_hot_state() -> None:
    valid = {0: torch.tensor([[1.0, 0.0, 0.0, 0.0]])}
    encoded = train_module._encode_persistent_state(valid, D=1, Q=4)
    assert encoded[0].dtype == torch.uint8
    torch.testing.assert_close(encoded[0].float(), valid[0], rtol=0, atol=0)

    invalid = {0: torch.tensor([[0.5, 0.5, 0.0, 0.0]])}
    with pytest.raises(RuntimeError, match="one-hot"):
        train_module._encode_persistent_state(invalid, D=1, Q=4)


def test_nonfinite_or_nonmonotonic_model_state_is_rejected() -> None:
    spec = train_module.PottsDCASpec(
        D=2, Q=4, num_betas=3, include_g_fields=True, include_g_couplings=True
    )
    model = train_module.MultiBetaPottsDCA(spec)
    train_module._assert_model_state_valid(model)

    with torch.no_grad():
        model.J_G[0, 4] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite"):
        train_module._assert_model_state_valid(model)

    with torch.no_grad():
        model.J_G[0, 4] = 0.0
        model.beta_schedule.diff_params[0] = float("nan")
    with pytest.raises(RuntimeError, match="beta.*finite"):
        train_module._assert_model_state_valid(model)

    with pytest.raises(RuntimeError, match="strictly increasing"):
        train_module._assert_beta_values_valid(torch.tensor([0.0, 1.0, 1.0]))


def test_resume_restores_production_weighted_multibeta_state(monkeypatch, tmp_path) -> None:
    dataset = _TinyDataset(size=6, D=2, num_betas=3)
    split = SimpleNamespace(train_indices=[0, 1, 2, 3], test_indices=[4, 5])
    monkeypatch.setattr(train_module, "RnaSeqBetaDataset", lambda _path: dataset)
    monkeypatch.setattr(train_module, "load_or_prepare_split", lambda *_args, **_kwargs: split)
    monkeypatch.setattr(train_module, "_build_provenance", lambda *_args: _provenance())

    full_dir = tmp_path / "full"
    resume_dir = tmp_path / "resume"
    base = train_module.PottsPCDConfig(
        dataset="TINY",
        data_dir="counts",
        split_json="split.json",
        seed=456,
        device="cpu",
        epochs=2,
        batch_size=4,
        cd_steps=2,
        include_g_fields=True,
        include_g_couplings=True,
        sampling_strategy="count_weighted",
        checkpoint_interval=1,
        log_interval=10,
    )
    train_module.train(replace(base, output_dir=str(full_dir)))

    original_save = train_module._atomic_torch_save
    interrupted = False

    def interrupt_after_first_checkpoint(payload, path):
        nonlocal interrupted
        original_save(payload, path)
        if not interrupted and payload["epoch"] == 0:
            interrupted = True
            raise RuntimeError("simulated interruption")

    monkeypatch.setattr(train_module, "_atomic_torch_save", interrupt_after_first_checkpoint)
    resume_cfg = replace(base, output_dir=str(resume_dir))
    with pytest.raises(RuntimeError, match="simulated interruption"):
        train_module.train(resume_cfg)
    monkeypatch.setattr(train_module, "_atomic_torch_save", original_save)
    train_module.train(resume_cfg, resume=True)

    full = torch.load(full_dir / "checkpoint_epoch_1.pth", map_location="cpu", weights_only=True)
    resumed = torch.load(
        resume_dir / "checkpoint_epoch_1.pth", map_location="cpu", weights_only=True
    )
    assert full["epoch"] == resumed["epoch"] == 1
    assert full["last_loss"] == resumed["last_loss"]
    for name, expected in full["model_state_dict"].items():
        torch.testing.assert_close(resumed["model_state_dict"][name], expected, rtol=0, atol=0)
    _assert_nested_equal(resumed["optimizer_state_dict"], full["optimizer_state_dict"])
    for beta, expected in full["persistent_state"].items():
        assert resumed["persistent_state"][beta].dtype == torch.uint8
        torch.testing.assert_close(resumed["persistent_state"][beta], expected, rtol=0, atol=0)
    _assert_nested_equal(resumed["rng_state"], full["rng_state"])
    metrics = [
        json.loads(line)
        for line in (resume_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["epoch"] for record in metrics] == [0, 1]
