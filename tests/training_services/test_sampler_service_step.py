from __future__ import annotations

from pathlib import Path

import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.models import MultiTemperatureRBM
from selex_rbm.training.config import resolve_training_config
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetService
from selex_rbm.training.services.sampler import SamplerBatch, SamplerService


def _toy_counts_dir() -> Path:
    return (
        Path(__file__).resolve().parent.parent.parent
        / "selex_data"
        / "toy_data_10"
        / "processed"
        / "counts"
    )


def _build_service(
    batch_size: int = 4, use_pcd: bool = True
) -> tuple[SamplerService, TrainingServicesContext, DatasetService, MultiTemperatureRBM]:
    cfg = TrainingConfig()
    cfg.data.data_dir = str(_toy_counts_dir())
    cfg.main.batch_size = batch_size
    cfg.main.use_gpu_sampling = False
    cfg.main.use_pcd = use_pcd
    cfg.main.cd_steps = 1
    cfg.runtime.device = "cpu"

    resolved = resolve_training_config(cfg)
    context = TrainingServicesContext(config=resolved, device=torch.device("cpu"))
    dataset_service = DatasetService(resolved)
    split_path = Path(resolved.data.split_file)
    split_existed = split_path.exists()
    dataset_artifacts = dataset_service.build(context)
    if not split_existed and split_path.exists():
        split_path.unlink()

    sampler_service = SamplerService(resolved)
    sampler_service.prepare(context, dataset_artifacts)

    model = MultiTemperatureRBM(
        D=dataset_artifacts.D,
        Q=dataset_artifacts.Q,
        hidden_units=4,
        num_betas=dataset_artifacts.num_betas,
    ).to(context.device)

    sampler_service._dataset = dataset_artifacts  # type: ignore[attr-defined]
    return sampler_service, context, dataset_service, model


def _reference_pcd(
    model: MultiTemperatureRBM,
    v_pos: torch.Tensor,
    beta_indices: torch.Tensor,
    buffers: list[torch.Tensor],
    cd_steps: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    neg = torch.empty_like(v_pos)
    buffers_out = [buf.clone() for buf in buffers]
    unique_betas = beta_indices.unique(sorted=True)
    for beta in unique_betas:
        b_int = int(beta.item())
        mask = beta_indices == beta
        idxs = mask.nonzero(as_tuple=True)[0]
        if idxs.numel() == 0:
            continue
        buf = buffers_out[b_int]
        chain_count = buf.size(0)
        size_sub = min(chain_count, idxs.numel())
        sub_indices = idxs[:size_sub]
        v_sub = v_pos[sub_indices]
        buf_sub = buf[:size_sub]
        beta_tensor = torch.full((size_sub,), b_int, device=v_pos.device, dtype=torch.long)
        for _ in range(cd_steps):
            buf_sub, _ = model(buf_sub, beta_tensor)
        buffers_out[b_int][:size_sub] = buf_sub
        neg[sub_indices] = buf_sub
    return neg, buffers_out


def test_sampler_service_step_cpu_pcd_matches_reference() -> None:
    torch.manual_seed(1234)
    sampler_service, context, dataset_service, model = _build_service(use_pcd=True)

    artifacts = sampler_service._artifacts
    assert artifacts is not None
    batch_data = next(iter(artifacts.train_eval_loader))
    v_batch = batch_data[0]
    bidx_batch = batch_data[1]
    batch = SamplerBatch(v_pos=v_batch, beta_indices=bidx_batch)

    buffers_before = [buf.clone() for buf in sampler_service._persistent_buffers or []]

    torch.manual_seed(42)
    result = sampler_service.step(context, model=model, batch=batch)

    torch.manual_seed(42)
    expected_neg, expected_buffers = _reference_pcd(
        model,
        batch.v_pos.view(batch.v_pos.size(0), -1).to(context.device),
        batch.beta_indices.long().to(context.device),
        buffers_before,
        cd_steps=1,
    )

    assert torch.allclose(result.v_neg, expected_neg, atol=1e-6)
    assert torch.allclose(
        result.v_pos, batch.v_pos.view(batch.v_pos.size(0), -1).to(context.device)
    )

    for buf_expected, buf_actual in zip(
        expected_buffers, sampler_service._persistent_buffers or []
    ):
        assert torch.allclose(buf_expected, buf_actual)

    assert result.metadata["mode"] == "cpu"
    assert result.metadata["use_pcd"] is True


def test_sampler_service_step_cpu_non_pcd_runs_cd() -> None:
    sampler_service, context, dataset_service, model = _build_service(use_pcd=False)

    artifacts = sampler_service._artifacts
    assert artifacts is not None
    batch_data = next(iter(artifacts.train_eval_loader))
    v_batch = batch_data[0]
    bidx_batch = batch_data[1]
    batch = SamplerBatch(v_pos=v_batch, beta_indices=bidx_batch)

    expected = batch.v_pos.view(batch.v_pos.size(0), -1).to(context.device)
    beta = batch.beta_indices.long().to(context.device)
    torch.manual_seed(99)
    result = sampler_service.step(context, model=model, batch=batch)

    torch.manual_seed(99)
    expected_clone = expected.clone()
    expected_clone, _ = model(expected_clone, beta)

    assert torch.allclose(result.v_neg, expected_clone)
    assert torch.equal(result.beta_indices, beta)
    assert result.metadata["use_pcd"] is False
