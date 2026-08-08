from __future__ import annotations

from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from selex_rbm.config import MainTrainingConfig
from selex_rbm.training.artifacts import ArtifactManager
from selex_rbm.training.checkpointing import CheckpointManager
from selex_rbm.training.logging import ExperimentLogger
from selex_rbm.training.sampling import GpuSamplingTensors
from selex_rbm.training.services.loops import main_loop


def _one_hot_sequences() -> torch.Tensor:
    return torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
        ]
    )


@pytest.mark.parametrize(
    ("use_gpu_sampling", "use_pcd", "activation_sparsity_lambda"),
    product((False, True), (False, True), (0.0, 0.1)),
)
def test_service_loop_updates_every_sampler_and_loss_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_gpu_sampling: bool,
    use_pcd: bool,
    activation_sparsity_lambda: float,
) -> None:
    """All branches must run backward, optimizer, scheduler, and projection."""

    all_onehot = _one_hot_sequences()
    all_bidx = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    train_indices = torch.tensor([0, 1], dtype=torch.long)
    test_indices = torch.tensor([2, 3], dtype=torch.long)
    train_dataset = TensorDataset(all_onehot[train_indices], all_bidx[train_indices])
    test_dataset = TensorDataset(all_onehot[test_indices], all_bidx[test_indices])
    train_loader = DataLoader(train_dataset, batch_size=2)
    test_loader = DataLoader(test_dataset, batch_size=2)
    gpu_sampling = GpuSamplingTensors(
        all_onehot=all_onehot,
        all_bidx=all_bidx,
        train_indices=train_indices,
        test_indices=test_indices,
        train_onehot=all_onehot[train_indices],
        train_bidx=all_bidx[train_indices],
        test_onehot=all_onehot[test_indices],
        test_bidx=all_bidx[test_indices],
    )

    captured_models: list[main_loop.MultiTemperatureRBM] = []
    model_cls = main_loop.MultiTemperatureRBM

    class _NegativeInitModel(model_cls):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            with torch.no_grad():
                self.W.fill_(-0.25)
                self.U.fill_(-0.25)
            captured_models.append(self)

    backward_calls: list[torch.Tensor] = []
    original_backward = torch.Tensor.backward

    def _record_backward(tensor: torch.Tensor, *args, **kwargs) -> None:
        backward_calls.append(tensor.detach())
        original_backward(tensor, *args, **kwargs)

    monkeypatch.setattr(main_loop, "MultiTemperatureRBM", _NegativeInitModel)
    monkeypatch.setattr(torch.Tensor, "backward", _record_backward)
    monkeypatch.setattr(main_loop, "reconstruction_error", lambda *_args, **_kwargs: 0.0)
    monkeypatch.setattr(
        main_loop,
        "compute_round_wise_recon_and_pl",
        lambda *_args, **_kwargs: ({0: 0.0, 1: 0.0}, {0: 0.0, 1: 0.0}),
    )
    for plot_name in (
        "plot_training_history",
        "plot_beta_history",
        "plot_rbm_params_stats",
        "plot_round_wise_metrics_history",
    ):
        monkeypatch.setattr(main_loop, plot_name, lambda *_args, **_kwargs: None)

    output_dir = tmp_path / "output"
    artifact_mgr = ArtifactManager.from_path(output_dir)
    checkpoint_mgr = CheckpointManager(output_dir)
    experiment_logger = ExperimentLogger(output_dir)
    main_cfg = MainTrainingConfig()
    main_cfg.pseudo_likelihood_chunk_size = 0

    summary = main_loop.run_main_training_loop(
        device=torch.device("cpu"),
        D=2,
        Q=2,
        hidden_units_factor_E=1.0,
        hidden_units_factor_G=1.0,
        beta_reg_lambda=0.0,
        l1_square_lambda=0.0,
        l1_lambda=0.0,
        diversity_lambda=0.0,
        use_non_negative=True,
        pretrain_E=False,
        pretrain_model_E=None,
        pretrainE_path=None,
        pretrain_G=False,
        single_rbm_G=None,
        pretrainG_path=None,
        lr_main=1.0e-3,
        lr_beta=1.0e-4,
        train_indices=train_indices.tolist(),
        train_loader=train_loader,
        train_loader_eval=train_loader,
        train_weights=torch.ones(2),
        train_idx_tensor=train_indices,
        test_loader=test_loader,
        test_loader_eval=test_loader,
        test_weights=torch.ones(2),
        test_idx_tensor=test_indices,
        gpu_sampling=gpu_sampling,
        all_onehot=all_onehot,
        all_bidx=all_bidx,
        subset_recycling=False,
        ds_train=train_dataset,
        ds_test=test_dataset,
        idx_final=1,
        round_list=[1, 2],
        num_betas=2,
        epochs_main=1,
        cd_steps_main=1,
        batch_size=2,
        use_gpu_sampling=use_gpu_sampling,
        use_pcd=use_pcd,
        pct_start=0.1,
        div_factor=10.0,
        final_div_factor=100.0,
        three_phase=False,
        resume=False,
        checkpoint_mgr=checkpoint_mgr,
        target_active_units=1,
        activation_sparsity_lambda=activation_sparsity_lambda,
        round_weight_train=[1.0, 1.0],
        round_weight_test=[1.0, 1.0],
        light_interval_main=1,
        heavy_interval_main=1,
        enable_heavy_logging=False,
        samples_per_round_main=2,
        samples_for_distribution_main=2,
        data_counts_map_all=torch.ones(2, 4),
        train_data_counts_map=torch.ones(2, 4),
        test_data_counts_map=torch.ones(2, 4),
        dataset=SimpleNamespace(
            onehot_cpu=all_onehot,
            bidx_cpu=all_bidx,
            id_to_seq=["AA", "CA", "AG", "CG"],
        ),
        artifact_mgr=artifact_mgr,
        experiment_logger=experiment_logger,
        output_dir=output_dir,
        diagnostics=None,
        main_cfg=main_cfg,
    )

    checkpoint = torch.load(
        output_dir / "checkpoint_epoch_0.pth",
        map_location="cpu",
        weights_only=False,
    )
    optimizer_steps = {
        int(state["step"].item())
        for state in checkpoint["optimizer_state_dict"]["state"].values()
        if "step" in state
    }

    assert summary is not None
    assert len(backward_calls) == 1
    assert optimizer_steps == {1}
    assert checkpoint["scheduler_state_dict"]["last_epoch"] == 1
    assert captured_models
    assert torch.all(captured_models[-1].W >= 0)
    assert torch.all(captured_models[-1].U >= 0)
