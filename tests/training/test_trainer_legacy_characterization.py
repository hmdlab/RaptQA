from __future__ import annotations

import shutil
from itertools import product
from pathlib import Path

import pytest
import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.training import engine
from selex_rbm.training.engine import Trainer


@pytest.fixture()
def toy_training_config(tmp_path: Path) -> TrainingConfig:
    source = Path(__file__).resolve().parents[2] / "selex_data" / "toy_data_10"
    target = tmp_path / "toy_data_10"
    shutil.copytree(source, target)

    data_dir = target / "processed" / "csv"

    cfg = TrainingConfig()
    cfg.runtime.device = "cpu"
    cfg.runtime.use_trainer_services = False
    cfg.runtime.save_config_copy = False

    cfg.data.data_dir = str(data_dir)
    cfg.data.test_fraction = 0.2
    cfg.data.split_seed = 42

    cfg.pretrain.enable_E = False
    cfg.pretrain.enable_G = False
    cfg.pretrain.epochs_E = 0
    cfg.pretrain.epochs_G = 0

    cfg.main.epochs = 1
    cfg.main.use_gpu_sampling = False
    cfg.main.batch_size = 8
    cfg.main.samples_per_round = 16
    cfg.main.samples_for_distribution = 16
    cfg.main.light_interval = 1
    cfg.main.heavy_interval = 1
    cfg.main.enable_heavy_logging = False

    return cfg


def test_trainer_legacy_summary_contains_epoch_metrics(toy_training_config: TrainingConfig) -> None:
    trainer = Trainer(toy_training_config)

    summary = trainer._run_legacy()  # Characterization test for legacy flow

    assert summary["epochs_requested"] == toy_training_config.main.epochs
    assert summary["epochs_completed"] == toy_training_config.main.epochs
    assert summary["result_dir"]
    epoch_metrics = summary["epoch_metrics"]
    assert len(epoch_metrics) == toy_training_config.main.epochs
    final_metrics = summary["final_epoch_metrics"]
    assert final_metrics["epoch_index"] == toy_training_config.main.epochs - 1
    assert final_metrics["train_loss"] == pytest.approx(final_metrics["loss_estimate"])
    result_path = Path(summary["result_dir"]).resolve()
    assert result_path.exists()
    metrics_path = result_path / "training_curves_epoch_0.png"
    assert metrics_path.exists()


@pytest.mark.parametrize(
    ("use_gpu_sampling", "use_pcd", "activation_sparsity_lambda"),
    product((False, True), (False, True), (0.0, 0.1)),
)
def test_trainer_legacy_updates_every_main_training_mode(
    toy_training_config: TrainingConfig,
    monkeypatch: pytest.MonkeyPatch,
    use_gpu_sampling: bool,
    use_pcd: bool,
    activation_sparsity_lambda: float,
) -> None:
    """Every sampler/loss mode must execute one complete update per batch."""

    cfg = toy_training_config
    cfg.main.use_gpu_sampling = use_gpu_sampling
    cfg.main.use_pcd = use_pcd
    cfg.main.activation_sparsity_lambda = activation_sparsity_lambda
    cfg.main.target_active_units = 1
    cfg.main.use_non_negative = True

    captured_models: list[engine.MultiTemperatureRBM] = []
    model_cls = engine.MultiTemperatureRBM

    class _NegativeInitModel(model_cls):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            with torch.no_grad():
                self.W.fill_(-0.25)
                self.U.fill_(-0.25)
            captured_models.append(self)

    backward_calls: list[torch.Tensor] = []
    original_backward = torch.Tensor.backward
    zero_grad_calls: list[None] = []
    original_zero_grad = engine.optim.AdamW.zero_grad

    def _record_backward(tensor: torch.Tensor, *args, **kwargs) -> None:
        backward_calls.append(tensor.detach())
        original_backward(tensor, *args, **kwargs)

    def _record_zero_grad(optimizer, *args, **kwargs) -> None:
        zero_grad_calls.append(None)
        original_zero_grad(optimizer, *args, **kwargs)

    monkeypatch.setattr(engine, "MultiTemperatureRBM", _NegativeInitModel)
    monkeypatch.setattr(torch.Tensor, "backward", _record_backward)
    monkeypatch.setattr(engine.optim.AdamW, "zero_grad", _record_zero_grad)
    monkeypatch.setattr(engine, "reconstruction_error", lambda *_args, **_kwargs: 0.0)
    monkeypatch.setattr(
        engine,
        "compute_round_wise_recon_and_pl",
        lambda *_args, **_kwargs: (
            {idx: 0.0 for idx in range(3)},
            {idx: 0.0 for idx in range(3)},
        ),
    )
    for plot_name in (
        "plot_training_history",
        "plot_beta_history",
        "plot_rbm_params_stats",
        "plot_round_wise_metrics_history",
    ):
        monkeypatch.setattr(engine, plot_name, lambda *_args, **_kwargs: None)

    summary = Trainer(cfg)._run_legacy()

    assert summary is not None
    result_path = Path(summary["result_dir"]).resolve()
    checkpoint = torch.load(
        result_path / "checkpoint_epoch_0.pth",
        map_location="cpu",
        weights_only=False,
    )
    optimizer_steps = {
        int(state["step"].item())
        for state in checkpoint["optimizer_state_dict"]["state"].values()
        if "step" in state
    }

    assert zero_grad_calls
    assert len(backward_calls) == len(zero_grad_calls)
    assert optimizer_steps == {len(zero_grad_calls)}
    assert checkpoint["scheduler_state_dict"]["last_epoch"] == len(zero_grad_calls)
    assert captured_models
    assert torch.all(captured_models[-1].W >= 0)
    assert torch.all(captured_models[-1].U >= 0)
