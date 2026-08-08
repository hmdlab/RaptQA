from __future__ import annotations

import torch

from selex_rbm.training.services.orchestrator import _infer_hidden_factors


def test_infer_hidden_factors_from_filename(tmp_path) -> None:
    checkpoint = tmp_path / "single_beta_epoch_3_hE7_hG9.pth"
    checkpoint.write_text("")

    hidden_e, hidden_g = _infer_hidden_factors(checkpoint)
    assert hidden_e == 7
    assert hidden_g == 9


def test_infer_hidden_factors_from_state_shapes(tmp_path) -> None:
    checkpoint = tmp_path / "shape_checkpoint.pth"
    state = {
        "model_state_dict": {
            "W": torch.zeros((10, 4, 40)),
            "U": torch.zeros((10, 4, 20)),
        }
    }
    torch.save(state, checkpoint)

    hidden_e, hidden_g = _infer_hidden_factors(checkpoint)
    assert hidden_e == 4
    assert hidden_g == 2


def test_infer_hidden_factors_handles_transposed_weights(tmp_path) -> None:
    checkpoint = tmp_path / "transposed_checkpoint.pth"
    state = {
        "state_dict": {
            "W": torch.zeros((160, 40)),
        }
    }
    torch.save(state, checkpoint)

    hidden_e, hidden_g = _infer_hidden_factors(checkpoint)
    assert hidden_e == 4
    assert hidden_g is None
