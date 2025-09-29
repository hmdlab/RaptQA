from __future__ import annotations

import torch

from selex_rbm.sampling.config import SampleRunConfig
from selex_rbm.sampling.engine import SamplingEngine


def test_sampling_engine_annealing_mode(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    csv_path = data_dir / "001R.csv"
    csv_path.write_text("Aptamer_sequence,read_counts\nACGU,10\n", encoding="utf-8")

    cfg = SampleRunConfig(
        data_dir=data_dir,
        checkpoint_dir=tmp_path,
        epoch=0,
        sampler_mode="annealing",
        annealing_temperatures=[2.0, 1.0],
        annealing_steps_per_temp=1,
        annealing_burn_in=1,
        num_samples=4,
        top_x=1,
        top_y=1,
    )

    (tmp_path / "checkpoint_epoch_0.pth").write_bytes(b"ckpt")

    rbm = torch.nn.Module()
    rbm.D = 1
    rbm.Q = 4

    def fake_to(self, device):
        return self

    setattr(rbm, "to", fake_to.__get__(rbm, torch.nn.Module))

    def fake_initialise(_path, device):
        model = torch.nn.Module()
        model.D = 1
        model.Q = 4
        model.to = fake_to.__get__(model, torch.nn.Module)
        return "SingleTemperatureRBM", model, 1

    def fake_pick_round(_dir, _beta):
        return 0, csv_path, 0

    def fake_counts(_csv, _target):
        return {"ACGU": 10.0}

    def fake_write_csv(*args, **kwargs):
        pass

    anneal_calls = {}

    def fake_anneal(model, beta_idx, num_samples, schedule, device):
        anneal_calls["args"] = {
            "beta_idx": beta_idx,
            "num_samples": num_samples,
            "schedule": schedule,
        }
        return torch.zeros(num_samples, model.D, model.Q, device=device)

    monkeypatch.setattr("selex_rbm.sampling.engine._load_rbm", fake_initialise)
    monkeypatch.setattr("selex_rbm.sampling.engine._pick_round_file", fake_pick_round)
    monkeypatch.setattr("selex_rbm.sampling.engine._load_mode_length_sequences", fake_counts)
    monkeypatch.setattr("selex_rbm.sampling.engine._write_csv", fake_write_csv)
    monkeypatch.setattr(
        "selex_rbm.sampling.engine.simulated_annealing_samples",
        fake_anneal,
    )

    engine = SamplingEngine(cfg)
    result = engine.run()

    assert result.output_dir.exists()
    assert anneal_calls["args"]["num_samples"] == 4
    assert anneal_calls["args"]["schedule"].temperatures == [2.0, 1.0]
