from __future__ import annotations

from selex_rbm.preprocess.synthetic import (
    ToyDatasetConfig,
    generate_toy_dataset,
)


def test_generate_toy_dataset(tmp_path, monkeypatch):
    cfg = ToyDatasetConfig(
        rounds=2,
        sequence_length=4,
        alphabet_size=4,
        hidden_units=2,
        samples_per_round=50,
        burn_in=5,
        betas=[1.0, 1.5],
        output_dir=tmp_path,
        device="cpu",
    )

    outputs = generate_toy_dataset(cfg)
    assert len(outputs) == 2
    for path in outputs:
        assert path.exists()
        contents = path.read_text().strip().splitlines()
        assert contents[0] == ",,Aptamer_sequence,read_counts"
