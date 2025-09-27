import torch

from selex_rbm.training.reporting import (
    print_top_n_patterns,
    print_top_n_patterns_by_model,
)


def test_print_top_n_patterns_returns_entries(tmp_path):
    data_vec = torch.tensor([3.0, 1.0, 0.5])
    model_vec = torch.tensor([2.0, 2.0, 1.0])
    id_to_seq = ["SEQ0", "SEQ1", "SEQ2"]
    out_file = tmp_path / "report.txt"

    entries = print_top_n_patterns(data_vec, model_vec, id_to_seq, top_n=2, out_file=str(out_file))

    assert len(entries) == 2
    content = out_file.read_text()
    assert "SEQ0" in content and "SEQ1" in content
    assert "Top 2 by Data" in content


def test_print_top_n_patterns_by_model_returns_entries(tmp_path):
    model_vec = torch.tensor([0.0, 2.0, 4.0])
    data_vec = torch.tensor([1.0, 1.5, 0.2])
    id_to_seq = ["SEQ0", "SEQ1", "SEQ2"]
    out_file = tmp_path / "report_model.txt"

    entries = print_top_n_patterns_by_model(
        model_vec, data_vec, id_to_seq, top_n=2, out_file=str(out_file)
    )

    assert len(entries) == 2
    content = out_file.read_text()
    assert "SEQ2" in content and "SEQ1" in content
    assert "Top 2 by Model" in content

