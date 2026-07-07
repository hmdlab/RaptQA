from pathlib import Path

from selex_rbm.sampling.config import SampleRunConfig
from selex_rbm.sampling.engine import _resolve_checkpoint_path


def _make_cfg(root: Path, *, data_dir: Path, epoch: int) -> SampleRunConfig:
    return SampleRunConfig(
        data_dir=data_dir,
        checkpoint_dir=root,
        epoch=epoch,
        beta_index=-1,
        num_samples=100,
        top_x=10,
        top_y=5,
        burn_in=10,
    )


def test_resolve_checkpoint_exact_match(tmp_path):
    ckpt_root = tmp_path / "RAPT3" / "Result"
    ckpt_root.mkdir(parents=True)
    target = ckpt_root / "checkpoint_epoch_150.pth"
    target.write_bytes(b"dummy")
    cfg = _make_cfg(ckpt_root, data_dir=tmp_path, epoch=150)

    resolved = _resolve_checkpoint_path(cfg)

    assert resolved == target


def test_resolve_checkpoint_fallback_to_data_dir(tmp_path, capsys):
    raw_root = tmp_path / "RAPT3" / "Result_raw"
    raw_root.mkdir(parents=True)

    data_counts = tmp_path / "data" / "RAPT3" / "processed" / "counts"
    counts_result = data_counts / raw_root.name
    counts_result.mkdir(parents=True)
    fallback = counts_result / "checkpoint_epoch_199999.pth"
    fallback.write_bytes(b"fallback")

    cfg = _make_cfg(raw_root, data_dir=data_counts, epoch=200000)

    resolved = _resolve_checkpoint_path(cfg)

    assert resolved == fallback
    captured = capsys.readouterr()
    assert "checkpoint_epoch_200000.pth not found" in captured.err
    assert "checkpoint_epoch_199999.pth" in captured.err


def test_resolve_checkpoint_fallback_processed_counts(tmp_path, capsys):
    data_root = tmp_path / "RAPT3"
    raw_root = data_root / "Result_raw"
    raw_root.mkdir(parents=True)

    processed = data_root / "processed" / "counts" / raw_root.name
    processed.mkdir(parents=True)
    fallback = processed / "checkpoint_epoch_199999.pth"
    fallback.write_bytes(b"fallback")

    cfg = _make_cfg(raw_root, data_dir=data_root, epoch=200000)

    resolved = _resolve_checkpoint_path(cfg)

    assert resolved == fallback
    captured = capsys.readouterr()
    assert "checkpoint_epoch_200000.pth not found" in captured.err


def test_resolve_checkpoint_picks_highest_available(tmp_path, capsys):
    raw_root = tmp_path / "Result"
    raw_root.mkdir(parents=True)
    (raw_root / "checkpoint_epoch_10.pth").write_bytes(b"10")
    (raw_root / "checkpoint_epoch_50.pth").write_bytes(b"50")

    cfg = _make_cfg(raw_root, data_dir=tmp_path, epoch=5)

    resolved = _resolve_checkpoint_path(cfg)

    assert resolved == raw_root / "checkpoint_epoch_10.pth"
    captured = capsys.readouterr()
    assert "checkpoint_epoch_5.pth not found" in captured.err
