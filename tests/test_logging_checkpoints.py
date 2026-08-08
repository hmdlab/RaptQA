from __future__ import annotations

from datetime import datetime, timedelta

from selex_rbm.logging.checkpoints import (
    CheckpointQueryConfig,
    find_latest_checkpoints,
)


def test_find_latest_checkpoints(tmp_path):
    import os

    base = tmp_path
    (base / "Result_A").mkdir()
    (base / "Result_B").mkdir()

    ckpt_a1 = base / "Result_A" / "checkpoint_epoch_1.pth"
    ckpt_a2 = base / "Result_A" / "checkpoint_epoch_5.pth"
    ckpt_b1 = base / "Result_B" / "checkpoint_epoch_2.pth"

    ckpt_a1.write_text("dummy")
    ckpt_a2.write_text("dummy")
    ckpt_b1.write_text("dummy")

    now = datetime.now()
    os.utime(ckpt_a1, (now.timestamp() - 500, now.timestamp() - 500))
    os.utime(ckpt_a2, (now.timestamp() - 100, now.timestamp() - 100))
    os.utime(ckpt_b1, (now.timestamp() - 50, now.timestamp() - 50))

    cfg = CheckpointQueryConfig(
        data_dir=base,
        start_time=now - timedelta(seconds=200),
        end_time=now,
    )

    hits = find_latest_checkpoints(cfg)
    assert len(hits) == 2
    epochs = {hit.epoch for hit in hits}
    assert epochs == {5, 2}
