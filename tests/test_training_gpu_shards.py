import shutil
import unittest
from pathlib import Path

import torch

from selex_rbm.config import load_training_config
from selex_rbm.training.engine import Trainer


class TestGpuBufferShardIntegration(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device required")
    def test_trainer_runs_with_buffer_shards_on_gpu(self) -> None:
        cfg = load_training_config(str(Path("config/tests/toy_smoke.toml")))

        cfg.runtime.device = "cuda:0"
        cfg.runtime.resume = False
        cfg.runtime.save_config_copy = False

        cfg.pretrain.enable_E = False
        cfg.pretrain.enable_G = False
        cfg.pretrain.epochs_E = 0
        cfg.pretrain.epochs_G = 0

        main = cfg.main
        main.epochs = 1
        main.light_interval = 1
        main.heavy_interval = 100
        main.enable_heavy_logging = False
        main.use_gpu_sampling = True
        main.recycle_gpu_sampling_caches = True
        main.recycle_buffer_shards = True

        data_dir = Path(cfg.data.data_dir)
        before = {p.resolve() for p in data_dir.glob("Result_*") if p.is_dir()}

        trainer = Trainer(cfg)
        trainer.run()

        after = {p.resolve() for p in data_dir.glob("Result_*") if p.is_dir()}
        created = sorted(after - before)
        for path in created:
            shutil.rmtree(path, ignore_errors=True)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
