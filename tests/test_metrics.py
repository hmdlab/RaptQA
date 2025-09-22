import math
import unittest

import torch

from selex_rbm.training.metrics import compute_distribution_metrics, compute_timing_memory


class MetricsTestCase(unittest.TestCase):
    def test_compute_distribution_metrics_balances_probabilities(self) -> None:
        data = torch.tensor([0.0, 2.0, 0.0])
        model = torch.tensor([1.0, 1.0, 0.0])

        metrics = compute_distribution_metrics(data, model)

        self.assertTrue(math.isclose(metrics["L1"], 1.0, rel_tol=1e-6))
        self.assertTrue(math.isclose(metrics["L2"], math.sqrt(0.5), rel_tol=1e-6))
        self.assertTrue(
            math.isclose(metrics["KL"], math.log(2.0), rel_tol=1e-6)
        )
        self.assertTrue(
            math.isclose(metrics["JS"], 0.2157615543, rel_tol=1e-6)
        )

    def test_compute_timing_memory_cpu_returns_zero(self) -> None:
        allocated, reserved = compute_timing_memory(torch.device("cpu"))
        self.assertTrue(math.isclose(allocated, 0.0, abs_tol=1e-9))
        self.assertTrue(math.isclose(reserved, 0.0, abs_tol=1e-9))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
