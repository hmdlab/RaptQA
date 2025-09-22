import tempfile
import unittest

from selex_rbm.training.plots import plot_distribution_metrics_history


class PlotHelpersTestCase(unittest.TestCase):
    def test_distribution_metrics_history_plot_created(self) -> None:
        history = {
            0: [
                {"L1": 0.1, "L2": 0.2, "KL": 0.05, "JS": 0.01},
                {"L1": 0.2, "L2": 0.25, "KL": 0.08, "JS": 0.015},
            ]
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = f"{tmpdir}/metrics.png"
            plot_distribution_metrics_history(history, [0, 1], out_path)

            with open(out_path, "rb") as fp:
                content = fp.read()
            self.assertGreater(len(content), 0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
