import math
import unittest

import torch
import torch.nn.functional as F

from selex_rbm.models import MultiTemperatureRBM, compute_loss, compute_pseudo_likelihood_incr
from selex_rbm.training.metrics import compute_distribution_metrics, compute_timing_memory


class MetricsTestCase(unittest.TestCase):
    def test_compute_distribution_metrics_balances_probabilities(self) -> None:
        data = torch.tensor([0.0, 2.0, 0.0])
        model = torch.tensor([1.0, 1.0, 0.0])

        metrics = compute_distribution_metrics(data, model)

        self.assertTrue(math.isclose(metrics["L1"], 1.0, rel_tol=1e-6))
        self.assertTrue(math.isclose(metrics["L2"], math.sqrt(0.5), rel_tol=1e-6))
        self.assertTrue(math.isclose(metrics["KL"], math.log(2.0), rel_tol=1e-6))
        self.assertTrue(math.isclose(metrics["JS"], 0.2157615543, rel_tol=1e-6))

    def test_compute_timing_memory_cpu_returns_zero(self) -> None:
        allocated, reserved = compute_timing_memory(torch.device("cpu"))
        self.assertTrue(math.isclose(allocated, 0.0, abs_tol=1e-9))
        self.assertTrue(math.isclose(reserved, 0.0, abs_tol=1e-9))

    def test_pseudo_likelihood_matches_bruteforce_reference(self) -> None:
        torch.manual_seed(1234)

        D = 4
        Q = 3
        hidden_E = 5
        hidden_G = 6
        num_betas = 2

        rbm = MultiTemperatureRBM(
            D=D,
            Q=Q,
            hidden_units=hidden_E,
            num_betas=num_betas,
            hidden_units_g=hidden_G,
            l1_square_lambda=0.0,
            beta_reg_lambda=0.0,
            l1_lambda=0.0,
            diversity_lambda=0.0,
            use_non_negative=False,
        )

        B = 3
        v_indices = torch.randint(Q, (B, D))
        v = F.one_hot(v_indices, num_classes=Q).float().view(B, D * Q)
        beta_idx = torch.randint(num_betas, (B,))

        bruteforce = self._bruteforce_pseudo_likelihood(rbm, v, beta_idx)
        chunked = compute_pseudo_likelihood_incr(rbm, v, beta_idx, reduction="none")

        self.assertTrue(torch.allclose(chunked, bruteforce, atol=1e-6, rtol=1e-6))

        chunked_small = compute_pseudo_likelihood_incr(
            rbm, v, beta_idx, chunk_size=2, reduction="none"
        )
        self.assertTrue(torch.allclose(chunked_small, bruteforce, atol=1e-6, rtol=1e-6))

        mean_val = compute_pseudo_likelihood_incr(rbm, v, beta_idx, reduction="mean")
        sum_val = compute_pseudo_likelihood_incr(rbm, v, beta_idx, reduction="sum")
        mean_chunked = compute_pseudo_likelihood_incr(
            rbm, v, beta_idx, reduction="mean", chunk_size=2
        )
        sum_chunked = compute_pseudo_likelihood_incr(
            rbm, v, beta_idx, reduction="sum", chunk_size=2
        )
        self.assertTrue(torch.isclose(mean_val, bruteforce.mean(), atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.isclose(sum_val, bruteforce.sum(), atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.isclose(mean_chunked, bruteforce.mean(), atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.isclose(sum_chunked, bruteforce.sum(), atol=1e-6, rtol=1e-6))

        v_neg = v.clone()
        loss_mean, _, pl_val = compute_loss(
            rbm,
            v,
            beta_idx,
            v_neg,
            beta_idx,
            return_metrics=True,
            pl_chunk_size=2,
        )
        self.assertTrue(torch.isclose(pl_val, bruteforce.mean(), atol=1e-6, rtol=1e-6))

    @staticmethod
    def _bruteforce_pseudo_likelihood(
        rbm: MultiTemperatureRBM, v: torch.Tensor, beta_idx: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            B = v.size(0)
            D = rbm.D
            Q = rbm.Q
            v3d = v.view(B, D, Q)
            results = torch.empty(B, device=v.device, dtype=v.dtype)

            for b in range(B):
                logp_terms = []
                for site in range(D):
                    energies = []
                    for q in range(Q):
                        v_mod = v3d[b].clone()
                        if v_mod[site, q] != 1.0:
                            vec = torch.zeros(Q, device=v.device)
                            vec[q] = 1.0
                            v_mod[site] = vec
                        v_flat = v_mod.view(1, D * Q)
                        energy = rbm.free_energy(v_flat, beta_idx[b : b + 1])
                        energies.append((-energy).view(-1))
                    energy_tensor = torch.cat(energies, dim=0)
                    logprob = torch.log_softmax(energy_tensor, dim=0)
                    true_idx = v3d[b, site].argmax()
                    logp_terms.append(logprob[true_idx])
                results[b] = -torch.stack(logp_terms).mean()

            return results


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
