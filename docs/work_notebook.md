# Work Notebook – 2025-09-25

## Current State Snapshot
- Latest commits document and benchmark the streaming pseudo-likelihood optimisation (reserved VRAM ≈1.01 GiB, 10-epoch runs ≈0.523 s/epoch).
- `scripts/benchmark_pseudo_likelihood.py` produces runtime comparisons; results stored under `docs/benchmarks/2025-09-25_*.json`.
- Pre-train終了後に `torch.cuda.empty_cache()` を追加し、本フェーズ前のGPUキャッシュを解放。

## Next Candidate Tasks
1. **Benchmark sweeps**: broaden `scripts/benchmark_pseudo_likelihood.py` to try alternate chunk granularities / batch sizes and record throughput vs memory so the sweet spot for production can be chosen.
2. **Docs / config guidance**: update README / config comments explaining that heavy pseudo-likelihood diagnostics consume considerable VRAM, and outline when to disable them or use smaller top_k values.
3. **mypy cleanup**: resolve the outstanding typing issues in `selex_rbm/qubo/config.py` and `selex_rbm/qubo/solvers.py` so `mypy` passes without ignores.

> After resetting the chat, resume from these tasks to continue Phase 4 performance hardening.

