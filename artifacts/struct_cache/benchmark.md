# Structural Feature Benchmarks

## 2025-09-29 – Toy Dataset (service stub, thread backend)
- Config: `config/tests/toy_smoke.toml`
- Command (struct ON):
  `PYTHONPATH=. python scripts/performance/struct_feature_benchmark.py --config config/tests/toy_smoke.toml --output artifacts/struct_cache/benchmarks/toy_struct_on.json --struct-parallel-backend thread --struct-parallel-workers 2`
  - Enabled Blocks: sequence, per_base, msa
  - Visible Dim: 91
  - Sequence Length: 10
  - Elapsed Seconds: 0.887 s (cache hit)
- Command (struct OFF):
  `PYTHONPATH=. python scripts/performance/struct_feature_benchmark.py --config config/tests/toy_smoke.toml --output artifacts/struct_cache/benchmarks/toy_struct_off.json --struct-features ""`
  - Enabled Blocks: none
  - Visible Dim: 40
  - Elapsed Seconds: 0.272 s

Both runs rely on the stubbed structural-feature builders shipped in `tests/fixtures/struct_feature_stubs.py`. Replace these measurements with real external-tool benchmarks once RNAfold/CapR/LocARNA binaries are wired into the pipeline; retain ON vs OFF deltas for regression tracking, and expand with RAPT3 timings per migration plan step 5.

## 2025-09-29 – RAPT3 Dataset (reference config)
- Config: `config/reference/rapt3_main_200.toml`
- Commands:
  - Struct ON: `/usr/bin/time -v env PATH="$HOME/local/capr/bin:$HOME/local/rnaclust/bin:$PATH" SELEX_RBM_STRUCT_FEATURE_STRICT=1 python -m selex_rbm.cli.train --config config/reference/rapt3_main_200.toml --struct-features sequence,per-base,msa --struct-cache-root artifacts/struct_cache/rapt3/cache --no-config-copy`
  - Struct OFF: `/usr/bin/time -v env PATH="$HOME/local/capr/bin:$HOME/local/rnaclust/bin:$PATH" SELEX_RBM_STRUCT_FEATURE_STRICT=1 python -m selex_rbm.cli.train --config config/reference/rapt3_main_200.toml --struct-features "" --struct-cache-root artifacts/struct_cache/rapt3/cache --no-config-copy`
- Timing summary (`artifacts/struct_cache/rapt3/benchmarks/20250929/summary.json`):
  - Struct ON: elapsed **1:08.27**, max RSS **1.80 GB**, user time **69.5 s**
  - Struct OFF: elapsed **1:00.50**, max RSS **1.78 GB**, user time **62.4 s**
- Notes: these runs execute the legacy trainer (200 epochs) and record end-to-end runtime impact of enabling struct features before the service-based pipeline is fully integrated. Service-mode smoke timing (10-epoch characterization) is captured separately as `train_struct_on_services` for quick regression checks.
