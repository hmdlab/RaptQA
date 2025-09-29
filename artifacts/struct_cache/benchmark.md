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
