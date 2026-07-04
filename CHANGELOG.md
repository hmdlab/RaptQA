# Changelog

## [0.3.0] - 2025-10-05 (planned)
### Added
- Modular CLI entry points (`selex_rbm.cli.{train,eval,sample,qubo}`) with parity to legacy scripts.
- GPU sampling cache recycling toggle (`main.recycle_gpu_sampling_caches`) plus persistent buffer shard manager with automated CPU fallback.
- Scheduled GPU smoke workflow (`.github/workflows/gpu-smoke.yml`) that runs the RAPT3 VRAM probe twice weekly and uploads artefacts.
- Config catalog split into `config/reference/`, `config/tests/`, and `config/templates/` with fully commented options for onboarding.

### Changed
- Simulated QUBO solver defaults to GPU-first auto device selection (`simulation_device = "auto"`) while preserving CPU fallback.
- RapidFuzz Levenshtein annotation now streams per-chunk via `SELEX_RBM_QUBO_CDIST_CHUNK`, reducing peak memory during QUBO analysis.
- Packaging workflow documented end-to-end, including checksum capture and `.venv_release` smoke validation.

### Deprecated / Removed
- `selex_rbm.legacy` namespace and `scripts/legacy/*` wrappers scheduled for removal in v0.3.0; warnings now cite the 2025-10-05 cutoff.

### Fixed
- Corrected the chunked counts builder to produce a stable index map that matches the shared counts tensor helper when VRAM guard chunking is enabled.
- Nightly retention now computes the retention window using date-only semantics (midnight cutoff), preventing same-day directories (e.g., `YYYYMMDD_*`) from being incorrectly marked as expired due to time-of-day differences. Covered by `tests/scripts/test_nightly_retention.py` (2025-10-02).

### Documentation
- README, developer guide, development plan, and release notes refreshed to reflect modular CLIs, GPU memory guidance, and regression cadence.
- New GPU CI integration guide (`docs/ci_gpu_smoke.md`) with installation hints, manual dry run, and workflow example.
- Reworked onboarding docs (`README.md`, `docs/README.md`) to present the full preprocess→train→eval→QUBO pipeline for new users.

### Validation & Tooling
- Recorded parity benchmarks for RAPT3 training, heavy logging diagnostics, and QUBO simulators (artefacts under `docs/performance_notes.md` and `docs/memory_probes/`).
- Distribution smoke rehearsal succeeded with Torch 2.4.0 (CPU) and wheel install validation logs stored in `artifacts/release/0.3.0/`.

---
Past releases are tracked in the historical repository and will be migrated here as part of the post-v0.3.0 documentation effort.
### Performance
- QUBO novelty scoring now uses chunked RapidFuzz `process.cdist` under the
  hood, controlled by `SELEX_RBM_QUBO_CDIST_CHUNK` (default 2048). Semantics are
  unchanged and covered by new tests (`tests/analysis/test_qubo_novelty_scores.py`).
