# Training & Evaluation Hotspot Inventory (2025-09-26)

This note captures current high-complexity modules ahead of Objective A/B refactors. It evidences
why service modularisation and shared helpers are required, and will be referenced by the Training
Services RFC due 2025-10-03.

## Summary Table

| Module | LOC | Functions | Classes | Key Responsibilities | Immediate Risks |
|--------|----:|----------:|--------:|----------------------|-----------------|
| `selex_rbm/training/engine.py` | 2011 | 6 | 1 | Monolithic training orchestration, checkpoint lifecycle, evaluation hooks, logging, CLI wiring. | Hard to reason about control flow; GPU/CPU path toggles interleaved with metrics; frequent merge conflicts. |
| `selex_rbm/training/sampling.py` | 528 | 13 | 3 | Gibbs/CD sampling utilities across CPU/GPU, negative phase batching, cache recycling. | Duplicated sampler logic vs evaluation; VRAM heuristics are embedded rather than configurable. |
| `selex_rbm/training/metrics.py` | 340 | 10 | 0 | Free-energy probes, divergence metrics, sparsity penalties, timing capture. | Mixed BetaPotts/SingleBeta APIs; repeated random data generation (now centralised). |
| `selex_rbm/training/plots.py` | 624 | 10 | 0 | Matplotlib export for diagnostics, history charts, energy profiles. | Slow imports and GPU-only assumptions intertwined with plotting defaults. |
| `selex_rbm/models.py` | 641 | 31 | 3 | RBM model classes, shared forward routines, collapse helpers. | Cross-cutting concerns (sampling, AIS, naming) coupled; rename debt (MultiTemperatureRBM). |
| `selex_rbm/eval/engine.py` | 792 | 9 | 2 | Evaluation pipeline (metrics aggregation, weighting, reports). | Shares logic with training engine (recon/pseudo stats) but reimplements helpers; difficult to modify without regressions. |
| `selex_rbm/eval/metrics.py` | 561 | 21 | 3 | Statistical tests, AIS estimators, collapse helpers, weighted stats. | Heavy duplication with legacy eval and training metrics; AIS path mixes sampler init with math utilities. |

## Observations

1. **Control-flow sprawl:** Training engine coordinates configuration loading, dataset construction,
   checkpointing, metric computation, and reporting inside a single 2k LOC file. The lack of
   boundaries makes it impossible to unit-test orchestration fragments without full CLI entry.
2. **Sampler duplication:** Training and evaluation both implement Gibbs sampling entry points,
   beta indexing, and VRAM heuristics separately. Objective C should relocate these into a shared
   service consumed by both workflows.
3. **Metrics overlap:** After the shared random one-hot helper extraction, remaining duplication
   centres on reconstruction/pseudo likelihood wrappers and AIS utilities. Consolidating them behind
   `training.services.metrics` will reduce drift.
4. **Naming debt:** `SingleTemperatureRBM` vs `MultiTemperatureRBM` historically diverged on shared logic.
   _Update (2025-09-28)_: `_BaseRBM` now centralises the shared contract and `TemperatureSchedule`
   replaces the legacy `BetaSchedule` name (backed by a compatibility alias) so future schedule
   implementations can evolve independently of the main classes.

## Proposed Decomposition (Objective A Alignment)

- **`DatasetService`** (`dataset.py`): isolate dataset/TOML resolution, data loaders, augmentation.
- **`SamplerService`** (`sampler.py`): manage Gibbs/CD configuration, VRAM thresholds, cache reuse.
- **`PretrainService`** (`pretrain.py`): encapsulate optional pretraining loops and checkpoint staging.
- **`MainLoopService`** (`main_loop.py`): drive epochs/rounds, call sampler/metrics, coordinate
  logging and hooks.
- **`DiagnosticsService`** (`diagnostics.py`): aggregate metrics, produce reports/plots, emit alerts.

Each service will expose an interface that the orchestrator toggles via feature flag, ensuring
parity against the existing engine while we carve pieces out incrementally.

## Next Actions

1. Draft the Training Services RFC (due 2025-10-03) incorporating this inventory and decomposition.
2. Prototype `dataset.py` / `sampler.py` scaffolds with dependency injections for loaders and models.
3. Mirror the approach for evaluation (`eval.services.*`) so Objective B can share helpers without
   copying logic.
4. Schedule RAPT3 short-run validation (≤50 epochs) once sampler service integration begins.
