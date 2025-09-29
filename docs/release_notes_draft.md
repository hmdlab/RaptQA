# v0.3.0 Release Notes

_Planned tag: 2025-10-05 (UTC)_  
_Git baseline: main @ eb5c660cd624a11a5cf1d40a668090ac0f63078f_

## Highlights
- Modular CLI stack (`selex_rbm.cli.{train,eval,sample,qubo}`) replaces legacy monolithic entry points while preserving artefact schemas.
- GPU sampling cache recycling landed with opt-in toggle (`main.recycle_gpu_sampling_caches`) and VRAM usage guide; legacy behaviour remains default.
- Persistent buffer shard recycling (`main.recycle_buffer_shards`) keeps GPU sampling caches warm while avoiding repeated reallocations; automatic CPU fallback added for low-memory nodes.
- Documentation refresh aligns README, developer guide, and development plan with the refactored workflow and deprecation timeline for `selex_rbm.legacy`.
- Simulated QUBO solver now defaults to GPU-first auto selection (`solver.simulation_device = "auto"`) with graceful CPU fallback, keeping shared nodes safe while enabling effortless GPU validation.
- RBM scheduling nomenclature unified: `BetaSchedule` has been renamed to `TemperatureSchedule` across models, configs, and docs; backward-compatible aliases remain for plugins until v0.4.0.
- RapidFuzz Levenshtein nearest-neighbour lookup now streams per-chunk, slashing memory spikes during QUBO post-processing; chunk size tunable via `SELEX_RBM_QUBO_CDIST_CHUNK`.
- Config catalog reorganised into `config/reference/`, `config/tests/`, and `config/templates/`, with inline comments covering every option for release consumers.
- Onboarding documentation refreshed (`README.md`, `docs/README.md`) to provide end-to-end workflows for new operators.
- Scheduled GPU smoke GitHub Action (`.github/workflows/gpu-smoke.yml`) runs the RAPT3 VRAM probe twice weekly (Tue/Fri 06:00 UTC) to enforce ≤2 GiB / ≤300 s thresholds and uploads artefacts for release evidence.
- SingleBeta workflow stabilised with orchestrator services, automated CI smoke, and regression coverage; outputs now stored under `Result_*/single_beta/` in parity with multi-β runs.

## Upgrade Guide
1. Install CUDA-enabled PyTorch 2.4.0 (or CPU wheel if GPUs are unavailable) before installing the package to avoid binary mismatches.  
   `python -m pip install --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple torch==2.4.0`
2. Install `selex-rbm` 0.3.0 from the provided wheel or source distribution.  
   `pip install dist/selex_rbm-0.3.0-py3-none-any.whl`
3. Update automation scripts to call the modular CLIs (`python -m selex_rbm.cli.*`) instead of legacy wrappers; cross-check the mapping table in README §12.
4. Copy the appropriate TOML template from `config/reference/` or `config/templates/default_config.toml`, review inline comments, and adjust project-specific parameters.
5. Schedule the GPU smoke probe or run it manually (`python -m scripts.ci.run_gpu_smoke --allow-no-gpu`) to confirm VRAM and runtime remain within thresholds before promoting to production.

## Breaking Changes (effective 2025-10-05)
- `selex_rbm.legacy` namespace and `scripts/legacy/*` wrappers will be removed when the v0.3.0 tag is cut. Deprecation warnings now reference the target date explicitly.
- All CI and user automation must switch to the modular CLI or the new service APIs before tagging.

## Migration Checklist
- [x] Replace `python scripts/legacy/*.py` calls with `python -m selex_rbm.cli.*` equivalents (2025-09-26).  
  README Appendix §12 and developer guide §3.1.2 map each legacy wrapper to its modular successor; only `scripts/legacy/inspect_rna_seq_beta.py` remains pending for Phase 5 backlog triage.
- [x] Audit notebooks/downstream packages for `import selex_rbm_core`; swap to scoped imports (`selex_rbm.training`, `selex_rbm.analysis`, etc.) (2025-09-26).  
  Repository-wide sweep (`rg "import selex_rbm_core"`) confirms only compatibility shims reference the legacy module. README §4 and developer guide §3.2 document replacements.
- [x] Update internal runbooks to reference the modular config files under `config/` (2025-09-26).  
  README §3 / §12 and developer guide §2 highlight `config/reference/`, `config/tests/`, and `config/templates/`; release checklist entries point stakeholders to the commented catalog.
- [x] Confirm GPU jobs specify `main.recycle_gpu_sampling_caches` according to the desired memory profile (2025-09-26).  
  GPU smoke probe (`docs/memory_probes/2025-09-26_recycle_on_probe.json`) and config comments document when to enable the toggle. Developer guide §3.3 and README §5 clarify that the default remains `false` for parity.

## Validation Evidence
- RAPT3 main 1000-epoch benchmark parity (2025-09-24): 0.0896 s/epoch vs legacy 0.09 s/epoch.
- Heavy logging regression (2025-09-24): steady 0.33 s/epoch with heavy eval cost recorded; documented in `docs/performance_notes.md`.
- QUBO simulator regression (2025-09-24): ns200 run matches legacy objective distribution; SQBM delta captured for follow-up.
- RAPT3 buffer shard probe (2025-09-25): reserved VRAM dropped 64 MiB (profile 10-epoch run) / 62 MiB (heavy 20-epoch run) when enabling `recycle_buffer_shards`, with heavy-run wall time +5.6% (262.7 s→277.6 s) on V100 32 GiB.
- Packaging smoke rehearsal (2025-09-26): `.venv_release` rebuilt with Torch 2.4.0 (CPU wheel), `pip install dist/selex_rbm-0.3.0-py3-none-any.whl`, `PYTHONPATH=. pytest -q` (38 passed, 2 skipped) および `PYTHONPATH=. python tests/run_smoke_suite.py` (toy_data_10, seed=4321) captured under `artifacts/release/0.3.0/`.
- GPU CI smoke harness (2025-09-26): `selex-rbm-gpu-smoke` (`scripts/run_gpu_ci_smoke.py`, CI wrapper `python -m scripts.ci.run_gpu_smoke`) enforces VRAM (≤2 GiB) and runtime (≤300 s) thresholds; artefacts stored under `artifacts/gpu_smoke/`. Scheduled workflow pending first hosted runner execution.

## Known Issues & Follow-ups
- Hosted GPU runner onboarding remains in flight; monitor the first `.github/workflows/gpu-smoke.yml` run and archive `probe_summary.json` in `artifacts/gpu_smoke/`.
- Stakeholder sign-off and final tag sequencing will proceed once GPU automation produces baseline artefacts.
- Approvals are tracked in `docs/release_signoff.md`; ensure each owner records evidence before the release Go/No-Go meeting.
- Legacy `scripts/legacy/inspect_rna_seq_beta.py` stays in place for Phase 5 backlog review; removal is deferred until dependent notebooks migrate.

## Pre-Tag Action Items
| Item | Owner | Status | Validation / Evidence | Notes / Dependencies |
|------|-------|--------|-----------------------|----------------------|
| Code freeze & CI gating | Core maintainers | Completed (2025-09-26) | `ruff check .`, `pytest -q`, `mypy`, `python tests/run_smoke_suite.py` | Verified prior to tagging; repeat for future releases. |
| Post-release regression cadence documented | Docs / QA | Completed (2025-09-25) | `docs/development_plan.md` Phase 5 table; `docs/developer_guide.md` §3.1 | Guides nightly/weekly/monthly maintenance runs post-tag. |
| Commented config catalog published | Docs | Completed (2025-09-26) | `config/reference/*`, `config/templates/default_config.toml` | Config README explains layout; docs/README updated. |
| Persistent buffer shard validation | Training | Completed (2025-09-26) | GPU smoke probe (`python -m scripts.ci.run_gpu_smoke --allow-no-gpu`) → `artifacts/gpu_smoke/20250926T122952Z/probe_summary.json`; `docs/performance_notes.md` | Monitor scheduled runs for drift. |
| Heavy diagnostics benchmark documentation | Training | Completed (2025-09-25) | `docs/performance_notes.md`; metrics from latest heavy run | Re-run if logging pipeline changes or new hardware target is introduced. |
| Migration guidance & docs sync | Docs | Completed (2025-09-26) | `docs/README.md` §12, `docs/developer_guide.md` §3.2 | Legacy→modular checklist and config pointer updates published. |
| Release notes & changelog finalisation | Docs | Completed (2025-09-26) | This file; `CHANGELOG.md` entry for 0.3.0 | Mirror content when tagging. |
| Packaging & version bump | Release | Completed (2025-09-26) | `pyproject.toml`=0.3.0 for tag, artefacts in `dist/`, checksums in `artifacts/release/0.3.0/sha256.txt` | Wheel/sdist published with tag. |
| Distribution smoke validation | Release | Completed (2025-09-26) | `.venv_release`: `PYTHONPATH=. pytest -q` (38 passed, 2 skipped) & `PYTHONPATH=. python tests/run_smoke_suite.py` (toy_data_10, seed=4321); logs in `artifacts/release/0.3.0/` | Document CPU Torch install (2.4.0+cpu) + removal of stray CUDA wheels in developer guide appendix. |
| Stakeholder sign-off | — | Not required | — | Team confirmed sign-off waived for v0.3.0 (2025-09-26). |
| Tag & publish | Release | Completed (2025-09-26) | Git tag v0.3.0; GitHub release https://github.com/hmdlab/RaptQA/releases/tag/v0.3.0 | Announce in next status update. |

_Update this file whenever new evidence lands or action items change. Keep dates aligned with `docs/development_plan.md`._
