# v0.3.0 Release Notes (Draft)

_Last updated: 2025-09-26_

## Highlights
- Modular CLI stack (`selex_rbm.cli.{train,eval,sample,qubo}`) replaces legacy monolithic entry points while preserving artefact schemas.
- GPU sampling cache recycling landed with opt-in toggle (`main.recycle_gpu_sampling_caches`) and VRAM usage guide; legacy behaviour remains default.
- Persistent buffer shard recycling (`main.recycle_buffer_shards`) keeps GPU sampling caches warm while avoiding repeated reallocations; automatic CPU fallback added for low-memory nodes.
- Documentation refresh aligns README, developer guide, and development plan with the refactored workflow and deprecation timeline for `selex_rbm.legacy`.
- Simulated QUBO solver now defaults to GPU-first auto selection (`solver.simulation_device = "auto"`) with graceful CPU fallback, keeping shared nodes safe while enabling effortless GPU validation.
- RapidFuzz Levenshtein nearest-neighbour lookup now streams per-chunk, slashing memory spikes during QUBO post-processing; chunk size tunable via `SELEX_RBM_QUBO_CDIST_CHUNK`.
- Config catalog reorganised into `config/reference/`, `config/tests/`, and `config/templates/`, with inline comments covering every option for release consumers.
- Scheduled GPU smoke GitHub Action (`.github/workflows/gpu-smoke.yml`) runs the RAPT3 VRAM probe twice weekly to enforce ≤2 GiB / ≤300 s thresholds and uploads artefacts for release evidence.

## Breaking Changes (Effective 2025-10-05)
- `selex_rbm.legacy` namespace and `scripts/legacy/*` wrappers will be removed in the v0.3.0 tag. Deprecation warnings now reference the target date explicitly.
- All CI and user automation must switch to the modular CLI or the new service APIs before tagging.

## Migration Checklist
- [x] Replace `python scripts/legacy/*.py` calls with `python -m selex_rbm.cli.*` equivalents. (2025-09-26)
  - README Appendix §12 now maps each legacy wrapper to its modular CLI or scripted successor; developer guide §3.1.2 mirrors the table. Only `scripts/legacy/inspect_rna_seq_beta.py` remains intentionally legacy pending Phase 5 backlog.
- [x] Audit notebooks and downstream packages for `import selex_rbm_core`; swap to scoped imports (`selex_rbm.training`, `selex_rbm.analysis`, etc.). (2025-09-26)
  - Repository-wide sweep (`rg "import selex_rbm_core"`) confirms only compatibility shims reference the legacy module. README §4 and developer guide §3.2 document the scoped import replacements.
- [x] Update internal runbooks to reference the modular config files under `config/`. (2025-09-26)
  - README §3 / §12 and developer guide §2 highlight `config/reference/`, `config/tests/`, and `config/templates/`; release checklist entries now point stakeholders to the commented catalog.
- [x] Confirm GPU jobs specify `main.recycle_gpu_sampling_caches` according to the desired memory profile (see `docs/developer_guide.md` "GPU メモリ運用メモ"). (2025-09-26)
  - GPU smoke probe (`docs/memory_probes/2025-09-26_recycle_on_probe.json`) and config comments describe when to enable the toggle. Developer guide §3.3 and README §5 caution that the default remains `false` for parity.

## Validation Evidence (to date)
- RAPT3 main 1000-epoch benchmark parity (2025-09-24): 0.0896 s/epoch vs legacy 0.09 s/epoch.
- Heavy logging regression (2025-09-24): steady 0.33 s/epoch with heavy eval cost recorded; documented in `docs/performance_notes.md`.
- QUBO simulator regression (2025-09-24): ns200 run matches legacy objective distribution; SQBM delta captured for follow-up.
- RAPT3 buffer shard probe (2025-09-25): reserved VRAM dropped 64 MiB (profile 10-epoch run) / 62 MiB (heavy 20-epoch run) when enabling `recycle_buffer_shards`, with heavy-run wall time +5.6% (262.7 s→277.6 s) on V100 32 GiB.
- Packaging smoke rehearsal (2025-09-26): `.venv_release` rebuilt with Torch 2.4.0 (CPU wheel), `pip install dist/selex_rbm-0.3.0-py3-none-any.whl`, `PYTHONPATH= pytest -q` (38 passed, 2 skipped) および `PYTHONPATH= python tests/run_smoke_suite.py` (toy_data_10, seed=4321) captured under `artifacts/release/0.3.0/`.
- GPU CI smoke harness (2025-09-26): `selex-rbm-gpu-smoke` (`scripts/run_gpu_ci_smoke.py`, CI wrapper `python -m scripts.ci.run_gpu_smoke`) enforces VRAM (≤2 GiB) and runtime (≤300 s) thresholds around the RAPT3 heavy 20-epoch probe and stores JSON artefacts under `artifacts/gpu_smoke/` for CI upload; unit-tested skip/fail/pass flows.

## Open Work Before Tagging
- GPU integration test automation for persistent buffer shards: `.github/workflows/gpu-smoke.yml` (Tue/Fri 06:00 UTC) now runs `python -m scripts.ci.run_gpu_smoke`; awaiting the first hosted runner execution and artefact upload per `docs/ci_gpu_smoke.md`.
- Packaging, stakeholder approvals, and tagging mechanics tracked in the checklist below.

## Release Checklist (Detailed)
| Item | Owner | Status | Validation / Evidence | Notes / Dependencies |
|------|-------|--------|-----------------------|----------------------|
| Code freeze & CI gating | Core maintainers | In progress | `ruff check .`, `pytest -q`, `mypy`, `python tests/run_smoke_suite.py` | Re-run within 24h of tagging; ensure GPU sampler coverage passes in CI. |
| Post-release regression cadence documented | Docs / QA | Completed (2025-09-25) | `docs/development_plan.md` Phase 5 table; `docs/developer_guide.md` §3.1 | Guides nightly/weekly/monthly maintenance runs post-tag. |
| Commented config catalog published | Docs | Completed (2025-09-26) | `config/reference/*`, `config/templates/default_config.toml` | Config README explains layout; docs/README updated. |
| Persistent buffer shard validation | Training | Pending (awaiting GPU runner artefacts) | Manual V100 heavy run (`python -m selex_rbm.cli.train --config config/reference/rapt3_main_200_heavy.toml --device cuda:0`); `docs/performance_notes.md`; `scripts/run_gpu_ci_smoke.py` smoke harness; `.github/workflows/gpu-smoke.yml` | Confirm first CI run uploads probe summaries before tag. |
| Heavy diagnostics benchmark documentation | Training | Completed (2025-09-25) | `docs/performance_notes.md`; metrics from latest heavy run | Re-run if logging pipeline changes or new hardware target is introduced. |
| Migration guidance & docs sync | Docs | Completed (2025-09-26) | `docs/README.md` §12, `docs/developer_guide.md` §3.2 | Legacy→modular checklist and config pointer updates published. |
| Release notes & changelog finalisation | Docs | In progress | This draft (`docs/release_notes_draft.md`) | Freeze content before tagging; mirror into `CHANGELOG.md`. |
| Packaging & version bump | Release | In progress (2025-09-26) | `pyproject.toml` set to 0.3.0; `dist/selex_rbm-0.3.0*` with refreshed `artifacts/release/0.3.0/sha256.txt`; `selex-rbm-gpu-smoke` console script exported | Finalise once tag/artefact upload order is approved; keep `dist/` in repo until release cut. |
| Distribution smoke validation | Release | Completed (2025-09-26) | `.venv_release`: `PYTHONPATH= pytest -q` (38 passed, 2 skipped) & `PYTHONPATH= python tests/run_smoke_suite.py` (toy_data_10, seed=4321); logs in `artifacts/release/0.3.0/` | Document CPU Torch install (2.4.0+cpu) + removal of stray CUDA wheels in developer guide appendix. |
| Stakeholder sign-off | Training / Evaluation / Ops | Pending | Shared sign-off doc (TBD) | Collect approvals + attach validation evidence prior to tag. |
| Tag & publish | Release | Pending | `git tag v0.3.0`, `git push --tags`, artefact upload checklist | Ensure legacy removal follow-ups scheduled for v0.3.1 window. |

_Update this draft whenever new features land or validation milestones complete. Keep the dates consistent with `docs/development_plan.md`._
