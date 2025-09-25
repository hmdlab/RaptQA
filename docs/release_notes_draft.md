# v0.3.0 Release Notes (Draft)

_Last updated: 2025-09-25_

## Highlights
- Modular CLI stack (`selex_rbm.cli.{train,eval,sample,qubo}`) replaces legacy monolithic entry points while preserving artefact schemas.
- GPU sampling cache recycling landed with opt-in toggle (`main.recycle_gpu_sampling_caches`) and VRAM usage guide; legacy behaviour remains default.
- Persistent buffer shard recycling (`main.recycle_buffer_shards`) keeps GPU sampling caches warm while avoiding repeated reallocations; automatic CPU fallback added for low-memory nodes.
- Documentation refresh aligns README, developer guide, and development plan with the refactored workflow and deprecation timeline for `selex_rbm.legacy`.
- Simulated QUBO solver locks to CPU (`solver.simulation_device = "cpu"`) unless explicitly overridden, preventing accidental GPU thrash on shared nodes.
- RapidFuzz Levenshtein nearest-neighbour lookup now streams per-chunk, slashing memory spikes during QUBO post-processing; chunk size tunable via `SELEX_RBM_QUBO_CDIST_CHUNK`.

## Breaking Changes (Effective 2025-10-05)
- `selex_rbm.legacy` namespace and `scripts/legacy/*` wrappers will be removed in the v0.3.0 tag. Deprecation warnings now reference the target date explicitly.
- All CI and user automation must switch to the modular CLI or the new service APIs before tagging.

## Migration Checklist
- [ ] Replace `python scripts/legacy/*.py` calls with `python -m selex_rbm.cli.*` equivalents.
- [ ] Audit notebooks and downstream packages for `import selex_rbm_core`; swap to scoped imports (`selex_rbm.training`, `selex_rbm.analysis`, etc.).
- [ ] Update internal runbooks to reference the modular config files under `config/`.
- [ ] Confirm GPU jobs specify `main.recycle_gpu_sampling_caches` according to the desired memory profile (see `docs/developer_guide.md` "GPU メモリ運用メモ").

## Validation Evidence (to date)
- RAPT3 main 1000-epoch benchmark parity (2025-09-24): 0.0896 s/epoch vs legacy 0.09 s/epoch.
- Heavy logging regression (2025-09-24): steady 0.33 s/epoch with heavy eval cost recorded; documented in `docs/performance_notes.md`.
- QUBO simulator regression (2025-09-24): ns200 run matches legacy objective distribution; SQBM delta captured for follow-up.
- RAPT3 buffer shard probe (2025-09-25): reserved VRAM dropped 64 MiB (profile 10-epoch run) / 62 MiB (heavy 20-epoch run) when enabling `recycle_buffer_shards`, with heavy-run wall time +5.6% (262.7 s→277.6 s) on V100 32 GiB.

## Open Work Before Tagging
- Persistent buffer shard recycling benchmarks + GPU integration tests (implementation merged; benchmarks pending).
- Heavy logging benchmark refresh once buffer work lands; update `docs/performance_notes.md` with new numbers.
- Release checklist (artifacts, configs, validation sign-off) to be drafted under Phase 5.
- Migration guide appendix for legacy consumers (see development plan Phase 5 backlog).

## Release Checklist (Draft)
- [ ] **Code freeze prep**: ensure main branch is green with `ruff`, `black --check --fast`, `mypy`, `python -m unittest`, `python tests/run_smoke_suite.py`.
- [ ] **Persistent buffer shard validation**: GPU integration test + benchmark evidence outstanding (implementation + unit tests merged, see `docs/persistent_buffer_shard_plan.md`).
- [ ] **Benchmark refresh**: re-run RAPT3 main/heavy jobs with and without shard recycling; capture VRAM deltas in `docs/performance_notes.md` and summarize in this draft.
- [ ] **Documentation**: update README, developer guide, performance notes, and migration appendix; convert this draft into final release notes / CHANGELOG entry.
- [ ] **Packaging**: bump version to 0.3.0 in `pyproject.toml`, regenerate distribution artifacts, and verify `pip install dist` works.
- [ ] **Sign-off**: record approval from training, evaluation, and ops stakeholders; attach validation artefacts and smoke summaries to release checklist.
- [ ] **Tag & publish**: create git tag `v0.3.0`, push to remotes, and archive legacy modules removal notes.

_Update this draft whenever new features land or validation milestones complete. Keep the dates consistent with `docs/development_plan.md`._
