# v0.3.0 Release Notes (Draft)

_Last updated: 2025-09-25_

## Highlights
- Modular CLI stack (`selex_rbm.cli.{train,eval,sample,qubo}`) replaces legacy monolithic entry points while preserving artefact schemas.
- GPU sampling cache recycling landed with opt-in toggle (`main.recycle_gpu_sampling_caches`) and VRAM usage guide; legacy behaviour remains default.
- Documentation refresh aligns README, developer guide, and development plan with the refactored workflow and deprecation timeline for `selex_rbm.legacy`.

## Breaking Changes (Effective 2025-10-05)
- `selex_rbm.legacy` namespace and `scripts/legacy/*` wrappers will be removed in the v0.3.0 tag. Deprecation warnings now reference the target date explicitly.
- All CI and user automation must switch to the modular CLI or the new service APIs before tagging.

## Migration Checklist
- [ ] Replace `python scripts/legacy/*.py` calls with `python -m selex_rbm.cli.*` equivalents.
- [ ] Audit notebooks and downstream packages for `import selex_rbm_core`; swap to scoped imports (`selex_rbm.training`, `selex_rbm.analysis`, etc.).
- [ ] Update internal runbooks to reference the modular config files under `config/`.
- [ ] Confirm GPU jobs specify `main.recycle_gpu_sampling_caches` according to the desired memory profile.

## Validation Evidence (to date)
- RAPT3 main 1000-epoch benchmark parity (2025-09-24): 0.0896 s/epoch vs legacy 0.09 s/epoch.
- Heavy logging regression (2025-09-24): steady 0.33 s/epoch with heavy eval cost recorded; documented in `docs/performance_notes.md`.
- QUBO simulator regression (2025-09-24): ns200 run matches legacy objective distribution; SQBM delta captured for follow-up.

## Open Work Before Tagging
- Persistent buffer shard recycling implementation + integration tests (GPU and CPU fallbacks).
- Heavy logging benchmark refresh once buffer work lands; update `docs/performance_notes.md` with new numbers.
- Release checklist (artifacts, configs, validation sign-off) to be drafted under Phase 5.
- Migration guide appendix for legacy consumers (see development plan Phase 5 backlog).

_Update this draft whenever new features land or validation milestones complete. Keep the dates consistent with `docs/development_plan.md`._
