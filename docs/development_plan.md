# Development Plan (SELEX RBM)

_Last updated: 2025-10-01_

This document captures the active engineering direction for `selex_rbm`. It focuses on what remains, why it matters, and how we are verifying progress. Historical context has been archived under `docs/archive/` to keep this file actionable.

---
## Vision
Deliver a modular, well-tested SELEX RBM toolkit where training, evaluation, sampling, QUBO design, and analytics share a common, observable infrastructure. Maintain behavioural parity with the legacy stack until downstream consumers have migrated.

## Roadmap Snapshot
| Phase | Scope | Status | Notes |
| --- | --- | --- | --- |
| 0–5 | Baseline → Release preparation | ✅ Complete | Locked with v0.3.0 tag (2025-09-26). |
| 6 | Operational stabilisation (post-v0.3.0) | 🟡 Active | Telemetry cadence + artefact hygiene. |
| 7 | v0.4.0 execution | ⚪ Planned | Design sign-off scheduled 2025-10-07. |

## Active Objectives (Q4 FY25)
- **Operational Stabilisation (v0.3.0)** – Keep nightly CPU, Tue/Fri GPU, weekly SingleBeta, and monthly RAPT3 probes green; ensure telemetry artefacts stay under retention targets.
- **Trainer Services Hardening** – Finalise diagnostics telemetry ingestion, parity dashboards, and loss-parity assertions before setting trainer services as default.
- **Sampler Fallback Validation** – Tune VRAM guard policies and annealing schedules; document findings and acceptance thresholds for WG review.
- **Documentation Hygiene** – Keep README, developer guide, and release notes aligned with services-first workflows and updated CLI flags.

## Near-Term Milestones
| Target Date | Deliverable | Owner | Status |
| --- | --- | --- | --- |
| 2025-10-02 | Nightly artefact automation postmortem + retention audit | Ops/CI | In progress |
| 2025-10-02 | Trainer services RFC sign-off (WG meeting) | Core Eng | In progress |
| 2025-10-04 | Updated parity dashboard with telemetry ingestion | Performance | In progress |
| 2025-10-07 | v0.4.0 design freeze & backlog grooming | Core Eng | Not started |

## Execution Checklist (Next 2 Weeks)
1. **Telemetry & Artefacts**
   - Review GPU smoke deltas (≤±10 % thresholds) and escalate anomalies.
   - Confirm `artifacts/nightly/YYYYMMDD/` retention; document findings (use `python scripts/ci/nightly_retention.py --retention-days 14` for audits).
2. **Trainer Services**
   - Land loss-parity assertions in CI.
   - Extend diagnostics JSONL schema to expose VRAM decisions + sampler metadata.
3. **Sampler Parity**
   - Sweep annealing schedules targeting ≥70 % overlap on RAPT3 while keeping count inflation under 5 %.
   - Refresh `docs/performance_notes.md` with latest results.
4. **Docs & Release Comms**
   - Update README + developer guide once trainer services flag flips.
   - Circulate weekly status mail summarising telemetry + parity outcomes.

## Backlog Highlights
- Telemetry dashboard UX polish (filtering + historical comparisons).
- Matplotlib/Seaborn warning remediation (distance matrix warning suppression).
- Automation for parity artefact publication (`artifacts/parity/dashboard.*`).
- Migration guide for legacy `selex_rbm_core.py` consumers (post trainer-services GA).

## Risks & Watchlist
- **Parity Drift** – If services default prior to closing loss-parity gaps, downstream analytics may regress. Mitigation: keep CI parity checks blocking.
- **Sampler Throughput** – VRAM guard chunking may increase wall-clock time. Mitigation: benchmark each policy change and record in performance notes.
- **Artefact Sprawl** – Large telemetry dumps can exceed retention budgets. Mitigation: weekly audit + automated pruning script (todo).

## Progress Log (Recent)
| Date | Work | Validation / Notes |
| --- | --- | --- |
| 2025-10-01 | Verified archive references (`docs/archive/v0.3.0/*`) remain available after plan simplification and noted their scope for future context lookups. | Documentation review only. |
| 2025-10-01 | Eliminated seaborn clustering warnings by precomputing linkage from Levenshtein distances and added regression coverage for the diversity heatmap path. | `PYTHONPATH=. pytest tests/test_diversity.py -q` |
| 2025-10-01 | Updated HT-SELEX extractor wrapper to return all newly created artefacts via filesystem diffing for reliability. | `PYTHONPATH=. pytest tests/test_preprocess_htselex.py -q` |
| 2025-10-01 | Suppressed legacy module deprecation noise by lazily importing the HT-SELEX extractor under a warnings guard. | `PYTHONPATH=. pytest tests/test_preprocess_htselex.py -q` |
| 2025-10-01 | Normalised FASTQ prefix/suffix markers to RNA alphabet and added regression coverage for the conversion path. | `PYTHONPATH=. pytest tests/test_preprocess_fastq.py tests/test_preprocess_htselex.py -q` |
| 2025-10-01 | Extended FASTQ preprocessing to support `.fastq` / `.fq` (plain & gz) inputs and documented coverage. | `PYTHONPATH=. pytest tests/test_preprocess_fastq.py tests/test_preprocess_fastq_gzip.py tests/test_preprocess_htselex.py -q` |
| 2025-10-01 | README を更新し、FASTQ 前処理の正規化と gz サポート手順を明文化。 | ドキュメント更新のみ |
| 2025-10-01 | DiagnosticsService を拡張し、サンプラーメタデータと VRAM 決定サマリをテレメトリに記録。 | `PYTHONPATH=. pytest tests/training_services/test_diagnostics_outputs.py -q`; `PYTHONPATH=. pytest tests/training_services -q` |
| 2025-10-01 | Reorganised development plan for clarity; archived historical content to keep active objectives visible. | Documentation update only. |
| 2025-10-01 | Removed Matplotlib 3.7 colormap API deprecations across plotting modules, audited repository for legacy colormap calls, and verified diversity/plotting suites remain stable. | `PYTHONPATH=. pytest tests/test_plots.py tests/test_qubo_metrics.py -q`; `PYTHONPATH=. pytest tests/test_diversity.py -q` |
| 2025-09-30 | Rebaselined repository after VRAM guard fix by executing the full CPU pytest suite; suite passed without regressions and baseline warnings unchanged. | `PYTHONPATH=. pytest -q` (181 passed, 11 warnings, ~3m30s) |
| 2025-09-30 | Regenerated toy & RAPT3 parity artefacts (legacy + services), refreshed dashboard aggregates, and synced performance notes with telemetry fields + sampler overlap analysis. | Multiple CLI + pytest runs (see `artifacts/parity/20250930`). |

## Historical Archive
Detailed session plans, legacy objectives (A–D), and pre-v0.3.0 notes moved to:
- `docs/archive/v0.3.0/development_plan.md`
- `docs/performance_notes.md`
- `docs/rfcs/`

Refer to those files if deeper context is needed.
