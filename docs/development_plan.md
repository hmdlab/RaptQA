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
- **Documentation Hygiene** – Keep README, developer guide, and release notes aligned with services-first workflows and updated CLI flags.

## Near-Term Milestones
| Target Date | Deliverable | Owner | Status |
| --- | --- | --- | --- |
| 2025-10-02 | Nightly artefact automation postmortem + retention audit | Ops/CI | In progress |
| 2025-10-02 | Trainer services documentation refresh & comms | Core Eng | In progress |

## Execution Checklist (Next 2 Weeks)
1. **Telemetry & Artefacts**
   - Review GPU smoke deltas (≤±10 % thresholds) and escalate anomalies.
   - Confirm `artifacts/nightly/YYYYMMDD/` retention; document findings (use `python scripts/ci/nightly_retention.py --retention-days 14` for audits).
   - Harden nightly run directory creation against timestamp collisions so repeated runs do not abort CI.
   - Keep CI runners provisioned with pytest via the `ci` optional dependency to prevent missing-module regressions.
2. **Docs & Release Comms**
   - Update README + developer guide once trainer services flag flips.
   - Circulate weekly status mail summarising telemetry + parity outcomes.

## Backlog Highlights
- (Trimmed) No additional high-priority backlog items tracked here.

## Risks & Watchlist
- (Trimmed) Address risks in weekly status updates as needed.

## Progress Log (Recent)
| Date | Work | Validation / Notes |
| --- | --- | --- |
| 2025-10-01 | Added CI pytest optional dependency, bundled evaluation checkpoints under `config/tests/fixtures`, and repointed smoke workflows to tracked assets. | `PYTHONPATH=. pytest tests/eval/test_engine_characterization.py -q`; `python -m selex_rbm.cli.eval --config config/tests/eval_toy_ci.toml`; `python -m selex_rbm.cli.eval --config config/tests/eval_rapt3_ci.toml` |
| 2025-10-01 | Verified archive references (`docs/archive/v0.3.0/*`) remain available after plan simplification and noted their scope for future context lookups. | Documentation review only. |
| 2025-10-01 | Eliminated seaborn clustering warnings by precomputing linkage from Levenshtein distances and added regression coverage for the diversity heatmap path. | `PYTHONPATH=. pytest tests/test_diversity.py -q` |
| 2025-10-01 | Updated HT-SELEX extractor wrapper to return all newly created artefacts via filesystem diffing for reliability. | `PYTHONPATH=. pytest tests/test_preprocess_htselex.py -q` |
| 2025-10-01 | Suppressed legacy module deprecation noise by lazily importing the HT-SELEX extractor under a warnings guard. | `PYTHONPATH=. pytest tests/test_preprocess_htselex.py -q` |
| 2025-10-01 | Normalised FASTQ prefix/suffix markers to RNA alphabet and added regression coverage for the conversion path. | `PYTHONPATH=. pytest tests/test_preprocess_fastq.py tests/test_preprocess_htselex.py -q` |
| 2025-10-01 | Extended FASTQ preprocessing to support `.fastq` / `.fq` (plain & gz) inputs and documented coverage. | `PYTHONPATH=. pytest tests/test_preprocess_fastq.py tests/test_preprocess_fastq_gzip.py tests/test_preprocess_htselex.py -q` |
| 2025-10-01 | README を更新し、FASTQ 前処理の正規化と gz サポート手順を明文化。 | ドキュメント更新のみ |
| 2025-10-01 | DiagnosticsService を拡張し、サンプラーメタデータと VRAM 決定サマリをテレメトリに記録。 | `PYTHONPATH=. pytest tests/training_services/test_diagnostics_outputs.py -q`; `PYTHONPATH=. pytest tests/training_services -q` |
| 2025-10-01 | Nightly artefact監査スクリプトで 14 日保持を確認（削除対象なし）。 | `python scripts/ci/nightly_retention.py --retention-days 14 --json` |
| 2025-10-01 | README / developer guide を更新し、トレーナーサービスの最新手順と週次ステータス共有フローを明文化。 | Documentation updates |
| 2025-10-01 | Nightly retention スクリプトがネストディレクトリを安全に削除できるよう修正しテスト追加。 | `PYTHONPATH=. pytest tests/scripts/test_nightly_retention.py -q` |
| 2025-10-01 | Reorganised development plan for clarity; archived historical content to keep active objectives visible. | Documentation update only. |
| 2025-10-01 | Removed Matplotlib 3.7 colormap API deprecations across plotting modules, audited repository for legacy colormap calls, and verified diversity/plotting suites remain stable. | `PYTHONPATH=. pytest tests/test_plots.py tests/test_qubo_metrics.py -q`; `PYTHONPATH=. pytest tests/test_diversity.py -q` |
| 2025-09-30 | Added collision-safe nightly run directory creation and regression coverage for duplicate timestamps. | `PYTHONPATH=. pytest tests/ci/test_run_nightly_cpu_regression.py -q` |
| 2025-09-30 | Rebaselined repository after VRAM guard fix by executing the full CPU pytest suite; suite passed without regressions and baseline warnings unchanged. | `PYTHONPATH=. pytest -q` (181 passed, 11 warnings, ~3m30s) |
| 2025-09-30 | Regenerated toy & RAPT3 parity artefacts (legacy + services), refreshed dashboard aggregates, and synced performance notes with telemetry fields + sampler overlap analysis. | Multiple CLI + pytest runs (see `artifacts/parity/20250930`). |

## Historical Archive
Detailed session plans, legacy objectives (A–D), and pre-v0.3.0 notes moved to:
- `docs/archive/v0.3.0/development_plan.md`
- `docs/performance_notes.md`
- `docs/rfcs/`

Refer to those files if deeper context is needed.
