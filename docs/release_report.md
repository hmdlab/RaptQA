# Release Report

## Latest Report (2026-01-29)
更新日: 2026-01-29
担当:
対象タグ/リリース:
対象コミット: 1086cdf

## CI Summary
| Workflow | run_id | status | trigger | notes |
| --- | --- | --- | --- | --- |
| ci | 21467174717 | success | push | docs(report): update latest ci run record |
| eval-smoke |  |  | workflow_dispatch | 未実行 |
| singlebeta-smoke |  |  | workflow_dispatch | 未実行 |
| nightly-cpu |  |  | schedule/workflow_dispatch | 未実行 |
| gpu-smoke |  |  | schedule/workflow_dispatch | runner 未登録のため queue 継続 |

## Smoke Suite Summary
- baseline: success
- dot: success
- msa: skip (mlocarna failed)

## GPU Smoke Drift Check
- baseline artifact timestamp: N/A (runner unavailable)
- target artifact timestamp: N/A
- check command: scripts/performance/check_gpu_smoke_drift.py
- result: N/A
- thresholds: reserved <= 2048 MiB, wall <= 300s

## Artifacts
- artifacts/gpu_smoke/<timestamp>/ (runner unavailable)
- artifacts/struct_cache/ (作業後は clean 済み)

## Exceptions / Notes
- gpu-smoke が queue（self-hosted GPU runner 未登録）
- mlocarna 不在により MSA パスが skip

## Approvals
- QA:
- Release:

---

## Template

更新日:
担当:
対象タグ/リリース:
対象コミット:

### CI Summary
| Workflow | run_id | status | trigger | notes |
| --- | --- | --- | --- | --- |
| ci |  |  | push/pr/workflow_dispatch | |
| eval-smoke |  |  | workflow_dispatch | |
| singlebeta-smoke |  |  | workflow_dispatch | |
| nightly-cpu |  |  | schedule/workflow_dispatch | |
| gpu-smoke |  |  | schedule/workflow_dispatch | |

### Smoke Suite Summary
- baseline:
- dot:
- msa: (mlocarna 未導入時は skip を明記)

### GPU Smoke Drift Check
- baseline artifact timestamp:
- target artifact timestamp:
- check command:
- result: OK / DRIFT
- thresholds: reserved <= 2048 MiB, wall <= 300s

### Artifacts
- artifacts/gpu_smoke/<timestamp>/
- artifacts/struct_cache/ (作業後は clean 済み)

### Exceptions / Notes
- 例: gpu-smoke が queue（self-hosted GPU runner 未登録）
- 例: mlocarna 不在により MSA パスが skip

### Approvals
- QA:
- Release:
