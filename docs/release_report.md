# Release Report

## Latest Report (2026-01-29)
更新日: 2026-01-29
担当:
対象タグ/リリース:
対象コミット: c85028e

## CI Summary
| Workflow | run_id | status | trigger | notes |
| --- | --- | --- | --- | --- |
| ci | 21476485591 | success | push | release report 更新の push 起因 |
| eval-smoke | 21473671265 | success | workflow_dispatch | 手動実行 |
| singlebeta-smoke | 21473672271 | success | workflow_dispatch | 手動実行 |
| nightly-cpu | 21473673144 | success | workflow_dispatch | 手動実行 |
| gpu-smoke | 21476158077 | success | workflow_dispatch | 2 連続 green（21475975749/21476158077） |

## Smoke Suite Summary
- baseline: success
- dot: success
- msa: skip (mlocarna failed)

## GPU Smoke Drift Check
- baseline artifact timestamp: 20260129T103855Z
- target artifact timestamp: 20260129T111616Z / 20260129T112555Z
- check command: scripts/performance/check_gpu_smoke_drift.py
- result: OK（2 連続 green）
- thresholds: reserved <= 2304 MiB (旧 2048 MiB), wall <= 300s

## Artifacts
- artifacts/gpu_smoke/20260129T103855Z/ (baseline)
- artifacts/struct_cache/ (作業後は clean 済み)

## Exceptions / Notes
- gpu-smoke は main で 2 連続 green（run_id=21475975749: reserved=2130.0 MiB / wall=193.39s、run_id=21476158077: reserved=2130.0 MiB / wall=198.68s）
- baseline は 20260129T103855Z に固定済み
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
- thresholds: reserved <= 2304 MiB (旧 2048 MiB), wall <= 300s

### Artifacts
- artifacts/gpu_smoke/<timestamp>/
- artifacts/struct_cache/ (作業後は clean 済み)

### Exceptions / Notes
- 例: gpu-smoke が queue（self-hosted GPU runner 未登録）
- 例: mlocarna 不在により MSA パスが skip

### Approvals
- QA:
- Release:
