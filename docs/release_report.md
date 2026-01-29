# Release Report (Template)

更新日:
担当:
対象タグ/リリース:
対象コミット:

## CI Summary
| Workflow | run_id | status | trigger | notes |
| --- | --- | --- | --- | --- |
| ci |  |  | push/pr/workflow_dispatch | |
| eval-smoke |  |  | workflow_dispatch | |
| singlebeta-smoke |  |  | workflow_dispatch | |
| nightly-cpu |  |  | schedule/workflow_dispatch | |
| gpu-smoke |  |  | schedule/workflow_dispatch | |

## Smoke Suite Summary
- baseline:
- dot:
- msa: (mlocarna 未導入時は skip を明記)

## GPU Smoke Drift Check
- baseline artifact timestamp:
- target artifact timestamp:
- check command:
- result: OK / DRIFT
- thresholds: reserved <= 2048 MiB, wall <= 300s

## Artifacts
- artifacts/gpu_smoke/<timestamp>/
- artifacts/struct_cache/ (作業後は clean 済み)

## Exceptions / Notes
- 例: gpu-smoke が queue（self-hosted GPU runner 未登録）
- 例: mlocarna 不在により MSA パスが skip

## Approvals
- QA:
- Release:
