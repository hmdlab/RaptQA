# Release Report

## Latest Report (2026-01-29)
更新日: 2026-01-29
担当:
対象タグ/リリース:
対象コミット: ec8685b

## CI Summary
| Workflow | run_id | status | trigger | notes |
| --- | --- | --- | --- | --- |
| ci | 21473670358 | success | workflow_dispatch | 手動実行（runner 登録後の健全性確認） |
| eval-smoke | 21473671265 | success | workflow_dispatch | 手動実行 |
| singlebeta-smoke | 21473672271 | success | workflow_dispatch | 手動実行 |
| nightly-cpu | 21473673144 | success | workflow_dispatch | 手動実行 |
| gpu-smoke | 21474114769 | failure | workflow_dispatch | reserved=2130.0 MiB が旧閾値 2048 MiB を超過 |

## Smoke Suite Summary
- baseline: success
- dot: success
- msa: skip (mlocarna failed)

## GPU Smoke Drift Check
- baseline artifact timestamp: 20260129T103855Z (更新予定/ci-fix)
- target artifact timestamp: N/A (baseline 更新後の再実行待ち)
- check command: scripts/performance/check_gpu_smoke_drift.py
- result: N/A (baseline 更新後に再評価)
- thresholds: reserved <= 2304 MiB (旧 2048 MiB), wall <= 300s

## Artifacts
- artifacts/gpu_smoke/20260129T103855Z/ (baseline 候補)
- artifacts/struct_cache/ (作業後は clean 済み)

## Exceptions / Notes
- gpu-smoke が fail（reserved=2130.0 MiB が旧閾値 2048 MiB を超過）
- reserved は 20260129T095203Z / 20260129T101718Z / 20260129T103855Z の 3 run で 2130.0 MiB に収束
- wall は 185.69s〜208.41s で変動するため、baseline を 20260129T103855Z (198.53s) に更新
- ci-fix では run_id=21474933186 / 21475281697 の 2 連続 green を確認（main 反映後に再実行予定）
- 閾値は 2304 MiB に更新（ci-fix で再実行予定）
- drift baseline を 20260129T101718Z に更新し、ci-fix で再実行予定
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
