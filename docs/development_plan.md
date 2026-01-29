# smoke-test 計画（gpu-smoke / nightly-cpu）

更新日: 2026-01-29

## 目的
- gpu-smoke / nightly-cpu を安定して green にする（外部公開の品質ゲート）。

## 受け入れ基準
- nightly-cpu が連続で green。
- gpu-smoke が green（no-GPU 環境では SKIP 扱いで成功）。
- GPU ランナーがある場合は実 GPU で smoke が実行され、drift チェックが機能する。

## CI改善計画 (2026-01-29)
### 目的
- PR/push で必須チェックを自動実行し、main への品質ゲートを強化する。
- GPU smoke を self-hosted GPU で実行し、実機の VRAM/時間回帰を検出する。
- 依存導入・権限・アーティファクト保持・並列実行を標準化し、運用負荷を下げる。

### 具体タスク
1. `pull_request` / `push` 用の `ci.yml` を追加し、`ruff` / `black` / `mypy` / `pytest` を実行。
2. `pyproject.toml` の `ci` extra に `ruff` / `black` / `mypy` を追加し、CI 依存を一元化。
3. 既存 workflow のインストールを `pip install -e '.[ci]'` に統一。
4. `gpu-smoke.yml` を `runs-on: [self-hosted, gpu]` に切り替え、`GPU_SMOKE_ALLOW_NO_GPU=false` を既定化。
5. すべての workflow に `concurrency` を追加し、重複実行を抑制。
6. `permissions` を最小化し、`actions/checkout` / `setup-python` / `upload-artifact` を SHA pinning。
7. すべての `upload-artifact` に `retention-days: 14` を明示。
8. リポジトリ設定で Required Checks / Actions allowlist / SHA pinning を確認（手動）。

### 受け入れ基準
- `ci.yml` が PR/push で起動し、`ruff` / `black` / `mypy` / `pytest` が完走。
- `gpu-smoke` が self-hosted GPU で実行され、GPU なしの runner では queue になる。
- `eval-smoke` / `singlebeta-smoke` / `nightly-cpu` / `gpu-smoke` が `.[ci]` で依存導入。
- artefact retention が 14 日に固定され、workflow が SHA pinning されている。

### 検証
- `gh workflow run ci --ref main` / `gh workflow run eval-smoke --ref main` などで手動実行。
- `gh run view` で成功ステータスと artefact を確認。

## 今後の予定（優先順）
1) [x] gpu-smoke が queue で長時間停滞する場合の対処手順を README/運用メモに追記（2026-01-29）。
2) GPU あり/なしの両方で成功する smoke-test の基準を明文化。
3) GPU ランナー復帰後は `GPU_SMOKE_ALLOW_NO_GPU=false` への段階的な戻しを検討。
4) drift チェック用の baseline アーティファクトを固定化（必要なら初回だけ保存）。
5) smoke-test 結果を `release_report.md` に記録。

## 検証
- `gh run view` で nightly-cpu / gpu-smoke の結果を確認。
- gpu-smoke のアーティファクトが保存されることを確認。

## 進捗履歴
| 日付 | 内容 | 備考 |
| --- | --- | --- |
| 2026-01-29 | gpu-smoke queue 停滞時の対処手順を `docs/README.md` と `docs/developer_guide.md` に追記。 | `PYTHONPATH=. pytest -q` (378 passed, 3 skipped) / `PYTHONPATH=. python tests/run_smoke_suite.py` (構造特徴 MSA パスは mlocarna 不在のため skip)。 |
| 2026-01-29 | 既存テスト環境で grad 無効化が残留しても学習が継続できるよう `Trainer._run_legacy` で `torch.set_grad_enabled(True)` を明示。 | `tests/test_training_gpu_shards.py` の GPU パスを含む回帰を再実行して green を確認。 |
| 2026-01-29 | main の eval-smoke / singlebeta-smoke / nightly-cpu を再実行して green を確認。 | run_id: eval-smoke=21462637023 / singlebeta-smoke=21462639090 / nightly-cpu=21462723866 / gpu-smoke(確認)=21460669763 |
| 2026-01-29 | CI 改善計画に基づき、PR/push CI 追加、workflow の依存統一・SHA pinning・concurrency・retention を適用。gpu-smoke は self-hosted GPU へ切替。 | `PYTHONPATH=. pytest -q` (378 passed, 3 skipped) / `PYTHONPATH=. python tests/run_smoke_suite.py` (構造特徴 MSA パスは mlocarna 失敗により skip)。 |

## 最終手順（main branch 反映）
1) smoke-test が green であることを確認。
2) 変更点を Conventional Commits 形式でコミット。
3) main branch に merge（fast-forward もしくは PR の squash merge）。
4) main の CI が green であることを再確認。
