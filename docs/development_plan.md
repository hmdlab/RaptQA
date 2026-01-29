# smoke-test 計画（gpu-smoke / nightly-cpu）

更新日: 2026-01-29

## 目的
- gpu-smoke / nightly-cpu を安定して green にする（外部公開の品質ゲート）。

## 受け入れ基準
- nightly-cpu が連続で green。
- gpu-smoke が green（no-GPU 環境では SKIP 扱いで成功）。
- GPU ランナーがある場合は実 GPU で smoke が実行され、drift チェックが機能する。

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

## 最終手順（main branch 反映）
1) smoke-test が green であることを確認。
2) 変更点を Conventional Commits 形式でコミット。
3) main branch に merge（fast-forward もしくは PR の squash merge）。
4) main の CI が green であることを再確認。
