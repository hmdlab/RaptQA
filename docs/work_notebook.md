# Work Notebook – 2025-09-25

## Current State Snapshot
- Streaming pseudo-likelihood の最適化を記録済み（reserved VRAM ≈1.01 GiB、10-epoch runs ≈0.523 s/epoch）。
- `scripts/benchmark_pseudo_likelihood.py` を拡張し、バッチサイズ / チャンクサイズごとの GPU メモリと速度を `docs/benchmarks/2025-09-25_pseudo_likelihood_chunk_sweep.json` へ保存。
- Pre-train終了後に `torch.cuda.empty_cache()` を呼び、本トレーニング開始前にキャッシュを初期化済み。

## 進捗ログ (2025-09-25)
- `benchmark_pseudo_likelihood.py` でチャンク幅 0 / 2048、バッチ 8192 の CUDA メモリプロファイルを採取。reserved VRAM は chunk=0 で ≈7.3 GiB、chunk=2048 で ≈7.3 GiB を維持しつつ、allocated VRAM が 7.0 GiB → 1.8 GiB → 46 MiB と段階的に低減。ただし chunk=2048 は実行時間が ≈4× 悪化するため、評価・本番のトレードオフ整理が必要。
- 上記結果を `docs/performance_notes.md` に反映し、pre-train ↔ 本トレーニングでの chunk fallback 条件と実行手順を明文化。

## 次の候補作業
1. **ドキュメント / config コメント整備**: heavy pseudo-likelihood diagnostics が VRAM を消費する条件と、`top_k`/`chunk_size` の推奨値を README と該当 TOML に追記。
2. **mypy cleanup**: `selex_rbm/qubo/config.py` と `selex_rbm/qubo/solvers.py` の残債を解消し、`mypy` を完全にグリーンへ。
3. **chunk_size パラメータ化**: トレーニング設定で chunk 幅を変更できるようにし、pre-train と本トレーニング評価の両方に同じ fallback を適用できるか検討。

> チャットを再開する際は、このリストの 1 から順に着手してください。
