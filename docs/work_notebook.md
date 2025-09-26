# Work Notebook – 2025-09-25 _(Archived)_

> **Note:** このノートは 2025-09-25 時点の検討ログを残すためのアーカイブです。現行タスクの最新状況は `docs/development_plan.md` および `docs/performance_notes.md` を参照してください。

## Current State Snapshot
- Streaming pseudo-likelihood の最適化を記録済み（reserved VRAM ≈1.01 GiB、10-epoch runs ≈0.523 s/epoch）。
- `scripts/benchmark_pseudo_likelihood.py` を拡張し、バッチサイズ / チャンクサイズごとの GPU メモリと速度を `docs/benchmarks/2025-09-25_pseudo_likelihood_chunk_sweep.json` へ保存。
- Pre-train終了後に `torch.cuda.empty_cache()` を呼び、本トレーニング開始前にキャッシュを初期化済み。

## 進捗ログ (2025-09-25)
- `benchmark_pseudo_likelihood.py` でチャンク幅 0 / 2048、バッチ 8192 の CUDA メモリプロファイルを採取。reserved VRAM は chunk=0 で ≈7.3 GiB、chunk=2048 で ≈7.3 GiB を維持しつつ、allocated VRAM が 7.0 GiB → 1.8 GiB → 46 MiB と段階的に低減。ただし chunk=2048 は実行時間が ≈4× 悪化するため、評価・本番のトレードオフ整理が必要。
- 上記結果を `docs/performance_notes.md` に反映し、pre-train ↔ 本トレーニングでの chunk fallback 条件と実行手順を明文化。README と主要 TOML にも `top_k` / chunk fallback の指針を追加済み。
- `pretrain` / `main` config に `pseudo_likelihood_chunk_size` を追加し、`compute_pseudo_likelihood_incr` をチャンク処理対応。デフォルト (0) で従来と同じ結果となることを unit (`tests/test_metrics.py` 追記) と GPU smoke (`python tests/run_smoke_suite.py`) で確認。
- `selex_rbm/qubo/config.py` / `selex_rbm/qubo/solvers.py` の mypy エラーを解消。Fujitsu timeout を `timedelta` ベースに統一し、config シリアライザに型キャストを追加。`mypy`, `python -m unittest discover tests`, `python tests/run_smoke_suite.py` で回帰無しを確認。

## 次の候補作業
1. **評価ワークフローへの展開**: chunk fallback を eval CLI / QUBO 検証フェーズにも適用し、ドキュメントと設定例を更新。
2. **VRAM clamp 実験**: persistent buffer shard / `top_k` clamp の実装案を試し、最新の allocator ダンプと throughput 測定を追加記録。

> チャットを再開する際は、このリストの 1 から順に着手してください。
