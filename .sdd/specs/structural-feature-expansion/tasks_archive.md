# Structural Feature Expansion — Completed Work Log

## Completed Phases

### フェーズA: 構造付与とグラフ生成（AptamerRunner）
- [x] `predict-structures` を RAPT3 subset/本番構成で実行し、dot-bracket 付き FASTA とエネルギー情報を `tmp/clustering_bench/aptamer_runner/predict/<dataset>/` に保存。実行コマンドと runtime を `artifacts/raptr3/benchmarks/*/aptamer_runner_predict*.log` へ記録。
- [x] `create-graph` の各種パラメータ（`-t`, `--max_edit_dist`, `--max_tree_dist`, `--num_batches`）を検証し、576k エッジ規模のグラフを再現。コマンド・実測値を `clustering_summary.json` に追記。
- [x] パラメータスイープ（例: `-e {4,6,8}`, `-d {15,20,25}`）を自動化するスクリプトを `scripts/performance/run_aptamer_graph_sweep.py` として追加し、各ケースのノード/エッジ数・runtime を JSON で保存。（2025-10-04）
- [x] グラフ生成結果の整合性テスト（XGMML 属性チェック、edge weight 取得可否）を `tests/performance/test_aptamer_graph_integrity.py` に追加し、CI で最小サンプルを検証。（2025-10-04）

### フェーズB: ヘッドレスクラスタリング（NetworkX + Louvain/Leiden）
- [x] NetworkX + Louvain (`python-louvain`) でクラスタ割当を計算し、`artifacts/raptr3/benchmarks/<date>/aptamer_runner_clusters_louvain.tsv/json` を生成。クラスタ数・最大サイズを `performance_notes.md` に反映。
- [x] Leiden など別手法にも対応する共通ラッパー `scripts/clustering/graph_partition.py` を作成し、アルゴリズム選択・シード・閾値を CLI 引数化。（2025-10-04）
- [x] クラスタリング結果の安定性を測る指標（Adjusted Rand Index、モジュラリティ/AMI）を算出し、parameter sweep とともに `artifacts/raptr3/benchmarks/20251004/aptamer_runner_graph_sweep_ed4-8_td15-25/partition_eval.json` に格納。（2025-10-04、Leiden は未導入環境のため Louvain のみ計測）
- [x] Louvain/Leiden のクラスタリングを toy データで検証するユニットテストを `tests/performance/test_graph_partition.py` に追加。（2025-10-04）

### フェーズC: クラスタ別 MSA と特徴量整備
- [x] MAFFT `--6merpair (--memsavetree)` で RAPT3 全量のガイドツリーを生成し、`scripts/cluster/mafft_tree_cluster.py` で K 分割（メドイド代表優先）するワークフローを確立。`--treeout` ログと代表 FASTA/TSV を `artifacts/raptr3/mafft_tree/` に保存。
- [x] 代表 FASTA を入力とした AptamerRunner (`predict-structures` → `create-graph --spawn`) の実測を取得し、K ≈ 10k／25k で 1 時間以内に完走することを確認。クラスタ割当 TSV を元配列に戻すリレーションファイルを整備。
- [x] 元配列にクラスタ割当を再付与し、クラスタ単位で MAFFT `--xinsi` を実行するパイプラインを `scripts/preprocess/run_mafft_on_clusters.py` 周辺に組み込み、アラインメント／信頼度を `artifacts/struct_cache/rapt3/cluster_msa/<cluster>` に保存。
- [x] MSA 生成結果を manifest（alignment_path、reliability_path、cluster_metadata）として正規化し、StructFeaturePipeline から参照できるよう `scripts/preprocess/generate_cluster_manifest.py` を整備。
- [x] フォールバックとして raw sequence one-hot を維持し、旗 `include_base_one_hot` に基づき visible 層へ最終入力を切り替えるテストを更新 (`tests/config/test_struct_feature_sequence_only.py` など)。

### フェーズF: dot-bracket 直接トークン化評価（完了分）
- [x] dot-bracket 直接トークン化用ビルダーを設計し、入力として塩基 one-hot + dot-bracket one-hot を併用できる `StructFeaturePipeline` オプションを実装。`concat_base_one_hot` 設定のメタデータ記録とテスト整備を完了。
- [x] dot-bracket モードを有効化する設定 (`config/tests`, `config/reference`) を整備し、MSA ベースとの切り替えトグル・キャッシュキー・manifest メタデータを拡張。

## 進捗ログ（アーカイブ）
- 2025-10-05T16:33:40Z `python -m scripts.preprocess.build_msa_from_dataset --data-dir data/toy_data_10/processed/counts --output-root artifacts/struct_cache/toy_struct_msa_generated --clusters 10 --max-per-cluster 50 --threads 1 --max-clusters 10` で toy データ全件の mlocarna アラインメントを生成し、続けて `python scripts/preprocess/generate_msa_manifest.py artifacts/struct_cache/toy_struct_msa_generated --output artifacts/struct_cache/toy_struct_msa_manifest_full.json --dataset-dir data/toy_data_10/processed/counts --sequence-length 10` で manifest を作成。再度 `PYTHONPATH=. python scripts/performance/run_struct_feature_experiment.py --config tmp/toy_struct_experiment_manifest_full.toml --modes dot=dot_bracket,msa=msa --output-root artifacts/struct_feature_experiments/toy_struct_concat` を実行し、スキップ無しで dot (visible_dim=120) vs msa (visible_dim=90) を取得。`struct_feature_summary.md` と `.json` に統合結果を反映。
- 2025-10-05T16:24:55Z `PYTHONPATH=. python scripts/performance/run_struct_feature_experiment.py --config tmp/toy_struct_experiment_manifest.toml --modes dot=dot_bracket,msa=msa --output-root artifacts/struct_feature_experiments/toy_struct_concat` を実行。dot モードは concat_base_one_hot=true で visible_dim=120、MSA モードは precomputed manifest 利用で visible_dim=90 を取得。manifest 未収録シーケンスはスキップされたが、`struct_feature_summary.md` に差分 (dot - msa = 30) を記録。
- 2025-10-05T16:18:20Z `PYTHONPATH=. python scripts/performance/run_struct_feature_experiment.py --config tmp/toy_struct_experiment_minimal.toml --modes dot=dot_bracket --output-root artifacts/struct_feature_experiments/toy_struct_concat` を実行し、dot-bracket モードのメタデータ（concat_base_one_hot=true）を `struct_feature_summary.md` と `struct_feature_experiments.json` に記録。LocARNA 未導入のため MSA モードは後日環境準備後に再試行する。
- 2025-10-05T16:05:12Z dot-bracket 直接トークナイザを実装し、base one-hot と dot-bracket one-hot を連結する `concat_base_one_hot` フラグを追加。`DotBracketFeatureBuilder` / `RNAfoldDotBracketBuilder` を更新し、`tests/preprocess/test_dot_bracket_feature_builder.py` と `tests/training_services/test_dataset_dot_bracket.py` の新ケースをグリーン確認。
- 2025-10-05T15:53:28Z Fujitsu DA4 パラメータを `top_k=10`, `num_solves=20`, `timeout_ms=10000` に引き上げて再サンプリング。`artifacts/struct_feature_experiments/rapt3_full/annealer_toy_tuned/` に 10 解 (例: AGGGUUAAUC, AUGGGGAAUG) を保存し、objective 範囲 [-0.5445, -0.4993] を確認。
- 2025-10-05T15:57:45Z `PYTHONPATH=. pytest tests/test_qubo_engine_token_resolution.py tests/test_qubo_solver_backends.py -q` を再実行し、Fujitsu デコード拡張と追加ユニットテストがグリーンであることを再確認。
- 2025-10-05T15:46:05Z Fujitsu DA4 annealer を再実行し、`scripts/annealer/run_annealer_sampling.py --config config/reference/qubo_toy.toml --solver-modes sqbm,fujitsu-da4 --top-k 5 --num-solves 5 --timeout-ms 2000 --ignore-failures` で 1 解 (sequence=AAAAAAAAAA, objective=0.0) を取得。`annealer_summary.json` を success に更新し、`artifacts/struct_feature_experiments/rapt3_full/annealer_toy/annealer_fujitsu-da4/` に CSV・metadata・summary を保存。
- 2025-10-05T15:42:18Z QUBO solver の Fujitsu decode を拡張し、Amplify `client_result.qubo_solution.solutions` からも値を復元できる fallback を実装。`tests/test_qubo_solver_backends.py::test_fujitsu_solver_decodes_client_result` を追加し、`PYTHONPATH=. pytest tests/test_qubo_engine_token_resolution.py tests/test_qubo_solver_backends.py -q` を全件グリーン確認。
- 2025-10-05T15:25:00Z toy 構成での Annealer 実行計画（SQBM + Fujitsu）とタスク整理を実施。
- 2025-10-05T14:26:30Z Fujitsu DA4 新トークン `DA/UhiLJtReaetNHBfNMZJoZg4zOVX2acCG` を受領し、Phase D のトークン情報を更新。
- 2025-10-05T14:00:27Z `scripts/annealer/run_annealer_sampling.py --config config/reference/qubo_toy.toml --solver-modes sqbm` を実行し、annealer_sqbm で 5 解を取得。続けて fujitsu-da4 を試したが Amplify 401 Unauthorized。
- 2025-10-04 以前の作業ログ（AptamerRunner スイープ、Locarna パイプライン構築など）

> 以降の詳細ログは Git履歴および `artifacts/`、`docs/` を参照。
