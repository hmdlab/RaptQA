# タスク: Structural Feature Expansion（構造クラスタリング → RBM 生成パイプライン）

## ゴール（2025-10-04 更新）
- **AptamerRunner** を基盤に、配列 + 二次構造情報から高速にクラスタリングし、クラスタ ID とクラスタ別特徴を RBM 学習へ接続する。
- グラフ生成後のクラスタリングは **NetworkX + Louvain などのヘッドレス手法**で完結させ、GUI 依存を排除する。
- クラスタ単位で MSA・統計を取得し、可視層入力を MSA トークン主体に切り替えつつ、フォールバック（raw one-hot）も維持する。
- RBM（TemperatureDependent / SingleBeta）で学習→評価→配列生成まで end-to-end を実行し、生成物・メトリクスを成果物として残す。
- パイプラインと計測結果を `docs/performance_notes.md` / `docs/development_plan.md` / `docs/structural_toolchain_installation.md` に同期する。

---
## フェーズA: 構造付与とグラフ生成（AptamerRunner）
- [x] `predict-structures` を RAPT3 subset/本番構成で実行し、dot-bracket 付き FASTA とエネルギー情報を `tmp/clustering_bench/aptamer_runner/predict/<dataset>/` に保存。実行コマンドと runtime を `artifacts/raptr3/benchmarks/*/aptamer_runner_predict*.log` へ記録。
- [x] `create-graph` の各種パラメータ（`-t`, `--max_edit_dist`, `--max_tree_dist`, `--num_batches`）を検証し、576k エッジ規模のグラフを再現。コマンド・実測値を `clustering_summary.json` に追記。
- [x] パラメータスイープ（例: `-e {4,6,8}`, `-d {15,20,25}`）を自動化するスクリプトを `scripts/performance/run_aptamer_graph_sweep.py` として追加し、各ケースのノード/エッジ数・runtime を JSON で保存。（2025-10-04）
- [x] グラフ生成結果の整合性テスト（XGMML 属性チェック、edge weight 取得可否）を `tests/performance/test_aptamer_graph_integrity.py` に追加し、CI で最小サンプルを検証。（2025-10-04）

## フェーズB: ヘッドレスクラスタリング（NetworkX + Louvain/Leiden）
- [x] NetworkX + Louvain (`python-louvain`) でクラスタ割当を計算し、`artifacts/raptr3/benchmarks/<date>/aptamer_runner_clusters_louvain.tsv/json` を生成。クラスタ数・最大サイズを `performance_notes.md` に反映。
- [x] Leiden など別手法にも対応する共通ラッパー `scripts/clustering/graph_partition.py` を作成し、アルゴリズム選択・シード・閾値を CLI 引数化。（2025-10-04）
- [x] クラスタリング結果の安定性を測る指標（Adjusted Rand Index、モジュラリティ/AMI）を算出し、parameter sweep とともに `artifacts/raptr3/benchmarks/20251004/aptamer_runner_graph_sweep_ed4-8_td15-25/partition_eval.json` に格納。（2025-10-04、Leiden は未導入環境のため Louvain のみ計測）
- [x] Louvain/Leiden のクラスタリングを toy データで検証するユニットテストを `tests/performance/test_graph_partition.py` に追加。（2025-10-04）

## フェーズC: クラスタ別 MSA と特徴量整備
- [x] MAFFT `--6merpair (--memsavetree)` で RAPT3 全量のガイドツリーを生成し、`scripts/cluster/mafft_tree_cluster.py` で K 分割（メドイド代表優先）するワークフローを確立。`--treeout` ログと代表 FASTA/TSV を `artifacts/raptr3/mafft_tree/` に保存。
- [x] 代表 FASTA を入力とした AptamerRunner (`predict-structures` → `create-graph --spawn`) の実測を取得し、K ≈ 10k／25k で 1 時間以内に完走することを確認。クラスタ割当 TSV を元配列に戻すリレーションファイルを整備。
- [x] 元配列にクラスタ割当を再付与し、クラスタ単位で MAFFT `--xinsi` を実行するパイプラインを `scripts/preprocess/run_mafft_on_clusters.py` 周辺に組み込み、アラインメント／信頼度を `artifacts/struct_cache/rapt3/cluster_msa/<cluster>` に保存。
- [x] MSA 生成結果を manifest（alignment_path、reliability_path、cluster_metadata）として正規化し、StructFeaturePipeline から参照できるよう `scripts/preprocess/generate_cluster_manifest.py` を整備。
- [x] フォールバックとして raw sequence one-hot を維持し、旗 `include_base_one_hot` に基づき visible 層へ最終入力を切り替えるテストを更新 (`tests/config/test_struct_feature_sequence_only.py` など)。

## フェーズD: RBM 学習・サンプリング統合
- [ ] Annealer 出力 CSV/JSON を構造メタデータ付きで再生成できるポストプロセスを整備する。
  - Annealer 成果物 (QUBO CSV) を構造キャッシュ (`features.pt`) と突き合わせ、配列に加えてクラスタ ID、MSA トークン、dot-bracket などを列として追記する。
  - MSA の場合はギャップ文字 (`-`) を除去して配列復元し、クラスタ ID・信頼度を付与する。dot-bracket は `concat_base_one_hot` 設定に応じて配列復元パスを分岐し、source・構造文字列等を記録する。
  - `enable_msa_consensus=true` で生成されたクラスタコンセンサス構造 (`RNAalifold` 出力) を CSV/JSON に出力し、ΔG/Sci をメタ情報として残す。
  - 既存の解析スクリプト・テストが新しい列構成に追随するよう調整し、`pytest` を追加。
- [x] TemperatureDependentRBM 用設定をアップデートし、AptamerRunner クラスタ ID + MSA 特徴を読み込む学習パイプラインを `config/reference/rapt3_struct_clusters.toml` として整備。
- [x] `tests/training/test_temperature_struct_cluster_pipeline.py` を追加し、学習→評価→サンプリングの最小ケースを通す。生成結果を `artifacts/struct_cache/rapt3/samples/20251004/` へ保存。
- [x] SingleBetaRBM でも同じクラスタ特徴を利用するスモークテスト (`tests/training/test_singlebeta_struct_cluster_smoke.py`) を実装。
- [x] サンプリング結果と元クラスタの分布を比較する分析スクリプト `scripts/analysis/compare_cluster_sampling.py` を追加し、KL divergence・top-n overlap を記録。
- [ ] Amplify/SQBM+/Fujitsu DA 実機モードで QUBO サンプリングを実行し、生成配列・solver メタデータ・runtime を `artifacts/struct_feature_experiments/rapt3_full/` 配下に保存。Amplify トークンを環境変数経由で注入し、`selex_rbm.cli.qubo` の `--solver-mode {sqbm,fujitsu-da4}` について回帰テスト (`pytest tests/training/test_temperature_struct_cluster_pipeline.py::test_qubo_solver_modes -q`) を整備する。実行コマンドと成果物パスを tasks ログに記録。
  - [x] pytest `tests/training/test_temperature_struct_cluster_pipeline.py::test_qubo_solver_modes` / `tests/test_qubo_engine_token_resolution.py` 実行 (2025-10-05)。
  - [x] SQBM annealer ラン実施 (`scripts/annealer/run_annealer_sampling.py --solver-modes sqbm`, 出力: `artifacts/struct_feature_experiments/rapt3_full/annealer_toy/annealer_sqbm/`, 2025-10-05T13:59Z)。
  - [x] Fujitsu DA4 ラン: 2025-10-05T15:45:58Z に `scripts/annealer/run_annealer_sampling.py --config config/reference/qubo_toy.toml --solver-modes sqbm,fujitsu-da4 --top-k 5 --num-solves 5 --timeout-ms 2000 --ignore-failures` を新トークン `DA/UhiLJtReaetNHBfNMZJoZg4zOVX2acCG` で再実行し成功。出力は `artifacts/struct_feature_experiments/rapt3_full/annealer_toy/annealer_fujitsu-da4/qubo_solutions_20251005_154558.csv` (objective=0.0, 解数=1) と `annealer_summary.json` に success として記録済み。続いて 2025-10-05T15:53:28Z にパラメータを `top_k=10`, `num_solves=20`, `timeout_ms=10000` へ拡張し、`artifacts/struct_feature_experiments/rapt3_full/annealer_toy_tuned/annealer_fujitsu-da4/` で 10 解 (objective 範囲 [-0.5445, -0.4993]) を取得。
  - [ ] RAPT3 本番構成 (`config/reference/rapt3_struct_clusters.toml` → annealer 用 QUBO 設定) で TemperatureDependentRBM を学習・評価 → SQBM+/Fujitsu DA4 ハードウェアに投入し、生成配列 CSV・metadata を `artifacts/struct_feature_experiments/rapt3_full/annealer_{mode}/` に保存。runtime・objective 分布・サマリー JSON を tasks ログに追加し、必要なら manifest を更新。

## フェーズE: 比較・ドキュメント更新
- [x] `docs/development_plan.md` のマイルストーンを「AptamerRunner → ヘッドレスクラスタリング → RBM」の流れに更新。
- [x] `docs/structural_toolchain_installation.md` に AptamerRunner / Docker / Python ツール群の導入手順を記載し、旧 RaptRanker-only 記述を整理。
- [x] `clustering_summary.json` のスキーマを更新（アルゴリズム、閾値、クラスタ統計、RBM テスト結果）し、差分テストを `tests/docs/test_performance_notes.py` に追加。
- [x] 既存コード・設定・ドキュメントから RaptRanker 固有フローへの依存や記述を廃止し、AptamerRunner ベースを標準に統一。

## フォローアップ（end-to-end 完了後）
- dot-bracket（二次構造文字列）の直接トークン化モードと MSA ベース入力の性能比較（RBM 学習・サンプリングも含む）
- dot-bracket 直接入力と MSA ベース入力のハイブリッド化（可視層チャネルの自動選択、クラスタごとの重み付け）
- Galaxy/GraphClust2・RNAscClust 環境構築と、AptamerRunner との性能・品質比較
- 生成配列に対するdot-bracket 出力を学習に使用する方法の検討（生成サンプルの dot-bracket を RNAfold などで推定したものを学習にどう使うのかを検討する。）

## フェーズF: dot-bracket 直接トークン化評価
- [x] dot-bracket 直接トークン化用ビルダーを設計し、入力として塩基 one-hot + dot-bracket one-hot を併用できる `StructFeaturePipeline` オプションを実装（AptamerRunner 由来の構造か RNAfold 単独かを比較し、最終的な標準経路を選定）。
  - dot-bracket の one-hot は各位置で塩基 one-hot を縦連結した上で dot-bracket one-hot を追加し、マスクチャンネルで欠損ポジションを表現する。
  - dot-bracket 計算は AptamerRunner の既存成果物を既定としつつ、RNAfold 単独モードも fallback として再利用できるようにする。
  - 生成系では dot-bracket チャネルを無視しつつも、評価指標として dot-bracket 一致度を記録し、構造ロゴ生成に活用する。
- [x] dot-bracket モードを有効化する設定 (`config/tests`, `config/reference`) を整備し、MSA ベースとの切り替えトグル・キャッシュキー・manifest メタデータを拡張。構造ファイルのソース（AptamerRunner / RNAfold）を manifest に記録する。
- [ ] RBM トレーニング/評価実験（TemperatureDependent・SingleBeta）で dot-bracket vs MSA を比較し、学習曲線・サンプル多様性・再現率を `artifacts/` に記録。
- [ ] ロゴ・可視化パイプラインを更新し、塩基ロゴと dot-bracket ロゴ（構造ポジション毎の頻度 heatmap）を生成。生成サンプルでは dot-bracket チャネルを無視するが、評価ログには dot-bracket 一致度を追加。
- [ ] 実験結果（性能差、計測コスト、推奨フロー）を `docs/performance_notes.md` / `docs/development_plan.md` に反映し、Phase F 完了条件を明文化。

---
## 参考リンク・メモ
- Fixstars Amplify SQBM+ token: SQBM+2/n440KnB5e6DTx5L5kGBNxe7TXBAqrrRF
- Fujitsu Digital Annealer token: DA/UhiLJtReaetNHBfNMZJoZg4zOVX2acCG
- Annealer-backed sequence generation regression tests are documented in `.sdd/specs/structural-feature-expansion/tasks.md` Phase D; run `PYTHONPATH=. pytest tests/training/test_temperature_struct_cluster_pipeline.py -q` and `PYTHONPATH=. pytest tests/training/test_singlebeta_struct_cluster_smoke.py -q` to cover the RBM sampling path with these tokens.
- Pending: run an actual Amplify/DA sampling sweep (e.g. `python -m selex_rbm.cli.qubo --config <cfg> --solver-mode sqbm`) to generate new sequences end-to-end; record runtime, solver mode, and outputs under `artifacts/` once executed.
- `tmp/clustering_bench/aptamer_runner/predict/` … AptamerRunner 出力（構造付き FASTA、グラフ、ログ）
- `artifacts/raptr3/benchmarks/20251004/` … Louvain クラスタリング結果、runtime ログ
- `docs/performance_notes.md` … 最新計測のまとめ（AptamerRunner 関連行を 2025-10-04 に更新済み）


AptamerRunner + Louvain によるクラスタリングを標準フローとし、MSA と RBM 学習・生成まで一気通貫で実施し、成果物・ログを artifacts 配下に集約する。
### 進捗ログ
- 2025-10-06T00:45:00Z Phase D の本番フローを点検し、RAPT3 用 Annealer サンプリングが未完了であることを確認。toy ラン成果物 (`artifacts/struct_feature_experiments/rapt3_full/annealer_toy*`) を参照しつつ、本番 struct 実験 (`config/reference/rapt3_struct_clusters.toml` → annealer QUBO) の実行・成果物整理を残タスクとして再アサイン。
- 2025-10-05T16:24:55Z `PYTHONPATH=. python scripts/performance/run_struct_feature_experiment.py --config tmp/toy_struct_experiment_manifest.toml --modes dot=dot_bracket,msa=msa --output-root artifacts/struct_feature_experiments/toy_struct_concat` を実行。dot モードは concat_base_one_hot=true で visible_dim=120、MSA モードは precomputed manifest 利用で visible_dim=90 を取得。manifest 未収録シーケンスはスキップされたが、`struct_feature_summary.md` に差分 (dot - msa = 30) を記録。
- 2025-10-05T16:33:40Z `python -m scripts.preprocess.build_msa_from_dataset --data-dir data/toy_data_10/processed/counts --output-root artifacts/struct_cache/toy_struct_msa_generated --clusters 10 --max-per-cluster 50 --threads 1 --max-clusters 10` で toy データ全件の mlocarna アラインメントを生成し、続けて `python scripts/preprocess/generate_msa_manifest.py artifacts/struct_cache/toy_struct_msa_generated --output artifacts/struct_cache/toy_struct_msa_manifest_full.json --dataset-dir data/toy_data_10/processed/counts --sequence-length 10` で manifest を作成。再度 `PYTHONPATH=. python scripts/performance/run_struct_feature_experiment.py --config tmp/toy_struct_experiment_manifest_full.toml --modes dot=dot_bracket,msa=msa --output-root artifacts/struct_feature_experiments/toy_struct_concat` を実行し、スキップ無しで dot (visible_dim=120) vs msa (visible_dim=90) を取得。`struct_feature_summary.md` と `.json` に統合結果を反映。
- 2025-10-05T16:40:12Z 学習比較用に `tmp/toy_struct_experiment_train.toml` を作成し、`PYTHONPATH=. python scripts/performance/run_struct_feature_experiment.py --config tmp/toy_struct_experiment_train.toml --modes dot=dot_bracket,msa=msa --output-root artifacts/struct_feature_experiments/toy_struct_train` を実行。各モード 1 epoch 学習で visible_dim=120 (dot), 90 (msa) を確認し、`struct_feature_summary.md` / `reports/summary.json` に loss_estimate=1.0 の基準値を記録。`PYTHONPATH=. pytest tests/training/test_struct_feature_experiment.py::test_run_struct_feature_experiment_writes_summaries -q` を再実行しグリーン確認。
- 2025-10-05T16:18:20Z `PYTHONPATH=. python scripts/performance/run_struct_feature_experiment.py --config tmp/toy_struct_experiment_minimal.toml --modes dot=dot_bracket --output-root artifacts/struct_feature_experiments/toy_struct_concat` を実行し、dot-bracket モードのメタデータ（concat_base_one_hot=true）を `struct_feature_summary.md` と `struct_feature_experiments.json` に記録。LocARNA 未導入のため MSA モードは後日環境準備後に再試行する。
- 2025-10-05T16:05:12Z dot-bracket 直接トークナイザを実装し、base one-hot と dot-bracket one-hot を連結する `concat_base_one_hot` フラグを追加。`DotBracketFeatureBuilder` / `RNAfoldDotBracketBuilder` を更新し、`tests/preprocess/test_dot_bracket_feature_builder.py` と `tests/training_services/test_dataset_dot_bracket.py` の新ケースをグリーン確認。
- 2025-10-05T15:53:28Z Fujitsu DA4 パラメータを `top_k=10`, `num_solves=20`, `timeout_ms=10000` に引き上げて再サンプリング。`artifacts/struct_feature_experiments/rapt3_full/annealer_toy_tuned/` に 10 解 (例: AGGGUUAAUC, AUGGGGAAUG) を保存し、objective 範囲 [-0.5445, -0.4993] を確認。
- 2025-10-05T15:57:45Z `PYTHONPATH=. pytest tests/test_qubo_engine_token_resolution.py tests/test_qubo_solver_backends.py -q` を再実行し、Fujitsu デコード拡張と追加ユニットテストがグリーンであることを再確認。
- 2025-10-05T15:46:05Z Fujitsu DA4 annealer を再実行し、`scripts/annealer/run_annealer_sampling.py --config config/reference/qubo_toy.toml --solver-modes sqbm,fujitsu-da4 --top-k 5 --num-solves 5 --timeout-ms 2000 --ignore-failures` で 1 解 (sequence=AAAAAAAAAA, objective=0.0) を取得。`annealer_summary.json` を success に更新し、`artifacts/struct_feature_experiments/rapt3_full/annealer_toy/annealer_fujitsu-da4/` に CSV・metadata・summary を保存。
- 2025-10-05T15:42:18Z QUBO solver の Fujitsu decode を拡張し、Amplify `client_result.qubo_solution.solutions` からも値を復元できる fallback を実装。`tests/test_qubo_solver_backends.py::test_fujitsu_solver_decodes_client_result` を追加し、`PYTHONPATH=. pytest tests/test_qubo_engine_token_resolution.py tests/test_qubo_solver_backends.py -q` を実行して全件グリーン確認。
- 2025-10-05T15:25:00Z 本日の作業計画を整理: (1) 401 → 0 解失敗の調査とテスト追加、(2) Fujitsu decode 実装修正、(3) SQBM+Fujitsu 実機 run の再実行と成果物整理、(4) tasks.md/ドキュメント更新・記録までを完了させる方針を確定。
- 2025-10-05T14:26:30Z Fujitsu DA4 新トークン `DA/UhiLJtReaetNHBfNMZJoZg4zOVX2acCG` を受領し、Phase D のトークン情報を更新。次回ハードウェア実行で利用予定。
- 2025-10-05T14:25:15Z Fujitsu DA4 ハードウェア実行はサポート対応待ち（401継続）。トークン再取得後に再実行するまで工程停止。
- 2025-10-05T14:24:12Z Fujitsu DA4 トークンは依然 401 応答のため、サポートからの再発行待ちとした。追加のコード変更は無し。
- 2025-10-05T14:21:20Z `scripts/annealer/run_annealer_sampling.py --solver-modes sqbm,fujitsu-da4 --ignore-failures` を実行。SQBM は新規 5 配列 (`qubo_solutions_20251005_142119.csv`) を生成し、annealer_summary.json に成功/失敗を記録。Fujitsu DA4 は引き続き RuntimeError: all solves failed (401) を返答。
- 2025-10-05T14:21:30Z SQBM 出力 5 件の objective 範囲 [-0.5445, -0.5237] (mean=-0.5380, σ=0.0075)・シーケンス重複なしを確認。
- 2025-10-05T14:19:52Z Fujitsu DA4 トークン問題について Amplify/Fujitsu サポートへの連絡を todo として明記。
- 2025-10-05T14:16:10Z annealer runner を強化し、モード毎の成功/失敗を要約 JSON に記録・stderr 中断を回避。pytest tests/scripts/test_run_annealer_sampling.py などを追加して緑確認。
- 2025-10-05T14:12:19Z Fujitsu DA4 annealer を再実行 (環境変数 AMPLIFY_TOKEN_* を全て設定)。Amplify API が 401 Unauthorized を返し全 solve 失敗、成果物は resolved config のみ。
- 2025-10-05T14:13:10Z SQBM annealer 出力 (`annealer_sqbm/`) を確認。toy run 用に top_k=5/num_solves=5 を使用し 5 配列を取得。RAPT3 本番構成では既定値 (top_k=200, num_solves=10, timeout_ms=2000) を維持する方針を確認。
- 2025-10-05T16:45:00+00:00 Amplify/DA 実機サンプリング未実施のため Phase D に TODO を追加。実行コマンド記録と pytest 回帰拡張を計画。
- 2025-10-05T14:00:27Z `scripts/annealer/run_annealer_sampling.py --config config/reference/qubo_toy.toml --solver-modes sqbm` を実行し、annealer_sqbm で 5 解を取得 (`artifacts/struct_feature_experiments/rapt3_full/annealer_toy/annealer_sqbm`). 続けて fujitsu-da4 を試行したが Amplify 401 Unauthorized で全 solve 失敗 (token 確認要)。
- 2025-10-05T13:59:00Z toy QUBO config の checkpoint_dir/epoch を実在する 5-epoch 結果へ更新し、annealer スクリプトで利用可能に調整。
- 2025-10-05T13:56:53Z pytest: tests/test_qubo_engine_token_resolution.py, tests/test_qubo_solver_backends.py, tests/training/test_temperature_struct_cluster_pipeline.py::test_qubo_solver_modes を実行し全件グリーン。
- 2025-10-05T13:55:52Z `scripts/annealer/run_annealer_sampling.py` を追加し、SQBM/Fujitsu annealer モードを一括実行できるよう整理 (top_k/num_solves/timeout オーバーライド対応)。
- 2025-10-05T13:54:42Z QUBO リファレンス TOML からハードコード済みトークンを撤去し、環境変数利用コメントを追記。
- 2025-10-05T13:53:45Z QUBO エンジンへ環境変数トークン解決を実装し、SQBM/Fixstars/Fujitsu 各モードの pytest (engine/token_resolution, training::test_qubo_solver_modes) を追加。resolved config ではトークンを `<env:...>` 表記にマスク。
- 2025-10-05T13:49:35Z Amplify/DA 実機テスト着手前に手順整理: (1) toy/reference QUBO config と tokens 確認、(2) CLI/エンジンでのトークン解決と solver mode サポートを点検し必要なら改修、(3) pytest へ solver mode カバレッジ追加、(4) toy データで SQBM/Fujitsu ラン実行し成果物記録、(5) tasks.md と docs を更新し commit。
- 2025-10-05T11:34:51+00:00 dot-bracket 設定/manifest 強化を実装。`StructDotBracketConfig` に `source` を追加し CLI フラグ (`--struct-dot-bracket-fasta`/`--struct-dot-bracket-source`) と連動、DatasetService が FASTA パスと source を cache manifest・metadata に記録するよう更新。Toy config・builder/dataset/CLI テストを拡張し、`PYTHONPATH=. pytest tests/preprocess/test_dot_bracket_feature_builder.py tests/training_services/test_dataset_dot_bracket.py tests/config/test_struct_feature_dot_bracket_only.py tests/cli/test_struct_feature_flags.py -q` で検証。
- 2025-10-05T13:32:53+00:00 Swapped short/long experiment configs to `artifacts/struct_cache/rapt3/mafft_full_manifest.json` (covers 117,423 seqs). Verified via tests/config/test_reference_struct_features.py. Remaining TODO: regenerate manifest only if future clustering updates land; otherwise reuse mafft_full for long-run and dry-run scenarios.
- 2025-10-05T13:30:08+00:00 GPU short-run (120-epoch request) plan refined: analysed struct_msa_manifest_full (covers 183/117423 seqs) and noted clusters 0095/0193 unmatched. Drafted long-run template config at config/reference/rapt3_struct_experiment_long.toml (100k epochs, batch 65,536, checkpoint every 1k) and scheduled pre-flight steps: (1) regenerate full manifest via generate_msa_manifest.py using cluster_fastas with dataset id remap, (2) dry-run 5k-seq subset per tasks 61 before full execution, (3) coordinate V100 allocation for two passes (dot_bracket / msa) with ~36h wall-clock each.
- 2025-10-05T11:44:35+00:00 dot-bracket `source=rnafold` の自動生成パスを追加。RNAfold 呼び出しビルダーを実装し、DatasetService が source に応じて FASTA ベース/オンザフライを切り替え。CLI・コンフィグ・パイプラインテストを更新し、`PYTHONPATH=. pytest tests/preprocess/test_dot_bracket_feature_builder.py tests/training_services/test_dataset_dot_bracket.py tests/config/test_struct_feature_dot_bracket_only.py tests/cli/test_struct_feature_flags.py -q` および `PYTHONPATH=. pytest tests/config/test_struct_feature_config.py -q` をグリーン確認。
- 2025-10-05T11:51:58+00:00 dot-bracket 専用トレーナースモーク (`tests/training/test_struct_feature_dot_bracket_smoke.py`) を追加し、StubPipeline 由来の dot-bracket メタデータが struct_feature_summary・summary.json に反映されることを検証。`PYTHONPATH=. pytest tests/training/test_struct_feature_dot_bracket_smoke.py tests/config/test_struct_feature_dot_bracket_only.py tests/preprocess/test_dot_bracket_feature_builder.py tests/training_services/test_dataset_dot_bracket.py tests/cli/test_struct_feature_flags.py -q` を完走。
- 2025-10-05T11:55:08+00:00 dot-bracket vs MSA 比較実験の骨組みを `selex_rbm/training/experiments.py` に整備し、`scripts/performance/run_struct_feature_experiment.py` から呼び出せるように実装。StubPipeline を用いた単体テスト (`tests/training/test_struct_feature_experiment.py`) で集計 JSON の生成を検証し、`PYTHONPATH=. pytest tests/training/test_struct_feature_experiment.py tests/training/test_struct_feature_dot_bracket_smoke.py tests/config/test_struct_feature_dot_bracket_only.py tests/preprocess/test_dot_bracket_feature_builder.py tests/training_services/test_dataset_dot_bracket.py tests/cli/test_struct_feature_flags.py -q` を完走。
- 2025-10-05T11:57:23+00:00 `PYTHONPATH=. python scripts/performance/run_struct_feature_experiment.py --config config/tests/toy_struct_dot_bracket.toml --modes dot=dot_bracket,msa=msa --output-root artifacts/struct_feature_experiments/toy_struct_stub` を StubPipeline ベースで実行し、`artifacts/struct_feature_experiments/toy_struct_stub/{dot,msa}/struct_feature_summary.json` と集計ファイルを生成。
- 2025-10-05T12:01:03+00:00 `artifacts/struct_feature_experiments/toy_struct_stub/struct_feature_experiments.json` を集計し、比較サマリー `struct_feature_summary.md` を同ディレクトリに生成。dot-bracket (visible_dim=42, source=aptamer_runner) と MSA (visible_dim=36) の差分を記録。
- 2025-10-05T13:26:41+00:00 `PYTHONPATH=. python scripts/performance/run_struct_feature_experiment.py --config config/reference/rapt3_struct_experiment_short.toml --modes dot=dot_bracket,msa=msa --output-root artifacts/struct_feature_experiments/rapt3_short` を Tesla V100 (CUDA 12.9) 上で実行。dot-bracket / MSA それぞれ 120 エポック要求→10 エポック完了で可視次元 280 / 360 を取得し、`struct_feature_summary.md` と mode 別 `reports/summary.json` を生成。実行時間は約 110 秒で、MSA manifest で cluster 0095/0193 のみ空ヒット（ログ警告）だったため後続の manifest 精査 TODO に記録。
- 2025-10-05T15:07:42+00:00 dot-bracket レイアウト/メタデータを拡張し、`StructFeatureLogger`・`DatasetService` が dot_bracket_tokens / mask_channels / include_base_one_hot を記録するよう更新。対応するテスト（logger・dataset・smoke）を追加し、`StructFeatureLayout` の扱いを全ブロックで統一。
- 2025-10-05T15:12:18+00:00 `selex_rbm/training/experiments.py` を拡張し、モード別サマリー JSON に include_base_one_hot 等を追加するとともに Markdown 集約 (`struct_feature_summary.md`) を自動生成。RAPT3 短縮比較用コンフィグ `config/reference/rapt3_struct_experiment_short.toml` を作成し、参照コンフィグテストを更新。
- 2025-10-05T11:25:35+00:00 dot-bracket 向けの RED→GREEN サイクルを実施。builder/store/dataset/config に対するテストを追加し、dot-bracket マスク生成・レイアウト mask_channels・FASTA 正規化を実装。`PYTHONPATH=. pytest tests/preprocess/test_dot_bracket_feature_builder.py tests/data/test_struct_feature_store.py::test_dot_bracket_features_extend_layout_and_masks tests/training_services/test_dataset_dot_bracket.py tests/config/test_struct_feature_dot_bracket_only.py -q` がグリーン確認。
- 2025-10-05T11:17:38+00:00 Phase F dot-bracket 直接トークン化の計画を詳細化し、builder 要件・manifest 記録・生成時の評価指標までタスク化。以降は dot-bracket テスト追加→実装→比較実験の順で進める予定。
- 2025-10-05T10:32:45+00:00 `scripts/setup/verify_struct_tools.sh` を AptamerRunner 必須チェックに更新し、developer/temperature run docs から RaptRanker 必須記述を撤去。RaptRanker は legacy optional として整理し、`pytest tests/docs/test_clustering_summary.py tests/docs/test_performance_notes.py -q` を再実行。
- 2025-10-05T10:28:34+00:00 `docs/performance_notes.md` の RaptRanker セクションをレガシー扱いへ整理し、標準フローを AptamerRunner → Louvain → MAFFT として明示。`pytest tests/docs/test_clustering_summary.py tests/docs/test_performance_notes.py -q` がグリーンで実行完了。
- 2025-10-05T10:26:08+00:00 `artifacts/raptr3/benchmarks/clustering_summary.json` を再構成し、AptamerRunner グラフスイープ統計・Louvain モジュラリティ・RBM サービス回帰テスト結果を統合。`tests/docs/test_clustering_summary.py` を追加して新スキーマを検証し、`pytest tests/docs/test_clustering_summary.py tests/docs/test_performance_notes.py -q` がグリーンで完了。
- 2025-10-05T10:19:29+00:00 `docs/structural_toolchain_installation.md` を AptamerRunner/Docker フロー中心に更新し、RaptRanker 依存を撤去。必須ツールは AptamerRunner + MAFFT、任意ツールは LocARNA/ViennaRNA として整理。
- 2025-10-05T10:17:16+00:00 `docs/development_plan.md` の Phase ステータス表と Current Focus を更新し、構造特徴拡張 (AptamerRunner → ヘッドレスクラスタリング → RBM) の進捗と今後の Phase E/F 作業を反映。
- 2025-10-05T10:16:25+00:00 sequence-cluster map generation planning noted (no implementation changes this iteration).
- 2025-10-05T10:12:10+00:00 `scripts/analysis/compare_cluster_sampling.py` を新設し、クラスタメタデータとシーケンス→クラスタ対応から KL divergence・L1 距離・Top-N オーバーラップを算出する分析 CLI を追加。`tests/scripts/test_compare_cluster_sampling.py` で直接関数と CLI を検証し、`pytest tests/scripts/test_compare_cluster_sampling.py -q` がグリーンで完了。
- 2025-10-05T10:07:05+00:00 `tests/training/test_singlebeta_struct_cluster_smoke.py` を追加し、SingleBetaRuntimeConfig を有効化した StructFeature パイプライン構成で学習→SingleBeta サマリ生成までをスタブ実行するスモークテストを実装。struct_features サマリと single_beta_summary.json の生成を検証し、`pytest tests/training/test_singlebeta_struct_cluster_smoke.py -q` がグリーンで完了。
- 2025-10-05T10:03:43+00:00 `tests/training/test_temperature_struct_cluster_pipeline.py` を新設し、Stub Pipeline/Mock Dataset で TemperatureDependentRBM 向け構造クラスタ構成の学習→評価→サンプリングを擬似実行する回帰テストを追加。Evaluation/SamplingEngine をモンキーパッチして構造トグルと成果物出力を検証し、`pytest tests/training/test_temperature_struct_cluster_pipeline.py -q` がグリーンで完了。
- 2025-10-05T09:38+00:00 `config/reference/rapt3_struct_clusters.toml` を追加し、構造クラスタ manifest (`./artifacts/struct_cache/rapt3/cluster_manifests/rapt3_struct_clusters_manifest.json`) を参照する TemperatureDependentRBM 設定を整備。`generate_cluster_manifest.py`／`generate_msa_manifest.py`／`build_msa_from_relation.py` に `--[no-]include-base-one-hot` を導入し、manifest に base one-hot フラグと alignment root を記録。`tests/scripts/test_generate_msa_manifest.py`・`tests/scripts/test_generate_cluster_manifest.py`・`tests/scripts/test_build_msa_from_relation.py`・`tests/config/test_struct_feature_sequence_only.py`・`tests/training/test_struct_feature_rapt3_config.py` を更新し、`pytest tests/scripts/test_generate_msa_manifest.py tests/scripts/test_generate_cluster_manifest.py tests/scripts/test_build_msa_from_relation.py tests/config/test_struct_feature_sequence_only.py tests/training/test_struct_feature_rapt3_config.py -q` がグリーンで完了。
- 2025-10-05T09:35+00:00 `scripts/preprocess/generate_cluster_manifest.py` を追加し、MAFFT 出力と relation JSON を統合した manifest 生成を自動化。`generate_msa_manifest.py` に `--include-base-one-hot` を追加し、manifest に base one-hot 可否を記録。`tests/scripts/test_generate_cluster_manifest.py`・`tests/scripts/test_generate_msa_manifest.py`・`tests/config/test_struct_feature_sequence_only.py` を更新し、`pytest tests/scripts/test_generate_msa_manifest.py tests/scripts/test_generate_cluster_manifest.py tests/scripts/test_build_msa_from_relation.py tests/config/test_struct_feature_sequence_only.py -q` がグリーンで完了。
- 2025-10-05T09:21+00:00 `scripts/preprocess/build_msa_from_relation.py` を実装し、代表リレーション JSON からクラスタ FASTA を再生成後に `run_mafft_on_clusters` (`--mafft-args=--xinsi`) を呼び出すパイプラインを整備。スタブ MAFFT を用いた回帰テスト `tests/scripts/test_build_msa_from_relation.py` を追加し、`pytest tests/scripts/test_build_mafft_tree_workflow.py tests/scripts/test_run_aptamer_on_representatives.py tests/scripts/test_build_msa_from_relation.py -q` がグリーンで完了。
- 2025-10-05T09:16+00:00 `scripts/cluster/run_aptamer_on_representatives.py` を実装し、MAFFT 代表 FASTA から AptamerRunner `predict-structures` + `create-graph --spawn` を自動化。代表ノードと元配列を束ねる `representative_relation.{tsv,json}` を生成し、スタブ実行で回帰テスト `tests/scripts/test_run_aptamer_on_representatives.py` を追加。`pytest tests/scripts/test_build_mafft_tree_workflow.py tests/scripts/test_run_aptamer_on_representatives.py -q` がグリーンで完了。
- 2025-10-05T16:25:00+00:00 `scripts/cluster/build_mafft_tree_workflow.py` を追加し、MAFFT (`--6merpair --memsavetree --treeout`) 実行から `mafft_tree_cluster.py` 呼び出しまでを自動化。スタブ MAFFT を用いた回帰テスト `tests/scripts/test_build_mafft_tree_workflow.py` を実装し、`pytest tests/scripts/test_build_mafft_tree_workflow.py -q` がグリーンで完了。ワークフロー要約 JSON を `workflow_summary.json` に保存する設計を確定。
- 2025-10-05T08:05:00+00:00 MAFFT ガイドツリー → 代表抽出 → AptamerRunner → クラスタ別 MAFFT → RBM 入力という実装フローに整理。MMseqs2/Starcode 等で圧縮できなかったタスクを撤回し、MAFFT 由来代表列を中心に再設計する方向へ更新。
- 2025-10-05T02:30:00+00:00 MMseqs2→AptamerRunner 並列フローによる RAPT3 全量完走条件の探索を Phase C の先頭タスクとして追加し、AptamerRunner 実行時に `--spawn` と適切な並列設定を必須化する方針を明記。
- 2025-10-04T16:36:44+00:00 `scripts/performance/run_aptamer_graph_sweep.py` を新規作成し、AptamerRunner `create-graph` のパラメータスイープを自動化。XGMML からノード/エッジ数を抽出して JSON に保存する処理と、スタブランナーによる単体テスト `tests/performance/test_run_aptamer_graph_sweep.py` を追加。pytest 単体 (`pytest tests/performance/test_run_aptamer_graph_sweep.py -q`) がグリーンで完了。
- 2025-10-04T16:42:51+00:00 `scripts/performance/aptamer_graph_utils.py` を追加し、XGMML のノード/エッジ属性検証ロジックを提供。`tests/performance/test_aptamer_graph_integrity.py` を実装して正常系/異常系の属性チェックを固定し、グラフスイープスクリプトが検証ロジックを再利用するよう更新。`pytest tests/performance/test_aptamer_graph_integrity.py tests/performance/test_run_aptamer_graph_sweep.py -q` がグリーンで完了。
- 2025-10-04T17:19:00+00:00 RAPT3 subset 2000 配列で `scripts/performance/run_aptamer_graph_sweep.py --edge-types both --edit-dists 4 6 8 --tree-dists 15 20 25` を docker 版 AptamerRunner で実行。生成物とログを `artifacts/raptr3/benchmarks/20251004/aptamer_runner_graph_sweep_ed4-8_td15-25/` に整理し、`clustering_summary.json`・`docs/performance_notes.md` に sweep 結果を反映。`pytest tests/performance/test_aptamer_graph_integrity.py tests/performance/test_run_aptamer_graph_sweep.py -q` を再実行しグリーン確認。
- 2025-10-04T18:02:00+00:00 `scripts/clustering/graph_partition.py` を新設し、Louvain/Leiden を切り替え可能なヘッドレスクラスタリング CLI として実装。toy XGMML での単体 (`pytest tests/performance/test_graph_partition.py -q`) を追加し、`--min-cluster-size`/`--summary` を含む入出力仕様を固定。
- 2025-10-04T18:21:00+00:00 Louvain 9 通りのクラスタ TSV を `artifacts/raptr3/benchmarks/20251004/aptamer_runner_graph_sweep_ed4-8_td15-25/clusters/` に保存し、`scripts/clustering/evaluate_partition_stability.py` で ARI/AMI を算出。平均 ARI 0.60 / AMI 0.61 を `docs/performance_notes.md` と `clustering_summary.json` に反映し、`pytest tests/performance/test_graph_partition.py tests/performance/test_aptamer_graph_integrity.py tests/performance/test_run_aptamer_graph_sweep.py -q` を再実行してグリーン確認。
- 2025-10-04T20:28:00+00:00 `scripts/preprocess/run_mafft_on_clusters.py` で `mafft --globalpair --maxiterate 1000` を 39 クラスタへ実行。平均 runtime 10.1 s（最大 47.4 s）をサマリーに記録し、整列結果 + ログ + サニタイズ済み入力を `artifacts/struct_cache/rapt3/mafft_from_sweep/` に保存。`pytest tests/scripts/test_run_mafft_on_clusters.py tests/scripts/test_extract_cluster_fastas.py tests/performance/test_graph_partition.py tests/performance/test_aptamer_graph_integrity.py tests/performance/test_run_aptamer_graph_sweep.py -q` がグリーンで完了。
