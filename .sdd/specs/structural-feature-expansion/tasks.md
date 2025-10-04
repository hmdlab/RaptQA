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
- [x] Louvain 出力からクラスタごとの FASTA を生成する `scripts/preprocess/extract_cluster_fastas.py` を実装。（2025-10-04）
- [x] 各クラスタを MAFFT (--xinsi 相当の高精度設定) で整列し、`artifacts/struct_cache/rapt3/mafft_from_sweep/` に alignment + メタデータを保存。10 分以上かかるクラスタは 600 秒でタイムアウトするよう制御を実装。（2025-10-04）
- [ ] MSA 生成結果を manifest（alignment_path、reliability_path、cluster_metadata）として正規化し、StructFeaturePipeline から参照できるよう `scripts/preprocess/generate_cluster_manifest.py` を整備。
- [ ] フォールバックとして raw sequence one-hot を維持し、旗 `include_base_one_hot` に基づき visible 層へ最終入力を切り替えるテストを更新 (`tests/config/test_struct_feature_sequence_only.py` など)。

## フェーズD: RBM 学習・サンプリング統合
- [ ] TemperatureDependentRBM 用設定をアップデートし、AptamerRunner クラスタ ID + MSA 特徴を読み込む学習パイプラインを `config/reference/rapt3_struct_clusters.toml` として整備。
- [ ] `tests/training/test_temperature_struct_cluster_pipeline.py` を追加し、学習→評価→サンプリングの最小ケースを通す。生成結果を `artifacts/struct_cache/rapt3/samples/20251004/` へ保存。
- [ ] SingleBetaRBM でも同じクラスタ特徴を利用するスモークテスト (`tests/training/test_singlebeta_struct_cluster_smoke.py`) を実装。
- [ ] サンプリング結果と元クラスタの分布を比較する分析スクリプト `scripts/analysis/compare_cluster_sampling.py` を追加し、KL divergence・top-n overlap を記録。

## フェーズE: 比較・ドキュメント更新
- [ ] `docs/development_plan.md` のマイルストーンを「AptamerRunner → ヘッドレスクラスタリング → RBM」の流れに更新。
- [ ] `docs/structural_toolchain_installation.md` に AptamerRunner / Docker / Python ツール群の導入手順を記載し、旧 RaptRanker-only 記述を整理。
- [ ] `clustering_summary.json` のスキーマを更新（アルゴリズム、閾値、クラスタ統計、RBM テスト結果）し、差分テストを `tests/docs/test_performance_notes.py` に追加。
- [ ] 既存コード・設定・ドキュメントから RaptRanker 固有フローへの依存や記述を廃止し、AptamerRunner ベースを標準に統一。

## フォローアップ（end-to-end 完了後）
- dot-bracket（二次構造文字列）の直接トークン化モードと MSA ベース入力の性能比較（RBM 学習・サンプリングも含む）
- dot-bracket 直接入力と MSA ベース入力のハイブリッド化（可視層チャネルの自動選択、クラスタごとの重み付け）
- Louvain/Leiden 以外のクラスタリング（例: Leiden + leidenalg、Spectral clustering）での比較試験
- Galaxy/GraphClust2・RNAscClust 環境構築と、AptamerRunner との性能・品質比較

---
## 参考リンク・メモ
- `tmp/clustering_bench/aptamer_runner/predict/` … AptamerRunner 出力（構造付き FASTA、グラフ、ログ）
- `artifacts/raptr3/benchmarks/20251004/` … Louvain クラスタリング結果、runtime ログ
- `docs/performance_notes.md` … 最新計測のまとめ（AptamerRunner 関連行を 2025-10-04 に更新済み）

AptamerRunner + Louvain によるクラスタリングを標準フローとし、MSA と RBM 学習・生成まで一気通貫で実施し、成果物・ログを artifacts 配下に集約する。

### 進捗ログ
- 2025-10-04T16:36:44+00:00 `scripts/performance/run_aptamer_graph_sweep.py` を新規作成し、AptamerRunner `create-graph` のパラメータスイープを自動化。XGMML からノード/エッジ数を抽出して JSON に保存する処理と、スタブランナーによる単体テスト `tests/performance/test_run_aptamer_graph_sweep.py` を追加。pytest 単体 (`pytest tests/performance/test_run_aptamer_graph_sweep.py -q`) がグリーンで完了。
- 2025-10-04T16:42:51+00:00 `scripts/performance/aptamer_graph_utils.py` を追加し、XGMML のノード/エッジ属性検証ロジックを提供。`tests/performance/test_aptamer_graph_integrity.py` を実装して正常系/異常系の属性チェックを固定し、グラフスイープスクリプトが検証ロジックを再利用するよう更新。`pytest tests/performance/test_aptamer_graph_integrity.py tests/performance/test_run_aptamer_graph_sweep.py -q` がグリーンで完了。
- 2025-10-04T17:19:00+00:00 RAPT3 subset 2000 配列で `scripts/performance/run_aptamer_graph_sweep.py --edge-types both --edit-dists 4 6 8 --tree-dists 15 20 25` を docker 版 AptamerRunner で実行。生成物とログを `artifacts/raptr3/benchmarks/20251004/aptamer_runner_graph_sweep_ed4-8_td15-25/` に整理し、`clustering_summary.json`・`docs/performance_notes.md` に sweep 結果を反映。`pytest tests/performance/test_aptamer_graph_integrity.py tests/performance/test_run_aptamer_graph_sweep.py -q` を再実行しグリーン確認。
- 2025-10-04T18:02:00+00:00 `scripts/clustering/graph_partition.py` を新設し、Louvain/Leiden を切り替え可能なヘッドレスクラスタリング CLI として実装。toy XGMML での単体 (`pytest tests/performance/test_graph_partition.py -q`) を追加し、`--min-cluster-size`/`--summary` を含む入出力仕様を固定。
- 2025-10-04T18:21:00+00:00 Louvain 9 通りのクラスタ TSV を `artifacts/raptr3/benchmarks/20251004/aptamer_runner_graph_sweep_ed4-8_td15-25/clusters/` に保存し、`scripts/clustering/evaluate_partition_stability.py` で ARI/AMI を算出。平均 ARI 0.60 / AMI 0.61 を `docs/performance_notes.md` と `clustering_summary.json` に反映し、`pytest tests/performance/test_graph_partition.py tests/performance/test_aptamer_graph_integrity.py tests/performance/test_run_aptamer_graph_sweep.py -q` を再実行してグリーン確認。
- 2025-10-04T18:32:00+00:00 `scripts/preprocess/extract_cluster_fastas.py` で 9 通りの Louvain 割り当てからクラスタ FASTA とメタデータを生成し、`artifacts/raptr3/benchmarks/20251004/aptamer_runner_graph_sweep_ed4-8_td15-25/clusters/` に展開。ユニットテスト (`pytest tests/scripts/test_extract_cluster_fastas.py`) とパフォーマンステスト (`pytest tests/performance/test_graph_partition.py tests/performance/test_aptamer_graph_integrity.py tests/performance/test_run_aptamer_graph_sweep.py -q`) を再実行してグリーン確認。
- 2025-10-04T19:05:00+00:00 `scripts/preprocess/run_mafft_on_clusters.py` を追加し、`mafft --globalpair --maxiterate 1000` で 39 クラスタすべてを整列。平均 runtime 9.55 s / 最大 51.5 s を `artifacts/struct_cache/rapt3/mafft_from_sweep_summary.json` に記録し、整列結果とメタデータを `artifacts/struct_cache/rapt3/mafft_from_sweep/` に保存。`pytest tests/scripts/test_run_mafft_on_clusters.py tests/scripts/test_extract_cluster_fastas.py tests/performance/test_graph_partition.py tests/performance/test_aptamer_graph_integrity.py tests/performance/test_run_aptamer_graph_sweep.py -q` がグリーンで完了。
