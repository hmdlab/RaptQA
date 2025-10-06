# タスク: Structural Feature Expansion（構造クラスタリング → RBM 生成パイプライン）

## ゴール（2025-10-04 更新）
- **AptamerRunner** を基盤に、配列 + 二次構造情報から高速にクラスタリングし、クラスタ ID とクラスタ別特徴を RBM 学習へ接続する。
- グラフ生成後のクラスタリングは **NetworkX + Louvain などのヘッドレス手法**で完結させ、GUI 依存を排除する。
- クラスタ単位で MSA・統計を取得し、可視層入力を MSA トークン主体に切り替えつつ、フォールバック（raw one-hot）も維持する。
- RBM（TemperatureDependent / SingleBeta）で学習→評価→配列生成まで end-to-end を実行し、生成物・メトリクスを成果物として残す。
- パイプラインと計測結果を `docs/performance_notes.md` / `docs/development_plan.md` / `docs/structural_toolchain_installation.md` に同期する。

---
> フェーズA〜Cおよび完了済みタスクの詳細は `.sdd/specs/structural-feature-expansion/tasks_archive.md` を参照してください。

## フェーズD: RBM 学習・サンプリング統合
- [x] Annealer 出力 CSV/JSON を構造メタデータ付きで再生成できるポストプロセスを整備する。
  - Annealer 成果物 (QUBO CSV) を構造キャッシュ (`features.pt`) と突き合わせ、配列に加えてクラスタ ID、MSA トークン、dot-bracket などを列として追記する。
  - MSA の場合はギャップ文字 (`-`) を除去して配列復元し、クラスタ ID・信頼度を付与する。dot-bracket は `concat_base_one_hot` 設定に応じて配列復元パスを分岐し、source・構造文字列等を記録する。
  - `enable_msa_consensus=true` で生成されたクラスタコンセンサス構造 (`RNAalifold` 出力) を CSV/JSON に出力し、ΔG/Sci をメタ情報として残す。
  - 既存の解析スクリプト・テストが新しい列構成に追随するよう調整し、`pytest` を追加。
- [x] TemperatureDependentRBM 用設定をアップデートし、AptamerRunner クラスタ ID + MSA 特徴を読み込む学習パイプラインを `config/reference/rapt3_struct_clusters.toml` として整備。
- [x] `tests/training/test_temperature_struct_cluster_pipeline.py` を追加し、学習→評価→サンプリングの最小ケースを通す。生成結果を `artifacts/struct_cache/rapt3/samples/20251004/` へ保存。
- [x] SingleBetaRBM でも同じクラスタ特徴を利用するスモークテスト (`tests/training/test_singlebeta_struct_cluster_smoke.py`) を実装。
- [x] サンプリング結果と元クラスタの分布を比較する分析スクリプト `scripts/analysis/compare_cluster_sampling.py` を追加し、KL divergence・top-n overlap を記録。
- [x] Amplify/SQBM+/Fujitsu DA 実機モードで QUBO サンプリングを実行し、生成配列・solver メタデータ・runtime を `artifacts/struct_feature_experiments/rapt3_full/` 配下に保存。Amplify トークンを環境変数経由で注入し、`selex_rbm.cli.qubo` の `--solver-mode {sqbm,fujitsu-da4}` について回帰テスト (`pytest tests/training/test_temperature_struct_cluster_pipeline.py::test_qubo_solver_modes -q`) を整備する。実行コマンドと成果物パスを tasks ログに記録。
  - [x] pytest `tests/training/test_temperature_struct_cluster_pipeline.py::test_qubo_solver_modes` / `tests/test_qubo_engine_token_resolution.py` 実行 (2025-10-05)。
  - [x] SQBM annealer ラン実施 (`scripts/annealer/run_annealer_sampling.py --solver-modes sqbm`, 出力: `artifacts/struct_feature_experiments/rapt3_full/annealer_toy/annealer_sqbm/`, 2025-10-05T13:59Z)。
  - [x] Fujitsu DA4 ラン: 2025-10-05T15:45:58Z に `scripts/annealer/run_annealer_sampling.py --config config/reference/qubo_toy.toml --solver-modes sqbm,fujitsu-da4 --top-k 5 --num-solves 5 --timeout-ms 2000 --ignore-failures` を新トークン `DA/UhiLJtReaetNHBfNMZJoZg4zOVX2acCG` で再実行し成功。出力は `artifacts/struct_feature_experiments/rapt3_full/annealer_toy/annealer_fujitsu-da4/qubo_solutions_20251005_154558.csv` (objective=0.0, 解数=1) と `annealer_summary.json` に success として記録済み。続いて 2025-10-05T15:53:28Z にパラメータを `top_k=10`, `num_solves=20`, `timeout_ms=10000` へ拡張し、`artifacts/struct_feature_experiments/rapt3_full/annealer_toy_tuned/annealer_fujitsu-da4/` で 10 解 (objective 範囲 [-0.5445, -0.4993]) を取得。
  - [x] RAPT3 本番構成 (`config/reference/rapt3_struct_clusters.toml` → annealer 用 QUBO 設定) で TemperatureDependentRBM を学習・評価 → SQBM+/Fujitsu DA4 ハードウェアに投入し、生成配列 CSV・metadata を `artifacts/struct_feature_experiments/rapt3_full/annealer_{mode}/` に保存。runtime・objective 分布・サマリー JSON を tasks ログに追加し、必要なら manifest を更新。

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
### 進捗ログ（最近のメモ）
- 2025-10-06T00:45:00Z Phase D の本番フローを再点検し、RAPT3 用 Annealer サンプリング（構造メタ情報付き CSV 生成を含む）が未完了であることを確認。toy ラン成果物 (`artifacts/struct_feature_experiments/rapt3_full/annealer_toy*`) を参照しつつ、本番 struct 実験 (`config/reference/rapt3_struct_clusters.toml` → annealer QUBO) の実行・成果物整理を残タスクとして再アサイン。
- 2025-10-06T01:32:00Z Phase D/構造メタ付きポストプロセスの実装プランを確定。手順: (1) `selex_rbm/qubo/postprocess.py` と構造キャッシュ (`artifacts/struct_cache/**/features.pt`, manifest) のデータモデル調査、必要なカラム・復元ロジック・ID 対応の整理。 (2) `write_solutions_csv` および関連ヘルパに構造メタデータ（クラスタ ID、MSA トークン、MSA ギャップ除去配列、dot-bracket、コンセンサス ΔG/SCI）を付与する処理を追加し、既存解析スクリプトの CSV ローダを更新。 (3) ギャップ除去やコンセンサス抽出のロジックをカバーするキャラクタライゼーションテストを `tests/` 配下に追加、既存 QUBO テストを再実行してグリーン確認。結果・成果物・テストログを本ファイルに追記し、完了時にコミットする。受入条件: 新 CSV/JSON に構造列が追加され、MSA ギャップ除去が期待通り動作し、既存解析ツールがエラーなく新列を扱えること。検証: 対象テスト群 (`pytest tests/training/test_temperature_struct_cluster_pipeline.py::test_qubo_solver_modes -q` など) を green にし、必要なら専用テストを新設。
- 2025-10-06T02:41:00Z Phase D 実装進捗: `selex_rbm/qubo/struct_annotations.py` に構造メタ注釈プロバイダを追加し、`QuboEngine` / `write_solutions_csv` / `write_metadata` を拡張してクラスタ ID・MSA アライメント（ギャップ除去版含む）・dot-bracket・コンセンサス ΔG/SCI を CSV/JSON に出力。`config/reference/qubo_rapt3.toml` に `struct_features` セクションを追加して既存キャッシュを参照するよう更新。検証として `pytest tests/test_qubo_struct_annotations.py -q`, `pytest tests/test_qubo_postprocess.py -q`, `pytest tests/smoke/test_gap_channel_end_to_end.py -q` を実施し全て green。次ステップ: `StructAnnotationProvider` を用いた RAPT3 本番アニーラランの実行と、得られた CSV/metadata の差分検証を Phase D 残タスクとして継続。
- 2025-10-06T03:05:00Z RAPT3 向け Annealer 本番ランを実行。`PYTHONPATH=.` とトークン (`AMPLIFY_TOKEN_SQBM`, `AMPLIFY_TOKEN_FUJITSU_DA` ほか既存環境変数) を指定し、`python scripts/annealer/run_annealer_sampling.py --config config/reference/qubo_rapt3.toml --output-root artifacts/struct_feature_experiments/rapt3_full --top-k 200 --num-solves 60 --timeout-ms 1000` を solver 別に 2 回実行。Fixstars SQBM は 200 解を取得 (`annealer_sqbm/qubo_solutions_20251006_025130.csv`)、`cluster_id`/`msa_alignment` 列は 8 解で既存クラスタにマッピング、`dot_bracket` 列は 18 解で既存構造を復元。Fujitsu DA4 は 6 解を生成 (`annealer_fujitsu-da4/qubo_solutions_20251006_025643.csv`) が、新規配列のため構造列は全て NaN。初回は `timeout too large` が発生したため `timeout_ms` を 1000ms に調整し solver ごとに再実行した。`qubo_metadata.json` に `struct_summary` が記録され、SQBM/DA4 いずれも `struct_cache_root=artifacts/struct_cache/rapt3` を指していることを確認。今後は構造列の非対応解（NaN）の扱いとクラスタ ID `result_prog` の整理を分析側 TODO とする。
- 2025-10-06T03:20:00Z 構造メタ補完タスクを着手。現状の SQBM/DA4 出力では大半の解が `cluster_id`/`msa_alignment`/`dot_bracket` 列で NaN のままになっているため、(1) どの列が欠損しているか定量確認、(2) 既存キャッシュに含まれない新規配列向けのフォールバック構造計算（RNAfold ベース dot-bracket、クラスタ未割当表示など）を `StructuralAnnotationProvider` に統合、(3) 新ロジックをカバーする pytest を追加し、Annealer CSV の再生成が green になることを確認する――の 3 ステップで進める。
- 2025-10-06T04:02:00Z `StructuralAnnotationProvider` にフォールバック機構を実装。既存キャッシュに未登録の配列に対して RNAfold を呼び出して dot-bracket を生成し、`cluster_id="unassigned"`, `msa_recovered_sequence=<元配列>` を付与。フォールバック結果はキャッシュし、`struct_summary` に `fallback_sequences` を記録するように拡張。テストではモック runner を注入し、フォールバックが CSV に反映されることを `tests/test_qubo_struct_annotations.py` で検証、既存の `tests/test_qubo_postprocess.py` / `tests/smoke/test_gap_channel_end_to_end.py` も再実行して全て green を確認。今後は RNAfold 実行環境が無い場合でも graceful にスキップすること、MSA 未生成のシーケンスに対するクラスタ付与戦略（新規クラスタ生成 or manifest 更新）を詰める。
- 2025-10-06T04:45:00Z フォールバック挙動のポリシーを厳格化。`StructuralAnnotationProvider` が RNAfold を使用できない場合は RuntimeError を送出し、ViennaRNA Toolkit インストール URL を提示するよう変更（同ポリシーを他ツールにも順次適用予定）。SQBM サンプルを再実行 (`qubo_solutions_20251006_032522.csv`) した結果、200 解中 192 解で `cluster_id` / `msa_recovered_sequence` が埋まり、186 解が RNAfold フォールバック経由 (`struct_summary.fallback_sequences=186`)。Fujitsu DA4 は 1 解 (`cluster_id="unassigned"`, dot-bracket は RNAfold 生成)。今後は他ツール（mlocarna / RNAalifold / capr 等）についても未導入時は明示的にエラーを出し、インストール案内をタスクに反映する。
- 2025-10-06T05:05:00Z 構造特徴ビルダー全般で外部ツール検出ロジックを統一。CapR・RNAfold・RNAalifold・mlocarna・RNAfold(dot-bracket) について、PATH/パス解決に失敗した場合は RuntimeError で処理を中断し、対応するインストールサイトの URL とともに案内するよう更新。既存 pytest（`tests/preprocess/test_external_per_base_builder.py`, `tests/preprocess/test_locarna_msa_builder.py`, `tests/preprocess/test_dot_bracket_feature_builder.py` など）にはスタブ実行ファイルを注入する形で追随済み。これにより、環境構築漏れ時には即座に具体的な修復手順が提示され、タスクの要求どおり「ツールが無い場合はメッセージと導入方法を示して終了」という運用に揃った。
- 2025-10-06T05:20:00Z 構造付き Annealer CSV/JSON の最終検証を実施。`artifacts/struct_feature_experiments/rapt3_full/annealer_sqbm/qubo_solutions_20251006_032522.csv` をチェックし、`cluster_id` から `consensus_sci` までの構造列が揃っていること、および `qubo_metadata.json` の `struct_summary` に構造レイアウト＋フォールバック統計が記録されていることを確認。これにより Phase D の「構造メタ付きポストプロセス整備」チェックボックスを完了扱いとした。
- 2025-10-06T05:32:00Z Phase F 比較タスクのベースライン構築。GPU (`cuda:0`) で `python -m selex_rbm.cli.train --config config/reference/rapt3_struct_experiment_short.toml --no-config-copy --struct-dot-bracket-source rnafold --struct-cache-root artifacts/struct_cache/rapt3/rnafold_comparison` を実行し、dot-bracket 専用構造特徴で 10 epoch の短縮トレーニングを完了（出力: `artifacts/struct_feature_experiments/rapt3_short/dot/reports/summary.json`, 最終 `loss_estimate=1.0`, 可視次元 280, fallback_sequences=186）。同ディレクトリの MSA バリアント (`.../msa/reports/summary.json`) と損失推移を比較し、どちらも 10 epoch 時点で同等の損失カーブ（0.1→1.0）を辿ることを確認。次ステップはエポック延長と生成サンプル分布の定量化（KL・多様性指標）に着手する。
- 2025-10-06T05:45:00Z Phase F 進行: MSA ベースラインを GPU (`cuda:0`) で再取得。`python -m selex_rbm.cli.train --config config/reference/rapt3_struct_experiment_short.toml --no-config-copy --struct-features sequence,msa --struct-cache-root artifacts/struct_cache/rapt3/msa_comparison --struct-include-base` を実行し、10 epoch の比較ランを完了（出力: `artifacts/struct_feature_experiments/rapt3_short/msa/reports/summary.json`, 最終 `loss_estimate=1.0`, 可視次元 360, cache_hit=true）。dot-bracket との損失カーブが一致することを確認したため、次はエポック延長・生成サンプル解析・SingleBeta モードの比較を追加予定。
- 2025-10-06T05:55:00Z dot vs MSA の定量比較をスクリプト化。`scripts/analysis/compare_struct_modes.py` を追加し、dot/MSA の summary.json から epoch loss, 可視次元, フォールバック数を抽出して比較レポート (例: `artifacts/struct_feature_experiments/rapt3_short/dot_vs_msa_summary.json`) を生成。ユニットテスト `tests/scripts/test_compare_struct_modes.py` を整備し、`PYTHONPATH=. pytest tests/scripts/test_compare_struct_modes.py -q` で green を確認。現在の短縮 runs では loss カーブ一致、visible_dim 差 -80 を確認済み。今後はこのレポートを拡張し、KL divergence や生成サンプル統計を加える。
- 2025-10-06T06:05:00Z SingleBeta 条件の比較ランを GPU (`cuda:0`) で実施。dot-bracket: `python -m selex_rbm.cli.train --config config/reference/rapt3_struct_experiment_short.toml --no-config-copy --struct-dot-bracket-source rnafold --struct-cache-root artifacts/struct_cache/rapt3/rnafold_comparison --single-beta 6R --device cuda:0`、MSA: `... --struct-features sequence,msa --struct-cache-root artifacts/struct_cache/rapt3/msa_comparison --struct-include-base --single-beta 6R --device cuda:0`。いずれも 10 epoch 完了後のサマリーを `scripts/analysis/compare_struct_modes.py` で集約し、`artifacts/struct_feature_experiments/rapt3_short/dot_vs_msa_singlebeta_summary.json` (loss delta 0.0, visible_dim delta -80) を生成。今後は KL divergence を計算するためのサンプリングパイプライン整備と、結果を Phase F チェックボックスの「dot-bracket vs MSA 比較」項目に反映する。

> 過去の詳細ログは `.sdd/specs/structural-feature-expansion/tasks_archive.md` を参照。
