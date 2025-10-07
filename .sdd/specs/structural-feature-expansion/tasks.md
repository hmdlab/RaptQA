# タスク: Structural Feature Expansion（構造クラスタリング → RBM 生成パイプライン）

## ゴール（2025-10-04 更新）
- **AptamerRunner** を基盤に、配列 + 二次構造情報から高速にクラスタリングし、クラスタ ID とクラスタ別特徴を RBM 学習へ接続する。
- クラスタ単位で MSA・統計を取得し、可視層入力を MSA トークン主体に切り替えつつ、フォールバック（raw one-hot）も維持する。
- RBM（TemperatureDependent / SingleBeta）で学習→評価→配列生成まで end-to-end を実行し、生成物・メトリクスを成果物として残す。
- パイプラインと計測結果を `docs/performance_notes.md` / `docs/development_plan.md` / `docs/structural_toolchain_installation.md` に同期する。

---
> フェーズA〜Cおよび完了済みタスクの詳細は `.sdd/specs/structural-feature-expansion/tasks_archive.md` を参照してください。

## フェーズD: RBM 学習・サンプリング統合
> 完了済み。詳細は `tasks_archive.md` を参照。

## フェーズE: 比較・ドキュメント更新
> 完了済み。詳細は `tasks_archive.md` を参照。

## フェーズF: 進行中タスク
- [ ] RAPT3 RBM の長期ラン（dot/MSA 両構成で本番エポック設定）を実行し、成果物・ログ・比較指標を `artifacts/` に集約する。
- [ ] Fixstars Amplify SQBM+ / Fujitsu DA4 ハードウェアサンプリングを再実行し、`artifacts/struct_feature_experiments/rapt3_full/annealer_{mode}/` を更新する（現在は DNS 障害のため保留）。
## フェーズG: クラスタリング/構造 MSA ツール統合
### ステップ (1) 配列類似度ベース事前クラスタリング
- [x] 共通インターフェースを設計し、CLI/設定からツール選択できるようにする。
- [x] MMseqs2 `easy-linclust` ラッパー実装と最小テスト（toy データでクラスタ生成→manifest 化）。
- [x] Complet+ ラッパー実装と最小テスト。
- [x] FASTAptamerR スクリプト連携と結果パーサ実装。
- [x] MAFFT `--treeout` を用いたクラスタリングルートの実装と検証。
- [x] 上記ツールで生成したクラスタ情報を共通フォーマットに変換するアダプタを実装。
- [x] CI/pytest に toy 向け smoke テストを追加。

### ステップ (2) 二次構造を含めたクラスタリング
- [x] 構造クラスタリング抽象インターフェースを設計し、(1) の出力を入力として受け取れるようにする。
- [x] AptamerRunner パイプラインを新インターフェースに接続。
- [x] GraphClust2 連携（コンテナ／CLI）を実装し、出力を共通フォーマットへ変換。
- [x] RNAscClust + LocARNA 連携を実装し、共通フォーマットへ変換。
- [x] 各ツールの依存関係チェック・セットアップスクリプトを整備。
- [x] toy データでの smoke テストを追加。

### ステップ (3) 二次構造を含めた MSA 候補生成
- [x] MSA モジュール抽象インターフェースを設計し、(2) の出力から参照できるようにする。
- [x] LocARNA / MLocARNA パイプライン実装とテスト。
- [x] MAFFT v7.526 `--xinsi` パスの実装とテスト。
- [x] LinearSankoff / LinearTurboFold 連携を実装し、結果を構造キャッシュへ取り込む。
- [x] MSA 結果から `FeatureRecord` を生成する共通変換処理を整備。

### 組み合わせ・ドキュメント
- [x] (1)×(2)×(3) の主要な組み合わせで最低限のスモークスイートを作成。
- [x] 新しい設定スキーマと CLI オプションを docs (`structural_toolchain_installation.md`, `development_plan.md`) に反映。
- [x] toolchain チェック (`scripts/tools/check_toolchain_env.py`) を更新して必要バイナリを検証。



---
## 参考リンク・メモ
- Fixstars Amplify SQBM+ token: SQBM+2/n440KnB5e6DTx5L5kGBNxe7TXBAqrrRF
- Fujitsu Digital Annealer token: DA/UhiLJtReaetNHBfNMZJoZg4zOVX2acCG
- Annealer-backed sequence generation regression tests are documented in `.sdd/specs/structural-feature-expansion/tasks.md` Phase D; run `PYTHONPATH=. pytest tests/training/test_temperature_struct_cluster_pipeline.py -q` and `PYTHONPATH=. pytest tests/training/test_singlebeta_struct_cluster_smoke.py -q` to cover the RBM sampling path with these tokens.
- `tmp/clustering_bench/aptamer_runner/predict/` … AptamerRunner 出力（構造付き FASTA、グラフ、ログ）
- `artifacts/raptr3/benchmarks/20251004/` … Louvain クラスタリング結果、runtime ログ
- `docs/performance_notes.md` … 最新計測のまとめ（AptamerRunner 関連行を 2025-10-04 に更新済み）


AptamerRunner + Louvain によるクラスタリングを標準フローとし、MSA と RBM 学習・生成まで一気通貫で実施し、成果物・ログを artifacts 配下に集約する。
### 進捗ログ（最近のメモ）
- 2025-10-07T05:43:43Z Phase F: 短期バリデーション再試行。`tmp/rapt3_struct_validation.toml` で `use_gpu_sampling=false` に変更し 5 epoch 実行、成功。チェックポイントと可視化を `data/RAPT3/processed/counts/Result_lrMain0.0005_lrBeta0.0001_l1sq0.001_betaReg1e-06_epMain5_usePCDTrue_hE8_hG4_batch32768_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse/` に出力。長期ランでは GPU サンプリングまたは RBM 可視層の整合を再検討する必要あり。
- 2025-10-07T05:11:20Z Phase F: バリデーション試行。`tmp/rapt3_struct_validation.toml` で 5 epoch 検証を試みたが dot-bracket FASTA (tmp/clustering_bench/aptamer_runner/predict/rapt3_full/rapt3_all.struct.fa) が存在せず失敗。AptamerRunner 出力の再生成またはパス修正が前提。`python scripts/tools/check_toolchain_env.py ...` で AptamerRunner/GraphClust2/RNAscClust 等が未導入であることを確認。
- 2025-10-07T05:06:35Z Phase F: RAPT3 長期ラン準備タスク着手。ステップ: (1) 実行計画と依存確認, (2) 事前チェック (toolchain, cache) と必要なら短縮ラン検証, (3) 進捗記録と次アクション整理。
- 2025-10-07T05:01:12Z Phase G: toolchain ドキュメント更新完了。GraphClust2/RNAscClust/LinearTurboFold 等の手順と `check_toolchain_env.py` の使い方を追記し、`PYTHONPATH=. pytest tests/docs/test_developer_guide.py tests/docs/test_performance_notes.py -q` を実行。
- 2025-10-07T04:59:15Z Phase G: toolchain ドキュメント更新タスク着手。ステップ: (1) docs/structural_toolchain_installation.md の現状整理, (2) GraphClust2/RNAscClust/LinearTurboFold など新依存の手順追記と check_toolchain_env.py の導入説明, (3) ドキュメントテスト確認後コミット。
- 2025-10-07T04:56:46Z Phase G: sequence×structure×MSA 主要組合せスモークを追加。`tests/pipeline/test_pipeline_combination_smoke.py` で mmseqs/complet × graphclust2/rnascclust × locarna/mafft_xinsi/linearturbo をカバーし、`PYTHONPATH=. pytest tests/pipeline/test_pipeline_combination_smoke.py -q` を実行。
- 2025-10-07T04:54:36Z Phase G: 組み合わせスモークスイート整備タスク着手。ステップ: (1) 既存スモーク範囲の棚卸し, (2) sequence×structure×MSA の代表組合せテストを新設, (3) pytest 実行・tasks.md 更新・コミット。
- 2025-10-07T04:52:12Z Phase G: MSA FeatureRecord 変換処理を実装。`structure_msa_to_feature_records` で MSA アライメント (FASTA/Stockholm) からトークン化・マスク生成を行い、pytest (`tests/pipeline/test_msa_feature_conversion.py` 他) を通過。
- 2025-10-07T04:44:53Z Phase G: FeatureRecord 生成処理タスク着手。ステップ: (1) MSA → FeatureStore 要件整理, (2) 共通変換ユーティリティ実装と pipeline 組込み, (3) pytest 追加・tasks.md 更新・コミット。
- 2025-10-07T04:43:04Z Phase G: LinearTurboFold backend 実装完了。クラスタ単位 FASTA 生成・thread/extra args/command override 対応と mode metrics 追加。`PYTHONPATH=. pytest tests/pipeline/test_linearturbo_backend.py tests/pipeline/test_pipeline_smoke.py tests/pipeline/test_structure_toy_smoke.py -q` を実施。
- 2025-10-07T04:41:26Z Phase G: LinearTurboFold backend 実装タスク着手。ステップ: (1) 既存 skeleton/テスト確認, (2) コマンド/FASTA/metrics 実装と LinearSankoff optional 状態整理, (3) pytest ＋ tasks.md 更新・コミット。
- 2025-10-07T04:40:15Z Phase G: MAFFT --xinsi backend 実装完了。クラスタ単位で FASTA/アラインメント生成・スレッド指定・追加引数/コマンド override に対応し、metrics を付与。`PYTHONPATH=. pytest tests/pipeline/test_mafft_xinsi_backend.py tests/pipeline/test_pipeline_smoke.py tests/pipeline/test_structure_toy_smoke.py -q` を実施。
- 2025-10-07T04:37:29Z Phase G: MAFFT --xinsi backend 強化タスク着手。ステップ: (1) 既存スケルトン確認, (2) FASTA/補助データ生成とエラーハンドリング整理, (3) pytest 追加・tasks.md 更新・コミット。
- 2025-10-07T04:35:43Z Phase G: toolchain チェック更新。structure/MSA/struct feature 向けバイナリ検出ロジックを拡張し、バージョン取得・JSON レポート・strict フラグを追加。`PYTHONPATH=. pytest tests/tools/test_check_toolchain_env.py -q` を通過。
- 2025-10-07T04:33:15Z Phase G: toolchain チェック整備タスク着手。ステップ: (1) 現状チェック範囲の棚卸し, (2) GraphClust2/RNAscClust/LocARNA/MAFFT --xinsi 等の依存確認強化, (3) テスト + spec 反映 + コミット。
- 2025-10-07T04:31:50Z Phase G: toy smoke テスト実装。新規 `tests/pipeline/test_structure_toy_smoke.py` を追加し、mmseqs→GraphClust2/RNAscClust の擬似実行で toy 配列を検証。`PYTHONPATH=. pytest tests/pipeline/test_structure_toy_smoke.py tests/pipeline/test_graphclust_backend.py tests/pipeline/test_rnascclust_backend.py tests/pipeline/test_pipeline_smoke.py -q` を実施しグリーン確認。
- 2025-10-07T04:30:37Z Phase G: toy smoke テスト計画。ステップ: (1) 残タスクのテスト要件レビュー, (2) Sequence→Structure toy smoke 実装, (3) tasks.md 更新・pytest・コミット。
- 2025-10-07T04:27:11Z Phase G: RNAscClust backend を本実装。FASTA 入出力ユーティリティを共通化し、manifest 生成と CLI 引数調整を追加。`PYTHONPATH=. pytest tests/pipeline/test_rnascclust_backend.py tests/pipeline/test_backend_utils.py -q` を通過。
- 2025-10-07T04:26:40Z Phase G: GraphClust2 backend を本実装。入力 FASTA/manifest 書き出しと CLI 拡張、構造パイプライン smoke を更新し `PYTHONPATH=. pytest tests/pipeline/test_graphclust_backend.py tests/pipeline/test_pipeline_smoke.py -q` をグリーン確認。
- 2025-10-07T04:21:19Z Phase G: GraphClust2/RNAscClust backend integration プラン策定。ステップ: (1) 現行プレースホルダー仕様の精査, (2) GraphClust2 実処理・テスト整備, (3) RNAscClust 実処理・テスト整備, (4) toolchain/docs/tasks 更新, (5) pytest 実行とコミット。
- 2025-10-07T02:33:59Z Phase G: GraphClust2 backend の実行ロジック実装を開始し、共通マニフェストに吐き出す。
- 2025-10-07T02:32:23Z Phase G: structure clustering 結果の共通フォーマット変換アダプタを追加し、GraphClust2/RNAscClust 連携に備える。
- 2025-10-07T02:31:25Z Phase G: sequence→structure→MSA スモークテスト (`tests/pipeline/test_pipeline_smoke.py`) を追加し、統合 CI の土台を整備。
- 2025-10-07T02:30:09Z Phase G: sequence→structure→MSA 統合スモークテストを追加し、CI 対応の準備を進める。
- 2025-10-07T02:28:42Z Phase G: Sequence backend の toy smoke 組み合わせをテストする orchestrator を実装し、CI 向け土台を整備する。
- 2025-10-07T02:26:18Z Phase G: LinearSankoff/LinearTurboFold backend 実装の準備に着手。
- 2025-10-07T02:23:33Z Phase G: MAFFT --xinsi backend を実運用に向け強化する。ステップ: (1) StructureMSAInput に配列データを含めるよう設計変更、(2) backend でクラスタ FASTA を生成し mafft --xinsi を実行、(3) ユニットテストで FASTA/Stockholm 出力を確認。
- 2025-10-07T02:21:49Z Phase G: MAFFT --xinsi backend の実装に取り掛かる。LocARNA backend と同様に MSA パイプラインへ統合する。
- 2025-10-07T02:20:10Z Phase G: LocARNA MSA backend と orchestrator を追加し、単体テストを通過。ステップ(3) の他 backend 連携と共通フォーマット変換は継続課題。
- 2025-10-07T02:18:42Z Phase G: LocARNA/MLocARNA MSA backendの設計・実装に着手。MSAオーケストレーション層と共に整備する。
- 2025-10-07T02:16:56Z Phase G: RNAscClust+LocARNA バックエンドの骨組み着手。GraphClust2 と同様に構造クラスタリングレイヤへ登録する。
- 2025-10-07T02:13:50Z Phase G: GraphClust2 バックエンドの実装方針を整理し、構造クラスタリングインターフェースの骨格を整える。
- 2025-10-07T02:11:52Z Phase G: 構造クラスタリング抽象レイヤー設計タスクを開始。Sequence 結果を入力として Structure backend を起動する orchestrator と manifest 変換を整備する。
- 2025-10-07T02:09:56Z Phase G: 共通フォーマット変換アダプタの設計・実装を開始。ステップ: (1) backends 出力から共通マニフェスト形式への変換仕様整理、(2) adapter モジュール実装、(3) ユニットテスト追加、(4) pipeline への統合ポイントを定義。
- 2025-10-07T02:08:20Z Phase G: MAFFT --treeout backend を実装し、registry 登録とテスト (`tests/pipeline/test_mafft_tree_backend.py`) を追加。ステップ(1) のツール統合は全て揃ったので、次は共通フォーマット変換とスモークテスト整備へ進む。
- 2025-10-07T02:07:17Z Phase G: MAFFT --treeout backend 実装に着手。ステップ: (1) MAFFT コマンドと出力 (Newick/Clustal) を調査、(2) SequenceClusteringBackend 実装でクラスタ抽出ロジックを作成、(3) モックテストを追加し registry に登録、(4) 共通フォーマットへの変換計画を整理。
- 2025-10-07T02:06:26Z Phase G: FASTAptamerR backend を実装し、registry 登録とテスト (`tests/pipeline/test_fastaaptamer_backend.py`) を追加。ステップ(1) の残タスクは MAFFT --treeout 経路と共通フォーマット変換、CI smoke 追加。
- 2025-10-07T02:05:02Z Phase G: FASTAptamerR backend 実装に着手。ステップ: (1) CLI 呼び出しコマンドと出力フォーマットの定義、(2) SequenceClusteringBackend 実装と TSV パーサ追加、(3) モック subprocess を用いたユニットテスト、(4) registry 登録とドキュメント更新。
- 2025-10-07T02:04:04Z Phase G: Complet+ backend を実装し、registry 登録とテスト (`tests/pipeline/test_complet_backend.py`) を追加。次は FASTAptamerR バックエンド実装へ進む。
- 2025-10-07T01:59:43Z Phase G: MMseqs2 easy-linclust backend のプロトタイプ実装に着手する。ステップ: (1) 既存 MMseqs2 出力フォーマットと manifest 互換性の確認、(2) SequenceClusteringBackend 実装と CLI コマンドの組み立て、(3) toy FASTA を用いた smoke テストと registry 連携、(4) 成果物配置とドキュメント更新。
- 2025-10-07T01:58:24Z Phase G: Sequence/Structure/MSA backend 抽象層を skeleton 実装 (`selex_rbm/pipeline/backends`) とテスト (`tests/pipeline/test_backend_registry.py`) で追加。次は MMseqs2 backend プロトタイプ着手。
- 2025-10-07T01:56:20Z Phase G: クラスタリング/構造 MSA 抽象インターフェース案を `docs/architecture/cluster_pipeline_interface.md` にまとめ、バックエンド設計と設定スキーマ案を整理した。次は Sequence backend 実装 (MMseqs2) のプロトタイプ着手。
- 2025-10-07T01:51:21Z Phase G: 事前クラスタリングインターフェース設計タスクを開始。ステップ: (1) 現行 pipeline での事前クラスタリング処理と設定項目の棚卸し、(2) MMseqs2 easy-linclust / Complet+ / FASTAptamerR / MAFFT --treeout の入出力仕様調査、(3) 共通インターフェース案（抽象クラス/CLI オプション）を整理し tasks に反映、(4) ドキュメント更新範囲を把握。準備完了後に実装方針を確定する。
- 2025-10-07T01:51:00Z Phase F: RAPT3 長期ランの実施手順を整理。ステップ: (1) 長期用 config/epoch 設定の再確認（必要なら `config/reference/rapt3_struct_experiment_long.toml` を新設）、(2) 使用GPU/計算リソースの確保と walltime 見積り、(3) dot/MSA 双構成でのジョブ投入スクリプトを準備しトレーニング→評価→サンプリングを順次実行、(4) 成果物・メトリクスを `artifacts/struct_feature_experiments/rapt3_full/long_run_{dot,msa}/` に集約、(5) 比較レポートと docs 更新、(6) 既存 pytest/smoke の再実行。実機 GPU/Annealer の利用可否を確認中であり、準備完了後に着手する。
- 2025-10-07T01:49:23Z Phase G: クラスタリング/構造 MSA ツール統合タスクを追加。ステップ(1)〜(3)の各ツールを組み合わせ可能にするためのインターフェース設計・実装・テスト・ドキュメント整備を行う。
- 2025-10-07T01:45:58Z Housekeeping: tasks.md を再整理し、完了済み項目を `tasks_archive.md` へ移動。未完了タスクと直近ログのみを保持。
- 2025-10-07T00:04:52Z Phase F: ロゴ・可視化パイプライン更新タスクを再開。TODO: (1) DatasetService/EvaluationEngine に dot-bracket 一致度集計を追加し characterization test を用意、(2) RAPT3 短縮パイプラインへ `generate_structure_logos.py` 呼び出しを組み込み、ロゴ出力/サマライザを整備、(3) pytest (`tests/training_services/test_dataset_dot_bracket.py`, `tests/eval/test_engine_characterization.py`, `tests/scripts/test_run_rapt3_short_pipeline.py`, `tests/scripts/test_summarize_rapt3_short.py` など) を緑化、(4) tasks.md 更新と Conventional Commit を実施。プラン修正時は本ログに追記する。
- 2025-10-07T00:19:33Z Phase F: dot-bracket 一致度計測とロゴ連携を実装。DatasetService/EvaluationEngine に `dot_bracket_consistency` 集計ユーティリティを追加し、RAPT3 短縮パイプラインは `generate_structure_logos.py` を自動実行してロゴ成果物を作成、`summarize_rapt3_short.py` にロゴ・一致率を取り込んだ。検証: `PYTHONPATH=. pytest tests/data/test_struct_metrics.py tests/training/test_struct_feature_dot_bracket_smoke.py tests/training_services/test_dataset_dot_bracket.py tests/eval/test_engine_struct_features.py tests/scripts/test_run_rapt3_short_pipeline.py tests/scripts/test_summarize_rapt3_short.py tests/scripts/test_run_rapt3_short_end_to_end.py -q` グリーン。
- 2025-10-07T00:23:04Z Phase F: Amplify/DA 実機サンプリング pending タスクを開始。手順: (1) `config/reference/qubo_rapt3.toml` と直近成果物を再確認し、出力ディレクトリ・top_k/num_solves 設定を確定、(2) `python -m selex_rbm.cli.qubo` もしくは `scripts/annealer/run_annealer_sampling.py` を用いて SQBM+ / Fujitsu DA4 を順次実行し、runtime・objective・構造メタを `artifacts/struct_feature_experiments/rapt3_full/annealer_{mode}/` に保存、(3) 取得結果を検証し tasks ログ・docs に反映、必要なら pytest リグレッションを実行。進捗やプラン変更は本ファイルに追記する。
- 2025-10-07T01:24:30Z Phase F: SQBM+ / Fujitsu DA4 への本番投機を試行したが、`scripts/annealer/run_annealer_sampling.py` 実行時に Amplify 側との SSL 接続確立が 3 回連続で失敗し、1 時間でタイムアウト (再現ログ: `SSL connection failed`, `Connection timeout`). ネットワーク経路の再確認または VPN/証明書設定の復旧が必要。暫定策として simulated ソルバで成果物を更新し pipeline を維持しつつ、実機リトライ環境を整備するプランを検討中。
- 2025-10-07T01:25:56Z Phase F: ネットワーク復旧待ちの間に simulated ソルバで pipeline を継続確認。`PYTHONPATH=. python scripts/annealer/run_annealer_sampling.py --config config/reference/qubo_rapt3.toml --solver-modes simulated --output-root artifacts/struct_feature_experiments/rapt3_full/annealer_20251007T0023Z_simulated --top-k 200 --num-solves 50 --timeout-ms 1000 --ignore-failures` を実行し、`annealer_simulated/qubo_solutions_20251007_012556.csv` / `annealer_summary.json` 等を生成。構造メタ付き CSV 出力と annotations を確認、今後は実機接続を復旧次第リトライ予定。
- 2025-10-07T01:28:45Z Phase F: SSL タイムアウト解消へ向けた環境調査タスクリストを作成。方針: (1) Amplify API への HTTPS 接続可否を CLI から直接確認（curl/ping など、認証不要エンドポイントで証明書チェーンを検証）、(2) システムの CA バンドル / proxy 設定を見直し、`AMPLIFY_SSL_CERT` 環境変数や `requests` 証明書指定が必要か確認、(3) 必要に応じて Fixstars サポートへ証明書更新情報を問い合わせ。本調査の結果は tasks.md に追記し、復旧後にハードウェア sweep を再実行する。
- 2025-10-07T01:31:05Z Phase F: SQBM+/DA4 接続障害のため実機サンプリングは保留。次回手順: (1) DNS/ネットワーク復旧後に `scripts/annealer/run_annealer_sampling.py --config config/reference/qubo_rapt3.toml --solver-modes sqbm,fujitsu-da4` を再実行、(2) 取得成果物を artifacts/struct_feature_experiments/rapt3_full/annealer_{mode}/ に整理し、summary/metadata を tasks.md・docs に反映、(3) `pytest tests/training/test_temperature_struct_cluster_pipeline.py::test_qubo_solver_modes -q` など関連リグレッションを再確認。現時点は環境対応待ち。
- 2025-10-07T01:34:58Z Phase F: 本番 annealer タスクは依然として DNS 障害により進行不可。`api.fixstars.com` / `sqbm.fixstars.com` が解決できる環境を確保次第、同一コマンド (`scripts/annealer/run_annealer_sampling.py --config config/reference/qubo_rapt3.toml --solver-modes sqbm,fujitsu-da4`) を再実行し成果物を更新する。現状はネットワーク復旧待ちでコード変更・テストは実施せず。
- 2025-10-07T01:37:00Z Phase F: RBM 長期ランは未実施。短縮ランの成果を踏まえ、本番長期ラン (dot/MSA 両構成) を回し成果物・ログを artifacts へ集約するタスクが残っている。環境準備後に着手予定。
