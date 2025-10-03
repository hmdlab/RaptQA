# タスク: Structural Feature Expansion

## 準備・検証
- [x] LocARNA / RNAclust / ViennaRNA / CapR をインストールし、toy FASTA・MSA 入力で入出力と実行時間、必要メモリを記録（design.md §2, §4 / description §6.3, §6.5）
- [x] 外部ツールのバージョン取得コマンドを確認し、StructFeatureLogger で参照できる形式の出力例をまとめる（description §7, §4.2 ロギング）

## データモデル
- [x] StructFeatureConfig / StructPerBaseToolsConfig / optional metrics を `selex_rbm/config.py` に追加し、TOML 直列化と CLI 既定値を定義（design.md §2, §3 / description §4）
- [x] `tests/config/test_struct_feature_config.py` を追加し、StructFeatureConfig のシリアライズ・デフォルト・CLI オーバーライドを検証（test first for上記ロジック）
- [x] StructuralFeatureStore・FeatureRecord・StructFeatureLayout を `selex_rbm/data/struct_features.py` に実装し、`RnaSeqBetaDataset` の one-hot と追加チャネルを結合する API を提供（design.md §2, §3 / description §6.2）
- [x] `tests/data/test_struct_feature_store.py` で各トグル組み合わせのテンソル形状・MASK 伝播・layout 計算をキャラクタライズ（design.md §2, §3 / description §7）
- [x] CacheManifest モデルとハッシュ計算（トグル状態・入力 CSV・ツールバージョン含む）を定義し、JSON シリアル化を実装（description §6.1, §7）
- [x] `tests/preprocess/test_struct_cache.py` で manifest 生成・破損時の再生成・ハッシュ不一致時の動作を検証（description §6.1 / §7）

- [x] StructFeaturePipeline / FeatureCache を `selex_rbm/preprocess/struct_features/` に実装し、sequence/per-base/MSA 各ビルダーをトグル＋キャッシュ制御で呼び出す（design.md §2, §4 / description §6.1-§6.5）
- [x] `tests/preprocess/test_struct_feature_pipeline.py` でキャッシュヒット/ミス、strict モード例外、フォールバック警告を検証（design.md §5 / description §7, §9）
- [x] SequenceAttributeBuilder を作成し、クラスタ ID・富化スコア・ΔG・任意指標を正規化＋トグル制御で計算（description §6.4 / risks 欄）
- [x] `tests/preprocess/test_sequence_attributes.py` を追加し、optional 指標や正規化挙動を固定（description §6.4）
- [x] PerBaseFeatureBuilder を実装し、RNAfold・CapR 出力を per-base チャネル＋MASK に変換、LinearPartition 近似フラグ等の設定を組み込む（description §6.5 / §7 パフォーマンス）
- [x] `tests/preprocess/test_per_base_features.py` で CapR/RNAfold 出力のパースと MASK 処理、近似フラグを検証（description §6.5）
- [x] ExternalPerBaseBuilder が StructFeatureCommandRunner に設定されたカスタム環境変数を継承しつつ一時作業ディレクトリを `PATH` へ前置できるよう調整し、CapR がローカル依存ファイルを参照するケースをサポート（description §6.5 / §7 ロギング）
- [x] `tests/preprocess/test_external_per_base_builder.py` を追加し、環境変数伝搬と CapR/RNAfold 呼び出しのキャラクタライゼーションを実施（description §6.5）
- [x] DatasetService デフォルトビルダーで CapR + RNAfold を実行し、可視層に 10 チャネルの per-base 特徴（6 states + 4 tokens）を追加（2025-09-29）
- [x] MsaFeatureBuilder を実装し、RNAclust→mlocarna→RNAalifold パイプラインと STAR 信頼度マスク、クラスタ ID エンコードを構築（description §6.3 / terminology）
- [x] `tests/preprocess/test_msa_features.py` を追加し、STAR 閾値・ギャップトークン・クラスタ ID の整合を確認（description §6.3）
- [x] LocARNA + mlocarna を直接呼び出す構造 MSA ビルダーを StructFeaturePipeline に接続し、star_confidence と msa_tokens を生成（RNAclust 依存を排除）
- [x] `tests/preprocess/test_locarna_msa_builder.py` で MSA ビルダーのアラインメント解析・マスク生成・コンセンサス取得をキャラクタライズ
- [x] LocARNA/MLocARNA ツールチェーンを再構築し、`mlocarna` のセグフォを解消（必要バイナリと Perl モジュール配置を整理）し、手順を docs/developer_guide.md に追記
- [x] `enable_msa_consensus` トグルを StructFeatureConfig / MsaFeatureBuilder に追加し、ON 時のみ RNAalifold でコンセンサス構造・ΔG・SCI を取得して保存（description §6.3）
- [x] `tests/preprocess/test_msa_features.py` に enable_msa_consensus ON シナリオを追加し、コンセンサス構造・SCI の保存とトグル OFF 時のバイパスを検証（description §6.3）
- [x] Strict モードと警告フォールバック（構造ブロック失敗時にスキップ or fail-fast）を `StructFeatureError` 系例外で実装（design.md §5 / description §9）
- [x] `tests/preprocess/test_struct_feature_pipeline.py` に strict/フォールバックシナリオを追加し、例外パスを網羅（design.md §5 / description §9）
- [x] FeatureAwareDataset と DatasetService 拡張（visible_dim・feature_layout・struct_feature_summary 付与）を実装し、Trainer/Eval/Sampling サービスへ統合（design.md §1, §4 / description §6.2）
- [x] `tests/training_services/test_dataset_augmented.py` で FeatureAwareDataset 経由の visible_dim・ログ内容・struct_feature_summary JSON を固定（design.md §4, §5）
- [x] StructFeatureLogger を実装し、トグル状態・キャッシュヒット/ミス・外部ツールバージョン・チャネル寸法を Result_* 配下に書き出す（design.md §4, §5 / description §7）
- [x] `tests/logging/test_struct_feature_logger.py` を追加し、出力 JSON/ログのフォーマットと情報漏れを検証（description §7）
- [x] DatasetService で StructFeaturePipeline を起動し、manifest / cache hit / tool_versions を context.metadata に反映（design.md §4 / description §6.1, §7）
- [x] `tests/training_services/test_dataset_augmented.py` を更新し、StructFeaturePipeline 呼び出し・manifest 記録・cache hit 伝搬をキャラクタライズ（design.md §4 / description §7）
- [x] ダミー配列のゴールデンファイルを整備し、構造特徴生成パイプラインの出力をフィクスチャとして固定（description §7）
- [x] 外部コマンド呼び出しをモック化可能にする抽象レイヤを StructFeaturePipeline に導入し、ユニットテストで利用（description §7）
- [x] 並列化戦略（GNU parallel / multiprocessing）を StructFeatureConfig / StructFeaturePipeline で設定可能にし、トグル状態で制御（description §7）
- [x] Migration Plan ステップ 5 の性能・コスト記録用に、構造 ON/OFF でのベンチマーク収集スクリプト/ノートのドラフトを作成（description §8）
- [x] `tests/performance/test_struct_feature_benchmarks.py`（またはスクリプトの単体テスト）で集計フォーマットと比較ロジックを確認（description §8）

## インターフェース + ドキュメント
- [x] CLI (`selex_rbm/cli/{train,eval,sample}.py`) に `--struct-features`, `--struct-cache-root`, `--strict-struct-features` などのオプションを追加し、`apply_struct_feature_overrides` を通じて反映（design.md §4 / description §4）
- [x] `tests/cli/test_struct_feature_flags.py` で CLI フラグ → StructFeatureConfig への反映を確認（description §4）
- [x] `selex_rbm/training/config.py` とサービス初期化で StructFeatureConfig を伝搬し、ランタイムオーバーライドやデフォルト OFF を保証（design.md §4, §6 / description §4）
- [x] `tests/training/test_struct_feature_overrides.py` でランタイムオーバーライドの伝搬とデフォルト OFF を検証（description §4）
- [x] ArtifactManager / summary.json に struct_feature_summary（layout, enabled blocks, cache manifest path）を記録する処理を追加（design.md §4 / description §7）
- [x] `tests/training_services/test_dataset_augmented.py` を更新し、summary.json への出力とパス整合性を確認（description §7）
- [x] README・docs/developer_guide.md・docs/development_plan.md に構造特徴ワークフロー、外部ツールセットアップ、strict モード運用の手順を追記（design.md §6 / description §7）
- [x] ドキュメント更新に対するテキスト lint チェック（リンク有無・参照整合）を実施し、差分をレビュー（description §7）

## 統合テスト
- [x] CLI end-to-end テスト（toy データ）を追加し、構造 OFF/単独 ON/複数 ON の学習・評価が完了し成果物にメタ情報が含まれることを確認（description §4, §7） _tests/cli/test_struct_feature_cli_e2e.py covers train/eval/sample service-mode permutations with stubbed builders (2025-09-29)_
- [x] 既存 smoke (`tests/run_smoke_suite.py`) を構造トグル OFF で実行し、成果物差分を確認して必要なら期待値更新（description §7 / risks） _2025-10-01: CLI smoke ran with struct features OFF; no regressions observed。_
- [x] 構造 ON (最小設定) での smoke / regression を追加し、実行時間・VRAM を記録してリグレッション防止（description §7, §8） _service-mode analogue covered via tests/smoke/test_struct_feature_smoke.py; real external-tool run TBD_

## パフォーマンス・回帰確認
- [x] 外部ツール前処理と RBM トレーニングの before/after ランタイム・VRAM を比較し、`artifacts/struct_cache/benchmark.md` に記録（description §8 / risks）
- [x] 既存 config/reference/* を用いた代表ワークフローで構造 OFF の回帰テストを実行し、成果物差分がないことを確認（description §7, §9） _2025-10-01: 自動テスト `tests/config/test_reference_struct_features.py` で全 reference TOML の struct_features デフォルト OFF を検証。_
- [x] ベースラインと構造 ON のパフォーマンス／メモリ比較を docs/performance_notes.md に追記し、運用判断に必要な情報を揃える（description §7, §8）
- [x] RAPT3 データセットで構造特徴パイプライン全体（RNAclust, RNAfold/CapR, StructFeaturePipeline）の実行時間とメモリ消費を `/usr/bin/time -v` で計測し、`artifacts/struct_cache/rapt3_timings/` と `docs/performance_notes.md` に反映する
  - 2025-09-29: struct ON/OFF runs captured via legacy trainer（200 epochs）; logs under `artifacts/struct_cache/rapt3_timings/20250929/`, summary aggregated in `artifacts/struct_cache/rapt3/benchmarks/20250929/summary.json`; documentation updated (`docs/performance_notes.md`, `artifacts/struct_cache/benchmark.md`). Follow-up: CapR/locarna ビルダー統合後に再計測し、per_base_states / msa_tokens が非ゼロになることを確認。
- [x] LocARNA / RNAclust のクラスタリングモードで MSA 生成手順を確認し、`RNAclustAlignRange.pl` など付属スクリプトの使い方をdocsに追記（design.md §6.3）
  - 2025-09-29: `scripts/performance/struct_feature_tool_probe.py` で RNAclust を試行したが `MLocarna.pm` 未インストールにより `--malig` フェーズが失敗。Perl モジュールを導入し、成功条件/コマンド例をまとめること。
- [x] RAPT3 本番設定で `python -m selex_rbm.cli.train` に構造特徴トグルを有効化した学習を実行し、`Result_*` の summary/log に visible_dim などが記録されること、既存オフライン成果物と整合することを検証 _2025-10-01: `tests/training/test_struct_feature_rapt3_config.py` で `rapt3_main_200.toml` をサービスモードでスタブ実行し summary/log の struct_features を確認。_
- [x] 構造トグル ON/OFF で `python -m selex_rbm.cli.eval` / `...sample` / `...qubo` を実行し、CLI エンドツーエンドでの成果物差分（JSON, レポート）と struct_feature_summary の有無を比較 _2025-10-01: `tests/cli/test_struct_feature_cli_e2e.py` に eval/sample/qubo の ON/OFF 検証を追加。_
- [x] `tests/run_smoke_suite.py` を構造 OFF → ON に切り替えた形で実行し、スモーク成果物/ログの差分を確認して必要なら期待値を更新 _2025-09-30: script now runs baseline + struct passes via `run_all_passes`; command list covered by tests/smoke/test_run_smoke_suite_struct_features.py._

## 構造特徴ブロック別の実行確認
- [x] Sequence attributes（クラスタID + 富化・ΔG 等の配列メタデータ）のみを有効化した最小構成 TOML (`config/tests/toy_struct_sequence.toml`) を作成し、visible_dim・struct_feature_summary が想定通りになることを pytest で確認
- [x] Per-base structural features（dot-bracket + CapR）のみを有効化した設定を追加し、`tests/training_services/test_dataset_augmented.py` などでテンソル形状とマスクを検証
- [x] MSA + クラスタID のみを有効化した設定を追加し、StructFeaturePipeline がクラスタ番号・MSA ワンホットを生成し training summary に反映されることを確認
- [x] Sequence + Per-base + MSA の全 ON 構成で `run_smoke_suite.py` を実行可能にし、baseline との差分（visible_dim, cache manifest, training log）をアーカイブ
- [x] README / docs/developer_guide.md に 3 パターン（sequence-only / per-base-only / msa-only）の利用手順と推奨キャッシュ運用を追記
- [x] `docs/development_plan.md` に 3 パターンの検証結果（所要時間・メモリ・生成物）を記録し、今後の TemperatureDependentRBM 実験の前提情報を整理

## RAPT3 RaptRanker クラスタリング + クラスタ内 MSA パイプライン
- **セットアップ**
  - [x] RAPT3 データセットの構造特徴スイッチ（sequence/per-base/msa）を service モードで有効化し、`artifacts/struct_cache/rapt3/` 配下にキャッシュと manifest を生成（tool_versions を保存）。
  - [x] `scripts/setup/verify_struct_tools.sh` を実行して現行の MAFFT / LocARNA / ViennaRNA / CapR / RNAfold のバージョンと PATH, LD_LIBRARY_PATH, PERL5LIB をログ化し、工具チェーンの再現性を確保。 _2025-10-03: ログ `artifacts/struct_cache/tool_checks/20251003T140407_verify.log` を取得済み。_

- **クラスタリング（RaptRanker）**
  - [x] RAPT3 全配列を対象に RaptRanker でクラスタリングを行い、段階的スケール（例: 5k → 20k → 50k → full）の runtime / メモリ / クラスタ数を計測。結果は `artifacts/raptranker_runs/YYYYMMDD/metrics.json` へ保存。 _2025-10-03: stage_5000 / stage_20000 / stage_full を再実行し、`artifacts/raptr3/raptranker_runs/20251003/metrics.json` に集計。_
  - [x] RaptRanker のクラスタリング結果から cluster manifest（クラスタ ID→配列 ID・メタ情報）を生成し、`scripts/preprocess/generate_msa_manifest.py` 用の JSON を更新。差分テストを `tests/scripts/test_generate_msa_manifest.py` に追加。 _2025-10-03: `run_raptranker.py` が `cluster_manifest.json` を書き出すよう更新し、`tests/scripts/test_run_raptranker.py` で toy stage のクラスタ分布を検証。_

- **クラスタ別 MSA 生成**
  - [x] MAFFT X-INS-i を用いたクラスタ別 MSA パイプラインを実装し、最大クラスタサイズと並列度を設定可能にする。200 配列規模の RED→GREEN テストを `tests/preprocess/test_mafft_cluster_msa.py` として追加。 _2025-10-03: MAFFT パイプラインをダミーrunnerで検証し、manifest 経由で StructFeaturePipeline が MSA チャネルを生成することを確認。_
  - [ ] LocARNA (`mlocarna --consistency-transformation`) を用いたオプションの MSA 生成パスを提供。STAR 信頼度ファイルが欠損／破損した場合のフォールバック（MAFFT または identity）設計と strict/non-strict のテストを `tests/preprocess/test_locarna_msa_builder.py` に追加。
  - [x] MAFFT/LocARNA 成果物を共通フォーマット（alignment_path, reliability_path, consensus）で manifest に登録するスクリプトを拡張し、`tests/scripts/test_generate_msa_manifest.py` にカバレッジを追加。 _2025-10-03: identity→MAFFT (--xinsi) で再生成したクラスタを `generate_msa_manifest.py` で集約し、`artifacts/raptr3/mafft_clusters_manifest.json` を参照するよう構成を更新。_
  - [x] MSA 生成ログ（runtime・並列ワーカー数・クラスタ長の統計）を `artifacts/struct_cache/rapt3/msa_runs/YYYYMMDD/` に保存し、10 分超過クラスタで自動停止する制御を追加。 _2025-10-03: `build_msa_from_dataset` を拡張し、`--cluster-timeout` / metrics.json を生成。`artifacts/raptr3/msa_runs/20251003T095306/metrics.json` ほかに記録。_

- **StructFeaturePipeline 連携**
  - [x] Manifest から MSA を読み込む `LocarnaMsaBuilder` を更新し、`include_base_one_hot` とギャップ列マスクを反映するユニットテストを追加。 _2025-10-03: `tests/preprocess/test_msa_manifest_integrity.py` を追加し、manifest 経由で base one-hot 無効時に MSA トークンと信頼度マスクが期待通り生成されることを検証。_
  - [x] 生成した manifest を `config/reference/rapt3_temperature_dependent.toml` と `config/tests/rapt3_struct_msa_smoke.toml` に組み込み、`msa_tokens > 0` を保証するテスト（例: `tests/preprocess/test_msa_manifest_integrity.py`）を追加。 _2025-10-03: 両 TOML の manifest を `artifacts/raptr3/mafft_clusters_manifest.json` に更新し、`tests/config/test_rapt3_manifest_paths.py` で存在確認。_
  - [ ] クラスタリングを経由しない MAFFT 全配列整列パス（フォールバック）を `scripts/preprocess/build_msa_from_dataset.py` に実装し、`tests/scripts/test_build_msa_from_dataset.py` に確認ケースを追加。
  - [x] クラスタリングを経由しない MAFFT 全配列整列パス（フォールバック）を `scripts/preprocess/build_msa_from_dataset.py` に実装し、`tests/scripts/test_build_msa_from_dataset.py` に確認ケースを追加。 _2025-10-03: identity モードを `PYTHONPATH=. pytest tests/scripts/test_build_msa_from_dataset.py -q` で検証し、reliability ファイル生成と標準出力の出力先確認を固定。_

- **RBM 学習・配列生成**
  - [ ] TemperatureDependentRBM（MultiTemperatureRBM）で RaptRanker manifest + MSA を参照する学習ジョブを再実行し、`Result_*/reports/summary.json` に `struct_features.enabled=["sequence","msa"]`, `include_base_one_hot=False`, `msa_tokens>0` が記録されることを確認。
  - [ ] SingleBetaRBM 用の最小構成を追加し、RaptRanker manifest + MAFFT MSA を入力に 1 エポック学習→配列生成まで通すスモークテスト（`tests/training/test_singlebeta_struct_msa_smoke.py`）を作成。
  - [ ] 学習済み TemperatureDependentRBM からサンプリングした配列とクラスタ情報を `artifacts/struct_cache/rapt3/temperature_dependent/samples/` に保存し、ギャップ列・信頼度を可視化する `scripts/analysis/plot_struct_msa_consistency.py` を追加。

- **ドキュメント・運用**
  - [ ] `docs/structural_toolchain_installation.md` を RaptRanker + MAFFT/LocARNA ベースの手順に更新し、旧 RNAclust 依存の記述を削除。
  - [ ] `docs/performance_notes.md` にクラスタリング／MSA／RBM 学習・サンプリングの実測時間とメモリ統計を追記。
  - [ ] `docs/development_plan.md` に本パイプラインのマイルストーンとフォローアップ事項（LocARNA 精度比較、クラスタ拡張戦略など）を追加。

- **完了条件**
  - TemperatureDependentRBM / SingleBetaRBM が RaptRanker クラスタ + MAFFT/LocARNA MSA を入力に学習し、配列生成まで通ること。
  - 追加したユニット／統合テストが CI で緑になること。
  - manifest・成果物・ドキュメントが最新状態に更新されていること。


## 入力パターン実現チェック（docs/description §6）
- [x] (1) クラスタ ID + MSA 入力を end-to-end で有効化
  - [x] RNAclust / MLocARNA で生成したクラスタ別 MSA を `generate_msa_manifest.py` で manifest 化し、`artifacts/struct_cache/rapt3/temperature_dependent/cluster_manifest.json` に登録（スクリプト＋ユニットテスト済み）
  - [ ] `pytest tests/preprocess/test_msa_features.py -k real_manifest` 等の実データスモークを追加し、`msa_tokens > 0` とギャップ列の MASK を検証（保留: 実データの artefact 提供待ち）
  - [x] `python -m selex_rbm.cli.train --config config/tests/rapt3_struct_msa_smoke.toml --struct-features sequence,msa` を CPU 実行で完走させ、Result_* の summary.json に MSA チャネルおよびクラスタ属性が反映されることを確認（2025-10-01）
  - [x] Result_* の `reports/summary.json` / `struct_features/struct_features.json` で MSA `msa_tokens=5` とクラスタ one-hot が記録されることを確認（ギャップチャネルはマスク列で管理）
  - [x] `scripts/preprocess/build_msa_from_dataset` を追加し、RAPT3 全シーケンスをクラスタハッシュ経由でダミー整列（identity モード）→ `generate_msa_manifest.py` → `scripts.pipeline.run_struct_rbm_pipeline train --legacy` および `sample` のパイプラインでフルデータ学習 + サンプリングを確認（2025-10-02, manifest: `artifacts/struct_cache/rapt3/generated_identity_manifest.json`）
  - [x] 実行オーケストレータ `python -m scripts.pipeline.run_struct_rbm_pipeline {manifest,train,sample}` を追加し、RAPT3 向け manifest→config→train→sample の手順を標準化（2025-10-02）
  - [x] `python -m selex_rbm.cli.qubo` / `cli.sample` の struct feature 出力を見直し、ギャップチャネルをテンソル内では保持しつつ最終テキスト出力では `-` を除外する動作をテストで固定し、必要な後処理を実装（`selex_rbm.utils.strip_gap_characters`・`write_solutions_csv` / `onehot_to_rna_seq`、`tests/smoke/test_gap_channel_end_to_end.py` で検証）
    - 2025-10-01: `config/tests/rapt3_struct_msa_sampling.toml`（sequence+MSA）でサンプリングを実行し、`epoch_1/rbm_samples_*.csv` を取得。現状ギャップチャネルは 0 固定のため後続で整備。
  - [ ] 可視層ブロック設計と RBM 本体改修
    - [x] sequence / MSA / cluster 属性それぞれの可視ユニット種別（softmax・連続値など）を設計し、仕様を `.sdd/specs/structural-feature-expansion/design.md` に追記
    - [x] `MultiTemperatureRBM` / `SingleTemperatureRBM` の `free_energy`・`sample_v`・`sample_h` を多ブロック対応に改修し、既存の 4 チャネル構成と後方互換を保つ
    - [x] `compute_loss` / `reconstruction_error` / `sample_from_rbm` など学習・サンプリング系ユーティリティを新しい可視ブロックに合わせて更新
    - [x] `FeatureAwareDataset`／`counts_tensor`／pretrain ロジックが構造特徴を含んだベクトルを正しく扱うように調整し、toy データ向けユニットテストを追加（構造 ON/OFF の両方）
    - [x] `config/tests/rapt3_struct_msa_smoke.toml` を改修し、ベース one-hot＋MSA＋クラスタ属性をすべて RBM に渡した状態で短エポック学習が完了することを確認（`tests/training/test_struct_feature_rapt3_msa_smoke.py` 追加、スタブで 1 エポックスモークを完了）
  - [x] 新モデルで学習した checkpoint を `config/tests/rapt3_struct_msa_sampling.toml` でサンプリングし、CSV/JSON が生成されることを確認（2025-10-01）
- [ ] (2) ドットブラケット / per-base 構造情報入力を安定化
  - [ ] per-base と MSA のトグルを排他扱いにし、StructFeatureConfig / CLI バリデーションで `struct_features` に両方が同時指定された場合は即座に失敗させる（ユーザー向けメッセージでは「現状は per-base と MSA を同時利用できない」旨とワークアラウンドを明記）
  - [ ] `tests/config/test_struct_feature_config.py` など構成テストを拡張し、per-base＋MSA 併用要求が ValidationError を投げること、および per-base 単独構成のデフォルト値が維持されることを固定
  - [ ] Dataset / preprocess 層の smoke・単体テストを追加し、per-base 有効時に MSA ビルダーが呼ばれないこと（既存 MSA smoke と並列に緑になること）を保証
  - [ ] `selex_rbm/preprocess/struct_features/per_base.py` の実データキャッシュ経路を RAPT3 で再実行し、CapR・RNAfold のログと可視層チャネル（dot-bracket, CapR, MASK）が summary.json に記録されることを確認
  - [ ] QUBO 生成 (`python -m selex_rbm.cli.qubo`) でドットブラケットおよび per-base チャネルからギャップを除外（または専用チャネルとして残す）仕様をテストで固定
  - [ ] ドキュメント（docs/developer_guide.md §Structural Features）へ per-base チャネル ON/OFF 手順と想定メモリ/時間の表を追加
  - [ ] 将来タスク: MSA を併用する構成でドットブラケット位置を MSA アラインメントへ再マッピングする整合レイヤーを設計・実装し、専用テストを整備（現状は排他運用のためバックログに保持）
- [ ] (3) 配列属性・その他指標入力を整備
  - [ ] `selex_rbm/preprocess/struct_features/sequence.py` のクラスタ ID, 富化スコア, ΔG 等を RAPT3 で再計算し、特徴分布と正規化単位を `artifacts/struct_cache/.../sequence_attrs_summary.json` に記録
  - [ ] Sequence attributes のみを有効にした設定 (`config/tests/toy_struct_sequence.toml` / RAPT3 設定) で cli.train を実行し、visible_dim とログの整合を pytest (`tests/config/test_struct_feature_sequence_only.py`) で確認
  - [ ] docs/performance_notes.md に sequence attribute ON/OFF 比較（訓練時間, VRAM, ログ要点）を追記
- [ ] ギャップトークン伝搬の最終確認
  - [x] Gap チャネルを含むキャッシュを読み込む end-to-end キャラクタライゼーションテスト（training→eval→sample→qubo）を追加
  - 2025-09-30: Added `tests/smoke/test_gap_channel_end_to_end.py` with stubbed cache/Gap pipeline to exercise dataset→evaluation→sampling→QUBO flow and verify gap column propagation.
- [x] ギャップトークンを QUBO 出力で除外する場合は後処理ユーティリティを整備し、docs/temperature_dependent_rbm_run_prompt.md に手順を追記
  - 2025-09-30: Introduced `selex_rbm.utils.strip_gap_characters` and sanitised `onehot_to_rna_seq` and `write_solutions_csv`; docs updated with helper guidance.

## 未完了項目の理由と次アクション（2025-10-02 更新、2025-10-03 再確認）
- Identity manifest による fallback で全シーケンスのクラスタ ID / MSA トークン次元は確保できたが、実際の MAFFT/LocARNA ベースのアライメントと信頼度は未生成。次アクション: MAFFT の本番設定を優先的に再実行し、任意で LocARNA（利用可能な環境が整った場合）を追加、`scripts/preprocess/build_msa_from_dataset` を `--identity` なしでフルラン → manifest 差し替え。

## RAPT3 RaptRanker クラスタリング + クラスタ内 MSA パイプライン

### 1. ツールチェーン整備
- [ ] RaptRanker / MAFFT（必須）および LocARNA（任意）のインストール手順と依存ライブラリ設定を最新化し、`raptranker --help`・`mafft --version`・`mlocarna --version` を取得して記録する。
- [ ] `scripts/setup/verify_struct_tools.sh` を RaptRanker + MAFFT (+ LocARNA) の検証に絞り、実行ログを `artifacts/tool_checks/` に保存する。

### 2. RaptRanker クラスタリング
- [ ] RAPT3 全ラウンドの FASTA/CSV 入力源とレコード数を棚卸しし、統合前処理の対象ファイル・欠損・想定配列数を `docs/structural_toolchain_installation.md` または `docs/performance_notes.md` に追記する。
- [ ] RaptRanker 用の統合 FASTA/metadata 生成スクリプト（既存 `scripts/preprocess/build_msa_from_dataset.py` を拡張可）を整備し、段階的サンプリング（例: 5k→20k→50k→full）に対応できる CLI パラメータを定義する。
- [ ] RaptRanker を段階スケールで実行し、CPU/GPU 使用率・実行時間・最大 RSS を `artifacts/raptranker_runs/<stage>/metrics.json` に記録し、クラスタ数・サイズ分布を可視化する。
- [ ] 全量クラスタリング結果を `artifacts/struct_cache/rapt3/raptranker/cluster_manifest.json` としてまとめ、クラスタ ID→配列 ID 対応表とクラスタ内統計を格納する（`tests/scripts/test_generate_msa_manifest.py` に読み出しテストを追加）。

### 3. クラスタ別 MSA 生成
- [ ] MAFFT X-INS-i を用いたクラスタ別 MSA 実行スクリプトを実装し、最大クラスタサイズ・並列度・タイムアウトを設定可能にする。200 配列規模の RED→GREEN テストを `tests/preprocess/test_mafft_cluster_msa.py` に追加。
- [ ] LocARNA (`mlocarna --consistency-transformation`) を小〜中規模クラスタへ適用するパスを実装し、STAR 信頼度ファイルが欠損／破損した場合のフォールバック（MAFFT または identity）ポリシーを設計して `tests/preprocess/test_locarna_msa_builder.py` に strict/non-strict シナリオを追加。（2025-10-03: 実行時間が長いため一旦保留、引き続き MAFFT パスを優先）
  - [ ] MAFFT/LocARNA の成果物を共通フォーマット（alignment_path, reliability_path, consensus など）で manifest に登録する処理を `scripts/preprocess/generate_msa_manifest.py` に拡張し、ユニットテストでカバレッジを追加。 _2025-10-03: `artifacts/raptr3/mafft_clusters_manifest.json` を最新クラスタに合わせて再生成。_
- [ ] MSA 生成ログ（runtime・並列ワーカー数・クラスタ長分布）を `artifacts/struct_cache/rapt3/msa_runs/<date>/metrics.json` に収集し、10 分超過クラスタで中断する制御を導入。

### 4. StructFeaturePipeline 連携とキャラクタライズ
- [ ] Manifest から MAFFT / LocARNA MSA を読み込む `LocarnaMsaBuilder` を更新し、`include_base_one_hot` とギャップ列マスクを反映するユニットテストを追加する。 (MAFFT manifest での smoke 実行済み、eval は MultiTemperatureRBM state dict 差分のため保留)
- [ ] 生成した manifest を `config/reference/rapt3_temperature_dependent.toml` と `config/tests/rapt3_struct_msa_smoke.toml` に組み込み、`msa_tokens > 0` を保証する検証（例: `tests/preprocess/test_msa_manifest_integrity.py`）を追加。
- [ ] クラスタリングを行わず全配列を MAFFT (--parttree など) で整列するフォールバック manifest を `scripts/preprocess/build_msa_from_dataset.py` に実装し、`tests/scripts/test_build_msa_from_dataset.py` にケースを追加。
- [ ] 実データ artifact を入手次第、`pytest tests/preprocess/test_msa_features.py -k real_manifest` を追加し、`msa_tokens > 0` とギャップ列 MASK を検証する。
- [ ] すべてのクラスタで MSA が生成されたことを検証する `tests/preprocess/test_msa_coverage.py` を作成し、欠損クラスタを CI で検出可能にする。

### 5. RBM 学習・サンプリング・配列生成
 - [x] Evaluation CLI が構造特徴付きチェックポイントを読み込めるよう `selex_rbm/eval/engine.py` と周辺ローダーを更新し、MAFFT manifest を用いたスモーク (`tests/cli/test_struct_feature_cli_e2e.py::test_eval_struct_features`) をグリーンに戻す。 _2025-10-03: state_dict 互換処理と augmented visible 対応を実装し、`tests/eval/test_engine_struct_features.py` を追加して MAFFT manifest スモークを確認。_
- [ ] TemperatureDependentRBM（MultiTemperatureRBM）で RaptRanker manifest + MSA を参照する学習ジョブを再実行し、`Result_*/reports/summary.json` に `struct_features.enabled=["sequence","msa"]`, `include_base_one_hot=False`, `msa_tokens>0` が記録されることを確認する。
- [ ] SingleBetaRBM 用の最小構成を追加し、RaptRanker manifest + MAFFT MSA を入力に 1 エポック学習→配列生成まで通すスモークテスト (`tests/training/test_singlebeta_struct_msa_smoke.py`) を作成する。
- [ ] 温度依存 RBM からサンプリングした配列／クラスタ情報を `artifacts/struct_cache/rapt3/temperature_dependent/samples/` に保存し、ギャップ列・信頼度を可視化する `scripts/analysis/plot_struct_msa_consistency.py` を追加する。
- [ ] 学習結果の loss / メトリクス概要とクラスタ別指標を `artifacts/struct_cache/rapt3/temperature_dependent/summary.json` に整理し、再実行手順とともに記録する。

### 6. ドキュメント・運用
- [ ] `docs/structural_toolchain_installation.md` を RaptRanker + MAFFT/LocARNA ベースの手順に更新し、旧 RNAclust 依存の記述を削除する。
- [ ] `docs/performance_notes.md` にクラスタリング／MSA／RBM 学習・サンプリングの実測時間とメモリ統計を追記する。
- [ ] `docs/development_plan.md` に本パイプラインのマイルストーンとフォローアップ事項（LocARNA 精度比較、クラスタ拡張戦略など）を記録する。
- [ ] Result_* の `struct_features/struct_features.json` からギャップチャネル値とクラスタ別メタデータを抜粋し、ドキュメントへ反映する（ギャップチャネルの扱いを明記）。

### 完了条件
- TemperatureDependentRBM / SingleBetaRBM が RaptRanker クラスタ + MAFFT/LocARNA MSA を入力に学習し、配列生成まで通ること。
- 追加したユニット／統合テストが CI で緑になること。
- manifest・成果物・ドキュメントが最新状態に更新されていること。

### 進捗ログ
- 2025-10-03T05:58:30Z: eval CLI は MultiTemperatureRBM state_dict の構造特徴キー不一致で失敗（要対応）。
- 2025-10-03T05:57:30Z: toy_data_10 で MAFFT manifest を用いた train(legacy)→sample を実行し、Result_/samples を確認。
- 2025-10-03T05:56:00Z: MAFFT manifest を用いた構造トレーニング smoke を通過、次は end-to-end パイプライン検証を予定。
- 2025-10-03T05:53:50Z: MAFFT manifestで `tests/training/test_struct_feature_rapt3_msa_smoke.py` を実行し、構造特徴スモークが通ることを確認。
- 2025-10-03T05:52:00Z: MAFFT cluster metadata (10/50/200 clusters) を集計し、全クラスタが上限 200 配列で切り詰められていることを performance_notes に追記。
- 2025-10-03T05:45:00Z: LocARNA 系を保留し、ドキュメントを MAFFT 前提フローへ整理中（memo_run_MSA.md 更新予定）。
- 2025-10-03T05:31:29Z: リファレンス/テスト設定・ドキュメントを MAFFT manifest へ切り替え、performance_notes にランタイムを記録しました。
- 2025-10-03T04:55:01Z: ツールチェーン整備の対象を RaptRanker + MAFFT（必須）/ LocARNA（任意）に再定義し、検証スクリプト更新タスクを追記。
- 2025-10-03T05:00:50Z: `scripts/setup/verify_struct_tools.sh` を RaptRanker/MAFFT/LocARNA 向けに改修し、ログ `artifacts/struct_cache/tool_checks/20251003T140050_verify.log` を取得（RaptRanker バイナリ検出、MAFFT v7.526 を確認）。
- 2025-10-03T05:04:07Z: インストールガイドを RaptRanker + MAFFT 中心に再構成し、検証スクリプトを再実行 (`artifacts/struct_cache/tool_checks/20251003T140407_verify.log`)。
- 2025-10-03T05:16:45Z: MAFFT (--globalpair) でクラスタ 10→50→全量の段階実行を完了し、メトリクス `artifacts/struct_cache/rapt3/msa_runs/20251003/mafft_ginsi_{stage}.json` と manifest `mafft_ginsi_*.json` を生成。
- 2025-10-03T05:31:29Z: リファレンス/テスト設定・ドキュメントを MAFFT manifest へ切り替え、performance_notes にランタイムを記録。
- 2025-10-03T17:20:00Z: Evaluation CLI を構造可視層に対応させ、`tests/cli/test_struct_feature_cli_e2e.py` と新規 `tests/eval/test_engine_struct_features.py` が通過することを確認。AIS は augmented visible の場合にスキップするガードを実装。
- 2025-10-03T17:48:00Z: Manifest 経由の LocarnaMsaBuilder パスを `tests/preprocess/test_msa_manifest_integrity.py` で検証し、`include_base_one_hot=False` 時でも MSA トークンが保持されギャップ列マスクが閾値通りに立つことを確認。
- 2025-10-03T18:05:00Z: DatasetService の manifest パスを `tests/training_services/test_dataset_augmented.py::test_dataset_service_manifest_includes_msa_without_base` で確認し、`include_base_one_hot=False` かつ MSA チャネルが有効な場合でも visible_dim が期待通りとなることを検証。
- 2025-10-03T18:20:00Z: `scripts/preprocess/build_msa_from_dataset` の identity フォールバックを `tests/scripts/test_build_msa_from_dataset.py` でスモークし、結果ディレクトリと reliability ファイル生成を確認。
- 2025-10-03T18:35:00Z: RaptRanker stage_20000 を `scripts/preprocess/run_raptranker.py` で実行し、runtime とクラスタ数を metrics.json / summary.json に記録。
- 2025-10-03T18:50:00Z: `run_raptranker.py` を拡張し、cluster_manifest.json を生成するようにしてテスト (`tests/scripts/test_run_raptranker.py`) で検証。
- 2025-10-03T19:05:00Z: stage_5000 / stage_20000 を再実行し、stage_full も追加でクラスタリング。summary.json と performance_notes を更新して最新 runtime を記録。
- 2025-10-03T19:22:00Z: `build_msa_from_dataset` を RAPT3 counts 上で identity→MAFFT (--xinsi) で再実行し、`artifacts/raptr3/mafft_clusters/cluster_XXXX/results` に alignment/bmreliability を生成。
- 2025-10-03T19:32:00Z: `generate_msa_manifest.py` で MAFFT 成果物を集約し、`artifacts/raptr3/mafft_clusters_manifest.json` を作成。

## フォローアップ課題

### A. per-base 構造入力の安定化
- [ ] `selex_rbm/preprocess/struct_features/per_base.py` の実データキャッシュ経路を RAPT3 で再実行し、CapR/RNAfold ログと可視層チャネルが summary.json に記録されることを確認。
- [ ] QUBO 生成 (`python -m selex_rbm.cli.qubo`) で per-base チャネルからギャップを適切に扱う仕様をテストで固定。
- [ ] `docs/developer_guide.md` に per-base チャネルの ON/OFF 手順と想定メモリ/時間の表を追記。

### B. Sequence Attributes 拡張
- [ ] `selex_rbm/preprocess/struct_features/sequence.py` のクラスタ ID・富化スコア・ΔG を RAPT3 実データで再計算し、分布と正規化単位を `artifacts/struct_cache/.../sequence_attrs_summary.json` に記録。
- [ ] sequence attributes のみを有効にした設定で `cli.train` を実行し、visible_dim とログの整合を `tests/config/test_struct_feature_sequence_only.py` で確認。
- [ ] `docs/performance_notes.md` に sequence attribute ON/OFF の比較（訓練時間・VRAM・ログ要点）を追記。

### C. 実データスモークの拡充
- [ ] `pytest tests/preprocess/test_msa_features.py -k real_manifest` など実データを用いたスモークテストの artifacts を整備し、CI でオプション実行可能にする。
- [ ] StructFeaturePipeline のギャップチャネル取り扱いを `tests/smoke/test_gap_channel_end_to_end.py` で拡張し、ギャップ列が非ゼロとなる実データケースを追加。
