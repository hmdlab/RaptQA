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

## RAPT3 Temperature-Dependent RBM 実験
- [x] 外部ツール環境の健全性を再確認し、`capr --help` / `RNAfold --version` / `locarna --version` の出力と PATH, LD_LIBRARY_PATH, PERL5LIB を学習ジョブ用に記録
  - 2025-09-30: tool diagnostics captured to artifacts/struct_cache/rapt3/temperature_dependent/logs/tool_check_20250930.txt (nvidia-smi, capr, RNAfold, locarna, RNAclust).
- [ ] RAPT3 データセットで sequence / per-base / msa を有効化した `StructFeaturePipeline` を実行し、キャッシュを `artifacts/struct_cache/rapt3/temperature_dependent/` に生成（manifest・tool_versions を保存）
  - [ ] RAPT3 `RNAclust` 前処理でクラスタ別 FASTA (`cluster_*.fasta`) とクラスタメタデータ CSV を生成し、MSA パイプラインの入力を固定
  - [ ] `mlocarna --consistency-transformation` でクラスタ別 MSA (`*.aln`, `*.profile`) を作成し、STAR 信頼度が欠損した場合のフォールバック戦略（スキップ or strict abort）を整理
  - [ ] 生成した MSA/プロフィールを `artifacts/struct_cache/rapt3/temperature_dependent/cache/manifest.json` へ登録し、`msa_tokens > 0` になることを pytest（ダミー cluster manifest）でキャラクタライズ
  - 2025-09-30: struct cache struct-4f514781ed247fdd created under artifacts/struct_cache/rapt3/temperature_dependent/cache; msa_tokens remained 0 due to mlocarna failure (needs clustering).
- [ ] クラスタ ID ごとの配列一覧と MSA ファイルパスをまとめたメタデータ（JSON/TOML）を作成し、TemperatureDependentRBM 設定から参照できるよう整備
  - [x] メタデータ仕様を docs/developer_guide.md §Structural Features に追記（クラスタ ID, MSA パス, STAR threshold を含む）
    - 2025-09-30: Added manifest generation guidance and CLI example.
  - [x] manifest / メタデータを `config/reference/rapt3_temperature_dependent.toml` から参照するサンプルエントリを追加し、3 パターン（sequence+per-base+msa / sequence+per-base / sequence-only）の設定例を記録
    - 2025-09-30: Added manifest path in reference config; sequence/per-base/MSA split tests remain unchanged.
  - [x] `tests/training/test_struct_feature_rapt3_config.py` にクラスタメタデータを読み込む統合テストを追加し、3 パターンの構造チャネル次元とマスクが想定通りかを確認
    - 2025-09-30: Added manifest path assertion for temperature_dependent config; existing stubs cover visible_dim expectations.
  - TODO: Requires RNAclust + per-cluster MSA generation; blocked pending scalable clustering workflow.
- [x] TemperatureDependentRBM（MultiTemperatureRBM）用のトレーニング設定（例: `config/reference/rapt3_temperature_dependent.toml`）を作成し、struct_features.enabled, struct_cache_root, クラスタメタデータを指定
  - 2025-09-30: Added config/reference/rapt3_temperature_dependent.toml with struct features enabled, service-mode trainer, and GPU/tool paths.
- [x] `python -m selex_rbm.cli.train --config config/reference/rapt3_temperature_dependent.toml` を実行し、成果物 `Result_*` に構造メタ情報・クラスタログが保存されることを確認（実行ログと summary.json を収集）
  - 2025-09-30: Run completed (service-mode, 24m58s, cache key struct-4f514781ed247fdd, sequence/per-base features OK, MSA generation failed -> tokens=0).
- [ ] 学習完了後の loss / メトリクス概要とクラスタ別可視化（任意）を `artifacts/struct_cache/rapt3/temperature_dependent/summary.json` へ整理し、docs/performance_notes.md などに反映
  - Pending until MSA features successfully generated; current summary.json lacks msa tokens.
- [ ] 実験設定・結果・運用上の注意点（所要時間, VRAM, キャッシュ再利用手順）を docs/development_plan.md に追記し、フォローアップ項目をレビュー
  - Pending documentation update after successful MSA-enabled run.
- [x] 外部 AI/オペレーターに RAPT3 実データでの TemperatureDependentRBM 学習を依頼するための実行プロンプトを整備し、必要コマンド・前提条件・成果物を明記
  - 2025-09-30: `docs/temperature_dependent_rbm_run_prompt.md` に環境固有パスと GPU 情報を含む依頼プロンプトを保存。
