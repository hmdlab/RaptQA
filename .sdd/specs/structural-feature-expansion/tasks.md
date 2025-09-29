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
- [x] DatasetService デフォルトビルダーで CapR + RNAfold を実行し、可視層に 10 チャネルの per-base 特徴（6 states + 4 tokens）を追加（2025-09-29）
- [x] MsaFeatureBuilder を実装し、RNAclust→mlocarna→RNAalifold パイプラインと STAR 信頼度マスク、クラスタ ID エンコードを構築（description §6.3 / terminology）
- [x] `tests/preprocess/test_msa_features.py` を追加し、STAR 閾値・ギャップトークン・クラスタ ID の整合を確認（description §6.3）
- [ ] LocARNA + mlocarna を直接呼び出す構造 MSA ビルダーを StructFeaturePipeline に接続し、star_confidence と msa_tokens を生成（RNAclust 依存を排除）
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
- [ ] Migration Plan ステップ 5 の性能・コスト記録用に、構造 ON/OFF でのベンチマーク収集スクリプト/ノートのドラフトを作成（description §8）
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
- [ ] 既存 smoke (`tests/run_smoke_suite.py`) を構造トグル OFF で実行し、成果物差分を確認して必要なら期待値更新（description §7 / risks） _service-mode analogue covered via tests/smoke/test_struct_feature_smoke.py; CLI smoke update pending_
- [ ] 構造 ON (最小設定) での smoke / regression を追加し、実行時間・VRAM を記録してリグレッション防止（description §7, §8） _service-mode analogue covered via tests/smoke/test_struct_feature_smoke.py; real external-tool run TBD_

## パフォーマンス・回帰確認
- [ ] 外部ツール前処理と RBM トレーニングの before/after ランタイム・VRAM を比較し、`artifacts/struct_cache/benchmark.md` に記録（description §8 / risks）
- [ ] 既存 config/reference/* を用いた代表ワークフローで構造 OFF の回帰テストを実行し、成果物差分がないことを確認（description §7, §9）
- [ ] ベースラインと構造 ON のパフォーマンス／メモリ比較を docs/performance_notes.md に追記し、運用判断に必要な情報を揃える（description §7, §8）
- [x] RAPT3 データセットで構造特徴パイプライン全体（RNAclust, RNAfold/CapR, StructFeaturePipeline）の実行時間とメモリ消費を `/usr/bin/time -v` で計測し、`artifacts/struct_cache/rapt3_timings/` と `docs/performance_notes.md` に反映する
  - 2025-09-29: struct ON/OFF runs captured via legacy trainer（200 epochs）; logs under `artifacts/struct_cache/rapt3_timings/20250929/`, summary aggregated in `artifacts/struct_cache/rapt3/benchmarks/20250929/summary.json`; documentation updated (`docs/performance_notes.md`, `artifacts/struct_cache/benchmark.md`). Follow-up: CapR/locarna ビルダー統合後に再計測し、per_base_states / msa_tokens が非ゼロになることを確認。
- [ ] LocARNA / RNAclust のクラスタリングモードで MSA 生成手順を確認し、`RNAclustAlignRange.pl` など付属スクリプトの使い方をdocsに追記（design.md §6.3）
  - 2025-09-29: `scripts/performance/struct_feature_tool_probe.py` で RNAclust を試行したが `MLocarna.pm` 未インストールにより `--malig` フェーズが失敗。Perl モジュールを導入し、成功条件/コマンド例をまとめること。
- [ ] RAPT3 本番設定で `python -m selex_rbm.cli.train` に構造特徴トグルを有効化した学習を実行し、`Result_*` の summary/log に visible_dim などが記録されること、既存オフライン成果物と整合することを検証
- [ ] 構造トグル ON/OFF で `python -m selex_rbm.cli.eval` / `...sample` / `...qubo` を実行し、CLI エンドツーエンドでの成果物差分（JSON, レポート）と struct_feature_summary の有無を比較
- [ ] `tests/run_smoke_suite.py` を構造 OFF → ON に切り替えた形で実行し、スモーク成果物/ログの差分を確認して必要なら期待値を更新 _tracked after service-mode regression proves stable_
