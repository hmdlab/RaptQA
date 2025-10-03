# 開発者向けガイド

このドキュメントは、SELEX RBM ツールキットを継続的に改良する際の作業手順と注意事項をまとめたものです。最新の進捗・ブロッカーは `docs/development_plan.md` に集約しているため、作業開始前に必ず確認してください。

## 1. 基本方針

1. **モジュール境界を守る** — 新しい機能は既存のパッケージ構成 (`selex_rbm/training`, `selex_rbm/eval` など) に沿って実装し、巨大な単一ファイルへ逆戻りしないようにします。
2. **設定は必ずデータクラス経由で処理** — `selex_rbm/training.config` や今後追加する各モジュールの設定ヘルパーを利用し、CLI からの上書きも専用関数 (`apply_runtime_overrides` など) に集約します。
3. **アーティファクトの一貫性** — ファイル出力は `ArtifactManager` (あるいは将来用意する類似クラス) を通じて行い、結果ディレクトリの構造を一定に保ちます。
4. **テストを最優先** — 変更点をステージする前に `python -m unittest discover tests` と `python tests/run_smoke_suite.py` を必ず実行し、両方が成功してからコミットします。
5. **小さく頻繁なコミット** — フェーズごとの完了や明確なサブタスク単位でコミットし、即座に `git push` します。何を・いつ行ったかは `docs/development_plan.md` の Change Log / Progress 欄に追記します。

## 2. 機能追加の手順

1. **計画確認** — 作業前に `docs/development_plan.md` を確認し、必要ならタスクやスコープを更新します。計画を変更した場合は変更理由と新タスクを同ファイルへ即時に記録してください。
2. **実装** — 新規コードは該当パッケージに追加し、公開 API は `__init__.py` でエクスポートします。既存の命名規則や型アノテーションを踏襲してください。学習モジュールでは「非負制約 + L1\(^2\) 正則化 (`l1_square_lambda`)」が既定である点に留意し、追加のハイパーパラメータは TOML を通じて設定できるようにします。
3. **テスト** — 軽量なユニットテストを `tests/` 以下に追加し、必要ならスモークテストにもチェックポイントを増やします。
4. **ドキュメント更新** — 利用手順や開発メモが変わった場合は `docs/README.md`、`docs/performance_notes.md`、このガイドなど関連資料を更新します。
5. **コミット** — テスト成功後に該当ファイルのみを `git add` し、分かりやすいメッセージでコミット→プッシュします。

> **Config layout:**
> - `config/reference/` … リリース向けテンプレート (RAPT3/CDga7/Eval/QUBO)。必要な差分のみ残し、コメントで背景を記載。
> - `config/tests/` … `toy_*` などテスト専用の最小構成。
- `config/templates/` … すべてのオプションを列挙したひな型 (`default_config.toml`)。新規実験はここからコピーして開始する。`[runtime.vram_guard]`・`[runtime.annealing_schedule]`・`[runtime.single_beta]` など Objective B で追加されたセクションもここで管理し、CLI からの上書き (`--vram-threshold`, `--annealing-schedule`, `--single-beta`) と整合を取る。サンプリング系は `sampler_mode`/`annealing_*` を追記済み (`config/reference/rapt3_sampling.toml` など) なので、温度スケジュールを切り替える際は TOML + CLI の両方に注意する。
- 構造特徴の有効化: `runtime.struct_features.enabled` で `sequence` / `per-base` / `msa` を切り替える。MSA を ON にした状態で RNAalifold を呼び出してコンセンサス構造や ΔG・SCI を記録したい場合は `runtime.struct_features.enable_msa_consensus=true` もしくは CLI の `--struct-msa-consensus` を併用する。結果は `Result_*/struct_features/struct_features.json` と `Result_*/reports/summary.json` の `struct_features` セクションへ反映されるため、レビューや再現実行時はこれらのファイルを必ず添付する。構造ブロックごとに以下の toy テンプレートを用意しており、pytest でキャラクタライゼーションが可能:
  - Sequence のみ … `config/tests/toy_struct_sequence.toml` (`tests/config/test_struct_feature_sequence_only.py`)
  - Per-base のみ … `config/tests/toy_struct_per_base.toml` (`tests/config/test_struct_feature_per_base_only.py`)
  - MSA のみ … `config/tests/toy_struct_msa.toml` (`tests/config/test_struct_feature_msa_only.py`)
  - 全ブロック … `config/tests/toy_struct_all.toml` (`tests/config/test_struct_feature_all_enabled.py`)
  `tests/run_smoke_suite.py` は baseline + 構造 ON の 2 パスを常に実行し、差分を artifacts にまとめる。
- **LocARNA / MLocarna ツールチェーンの再構築** — 2025-09-29 時点では `mlocarna` が Perl モジュール (`MLocarna.pm`) を読み込めずにセグメンテーションフォルトへ到達する事例が確認された。以下の手順でツールチェーンを再構築し、`runtime.struct_features.msa_tools` からバイナリとライブラリパスを配線する。
  1. [LocARNA 2.0.x ソースアーカイブ](https://locarna.github.io/) を `external/` に展開し、ビルド用ディレクトリを作成。
     ```bash
     tar xf locarna-2.0.1.tar.gz -C external/
     cd external/locarna-2.0.1
     ./configure --prefix=$HOME/local/locarna --enable-mlocarna
     make -j$(nproc)
     make install
     ```
  2. インストール先には Perl モジュール群が `share/locarna/perl5` 配下に配置される。`cpanm --installdeps .` などで不足モジュールを補完し、`PERL5LIB=$HOME/local/locarna/share/locarna/perl5` が有効になっていることを `perl -MLocarna -e1` で確認。
  3. `mlocarna`, `locarna`, `locarna_p`, `RNAalifold`, `RNAfold` などバイナリが `$HOME/local/locarna/bin` と `$HOME/local/viennarna/bin` に存在することを確認し、`LD_LIBRARY_PATH` に `$HOME/local/locarna/lib` を追加。環境変数を明示的に指定しないと `locarna_p` 読み込み時にセグフォが再発するため、ターゲット環境に合わせたパスを正確に設定する。
  4. `pyproject.toml` から editable インストールした環境で以下の TOML 例を追加し、サービス層から env が渡るようにする。
     ```toml
     [runtime.struct_features.msa_tools]
     bin_dir = "~/local/locarna/bin"
     perl5lib = "~/local/locarna/share/locarna/perl5"
     library_path = "~/local/locarna/lib"
     mlocarna = "~/local/locarna/bin/mlocarna"
     rnaalifold = "~/local/viennarna/bin/RNAalifold"
     rnafold = "~/local/viennarna/bin/RNAfold"
     threads = 4
     mlocarna_args = ["--tgtdir-mode", "overwrite"]
     extra_env.LOCARNA_PROFILE = "default"
     ```
     `struct_features.msa_tools` は `bin_dir` で指定したパスを `PATH` と `LOCARNA_BIN` に追加し、`perl5lib` と `library_path` をそれぞれ `PERL5LIB`, `LD_LIBRARY_PATH` に前置する。追加の環境変数は `extra_env` で指定する。
 5. 設定反映後に `python scripts/performance/struct_feature_tool_probe.py --tag <date>` を実行し、`mlocarna`, `locarna_p`, `RNAalifold` のコマンド呼び出しが成功すること、`artifacts/struct_cache/tool_checks/<date>/` にバージョンログが保存されることを確認する。`struct_features.enabled=['msa']` で toy データを走らせ、`command_runner` のログに `cache_hit=false` → `cache_hit=true` が記録されれば外部ツールの再実行が抑制されている。
- **RNAclust クラスタリング／アラインメントの実行手順** — MSA パイプラインで LocARNA 距離→RNAclust クラスタリング→MLocarna 多重アラインメントを通したい場合の推奨コマンド。
  1. LocARNA の距離行列を取得: `locarna_p --tgtdir <work>/pairwise --fa input.fasta --write-rnaalifold`
  2. RNAclust でクラスタリング: `RNAclust --fasta input.fasta --dir <work>/rnaclust_out --malig --locarna-bin=$LOCARNA_BIN`
  3. `RNAclustAlignRange.pl` を使ってクラスタ単位の FASTA を生成し、以下のように `mlocarna` を呼び出す。
     ```bash
     export PERL5LIB=$HOME/local/locarna/share/locarna/perl5:$PERL5LIB
     export LOCARNA_BIN=$HOME/local/locarna/bin
     export PATH=$LOCARNA_BIN:$PATH
     perl $LOCARNA_BIN/RNAclustAlignRange.pl --fasta input.fasta --dir <work>/rnaclust_out --range 1-10 \
       | mlocarna --tgtdir <work>/mlocarna_out --threads=4 --locarna-bin=$LOCARNA_BIN
     ```
  4. `mlocarna` 実行後、`result.aln`・`result.bmreliability`・`result.amreliability` を `StructFeaturePipeline` が参照できるキャッシュパスへ配置する。STRICT モードではこれらのファイルが欠落すると即座に失敗するため、CI ではモックの `RNAclustAlignRange.pl` 出力をフィクスチャ化している (`tests/preprocess/test_locarna_msa_builder.py`)。
  5. 生成された `result.aln` 群からマニフェストを作成するには、`python -m scripts.preprocess.generate_msa_manifest <alignment_root> --output artifacts/struct_cache/rapt3/mafft_ginsi_full_manifest.json --sequence-length 40 --dataset-dir data/RAPT3/processed/counts` を実行し、TOML の `[runtime.struct_features.msa_tools].manifest` に出力パスを指定する。マニフェストが存在する場合、`LocarnaMsaBuilder` は既存アラインメントを再利用し `mlocarna` を呼び出さない。
  5. 失敗例を調査する場合は `ENV LOCARNA_BIN` と `PERL5LIB` の設定漏れ、`RNAclustAlignRange.pl` の Perl 依存を優先的に確認する。`artifacts/struct_cache/tool_checks/<date>/rnaclust_run/` にログを残すこと。

## 3. テストコマンドの一覧

| コマンド | 目的 |
|----------|------|
| `ruff check .` | Lint 規約違反の検出。修正後は再実行してクリーンになること。 |
| `python -m black --check --fast .` | フォーマッタとの乖離確認。必要なら `--diff` なしで自動整形。 |
| `mypy` | 型チェック。`selex_rbm` パッケージ全体を対象にエラーゼロを維持する。 |
| `python -m unittest discover tests` | ユニットテスト一式。メトリクス・アーティファクト・プロットの基本動作確認。 |
| `python tests/run_smoke_suite.py` | `toy_data_10` を用いたエンドツーエンドの回帰テスト。 |
| 実データ向けトレーニング (`config/reference/rapt3_*`) | 本番性能検証。必要時のみ。結果を `docs/development_plan.md` に記録する。 |

大型機能の際は、アニーラを用いた実走テストや AIS のスポットチェックなども追加で検討してください。

### 3.1 リグレッション実行カレンダー (v0.3.0+)

- **各 PR / main へのマージ前** — `ruff check .` → `python -m black --check --fast .` → `mypy` → `PYTHONPATH=. pytest -q`。CI でも同一コマンド列を実行し、失敗時は修正が入るまでマージ禁止。
- **ナイトリー (UTC 02:00, CPU ランナー)** — `PYTHONPATH=. pytest -q` と `PYTHONPATH=. python tests/run_smoke_suite.py` を連続実行し、`artifacts/nightly/YYYYMMDD/` に JUnit XML・smoke ログ・seed を保存。
- **火/金 GPU スモーク (GitHub Actions 自動化)** — `.github/workflows/gpu-smoke.yml` が 06:00 UTC に `python -m scripts.ci.run_gpu_smoke` を実行し、`artifacts/gpu_smoke/<timestamp>/probe_{summary,details}.json` をアップロードします。GPU ランナー障害時は `CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python tests/run_smoke_suite.py` と `python -m selex_rbm.cli.qubo --config config/reference/qubo_toy.toml --solver.simulation_device auto`、`selex-rbm-gpu-smoke --artifact-dir artifacts/gpu_smoke --device cuda:0` を手動で回し、VRAM / wall-time 閾値 (既定: ≤2 GiB, ≤300 s) を確認してください。10% 超の変動は `docs/performance_notes.md` に記録して調査します。
- **月初ビジネスデー** — `config/reference/rapt3_main_200_heavy.toml` を GPU で再実行し、Eval/QUBO も含めた完全回帰を行う。結果は `docs/rapt3_production_validation.md` と `artifacts/monthly/YYYYMM/` に保存。
- **リリース前 24 時間以内** — 上記すべてに加え、`python -m build` → `pip install dist/*.whl` → `tests/run_smoke_suite.py` を新しい仮想環境で実行し、Release Checklist にリンクを追記。
- **リリース後運用** — `docs/post_release_runbook.md` を参照し、週次の GPU/夜間テレメトリ確認やバックログ整理を実施。

> **CI helper** — ホスト型 GPU CI では `python -m scripts.ci.run_gpu_smoke` を呼び出すと、環境変数 (`GPU_SMOKE_ARTIFACT_ROOT`, `GPU_SMOKE_DEVICE`, `GPU_SMOKE_ALLOW_NO_GPU`, `GPU_SMOKE_EXTRA_ARGS`) から引数を組み立て、`selex-rbm-gpu-smoke` に委譲します。CI ランナーで artefact ルートを書き換える場合は `GPU_SMOKE_ARTIFACT_ROOT=$CI_ARTIFACT_DIR/gpu_smoke` と設定してください。

### 3.2 Legacy → Modular 移行チェックリスト

1. **設定ファイルを整理する** — legacy `config/*.toml` から移行する場合は `config/reference/` のテンプレートをコピーし、コメントに従って値を移植します。全パラメータのデフォルトは `config/templates/default_config.toml` で確認できます。テスト専用の最小構成は `config/tests/` に集約されているため、本番設定と混在しません。
2. **CLI 呼び出しを更新する** — 旧 `python scripts/legacy/<cmd>.py` 呼び出しは `python -m selex_rbm.cli.<cmd>`（または `selex-rbm-<cmd>` ラッパー）に置き換えます。GPU / デバイス指定は `--device cuda:0`、設定上書きは `--override main.lr_main=...` のように CLI フラグで対応します。
3. **モジュール import を差し替える** — `import selex_rbm_core` を廃止し、`selex_rbm.training`, `selex_rbm.analysis`, `selex_rbm.qubo`, `selex_rbm.preprocess` など必要なサブモジュールを直接参照します。レガシー互換 API (`selex_rbm.legacy.*`, `scripts/legacy/*`) は v0.3.0 タグで削除される予定です。
4. **互換性の確認** — 既存の自動化は `tests/run_smoke_suite.py` や `config/reference/rapt3_main_1000_fast.toml` 等を使ってリグレッションテストを実行し、`legacy_qubo_diff_summary.json` などの差分を確認してください。差異がある場合は `docs/development_plan.md` の Progress Log へ記録します。
5. **ドキュメント更新** — 新しい運用手順を README / Runbook / Notebook に反映し、必要であれば `docs/release_notes_draft.md` のチェックリスト項目を更新します。

### 3.3 パッケージング & 配布ワークフロー (v0.3.0 以降)

1. **バージョン番号を更新** — `pyproject.toml` の `version` を次リリース値へ変更し、CHANGELOG/リリースノートを同期します。コミット前に `git status` で差分を確認してください。
2. **ビルド成果物をクリーンアップ** — ルートで `rm -rf dist/ build/ *.egg-info` を実行し、前回の生成物を除去します。
3. **パッケージを生成** — `python -m build` を実行し、`dist/*.whl` と `dist/*.tar.gz` を作成します。
4. **チェックサムを取得** — `sha256sum dist/*` を記録し、リリースノートに貼り付けます（後で検証可能にするため）。
5. **クリーン環境でインストール検証** — 新しい仮想環境を作成し、`pip install dist/<package>-<version>-py3-none-any.whl` でインストール。続けて `pytest -q` や `python tests/run_smoke_suite.py` を実行し、インストール済みパッケージから正常に動作することを確認します。検証コマンドと seed/環境情報を `docs/release_notes_draft.md` に追記します。
6. **成果物を保存** — `dist/`、チェックサムログ、インストール検証ログを `artifacts/release/<version>/` などにコピーし、共有リポジトリ（またはリリースストレージ）にアップロードします。
7. **タグ付け前の最終チェック** — 上記で得たコマンドと結果を Release Checklist に反映し、ステークホルダー承認後に `git tag v<version>` → `git push --tags` を実施します。

> **Tip:** 既存の仮想環境が汚染されているとチェックに失敗するため、`python -m venv .venv-release` など専用環境で実施するとトラブルを避けられます。wheel のインストール確認時には `pip list --format=freeze | grep selex-rbm` でバージョンを確認し、ログに残してください。

## 4. コーディングスタイル & 自動チェック

- Python 3.11 / 型アノテーションを既定とします。公開関数・クラスはすべて型ヒントを付与してください。
- `ruff` / `black` / `isort` / `mypy` は既に導入済みです。コミット前に「lint → format (必要に応じて) → mypy → unit → smoke」の順でグリーンにしてください。
- 文字コードは原則 ASCII。数式や図表で必要な場合のみ Unicode を使用します。
- 外部依存を追加する際は `pyproject.toml` とドキュメント（README, developer guide 等）を同時に更新します。

## 5. 参考パス

- 旧リポジトリ (参照用): `/home/uno/Work/AIST-RNA-annealer/250605_SELEX_RBM`
- RAPT3 本番 runbook: `docs/rapt3_production_validation.md`
- パフォーマンスメモ: `docs/performance_notes.md`
- スモークデータ: `data/toy_data_10`

## 6. 連携フロー

- 作業の区切りごとに `docs/development_plan.md` の進捗欄を更新（日時は実際の日付で記載）。
- Lint → type → unit → smoke → 実データ検証（必要時）の順で確認し、すべてグリーンになってからコミット・プッシュ。
- ベクトル化や GPU サンプリングなど性能クリティカルな変更は `docs/performance_notes.md` に設計メモを残し、同じ条件でベンチマーク結果を記録する。

以上を守ることで、長期的なリファクタリングを安全かつ透明に進められます。

## 7. リリースドキュメント運用

- `docs/release_notes_draft.md` をソース・オブ・トゥルースとして扱い、機能追加や検証完了時に即座に更新する。
- Phase 3/5 のタスクを進める際は、開発計画（`docs/development_plan.md`）と本ドラフトの内容が矛盾しないよう両方を見直す。
- 進行中の検証は「Validation Evidence」節へ日付付きで追記し、完了条件や未解決のフォローアップを明記する。
- リリース直前にはドラフトを CHANGELOG もしくは公開ノートへ昇格させ、完了後に legacy 削除手順を更新する。

## 8. legacy 互換レイヤー廃止タイムライン (更新: 2025-09-24)

| 日付 | マイルストーン | チェック項目 |
|------|-----------------|--------------|
| 2025-09-24 | 0.3 デプリケーション計画の告知 | README / development_plan / developer guide を同期し、チーム全体に共有。 |
| 2025-09-24 | RAPT3 main 1000 epoch ベンチマーク | ✅ 2025-09-24: wall=130 s、metrics epochs 1–999 ≈0.0896 s/epoch。legacy ≈0.09 s/epoch と一致。 |
| 2025-09-24 | RAPT3 heavy + eval リグレッション | ✅ heavy run wall=193 s (steady ≈0.33 s/epoch; heavy eval ≈129 s)・Eval wall=55 s、AIS multi-β 1.119±0.197 vs single 1.218±0.239。差分ログ済み。 |
| 2025-09-24 | RAPT3 QUBO リグレッション | ✅ シミュレータ (num_solves=200, wall=43 s) ではトップ1000重複 0 件・median objective 差 −44.5・nearest dist1 median 15。ns1000 / 少サンプル run でも傾向は不変だが、SQBM (num_solves=10, timeout=10000 ms, top_k=1000) で 34/1000 の重複と median objective 差 +0.72 を確認。JSON: `.../ep999_k3000_wc2.5_mh0_to10000_ns200_simulated/legacy_qubo_diff_summary.json`, `.../ep199999_k1000_wc2.5_mh0_to10000_ns10_sqbm/legacy_qubo_diff_summary.json` ほか。 |
| 2025-09-30 | RAPT3 QUBO リグレッション | SQBM+/DA の出力 JSON を legacy 結果と diff、`docs/rapt3_production_validation.md` へ記録。 |
| 2025-10-03 | v0.3.0 リリース候補締切 | 追加変更を凍結し、CHANGELOG / バージョン番号 / リリース手順をレビュー。 |
| 2025-10-05 | v0.3.0 タグ & legacy 削除 | `selex_rbm.legacy` と `scripts/legacy/` を削除、リリースノート公開、タグ押下。 |

## 9. GPU メモリ運用メモ (更新: 2025-09-25)

- `main.recycle_gpu_sampling_caches` は 2025-09-24 時点で導入されたオプションです。デフォルトは `false` で legacy 実装と同じ VRAM 消費を維持します。
- GPU メモリが逼迫するジョブでは、以下のように TOML で明示的に `true` を指定し、Pre-train から Main へ移る際に `train_onehot` や `test_onehot` キャッシュを破棄することで 80〜100 MiB 程度のピーク削減が見込めます。

```toml
[main]
recycle_gpu_sampling_caches = true
```

- 有効化した場合は `docs/performance_notes.md` に記載された手順で VRAM/スループットを確認し、実測値を `docs/development_plan.md` の Progress Log へ追記してください。`selex-rbm-gpu-smoke --device cuda:0`（console script。代替: `python -m scripts.run_gpu_ci_smoke ...`）を併用すると VRAM / wall-time を自動収集し、`artifacts/gpu_smoke/<timestamp>/` に JSON で残せます。リリースノート草案（Validation Evidence）も忘れずに更新します。
- 2025-09-25 時点で `main.recycle_buffer_shards` を追加しました。デフォルトは `false` で、`true` にすると `recycle_gpu_sampling_caches` をオンにした際にサブセット Tensor の再アロケーションを避け、再利用用の Buffer Shard を保持します（VRAM 使用量は維持されたまま断片化を抑制）。

```toml
[main]
recycle_gpu_sampling_caches = true
recycle_buffer_shards = true
```

- `recycle_buffer_shards` を有効化するとキャッシュ破棄後も Buffer Shard が確保されるため、シナリオによっては VRAM の即時解放が行われません。Peak VRAM を下げたい場合は本フラグを `false` のままにして従来どおり `torch.cuda.empty_cache()` に委ねるか、ベンチでピークを測り直してください。
- Buffer Shard あり / なし、GPU サンプリング有効 / 無効の4パターンを回す単体テスト（`tests/test_sampling_resources.py`）を維持し、回帰前には GPU ノードでの統合テスト（`python -m selex_rbm.cli.train --config ... recycle_buffer_shards=true`）を実施すること。
- QUBO シミュレータ (`selex_rbm.cli.qubo`, `solver.mode = "simulated"`) は `simulation_device = "auto"` を既定とし、CUDA が利用可能かつ初期化できる場合は `cuda:0` を自動選択します。GPU が不可用・初期化失敗の場合は CPU へ即座にフォールバックします。常に CPU を使いたい環境では TOML や CLI で `simulation_device = "cpu"` を指定してください。Resolved config / summary へ最終的なデバイスが記録されます。
- QUBO ソリューションの近傍マッチングは RapidFuzz `cdist` をチャンク化して実行します。チャンクサイズは `SELEX_RBM_QUBO_CDIST_CHUNK`（既定 2048）で調整可能ですが、過度に大きくすると再びメモリ使用量が跳ね上がるので注意。

## 4. データ共有ユーティリティ (`selex_rbm.data.shared`)

Objective B の一環として、データ分割・Top-N 抽出・メタデータ整合性チェックを `selex_rbm.data.shared` に集約しました。トレーニング／評価コードからは `from selex_rbm.data import load_or_prepare_split` のように再エクスポート経由で利用できます。

- **分割再現 (`load_or_prepare_split`)** — 既存の `split_info.json` を読み込み、存在しない場合は `prepare_train_test_split` と同じ処理で生成します。戻り値には `train_indices` / `test_indices`、`SplitMetadata`、警告を含む `ValidationReport` が含まれます。`report.passed` をアサートして差分検知を行い、警告が出た場合は `report.warnings` をログへ昇格させてください。
- **メタデータ検証 (`validate_split_metadata`)** — データセットのソース CSV 名称やシーケンス数がメタデータと一致するか確認します。RAPT3 など長期運用データセットではファイル改名が即座に検知できるよう、サービス層でこの結果を INFO/WARN ログとして出力します。
- **Top-N ランキング (`top_n_sequences`)** — トレーニング報告 (`print_top_n_patterns*`) と評価エンジンの両方がこの関数を経由します。安定ソート（read count 降順 + 元の出現順）で順位付けされ、`TopNEntry` には `dataset_index` と `read_count` が保持されます。新しい可視化を追加する際はこの構造体をそのまま受け渡すとフォーマット差異が生まれません。
- **カウントテンソル (`counts_tensor`)** / **重みベクトル (`sequence_weight_vector`)** — GPU キャッシュ挙動を維持したまま、評価・報告両方で共通化しました。`CountsTensorError` / `SharedSplitError` をキャッチしてログへ流せるようにすることで、下層の RuntimeError を利用者へ直接漏らさないようになっています。

> **テストガイドライン**
> - 新規ロジックを追加する際は `tests/data/test_shared_*` 系のキャラクタリゼーションテストを更新し、既存の回帰を破壊しないことを必ず確認してください。
> - サービス層の利用箇所（例: `DatasetService.build`）へ変更を加えた場合は `tests/training_services/test_dataset_service.py` を併せて変更し、shared API を通ることを明示的に検証します。
