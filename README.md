# SELEX RBM プロジェクト

HT-SELEX 由来の配列データを対象に、マルチβ RBM モデルの学習・解析・QUBO 設計を一貫して実行できるよう、レガシー実装を近代化したリポジトリです。GPU 上での高速学習、再現性を担保したワークフロー、ならびにレガシーパイプラインとの後方互換性を重視しています。

## 主要ドキュメント

| ドキュメント | 概要 |
| --- | --- |
| [`docs/README.md`](docs/README.md) | パッケージ構成・コマンドラインインターフェース・データフローの詳細解説 |
| [`docs/development_plan.md`](docs/development_plan.md) | 現行フェーズの計画と進捗ログ（旧 refactoring_plan を統合） |
| [`docs/developer_guide.md`](docs/developer_guide.md) | コーディング規約・テストポリシー・コントリビューション手順 |
| [`docs/performance_notes.md`](docs/performance_notes.md) | 主要な高速化テクニック（ベクトル化カーネル、heavy logging の扱いなど）の注意書き |
| [`docs/rapt3_production_validation.md`](docs/rapt3_production_validation.md) | RAPT3 本番相当ジョブの再現手順と性能検証結果 |

## セットアップ

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

- CUDA 対応 GPU を使用する場合は、PyTorch の公式手順に従って CUDA 対応版をインストールしてください。
- データセットは `data/` 以下に配置します。RAPT3 などの前処理済みカウントは `data/<DATASET>/processed/counts` フォルダを前提としています。

## クイックスタート

### FASTQ から `processed/counts` への前処理

1. **FASTQ → CSV**: ランダム領域を含む FASTQ 群を CSV に変換します。`PREFIX`/`SUFFIX` には定常領域を指定してください。

   ```bash
   python -m selex_rbm.cli.preprocess fastq-to-csv \
     data/RAPT3/raw_fastq \
     <PREFIX_SEQUENCE> \
     <SUFFIX_SEQUENCE> \
     --output-dir data/RAPT3/raw_csv
   ```

   - 出力 CSV は `<round>R_counts.csv` 形式で保存されます。
   - `prefix` / `suffix` を持たない場合は空文字列 `""` を渡してください。`<PREFIX_SEQUENCE>` / `<SUFFIX_SEQUENCE>` は実験系で使用した定常領域に置き換えてください（DNA の T は自動で U に変換されます）。

2. **読み取り回数の整形**: 学習で使用する対数スケールのカウント表を作成します。

   ```bash
   python -m selex_rbm.cli.preprocess log-transform \
     data/RAPT3/raw_csv \
     data/RAPT3/processed/counts
   ```

   - ここで得られる `processed/counts/*.csv` が学習・解析の入力です。
   - `metadata/` 配下に train/test split を保持したい場合は、学習を 1 度実行すると `split_info.json` が自動生成されます。

詳細な前処理パイプライン（フィルタリング、HT-SELEX 抽出器の設定など）は `docs/README.md` を参照してください。

### 学習

```bash
# toy データでのスモーク学習
python -m selex_rbm.cli.train --config config/tests/toy_smoke.toml --no-config-copy

# RAPT3 本番相当設定（1000 epoch / heavy logging 無効）
python -m selex_rbm.cli.train --config config/reference/rapt3_main_1000_fast.toml --device cuda:0
```

- `config/reference/` には本番・検証用のテンプレートを集約し、各オプションのコメントを記載しています。
- `config/tests/` には `toy_*` などテスト専用の最小構成を配置しています。
- `config/templates/` には全オプションを網羅した `default_config.toml` を用意しています。新規ジョブはここからコピーすると迷いません。

- heavy logging を伴う解析を行う場合は `config/reference/rapt3_main_200_heavy.toml` などを参照してください。`performance_notes.md` に診断出力のコスト目安をまとめています。
- 本番用の完全ジョブは `config/reference/rapt3_prod.toml` をベースにします。E 事前学習のチェックポイントを `load_E_from` で指定してください。

### 解析・評価・QUBO

各ワークフローは CLI として提供されます。代表例:

```bash
# 評価パイプライン
python -m selex_rbm.cli.eval --config config/reference/eval_toy.toml

# サンプル生成
python -m selex_rbm.cli.sample --config config/tests/toy_smoke.toml

# QUBO 解析
python -m selex_rbm.cli.qubo --config config/reference/qubo_toy.toml
```

詳細は `docs/README.md` の CLI セクションを参照してください。

## テストと検証

開発・コミット前の最低限のチェック:

```bash
ruff check .
python -m black --check --fast .
mypy
python -m unittest discover tests
python tests/run_smoke_suite.py
```

- `tests/run_smoke_suite.py` は toy データ上で学習・解析・QUBO を一通り実行します。
- RAPT3 などの実データ性能検証は `docs/rapt3_production_validation.md` を参照してください。

## パフォーマンスに関する注意

- RBM の pseudo-likelihood 計算は必ず `selex_rbm.models.compute_pseudo_likelihood_incr` のベクトル化実装を利用してください。ループベースに戻すと 2〜3 桁の性能劣化が発生します（詳細は `docs/performance_notes.md`）。
- heavy logging（free-energy ヒストグラムや分布比較テキスト）は `main.enable_heavy_logging` で制御します。長時間ジョブでは節目だけ有効にする運用を推奨します。
- `pretrain.top_k` はシーケンス種類数の上限に合わせて調整してください。VRAM 12 GiB 未満の GPU では `top_k=10000` 程度に抑え、pseudo-likelihood 診断が必要な場合は chunk 化 fallback（`compute_pseudo_likelihood_incr` をサイトチャンク 2048 で実行）を利用すると peak allocation を ~50 MiB まで抑えられます。その代わりスループットが ~4x 低下するため、pre-train／本トレーニングとも軽量評価区間だけでの使用を推奨します。運用例は `docs/performance_notes.md` を参照してください。

## 開発フロー

1. 作業開始時に [`docs/development_plan.md`](docs/development_plan.md) を確認し、担当フェーズを把握する。
2. 変更を加えるたびに lint / type-check / unit-test / smoke を実行する。
3. 実データを用いた検証が必要な場合は `config/reference/rapt3_*` 系設定を利用し、結果を `docs/development_plan.md` の進捗ログに追記する。
4. 変更内容を `git diff` で確認し、意味のある単位で `git commit` → `git push`。

## ライセンス / 貢献

- ライセンス: [Creative Commons Attribution-NonCommercial 4.0 International](LICENSE)。研究利用や非営利での改変・再配布は可能ですが、商用利用は禁止されています。
- 同梱ライブラリのライセンスは [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) を参照してください。
- Issue や Pull Request は歓迎します。再現手順や使用した設定ファイルを添えて報告いただけると助かります。
