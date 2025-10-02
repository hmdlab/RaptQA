# SELEX RBM Toolkit

SELEX RBM は HT-SELEX 由来の配列データに対して、多温度 (multi-β) RBM の学習・解析・QUBO 設計を一貫して実行するための Python パッケージです。レガシー実装で得られていた性能と互換性を保ちつつ、モジュール化された CLI とドキュメントでオンボーディングを容易にしました。

## 0. すぐに把握したいこと

### 0.1 システム要件
- Python 3.11 以上（`pyproject.toml` のサポートバージョン）。`python --version` で確認し、必要に応じて [pyenv](https://github.com/pyenv/pyenv) 等で切り替えてください。
- `pip` / `venv` / `git` が利用できること。`python -m ensurepip --upgrade`、`python -m pip install --upgrade pip` を先に実行するとスムーズです。
- GPU を使う場合は CUDA 12 対応 GPU と対応ドライバ。CPU のみでも toy データと主要テストは実行できます。

### 0.2 5 分クイックスタート（toy_data_10 を使うミニ検証）
1. リポジトリを取得: `git clone https://github.com/hmdlab/RaptQA.git && cd RaptQA`
2. 仮想環境を作成: `python -m venv .venv && source .venv/bin/activate`
3. 依存をインストール:
   - 共通: `python -m pip install --upgrade pip setuptools wheel`
   - プロジェクト本体 + テスト: `python -m pip install -e .[ci]`
   - PyTorch は環境に合わせて **いずれか一方** を選択
     - GPU あり: `python -m pip install --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple torch==2.4.0`
     - CPU のみ: `python -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch==2.4.0`
4. 最小ユニットテストで動作確認: `PYTHONPATH=. pytest tests/test_diversity.py -q`
5. ワークフロー一括スモーク: `PYTHONPATH=. python tests/run_smoke_suite.py`
   - `data/toy_data_10/processed/counts/Result_*` に学習済み成果物が生成され、`*_summary.json` や `checkpoint_epoch_*.pth` があれば成功です。
   - 既存の `Result_*` がある場合は最新タイムスタンプのものを上書きせず再利用します。

### 0.3 ワークフロー概要
- **対応ワークフロー**: 前処理 → 学習 (pretrain + main) → 評価 → サンプリング → QUBO 設計 → 解析/可視化。
- **主要 CLI**: `python -m selex_rbm.cli.{preprocess,train,eval,sample,qubo}`。すべて TOML ベースの設定で管理します。
- **推奨ハードウェア**: CUDA 12 対応 GPU (VRAM 24 GiB 推奨)。toy データは CPU でも実行可能です。
- **成果物**: `Result_*` ディレクトリにチェックポイント・ログ・図表を、`artifacts/` にテスト/リリース証跡を保存します。

## 1. セットアップ
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .[ci]
# PyTorch は環境に合わせてどちらか一方を選択
# GPU を使う場合はこちら
python -m pip install --index-url https://download.pytorch.org/whl/cu124 \
  --extra-index-url https://pypi.org/simple torch==2.4.0
# CPU のみの場合はこちら
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple torch==2.4.0
```

| ディレクトリ | 用途 |
| --- | --- |
| `config/reference/` | 本番・検証向けテンプレート (RAPT3, CDga7, eval, QUBO) |
| `config/tests/` | toy スモークや単体テスト用の最小設定 |
| `config/templates/` | すべてのオプションにコメントが入った `default_config.toml` |
| `data/` | 入力データ (`toy_data_10` など)。独自データはここへ配置 |

詳細なオプションは `config/README.md` を参照してください。

## 2. 10 分で試す toy_data_10 ワークフロー
1. **環境を有効化**: `source .venv/bin/activate`
2. **学習 & 評価 & QUBO を包括的に実行**:
   ```bash
   python tests/run_smoke_suite.py
   ```
   - `Result_*` ディレクトリに学習ログ、評価レポート、QUBO 出力が生成されます。
   - スモーク完了後、`docs/development_plan.md` の進捗記録例を参考に結果を共有してください。
3. **個別 CLI を試す**:
   ```bash
   python -m selex_rbm.cli.train --config config/tests/toy_smoke.toml --no-config-copy
   python -m selex_rbm.cli.eval --config config/reference/eval_toy.toml
   python -m selex_rbm.cli.qubo --config config/reference/qubo_toy.toml
   ```

## 3. 本番ワークフローの手順 (RAPT3 例)
### 3.1 前処理
```bash
python -m selex_rbm.cli.preprocess fastq-to-csv \
  data/RAPT3/raw_fastq \
  <PREFIX_SEQUENCE> \
  <SUFFIX_SEQUENCE> \
  --output-dir data/RAPT3/raw_csv

python -m selex_rbm.cli.preprocess log-transform \
  data/RAPT3/raw_csv \
  data/RAPT3/processed/counts
```
補足:
- FASTQ 読み込み時に塩基は自動的に RNA アルファベットへ正規化されます (`T`→`U`)。
- プレフィックス/サフィックスは大文字小文字を区別せず、`.fastq` / `.fastq.gz` / `.fq` / `.fq.gz` を透過的に処理します。
  - 生成される CSV 名は拡張子を `.csv` に置き換えたものです (例: `sample.fastq.gz` → `sample.csv`)。
  - toy データ (`data/toy_data_10`) は既に CSV 化・分割済みのため、クイックスタートでは本ステップを実行する必要はありません。

生成物: `data/RAPT3/processed/counts/*.csv` と必要に応じて `metadata/split_info.json`。

### 3.2 学習
```bash
python -m selex_rbm.cli.train \
  --config config/reference/rapt3_main_1000_fast.toml \
  --device cuda:0
  --trainer-services
```
- Pretrain + Main を通した学習。`Result_lrMain.../` 配下に checkpoints・ログが保存されます。
- `config/reference/rapt3_main_200_heavy.toml` を使うと heavy logging を有効化できます。
- GPU メモリの上限が厳しい場合は `main.recycle_gpu_sampling_caches=false` や `pretrain.top_k` を調整してください (`docs/performance_notes.md` 参照)。
- `--trainer-services` フラグを指定すると、モジュール化されたサービスパイプライン（Dataset/Sampler/Main loop）が有効になります。CI/運用でレガシールートを使用する場合は `--no-trainer-services` を指定してください。どちらのルートでもテレメトリとアーティファクト構造は同一です。

#### 3.2.1 トレーナーサービスのテレメトリ
- サービスパイプラインでは `telemetry/` 以下に JSON/JSONL 形式のサマリが出力されます。VRAM ガード判定やサンプラー構成は `summary.json` に記録され、ダッシュボードと突き合わせる際に参照します。
- Nightly CPU リグレッションの成果物は `artifacts/nightly/YYYYMMDD/` に保存されます。14 日以上経過したディレクトリは `python scripts/ci/nightly_retention.py --retention-days 14 --apply` で削除できます。

### 3.3 評価・解析
```bash
python -m selex_rbm.cli.eval \
  --config config/reference/eval_rapt3.toml

python -m selex_rbm.cli.sample \
  --config config/reference/rapt3_sampling.toml

python -m selex_rbm.cli.qubo \
  --config config/reference/qubo_rapt3.toml
```
- 評価 CLI はテストセットの再現性、AIS による対数尤度推定、モチーフ解析をまとめて実行します。
- サンプリング CLI は RBM からの配列生成を行い、`samples/` ディレクトリに FASTA/CSV を出力します。
- QUBO CLI は SQBM/デジタルアニーラ用の問題を生成し、`qubo/` にバイナリとメタデータを保存します。

### 3.4 追加タスク
- `scripts/probe_memory.py --config ...` で VRAM プローブを取得し、`docs/memory_probes/` へ保存。
- 解析ノートブックや図表は `docs/rapt3_production_validation.md` の手順に従って更新してください。
- QUBO 由来配列の多様性可視化は `python scripts/visualize_sequence_diversity.py --config <CONFIG>` を使用します。欠損セルや空文字のシーケンスは自動的にスキップされ、距離統計に影響しません。

## 4. 成果物とディレクトリ構造
| 出力 | 保存先 | 備考 |
| --- | --- | --- |
| 学習チェックポイント | `Result_*` | `config/` と `summary.json` を含む自己完結型ディレクトリ |
| 評価レポート | `Result_*/reports/*.json` | AIS 指標、ROC、隠れユニット統計を格納 |
| サンプル / QUBO | `Result_*/samples/`, `Result_*/qubo/` | QUBO はアニーラ投入用 JSON/CSV を同梱 |
| テスト・リリース証跡 | `artifacts/` | `release/0.3.0/`, `gpu_smoke/`, `nightly/` など |

## 5. 品質管理と CI
```bash
ruff check .
python -m black --check --fast .
mypy
PYTHONPATH=. pytest -q
PYTHONPATH=. python tests/run_smoke_suite.py
```
- GPU 環境では `python -m scripts.ci.run_gpu_smoke` を実行し、VRAM ≤2 GiB / wall ≤300 s を確認します。
- 週次 GPU スモークは GitHub Actions (`.github/workflows/gpu-smoke.yml`) で自動化されています。
 - 週次の進捗共有では、テレメトリ結果と主要なパリティ指標（loss/recon/performance）をまとめたステータスをチームへ送付してください。Nightly artefact の保持状況は上記スクリプトのドライラン（`--json`）で確認できます。保持判定は「日単位（00:00 切り上げ）」で行われ、`YYYYMMDD` または `YYYYMMDD_<suffix>` 形式のディレクトリ名のみが対象です。閾値日そのもの（例: `20250925_*`）は削除対象に含まれません。

## 6. ドキュメントマップ
| ドキュメント | 内容 |
| --- | --- |
| [`docs/README.md`](docs/README.md) | アーキテクチャ、数学的背景、各モジュールの詳細 |
| [`docs/developer_guide.md`](docs/developer_guide.md) | コーディング規約、テストカレンダー、運用フロー |
| [`docs/performance_notes.md`](docs/performance_notes.md) | GPU メモリ/スループット計測、最適化メモ |
| [`docs/rapt3_production_validation.md`](docs/rapt3_production_validation.md) | 実データ (RAPT3) 向けの完全な再現手順 |
| [`docs/release_notes_draft.md`](docs/release_notes_draft.md) | v0.3.0 リリース要約と未完タスク |
| [`docs/release_signoff.md`](docs/release_signoff.md) | ステークホルダー承認テンプレート |
| [`docs/release_tagging.md`](docs/release_tagging.md) | タグ付け・配布の手順 |
| [`docs/post_release_runbook.md`](docs/post_release_runbook.md) | リリース直後〜次フェーズ開始までの運用チェックリスト |

## 7. ライセンスとコントリビューション
- ライセンス: [CC BY-NC 4.0](LICENSE)。研究・非営利用途での利用と改変を許可し、商用利用は禁止です。
- 依存ライブラリのライセンスは [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) を参照してください。
- Issue や Pull Request は歓迎します。再現手順・使用した設定ファイル・検証結果 (`artifacts/` へのパス) を添えてください。

---
より深い理論的背景や実験デザイン上の注意点は [`docs/README.md`](docs/README.md) の「背景と設計思想」セクションを参照してください。
