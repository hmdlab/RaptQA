# TemperatureDependentRBM 実行依頼プロンプト（RAPT3, 構造特徴 ON）

## 目的
RAPT3 データセットで構造特徴（クラスタ ID + MSA + per-base + sequence attributes）を全て有効にした状態で TemperatureDependentRBM（MultiTemperatureRBM）を学習し、成果物とログを取得する。

## 実行環境の想定
- 本リポジトリ: `/home/uno/Work/AIST-RNA-annealer/RaptQA-dev`
- Python 3.11 + 仮想環境利用可
- GPU: NVIDIA Tesla V100-SXM2-32GB x2 (CUDA 対応)。学習は `cuda:0` を利用する想定で VRAM 32 GiB を確保
- RAPT3 データ: `/home/uno/Work/AIST-RNA-annealer/RaptQA-dev/data/RAPT3/processed/counts/` 等が揃っている
- 外部ツール配置（既定パス）:
  - CapR: `$HOME/local/capr/bin/capr`
  - LocARNA: `$HOME/local/locarna/bin/`
  - ViennaRNA: `$HOME/local/viennarna/bin/`

## 事前準備
```bash
cd /home/uno/Work/AIST-RNA-annealer/RaptQA-dev
python -m venv .venv
tail -n +2 .venv/bin/activate > /tmp/activate_tmp && source /tmp/activate_tmp  # 仮想環境を起動（既存なら source .venv/bin/activate）
pip install -e .
pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.4.0

export CUDA_VISIBLE_DEVICES=0  # GPU0 を固定して MultiTemperatureRBM を実行

export APTAMER_RUNNER_MODE=docker
export APTAMER_RUNNER_IMAGE=ghcr.io/ui-icts/thiel-aptamer:latest
export PATH=$HOME/local/capr/bin:$HOME/local/locarna/bin:$HOME/local/rnaclust/bin:$HOME/local/viennarna/bin:$PATH
export PERL5LIB=$HOME/local/locarna/share/locarna/perl5:${PERL5LIB:-}
export LD_LIBRARY_PATH=$HOME/local/locarna/lib:$HOME/local/viennarna/lib:${LD_LIBRARY_PATH:-}
export LOCARNA_DATA_PATH=$HOME/local/locarna/share/locarna/data:${LOCARNA_DATA_PATH:-}

scripts/setup/verify_struct_tools.sh

nvidia-smi -L
docker image inspect "$APTAMER_RUNNER_IMAGE" >/dev/null 2>&1 || docker pull "$APTAMER_RUNNER_IMAGE"
python tools/aptamer_pkg/aptamer/predict_structures.py --help
capr --help
RNAfold --version
locarna --version
# (任意) RNAclust.pl --help || true

# MAFFT でクラスタ別 MSA を再生成する場合（約 75 秒, 32 スレッド）
python -m scripts.preprocess.build_msa_from_dataset \
  --data-dir data/RAPT3/processed/counts \
  --output-root artifacts/struct_cache/rapt3/mafft_ginsi_full \
  --clusters 200 --max-per-cluster 200 \
  --threads 32 \
  --mafft "$(command -v mafft)" \
  --mafft-mode=--globalpair

# 生成したアラインメントから manifest/メタデータを作成
python -m scripts.preprocess.generate_msa_manifest \
  artifacts/struct_cache/rapt3/mafft_ginsi_full \
  --dataset-dir data/RAPT3/processed/counts \
  --output artifacts/struct_cache/rapt3/mafft_ginsi_full_manifest.json \
  --metadata-csv artifacts/struct_cache/rapt3/mafft_ginsi_full_metadata.csv
```

## 外部ツールの再構築（必要時）
- 詳細なインストール手順と検証コマンドは `docs/structural_toolchain_installation.md` を参照してください。
1. LocARNA/MLocARNA: 公式マニュアル（例: `locarna --help`, [https://www.tbi.univie.ac.at/software/locarna/]) に従い、`./configure && make && make install` を実行。`bin/` と `share/locarna/perl5` を `$HOME/local/locarna/` に配置し、`LOCARNA_DATA_PATH` を `share/locarna/data` に設定する。
2. （任意）RNAclust: Bioconda recipe ドキュメント（例: [https://bioconda.github.io/recipes/rnaclust/README.html]）に沿って Perl 依存を整え、`RNAclust.pl --malig` がクラスタ出力を生成できることを確認。`locarna_p` を含む LocARNA bin ディレクトリを PATH に追加する。
3. ViennaRNA: 公式マニュアル（例: [https://www.tbi.univie.ac.at/RNA/] 内の Installation ガイド）に従って `RNAfold`, `RNAalifold` をインストールし、`$HOME/local/viennarna/bin` を PATH に加える。
4. CapR: 公式 README（例: [https://github.com/fukunagatsu/CAP-RESERVER]）に基づきビルド。`capr --help` で動作確認を行う。
5. 失敗ログは `artifacts/struct_cache/tool_checks/<date>/` に保存し、再発防止策を `docs/development_plan.md` に追記する。

## 構造特徴キャッシュ生成 + TemperatureDependentRBM 学習
```bash
python -m selex_rbm.cli.train \
  --config config/reference/rapt3_main_200.toml \
  --struct-features sequence,per-base,msa \
  --struct-cache-root artifacts/struct_cache/rapt3/temperature_dependent/cache \
  --struct-parallel-backend thread \
  --struct-parallel-workers 8 \
  --struct-msa-consensus \
  --device cuda:0 \
  --no-config-copy

# 設定ファイル `config/reference/rapt3_temperature_dependent.toml` の
# `[runtime.struct_features.msa_tools].manifest` は
# `artifacts/struct_cache/rapt3/mafft_ginsi_full_manifest.json` を参照するよう更新済み。
```
- 実行時間: 4〜6 時間想定（GPU + 外部ツール多数呼び出し）
- ログを `artifacts/struct_cache/rapt3/temperature_dependent/train_struct_on.log` などへ保存すること
- 途中失敗時は stdout/stderr と `artifacts/struct_cache/rapt3/temperature_dependent/` の内容を保持

## 成果物の確認と保存
1. `Result_*` ディレクトリ（例: `Result_rapt3_main_200_temperature_dependent/`）を特定
2. `Result_*/reports/summary.json` の `struct_features` セクションを確認し、enabled blocks / visible_dim / cache manifest / tool_versions を記録し、`msa_tokens` が 0 でないことを記録
3. `Result_*/struct_features/struct_features.json` を保存（クラスタ情報、MSA メタデータなど）
4. `Result_*/struct_features/struct_features.json` でギャップチャネル（`-` トークン列）が非ゼロであることを確認し、`summary.json` の `struct_features` セクションに追加予定の gap 統計と整合させる。ギャップ列が生成されない場合は MSA パイプラインの失敗として扱う。
5. キャッシュ `artifacts/struct_cache/rapt3/temperature_dependent/` にある `manifest.json`、`features.pt`、`tool_versions.json` を保存
6. 可能であれば `/usr/bin/time -v` 等で実行時間・メモリを計測

## 追加検証（任意）
```bash
python -m selex_rbm.cli.eval \
  --config config/reference/eval_rapt3.toml \
  --struct-features sequence,per-base,msa \
  --struct-cache-root artifacts/struct_cache/rapt3/temperature_dependent/cache \
  --device cuda:0 \
  --no-config-copy
```
必要に応じて `cli.sample` や `cli.qubo` も同様に実施し、struct_feature_summary の伝搬を確認する。

## レポート項目
- 使用コマンドと環境変数（PATH, PERL5LIB, LD_LIBRARY_PATH 等）
- 実行時間・GPU/CPU 使用状況
- 生成された `Result_*` のパス、および `summary.json` の抜粋
- キャッシュディレクトリ内容（manifest, tool_versions 等）
- 途中で発生した問題やフォローアップすべき点

備考: 実行前に `git status` で不要な変更がないことを確認し、実行後は成果物を必ず退避させること。
- ギャップトークンは可視層で専用チャネルとして保持される設計。`struct_features/struct_features.json` に `-` カラムが無い場合や `msa_tokens` が 0 の場合はキャッシュ生成の失敗として扱い、再実行またはツールチェーン調査を行う。
- `cli.sample` / `cli.qubo` では内部テンソルにギャップチャネルを保持しつつ、最終的なテキスト出力では `-` を除外する。ギャップを明示的に出力したい場合は後処理スクリプトで補完するか、`selex_rbm.utils.strip_gap_characters` を利用して手元で整形する。
