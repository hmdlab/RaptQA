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
  - RNAclust: `$HOME/local/rnaclust/bin/RNAclust.pl`
  - ViennaRNA: `$HOME/local/viennarna/bin/`

## 事前準備
```bash
cd /home/uno/Work/AIST-RNA-annealer/RaptQA-dev
python -m venv .venv
tail -n +2 .venv/bin/activate > /tmp/activate_tmp && source /tmp/activate_tmp  # 仮想環境を起動（既存なら source .venv/bin/activate）
pip install -e .
pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.4.0

export CUDA_VISIBLE_DEVICES=0  # GPU0 を固定して MultiTemperatureRBM を実行

export PATH=$HOME/local/capr/bin:$HOME/local/locarna/bin:$HOME/local/rnaclust/bin:$HOME/local/viennarna/bin:$PATH
export PERL5LIB=$HOME/local/locarna/share/locarna/perl5:${PERL5LIB:-}
export LD_LIBRARY_PATH=$HOME/local/locarna/lib:$HOME/local/viennarna/lib:${LD_LIBRARY_PATH:-}

nvidia-smi -L
capr --help
RNAfold --version
locarna --version
RNAclust.pl --help || true

# RNAclust / MLocARNA を別マシン・別AIに委託した場合は、その成果物を受け取った後でマニフェストを作成する
python scripts/preprocess/generate_msa_manifest.py \
  artifacts/rapt3_cluster_work/rnaclust_out \
  --output artifacts/struct_cache/rapt3/temperature_dependent/cluster_manifest.json \
  --sequence-length 40
```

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
```
- 実行時間: 4〜6 時間想定（GPU + 外部ツール多数呼び出し）
- ログを `artifacts/struct_cache/rapt3/temperature_dependent/train_struct_on.log` などへ保存すること
- 途中失敗時は stdout/stderr と `artifacts/struct_cache/rapt3/temperature_dependent/` の内容を保持

## 成果物の確認と保存
1. `Result_*` ディレクトリ（例: `Result_rapt3_main_200_temperature_dependent/`）を特定
2. `Result_*/reports/summary.json` の `struct_features` セクションを確認し、enabled blocks / visible_dim / cache manifest / tool_versions を記録
3. `Result_*/struct_features/struct_features.json` を保存（クラスタ情報、MSA メタデータなど）
4. キャッシュ `artifacts/struct_cache/rapt3/temperature_dependent/` にある `manifest.json`、`features.pt`、`tool_versions.json` を保存
5. 可能であれば `/usr/bin/time -v` 等で実行時間・メモリを計測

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
