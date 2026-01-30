# Structural Toolchain Installation Guide

This document records a reproducible installation workflow for the external
binaries required by the structural-feature pipeline. Follow these steps on a
fresh workstation before attempting the RAPT3 TemperatureDependentRBM run.

**2025-10-07 更新:** 構造クラスタリングと MSA 経路は
`sequence (mmseqs/complet+/FASTAptamerR/MAFFT-tree)` →
`structure (AptamerRunner, GraphClust2, RNAscClust)` →
`MSA (LocARNA / MAFFT --xinsi / LinearTurboFold)` を標準構成とします。
RaptRanker は任意ツールに降格済み。per-base 系（ViennaRNA, CapR）や追加
アラインメントツールは比較実験で必要になった際に導入してください。

---
## 0. Directory Layout & Environment
- Installers expect a writable prefix under `$HOME/local`. Create per-tool
  directories such as `$HOME/local/aptamer_runner`, `$HOME/local/mafft`,
  `$HOME/local/locarna`, `$HOME/local/linearturbofold`.
- Export these environment variables before building or running the tools:
  ```bash
  export PREFIX=$HOME/local
  export PATH=$PREFIX/mafft/bin:$PATH
  export PATH=$PREFIX/locarna/bin:$PATH  # LocARNA / MLocARNA
  export PATH=$PREFIX/linearturbofold/bin:$PATH  # LinearTurboFold (optional)
  export PERL5LIB=$PREFIX/locarna/share/locarna/perl5:${PERL5LIB:-}
  export LD_LIBRARY_PATH=$PREFIX/locarna/lib:${LD_LIBRARY_PATH:-}
  export LOCARNA_DATA_PATH=$PREFIX/locarna/share/locarna/data:${LOCARNA_DATA_PATH:-}
  ```
- Keep build logs under `artifacts/struct_cache/tool_checks/<date>/` for
  auditing.

## 0.1 CI / Smoke MSA Enablement
- CI では `SELEX_RBM_SMOKE_MSA=1` を明示しない限り MSA パスを skip します。
- MSA を有効化する場合は `mlocarna` / `RNAalifold` / `RNAfold` を導入し、
  `PYTHONPATH=. python tests/run_smoke_suite.py` が MSA パスを完走することを
  確認してください（結果は `docs/release_report.md` に記録）。

---
## 1. 必須ツール概要

| カテゴリ | ツール | 必須 | 備考 |
| --- | --- | --- | --- |
| Sequence | MMseqs2 easy-linclust | ✅ | `mmseqs easy-linclust` が実行できること |
| Sequence | Complet+ | ✅ | Java CLI `complet` が PATH に必要 |
| Sequence | FASTAptamerR | ✅ | `FASTAptamer_enrich.R` スクリプト |
| Structure | AptamerRunner | ✅ | docker もしくは self-contained バイナリ |
| Structure | GraphClust2 | ✅ | Docker Galaxy イメージ推奨 / CLI ラッパー |
| Structure | RNAscClust | ✅ | Python2 / LocARNA 依存、`external/rnascclust` 参照 |
| MSA | MAFFT >=7.526 (--xinsi) | ✅ | `mafft` バイナリを 7.526 以降に更新 |
| MSA | LocARNA / MLocARNA | ✅ | `locarna`, `mlocarna` が利用可能 |
| MSA | LinearTurboFold | ✅ | `linear_turbo`（オプションだが pipeline 標準想定） |
| Feature | ViennaRNA (RNAfold) | ⭕ | per-base 特徴利用時に必要 |
| Feature | CapR | ⭕ | per-base 特徴利用時に必要 |

以降のセクションで各ツールの導入手順を説明します。必須マークは
`scripts/tools/check_toolchain_env.py` がエラー判定する項目です。

## 2. AptamerRunner（必須）
AptamerRunner provides dot-bracket predictions and structure-distance graphs for
Aptamer datasets. Two installation paths are supported; choose one.

### 1.1 Docker / Podman ワークフロー（推奨）
1. Install Docker or Podman. Confirm `docker --version` returns a recent build.
2. Pull the latest AptamerRunner container:
   ```bash
   docker pull ghcr.io/ui-icts/thiel-aptamer:latest
   ```
3. Configure the Python wrapper (bundled at `tools/aptamer_pkg/aptamer`) to use
   Docker mode:
   ```bash
   export APTAMER_RUNNER_MODE=docker
   export APTAMER_RUNNER_IMAGE=ghcr.io/ui-icts/thiel-aptamer:latest
   ```
4. Commands such as `scripts/performance/run_aptamer_graph_sweep.py` and
   `scripts/cluster/run_aptamer_on_representatives.py` pick up these variables
   and launch containers automatically, mounting the working directory so that
   FASTA/XGMML outputs land under `artifacts/` on the host.

### 1.2 Self-contained .NET バイナリ（オプション）
1. Download the self-contained Linux x64 build:
   ```bash
   cd "$PREFIX"
   curl -LO https://github.com/ui-icts/thiel-aptamer/releases/download/v1.4.1/ThielAptamer-linux-x64.tar.gz
   tar xf ThielAptamer-linux-x64.tar.gz
   mv ThielAptamer "$PREFIX/aptamer_runner"
   ```
2. Register the binary with the wrapper:
   ```bash
   chmod +x "$PREFIX/aptamer_runner/ThielAptamer"
   export APTAMER_RUNNER_MODE=binary
   export APTAMER_RUNNER_BIN="$PREFIX/aptamer_runner/ThielAptamer"
   ```
3. Smoke-test the binary (creates required cache files on first run):
   ```bash
   python tools/aptamer_pkg/aptamer/predict_structures.py --help
   python tools/aptamer_pkg/aptamer/create_graph.py --help
   ```

### 2.3 Runtime Notes
- Docker mode requires the host user to have permission to run `docker`.
- Binary mode bundles the .NET runtime; no additional dependencies are needed.
- Both modes support the `--spawn` flag used by
  `scripts/performance/run_aptamer_graph_sweep.py` to parallelise graph
  generation.

---
## 3. GraphClust2（必須）

GraphClust2 は Galaxy ワークフローを Docker コンテナで提供しています。

### 3.1 Docker イメージの取得（推奨）
```bash
docker pull backofenlab/galaxy-graphclust:2.9.0
```
コンテナを CLI から起動するラッパー `graphclust2` を `tools/graphclust2`
配下に用意しています。`scripts/tools/check_toolchain_env.py` は
`graphclust2` もしくは `graphclust2-run` が PATH 上にあることを確認します。

### 3.2 CLI ラッパー設定
1. `.env` などに以下を追加:
   ```bash
   export GRAPHCLUST2_IMAGE=backofenlab/galaxy-graphclust:2.9.0
   export GRAPHCLUST2_WORKDIR=$HOME/local/graphclust2
   ```
2. ラッパースクリプトに実行権限を付与し、PATH に追加:
   ```bash
   chmod +x tools/graphclust2/graphclust2
   export PATH=$PWD/tools/graphclust2:$PATH
   ```
3. Smoke テスト:
   ```bash
   graphclust2 --help
   graphclust2 run --help
   ```

Docker を使用できない環境では `external/GraphClust-2/CLI-workflow-executor`
を利用するか、手動で Galaxy サーバを構築する必要があります。

---
## 4. RNAscClust（必須）

`external/rnascclust` ディレクトリにソースと補助スクリプトを同梱してい
ます。Python2 と LocARNA、ViennaRNA への依存を持つため、専用仮想環境を
準備してください。

### 4.1 依存インストール
```bash
cd external/rnascclust
python2 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4.2 PATH 登録
```bash
export RNASC_CLUST_HOME=$PWD
export PATH=$RNASC_CLUST_HOME/bin:$PATH
```

`check_toolchain_env.py` は `rnascclust` コマンドの有無を検証します。

---
## 5. MAFFT（必須）
1. Download and install MAFFT (>=7.526):
   ```bash
   cd /tmp
   curl -LO https://mafft.cbrc.jp/alignment/software/mafft-7.526-linux.tgz
   tar xf mafft-7.526-linux.tgz
   cd mafft-7.526-without-extensions/core
   make && make install PREFIX="$PREFIX/mafft"
   ```
   Replace the version number with the most recent release when available.
2. Verify the installation:
   ```bash
   which mafft
   mafft --version
   ```
   The binary should resolve to `$PREFIX/mafft/bin/mafft` and print `v7.*`.

MAFFT powers alignment steps in `scripts/preprocess/run_mafft_on_clusters.py` and
`generate_cluster_manifest.py`. Reinstall or upgrade MAFFT before regenerating
cluster manifests.

## 6. LocARNA / MLocARNA（必須）
Required only when generating per-base or consensus features beyond the MAFFT
pipeline.
```bash
cd /tmp
curl -LO https://www.bioinf.uni-freiburg.de/Software/LocARNA/LocARNA-latest.tar.gz
tar xf LocARNA-latest.tar.gz
cd LocARNA-*
./configure --prefix="$PREFIX/locarna"
make -j"$(nproc)"
make install
```
After installation ensure `locarna --version` succeeds and the Perl modules are
reachable via `PERL5LIB`.

---
## 7. LinearTurboFold / LinearSankoff（必須想定）

LinearTurboFold はハイパフォーマンスな構造 MSA ツールです。公式バイナリ
は Singularity コンテナまたは prebuilt package として提供されます。

### 7.1 事前ビルドバイナリ
```bash
cd "$PREFIX"
curl -LO https://raw.githubusercontent.com/LinearFold/LinearTurboFold/main/bin/linear_turbo_ubuntu20.tar.gz
tar xf linear_turbo_ubuntu20.tar.gz
mv linear_turbo "$PREFIX/linearturbofold"
export PATH=$PREFIX/linearturbofold:$PATH
```

### 7.2 Singularity イメージ
```bash
singularity pull linearturbofold.sif docker://linearfold/linearturbofold:latest
export LINEARTURBO_CMD="singularity exec linearturbofold.sif linear_turbo"
```
環境変数 `LINEARTURBO_CMD` を設定すると pipeline が singlarity 経由で
起動できます。`check_toolchain_env.py` は `linearturbofold` のコマンド
登録（または override）を検証します。

### 7.3 LinearSankoff モード
LinearTurboFold と同じバイナリに `--mode linear_sankoff` オプションが
含まれます。`linearturbo_mode=LinearSankoff` を `StructFeaturePipeline`
設定で渡すことで切り替え可能です。

---
## 8. Optional Tooling
### 8.1 ViennaRNA, RNAfold, CapR など
These remain optional, primarily for per-base probability channels. Install them
only when enabling the `per_base` structural feature builders. Capture versions
in `artifacts/struct_cache/tool_checks/` following the same logging convention.

## 9. ツールチェーン検証スクリプト

構造パイプラインの導入状況は `scripts/tools/check_toolchain_env.py` に
集約しました。CI でも同スクリプトを呼び出しており、以下のように使えます。

```bash
python scripts/tools/check_toolchain_env.py --toolchains \
    sequence_clustering,structure_clustering,msa_generation,struct_feature_generation
```

`--allow-missing` や `--no-version` フラグで挙動を調整可能です。JSON レポー
トを保存する例:
```bash
python scripts/tools/check_toolchain_env.py --json artifacts/struct_cache/tool_checks/$(date +%Y%m%dT%H%M%S)_toolchain.json
```

レガシーの `scripts/setup/verify_struct_tools.sh` も残していますが、今後は
`check_toolchain_env.py` の利用を推奨します。

---
## 10. Post-Install Verification Script（互換用）
従来の bash スクリプトを継続利用したい場合は以下を参照してください。
`scripts/setup/verify_struct_tools.sh` を実行すると、ログを
`artifacts/struct_cache/tool_checks/` に保存します。必要に応じて最新の
必須ツールが反映されるようにラッパーを更新してください。
```bash
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

stamp="$(date +%Y%m%dT%H%M%S)"
log="artifacts/struct_cache/tool_checks/${stamp}_verify.log"
mkdir -p "$(dirname "$log")"

exec > >(tee "$log")
exec 2>&1

missing=0

echo "== TOOLCHAIN VERIFY ($stamp) =="
echo "PREFIX=${PREFIX:-unset}"

data_dir="${REPO_ROOT}/artifacts/struct_cache"

if command -v mafft >/dev/null 2>&1; then
  mafft_path="$(command -v mafft)"
  echo "MAFFT:"
  echo "  path: ${mafft_path}"
  echo "  version: $(mafft --version 2>&1 | head -n 1)"
else
  echo "MAFFT: NOT FOUND (required)"
  missing=1
fi

case "${APTAMER_RUNNER_MODE:-}" in
  docker)
    image="${APTAMER_RUNNER_IMAGE:-ghcr.io/ui-icts/thiel-aptamer:latest}"
    if docker image inspect "$image" >/dev/null 2>&1; then
      echo "AptamerRunner (docker): ${image} present"
    else
      echo "AptamerRunner (docker): ${image} missing (required)"
      missing=1
    fi
    ;;
  binary)
    if [[ -n "${APTAMER_RUNNER_BIN:-}" ]] && [[ -x "${APTAMER_RUNNER_BIN}" ]]; then
      echo "AptamerRunner (binary): ${APTAMER_RUNNER_BIN}"
      echo "  sha256: $(sha256sum "$APTAMER_RUNNER_BIN" | cut -d' ' -f1)"
    else
      echo "AptamerRunner (binary): path not set or not executable (required)"
      missing=1
    fi
    ;;
  *)
    echo "AptamerRunner: mode not configured (set APTAMER_RUNNER_MODE=docker|binary)"
    missing=1
    ;;
 esac

if command -v locarna >/dev/null 2>&1; then
  echo "LocARNA: $(locarna --version)"
else
  echo "LocARNA: not found (optional)"
fi

if command -v mlocarna >/dev/null 2>&1; then
  echo "MLocARNA path: $(command -v mlocarna)"
else
  echo "MLocARNA: not found (optional)"
fi

if [[ "$missing" -ne 0 ]]; then
  echo "Required structural tools are missing." >&2
  exit "$missing"
fi
```
Grant execute permissions with `chmod +x scripts/setup/verify_struct_tools.sh`
and run `bash scripts/setup/verify_struct_tools.sh` to log the current toolchain.

---
## 5. Integration Checklists
- Update `.sdd/specs/structural-feature-expansion/tasks.md` whenever tools are
  rebuilt or verified.
- Capture version strings under
  `artifacts/struct_cache/rapt3/temperature_dependent/logs/tool_check_<date>.txt`.
- After upgrading AptamerRunner or MAFFT, regenerate manifests and analysis
  artefacts:
  - `python scripts/cluster/run_aptamer_on_representatives.py --help`
  - `python scripts/preprocess/generate_cluster_manifest.py --help`
  - `python scripts/preprocess/generate_msa_manifest.py --help`
  - `python scripts/analysis/compare_cluster_sampling.py --help`

---
## 6. Legacy Helpers
- RaptRanker: legacy clustering pipeline kept for comparison. Binaries remain
  under `external/RaptRanker/` and related scripts live in
  `scripts/preprocess/run_raptranker.py`. Use only when reproducing historical
  results; not required for the AptamerRunner-based flow.

---
## References
Consult these primary sources while installing:
- AptamerRunner documentation: https://github.com/ui-icts/thiel-aptamer
- MAFFT download & documentation: https://mafft.cbrc.jp/alignment/software/
- LocARNA manual: https://www.bioinf.uni-freiburg.de/Software/LocARNA/locarna.pdf
