# Structural Toolchain Installation Guide

This document records a reproducible installation workflow for the external
binaries required by the structural-feature pipeline. Follow these steps on a
fresh workstation before attempting the RAPT3 TemperatureDependentRBM run.

**2025-10-03 更新:** 現行のクラスタリング/アラインメントパスでは RaptRanker と MAFFT が必須、LocARNA はオプション扱いです。以下に記載の RNAclust / ViennaRNA / CapR は per-base 特徴や将来の比較実験でのみ利用するため、必要になった段階で導入してください。

## 0. Directory Layout & Environment
- Installers expect a writable prefix under `$HOME/local`. Create per-tool
  directories such as `$HOME/local/raptranker`, `$HOME/local/mafft`, and
  (オプション) `$HOME/local/locarna`.
- Export these environment variables before building or running the tools:
  ```bash
  export PREFIX=$HOME/local
  export PATH=$PREFIX/raptranker/bin:$PREFIX/mafft/bin:$PATH
  # Optional LocARNA support
  export PATH=$PREFIX/locarna/bin:${PATH}
  export PERL5LIB=$PREFIX/locarna/share/locarna/perl5:${PERL5LIB:-}
  export LD_LIBRARY_PATH=$PREFIX/locarna/lib:${LD_LIBRARY_PATH:-}
  export LOCARNA_DATA_PATH=$PREFIX/locarna/share/locarna/data:${LOCARNA_DATA_PATH:-}
  ```
- Keep build logs under `artifacts/struct_cache/tool_checks/<date>/` for
  auditing.

## 1. RaptRanker（必須）
1. 依存パッケージを準備します（例: `sudo apt install build-essential cmake libboost-dev`）。
2. リリースを取得し、インストール先へビルドします。
   ```bash
   cd "$PREFIX"
   git clone https://github.com/hmdlab/RaptRanker.git
   cd RaptRanker
   mkdir -p build && cd build
   cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX/raptranker" ..
   cmake --build . --target install -- -j"$(nproc)"
   ```
3. バイナリは `$PREFIX/raptranker/bin/RaptRanker` に配置されます。必要に応じて
   `RAPTRANKER_BIN` 環境変数で明示的に指定してください。

## 2. MAFFT（必須）
1. 公式サイトから最新パッケージを取得します。
   ```bash
   cd /tmp
   curl -LO https://mafft.cbrc.jp/alignment/software/mafft-7.526-linux.tgz
   tar xf mafft-7.526-linux.tgz
   cd mafft-7.526-without-extensions/core
   make && make install PREFIX="$PREFIX/mafft"
   ```
   （バージョン番号は公開時点で最新のものに置き換えてください。）
2. `mafft --version` が `v7.*` を返し、`which mafft` が
   `$PREFIX/mafft/bin/mafft` を指すことを確認します。

## 3. LocARNA / MLocARNA（任意）
1. Freiburg Bioinformatics Group の最新リリースを取得しビルドします。
   ```bash
   cd /tmp
   curl -LO https://www.bioinf.uni-freiburg.de/Software/LocARNA/LocARNA-latest.tar.gz
   tar xf LocARNA-latest.tar.gz
   cd LocARNA-*
   ./configure --prefix="$PREFIX/locarna"
   make -j"$(nproc)"
   make install
   ```
2. `locarna --version` と `mlocarna --help | head -n 5` で動作確認し、Perl モジュール
   ディレクトリが `PERL5LIB` に含まれていることを確認します。

## 5. Post-Install Verification Script
Store the following helper as `scripts/setup/verify_struct_tools.sh` and run it
whenever you enter a new shell. It checks the required tools (RaptRanker,
MAFFT) plus optional LocARNA binaries and writes a log under
`artifacts/struct_cache/tool_checks/`. The script exits non-zero if the
required tools are missing.
```bash
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

find_raptranker() {
  if [[ -n "${RAPTRANKER_BIN:-}" ]] && [[ -x "${RAPTRANKER_BIN}" ]]; then
    echo "${RAPTRANKER_BIN}"
    return 0
  fi
  if command -v raptranker >/dev/null 2>&1; then
    command -v raptranker
    return 0
  fi
  local fallback="${REPO_ROOT}/external/RaptRanker/bin/RaptRanker"
  if [[ -x "${fallback}" ]]; then
    echo "${fallback}"
    return 0
  fi
  return 1
}

stamp="$(date +%Y%m%dT%H%M%S)"
log="artifacts/struct_cache/tool_checks/${stamp}_verify.log"
mkdir -p "$(dirname "$log")"

exec > >(tee "$log")
exec 2>&1

missing=0

echo "== TOOLCHAIN VERIFY ($stamp) =="
echo "PREFIX=${PREFIX:-unset}"

if raptranker_path="$(find_raptranker)"; then
  raptranker_path="$(realpath "$raptranker_path")"
  echo "RaptRanker:"
  echo "  path: ${raptranker_path}"
  echo "  sha256: $(sha256sum "$raptranker_path" | cut -d' ' -f1)"
  echo "  size_bytes: $(wc -c < "$raptranker_path")"
  echo "  mtime: $(date -r "$raptranker_path" '+%Y-%m-%dT%H:%M:%S%z')"
else
  echo "RaptRanker: NOT FOUND (required)"
  missing=1
fi

if command -v mafft >/dev/null 2>&1; then
  mafft_path="$(command -v mafft)"
  echo "MAFFT:"
  echo "  path: ${mafft_path}"
  echo "  version: $(mafft --version 2>&1 | head -n 1)"
else
  echo "MAFFT: NOT FOUND (required)"
  missing=1
fi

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
（本リポジトリには同内容の `scripts/setup/verify_struct_tools.sh` が既に含まれているため、上記を複製する必要はありません。必要に応じて `chmod +x scripts/setup/verify_struct_tools.sh` を実行し、`bash scripts/setup/verify_struct_tools.sh` で検証してください。）

## 6. Integration Checklists
- Update `.sdd/specs/structural-feature-expansion/tasks.md` once each tool is
  rebuilt or verified.
- Capture version strings in `artifacts/struct_cache/rapt3/temperature_dependent/logs/tool_check_<date>.txt`.
- Re-run `python scripts/preprocess/generate_msa_manifest.py` to rebuild the
  RAPT3 cluster manifest after tool upgrades.

## References
Consult these primary sources while installing:
- RaptRanker wiki: https://github.com/hmdlab/RaptRanker/wiki
- MAFFT download & documentation: https://mafft.cbrc.jp/alignment/software/
- LocARNA manual — Freiburg Bioinformatics: https://www.bioinf.uni-freiburg.de/Software/LocARNA/locarna.pdf
