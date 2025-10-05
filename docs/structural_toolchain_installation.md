# Structural Toolchain Installation Guide

This document records a reproducible installation workflow for the external
binaries required by the structural-feature pipeline. Follow these steps on a
fresh workstation before attempting the RAPT3 TemperatureDependentRBM run.

**2025-10-05 更新:** 構造クラスタリングは AptamerRunner → Louvain（ヘッドレス）→
MAFFT → StructFeaturePipeline が標準経路です。RaptRanker は任意ツールとなり、
必須セットから除外されました。LocARNA / ViennaRNA / CapR などの per-base ツールは
将来比較実験でのみ利用します。

---
## 0. Directory Layout & Environment
- Installers expect a writable prefix under `$HOME/local`. Create per-tool
  directories such as `$HOME/local/aptamer_runner`, `$HOME/local/mafft`, and
  optional `$HOME/local/locarna`.
- Export these environment variables before building or running the tools:
  ```bash
  export PREFIX=$HOME/local
  export PATH=$PREFIX/mafft/bin:$PATH
  # Optional LocARNA support
  export PATH=$PREFIX/locarna/bin:$PATH
  export PERL5LIB=$PREFIX/locarna/share/locarna/perl5:${PERL5LIB:-}
  export LD_LIBRARY_PATH=$PREFIX/locarna/lib:${LD_LIBRARY_PATH:-}
  export LOCARNA_DATA_PATH=$PREFIX/locarna/share/locarna/data:${LOCARNA_DATA_PATH:-}
  ```
- Keep build logs under `artifacts/struct_cache/tool_checks/<date>/` for
  auditing.

---
## 1. AptamerRunner（必須）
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

### 1.3 Runtime Notes
- Docker mode requires the host user to have permission to run `docker`.
- Binary mode bundles the .NET runtime; no additional dependencies are needed.
- Both modes support the `--spawn` flag used by
  `scripts/performance/run_aptamer_graph_sweep.py` to parallelise graph
  generation.

---
## 2. MAFFT（必須）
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

---
## 3. Optional Tooling
### 3.1 LocARNA / MLocARNA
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

### 3.2 ViennaRNA, RNAfold, CapR など
These remain optional, primarily for per-base probability channels. Install them
only when enabling the `per_base` structural feature builders. Capture versions
in `artifacts/struct_cache/tool_checks/` following the same logging convention.

---
## 4. Post-Install Verification Script
Store the following helper as `scripts/setup/verify_struct_tools.sh` (already
present in the repository). Run it whenever you enter a new shell to confirm the
required tools are visible. The script writes logs under
`artifacts/struct_cache/tool_checks/` and exits non-zero if required tools are
missing.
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
