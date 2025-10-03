# Structural Toolchain Installation Guide

This document records a reproducible installation workflow for the external
binaries required by the structural-feature pipeline. Follow these steps on a
fresh workstation before attempting the RAPT3 TemperatureDependentRBM run.

**2025-10-03 更新:** 現行のクラスタリング/アラインメントパスでは RaptRanker と MAFFT が必須、LocARNA はオプション扱いです。以下に記載の RNAclust / ViennaRNA / CapR は per-base 特徴や将来の比較実験でのみ利用するため、必要になった段階で導入してください。

## 0. Directory Layout & Environment
- Installers expect a writable prefix under `$HOME/local`. Create per-tool
  subdirectories such as `$HOME/local/locarna` and `$HOME/local/viennarna`.
- Export these environment variables before building or running tools:
  ```bash
  export PREFIX=$HOME/local
  export PATH=$PREFIX/capr/bin:$PREFIX/locarna/bin:$PREFIX/rnaclust/bin:$PREFIX/viennarna/bin:$PATH
  export PERL5LIB=$PREFIX/locarna/share/locarna/perl5:${PERL5LIB:-}
  export LD_LIBRARY_PATH=$PREFIX/locarna/lib:$PREFIX/viennarna/lib:${LD_LIBRARY_PATH:-}
  export LOCARNA_DATA_PATH=$PREFIX/locarna/share/locarna/data:${LOCARNA_DATA_PATH:-}
  ```
- Keep build logs under `artifacts/struct_cache/tool_checks/<date>/` for future
  auditing.

## 1. LocARNA / MLocARNA
1. Download the latest release from the Freiburg Bioinformatics Group:
   ```bash
   cd /tmp
   curl -LO https://www.bioinf.uni-freiburg.de/Software/LocARNA/LocARNA-latest.tar.gz
   tar xf LocARNA-latest.tar.gz
   cd LocARNA-*
   ./configure --prefix="$PREFIX/locarna"
   make -j$(nproc)
   make install
   ```
2. Verify that `bin/` contains `locarna`, `mlocarna`, and `locarna_p`, and that
   Perl modules were installed under `share/locarna/perl5` as described in the
   official manual.
3. Record the version string via `locarna --version` and
   `mlocarna --help | head -n 5`.

## 2. RNAclust
1. Install prerequisites (Perl ≥ 5.12, BioPerl). The Bioconda recipe provides a
   consistent environment:
   ```bash
   conda install -c bioconda rnaclust
   ```
   or build from source after cloning the release tarball into
   `$PREFIX/rnaclust`.
2. Ensure `RNAclust.pl` can locate `locarna_p` by adding the LocARNA `bin` path
   to `PATH`. Run:
   ```bash
   RNAclust.pl --help | head -n 5
   RNAclust.pl --malig --mini-example
   ```
   to confirm the helper scripts execute.

## 3. ViennaRNA Package
1. Retrieve the current stable release from the ViennaRNA site:
   ```bash
   cd /tmp
   curl -LO https://www.tbi.univie.ac.at/RNA/download/sourcecode/vasoftware/ViennaRNA-2.6.4.tar.gz
   tar xf ViennaRNA-2.6.4.tar.gz
   cd ViennaRNA-2.6.4
   ./configure --prefix="$PREFIX/viennarna" --without-kinfold
   make -j$(nproc)
   make install
   ```
2. Confirm binaries are on your `PATH` via `RNAfold --version` and
   `RNAalifold --version`.

## 4. CapR
1. Clone the upstream repository and build the executable:
   ```bash
   cd /tmp
   git clone https://github.com/fukunagatsu/CAP-RESERVER.git capr
   cd capr
   make
   install -d "$PREFIX/capr/bin"
   install -m 0755 CapR "$PREFIX/capr/bin/capr"
   ```
2. Run `capr --help` to ensure the binary loads its data tables. If CapR fails
   to find `Auxdata`, copy the data directory into `$PREFIX/capr/share` and set
   `CAPR_DATA_DIR` accordingly.

## 5. Post-Install Verification Script
Store the following helper as `scripts/setup/verify_struct_tools.sh` and run it
whenever you enter a new shell. It checks tool availability and writes a log
file under `artifacts/struct_cache/tool_checks/`.
```bash
#!/usr/bin/env bash
set -euo pipefail
stamp="$(date +%Y%m%dT%H%M%S)"
log="artifacts/struct_cache/tool_checks/${stamp}_verify.log"
mkdir -p "$(dirname "$log")"
{
  echo "== TOOLCHAIN VERIFY ($stamp) =="
  echo "PREFIX=${PREFIX:-unset}"
  which locarna || true
  locarna --version
  which mlocarna || true
  which RNAclust.pl || true
  RNAclust.pl --help | head -n 5
  which RNAfold || true
  RNAfold --version
  which RNAalifold || true
  echo "CapR:"
  which capr || true
  capr --help | head -n 5
} | tee "$log"
```
Make the script executable (`chmod +x scripts/setup/verify_struct_tools.sh`).

## 6. Integration Checklists
- Update `.sdd/specs/structural-feature-expansion/tasks.md` once each tool is
  rebuilt or verified.
- Capture version strings in `artifacts/struct_cache/rapt3/temperature_dependent/logs/tool_check_<date>.txt`.
- Re-run `python scripts/preprocess/generate_msa_manifest.py` to rebuild the
  RAPT3 cluster manifest after tool upgrades.

## References
Consult these primary sources while installing:
- LocARNA manual — Freiburg Bioinformatics: https://www.bioinf.uni-freiburg.de/Software/LocARNA/locarna.pdf
- ViennaRNA package documentation: https://www.tbi.univie.ac.at/RNA/ViennaRNA/doc/html/install.html
- RNAclust Bioconda recipe: https://bioconda.github.io/recipes/rnaclust/README.html
- CapR repository README: https://github.com/fukunagatsu/CAP-RESERVER
