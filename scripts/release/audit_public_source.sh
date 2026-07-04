#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

fail() {
  echo "[FAIL] $*" >&2
  exit 1
}

note() {
  echo "[OK] $*"
}

if rg -n -i --hidden \
  --glob '!.git/**' \
  --glob '!*.fastq' \
  --glob '!*.fq' \
  --glob '!*.fastq.gz' \
  --glob '!*.fq.gz' \
  --glob '!*.pth' \
  --glob '!*.pt' \
  --glob '!dist/**' \
  --glob '!scripts/release/audit_public_source.sh' \
  --glob '!scripts/release/audit_git_history.sh' \
  '(SQBM\+2/|AMPLIFY_TOKEN_DEFAULT|export SQBM=|api[_-]?key\s*=|secret[_-]?key\s*=|access[_-]?token\s*=|auth[_-]?token\s*=|password\s*=|BEGIN (RSA|OPENSSH|EC|DSA)? ?PRIVATE KEY|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9_]{30,}|github_pat_[A-Za-z0-9_]+|sk-[A-Za-z0-9]{20,})' .; then
  fail "possible credential pattern found"
fi
note "credential scan"

if rg -n --hidden \
  --glob '!.git/**' \
  --glob '!*.fastq' \
  --glob '!*.fq' \
  --glob '!*.fastq.gz' \
  --glob '!*.fq.gz' \
  --glob '!*.pth' \
  --glob '!*.pt' \
  --glob '!dist/**' \
  --glob '!scripts/release/audit_public_source.sh' \
  --glob '!scripts/release/audit_git_history.sh' \
  -e '/home/chira' \
  -e '/home/uno' \
  -e '/Users/' \
  -e 'mizuho' \
  -e 'Mizuho' \
  -e 'AIST-RNA-annealer' \
  -e 'ShumpeiUno' \
  -e 'shumpei' \
  -e 'git@github.com' .; then
  fail "local path or personal/internal identifier found"
fi
note "local path and internal identifier scan"

if find . \
  -path ./.git -prune -o \
  -type f \( -name '.rna_seq_beta_cache_v*.pt' -o -path './.pytest_cache/*' -o -path './.ruff_cache/*' -o -path './__pycache__/*' -o -path './dist/*' \) \
  -print | rg .; then
  fail "generated cache/build files are present in the source tree"
fi
note "generated cache scan"

if find artifacts \
  -type d \( \
    -path 'artifacts/gpu_smoke' \
    -o -path 'artifacts/nightly' \
    -o -path 'artifacts/release' \
    -o -path 'artifacts/sampling_compare' \
    -o -path 'artifacts/parity' \
    -o -path 'artifacts/model_data' \
    -o -path 'artifacts/raptr3/msa_runs' \
    -o -path 'artifacts/raptr3/raptranker_runs' \
    -o -path 'artifacts/struct_cache/benchmarks' \
    -o -path 'artifacts/struct_cache/tool_checks' \
    -o -path 'artifacts/struct_cache/rapt3/benchmarks' \
  \) \
  -print -quit 2>/dev/null | rg .; then
  fail "generated artifact directories are present"
fi
note "generated artifact directory scan"

if find artifacts \
  -type f \( \
    -path 'artifacts/struct_cache/benchmark.md' \
    -o -path 'artifacts/struct_cache/features.pt' \
    -o -path 'artifacts/struct_cache/manifest.json' \
  \) \
  -print -quit 2>/dev/null | rg .; then
  fail "generated root-level structural cache files are present"
fi
note "generated root structural cache scan"

if find . \
  -path ./.git -prune -o \
  -type d \( -name 'Result_*' -o -path './dummy' -o -path './data/*/processed/counts/*_smoke' \) \
  -print -quit | rg .; then
  fail "generated result or dummy directories are present"
fi
note "generated result directory scan"

if find data \
  -mindepth 1 \
  -maxdepth 1 \
  -type d \
  ! -name 'toy_data_10' \
  ! -name 'RAPT1' \
  ! -name 'RAPT3' \
  ! -name 'RAPT4' \
  ! -name 'CDga7' \
  ! -name 'TBc10' \
  -print -quit 2>/dev/null | rg .; then
  fail "unexpected non-manuscript dataset directory is present"
fi
note "dataset allowlist scan"

if find data \
  -type f \( -iname '*.xlsx' -o -iname '*.xls' -o -iname '*.zip' -o -iname '*.tar' -o -iname '*.gz' \) \
  -print -quit 2>/dev/null | rg .; then
  fail "spreadsheet/archive data files are present; publish CSV tables or a separate cleared data archive instead"
fi
note "spreadsheet/archive data scan"

if find data \
  -type f \
  -path 'data/*/raw/*' \
  ! -path 'data/toy_data_10/raw/*' \
  ! -name '.gitkeep' \
  -print -quit 2>/dev/null | rg .; then
  fail "non-toy raw read/archive files are present; publish accessions or a separate cleared data archive instead"
fi
note "non-toy raw data scan"

if [ -d paper_results ]; then
  (cd paper_results && sha256sum -c SHA256SUMS.txt >/dev/null)
  note "paper_results checksums"
fi

echo "Working-tree public source audit passed."
echo "Note: git history is not checked here. Run scripts/release/audit_git_history.sh before publishing existing history."
