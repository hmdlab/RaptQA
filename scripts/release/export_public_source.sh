#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${ROOT}/../raptqa-source-public.tar.gz"
MODE="full"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --data-light)
      MODE="data-light"
      shift
      ;;
    --full)
      MODE="full"
      shift
      ;;
    -o|--output)
      OUT="${2:?missing output path}"
      shift 2
      ;;
    *)
      OUT="$1"
      shift
      ;;
  esac
done

cd "$ROOT"
bash scripts/release/audit_public_source.sh

mkdir -p "$(dirname "$OUT")"

excludes=(
  --exclude='./.git'
  --exclude='./.venv'
  --exclude='./.pytest_cache'
  --exclude='./.ruff_cache'
  --exclude='./.mypy_cache'
  --exclude='./__pycache__'
  --exclude='./*/__pycache__'
  --exclude='./*/*/__pycache__'
  --exclude='./dist'
  --exclude='./build'
  --exclude='./*.egg-info'
  --exclude='./dummy'
  --exclude='./Result_*'
  --exclude='./*/Result_*'
  --exclude='./*/*/Result_*'
  --exclude='./artifacts/gpu_smoke'
  --exclude='./artifacts/nightly'
  --exclude='./artifacts/release'
  --exclude='./artifacts/sampling_compare'
  --exclude='./artifacts/parity'
  --exclude='./artifacts/model_data'
  --exclude='./artifacts/raptr3/msa_runs'
  --exclude='./artifacts/raptr3/raptranker_runs'
  --exclude='./artifacts/struct_cache/benchmark.md'
  --exclude='./artifacts/struct_cache/features.pt'
  --exclude='./artifacts/struct_cache/manifest.json'
  --exclude='./artifacts/struct_cache/benchmarks'
  --exclude='./artifacts/struct_cache/tool_checks'
  --exclude='./artifacts/struct_cache/rapt3/benchmarks'
  --exclude='./data/RAPT20'
  --exclude='./*.prof'
  --exclude='./nohup.out'
)

if [ "$MODE" = "data-light" ]; then
  excludes+=(
    --exclude='./data/CDga7/raw'
    --exclude='./data/RAPT1/raw'
    --exclude='./data/RAPT3/raw'
    --exclude='./data/RAPT4/raw'
    --exclude='./data/TBc10/raw'
    --exclude='./data/**/*.xlsx'
    --exclude='./data/**/*.zip'
  )
fi

tar "${excludes[@]}" -czf "$OUT" -C "$ROOT" .

echo "Wrote $OUT ($MODE)"
