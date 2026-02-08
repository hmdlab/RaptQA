#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat <<'EOF'
Run distance-based post-processing for artifacts/model_data SQBM outputs.

Usage:
  scripts/postprocess_model_data.sh [--config PATH] [--python PYTHON] [--dry-run]
  scripts/postprocess_model_data.sh --dataset NAME [--config PATH] [--python PYTHON] [--output-root DIR] [--dry-run]
  scripts/postprocess_model_data.sh --all [--config PATH] [--python PYTHON] [--output-root DIR] [--dry-run]

Options:
  --config PATH       Base TOML config (default: config/filter_rna_sequences.toml)
  --dataset NAME      Dataset prefix (e.g. RAPT1, RAPT3, RAPT4)
  --all               Process latest SQBM CSV for every dataset found
  --output-root DIR   Output root for --dataset/--all (default: artifacts/model_data/filtered_sequences)
  --python PYTHON     Python executable (default: python3, or $PYTHON_BIN)
  --dry-run           Print commands and generated config paths without execution
  -h, --help          Show this help

Examples:
  scripts/postprocess_model_data.sh
  scripts/postprocess_model_data.sh --dataset RAPT3
  scripts/postprocess_model_data.sh --all
EOF
}

resolve_path() {
  local path="$1"
  if [[ "$path" = /* ]]; then
    printf '%s\n' "$path"
  else
    printf '%s/%s\n' "$REPO_ROOT" "$path"
  fi
}

config_path="config/filter_rna_sequences.toml"
python_bin="${PYTHON_BIN:-python3}"
dataset_name=""
run_all=false
dry_run=false
output_root="artifacts/model_data/filtered_sequences"

while (($# > 0)); do
  case "$1" in
    --config)
      config_path="$2"
      shift 2
      ;;
    --dataset)
      dataset_name="$2"
      shift 2
      ;;
    --all)
      run_all=true
      shift
      ;;
    --output-root)
      output_root="$2"
      shift 2
      ;;
    --python)
      python_bin="$2"
      shift 2
      ;;
    --dry-run)
      dry_run=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -n "$dataset_name" && "$run_all" = true ]]; then
  echo "--dataset and --all are mutually exclusive." >&2
  exit 2
fi

if ! command -v "$python_bin" >/dev/null 2>&1; then
  echo "Python executable not found: $python_bin" >&2
  exit 1
fi

config_abs="$(resolve_path "$config_path")"
if [[ ! -f "$config_abs" ]]; then
  echo "Config not found: $config_abs" >&2
  exit 1
fi

tmp_configs=()
cleanup() {
  for path in "${tmp_configs[@]}"; do
    [[ -f "$path" ]] && rm -f "$path"
  done
}
trap cleanup EXIT

run_filter() {
  local cfg="$1"
  local cmd=("$python_bin" "${REPO_ROOT}/scripts/filter_rna_sequences.py" "$cfg")
  echo "[run] ${cmd[*]}"
  if [[ "$dry_run" = false ]]; then
    (cd "$REPO_ROOT" && "${cmd[@]}")
  fi
}

build_override_config() {
  local input_csv="$1"
  local dataset="$2"
  local output_dir="$3"
  local output_file="$4"
  local tmp_cfg

  tmp_cfg="$(mktemp)"
  tmp_configs+=("$tmp_cfg")

  awk \
    -v input_csv="$input_csv" \
    -v output_dir="$output_dir" \
    -v output_file="$output_file" \
    '
    BEGIN {
      has_input = 0
      has_output_dir = 0
      has_output_file = 0
    }
    /^[[:space:]]*input_csv[[:space:]]*=/ {
      print "input_csv = \"" input_csv "\""
      has_input = 1
      next
    }
    /^[[:space:]]*output_dir[[:space:]]*=/ {
      print "output_dir = \"" output_dir "\""
      has_output_dir = 1
      next
    }
    /^[[:space:]]*output_filename[[:space:]]*=/ {
      print "output_filename = \"" output_file "\""
      has_output_file = 1
      next
    }
    { print }
    END {
      if (!has_input) {
        print "input_csv = \"" input_csv "\""
      }
      if (!has_output_dir) {
        print "output_dir = \"" output_dir "\""
      }
      if (!has_output_file) {
        print "output_filename = \"" output_file "\""
      }
    }
    ' "$config_abs" > "$tmp_cfg"

  echo "[cfg] ${dataset}: ${tmp_cfg}" >&2
  printf '%s\n' "$tmp_cfg"
}

run_for_dataset() {
  local dataset="$1"
  local pattern="${REPO_ROOT}/artifacts/model_data/sqbm_solutions/${dataset}_qubo_solutions_*.csv"
  local latest_csv

  latest_csv="$(ls -1t $pattern 2>/dev/null | head -n 1 || true)"
  if [[ -z "$latest_csv" ]]; then
    echo "No SQBM CSV found for dataset: $dataset" >&2
    return 1
  fi

  local filename
  filename="$(basename "$latest_csv")"
  local output_name="${filename%.csv}_filtered_sequences_with_details.csv"
  local output_abs
  output_abs="$(resolve_path "${output_root}/${dataset}")"

  local dataset_cfg
  dataset_cfg="$(build_override_config "$latest_csv" "$dataset" "$output_abs" "$output_name")"
  run_filter "$dataset_cfg"
}

if [[ -n "$dataset_name" ]]; then
  run_for_dataset "$dataset_name"
  exit 0
fi

if [[ "$run_all" = true ]]; then
  mapfile -t csv_files < <(find "${REPO_ROOT}/artifacts/model_data/sqbm_solutions" -maxdepth 1 -type f -name '*_qubo_solutions_*.csv' | sort)
  if ((${#csv_files[@]} == 0)); then
    echo "No SQBM CSV files found under artifacts/model_data/sqbm_solutions." >&2
    exit 1
  fi

  mapfile -t datasets < <(
    printf '%s\n' "${csv_files[@]}" |
      sed -E 's#.*/([^/]+)_qubo_solutions_.*$#\1#' |
      sort -u
  )

  for dataset in "${datasets[@]}"; do
    run_for_dataset "$dataset"
  done
  exit 0
fi

run_filter "$config_abs"
