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
