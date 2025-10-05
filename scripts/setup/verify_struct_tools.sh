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

if [[ -n "${RAPTRANKER_BIN:-}" ]] || command -v raptranker >/dev/null 2>&1 || [[ -x "${REPO_ROOT}/external/RaptRanker/bin/RaptRanker" ]]; then
  echo "RaptRanker: AVAILABLE (legacy/optional)"
else
  echo "RaptRanker: not found (optional)"
fi

if [[ "$missing" -ne 0 ]]; then
  echo "Required structural tools are missing." >&2
  exit "$missing"
fi
