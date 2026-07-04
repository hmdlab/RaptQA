#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "[OK] no git repository; history audit skipped"
  exit 0
fi

found=0
history_paths=(
  .
  ':(exclude)scripts/release/audit_public_source.sh'
  ':(exclude)scripts/release/audit_git_history.sh'
)

check_literal() {
  local label="$1"
  local needle="$2"
  local matches

  matches="$(git log --all --oneline -S"$needle" -- "${history_paths[@]}" || true)"
  if [ -n "$matches" ]; then
    echo "[FAIL] git history contains ${label}" >&2
    echo "$matches" >&2
    found=1
  else
    echo "[OK] no ${label} in git history"
  fi
}

check_regex() {
  local label="$1"
  local pattern="$2"
  local matches

  matches="$(git log --all --oneline -G"$pattern" -- "${history_paths[@]}" || true)"
  if [ -n "$matches" ]; then
    echo "[FAIL] git history contains ${label}" >&2
    echo "$matches" >&2
    found=1
  else
    echo "[OK] no ${label} in git history"
  fi
}

check_literal "SQBM credential material" "SQBM+2/"
check_literal "legacy Amplify token default" "AMPLIFY_TOKEN_DEFAULT"
check_regex "private key block" 'BEGIN (RSA|OPENSSH|EC|DSA)? ?PRIVATE KEY'
check_regex "AWS access key" 'AKIA[0-9A-Z]{16}'
check_regex "GitHub classic token" 'ghp_[A-Za-z0-9_]{30,}'
check_regex "GitHub fine-grained token" 'github_pat_[A-Za-z0-9_]+'
check_regex "OpenAI-style token" 'sk-[A-Za-z0-9]{20,}'
check_regex "hard-coded secret assignment" '(api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|password)[[:space:]]*='

if [ "$found" -ne 0 ]; then
  echo "Git history audit failed. Publish a clean import/export or rewrite history before pushing existing history." >&2
  exit 1
fi

echo "Git history audit passed."
