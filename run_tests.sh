#!/usr/bin/env bash
set -euo pipefail

export GOOGLE_API_KEY="${GOOGLE_API_KEY:-goofy-ahh-google-key}"
export LANGCHAIN_API_KEY="${LANGCHAIN_API_KEY:-goofy-ahh-langchain-key}"

run_tool() {
  local tool="$1"
  shift
  if [[ -x ".venv/bin/${tool}" ]]; then
    ".venv/bin/${tool}" "$@"
  elif command -v uv >/dev/null 2>&1; then
    if [[ "${tool}" == "pytest" ]]; then
      uv run pytest "$@"
    else
      uvx "${tool}" "$@"
    fi
  else
    "${tool}" "$@"
  fi
}

echo "==> Checking code formatting (ruff format --check)"
run_tool ruff format --check .

echo "==> Checking import sorting (ruff check --select I)"
run_tool ruff check --select I .

echo "==> Linting code (ruff check)"
run_tool ruff check .

echo "==> Type checking (mypy)"
run_tool mypy . --explicit-package-bases --ignore-missing-imports

echo "==> Running unit tests (pytest)"
run_tool pytest tests
