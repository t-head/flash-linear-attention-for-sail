#!/usr/bin/env bash
# Compare the PR head with its merge base, counting moves out of KDA as deletions.
set -euo pipefail
base=$(git merge-base "$1" "$2")
changed=$(git diff --name-only --no-renames "$base" "$2" -- \
  ':(glob)fla/ops/kda/**/*.py' \
  ':(exclude,glob)fla/ops/kda/backends/triton_ascend/**' \
  ':(exclude)fla/ops/kda/backends/triton_ascend.py')
if [[ -n "$changed" ]]; then
  echo "perf=true"
  echo "base=$base"
  echo "ut=true"
else
  echo "perf=false"
  tests=$(git diff --name-only --no-renames "$base" "$2" -- \
    tests/ops/test_kda.py .github/workflows/scripts/{casecmd-kda.list,kda_cases.py})
  if [[ -n "$tests" ]]; then
    echo "ut=true"
  fi
fi
