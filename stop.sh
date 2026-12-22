#!/usr/bin/env bash
# Stop any running llama or sglang server managed by this repo.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT

if [[ -f "$REPO_ROOT/recipe.env" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/recipe.env"
fi
export SGLANG_CONTAINER="${SGLANG_CONTAINER:-spark-tune-sglang}"

"$REPO_ROOT/engines/hyperflare.sh" stop || true
"$REPO_ROOT/engines/llama.sh" stop || true
"$REPO_ROOT/engines/sglang.sh" stop || true
