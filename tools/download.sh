#!/usr/bin/env bash
# Generic Hugging Face downloader using HF_REPO from recipe.env.
# Usage: ./tools/download.sh [file1 file2 ...]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$REPO_ROOT/recipe.env" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/recipe.env"
fi

if ! command -v hf >/dev/null 2>&1; then
  echo "[error] 'hf' CLI not found. Install with: uv tool install --upgrade huggingface_hub" >&2
  exit 1
fi

[[ "${HF_REPO:-}" != "<org>/<model-repo>" && -n "${HF_REPO:-}" ]] || {
  echo "[error] Set HF_REPO in recipe.env first." >&2
  exit 1
}

echo "Downloading from ${HF_REPO} into ${HF_HOME:-$HOME/.cache/huggingface}/hub..."
hf download "$HF_REPO" "$@"
