#!/usr/bin/env bash
# Generic llama.cpp server adapter for DGX Spark.
set -euo pipefail

ACTION="${1:-start}"
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PID_FILE="${REPO_ROOT}/logs/llama.pid"
LOG_FILE="${REPO_ROOT}/logs/llama.log"

die()  { echo "[error] $*" >&2; exit 1; }
warn() { echo "[warn] $*" >&2; }

stop_server() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 40); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.25
      done
      kill -9 "$pid" 2>/dev/null || true
      rm -f "$PID_FILE"
      echo "Stopped llama-server (PID $pid)."
      return 0
    fi
    rm -f "$PID_FILE"
  fi
  echo "llama-server is not running."
}

status_server() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      echo "llama-server running (PID $pid)"
      return 0
    fi
  fi
  echo "llama-server not running"
  return 1
}

if [[ "$ACTION" == "stop" ]]; then
  stop_server
  exit 0
elif [[ "$ACTION" == "status" ]]; then
  status_server
  exit $?
fi

SERVER_BIN="${LLAMA_BIN_DIR}/llama-server"

if [[ ! -x "$SERVER_BIN" ]]; then
  [[ "$ACTION" == "dry-run" ]] && warn "Binary not found or not executable: $SERVER_BIN" || die "Missing llama-server binary: $SERVER_BIN"
fi

if [[ ! -f "$MODEL_FILE" ]]; then
  [[ "$ACTION" == "dry-run" ]] && warn "Model file not found yet: $MODEL_FILE" || die "Missing GGUF model: $MODEL_FILE (set MODEL_FILENAME in recipe.env)"
fi

if [[ -n "${MMPROJ_PATH:-}" && ! -f "$MMPROJ_PATH" ]]; then
  [[ "$ACTION" == "dry-run" ]] && warn "mmproj file not found yet: $MMPROJ_PATH" || die "Missing mmproj GGUF: $MMPROJ_PATH"
fi

USE_SPEC=false
if [[ -n "${LLAMA_SPEC_TYPE:-}" && "${LLAMA_SPEC_TYPE}" != "none" && -n "${DRAFT_PATH:-}" ]]; then
  USE_SPEC=true
  if [[ ! -f "$DRAFT_PATH" ]]; then
    [[ "$ACTION" == "dry-run" ]] && warn "Draft file not found yet: $DRAFT_PATH" || die "Missing draft GGUF: $DRAFT_PATH"
  fi
fi

CMD=(
  "$SERVER_BIN"
  -m "$MODEL_FILE"
  --alias "$SERVED_NAME"
  --host "$HOST"
  --port "$PORT"
  -c "$CTX_SIZE"
  -np "$PARALLEL"
  -ngl "$LLAMA_NGL"
  -fa "$LLAMA_FLASH_ATTN"
  -lm "$LLAMA_LOAD_MODE"
  -b "$LLAMA_BATCH_SIZE"
  -ub "$LLAMA_UBATCH_SIZE"
  -fit "$LLAMA_FIT"
  -ctk "$LLAMA_CACHE_TYPE_K"
  -ctv "$LLAMA_CACHE_TYPE_V"
  --jinja
  --metrics
  --slots
  --temp "$LLAMA_TEMP"
  --top-p "$LLAMA_TOP_P"
  --top-k "$LLAMA_TOP_K"
)

[[ -n "${LLAMA_CACHE_TYPE_K_SWA:-}" ]] && CMD+=(--cache-type-k-swa "$LLAMA_CACHE_TYPE_K_SWA")
[[ -n "${LLAMA_CACHE_TYPE_V_SWA:-}" ]] && CMD+=(--cache-type-v-swa "$LLAMA_CACHE_TYPE_V_SWA")

if [[ "${LLAMA_CACHE_REUSE:-0}" -gt 0 ]] 2>/dev/null; then
  CMD+=(--cache-reuse "$LLAMA_CACHE_REUSE")
fi
[[ -n "${LLAMA_THREADS:-}"       ]] && CMD+=(-t "$LLAMA_THREADS")
[[ -n "${LLAMA_THREADS_BATCH:-}" ]] && CMD+=(-tb "$LLAMA_THREADS_BATCH")

if [[ -n "${MMPROJ_PATH:-}" ]]; then
  CMD+=(--mmproj "$MMPROJ_PATH" --image-max-tokens "$LLAMA_IMAGE_MAX_TOKENS")
fi

if [[ "$USE_SPEC" == true ]]; then
  CMD+=(
    --model-draft "$DRAFT_PATH"
    --spec-type "$LLAMA_SPEC_TYPE"
    --spec-draft-n-max "$LLAMA_SPEC_DRAFT_N_MAX"
    -ngld "$LLAMA_NGL_DRAFT"
  )
  [[ -n "${LLAMA_CACHE_TYPE_K_DRAFT:-}"  ]] && CMD+=(-ctkd "$LLAMA_CACHE_TYPE_K_DRAFT")
  [[ -n "${LLAMA_CACHE_TYPE_V_DRAFT:-}"  ]] && CMD+=(-ctvd "$LLAMA_CACHE_TYPE_V_DRAFT")
  [[ -n "${LLAMA_SPEC_DRAFT_N_MIN:-}"    ]] && CMD+=(--spec-draft-n-min "$LLAMA_SPEC_DRAFT_N_MIN")
  [[ -n "${LLAMA_SPEC_DRAFT_P_MIN:-}"    ]] && CMD+=(--spec-draft-p-min "$LLAMA_SPEC_DRAFT_P_MIN")
  [[ -n "${LLAMA_SPEC_DRAFT_N_UBATCH:-}" ]] && CMD+=(--spec-draft-n-ubatch "$LLAMA_SPEC_DRAFT_N_UBATCH")
fi

if [[ -n "${LLAMA_EXTRA_ARGS:-}" ]]; then
  read -r -a EXTRA_ARR <<< "$LLAMA_EXTRA_ARGS"
  CMD+=("${EXTRA_ARR[@]}")
fi

LLAMA_LD="${LLAMA_BIN_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ "$ACTION" == "dry-run" ]]; then
  echo "[dry-run] Would run:"
  printf '  LD_LIBRARY_PATH=%q ' "$LLAMA_LD"
  printf '%q ' "${CMD[@]}"
  echo ""
  exit 0
fi

[[ "$ACTION" == "start" ]] || die "Unknown action: $ACTION (expected start|stop|status|dry-run)"

if ss -ltn 2>/dev/null | awk -v p=":${PORT}" '$4 ~ p"$" {found=1} END {exit !found}'; then
  die "Port ${PORT} is already in use."
fi

stop_server >/dev/null 2>&1 || true
mkdir -p "${REPO_ROOT}/logs"
: > "$LOG_FILE"

LD_LIBRARY_PATH="$LLAMA_LD" \
  nohup "${CMD[@]}" >>"$LOG_FILE" 2>&1 </dev/null &
SERVER_PID=$!
echo "$SERVER_PID" > "$PID_FILE"
echo "Started llama-server (PID $SERVER_PID), log: $LOG_FILE"
