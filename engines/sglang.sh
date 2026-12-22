#!/usr/bin/env bash
# Generic SGLang Docker adapter (supports safetensors directories and supported GGUFs).
set -euo pipefail

ACTION="${1:-start}"
SGLANG_CONTAINER="${SGLANG_CONTAINER:-spark-tune-sglang}"

die()  { echo "[error] $*" >&2; exit 1; }
warn() { echo "[warn] $*" >&2; }

stop_server() {
  if docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx "$SGLANG_CONTAINER"; then
    docker rm -f "$SGLANG_CONTAINER" >/dev/null
    echo "Stopped container ${SGLANG_CONTAINER}."
    return 0
  fi
  echo "SGLang container ${SGLANG_CONTAINER} is not running."
}

status_server() {
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$SGLANG_CONTAINER"; then
    echo "SGLang container ${SGLANG_CONTAINER} running"
    return 0
  fi
  echo "SGLang container ${SGLANG_CONTAINER} not running"
  return 1
}

if [[ "$ACTION" == "stop" ]]; then
  stop_server
  exit 0
elif [[ "$ACTION" == "status" ]]; then
  status_server
  exit $?
fi

HF_CACHE="${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}"
CONTAINER_MODEL_PATH="$MODEL_FILE"
if [[ "$MODEL_FILE" == "${HF_CACHE}"/* ]]; then
  CONTAINER_MODEL_PATH="/root/.cache/huggingface/${MODEL_FILE#${HF_CACHE}/}"
fi

if [[ ! -e "$MODEL_FILE" ]]; then
  [[ "$ACTION" == "dry-run" ]] && warn "Model path not found locally yet: $MODEL_FILE" || die "Missing model path: $MODEL_FILE"
fi

CMD=(
  docker run -d
  --name "$SGLANG_CONTAINER"
  --gpus all
  --ipc=host
  --network=host
  -v "${HF_CACHE}:/root/.cache/huggingface:ro"
  "$SGLANG_IMAGE"
  python3 -m sglang.launch_server
  --model-path "$CONTAINER_MODEL_PATH"
  --served-model-name "$SERVED_NAME"
  --host "$HOST"
  --port "$PORT"
  --context-length "$CTX_SIZE"
  --mem-fraction-static "$SGLANG_MEM_FRACTION"
)

if [[ -n "${SGLANG_KV_DTYPE:-}" && "${SGLANG_KV_DTYPE}" != "auto" ]]; then
  CMD+=(--kv-cache-dtype "$SGLANG_KV_DTYPE")
fi

if [[ -n "${SGLANG_EXTRA_ARGS:-}" ]]; then
  read -r -a EXTRA_ARR <<< "$SGLANG_EXTRA_ARGS"
  CMD+=("${EXTRA_ARR[@]}")
fi

if [[ "$ACTION" == "dry-run" ]]; then
  echo "[dry-run] Would run:"
  printf '  %q ' "${CMD[@]}"
  echo ""
  exit 0
fi

[[ "$ACTION" == "start" ]] || die "Unknown action: $ACTION (expected start|stop|status|dry-run)"

stop_server >/dev/null 2>&1 || true
"${CMD[@]}" >/dev/null
echo "Started SGLang container ${SGLANG_CONTAINER} (image: ${SGLANG_IMAGE})."
