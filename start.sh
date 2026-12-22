#!/usr/bin/env bash
# Generic launcher for DGX Spark inference recipes using recipe.env.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

die()  { echo "[error] $*" >&2; exit 1; }
warn() { echo "[warn] $*" >&2; }

usage() {
  cat <<'EOF'
Usage: ./start.sh [options]

Options:
  --dry-run            Print the resolved engine command and exit
  --no-wait            Start detached and return immediately without polling /health
  --follow             Wait until ready, then tail the engine log
  --engine ENGINE      Override ENGINE (hyperflare | llama | sglang)
  --quant QUANT        Override QUANT label
  --port PORT          Override PORT
  --recipe PATH        Path to recipe env file (default: ./recipe.env)
  -h, --help           Show this help
EOF
  exit 0
}

DRY_RUN=false
NO_WAIT=false
FOLLOW=false
RECIPE_PATH="${RECIPE_PATH:-$REPO_ROOT/recipe.env}"
OPT_ENGINE=""
OPT_QUANT=""
OPT_PORT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=true; shift ;;
    --no-wait) NO_WAIT=true; shift ;;
    --follow)  FOLLOW=true; shift ;;
    --engine)  OPT_ENGINE="$2"; shift 2 ;;
    --quant)   OPT_QUANT="$2"; shift 2 ;;
    --port)    OPT_PORT="$2"; shift 2 ;;
    --recipe)  RECIPE_PATH="$2"; shift 2 ;;
    -h|--help) usage ;;
    *) die "Unknown argument: $1 (see --help)" ;;
  esac
done

[[ -f "$RECIPE_PATH" ]] || die "Missing recipe file: $RECIPE_PATH"

# shellcheck disable=SC1090
source "$RECIPE_PATH"

[[ -n "$OPT_ENGINE" ]] && ENGINE="$OPT_ENGINE"
[[ -n "$OPT_QUANT"  ]] && QUANT="$OPT_QUANT"
[[ -n "$OPT_PORT"   ]] && PORT="$OPT_PORT"

HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"
REPO_SLUG="models--${HF_REPO//\//--}"
if [[ -z "${MODEL_DIR:-}" ]]; then
  if [[ -d "${HF_CACHE}/hub/${REPO_SLUG}/snapshots" ]]; then
    MODEL_DIR="$(ls -1dt "${HF_CACHE}/hub/${REPO_SLUG}/snapshots"/* 2>/dev/null | head -n 1 || true)"
  fi
fi

if [[ -n "${MODEL_FILENAME:-}" ]]; then
  if [[ "$MODEL_FILENAME" = /* ]]; then
    MODEL_FILE="$MODEL_FILENAME"
  else
    MODEL_FILE="${MODEL_DIR:-<hf-snapshot>}/${MODEL_FILENAME}"
  fi
else
  MODEL_FILE="${MODEL_DIR:-$HF_REPO}"
fi

DRAFT_PATH=""
if [[ -n "${DRAFT_FILE:-}" && "${DRAFT_FILE}" != "none" ]]; then
  if [[ "$DRAFT_FILE" = /* ]]; then
    DRAFT_PATH="$DRAFT_FILE"
  else
    DRAFT_PATH="${MODEL_DIR:-<hf-snapshot>}/${DRAFT_FILE}"
  fi
fi

MMPROJ_PATH=""
if [[ -n "${MMPROJ_FILE:-}" && "${MMPROJ_FILE}" != "none" ]]; then
  if [[ "$MMPROJ_FILE" = /* ]]; then
    MMPROJ_PATH="$MMPROJ_FILE"
  else
    MMPROJ_PATH="${MODEL_DIR:-<hf-snapshot>}/${MMPROJ_FILE}"
  fi
fi

ENGINE_SCRIPT="${REPO_ROOT}/engines/${ENGINE}.sh"
[[ -x "$ENGINE_SCRIPT" ]] || die "Unsupported or non-executable engine adapter: $ENGINE_SCRIPT"

read -r HOST_TOTAL_B HOST_USED_B HOST_AVAIL_B < <(free -b | awk '/^Mem:/ {print $2, $3, $7}')
HOST_TOTAL_GB="$(awk -v b="$HOST_TOTAL_B" 'BEGIN { printf "%.1f", b/1024/1024/1024 }')"
HOST_USED_GB="$(awk -v b="$HOST_USED_B" 'BEGIN { printf "%.1f", b/1024/1024/1024 }')"
HOST_AVAIL_GB="$(awk -v b="$HOST_AVAIL_B" 'BEGIN { printf "%.1f", b/1024/1024/1024 }')"

echo "── Memory snapshot (DGX Spark unified) ──"
echo "  host:   ${HOST_USED_GB} / ${HOST_TOTAL_GB} GiB used, ${HOST_AVAIL_GB} GiB available"
awk -v a="$HOST_AVAIL_GB" -v m="${MIN_FREE_GIB}" 'BEGIN {
  if (a < m) printf "[warn] MemAvailable (%.1f GiB) < MIN_FREE_GIB (%s GiB)\n", a, m > "/dev/stderr"
}'

echo "── Launch config ──"
echo "  recipe: $RECIPE_PATH"
echo "  engine: $ENGINE"
echo "  quant:  $QUANT"
echo "  model:  $MODEL_FILE"
echo "  draft:  ${DRAFT_PATH:-disabled}"
echo "  mmproj: ${MMPROJ_PATH:-disabled}"
echo "  served: $SERVED_NAME  (http://127.0.0.1:${PORT}/v1)"
echo "  ctx:    $CTX_SIZE  (parallel=$PARALLEL)"

export REPO_ROOT HF_CACHE MODEL_DIR MODEL_FILE DRAFT_PATH MMPROJ_PATH
export ENGINE HF_REPO MODEL_FILENAME QUANT DRAFT_FILE MMPROJ_FILE SERVED_NAME HOST PORT CTX_SIZE PARALLEL START_TIMEOUT MIN_FREE_GIB
export HYPERFLARE_ROOT FLARE_BIN IGNITION_BIN FLARE_CONFIG FLARE_ENTRY FLARE_ENTRY_FILE FLARE_GPUS
export FLARE_PUBLISHER_KEYS FLARE_TRUST_STORE
export IGNITION_MAX_CONCURRENCY IGNITION_AUTOTUNE_EFFORT IGNITION_COMPILE_WORKERS IGNITION_SPEC_METHOD
export IGNITION_MTP_DRAFT_TOKENS IGNITION_SPEC_TOKEN_CAPACITY IGNITION_ONLINE_MXFP8 IGNITION_FORCE_MOE_DECODE_A16
export IGNITION_DRAFT_QUANT IGNITION_EXTRA_ARGS
export FLARE_SCHEDULER_POLICY FLARE_PREFIX_CACHE_MEMORY FLARE_EMBEDDING_STORAGE FLARE_MTP_DRAFT_TOKENS
export FLARE_MTP_ADAPTIVE_VERIFY FLARE_PREFILL_PRIORITY FLARE_COLD_CHECKPOINT_PRIOR FLARE_SPEC_WIDTH_BY_BATCH
export FLARE_DFLASH2_PATH FLARE_EXTRA_ARGS
export LLAMA_BIN_DIR LLAMA_NGL LLAMA_NGL_DRAFT LLAMA_FLASH_ATTN LLAMA_LOAD_MODE LLAMA_BATCH_SIZE LLAMA_UBATCH_SIZE
export LLAMA_CACHE_TYPE_K LLAMA_CACHE_TYPE_V LLAMA_CACHE_TYPE_K_SWA LLAMA_CACHE_TYPE_V_SWA
export LLAMA_CACHE_TYPE_K_DRAFT LLAMA_CACHE_TYPE_V_DRAFT
export LLAMA_SPEC_TYPE LLAMA_SPEC_DRAFT_N_MAX LLAMA_SPEC_DRAFT_N_MIN LLAMA_SPEC_DRAFT_P_MIN LLAMA_SPEC_DRAFT_N_UBATCH
export LLAMA_IMAGE_MAX_TOKENS LLAMA_THREADS LLAMA_THREADS_BATCH LLAMA_CACHE_REUSE LLAMA_FIT
export LLAMA_TEMP LLAMA_TOP_P LLAMA_TOP_K LLAMA_EXTRA_ARGS
export SGLANG_IMAGE SGLANG_CONTAINER SGLANG_MEM_FRACTION SGLANG_KV_DTYPE SGLANG_EXTRA_ARGS

mkdir -p "$REPO_ROOT/logs"

if [[ "$DRY_RUN" == true ]]; then
  exec "$ENGINE_SCRIPT" dry-run
fi

START_TS="$(date +%s.%3N)"
"$ENGINE_SCRIPT" start

if [[ "$NO_WAIT" == true ]]; then
  echo "Started detached (--no-wait)."
  exit 0
fi

echo "Waiting for server readiness on http://127.0.0.1:${PORT} (timeout ${START_TIMEOUT}s)..."
DEADLINE_TS="$(awk -v s="$START_TS" -v t="$START_TIMEOUT" 'BEGIN { printf "%.3f", s + t }')"

while true; do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 || \
     curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    NOW_TS="$(date +%s.%3N)"
    ELAPSED="$(awk -v n="$NOW_TS" -v s="$START_TS" 'BEGIN { printf "%.1f", n - s }')"
    echo "READY in ${ELAPSED}s at http://127.0.0.1:${PORT}/v1"
    break
  fi

  if ! "$ENGINE_SCRIPT" status >/dev/null 2>&1; then
    echo "[error] Engine process exited before becoming ready." >&2
    if [[ "$ENGINE" == "llama" && -f "$REPO_ROOT/logs/llama.log" ]]; then
      echo "--- last 40 lines of logs/llama.log ---" >&2
      tail -n 40 "$REPO_ROOT/logs/llama.log" >&2 || true
    elif [[ "$ENGINE" == "hyperflare" && -f "$REPO_ROOT/logs/hyperflare.log" ]]; then
      echo "--- last 40 lines of logs/hyperflare.log ---" >&2
      tail -n 40 "$REPO_ROOT/logs/hyperflare.log" >&2 || true
    elif [[ "$ENGINE" == "sglang" ]]; then
      echo "--- last 40 lines of docker logs ${SGLANG_CONTAINER} ---" >&2
      docker logs --tail 40 "$SGLANG_CONTAINER" >&2 || true
    fi
    exit 1
  fi

  NOW_TS="$(date +%s.%3N)"
  TIMED_OUT="$(awk -v n="$NOW_TS" -v d="$DEADLINE_TS" 'BEGIN { print (n >= d) ? 1 : 0 }')"
  if [[ "$TIMED_OUT" -eq 1 ]]; then
    echo "[error] Timed out after ${START_TIMEOUT}s waiting for readiness." >&2
    if [[ "$ENGINE" == "llama" && -f "$REPO_ROOT/logs/llama.log" ]]; then
      echo "--- last 40 lines of logs/llama.log ---" >&2
      tail -n 40 "$REPO_ROOT/logs/llama.log" >&2 || true
    fi
    exit 1
  fi
  sleep 0.5
done

if [[ "$FOLLOW" == true ]]; then
  if [[ "$ENGINE" == "llama" ]]; then
    exec tail -n 20 -f "$REPO_ROOT/logs/llama.log"
  elif [[ "$ENGINE" == "hyperflare" ]]; then
    exec tail -n 20 -f "$REPO_ROOT/logs/hyperflare.log"
  elif [[ "$ENGINE" == "sglang" ]]; then
    exec docker logs -f --tail 20 "$SGLANG_CONTAINER"
  fi
fi
