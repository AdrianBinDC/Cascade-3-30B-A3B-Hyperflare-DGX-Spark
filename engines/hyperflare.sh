#!/usr/bin/env bash
# Hyperflare (Ignition build-time + Helios/Flare Rust serve-time) adapter for DGX Spark (GB10 / SM121).
set -euo pipefail

ACTION="${1:-start}"
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PID_FILE="${REPO_ROOT}/logs/hyperflare.pid"
LOG_FILE="${REPO_ROOT}/logs/hyperflare.log"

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
      echo "Stopped hyperflare/flare server (PID $pid)."
      return 0
    fi
    rm -f "$PID_FILE"
  fi
  echo "hyperflare/flare server is not running."
}

status_server() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      echo "hyperflare/flare server running (PID $pid)"
      return 0
    fi
  fi
  echo "hyperflare/flare server not running"
  return 1
}

if [[ "$ACTION" == "stop" ]]; then
  stop_server
  exit 0
elif [[ "$ACTION" == "status" ]]; then
  status_server
  exit $?
fi

# Resolve binaries and paths
HYPERFLARE_ROOT="${HYPERFLARE_ROOT:-$HOME/models/qwen4-35b-a3b-single-spark}"
FLARE_BIN="${FLARE_BIN:-$HYPERFLARE_ROOT/hyperflare/flare-cli/target/release/flare}"
IGNITION_BIN="${IGNITION_BIN:-$HYPERFLARE_ROOT/recipes/.venv/bin/ignition}"
FLARE_CONFIG="${FLARE_CONFIG:-}"
FLARE_ENTRY="${FLARE_ENTRY:-}"
FLARE_GPUS="${FLARE_GPUS:-0}"
FLARE_PUBLISHER_KEYS="${FLARE_PUBLISHER_KEYS:-}"
FLARE_TRUST_STORE="${FLARE_TRUST_STORE:-}"

# Export Helios scheduler env knobs when set
[[ -n "${FLARE_PREFILL_PRIORITY:-}" ]]      && export FLARE_PREFILL_PRIORITY
[[ -n "${FLARE_COLD_CHECKPOINT_PRIOR:-}" ]] && export FLARE_COLD_CHECKPOINT_PRIOR
[[ -n "${FLARE_SPEC_WIDTH_BY_BATCH:-}" ]]   && export FLARE_SPEC_WIDTH_BY_BATCH
[[ -n "${FLARE_DFLASH2_PATH:-}" ]]          && export FLARE_DFLASH2_PATH

# Optional memlock wrapper for SSH/Tailscale sessions where ulimit -l is capped (needed by b12x io_uring)
run_with_memlock() {
  local memlock
  memlock="$(ulimit -l || echo 0)"
  if [[ "$memlock" != "unlimited" ]] && command -v systemd-run >/dev/null 2>&1; then
    local env_args=()
    [[ -n "${FLARE_PREFILL_PRIORITY:-}" ]]      && env_args+=(--setenv="FLARE_PREFILL_PRIORITY=$FLARE_PREFILL_PRIORITY")
    [[ -n "${FLARE_COLD_CHECKPOINT_PRIOR:-}" ]] && env_args+=(--setenv="FLARE_COLD_CHECKPOINT_PRIOR=$FLARE_COLD_CHECKPOINT_PRIOR")
    [[ -n "${FLARE_SPEC_WIDTH_BY_BATCH:-}" ]]   && env_args+=(--setenv="FLARE_SPEC_WIDTH_BY_BATCH=$FLARE_SPEC_WIDTH_BY_BATCH")
    [[ -n "${FLARE_DFLASH2_PATH:-}" ]]          && env_args+=(--setenv="FLARE_DFLASH2_PATH=$FLARE_DFLASH2_PATH")
    systemd-run --user --pipe --wait --collect "${env_args[@]}" "$@"
  else
    "$@"
  fi
}

build_export_cmd() {
  EXPORT_CMD=(
    "$IGNITION_BIN" export "$MODEL_FILE"
    --repo-id "$HF_REPO"
    --gpus "$FLARE_GPUS"
    --max-concurrency "${IGNITION_MAX_CONCURRENCY:-$PARALLEL}"
    --autotune-effort "${IGNITION_AUTOTUNE_EFFORT:-default}"
  )
  [[ -n "$FLARE_CONFIG" ]]                    && EXPORT_CMD+=(--config "$FLARE_CONFIG")
  [[ -n "${IGNITION_COMPILE_WORKERS:-}" ]]    && EXPORT_CMD+=(--compile-workers "$IGNITION_COMPILE_WORKERS")
  [[ -n "${IGNITION_SPEC_METHOD:-}" && "${IGNITION_SPEC_METHOD}" != "none" ]] && \
    EXPORT_CMD+=(--speculative-method "$IGNITION_SPEC_METHOD")
  [[ -n "${IGNITION_MTP_DRAFT_TOKENS:-}" && "${IGNITION_MTP_DRAFT_TOKENS}" != "0" ]] && \
    EXPORT_CMD+=(--mtp-draft-tokens "$IGNITION_MTP_DRAFT_TOKENS")
  [[ -n "${IGNITION_SPEC_TOKEN_CAPACITY:-}" ]] && EXPORT_CMD+=(--speculative-token-capacity "$IGNITION_SPEC_TOKEN_CAPACITY")
  [[ "${IGNITION_ONLINE_MXFP8:-0}" == "1" ]]  && EXPORT_CMD+=(--online-mxfp8)
  [[ "${IGNITION_FORCE_MOE_DECODE_A16:-0}" == "1" ]] && EXPORT_CMD+=(--force-moe-decode-a16)
  [[ -n "${IGNITION_DRAFT_QUANT:-}" ]]        && EXPORT_CMD+=(--draft-head-quantization "$IGNITION_DRAFT_QUANT")
  if [[ -n "${IGNITION_EXTRA_ARGS:-}" ]]; then
    read -r -a EXTRA_EXP <<< "$IGNITION_EXTRA_ARGS"
    EXPORT_CMD+=("${EXTRA_EXP[@]}")
  fi
}

if [[ "$ACTION" == "export" ]]; then
  [[ -x "$IGNITION_BIN" ]] || die "Missing ignition binary: $IGNITION_BIN"
  [[ -e "$MODEL_FILE" ]]   || die "Missing model checkpoint: $MODEL_FILE"
  build_export_cmd
  echo "[export] Running:"
  printf '  %q ' "${EXPORT_CMD[@]}"
  echo ""
  run_with_memlock "${EXPORT_CMD[@]}"
  exit 0
fi

# Resolve runtime core entry for serve-time
CORE_ENTRY="$FLARE_ENTRY"
if [[ -n "${FLARE_ENTRY_FILE:-}" && -f "$FLARE_ENTRY_FILE" ]]; then
  CORE_ENTRY="$(tr -d '[:space:]' < "$FLARE_ENTRY_FILE")"
fi

if [[ ! -x "$FLARE_BIN" ]]; then
  [[ "$ACTION" == "dry-run" ]] && warn "flare binary not found or not executable: $FLARE_BIN" || die "Missing flare binary: $FLARE_BIN"
fi
if [[ -z "$CORE_ENTRY" ]]; then
  [[ "$ACTION" == "dry-run" ]] && warn "FLARE_ENTRY / FLARE_ENTRY_FILE not set yet (run ignition export first)" || die "FLARE_ENTRY or FLARE_ENTRY_FILE is required to serve with Hyperflare"
fi
if [[ -n "$FLARE_CONFIG" && ! -f "$FLARE_CONFIG" ]]; then
  [[ "$ACTION" == "dry-run" ]] && warn "FLARE_CONFIG not found yet: $FLARE_CONFIG" || die "Missing FLARE_CONFIG: $FLARE_CONFIG"
fi

APPROVAL_ARGS=()
if [[ -n "$FLARE_PUBLISHER_KEYS" && -n "$FLARE_TRUST_STORE" && -f "$FLARE_PUBLISHER_KEYS" && -f "$FLARE_TRUST_STORE" && -x "$FLARE_BIN" && -n "$CORE_ENTRY" ]]; then
  INSPECT_JSON="$("$FLARE_BIN" inspect "$CORE_ENTRY" --json --publisher-keys "$FLARE_PUBLISHER_KEYS" --trust-store "$FLARE_TRUST_STORE" 2>/dev/null || true)"
  if [[ -n "$INSPECT_JSON" ]]; then
    read -r FP NS < <(python3 -c '
import json, sys
try:
    c = json.loads(sys.stdin.read())["core"]
    p = c.get("publisher")
    fp = p["fingerprint"] if isinstance(p, dict) else c.get("publisher_fingerprint", "")
    ns = (p.get("namespace") if isinstance(p, dict) else p) or "local-development"
    print(fp, ns)
except Exception:
    print("", "")
' <<< "$INSPECT_JSON")
    if [[ -n "$FP" ]]; then
      APPROVAL_ARGS=(
        --publisher-keys "$FLARE_PUBLISHER_KEYS"
        --trust-store "$FLARE_TRUST_STORE"
        --dangerously-approve-key "$FP"
        --dangerously-accept-publisher "$NS"
      )
    fi
  fi
fi

CMD=(
  "$FLARE_BIN" run "${CORE_ENTRY:-<runtime-core-entry>}"
  --gpus "$FLARE_GPUS"
  --host "$HOST"
  --port "$PORT"
  --no-advertise
)
[[ -n "${SERVED_NAME:-}" ]] && CMD+=(--served-model-name "$SERVED_NAME")
[[ -n "$FLARE_CONFIG" ]] && CMD+=(--config "$FLARE_CONFIG")
[[ ${#APPROVAL_ARGS[@]} -gt 0 ]] && CMD+=("${APPROVAL_ARGS[@]}")
[[ -n "${FLARE_SCHEDULER_POLICY:-}" ]]     && CMD+=(--scheduler-policy "$FLARE_SCHEDULER_POLICY")
[[ -n "${FLARE_PREFIX_CACHE_MEMORY:-}" ]]  && CMD+=(--prefix-cache-memory "$FLARE_PREFIX_CACHE_MEMORY")
[[ -n "${FLARE_EMBEDDING_STORAGE:-}" ]]    && CMD+=(--embedding-table-storage "$FLARE_EMBEDDING_STORAGE")
[[ -n "${FLARE_MTP_DRAFT_TOKENS:-}" && "${FLARE_MTP_DRAFT_TOKENS}" != "0" ]] && \
  CMD+=(--mtp-draft-tokens "$FLARE_MTP_DRAFT_TOKENS")
[[ "${FLARE_MTP_ADAPTIVE_VERIFY:-0}" == "1" ]] && CMD+=(--mtp-adaptive-verification)

if [[ -n "${FLARE_EXTRA_ARGS:-}" ]]; then
  read -r -a EXTRA_ARR <<< "$FLARE_EXTRA_ARGS"
  CMD+=("${EXTRA_ARR[@]}")
fi

if [[ "$ACTION" == "dry-run" ]]; then
  echo "[dry-run] Serve-time (helios/flare) command:"
  printf '  %q ' "${CMD[@]}"
  echo ""
  echo "[dry-run] Helios env knobs:"
  echo "  FLARE_PREFILL_PRIORITY=${FLARE_PREFILL_PRIORITY:-<unset>}"
  echo "  FLARE_COLD_CHECKPOINT_PRIOR=${FLARE_COLD_CHECKPOINT_PRIOR:-<unset>}"
  echo "  FLARE_SPEC_WIDTH_BY_BATCH=${FLARE_SPEC_WIDTH_BY_BATCH:-<unset>}"
  echo "  FLARE_DFLASH2_PATH=${FLARE_DFLASH2_PATH:-<unset>}"
  echo ""
  build_export_cmd
  echo "[dry-run] Build-time (ignition export) command:"
  printf '  %q ' "${EXPORT_CMD[@]}"
  echo ""
  exit 0
fi

[[ "$ACTION" == "start" ]] || die "Unknown action: $ACTION (expected start|stop|status|dry-run|export)"

stop_server >/dev/null 2>&1 || true
mkdir -p "$REPO_ROOT/logs"
: > "$LOG_FILE"

nohup bash -c '
  set -euo pipefail
  source "$1"
  shift
  "$@"
' _ /dev/null "${CMD[@]}" >> "$LOG_FILE" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
echo "Started hyperflare/flare server (PID $PID, log: $LOG_FILE)."
