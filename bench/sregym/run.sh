#!/usr/bin/env bash
# Run SREGym against a local OpenAI-compatible server or hosted API using an
# isolated Kind + Calico cluster without modifying ~/.kube/config.
#
# Usage:
#   # Run sregym-lite (17 problems) against a local OpenAI-compatible server:
#   SREGYM_REPO=/path/to/SREGym SREGYM_BASE_URL=http://127.0.0.1:8090/v1 \
#     ./bench/sregym/run.sh auto my-run
#
#   # Run one or more specific problems:
#   SREGYM_REPO=/path/to/SREGym SREGYM_BASE_URL=http://127.0.0.1:8090/v1 \
#     ./bench/sregym/run.sh auto smoke-s1 network_policy_block
#
#   # Run with an external API model (filtered internet access):
#   SREGYM_REPO=/path/to/SREGym OPENAI_API_KEY=... \
#     ./bench/sregym/run.sh openai/gpt-5 api-run network_policy_block
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
if [[ -n "${SREGYM_RESULTS:-}" ]]; then
  RESULTS_FILE="$SREGYM_RESULTS"
elif [[ -n "${KILN_SREGYM_DIR:-}" ]]; then
  RESULTS_FILE="${KILN_SREGYM_DIR%/}/results.jsonl"
elif [[ -n "${KILN_BENCH_DIR:-}" && -d "${KILN_BENCH_DIR%/}/sregym" ]]; then
  RESULTS_FILE="${KILN_BENCH_DIR%/}/sregym/results.jsonl"
elif [[ -d "$HOME/bench/sregym" ]]; then
  RESULTS_FILE="$HOME/bench/sregym/results.jsonl"
else
  RESULTS_FILE="$HERE/results.jsonl"
fi
mkdir -p "$(dirname "$RESULTS_FILE")"
CACHE_DIR="${SREGYM_CACHE_DIR:-$HOME/.cache/sregym}"
CLUSTER_NAME="${SREGYM_CLUSTER:-sregym-kiln}"
CLUSTER_MODE="${SREGYM_CLUSTER_MODE:-reuse}"   # reuse | fresh | ephemeral | existing
TEARDOWN="${SREGYM_TEARDOWN:-0}"
[[ "$CLUSTER_MODE" == "ephemeral" ]] && TEARDOWN=1

KUBECONFIG_DIR="${SREGYM_KUBECONFIG_DIR:-/tmp/sregym-kiln}"
KUBECONFIG_FILE="${SREGYM_KUBECONFIG:-$KUBECONFIG_DIR/kubeconfig}"

AGENT="${SREGYM_AGENT:-stratus}"
PROFILE="${SREGYM_PROFILE:-svelte}"
SUITE="${SREGYM_SUITE:-sregym-lite}"
STAGES="${SREGYM_STAGES:-diagnosis mitigation}"
TIMEOUT="${SREGYM_TIMEOUT:-1800}"
ATTEMPTS="${SREGYM_ATTEMPTS:-1}"
BASE_URL="${SREGYM_BASE_URL:-}"
JUDGE_MODEL="${SREGYM_JUDGE_MODEL:-}"
JUDGE_BACKEND="${SREGYM_JUDGE_BACKEND:-api}"
MODEL_LABEL_OVERRIDE="${SREGYM_MODEL_LABEL:-}"
SUDO_MODE="${SREGYM_SUDO:-auto}"              # auto | always | never

MODEL_ARG="${1:?usage: $0 <model-id|auto> <run-name> [problem1 problem2 ...]}"
RUN_NAME="${2:?usage: $0 <model-id|auto> <run-name> [problem1 problem2 ...]}"
shift 2
PROBLEMS=("$@")

# Locate SREGym repository checkout
REPO="${SREGYM_REPO:-}"
if [[ -z "$REPO" ]]; then
  for cand in "$PWD/SREGym" "$HERE/../../../SREGym" "$HOME/SREGym"; do
    if [[ -f "$cand/main.py" && -f "$cand/kind/setup_kind_cluster.sh" ]]; then
      REPO=$(cd "$cand" && pwd)
      break
    fi
  done
fi
if [[ -z "$REPO" || ! -f "$REPO/main.py" ]]; then
  echo "Set SREGYM_REPO to your SREGym checkout (missing main.py)." >&2
  exit 2
fi
REPO=$(cd "$REPO" && pwd)
RESULTS_ROOT="$REPO/results"
OUT_ROOT="${SREGYM_OUT_ROOT:-$RESULTS_ROOT}"

PYTHON_BIN="${SREGYM_PYTHON:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x "$REPO/.venv/bin/python" ]]; then
    PYTHON_BIN="$REPO/.venv/bin/python"
  else
    PYTHON_BIN=$(command -v python3 || true)
  fi
fi
[[ -n "$PYTHON_BIN" && -x "$PYTHON_BIN" ]] || { echo "Python interpreter not found (set SREGYM_PYTHON)." >&2; exit 2; }

# Determine whether Docker / Kind needs sudo -n
USE_SUDO=0
case "$SUDO_MODE" in
  always) USE_SUDO=1 ;;
  never) USE_SUDO=0 ;;
  auto)
    if ! docker info >/dev/null 2>&1; then
      if sudo -n true 2>/dev/null; then
        USE_SUDO=1
      else
        echo "Docker daemon requires privileges and passwordless sudo is unavailable." >&2
        exit 2
      fi
    fi
    ;;
  *)
    echo "Invalid SREGYM_SUDO=$SUDO_MODE (expected auto, always, or never)." >&2
    exit 2
    ;;
esac

# Resolve model ID and API routing
if [[ "$MODEL_ARG" == "auto" ]]; then
  [[ -n "$BASE_URL" ]] || BASE_URL="http://127.0.0.1:8090/v1"
  DETECTED_ID=$(curl -sf -m 5 "$BASE_URL/models" | python3 -c '
import json, sys
d = json.load(sys.stdin)
items = d.get("data") or d.get("models") or []
print(items[0].get("id", "") if items else "")
' 2>/dev/null || true)
  [[ -n "$DETECTED_ID" ]] || { echo "No model responding at $BASE_URL/models" >&2; exit 1; }
  LITELLM_MODEL="openai/${DETECTED_ID}"
  MODEL_LABEL="${MODEL_LABEL_OVERRIDE:-$DETECTED_ID}"
else
  if [[ -n "$BASE_URL" && "$MODEL_ARG" != */* ]]; then
    LITELLM_MODEL="openai/${MODEL_ARG}"
  else
    LITELLM_MODEL="$MODEL_ARG"
  fi
  MODEL_LABEL="${MODEL_LABEL_OVERRIDE:-${MODEL_ARG#openai/}}"
fi

if [[ -n "${SREGYM_INTERNET_ACCESS:-}" ]]; then
  INTERNET_ACCESS="$SREGYM_INTERNET_ACCESS"
elif [[ -n "$BASE_URL" ]]; then
  INTERNET_ACCESS="open"
else
  INTERNET_ACCESS="filtered"
fi

# Build sanitized environment list passed to SREGym (and sudo if needed)
LOCAL_BIN="$HOME/.local/bin"
RUN_PATH="$LOCAL_BIN:$PATH"
ENV_ARGS=(
  "PATH=$RUN_PATH"
  "KUBECONFIG=$KUBECONFIG_FILE"
  "SREGYM_CACHE_DIR=$CACHE_DIR"
  "KIND_CLUSTER_NAME=$CLUSTER_NAME"
)
if [[ -n "$BASE_URL" ]]; then
  API_KEY_VAL="${SREGYM_API_KEY:-${AGENT_API_KEY:-dummy}}"
  ENV_ARGS+=(
    "AGENT_API_BASE=$BASE_URL"
    "AGENT_API_KEY=$API_KEY_VAL"
    "OPENAI_API_BASE=$BASE_URL"
    "OPENAI_API_KEY=$API_KEY_VAL"
  )
else
  for k in AGENT_API_BASE AGENT_API_KEY OPENAI_API_BASE OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY; do
    [[ -n "${!k:-}" ]] && ENV_ARGS+=("$k=${!k}")
  done
fi
if [[ -n "${SREGYM_JUDGE_BASE_URL:-}" ]]; then
  ENV_ARGS+=("JUDGE_API_BASE=${SREGYM_JUDGE_BASE_URL}")
elif [[ -n "${JUDGE_API_BASE:-}" ]]; then
  ENV_ARGS+=("JUDGE_API_BASE=${JUDGE_API_BASE}")
fi
if [[ -n "${SREGYM_JUDGE_API_KEY:-}" ]]; then
  ENV_ARGS+=("JUDGE_API_KEY=${SREGYM_JUDGE_API_KEY}")
elif [[ -n "${JUDGE_API_KEY:-}" ]]; then
  ENV_ARGS+=("JUDGE_API_KEY=${JUDGE_API_KEY}")
fi

run_priv() {
  if [[ "$USE_SUDO" -eq 1 ]]; then
    sudo -n env "${ENV_ARGS[@]}" "$@"
  else
    env "${ENV_ARGS[@]}" "$@"
  fi
}

cleanup_cluster() {
  if [[ "$TEARDOWN" -eq 1 && "$CLUSTER_MODE" != "existing" ]]; then
    echo "==> Deleting isolated Kind cluster: $CLUSTER_NAME"
    run_priv kind delete cluster --name "$CLUSTER_NAME" >/dev/null 2>&1 || true
  fi
}
trap cleanup_cluster EXIT

mkdir -p "$CACHE_DIR" "$RESULTS_ROOT" "$OUT_ROOT"

# Prepare isolated kubeconfig directory (never touch ~/.kube/config)
# Root-owned directory under /tmp avoids Linux fs.protected_regular=2 EACCES when sudo writes kubeconfig.
if [[ "$CLUSTER_MODE" != "existing" ]]; then
  if [[ "$USE_SUDO" -eq 1 ]]; then
    sudo -n install -d -m 0755 -o root -g root "$KUBECONFIG_DIR"
  else
    mkdir -p "$KUBECONFIG_DIR"
    chmod 0700 "$KUBECONFIG_DIR"
  fi

  HAS_CLUSTER=0
  if run_priv kind get clusters 2>/dev/null | grep -Fxq "$CLUSTER_NAME"; then
    HAS_CLUSTER=1
  fi

  if [[ "$HAS_CLUSTER" -eq 1 && ( "$CLUSTER_MODE" == "fresh" || "$CLUSTER_MODE" == "ephemeral" ) ]]; then
    echo "==> Recreating isolated Kind cluster: $CLUSTER_NAME"
    run_priv kind delete cluster --name "$CLUSTER_NAME"
    HAS_CLUSTER=0
  fi

  if [[ "$HAS_CLUSTER" -eq 0 ]]; then
    echo "==> Creating isolated 4-node Kind + Calico cluster: $CLUSTER_NAME (kubeconfig=$KUBECONFIG_FILE)"
    (cd "$REPO" && run_priv bash "$REPO/kind/setup_kind_cluster.sh")
  else
    echo "==> Reusing isolated Kind cluster: $CLUSTER_NAME (kubeconfig=$KUBECONFIG_FILE)"
    run_priv kind export kubeconfig --name "$CLUSTER_NAME" --kubeconfig "$KUBECONFIG_FILE"
  fi
  if [[ "$USE_SUDO" -eq 1 ]]; then
    sudo -n chmod 0644 "$KUBECONFIG_FILE" 2>/dev/null || true
  fi
fi

# Build SREGym main.py base arguments
read -r -a STAGE_ARR <<< "$STAGES"
BASE_CMD=(
  "$PYTHON_BIN" "$REPO/main.py"
  --agent "$AGENT"
  --model "$LITELLM_MODEL"
  --profile "$PROFILE"
  --internet-access "$INTERNET_ACCESS"
  --judge-backend "$JUDGE_BACKEND"
  --n-attempts "$ATTEMPTS"
  --agent-timeout "$TIMEOUT"
  --stages "${STAGE_ARR[@]}"
)
if [[ -n "$JUDGE_MODEL" ]]; then
  BASE_CMD+=(--judge-model "$JUDGE_MODEL")
fi
if [[ -n "${SREGYM_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${SREGYM_EXTRA_ARGS})
  BASE_CMD+=("${EXTRA_ARR[@]}")
fi

run_one_invocation() {
  local extra_args=("$@")
  local before_list after_dir rc
  before_list=$(mktemp)
  find "$RESULTS_ROOT" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | sort > "$before_list"

  echo ""
  echo "=== [SREGym | ${MODEL_LABEL} | ${RUN_NAME} | profile=${PROFILE} | agent=${AGENT}] ==="
  (cd "$REPO" && run_priv "${BASE_CMD[@]}" "${extra_args[@]}")
  rc=$?

  after_dir=$(comm -13 "$before_list" <(find "$RESULTS_ROOT" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | sort) | tail -n 1 || true)
  rm -f "$before_list"

  if [[ -n "$after_dir" && -d "$RESULTS_ROOT/$after_dir" ]]; then
    if [[ "$USE_SUDO" -eq 1 ]]; then
      sudo -n chown -R "$(id -u):$(id -g)" "$RESULTS_ROOT/$after_dir" 2>/dev/null || true
      sudo -n chmod -R a+rX "$RESULTS_ROOT/$after_dir" 2>/dev/null || true
    fi
    if [[ "$OUT_ROOT" != "$RESULTS_ROOT" ]]; then
      ln -sfn "$RESULTS_ROOT/$after_dir" "$OUT_ROOT/$after_dir" 2>/dev/null || true
    fi
    python3 "$HERE/report.py" --ingest "$RESULTS_ROOT/$after_dir" \
      --run "$RUN_NAME" --model "$MODEL_LABEL" --out "$RESULTS_FILE" || true
  fi
  return "$rc"
}

OVERALL_RC=0
if [[ ${#PROBLEMS[@]} -eq 0 ]]; then
  run_one_invocation --suite "$SUITE" || OVERALL_RC=$?
else
  for P in "${PROBLEMS[@]}"; do
    run_one_invocation --problem "$P" || OVERALL_RC=$?
  done
fi

echo ""
echo "=== DONE [SREGym | ${MODEL_LABEL} | ${RUN_NAME}] (exit=${OVERALL_RC}) ==="
exit "$OVERALL_RC"
