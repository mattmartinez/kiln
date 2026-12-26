#!/usr/bin/env bash
# Run the air-gapped swe26 real-OSS frontier benchmark suite via `omp`.
#
# Cross-platform:
#   - Linux: systemd-run (IPAddressDeny=any, IPAddressAllow=localhost, 8G RAM) + bwrap
#   - macOS: Seatbelt sandbox-exec (localhost-only network) + isolated HOME/XDG
#
# Usage:
#   # Local OpenAI-compatible server (auto-detects model ID and context window):
#   SWE26_BASE_URL=http://127.0.0.1:8090/v1 ./bench/swe26/run.sh auto my-run [task1 ...]
#   SWE26_BASE_URL=http://127.0.0.1:8090/v1 ./bench/swe26/run.sh my-model my-run [task1 ...]
#
#   # Custom omp models.yml router config:
#   SWE26_MODELS_YML=/path/to/models.yml SWE26_PROVIDER=local-router ./bench/swe26/run.sh my-model my-run [task1 ...]
#
#   # Air-gapped Anthropic frontier baseline (localhost-only /v1/messages proxy):
#   SWE26_API_KEY_FILE=/path/to/anthropic_key ./bench/swe26/run.sh anthropic/claude-fable-5-2 my-run [task1 ...]
set -uo pipefail

OS=$(uname -s)
HERE=$(cd "$(dirname "$0")" && pwd)
CACHE="${SWE26_CACHE:-$HOME/.cache/swe26}"
TASKS_ROOT="$CACHE/tasks"
OUT_ROOT="${SWE26_OUT_ROOT:-$HOME/.local/state/llm-eval/swe26}"
if [[ -n "${SWE26_RESULTS:-}" ]]; then
  RESULTS_FILE="$SWE26_RESULTS"
elif [[ -n "${KILN_SWE26_DIR:-}" ]]; then
  RESULTS_FILE="${KILN_SWE26_DIR%/}/results.jsonl"
elif [[ -n "${KILN_BENCH_DIR:-}" && -d "${KILN_BENCH_DIR%/}/swe26" ]]; then
  RESULTS_FILE="${KILN_BENCH_DIR%/}/swe26/results.jsonl"
elif [[ -d "$HOME/bench/swe26" ]]; then
  RESULTS_FILE="$HOME/bench/swe26/results.jsonl"
else
  RESULTS_FILE="$HERE/results.jsonl"
fi
mkdir -p "$(dirname "$RESULTS_FILE")"
MODELS_YML="${SWE26_MODELS_YML:-}"
NATIVES="$HOME/.local/state/omp-sandbox/natives"

MODEL_ARG="${1:?usage: $0 <model-id|auto|anthropic/...> <run-name> [task1 task2 ...]}"
RUN_NAME="${2:?usage: $0 <model-id|auto|anthropic/...> <run-name> [task1 task2 ...]}"
shift 2

LIMIT="${SWE26_LIMIT:-1200}"
THINKING="${SWE26_THINKING:-high}"
THINKING_OPT="${SWE26_THINKING:-}"
MAX_COST="${SWE26_MAX_COST:-7.00}"
TOOLS="${SWE26_TOOLS:-read,edit,write,bash,grep,glob,todo}"
BASE_URL="${SWE26_BASE_URL:-}"
CTX_OVERRIDE="${SWE26_CTX:-}"
MAX_TOKENS="${SWE26_MAX_TOKENS:-32768}"
COST_IN="${SWE26_COST_IN:-0}"
COST_OUT="${SWE26_COST_OUT:-0}"
COST_CACHE_READ="${SWE26_COST_CACHE_READ:-0}"
COST_CACHE_WRITE="${SWE26_COST_CACHE_WRITE:-0}"
MODEL_LABEL_OVERRIDE="${SWE26_MODEL_LABEL:-}"
MAC_SANDBOX="${SWE26_MAC_SANDBOX:-1}"

OMP_CMD=$(command -v omp || true)
[[ -n "$OMP_CMD" ]] || { echo "omp binary not found in PATH" >&2; exit 2; }
OMP_BIN=$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$OMP_CMD")
OMP_DIR=$(dirname "$OMP_BIN")
OMP_VER=$("$OMP_BIN" --version 2>/dev/null | sed -n 's|^omp/||p' | head -n 1 || true)

TASKS=()
if [[ $# -gt 0 ]]; then
  TASKS=("$@")
else
  while IFS= read -r line; do
    [[ -n "$line" ]] && TASKS+=("$line")
  done < <(python3 -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["core_tasks"]))' "$HERE/manifest.json")
fi

# Verify tasks are built
for T in "${TASKS[@]}"; do
  if [[ ! -d "$TASKS_ROOT/$T/project" || ! -f "$TASKS_ROOT/$T/check/check.py" ]]; then
    echo "Task $T not built in $TASKS_ROOT. Run: python3 $HERE/build.py" >&2
    exit 2
  fi
done

IS_ANTHROPIC=0
PROXY_PID=""
PORT_FILE=""
PROXY_PORT=""
DETECTED_CTX=""
KILN_RUN=""
FINISHED=0

cleanup() {
  local rc=$?
  if [[ -n "$KILN_RUN" ]]; then
    # When this script is killed, bash gives this trap a 0. Only the last line of the script means the run finished.
    if [[ "$rc" -eq 0 && "$FINISHED" -eq 0 ]]; then
      kiln end "$KILN_RUN" --status stopped || true
    else
      kiln end "$KILN_RUN" --exit "$rc" || true
    fi
  fi
  [[ -n "$PROXY_PID" ]] && kill "$PROXY_PID" 2>/dev/null || true
  [[ -n "$PORT_FILE" ]] && rm -f "$PORT_FILE"
}
trap cleanup EXIT

if [[ "$MODEL_ARG" == anthropic/* ]]; then
  IS_ANTHROPIC=1
  KEY_FILE="${SWE26_API_KEY_FILE:-}"
  if [[ -z "$KEY_FILE" || ! -r "$KEY_FILE" ]]; then
    echo "Set SWE26_API_KEY_FILE to a readable Anthropic API key file for $MODEL_ARG" >&2
    exit 2
  fi
  MODEL_LABEL="${MODEL_ARG#anthropic/}-${THINKING}"
  PORT_FILE=$(mktemp)
  mkdir -p "$OUT_ROOT"
  python3 "$HERE/anthropic_local_proxy.py" "$KEY_FILE" "$PORT_FILE" "$OUT_ROOT/proxy-${RUN_NAME}.log" &
  PROXY_PID=$!
  for _ in $(seq 1 50); do [[ -s "$PORT_FILE" ]] && break; sleep 0.1; done
  PROXY_PORT=$(cat "$PORT_FILE")
  [[ "$PROXY_PORT" =~ ^[0-9]+$ ]] || { echo "Anthropic air-gap proxy failed to start" >&2; exit 1; }
  echo "Anthropic air-gap proxy listening on 127.0.0.1:$PROXY_PORT (pid $PROXY_PID)"
else
  if [[ "$MODEL_ARG" == "auto" ]]; then
    if [[ -z "$BASE_URL" ]]; then
      if [[ "$OS" == "Darwin" ]]; then
        BASE_URL="http://127.0.0.1:11436/v1"
      else
        BASE_URL="http://127.0.0.1:8090/v1"
      fi
    fi
    PROBE=$(curl -sf -m 5 "$BASE_URL/models" | python3 -c '
import json, sys
d = json.load(sys.stdin)
items = d.get("data") or d.get("models") or []
if not items:
    sys.exit(0)
it = items[0]
mid = it.get("id") or ""
ctx = (it.get("meta") or {}).get("n_ctx") or it.get("context_length") or it.get("max_model_len") or ""
print(f"{mid}\t{ctx}")
' 2>/dev/null || true)
    MODEL_ID="${PROBE%%	*}"
    DETECTED_CTX="${PROBE#*	}"
    [[ "$DETECTED_CTX" == "$PROBE" ]] && DETECTED_CTX=""
    [[ -n "$MODEL_ID" ]] || { echo "No model responding at $BASE_URL/models" >&2; exit 1; }
  else
    MODEL_ID="$MODEL_ARG"
    if [[ -n "$BASE_URL" ]]; then
      DETECTED_CTX=$(curl -sf -m 5 "$BASE_URL/models" | python3 -c '
import json, sys
want = sys.argv[1]
d = json.load(sys.stdin)
for it in (d.get("data") or d.get("models") or []):
    if it.get("id") == want:
        ctx = (it.get("meta") or {}).get("n_ctx") or it.get("context_length") or it.get("max_model_len") or ""
        print(ctx)
        break
' "$MODEL_ID" 2>/dev/null || true)
    fi
  fi
  MODEL_LABEL="${MODEL_LABEL_OVERRIDE:-$MODEL_ID}"
fi

CTX="${CTX_OVERRIDE:-${DETECTED_CTX:-262144}}"
[[ "$CTX" =~ ^[0-9]+$ ]] || CTX=262144
COMPACT_THRESHOLD=$(( CTX * 76 / 100 ))
SLUG=$(echo "$MODEL_LABEL" | tr '/: ' '---')
RUN_DIR="$OUT_ROOT/${SLUG}_${RUN_NAME}"
# The level that is really passed on. Empty means the model's own default.
[[ "$IS_ANTHROPIC" -eq 1 ]] && THINKING_USED="$THINKING" || THINKING_USED="$THINKING_OPT"

# Record this run for KILN when its `kiln` command is installed. The exam runs the same without it.
if command -v kiln >/dev/null 2>&1; then
  KILN_ARGS=(--kind exam --exam swe26 --name "$RUN_NAME" --model "$MODEL_LABEL" --source run.sh --pid $$
    --results "$RESULTS_FILE" --out-dir "$RUN_DIR"
    --setting "model_id=${MODEL_ID:-$MODEL_ARG}" --setting "thinking=$THINKING_USED" --setting "context=$CTX"
    --setting "time_limit_s=$LIMIT" --setting "extra_prompt=${SWE26_EXTRA_PROMPT:-}" --setting "omp_version=$OMP_VER")
  for T in "${TASKS[@]}"; do KILN_ARGS+=(--task "$T"); done
  if [[ "$IS_ANTHROPIC" -eq 1 ]]; then
    KILN_ARGS+=(--engine anthropic)
  elif [[ -n "$BASE_URL" ]]; then
    KILN_ARGS+=(--base-url "$BASE_URL")
  else
    KILN_ARGS+=(--models-yml "$MODELS_YML")
  fi
  KILN_RUN=$(kiln start "${KILN_ARGS[@]}") || KILN_RUN=""
fi

run_with_timeout() {
  local secs="$1"
  shift
  if command -v timeout >/dev/null 2>&1; then
    timeout "$secs" "$@"
  elif command -v gtimeout >/dev/null 2>&1; then
    gtimeout "$secs" "$@"
  else
    python3 -c '
import subprocess, sys
lim = int(sys.argv[1])
try:
    p = subprocess.run(sys.argv[2:], timeout=lim)
    sys.exit(p.returncode)
except subprocess.TimeoutExpired:
    sys.exit(124)
' "$secs" "$@"
  fi
}

for TASK in "${TASKS[@]}"; do
  WORKDIR="$RUN_DIR/${TASK}"
  [[ -e "$WORKDIR" ]] && { echo "$WORKDIR already exists -- choose a new run name" >&2; exit 1; }
  mkdir -p "$WORKDIR"

  dir="$WORKDIR/proj"
  state="$WORKDIR/state"
  agent="$state/home/.omp/agent"
  mkdir -p "$agent" "$state/home/.omp/sessions" \
    "$state/home/.xdg/config" "$state/home/.xdg/cache" \
    "$state/home/.xdg/data" "$state/home/.xdg/state" "$NATIVES"
  chmod 700 "$state"

  OMP_EXTRA_ENV=()
  OMP_MODEL_ARGS=()
  if [[ "$IS_ANTHROPIC" -eq 1 ]]; then
    cat > "$agent/config.yml" <<EOF
setupVersion: 3
dev:
  autoqaConsent: denied
EOF
    OMP_EXTRA_ENV=(
      "ANTHROPIC_BASE_URL=http://127.0.0.1:${PROXY_PORT}"
      "ANTHROPIC_API_KEY=sk-ant-sandbox-proxy"
    )
    OMP_MODEL_ARGS=(--model "$MODEL_ARG" --thinking "$THINKING" --max-cost "$MAX_COST")
  else
    if [[ -n "$BASE_URL" ]]; then
      API_KEY_VAL="${SWE26_API_KEY:-none}"
      THINKING_YAML=""
      if [[ -n "$THINKING_OPT" ]]; then
        THINKING_YAML=$'        thinking:\n          mode: effort\n          efforts: [low, medium, high, xhigh, max]'
      fi
      cat > "$agent/models.yml" <<EOF
providers:
  local-openai:
    baseUrl: ${BASE_URL}
    apiKey: ${API_KEY_VAL}
    api: openai-completions
    models:
      - id: ${MODEL_ID}
        name: ${MODEL_ID}
        reasoning: true
${THINKING_YAML}
        input: [text]
        cost: { input: ${COST_IN}, output: ${COST_OUT}, cacheRead: ${COST_CACHE_READ}, cacheWrite: ${COST_CACHE_WRITE} }
        contextWindow: ${CTX}
        maxTokens: ${MAX_TOKENS}
EOF
      chmod 600 "$agent/models.yml"
      PROVIDER_MODEL="local-openai/${MODEL_ID}"
    else
      [[ -n "$MODELS_YML" && -r "$MODELS_YML" ]] || { echo "Set SWE26_BASE_URL (or readable SWE26_MODELS_YML) for $MODEL_ID" >&2; exit 2; }
      install -m600 "$MODELS_YML" "$agent/models.yml"
      PROVIDER_MODEL="${SWE26_PROVIDER:-local-router}/${MODEL_ID}"
    fi
    cat > "$agent/config.yml" <<EOF
setupVersion: 3
dev:
  autoqaConsent: denied
modelRoles:
  default: ${PROVIDER_MODEL}
compaction:
  thresholdTokens: ${COMPACT_THRESHOLD}
EOF
    OMP_MODEL_ARGS=(--model "$PROVIDER_MODEL")
    if [[ -n "$THINKING_OPT" ]]; then
      OMP_MODEL_ARGS+=(--thinking "$THINKING_OPT")
    fi
    if [[ "$COST_IN" != "0" || "$COST_OUT" != "0" ]]; then
      OMP_MODEL_ARGS+=(--max-cost "$MAX_COST")
    fi
  fi
  printf '%s\n' "$OMP_VER" > "$agent/last-changelog-version"

  cp -a "$TASKS_ROOT/$TASK/project" "$dir"
  prompt=$(cat "$dir/TASK.md")
  if [[ -n "${SWE26_EXTRA_PROMPT:-}" ]]; then
    prompt="${prompt}"$'\n\n'"${SWE26_EXTRA_PROMPT}"
  fi

  echo ""
  echo "=== [${MODEL_LABEL} | ${RUN_NAME}] Running ${TASK} (limit=${LIMIT}s, ctx=${CTX}, os=${OS}) ==="
  t0=$(date +%s)

  if [[ "$OS" == "Linux" ]]; then
    BWRAP_EXTRA=()
    if [[ ${#OMP_EXTRA_ENV[@]} -gt 0 ]]; then
      for kv in "${OMP_EXTRA_ENV[@]}"; do
        BWRAP_EXTRA+=(--setenv "${kv%%=*}" "${kv#*=}")
      done
    fi
    run_with_timeout "$LIMIT" sudo systemd-run --quiet --pipe --wait --collect --same-dir --expand-environment=no \
      --uid="$(id -u)" --gid="$(id -g)" \
      -p IPAddressDeny=any -p IPAddressAllow=localhost \
      -p MemoryMax=8G -p MemorySwapMax=0 -p TasksMax=512 -p NoNewPrivileges=yes \
      -- bwrap --unshare-all --share-net --die-with-parent \
        --ro-bind /usr /usr --ro-bind /etc /etc \
        --symlink usr/bin /bin --symlink usr/bin /sbin --symlink usr/lib /lib --symlink usr/lib /lib64 \
        --proc /proc --dev /dev --tmpfs /tmp --tmpfs /run \
        --tmpfs "$HOME" \
        --ro-bind "$OMP_DIR" "$OMP_DIR" \
        --bind "$state/home/.omp" "$HOME/.omp" \
        --bind "$state/home/.xdg" "$HOME/.xdg" \
        --bind "$NATIVES" "$HOME/.omp-natives" \
        --bind "$dir" "$dir" \
        --chdir "$dir" --clearenv \
        --setenv HOME "$HOME" --setenv USER "$USER" --setenv TERM "xterm-256color" \
        --setenv LANG "C.UTF-8" --setenv PATH "$OMP_DIR:/usr/bin" \
        --setenv XDG_CONFIG_HOME "$HOME/.xdg/config" --setenv XDG_CACHE_HOME "$HOME/.xdg/cache" \
        --setenv XDG_DATA_HOME "$HOME/.xdg/data" --setenv XDG_STATE_HOME "$HOME/.xdg/state" \
        --setenv PI_NATIVES_DIR "$HOME/.omp-natives" \
        --setenv OMP_SANDBOX_JAIL 1 \
        ${BWRAP_EXTRA[@]+"${BWRAP_EXTRA[@]}"} \
        -- omp "${OMP_MODEL_ARGS[@]}" --offline --no-title --no-extensions --no-lsp \
          --no-skills --no-rules --no-context-files --no-pty \
          --no-tools --tools "$TOOLS" \
          --mode json --session-dir "$HOME/.omp/sessions" \
          --max-time "$LIMIT" \
          -p "$prompt" > "$WORKDIR/stdout.jsonl" 2> "$WORKDIR/stderr"
    rc=$?
  else
    # macOS (Darwin): isolated HOME/XDG + Seatbelt localhost-only network policy
    SB_PROFILE="$WORKDIR/seatbelt.sb"
    cat > "$SB_PROFILE" <<'SB'
(version 1)
(allow default)
(deny network-outbound)
(allow network-outbound (remote ip "localhost:*"))
(allow network-outbound (remote unix-socket))
SB
    ENV_ARGS=(
      "HOME=$state/home"
      "XDG_CONFIG_HOME=$state/home/.xdg/config"
      "XDG_CACHE_HOME=$state/home/.xdg/cache"
      "XDG_DATA_HOME=$state/home/.xdg/data"
      "XDG_STATE_HOME=$state/home/.xdg/state"
      "PI_NATIVES_DIR=$NATIVES"
      "OMP_SANDBOX_JAIL=1"
    )
    if [[ ${#OMP_EXTRA_ENV[@]} -gt 0 ]]; then
      for kv in "${OMP_EXTRA_ENV[@]}"; do
        ENV_ARGS+=("$kv")
      done
    fi
    CMD_PREFIX=()
    if [[ "$MAC_SANDBOX" == "1" ]] && command -v sandbox-exec >/dev/null 2>&1; then
      CMD_PREFIX=(sandbox-exec -f "$SB_PROFILE")
    fi
    (
      cd "$dir" || exit 1
      run_with_timeout "$LIMIT" env "${ENV_ARGS[@]}" ${CMD_PREFIX[@]+"${CMD_PREFIX[@]}"} \
        "$OMP_BIN" "${OMP_MODEL_ARGS[@]}" --offline --no-title --no-extensions --no-lsp \
          --no-skills --no-rules --no-context-files --no-pty \
          --no-tools --tools "$TOOLS" \
          --mode json --session-dir "$state/home/.omp/sessions" \
          --cwd "$dir" --max-time "$LIMIT" \
          -p "$prompt"
    ) > "$WORKDIR/stdout.jsonl" 2> "$WORKDIR/stderr"
    rc=$?
  fi
  secs=$(( $(date +%s) - t0 ))
  echo "omp (${MODEL_LABEL} / ${TASK}) exited ${rc} after ${secs}s"

  mkdir -p "$dir/.check" && cp -a "$TASKS_ROOT/$TASK/check/." "$dir/.check/"
  (cd "$dir" && python3 -B .check/check.py) > "$WORKDIR/check.txt" 2>&1
  cat "$WORKDIR/check.txt"

  ROW_THINKING="$THINKING_USED" ROW_CONTEXT="$CTX" ROW_LIMIT="$LIMIT" ROW_EXTRA_PROMPT="${SWE26_EXTRA_PROMPT:-}" \
  ROW_WORKDIR="$WORKDIR" ROW_KILN_RUN="$KILN_RUN" \
  python3 - "$WORKDIR/stdout.jsonl" "$WORKDIR/check.txt" "$RESULTS_FILE" \
    "$MODEL_LABEL" "$RUN_NAME" "$TASK" "$rc" "$secs" "$IS_ANTHROPIC" <<'PY'
import json, os, pathlib, re, sys, time

jpath, cpath, outpath = map(pathlib.Path, sys.argv[1:4])
model, run, task, rc, secs, is_api = sys.argv[4], sys.argv[5], sys.argv[6], int(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9])

chk = cpath.read_text(errors="replace") if cpath.exists() else ""
m = re.search(r"SCORE (\d+)/(\d+)", chk)
score, of = (int(m.group(1)), int(m.group(2))) if m else (0, 2)
p2p = "PASS  pass_to_pass" in chk
f2p = "PASS  fail_to_pass" in chk

turns = tools = out_tok = 0
cost = 0.0
tool_mix = {}
if jpath.exists():
    for line in jpath.read_text(errors="replace").splitlines():
        if not line.strip(): continue
        try: ev = json.loads(line)
        except Exception: continue
        t = ev.get("type", "")
        if t == "turn_end":
            turns += 1
            u = (ev.get("message") or {}).get("usage") or {}
            out_tok += int(u.get("output") or 0)
            c = u.get("cost")
            if isinstance(c, dict): cost += float(c.get("total") or 0.0)
            elif isinstance(c, (int, float)): cost += float(c)
        elif t == "tool_execution_start":
            tools += 1
            tn = ev.get("toolName") or ev.get("name") or "?"
            tool_mix[tn] = tool_mix.get(tn, 0) + 1

row = {
    "suite": "swe26",
    "run": run,
    "model": model,
    "task": task,
    "air_gapped": True,
    "exit": rc,
    "timed_out": rc == 124,
    "secs": secs,
    "passed": (p2p and f2p),
    "score": score,
    "of": of,
    "pass_to_pass": p2p,
    "fail_to_pass": f2p,
    "turns": turns,
    "tools": tools,
    "out_tokens": out_tok,
    "cost_usd": round(cost, 4) if (is_api or cost > 0) else 0.0,
    "tool_mix": tool_mix,
    "ended": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "thinking": os.environ["ROW_THINKING"] or None,
    "context": int(os.environ["ROW_CONTEXT"]),
    "time_limit_s": int(os.environ["ROW_LIMIT"]),
    "extra_prompt": os.environ["ROW_EXTRA_PROMPT"] or None,
    "workdir": os.environ["ROW_WORKDIR"],
}
if os.environ["ROW_KILN_RUN"]:
    row["kiln_run"] = os.environ["ROW_KILN_RUN"]
with outpath.open("a", encoding="utf-8") as f:
    f.write(json.dumps(row) + "\n")
print(f"LOGGED: passed={row['passed']} score={score}/{of} turns={turns} tools={tools} out={out_tok} cost=${row['cost_usd']:.2f}")
PY
done

echo ""
echo "=== DONE [${MODEL_LABEL} | ${RUN_NAME}] ==="
FINISHED=1
