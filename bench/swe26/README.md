# swe26

Air-gapped six-bug software engineering benchmark built from public open-source pull requests merged in November and December 2026.

`build.py` clones each upstream repository dynamically at the parent commit, removes git history so the fix cannot leak, bundles pure-Python test dependencies into `.vendor/`, and extracts the pull request regression test diff into a hidden grading patch outside the agent workspace.

## Core tasks

All six core tasks are public Python pull requests defined in [`manifest.json`](manifest.json).

| Task ID | Repository and PR | Merged | Bug summary |
| --- | --- | --- | --- |
| `swe26_sympy_cse` | [sympy/sympy#31614](https://github.com/sympy/sympy/pull/31614) | 2026-12-11 | Preserve binding scopes during common subexpression elimination |
| `swe26_sympy_polycyclic` | [sympy/sympy#31728](https://github.com/sympy/sympy/pull/31728) | 2026-12-14 | Fix polycyclic collection with negative powers and redundant generators |
| `swe26_sympy_heurisch` | [sympy/sympy#31637](https://github.com/sympy/sympy/pull/31637) | 2026-12-11 | Fix rationality gate and generator selection in `heurisch` |
| `swe26_nx_arborescence` | [networkx/networkx#8979](https://github.com/networkx/networkx/pull/8979) | 2026-12-13 | Fix false negatives in minimum and maximum spanning arborescence |
| `swe26_mypy_narrow_lkv` | [python/mypy#22582](https://github.com/python/mypy/pull/22582) | 2026-12-03 | Narrow generic types only when they still match after removing last-known values |
| `swe26_django_annot_transform` | [django/django#21922](https://github.com/django/django/pull/21922) | 2026-11-05 | Fix `QuerySet.values()` crash on unbound annotation transforms |

`manifest.json` also defines one optional stretch task, `swe26_sympy_subs` ([sympy/sympy#31560](https://github.com/sympy/sympy/pull/31560)), which you can pass explicitly on the command line.

## Prerequisites

- Python 3.10 or newer, `git`, `curl`, and `uv` (or `pip`) to build offline task caches.
- `omp` (the oh-my-pi agent CLI) on `PATH`.
- Linux with passwordless `sudo systemd-run` and `bwrap` (`bubblewrap`), or macOS with `sandbox-exec`.
- A local OpenAI-compatible inference server (such as `llama-server`, Basalt, vLLM, or MLX) or an upstream API key for the included air-gap proxies.

## Quick start

1. Build all offline task workspaces and vendored dependencies under `~/.cache/swe26`:

   ```bash
   python3 bench/swe26/build.py
   ```

   Pass `--verify` to apply each pull request patch on a scratch copy and confirm that every test fails before the fix and passes after it.

2. Run all six core tasks against a local OpenAI-compatible server:

   ```bash
   SWE26_BASE_URL=http://127.0.0.1:8090/v1 \
   SWE26_MODEL_LABEL=my-local-model \
     ./bench/swe26/run.sh auto my-local-model-s1
   ```

   To run a subset of tasks, list their task IDs after the run name:

   ```bash
   SWE26_BASE_URL=http://127.0.0.1:8090/v1 \
     ./bench/swe26/run.sh auto quick-check swe26_nx_arborescence swe26_mypy_narrow_lkv
   ```

3. Print the summary table from `results.jsonl`:

   ```bash
   python3 bench/swe26/report.py
   ```

4. Open KILN **05 Compare** at `http://127.0.0.1:3030/#step=exam`. When `KILN_SWE26_DIR` is unset and `$KILN_BENCH_DIR/swe26` does not exist, KILN reads `bench/swe26/manifest.json` and `bench/swe26/results.jsonl` automatically and tracks active runs from `~/.local/state/llm-eval/swe26`.

`run.sh` also records each run in KILN when the `kiln` command is installed. KILN then finds the results wherever `SWE26_RESULTS` puts them, and shows the run's settings, cost, and model server. See [Record runs and compare exams](../../docs/runs.md).

## Air-gap enforcement and grading

Each task runs inside a fresh offline sandbox:

- **Linux.** `systemd-run` enforces `IPAddressDeny=any`, `IPAddressAllow=localhost`, `MemoryMax=8G`, `MemorySwapMax=0`, `TasksMax=512`, and `NoNewPrivileges=yes`, combined with `bwrap --unshare-all --share-net` and a clean temporary `HOME`.
- **macOS.** Seatbelt (`sandbox-exec`) denies outbound network traffic except `localhost` and Unix sockets, with isolated `HOME` and `XDG_*` paths.
- **Hidden test grading.** While the agent works, the checkout contains only the parent commit tests and `TASK.md`. After `omp` exits, `run.sh` copies `.check/` into the workspace and verifies both existing tests (`pass_to_pass`) and the pull request regression tests (`fail_to_pass`). A task passes only when both score 2/2.

## Local air-gap proxies for cloud APIs

When benchmarking hosted models, keep the sandbox air-gapped and never pass real API keys into the sandbox environment:

- **`anthropic_local_proxy.py`:** Built into `run.sh` for `anthropic/<model>` runs. Starts a localhost-only reverse proxy forwarding `POST /v1/messages` while stripping any server-side web search or fetch tool definitions:

  ```bash
  SWE26_API_KEY_FILE=/path/to/anthropic_key \
    ./bench/swe26/run.sh anthropic/claude-fable-5-2 baseline-s1
  ```

- **`openai_local_proxy.py`:** Localhost-only reverse proxy for any hosted OpenAI-compatible `/v1/chat/completions` provider. Strips web search tools, retries transient 429, 5xx, and empty SSE streams, and trims stale replayed reasoning blocks:

  ```bash
  python3 bench/swe26/openai_local_proxy.py https://api.provider.example/v1 /path/to/api_key /tmp/proxy.port /tmp/proxy.log &
  PORT=$(cat /tmp/proxy.port)
  SWE26_BASE_URL="http://127.0.0.1:${PORT}/v1" \
    ./bench/swe26/run.sh provider-model-id cloud-run-s1
  ```

- **`allowlist_connect_proxy.py`:** Localhost-only HTTP `CONNECT` proxy allowing TLS connections only to explicitly allowlisted API hosts on port 443 and returning `403` for all other hosts.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `SWE26_BASE_URL` | `http://127.0.0.1:8090/v1` (`11436` on macOS) for `auto` | OpenAI-compatible `/v1` base URL. |
| `SWE26_MODEL_LABEL` | Auto-detected model ID | Model name recorded in `results.jsonl` and state directories. |
| `SWE26_LIMIT` | `1200` | Per-task wall-clock timeout in seconds. |
| `SWE26_CTX` | Auto-detected or `262144` | Context window size in tokens. Compaction threshold is set to 76%. |
| `SWE26_THINKING` | `high` | Reasoning effort passed to `omp --thinking`. |
| `SWE26_MAX_TOKENS` | `32768` | Maximum output tokens per response. |
| `SWE26_MAX_COST` | `7.00` | Per-task spend limit in USD for metered API runs. |
| `SWE26_EXTRA_PROMPT` | Empty string | Text added to the end of every task prompt. |
| `SWE26_TOOLS` | `read,edit,write,bash,grep,glob,todo` | Comma-separated tool list enabled in `omp`. |
| `SWE26_MODELS_YML` | Empty string | Optional custom `omp` `models.yml` path when `SWE26_BASE_URL` is unset. |
| `SWE26_PROVIDER` | `local-router` | Provider key used with `SWE26_MODELS_YML`. |
| `SWE26_API_KEY_FILE` | Empty string | Path to an Anthropic API key file for `anthropic/...` runs. |
| `SWE26_CACHE` | `~/.cache/swe26` | Build cache for cloned repositories, vendored packages, and task checkouts. |
| `SWE26_OUT_ROOT` | `~/.local/state/llm-eval/swe26` | Output root for per-task sandboxes, `stdout.jsonl`, and `check.txt`. |
| `SWE26_RESULTS` | `bench/swe26/results.jsonl` | Destination JSONL file appended after each task. |

## Verified calibration results

Selected 6-task runs from the public KILN leaderboard (`20m` per-task limit, air-gapped):

| Model | Tier | Solved | Out tokens | Wall time | Cost | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `claude-fable-5-2-high` | Frontier | 6/6 | 226,766 | 48m 11s | $14.62 | Solves all 6 core bugs |
| `gpt-6.3-astra-high` | Frontier | 5/6 | 52,106 | 26m 22s | $0.00 | Subscription OAuth run, misses `sympy_cse` |
| `gemini-4-neon-high` | Frontier | 5/6 | 408,466 | 69m 25s | $12.83 | Misses `sympy_cse` |
| `muse-glimmer-1.5-30b-nvfp4-basalt-0spill` | Local 16 GB | 5/6 | 165,389 | 74m 19s | $0.00 | All-time local 16 GB record (`0` timeouts, RTX 5070 Ti, Basalt NVFP4 zero-spill) |
| `kimi-k3.1-pro-max` | Open | 4/6 | 136,628 | 55m 52s | $3.00 | Hosted open-weight baseline |
| `muse-glimmer-1.5-30b-q4k` | Local 16 GB | 4/6 | 180,314 | 92m 17s | $0.00 | Reproducible 4/6 across 4 consecutive runs (`llama.cpp` Q4_K) |
| `qwen4-35b-stock-v3-dpo` | Local 16 GB | 3/6 | 560,559 | 75m 23s | $0.00 | Local DPO student checkpoint |
| `muse-glimmer-1.5-30b-nvfp4-basalt` | Local 16 GB | 2/6 | 166,561 | 96m 49s | $0.00 | Before zero-spill fix (12-layer PCIe spill) |
| `swift-inkling-2-mini-nvfp4` | Local 16 GB | 2/6 | 411,340 | 49m 28s | $0.00 | Local NVFP4 baseline |
