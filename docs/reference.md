# KILN reference

This page lists CLI flags, external prerequisites, environment variables, supported hardware, HTTP routes, URL fragments, log contracts, and repository files. Every value reflects `server.py`, `request_gpu.py`, `demo.py`, and `index.html`.

## Server CLI flags

Run `server.py` with Python 3.10 or newer. It uses only the Python standard library.

```bash
python3 server.py --host 127.0.0.1 --port 3030
```

| Flag | Default | Description |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Bind address for the HTTP server. Keep this on loopback because KILN has no authentication. |
| `--port` | `3030` | TCP port for the HTTP server. |

## Required external tools

KILN checks for external tools at startup and on every `/api/state` call. Missing files disable only the dependent operations.

### Standalone Colab compute

| Operation | Required files and services |
| --- | --- |
| Request and manage Colab VMs | Authenticated `google-colab-cli`, `KILN_COLAB_PY`, `KILN_COLAB_SCRIPTS/colab_vm.py`, and `KILN_COLAB_SCRIPTS/restore.py`. |
| Display live compute unit balance | Optional `KILN_COLAB_SCRIPTS/colab_ccu.py`. |
| Serve models and view hourly rate estimates | ColabLLM listening at `http://127.0.0.1:3020` with Colab connected. Bare VM requests work without ColabLLM. |

### Optional LoRA training pipeline

| Stage | Required files |
| --- | --- |
| 01 Find bugs | `KILN_TRAIN_DIR/harvest.py`, GitHub access, and local build toolchains for target repositories. |
| 02 Record | `KILN_TRAIN_DIR/collect.py`, a teacher API account, and the offline sandbox environment. |
| 03 Pack | `KILN_TRAIN_DIR/export_sft.py`, `KILN_TRAIN_DIR/train_results.jsonl`, and `KILN_SWE26_DIR/manifest.json`. |
| 04 Train | `KILN_TRAIN_DIR/train_lora.py` for Qwen4 or `KILN_TRAIN_DIR/train_lora_inkling.py` for Inkling, `KILN_COLAB_BIN`, a packed JSONL dataset, and the Colab compute tools. |
| 05 Compare | Downloaded adapters in `KILN_STATE_DIR/adapters` and evaluation records in `KILN_SWE26_DIR/results.jsonl`. |

## Environment variables

All paths expand `~` when noted in `server.py`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `KILN_BENCH_DIR` | `~/bench` | Root directory for `swe26` and `swe26-train`. |
| `KILN_SWE26_DIR` | `$KILN_BENCH_DIR/swe26` | Held-out evaluation manifest and `results.jsonl`. |
| `KILN_TRAIN_DIR` | `$KILN_BENCH_DIR/swe26-train` | Directory holding `harvest.py`, `collect.py`, `export_sft.py`, and `train_lora*.py`. |
| `KILN_COLAB_SCRIPTS` | `~/ColabLLM/scripts` | Directory holding `colab_ccu.py`, `colab_vm.py`, and `restore.py`. |
| `KILN_COLAB_BIN` | `~/.local/bin/colab` | Path to the `google-colab-cli` executable. |
| `KILN_COLAB_PY` | `~/.local/share/uv/tools/google-colab-cli/bin/python` | Python executable with `colab_cli` installed. |
| `KILN_STATE_DIR` | `~/.local/state/kiln` | Directory for downloaded adapters, managed process logs, `idle-settings.json`, and `last-training.json`. |
| `KILN_EXTERNAL_LOG_GLOB` | Empty string | Optional glob pattern for tailing externally launched task logs. |
| `SWE26_TRAIN_OUT_ROOT` | `~/.local/state/llm-eval/swe26-train` | Root directory scanned for active collector worker `stdout.jsonl` files. |
| `SWE26_OUT_ROOT` | `~/.local/state/llm-eval/swe26` | Root directory for held-out evaluation logs. |
| `KILN_SFT_JSONL` | `$KILN_TRAIN_DIR/sft_kimi_polyglot.jsonl` | Path to the packed SFT dataset JSONL file. |
| `KILN_MODEL_FILTER` | `kimi-k3.1-pro` | Default `--model-filter` value passed to `export_sft.py`. |
| `KILN_TEACHER_TAG` | `fable52` if `fable` appears in `KILN_SFT_JSONL`, else `kimi31` | Prefix tag used when naming downloaded adapter directories. |

## Supported Colab devices

`DEVICES` and `TRAIN_DEVICES` in `server.py` define the selectable hardware targets.

| Device key | Memory | Training eligible |
| --- | --- | --- |
| `G4:st` | 96 GB | Yes |
| `H100:st` | 80 GB | Yes |
| `A100:hm` | 80 GB | Yes |
| `A100:st` | 40 GB | No |
| `L4:st` | 24 GB | No |
| `T4:st` | 16 GB | No |
| `T4:hm` | 16 GB | No |
| `V6E1:st` | 32 GB | No |
| `V5E1:st` | 16 GB | No |

When you choose `WATERFALL`, `request_gpu.py` tries `G4:st`, `H100:st`, and `A100:hm` in order.

## HTTP API

All requests must pass host verification against the bound socket address and port. Every `POST` request requires these headers:

- `Origin: http://<host>:<port>` matching the request `Host` header.
- `X-Kiln-Control: 1`.
- `Content-Type: application/json`.

Billable endpoints require `"confirm_billing": true` in the JSON body. Termination endpoints require `"confirm_terminate": true`.

### Read endpoints

| Method and path | Query parameters | Response |
| --- | --- | --- |
| `GET /` and `GET /index.html` | None | Serves `index.html` with `Cache-Control: no-store`. |
| `GET /api/state` | `force_colab=1` refreshes Colab assignments immediately | Full JSON snapshot of tools, local rig, Colab state, compute catalog, all five stages, and managed jobs. |
| `GET /api/logs` | `source` log identifier | Up to 90 recent formatted log events for the selected source. |
| `GET /api/trace/<task_id>` | Optional `run` and `model` | Full message list and metadata for one packed lesson or recorded teacher attempt. |
| `GET /api/stream` | `source` log identifier | Server-Sent Events stream emitting up to 70 recent log events on change. |

### Control endpoints

| Method and path | Required confirmation | Action |
| --- | --- | --- |
| `POST /api/harvest/start` | None | Launches `harvest.py` with `per_repo`, `min_lines`, `workers`, and `since`. |
| `POST /api/harvest/stop` | None | Terminates the managed harvest process group. |
| `POST /api/collect/start` | `confirm_billing: true` | Launches `collect.py` with `model`, `run`, `workers`, and `max_total_usd`. |
| `POST /api/collect/stop` | None | Terminates the managed collection process group. |
| `POST /api/export/run` | None | Runs `export_sft.py` to rebuild `KILN_SFT_JSONL`. |
| `POST /api/colab/request` | `confirm_billing: true` | Launches `request_gpu.py` for a single device or `WATERFALL`. |
| `POST /api/colab/request/stop` | None | Stops retry attempts without releasing an already assigned VM. |
| `POST /api/colab/model` | `confirm_billing: true` | Selects and launches a compatible ColabLLM model recipe on a new or attached VM. |
| `POST /api/colab/model/stop` | `confirm_terminate: true` | Stops the active ColabLLM model and requests VM release. |
| `POST /api/colab/watchdog` | None | Updates `watchdog_enabled` and `idle_timeout_min` between 1 and 240 minutes, then saves `idle-settings.json`. |
| `POST /api/colab/terminate` | `confirm_terminate: true` | Terminates one `endpoint` or unassigns all Colab VMs on the account. |
| `POST /api/train/start` | `confirm_billing: true` | Starts BF16 LoRA training on the assigned VM. `auto_stop` defaults to `false`. |
| `POST /api/train/stop` | None | Terminates the local training controller process group without releasing the VM. |

## URL fragments

Use hash parameters in both the local console and the public demo to open a specific view.

| Fragment | Example | Effect |
| --- | --- | --- |
| `step` | `#step=compute` | Opens `compute`, `harvest`, `collect`, `pack`, `train`, or `exam`. |
| `model` | `#model=inkling&step=train` | In the public demo, loads `qwen4`, `inkling`, `waterfall`, or `done`. |
| `trace` | `#trace=train_go_caddy_8227` | Opens the lesson inspector dialog for the given task ID. |

## Teacher log format

Step 2 detects the active teacher model automatically from each worker's `stdout.jsonl` under `SWE26_TRAIN_OUT_ROOT/<batch>/<task>/`.

- KILN reads `message.model` and optional `message.provider` on assistant `message_start`, `message_end`, and `turn_end` events.
- KILN reads reasoning effort from `message.requestControls.effort` and preserves it across events that omit `requestControls`.
- Before a worker emits an assistant message, KILN inspects running `collect.py` arguments. If one unique `--model` matches, KILN displays it as **Requested**. Otherwise, KILN displays **Model not reported**.
- Completed history rows read the `model` field from `train_results.jsonl`.

## Repository files

| Path | Role |
| --- | --- |
| `server.py` | Pure stdlib `ThreadingHTTPServer`, Colab probe cache, idle VM watchdog, and JSON API. |
| `request_gpu.py` | Runs `colab_vm.py request` and binds the returned endpoint to session `kiln-g4` via `restore.py`. |
| `index.html` | Single-file web UI for the local console. |
| `demo.py` | Copies `index.html` into `docs/index.html`, injects the replay scripts, checks `VERSION` sync, and scans `docs/` for private text. |
| `docs/` | GitHub Pages demo files `docs/index.html`, `docs/demo-data.js`, and `docs/demo-shim.js`, plus screenshots and guides. |
| `VERSION` | Single-line semantic version string kept in sync with `#version` in `index.html`. |
| `skills/kiln/SKILL.md` | Agent onboarding and safe-operation skill scanned by the Agent Security workflow. |
| `scripts/check-unicode.py` | Scans tracked text files for invisible, bidirectional, or tag Unicode characters. |
| `.github/workflows/agent-security.yml` | Runs `scripts/check-unicode.py` and Cisco AI Defense `skill-scanner` on every push and pull request. |

## Regenerate and verify the public demo

After you edit `index.html`, rebuild `docs/index.html` and run the verification checks:

```bash
python3 demo.py
python3 demo.py --check
python3 -m py_compile server.py request_gpu.py demo.py
node --check docs/demo-shim.js
node --check docs/demo-data.js
```
