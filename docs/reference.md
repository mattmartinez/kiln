# KILN reference

This page lists CLI flags, external prerequisites, environment variables, supported hardware, HTTP routes, URL fragments, log contracts, and repository files. Every value reflects `server.py`, `runs.py`, `runpod_gpu.py`, `request_gpu.py`, `demo.py`, and `index.html`.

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

### Standalone RunPod compute

| Operation | Required files and services |
| --- | --- |
| Provision and manage RunPod Pods | RunPod REST API v2 key (`KILN_RUNPOD_API_KEY`, `RUNPOD_API_KEY`, key file, or `~/.local/state/kiln/runpod-api-key`) plus `ssh`, `scp`, and `ssh-keygen` on `PATH`. |
| Track prepaid balance and pod telemetry | Included via RunPod REST API v2 (`GET /v2/billing/balance`, `GET /v2/pods`, `GET /v2/pods/{id}`). |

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
| 04 Train | `KILN_TRAIN_DIR/train_lora.py` for Qwen4 or `KILN_TRAIN_DIR/train_lora_inkling.py` for Inkling, a packed JSONL dataset, and either RunPod compute tools or Colab compute tools. |
| 05 Compare | Bundled [`bench/swe26/`](../bench/swe26/README.md) and [`bench/sregym/`](../bench/sregym/README.md) suites, evaluation records in `KILN_SWE26_DIR/results.jsonl` and `SREGYM_RESULTS`, the results of every exam recorded with the `kiln` command, and optional downloaded adapters in `KILN_STATE_DIR/adapters`. |

## Environment variables

All paths expand `~` when noted in `server.py` and `runpod_gpu.py`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `KILN_RUNPOD_API_KEY` | Empty string | RunPod REST API v2 Bearer token (checked first). |
| `RUNPOD_API_KEY` | Empty string | Fallback RunPod REST API v2 Bearer token. |
| `KILN_RUNPOD_KEY_FILE` | Empty string | Path to a file containing the RunPod API key. |
| `RUNPOD_API_KEY_FILE` | Empty string | Fallback path to a file containing the RunPod API key. |
| `KILN_RUNPOD_SSH_KEY` | Auto-detected | Private SSH key path for RunPod direct SSH (falls back to `~/.local/state/kiln/id_ed25519` or `~/.ssh/id_ed25519`). |
| `KILN_BENCH_DIR` | `~/bench` | Root directory for `swe26` and `swe26-train`. |
| `KILN_SWE26_DIR` | `$KILN_BENCH_DIR/swe26` if present, otherwise `./bench/swe26` | Held-out `swe26` evaluation manifest, runner scripts, and `results.jsonl`. |
| `KILN_SREGYM_DIR` | `$KILN_BENCH_DIR/sregym` if present, otherwise `./bench/sregym` | SREGym-Lite manifest, wrapper scripts, and `results.jsonl`. |
| `SREGYM_REPO` | Empty string | Optional path to a local SREGym checkout containing `main.py` and `results/`. |
| `SREGYM_OUT_ROOT` | `$SREGYM_REPO/results` if present, otherwise `~/.local/state/llm-eval/sregym` | Root directory scanned for SREGym run directories, live `phases_attempt*.jsonl`, `driver.log`, and ATIF `trajectory.json`. |
| `SREGYM_RESULTS` | `$KILN_SREGYM_DIR/results.jsonl` | Normalized per-problem SREGym evaluation JSONL file read by **05 Compare**. |
| `KILN_TRAIN_DIR` | `$KILN_BENCH_DIR/swe26-train` | Directory holding `harvest.py`, `collect.py`, `export_sft.py`, and `train_lora*.py`. |
| `KILN_COLAB_SCRIPTS` | `~/ColabLLM/scripts` | Directory holding `colab_ccu.py`, `colab_vm.py`, and `restore.py`. |
| `KILN_COLAB_BIN` | `~/.local/bin/colab` | Path to the `google-colab-cli` executable. |
| `KILN_COLAB_PY` | `~/.local/share/uv/tools/google-colab-cli/bin/python` | Python executable with `colab_cli` installed. |
| `KILN_STATE_DIR` | `~/.local/state/kiln` | Directory for adapters, logs, run records (`runs/`), `runpod-api-key` (`0600`), `idle-settings.json`, and `last-training.json`. The server and the `kiln` command must use the same one. |
| `KILN_EXTERNAL_LOG_GLOB` | Empty string | Optional glob pattern for tailing externally launched task logs. |
| `SWE26_TRAIN_OUT_ROOT` | `~/.local/state/llm-eval/swe26-train` | Root directory scanned for active collector worker `stdout.jsonl` files. |
| `SWE26_OUT_ROOT` | `~/.local/state/llm-eval/swe26` | Root directory for held-out evaluation logs. |
| `KILN_SFT_JSONL` | `$KILN_TRAIN_DIR/sft_kimi_polyglot.jsonl` | Path to the packed SFT dataset JSONL file. |
| `KILN_MODEL_FILTER` | `kimi-k3.1-pro` | Default `--model-filter` value passed to `export_sft.py`. |
| `KILN_TEACHER_TAG` | `fable52` if `fable` appears in `KILN_SFT_JSONL`, else `kimi31` | Prefix tag used when naming downloaded adapter directories. |

`kiln run` sets two more variables for the command it runs. `KILN_RUN_ID` is the ID of the run, and `KILN_RUN_DIR` is the folder of its record.

## Supported RunPod GPUs

`RUNPOD_GPUS` in `runpod_gpu.py` defines the selectable RunPod Pod tiers. The default container image is `runpod/pytorch:3.1.0-cu1281-torch2121-ubuntu2404` on `SECURE` cloud.

| GPU ID | VRAM | Min host RAM | Training eligible |
| --- | --- | --- | --- |
| `NVIDIA RTX PRO 6000 Blackwell Server Edition` | 96 GB | 96 GB | Yes |
| `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` | 96 GB | 96 GB | Yes |
| `NVIDIA A100-SXM4-80GB` | 80 GB | 96 GB | Yes |
| `NVIDIA H100 80GB HBM3` | 80 GB | 96 GB | Yes |
| `NVIDIA H100 NVL` | 94 GB | 96 GB | Yes |

When you choose `AUTO`, `runpod_gpu.py` tries the listed GPUs in order inside the chosen cloud (`SECURE` or `COMMUNITY`).

## Supported Colab devices

`DEVICES` and `TRAIN_DEVICES` in `server.py` define the selectable Colab hardware targets.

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
| `GET /api/state` | `force_colab=1` refreshes RunPod and Colab immediately | Full JSON snapshot of tools, local rig, RunPod state, Colab state, compute catalog, all five stages, lesson filmstrip, live runs, and managed jobs. `errors` names each part that KILN could not read. A live run also has its `counter`, the `pace` of its items, the seconds left in `eta_s`, the time of its last output in `wrote_at`, and its `pid`. A run that waits for its turn has the status `queued` and comes after the others. Each session in `colab` has the `run_id` of the run that uses the VM. |
| `GET /api/runs` | None | Every run record, newest first, with its score and progress. Here `cost_usd` includes the pod. |
| `GET /api/runs/<id>` | None | One run record with its result rows, command, and file paths. |
| `GET /api/exams` | None | Every exam with its tasks, and what each run did on each task. |
| `GET /api/logs` | `source` (`runpod_vm`, `runpod_train`, `colab_vm`, `colabllm`, `g4_train`, `harvest`, `collect_batch`, `collect_proxy`, `worker:<task>`, `exam:<run>/<task>`, `val:<run>/<task>`, `sregym:<run>/<agent>/<problem>`, or `run:<id>`) | Up to 90 recent formatted and redacted log events for the selected source. |
| `GET /api/lesson/steps` | `id` lesson ID and `source` (`g4_train` or `runpod_train`) | Steps whose microbatches included the lesson, read from the whole training log. |
| `GET /api/trace/<task_id>` | Optional `run`, `model`, and `suite` (`sregym` for ATIF-v1.7 trajectories) | Full message list and metadata for one packed lesson, teacher attempt, or SREGym trajectory. |
| `GET /api/stream` | `source` log identifier | Server-Sent Events stream emitting up to 70 recent log events on change. |

### Control endpoints

| Method and path | Required confirmation | Action |
| --- | --- | --- |
| `POST /api/runpod/key` | None | Saves a RunPod API key to `KILN_STATE_DIR/runpod-api-key` (`0600`) or clears it when `clear: true`. |
| `POST /api/runpod/request` | `confirm_billing: true` | Launches `runpod_gpu.py request` for one GPU or the waterfall with `gpu_id`, `cloud`, `stop_after_hours`, `min_ram_gb`, `volume_gb`, and `disk_gb`. When the balance can't pay for the pod until its stop time, KILN refuses with the reason in `error` and `"needs": "allow_low_balance"`. Send `"allow_low_balance": true` to launch anyway. |
| `POST /api/runpod/request/stop` | None | Stops provisioning retries without terminating a pod that RunPod already created. |
| `POST /api/runpod/watchdog` | None | Updates RunPod `watchdog_enabled` and `idle_timeout_min` (1 to 240 minutes) and persists `idle-settings.json`. |
| `POST /api/runpod/terminate` | `confirm_terminate: true` | Deletes one `pod_id`, or every active pod with `all: true`, via `DELETE /v2/pods/{id}`. `all` leaves stopped pods alone unless you add `include_stopped: true`. |
| `POST /api/harvest/start` | None | Launches `harvest.py` with `per_repo`, `min_lines`, `workers`, and `since`. |
| `POST /api/harvest/stop` | None | Terminates the managed harvest process group. |
| `POST /api/collect/start` | `confirm_billing: true` | Launches `collect.py` with `model`, `run`, `workers`, and `max_total_usd`. |
| `POST /api/collect/stop` | None | Terminates the managed collection process group. |
| `POST /api/export/run` | None | Runs `export_sft.py` to rebuild `KILN_SFT_JSONL`. |
| `POST /api/colab/request` | `confirm_billing: true` | Launches `request_gpu.py` for a single device or `WATERFALL`. |
| `POST /api/colab/request/stop` | None | Stops retry attempts without releasing an already assigned VM. |
| `POST /api/colab/model` | `confirm_billing: true` | Selects and launches a compatible ColabLLM model recipe on a new or attached VM. |
| `POST /api/colab/model/stop` | `confirm_terminate: true` | Stops the active ColabLLM model and requests VM release. |
| `POST /api/colab/watchdog` | None | Updates Colab `watchdog_enabled` and `idle_timeout_min` (1 to 240 minutes) and saves `idle-settings.json`. |
| `POST /api/colab/terminate` | `confirm_terminate: true` | Terminates one `endpoint` or unassigns all Colab VMs on the account. |
| `POST /api/train/start` | `confirm_billing: true` | Starts BF16 LoRA training on `backend: "runpod"` (with `pod_id`) or `"colab"`. `auto_stop` defaults to `false`. |
| `POST /api/train/stop` | None | Terminates the local training controller process group without stopping the pod or VM. |
| `POST /api/runs/stop` | `confirm_terminate: true` | Sends the stop signal (`SIGTERM`) to the process of the live run `run` and to everything it started. KILN answers `409` with the reason in `error` when the record names no process, when the run has ended, or when a process is still there after the signal. |

## URL fragments

Use hash parameters in both the local console and the public demo to open a specific view.

| Fragment | Example | Effect |
| --- | --- | --- |
| `step` | `#step=compute` | Opens `compute`, `runs`, `harvest`, `collect`, `pack`, `train`, or `exam`. |
| `id` | `#step=runs&id=<id>` | Opens one run inside **Runs**. |
| `provider` | `#step=compute&provider=runpod` | Opens the row of `runpod` or `colab` on **00 GPU compute**, or the GPU that you rent there. |
| `suite` | `#step=exam&suite=sregym` | Selects `swe26`, `val`, `sregym`, or any recorded exam by name inside **05 Compare**. |
| `model` | `#model=runpod&step=compute` | In the public demo, loads `runpod`, `qwen4`, `inkling`, `waterfall`, or `done`. |
| `trace` | `#trace=train_go_caddy_8227` | Opens the lesson inspector dialog for the given task ID. |
| `follow` | `#step=pack&follow=train_go_caddy_8227` | Follows one packed lesson across training stages **01**–**04** from the **Track packed lesson** bar. |

## Run records

Each run has a folder `KILN_STATE_DIR/runs/<id>` with a `run.json` file. `kiln run` also keeps the command's output there, in `run.log`. [Record runs and compare exams](runs.md) shows how to use the command.

| Command | Action |
| --- | --- |
| `kiln run [options] -- <command>` | Runs a command, records it, and ends with its exit code. |
| `kiln start [options]` | Starts a record for the script that calls it, and prints the run ID. |
| `kiln set <id> [options]` | Updates a record. |
| `kiln end <id> --exit <code>` | Finishes a record. |
| `kiln add [options]` | Records a run that already finished. |
| `kiln list [--limit <n>]` | Lists runs, newest first. |

These are the fields of `run.json`. A field that KILN doesn't know is `null`.

| Field | Content |
| --- | --- |
| `v` | Version of this format, now `1`. |
| `id` | Folder name, made of the start time, model, and name. |
| `kind` | `exam`, `train`, `collect`, `harvest`, `pod`, or `other`. |
| `name`, `model`, `exam` | Run name, model label, and exam name. |
| `tasks` | Task names that an exam run covers. |
| `status` | `running`, `done`, `failed`, `stopped`, or `lost`. A `lost` run ended without a report. A `running` record whose note starts with `Queued:` waits for its turn, and KILN shows it as `queued`. |
| `started`, `ended` | UTC times. |
| `queued` | UTC time when a run that had to wait was queued. Its `started` is then the end of the wait. |
| `exit` | Exit code. |
| `command`, `cwd` | Command line with keys and passwords removed, and its folder. |
| `log` | Log file. |
| `results` | List of result files, with one JSON object per line and per task. |
| `out_dir` | Folder with the run's work, such as traces or an adapter. |
| `settings` | `thinking`, `context`, `time_limit_s`, `extra_prompt`, `model_id`, `omp_version`, `base_url`, `models_yml`, and any setting of your own. |
| `engine` | `name`, `version`, and `build` of the model server that answered during the run. For a cloud provider only `name` is set. |
| `pod_id` | RunPod pod of the run. |
| `pod_cost_usd`, `pod_counted_until` | Cost of the pod while the run held it, and the time up to which it is counted. |
| `cost_usd` | Everything else the run spent, such as the API calls in its result files. |
| `score` | `solved`, `done`, `of`, and `timeouts` of an exam run. |
| `progress` | `done`, `of`, and `note`. While `done` is 0, KILN shows the count from the log instead, if it has the same total. After a run that ended well, KILN shows the higher of the two. |
| `source` | What wrote the record, such as `kiln`, `kiln run`, or `run.sh`. |
| `parent` | ID of the run that started this one. While both are live, they count as one run in progress. |
| `process` | `pid`, `started`, and `boot` of the process, which tell a live run from a dead one. |

## Teacher log format

Step 2 detects the active teacher model automatically from each worker's `stdout.jsonl` under `SWE26_TRAIN_OUT_ROOT/<batch>/<task>/`.

- KILN reads `message.model` and optional `message.provider` on assistant `message_start`, `message_end`, and `turn_end` events.
- KILN reads reasoning effort from `message.requestControls.effort` and preserves it across events that omit `requestControls`.
- Before a worker emits an assistant message, KILN inspects running `collect.py` arguments. If one unique `--model` matches, KILN displays it as **Requested**. Otherwise, KILN displays **Model not reported**.
- Completed history rows read the `model` field from `train_results.jsonl`.

## Repository files

| Path | Role |
| --- | --- |
| `server.py` | Pure stdlib `ThreadingHTTPServer`, RunPod and Colab caches, idle watchdogs, lesson filmstrip extractor, and JSON API. |
| `runs.py` | Run records and the `kiln` command. |
| `runpod_gpu.py` | Pure stdlib RunPod REST API v2 client, direct-SSH pod provisioner, training runner, and pod terminator. |
| `request_gpu.py` | Runs `colab_vm.py request` and binds the returned endpoint to session `kiln-g4` via `restore.py`. |
| `index.html` | Single-file web UI for the local console. |
| `demo.py` | Copies `index.html` into `docs/index.html`, injects the replay scripts, checks `VERSION` sync, and scans `docs/` for private text. |
| `docs/` | GitHub Pages demo files `docs/index.html`, `docs/demo-data.js`, and `docs/demo-shim.js`, plus screenshots and guides. |
| `bench/swe26/` | Bundled air-gapped six-bug `swe26` benchmark suite (`manifest.json`, `build.py`, `run.sh`, `report.py`, air-gap proxies, and `README.md`). |
| `bench/sregym/` | Bundled SREGym-Lite 17-problem catalog, isolated Kind wrapper, result normalizer, and documentation (`manifest.json`, `run.sh`, `report.py`, `README.md`). |
| `tests/` | Unit tests for the server, the run records, `bench/swe26/run.sh`, and the page's GPU list and comparison math. |
| `Dockerfile` and `deploy/k3s/kiln.yaml` | Container image and loopback-only k3s deployment described in `docs/k3s.md`. |
| `VERSION` | Single-line semantic version string kept in sync with `#version` in `index.html`. |
| `skills/kiln/SKILL.md` | Agent onboarding and safe-operation skill scanned by the Agent Security workflow. |
| `scripts/check-unicode.py` | Scans tracked text files for invisible, bidirectional, or tag Unicode characters. |
| `.github/workflows/agent-security.yml` | Runs `scripts/check-unicode.py` and Cisco AI Defense `skill-scanner` on every push and pull request. |

## Regenerate and verify the public demo

After you edit `index.html`, rebuild `docs/index.html` and run the verification checks:

```bash
python3 demo.py
python3 demo.py --check
python3 scripts/check-unicode.py
python3 -m py_compile server.py runs.py request_gpu.py runpod_gpu.py demo.py scripts/check-unicode.py bench/swe26/*.py bench/sregym/*.py
bash -n bench/swe26/run.sh bench/sregym/run.sh
node --check docs/demo-shim.js
node --check docs/demo-data.js
python3 -m unittest discover -s tests -t .
```

The unit tests start no pods, contact no provider, and need no API key.
