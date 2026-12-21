# KILN

Local web console for standalone RunPod and Google Colab GPU compute, an optional five-step LoRA distillation pipeline, and bundled coding and Kubernetes SRE benchmarks.

[![CI](https://github.com/mattmartinez/kiln/actions/workflows/ci.yml/badge.svg)](https://github.com/mattmartinez/kiln/actions/workflows/ci.yml)
[![Agent Security](https://github.com/mattmartinez/kiln/actions/workflows/agent-security.yml/badge.svg)](https://github.com/mattmartinez/kiln/actions/workflows/agent-security.yml)
[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-Try_in_Browser-ff8c42?style=for-the-badge)](https://mattmartinez.github.io/kiln/)
[![Latest Release](https://img.shields.io/github/v/release/mattmartinez/kiln?style=for-the-badge&color=2ea043)](https://github.com/mattmartinez/kiln/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

KILN runs as a zero-dependency Python 3.10+ standard library server (`server.py` + `index.html`) bound to `http://127.0.0.1:3030/`. Every screen leads with what is running, what is billing, and what you can do next without scrolling or digging through dialogs.

Try the [live interactive demo](https://mattmartinez.github.io/kiln/) in your browser with zero setup and zero billing:

- [Live RunPod Blackwell pod and dual billing](https://mattmartinez.github.io/kiln/#model=runpod&step=compute&provider=runpod)
- [Google Colab waterfall capacity search](https://mattmartinez.github.io/kiln/#model=waterfall&step=compute&provider=colab)
- [Packed dataset overlap check and lesson lineage (`03 Pack`)](https://mattmartinez.github.io/kiln/#model=done&step=pack&follow=train_go_caddy_8227)
- [Qwen4-35B-A3B BF16 LoRA training and finish margin (`04 Train`)](https://mattmartinez.github.io/kiln/#model=runpod&step=train)
- [Held-out `swe26` leaderboard (41 verified runs)](https://mattmartinez.github.io/kiln/#model=done&step=exam)
- [Kubernetes `SREGym` diagnosis and mitigation view](https://mattmartinez.github.io/kiln/#model=done&step=exam&suite=sregym)

![KILN live training replay showing the finish margin, completed updates, and the loss chart with its 5-update median](docs/preview-train.png)

## What KILN does

KILN combines three independent workflows in one local console. You can use standalone GPU compute without any training dataset, run the bundled benchmarks against your own local or hosted models, or drive the full distillation loop end to end.

### 1. Standalone GPU and TPU compute (`00 GPU compute`)

Provision, inspect, connect to, serve models on, and shut down cloud hardware across two providers without leaving the console.

- **Separate RunPod and Colab billing states.** The header reports the RunPod hourly USD rate separately from the Google Colab compute-unit (CU) rate and states explicitly whenever a provider is not billing. During a run, **04 Train** compares the estimated finish with the pod stop time and balance runway.
- **RunPod Pods over REST API v2 (`runpod_gpu.py`).** Launch direct-SSH pods (`runpod/pytorch:3.1.0-cu1281-torch2121-ubuntu2404`, PyTorch 2.12.1 and CUDA 12.8.1) on Secure or Community Cloud, either targeting a single GPU or using `AUTO` waterfall fallback. KILN sets up Ed25519 SSH keys automatically, configures server-side `stopAt` failsafes, masks pod IDs and direct SSH endpoints behind **Reveal** while keeping one-click **Copy SSH** available, and separates **Stop training** from named **Terminate pod** actions.
- **Four-layer RunPod idle watchdog.** Before counting idle time toward automatic pod termination, KILN checks managed jobs, active external RunPod training logs (`logs/runpod*-train.log`), local SSH or runner processes targeting the pod, and live NVML GPU utilization at or above 10 percent.
- **Google Colab GPUs and TPUs (`request_gpu.py`).** Request a single device or run automatic `WATERFALL` capacity retries across G4, H100, and A100 High-RAM with a newest-first attempt log showing HTTP 503 and 429 reasons. Assigned VMs bind directly to session `kiln-g4` in `google-colab-cli` for `colab exec`, `colab upload`, and `colab download`.
- **ColabLLM model serving and SKU catalog.** Browse all runnable **Colab model SKUs** by model, quantization, hardware, context length, verification status, and estimated hourly CU rate, then serve compatible models on a new or attached Colab VM with live Hugging Face download and weight-loading progress.
- **Persistent idle shutdown policies.** Configure automatic idle termination from 1 to 240 minutes independently for RunPod and Colab. Settings persist across restarts in `~/.local/state/kiln/idle-settings.json`.

### 2. Optional five-stage LoRA distillation pipeline (`01` through `05`)

Turn real merged GitHub pull requests into verified training lessons, train BF16 LoRA adapters on rented GPUs, and verify generalization on held-out tasks.

| Stage | Runs on | What KILN does |
| --- | --- | --- |
| **01 Find bugs** | Local CPU, RAM, disk | Launches `harvest.py`, filters verified merged PRs by language, repository, or search query, links directly to GitHub PRs, and enforces exclusion of held-out exam PRs. |
| **02 Record** | Teacher API + offline sandbox | Runs parallel `collect.py` workers, detects the actual teacher model ID and reasoning effort from each worker's `stdout.jsonl` assistant events, reports cost per verified lesson, verification rate, and **Failed check** causes, and opens raw worker logs or saved traces on click. |
| **03 Pack** | Local CPU and disk ($0) | Exports passing trajectories via `export_sft.py` into a clean JSONL dataset, checks exact repo and PR overlap against the `swe26` exam manifest, shows a token-mask legend (**Trained** vs **Context**), plots token lengths, and lets you follow any packed lesson across **01**–**04** via **Track packed lesson**. |
| **04 Train** | RunPod Pod or Colab G4, H100, A100 High-RAM | Configures epochs, gradient accumulation, overlapping training windows, learning rate (with plain decimal preview), and optional completion shutdown. Leads with a finish-margin decision panel (**On track** or shortfall warning with **Show calculation**) and splits live evidence into **Loss**, **Current lesson** (with a three-frame **Lesson filmstrip**), **Metrics**, and **Event log** tabs. |
| **05 Compare** | Local eval suites | Compares completed and live runs across **`swe26`**, **`swe26-val`**, and **`SREGym`**, leads side-by-side comparisons with losses first and optional third-run checks, tracks downloaded adapters, inspects full trajectories, and exports shareable PNG scorecards. |

### 3. Bundled agent benchmarks and live tracking (`bench/swe26/` and `bench/sregym/`)

KILN ships two runnable benchmark suites in the repository and reads their results automatically when custom benchmark directories are not configured.

- **`swe26` (`bench/swe26/`).** Six post-cutoff open-source Python pull requests across SymPy, NetworkX, mypy, and Django (plus one optional stretch task). `build.py` clones each repository dynamically at its parent commit, strips git history, vendors pure-Python test dependencies into `.vendor/`, and extracts hidden regression tests. `run.sh` runs `omp` inside air-gapped Linux (`systemd-run` + `bwrap`) or macOS (`sandbox-exec`) sandboxes against any local OpenAI-compatible server or hosted API via included localhost proxies (`openai_local_proxy.py`, `anthropic_local_proxy.py`, `allowlist_connect_proxy.py`). KILN tracks active `swe26` runs live, highlights candidate vs baseline pass matrices, and generates PNG result cards via **Copy results**.
- **`swe26-val`.** Tracks live and completed 18-bug held-out validation runs between training iterations with per-bug baseline deltas and live worker logs.
- **`SREGym` (`bench/sregym/`).** Includes the 17-problem `sregym-lite` Kubernetes incident catalog (`Hotel Reservation`, `Social Network`, `Astronomy Shop`), an isolated 4-node Kind + Calico wrapper (`run.sh` uses a dedicated kubeconfig under `/tmp/sregym-kiln/kubeconfig` and never modifies `~/.kube/config`, with `SREGYM_SUDO=auto`, local OpenAI-compatible routing, and post-run ownership recovery), and `report.py` for summary tables and `--ingest` normalization. On **05 Compare**, KILN auto-focuses live SREGym runs above the fold with a pulsing `LIVE` badge, 7-stage phase pipeline (`Deploy` to `Cleanup`), ticking elapsed timer, live `omp.jsonl`, `driver.log`, and `phases_attempt*.jsonl` streaming, separate **Diagnosis** and **Mitigation** outcomes, TTL and TTM timings, `svelte` vs `full` profile badges, and ATIF-v1.7 trajectory inspection.

### 4. Safety, privacy, and local-first architecture

- **Zero runtime dependencies.** Pure Python standard library (`ThreadingHTTPServer` + Server-Sent Events) serving one self-contained `index.html` with local monospace fonts and zero external CDNs.
- **Explicit billing and termination guardrails.** Every `POST` control route requires same-origin `Origin` and `Host` matching plus `X-Kiln-Control: 1`. Billable launches require `confirm_billing: true`, terminations require `confirm_terminate: true`, and confirmation dialogs name the target resource, active step loss, and hourly rate before action.
- **Secret and endpoint protection.** RunPod keys are stored locally with `0600` permissions (`~/.local/state/kiln/runpod-api-key`) and redacted alongside API tokens and URLs in log output. Pod IDs and direct SSH hosts stay hidden from both the screen and DOM `data-*` attributes until clicked.
- **Local rig visibility.** The left command rail monitors local NVIDIA GPU memory via `nvidia-smi` and host memory via `/proc/meminfo`.

## What KILN supports

### Cloud compute hardware

| Provider | Supported devices | Provisioning modes | Billing unit |
| --- | --- | --- | --- |
| **RunPod Pods** | RTX PRO 6000 Blackwell Server (96 GB), RTX PRO 6000 Blackwell Workstation (96 GB), H100 NVL (94 GB), H100 80GB HBM3 (80 GB), A100 SXM4 80GB (80 GB) | Single GPU or `AUTO` waterfall on Secure or Community Cloud | Prepaid USD ($/hr) |
| **Google Colab** | G4 (96 GB), H100 (80 GB), A100 High-RAM (80 GB), A100 (40 GB), L4 (24 GB), T4 (16 GB), T4 High-RAM (16 GB), TPU v6e-1 (32 GB), TPU v5e-1 (16 GB) | Single GPU or TPU, `WATERFALL` across G4, H100, and A100 High-RAM, or ColabLLM model serving | Compute units (CU/hr) |

### Built-in LoRA student presets and training stages

| Student preset | Base model | Targeted modules | Default window | Training stages tracked |
| --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** | `Qwen/Qwen4-35B-A3B` | 250 projections across 40 layers (GDN and ATTN), 41 GB word table pinned in host RAM (`r=32`, `alpha=32`) | 16,384 tokens (8,192 on 80 GB GPUs) | Stage 1 BF16 LoRA SFT, Stage 2 DPO and SimPO |
| **Inkling-2-Mini** | `thinkingmachines/Inkling-2-Mini` | 96 attention modules on GPU (`r=32`, `alpha=64`) | 4,096 tokens | Stage 1 BF16 LoRA SFT, Stage 2 DPO and SimPO |

### Benchmark suites and agent formats

| Suite | Scope | Agent and log formats | Live console support |
| --- | --- | --- | --- |
| **`swe26`** | 6 core post-cutoff Python PRs + 1 stretch task | `omp` (`stdout.jsonl`) via local OpenAI-compatible servers (`llama-server`, Basalt, vLLM, MLX) or air-gap cloud proxies | Live progress, per-bug scorecard, candidate vs baseline matrix, trace inspector, PNG export |
| **`swe26-val`** | 18 held-out validation PRs | `run_swe26_val.py` + `stdout.jsonl` | Live worker cards, per-bug baseline deltas, trace inspector |
| **`SREGym`** | 17 `sregym-lite` Kubernetes incident tasks | `stratus`, `omp` (`omp.jsonl`), `claudecode`, `codex`, `opencode`, `phases_attempt*.jsonl`, `driver.log`, `sregym_*.log`, ATIF-v1.7 `trajectory.json` | Auto-focused live run banner, 7-stage phase pipeline, ticking elapsed timer, Diagnosis and Mitigation matrix, `svelte` vs `full` profile badges, ATIF trace viewer |

### Host platforms

- **Linux:** Full support across RunPod, Google Colab, local `nvidia-smi` and `/proc/meminfo` rig telemetry, `systemd-run` + `bwrap` air-gapped `swe26` sandboxes, and Docker + Kind + Calico `SREGym` clusters.
- **macOS:** Supports `server.py`, RunPod Pods, Google Colab, and Seatbelt (`sandbox-exec`) localhost-only sandboxes for `swe26`.

## Quick start

Install Python 3.10 or newer. Standalone RunPod compute needs only your RunPod REST API v2 key and local `ssh` and `scp`. Standalone Google Colab compute needs `google-colab-cli` and the ColabLLM helper scripts. Neither requires the LoRA training scripts. See [Reference](docs/reference.md) for the exact tool list.

### Set up with a coding agent

Before you run the prompt below, audit [`AGENTS.md`](AGENTS.md) and [`skills/kiln/SKILL.md`](skills/kiln/SKILL.md). Neither file downloads remote install scripts. On every push and pull request, the [Agent Security workflow](.github/workflows/agent-security.yml) scans `skills/` with Cisco AI Defense [`skill-scanner`](https://github.com/cisco-ai-defense/skill-scanner). That workflow also runs [`scripts/check-unicode.py`](scripts/check-unicode.py) to reject hidden Unicode characters across tracked text files.

Open a new coding agent session and paste this prompt:

```text
Clone https://github.com/mattmartinez/kiln and set it up for my
machine. Check whether a RunPod API key, google-colab-cli, ColabLLM,
or optional LoRA pipeline tools are already configured, start KILN on
127.0.0.1:3030, and open the console in my browser once it is done.
```

### Download a release archive

Download the tarball or zip archive from [GitHub Releases](https://github.com/mattmartinez/kiln/releases/latest), then extract and start the server:

```bash
tar -xzf kiln-v0.4.0.tar.gz
cd kiln-v0.4.0
python3 server.py --host 127.0.0.1 --port 3030
```

### Clone the repository

Clone `main` and start the server:

```bash
git clone https://github.com/mattmartinez/kiln.git
cd kiln
python3 server.py --host 127.0.0.1 --port 3030
```

Open `http://127.0.0.1:3030/` in your browser. Keep the server bound to loopback because KILN has no user login.

## Console tour

Every screenshot below comes from the public replay in `docs/index.html`.

### Standalone GPU compute on RunPod

Switch between RunPod and Google Colab inside **00 GPU compute**. The header shows one billing state per provider. Launch direct-SSH PyTorch 2.12.1 and CUDA 12.8.1 pods on Secure or Community Cloud with server-side `stopAt` failsafes, masked pod IDs and SSH commands until revealed, distinct training stop and pod termination controls, and automatic idle shutdown.

![KILN GPU compute view showing a live RunPod Blackwell pod, per-provider billing states in the header, masked SSH controls, and pod workload summary](docs/preview-compute-runpod.png)

### Standalone GPU compute on Google Colab

Pick a single Colab GPU or TPU, or run automatic waterfall retries across G4, H100, and A100 High-RAM. Follow progress in a newest-first attempt log that shows HTTP 503 and 429 reasons. Use session `kiln-g4` in `google-colab-cli`, browse **Colab model SKUs**, or serve a compatible model in ColabLLM.

![KILN GPU compute Colab tab showing a live waterfall request, round progress bar, newest-first attempt log, and idle shutdown row](docs/preview-compute.png)

### Find verified bugs

Filter verified pull requests by language, repository, or search query, and open the original GitHub pull request from any row. Harvest runs locally on CPU, memory, and disk without a GPU or teacher API.

![KILN Step 1 Find bugs view showing GitHub pull request links and interactive language and repository filters](docs/preview-harvest.png)

### Record teacher traces

Monitor active workers with automatic teacher model detection from `stdout.jsonl`, current phase, turns, tokens, and spend. Click any worker for its raw log or any recorded attempt for its trace.

![KILN Step 2 Record view showing cost per verified lesson, one worker per row, and recorded attempts with their failed check](docs/preview-record.png)

### Pack dataset and track lesson lineage

Verify zero repository and PR overlap against the held-out `swe26` exam manifest, confirm which spans count toward training loss (**Trained** teacher responses and tool calls vs **Context** bug descriptions and tool outputs), inspect token lengths, and use **Track packed lesson** to follow any training example across **01**–**04** with exact training step numbers.

![KILN Step 3 Pack view showing the exam overlap check, token-mask legend, and lesson lineage across stages 01 through 04](docs/preview-pack.png)

### Train setup and lesson filmstrip

Select a student model and any connected RunPod pod or Colab GPU, then adjust epochs, gradient accumulation, training windows, and learning rate. Each parameter keeps its explanation behind **Explain**. **Stop VM / terminate pod when finished** defaults to unchecked so you can train a second student on the same GPU while the 10-minute idle timer guards against forgotten sessions. During a run, the **Current lesson** tab displays a three-frame lesson filmstrip showing the failing test, teacher patch, and passing test when evidence is present.

![KILN Step 4 Train setup showing compute target selection, folded parameter explanations, and unchecked completion shutdown default](docs/preview-train-setup.png)

### Compare benchmark runs (`swe26`, `swe26-val`, and `SREGym`)

Switch between **swe26**, **swe26-val**, and **SREGym** at the top of **05 Compare**. Inspect live runs above the fold, compare any two `swe26` runs side by side with lost tasks listed first and third-run checks when available, or export a PNG summary card.

![KILN Step 5 Compare swe26 view showing side-by-side candidate and baseline comparison, per-task deltas, and 41 recorded runs](docs/preview-compare.png)

Switch to **SREGym** to inspect 17-problem Kubernetes incident evaluations across `Hotel Reservation`, `Social Network`, and `Astronomy Shop`, with separate **Diagnosis** and **Mitigation** scores, TTL and TTM timings, `svelte` vs `full` deployment profile badges, and ATIF-v1.7 trajectory inspection.

![KILN Step 5 Compare SREGym view showing Kubernetes Diagnosis and Mitigation outcomes, profile badges, and per-problem metrics](docs/preview-sregym.png)

## Documentation

Read the focused guide for your task:

- [Request and manage RunPod GPU pods](docs/runpod-compute.md) for RunPod REST API v2 setup, pod provisioning, direct SSH, idle shutdown, and termination.
- [Request and manage Google Colab GPUs and TPUs](docs/colab-compute.md) for standalone Colab compute, model serving, CLI sessions, and idle shutdown.
- [Run the optional LoRA training pipeline](docs/lora-pipeline.md) for all five training stages on RunPod or Colab.
- [Run the bundled `swe26` benchmark suite](bench/swe26/README.md) to build and evaluate local or hosted coding models across six air-gapped open-source pull requests.
- [Run the bundled `SREGym` wrapper](bench/sregym/README.md) to evaluate Kubernetes incident diagnosis and mitigation across 17 `sregym-lite` problems on isolated Kind clusters.
- [Deploy KILN on k3s](docs/k3s.md) for a loopback-only pod reached with `kubectl port-forward`.
- [Reference](docs/reference.md) for CLI flags, environment variables, supported devices, HTTP endpoints, URL fragments, and demo rebuild commands.
- [Design guide](DESIGN.md) for UI layout, visual tokens, and review rules.
- [Changelog](CHANGELOG.md) for release history.

## License

MIT. See [LICENSE](LICENSE).
