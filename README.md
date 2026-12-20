# KILN

Local web console for standalone RunPod and Google Colab GPU compute and an optional five-step LoRA training pipeline.

[![CI](https://github.com/mattmartinez/kiln/actions/workflows/ci.yml/badge.svg)](https://github.com/mattmartinez/kiln/actions/workflows/ci.yml)
[![Agent Security](https://github.com/mattmartinez/kiln/actions/workflows/agent-security.yml/badge.svg)](https://github.com/mattmartinez/kiln/actions/workflows/agent-security.yml)
[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-Try_in_Browser-ff8c42?style=for-the-badge)](https://mattmartinez.github.io/kiln/)
[![Latest Release](https://img.shields.io/github/v/release/mattmartinez/kiln?style=for-the-badge&color=2ea043)](https://github.com/mattmartinez/kiln/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

KILN runs as a pure Python standard library server on `http://127.0.0.1:3030/` and supports two independent workflows:

- **Standalone GPU compute on RunPod and Google Colab.** Provision direct-SSH RunPod Pods or Google Colab GPUs and TPUs for any shell, script, notebook, or ColabLLM serving job. You do not need the LoRA pipeline or any dataset.
- **Optional LoRA training pipeline and bundled benchmarks.** Run five linked stages covering bug harvesting, teacher trace recording, dataset packing, BF16 LoRA training on RunPod or Colab, and held-out benchmark comparison using the included six-bug [`bench/swe26`](bench/swe26/README.md) suite and [`bench/sregym`](bench/sregym/README.md) Kubernetes incident suite.

Try the [live interactive demo](https://mattmartinez.github.io/kiln/) in your browser with zero setup and zero billing. It replays [live RunPod Blackwell jobs](https://mattmartinez.github.io/kiln/#model=runpod&step=compute&provider=runpod), Google Colab waterfall requests, Qwen4-35B-A3B and Inkling-2-Mini training runs, and clickable teacher traces.

![KILN live training replay showing progress, SVG loss curve, GPU readings, and newest-first training log](docs/preview-train.png)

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
tar -xzf kiln-v0.3.1.tar.gz
cd kiln-v0.3.1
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

Switch between RunPod and Google Colab inside **00 GPU compute** with separate billing lines and balance runway. Launch direct-SSH PyTorch 2.12.1 and CUDA 12.8.1 pods on Secure or Community Cloud with server-side `stopAt` failsafes, masked pod IDs and SSH commands until revealed, distinct training stop and pod termination controls, and automatic idle shutdown.

![KILN GPU compute view showing a live RunPod Blackwell pod, dual billing and runway telemetry, masked SSH controls, and pod workload summary](docs/preview-compute-runpod.png)

### Standalone GPU compute on Google Colab

Pick a single Colab GPU or TPU, or run automatic waterfall retries across G4, H100, and A100 High-RAM. Follow progress in a newest-first attempt log that shows HTTP 503 and 429 reasons. Use session `kiln-g4` in `google-colab-cli`, browse **Colab model SKUs**, or serve a compatible model in ColabLLM.

![KILN GPU compute Colab tab showing a live waterfall request, round progress bar, newest-first attempt log, and idle shutdown row](docs/preview-compute.png)

### Find verified bugs

Filter verified pull requests by language, repository, or search query, and open the original GitHub pull request from any row. Harvest runs locally on CPU, memory, and disk without a GPU or teacher API.

![KILN Step 1 Find bugs view showing GitHub pull request links and interactive language and repository filters](docs/preview-harvest.png)

### Record teacher traces

Monitor active workers with automatic teacher model detection from `stdout.jsonl`, current phase, turns, tokens, and spend. Click any worker for its raw log or any recorded attempt for its trace.

![KILN Step 2 Record view showing worker cards with teacher identity and recorded attempts](docs/preview-record.png)

### Train setup and lesson filmstrip

Select a student model and any connected RunPod pod or Colab GPU, then adjust epochs, gradient accumulation, training windows, learning rate, and completion shutdown in one open panel. **Stop VM or terminate pod when finished** defaults to unchecked so you can train a second student on the same GPU while the 10-minute idle timer guards against forgotten sessions. Below the live log, Step 4 displays a three-frame lesson filmstrip showing the failing test, teacher patch, and passing test when evidence is present.

![KILN Step 4 Train setup showing compute target selection, always-open training parameters, and unchecked completion shutdown default](docs/preview-train-setup.png)

## Documentation

Read the focused guide for your task:

- [Request and manage RunPod GPU pods](docs/runpod-compute.md) for RunPod REST API v2 setup, pod provisioning, direct SSH, idle shutdown, and termination.
- [Request and manage Google Colab GPUs and TPUs](docs/colab-compute.md) for standalone Colab compute, model serving, CLI sessions, and idle shutdown.
- [Run the optional LoRA training pipeline](docs/lora-pipeline.md) for all five training stages on RunPod or Colab.
- [Run the bundled `swe26` benchmark suite](bench/swe26/README.md) to build and evaluate local or hosted coding models across six air-gapped open-source pull requests.
- [Run the bundled `SREGym` wrapper](bench/sregym/README.md) to evaluate Kubernetes incident diagnosis and mitigation across 17 `sregym-lite` problems on isolated Kind clusters.
- [Reference](docs/reference.md) for CLI flags, environment variables, supported devices, HTTP endpoints, URL fragments, and demo rebuild commands.
- [Design guide](DESIGN.md) for UI layout, visual tokens, and review rules.
- [Changelog](CHANGELOG.md) for release history.

## License

MIT. See [LICENSE](LICENSE).
