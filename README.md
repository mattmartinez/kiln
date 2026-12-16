# KILN

Local web console for standalone Google Colab compute and an optional five-step LoRA training pipeline.

[![CI](https://github.com/mattmartinez/kiln/actions/workflows/ci.yml/badge.svg)](https://github.com/mattmartinez/kiln/actions/workflows/ci.yml)
[![Agent Security](https://github.com/mattmartinez/kiln/actions/workflows/agent-security.yml/badge.svg)](https://github.com/mattmartinez/kiln/actions/workflows/agent-security.yml)
[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-Try_in_Browser-ff8c42?style=for-the-badge)](https://mattmartinez.github.io/kiln/)
[![Latest Release](https://img.shields.io/github/v/release/mattmartinez/kiln?style=for-the-badge&color=2ea043)](https://github.com/mattmartinez/kiln/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

KILN runs as a single-file Python standard library server on `http://127.0.0.1:3030/` and supports two independent workflows:

- **Standalone Google Colab compute.** Rent and manage Colab GPUs and TPUs for any shell, script, notebook, or ColabLLM serving job. You do not need the LoRA pipeline or any dataset.
- **Optional LoRA training pipeline.** Run five linked stages covering bug harvesting, teacher trace recording, dataset packing, BF16 LoRA training on Colab, and held-out benchmark comparison.

Try the [live interactive demo](https://mattmartinez.github.io/kiln/) in your browser with zero setup and zero billing. It replays GPU waterfall requests, Qwen4-35B-A3B and Inkling-2-Mini training runs, and clickable teacher traces.

![KILN live training replay showing progress, SVG loss curve, and GPU readings](docs/preview.png)

## Quick start

Install Python 3.10 or newer. Standalone Colab compute requires `google-colab-cli` and the ColabLLM helper scripts, not the LoRA training scripts. See [Reference](docs/reference.md) for the exact tool list.

### Set up with a coding agent

Before you run the prompt below, audit [`AGENTS.md`](AGENTS.md) and [`skills/kiln/SKILL.md`](skills/kiln/SKILL.md). Neither file downloads remote install scripts. On every push and pull request, the [Agent Security workflow](.github/workflows/agent-security.yml) scans `skills/` with Cisco AI Defense [`skill-scanner`](https://github.com/cisco-ai-defense/skill-scanner). That workflow also runs [`scripts/check-unicode.py`](scripts/check-unicode.py) to reject hidden Unicode characters across tracked text files.

Open a new coding agent session and paste this prompt:

```text
Clone https://github.com/mattmartinez/kiln and set it up for my
machine. Check whether google-colab-cli, ColabLLM, or optional
LoRA pipeline tools are already installed, start KILN on
127.0.0.1:3030, and open the console in my browser once it is done.
```

### Download a release archive

Download the tarball or zip archive from [GitHub Releases](https://github.com/mattmartinez/kiln/releases/latest), then extract and start the server:

```bash
tar -xzf kiln-v0.2.1.tar.gz
cd kiln-v0.2.1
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

### Standalone Colab compute

Pick a single GPU or TPU, or run automatic waterfall retries across G4, H100, and A100 High-RAM. Follow progress in a newest-first attempt log that shows HTTP 503 and 429 reasons. Use session `kiln-g4` in `google-colab-cli`, or serve a compatible model in ColabLLM.

![KILN Colab compute view showing a live waterfall request, round progress bar, newest-first attempt log, and open idle shutdown panel](docs/preview-compute.png)

### Find verified bugs

Filter verified pull requests by language, repository, or search query, and open the original GitHub pull request from any row. Harvest runs locally on CPU, memory, and disk without a GPU or teacher API.

![KILN Step 1 Find bugs view showing GitHub pull request links and interactive language and repository filters](docs/preview-harvest.png)

### Record teacher traces

Monitor active workers with automatic teacher model detection from `stdout.jsonl`, current phase, turns, tokens, and spend. Click any worker for its raw log or any recorded attempt for its trace.

![KILN Step 2 Record view showing worker cards with teacher identity and recorded attempts](docs/preview-record.png)

### Train setup

Select a student model, then adjust epochs, gradient accumulation, training windows, learning rate, and completion shutdown in one open panel. **Stop VM when finished** defaults to unchecked so you can train a second student on the same VM. The 10-minute idle timer guards against forgotten sessions.

![KILN Step 4 Train setup showing always-open training parameters and plain-English hints](docs/preview-train-setup.png)

## Documentation

Read the focused guide for your task:

- [Request and manage Google Colab GPUs and TPUs](docs/colab-compute.md) for standalone compute, model serving, CLI sessions, and idle shutdown.
- [Run the optional LoRA training pipeline](docs/lora-pipeline.md) for all five training stages.
- [Reference](docs/reference.md) for CLI flags, environment variables, supported devices, HTTP endpoints, URL fragments, and demo rebuild commands.
- [Design guide](DESIGN.md) for UI layout, visual tokens, and review rules.
- [Changelog](CHANGELOG.md) for release history.

## License

MIT. See [LICENSE](LICENSE).
